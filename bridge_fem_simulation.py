"""
Bridge + Quarter-car co-simulation with road profile (no animation loop).

- Euler–Bernoulli beam (consistent mass), Rayleigh damping.
- Newmark-beta for the bridge (β=1/4, γ=1/2) with BC-conditioned solve.
- RK4 for quarter-car.
- Road profile z_r(x), v_r(x) is fed to the quarter-car. When on the span, the
  road input is (bridge deflection + road feature). Off the span, it is just
  the road feature. The bridge is loaded by TOTAL contact force
  F = (m_s+m_u)g + F_dynamic when on the span; 0 otherwise.

Run: python bridge_fem_simulation.py
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Optional, Tuple

from create_quarter_car_fmu import QuarterCarFMU, QuarterCarParams

# ------------------------------
# FE Beam (simply supported)
# ------------------------------
@dataclass
class BeamParams:
    L: float = 30.0        # length (m)
    E: float = 3.0e10      # Young's modulus (Pa)
    I: float = 0.045       # second moment (m^4)  -> ~1–2 mm under ~3.5 kN at mid
    rho: float = 2500.0    # density (kg/m^3)
    A: float = 1.0         # area (m^2)
    cR: float = 0.01       # Rayleigh mass coefficient
    cK: float = 0.0        # Rayleigh stiffness coefficient
    n_elem: int = 40

class EulerBernoulliBeam:
    def __init__(self, p: BeamParams):
        self.p = p
        self.L = p.L
        self.n_elem = p.n_elem
        self.elem_length = self.L / self.n_elem
        self.n_nodes = self.n_elem + 1
        self.n_dof = 2 * self.n_nodes  # w, theta per node

        # Assemble M, K (consistent mass)
        self.M = np.zeros((self.n_dof, self.n_dof))
        self.K = np.zeros((self.n_dof, self.n_dof))

        Le = self.elem_length
        me = (p.rho * p.A * Le / 420.0) * np.array([
            [156,   22*Le,   54,   -13*Le],
            [22*Le, 4*Le**2, 13*Le, -3*Le**2],
            [54,    13*Le,   156,  -22*Le],
            [-13*Le,-3*Le**2,-22*Le, 4*Le**2]
        ])
        ke = (p.E * p.I / Le**3) * np.array([
            [12,   6*Le,  -12,   6*Le],
            [6*Le, 4*Le**2, -6*Le, 2*Le**2],
            [-12, -6*Le,  12,  -6*Le],
            [6*Le, 2*Le**2, -6*Le, 4*Le**2]
        ])

        for e in range(self.n_elem):
            dofs = [2*e, 2*e+1, 2*e+2, 2*e+3]
            self.M[np.ix_(dofs, dofs)] += me
            self.K[np.ix_(dofs, dofs)] += ke

        # Rayleigh damping
        self.C = p.cR * self.M + p.cK * self.K

        # State
        self.u = np.zeros(self.n_dof)
        self.v = np.zeros(self.n_dof)
        self.a = np.zeros(self.n_dof)

    def get_displacement_at_position(self, x: float) -> float:
        if x < 0.0 or x > self.L:
            return 0.0
        e = min(int(x / self.elem_length), self.n_elem - 1)
        xi = (x - e*self.elem_length) / self.elem_length
        N1 = 1 - 3*xi**2 + 2*xi**3
        N2 = self.elem_length * (xi - 2*xi**2 + xi**3)
        N3 = 3*xi**2 - 2*xi**3
        N4 = self.elem_length * (-xi**2 + xi**3)
        dofs = [2*e, 2*e+1, 2*e+2, 2*e+3]
        u_elem = self.u[dofs]
        return float(N1*u_elem[0] + N2*u_elem[1] + N3*u_elem[2] + N4*u_elem[3])

    def get_deflection_shape(self, n_points=200):
        x = np.linspace(0.0, self.L, n_points)
        w = np.array([self.get_displacement_at_position(xi) for xi in x])
        return x, w

    def apply_point_load(self, x: float, force: float):
        F = np.zeros(self.n_dof)
        if x < 0.0 or x > self.L:
            return F
        e = min(int(x / self.elem_length), self.n_elem - 1)
        xi = (x - e*self.elem_length) / self.elem_length
        N1 = 1 - 3*xi**2 + 2*xi**3
        N2 = self.elem_length * (xi - 2*xi**2 + xi**3)
        N3 = 3*xi**2 - 2*xi**3
        N4 = self.elem_length * (-xi**2 + xi**3)
        dofs = [2*e, 2*e+1, 2*e+2, 2*e+3]
        F[dofs[0]] = N1 * force
        F[dofs[1]] = N2 * force
        F[dofs[2]] = N3 * force
        F[dofs[3]] = N4 * force
        return F

    def step_newmark(self, dt: float, F_ext: np.ndarray):
        beta = 0.25
        gamma = 0.5

        u_pred = self.u + dt*self.v + (0.5 - beta)*dt**2*self.a
        v_pred = self.v + (1.0 - gamma)*dt*self.a

        K_eff = self.M + gamma*dt*self.C + beta*dt**2*self.K
        F_eff = F_ext - self.C @ v_pred - self.K @ u_pred

        # Enforce simply-supported BCs directly in the linear system
        bc_dofs = [0, self.n_dof - 2]  # displacement DOFs at both ends
        for dof in bc_dofs:
            K_eff[dof, :] = 0.0
            K_eff[:, dof] = 0.0
            K_eff[dof, dof] = 1.0
            F_eff[dof] = 0.0

        self.a = np.linalg.solve(K_eff, F_eff)
        self.u = u_pred + beta*dt**2*self.a
        self.v = v_pred + gamma*dt*self.a


# ------------------------------
# Road profile (bump / pothole / sin)
# ------------------------------
@dataclass
class RoadProfile:
    kind: str = "none"    # "none" | "bump" | "pothole" | "sin"
    amp_mm: float = 10.0  # peak amplitude in mm (positive)
    length_m: float = 1.0 # physical length of bump/pothole (m)
    wavelength_m: float = 5.0 # for sinusoidal roughness (m)
    x0_m: float = 5.0     # center (bump/pothole), start for "sin"

    def z_and_dzdx(self, x: float) -> Tuple[float, float]:
        """Return (z_r [m], dz_r/dx) at longitudinal x (m). Positive down."""
        A = self.amp_mm / 1000.0  # to meters

        if self.kind == "bump":
            L = max(self.length_m, 1e-6)
            xi = (x - self.x0_m) / L
            if abs(xi) <= 0.5:
                s = 2.0*np.pi*(xi + 0.5)
                z = 0.5*A*(1.0 - np.cos(s))
                dzdx = 0.5*A*(2.0*np.pi/L)*np.sin(s)
            else:
                z, dzdx = 0.0, 0.0
            return z, dzdx

        if self.kind == "pothole":
            L = max(self.length_m, 1e-6)
            xi = (x - self.x0_m) / L
            if abs(xi) <= 0.5:
                s = 2.0*np.pi*(xi + 0.5)
                z = -0.5*A*(1.0 - np.cos(s))
                dzdx = -0.5*A*(2.0*np.pi/L)*np.sin(s)
            else:
                z, dzdx = 0.0, 0.0
            return z, dzdx

        if self.kind == "sin":
            L = max(self.wavelength_m, 1e-6)
            if x >= self.x0_m:
                s = 2.0*np.pi*(x - self.x0_m)/L
                z = A*np.sin(s)
                dzdx = A*(2.0*np.pi/L)*np.cos(s)
            else:
                z, dzdx = 0.0, 0.0
            return z, dzdx

        return 0.0, 0.0  # none


# ------------------------------
# Co-simulation driver
# ------------------------------
class BridgeVehicleCoSimulation:
    def __init__(self, bridge: EulerBernoulliBeam, vehicle: QuarterCarFMU,
                 dt: float = 1e-3, road: Optional[RoadProfile] = None):
        self.bridge = bridge
        self.vehicle = vehicle
        self.dt = float(dt)
        self.time = 0.0
        self.road = road or RoadProfile(kind="none")
        self.history = {
            'time': [], 'vehicle_position': [], 'contact_force': [],
            'bridge_displacement_mid': [], 'bridge_displacement_contact': [],
            'sprung_mass_disp': [], 'unsprung_mass_disp': [], 'sprung_mass_accel': [],
        }

    def on_bridge(self):
        return 0.0 <= self.vehicle.position <= self.bridge.L

    def run(self, duration: float, save_every=50):
        n_steps = int(duration / self.dt)
        for step in range(n_steps):
            xw = self.vehicle.position
            z_r_road, dzdx = self.road.z_and_dzdx(xw)
            v_r_road = dzdx * self.vehicle.velocity

            if self.on_bridge():
                w_bridge = self.bridge.get_displacement_at_position(xw)
                z_r = w_bridge + z_r_road
                v_r = 0.0 + v_r_road
            else:
                z_r, v_r = z_r_road, v_r_road

            self.vehicle.set_input(z_r, v_r)
            self.vehicle.step_rk4(self.dt)

            out = self.vehicle.outputs()
            F_total = out["contact_force_total"]  # include static quarter weight

            if self.on_bridge():
                F = self.bridge.apply_point_load(xw, F_total)
            else:
                F = np.zeros(self.bridge.n_dof)

            self.bridge.step_newmark(self.dt, F)

            if step % save_every == 0:
                self.history['time'].append(self.time)
                self.history['vehicle_position'].append(self.vehicle.position)
                self.history['contact_force'].append(F_total)
                self.history['bridge_displacement_mid'].append(
                    self.bridge.get_displacement_at_position(self.bridge.L/2)
                )
                self.history['bridge_displacement_contact'].append(
                    self.bridge.get_displacement_at_position(xw) if self.on_bridge() else 0.0
                )
                self.history['sprung_mass_disp'].append(self.vehicle.state[0])
                self.history['unsprung_mass_disp'].append(self.vehicle.state[1])
                a_s = self.vehicle.derivatives(0.0, self.vehicle.state)[2]
                self.history['sprung_mass_accel'].append(a_s)

            self.vehicle.position += self.vehicle.velocity * self.dt
            self.time += self.dt


# ------------------------------
# Plot helper
# ------------------------------
def make_plots(cosim: BridgeVehicleCoSimulation, bridge: EulerBernoulliBeam):
    t = np.array(cosim.history['time'])
    pos = np.array(cosim.history['vehicle_position'])

    fig = plt.figure(figsize=(15, 9))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # 1) Longitudinal position
    ax1 = plt.subplot(3, 2, 1)
    ax1.plot(t, pos, label='Vehicle')
    ax1.axhline(0.0, ls='--', lw=1, color='gray')
    ax1.axhline(bridge.L, ls='--', lw=1, color='gray')
    ax1.set_title('Vehicle Position (Longitudinal Travel)')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Horizontal Position (m)')
    ax1.grid(True, alpha=0.3)

    # 2) Contact force (TOTAL)
    ax2 = plt.subplot(3, 2, 2)
    ax2.plot(t, np.array(cosim.history['contact_force'])/1000.0)
    ax2.set_title('Contact Force (Vehicle-Bridge)')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Force (kN)')
    ax2.grid(True, alpha=0.3)

    # 3) Mid-span deflection
    ax3 = plt.subplot(3, 2, 3)
    ax3.plot(t, np.array(cosim.history['bridge_displacement_mid'])*1000)
    ax3.set_title('Bridge Mid-Span Displacement')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Displacement (mm)')
    ax3.grid(True, alpha=0.3)

    # 4) Vehicle displacements (relative)
    ax4 = plt.subplot(3, 2, 4)
    zs = np.array(cosim.history['sprung_mass_disp'])
    zu = np.array(cosim.history['unsprung_mass_disp'])
    zs -= zs[0]; zu -= zu[0]
    ax4.plot(t, zs*1000, label='Sprung mass (body)')
    ax4.plot(t, zu*1000, label='Unsprung mass (wheel)')
    ax4.plot(t, np.array(cosim.history['bridge_displacement_contact'])*1000, 'g--', label='Bridge at contact')
    ax4.set_title('Vehicle Displacements (Relative to Equilibrium)')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Relative Displacement (mm)')
    ax4.legend(); ax4.grid(True, alpha=0.3)

    # 5) Sprung acceleration
    ax5 = plt.subplot(3, 2, 5)
    ax5.plot(t, cosim.history['sprung_mass_accel'])
    ax5.set_title('Sprung Mass Acceleration (Ride Comfort)')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Acceleration (m/s²)')
    ax5.grid(True, alpha=0.3)

    # 6) Current bridge shape
    ax6 = plt.subplot(3, 2, 6)
    x = np.linspace(0.0, bridge.L, 200)
    w = np.array([bridge.get_displacement_at_position(xi) for xi in x])
    ax6.plot(x, w*1000, label='Current')
    ax6.set_title('Bridge Deflection Profile (current)')
    ax6.set_xlabel('Position (m)')
    ax6.set_ylabel('Displacement (mm)')
    ax6.grid(True, alpha=0.3)

    plt.show()


# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":
    # Vehicle
    veh_params = QuarterCarParams()
    veh = QuarterCarFMU(veh_params, velocity=15.0)
    veh.position = -5.0  # start 5 m before left support

    # Bridge (I tuned for ~1–2 mm mid-span)
    beam_p = BeamParams(I=0.045)
    bridge = EulerBernoulliBeam(beam_p)

    # Pick ONE road profile:
    # road = RoadProfile(kind="none")
    # road = RoadProfile(kind="bump", amp_mm=15, length_m=1.0, x0_m=8.0)
    road = RoadProfile(kind="pothole", amp_mm=15, length_m=1.0, x0_m=8.0)
    # road = RoadProfile(kind="sin", amp_mm=3, wavelength_m=6.0, x0_m=0.0)

    # Co-simulation
    cosim = BridgeVehicleCoSimulation(bridge, veh, dt=1e-3, road=road)
    total_time = (beam_p.L + 10.0) / veh.velocity  # enter, cross, exit
    cosim.run(total_time, save_every=20)

    # Plots
    make_plots(cosim, bridge)
