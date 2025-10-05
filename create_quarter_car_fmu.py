"""
Quarter-car FMU-like model in RELATIVE coordinates (about static equilibrium).

- No explicit ±m*g in the EOM.
- 'contact_force_dynamic' is the dynamic increment (zero at equilibrium).
- 'contact_force_total' = (m_s + m_u) * g + contact_force_dynamic
  Use this total when the wheel is on the bridge.
"""

from dataclasses import dataclass
import numpy as np


# ------------------------------
# Parameters
# ------------------------------
@dataclass
class QuarterCarParams:
    m_s: float = 320.0      # Sprung mass (kg)
    m_u: float = 40.0       # Unsprung mass (kg)
    k_s: float = 16000.0    # Suspension stiffness (N/m)
    c_s: float = 1000.0     # Suspension damping (N·s/m)
    k_t: float = 190000.0   # Tire stiffness (N/m)
    c_t: float = 50.0       # Tire damping (N·s/m)
    g: float = 9.81         # Gravity (m/s^2)  (used only for total contact load)


# ------------------------------
# FMU-like quarter-car
# ------------------------------
class QuarterCarFMU:
    """2-DOF quarter car in relative coordinates.

    States: [z_s, z_u, v_s, v_u] (downward +), all relative to static equilibrium.
    Input: road_displacement (z_r) and its velocity (v_r), downward +.
    """

    def __init__(self, params: QuarterCarParams, velocity: float = 15.0):
        self.params = params
        self.state = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)  # [z_s, z_u, v_s, v_u]
        self.road_displacement = 0.0
        self.road_velocity = 0.0
        self.contact_force_dynamic = 0.0  # dynamic increment only
        self.velocity = float(velocity)   # longitudinal speed (m/s)
        self.position = 0.0               # longitudinal position (m)

    # ---- I/O ----
    def set_input(self, road_disp: float, road_vel: float = 0.0):
        self.road_displacement = float(road_disp)
        self.road_velocity = float(road_vel)

    # ---- Dynamics ----
    def derivatives(self, t, state):
        p = self.params
        z_s, z_u, v_s, v_u = state
        z_r = self.road_displacement
        v_r = self.road_velocity

        # Spring-damper forces (down +)
        F_s = p.k_s * (z_s - z_u) + p.c_s * (v_s - v_u)          # suspension
        F_t = p.k_t * (z_u - z_r) + p.c_t * (v_u - v_r)          # tire

        # Relative-coordinate EOM (no ±m*g)
        a_s = (-F_s) / p.m_s
        a_u = (F_s - F_t) / p.m_u

        # Store dynamic part of contact force (force on bridge due to deviation)
        self.contact_force_dynamic = F_t

        return np.array([v_s, v_u, a_s, a_u], dtype=float)

    def step_rk4(self, dt: float):
        s = self.state
        k1 = self.derivatives(0.0, s)
        k2 = self.derivatives(0.0, s + 0.5 * dt * k1)
        k3 = self.derivatives(0.0, s + 0.5 * dt * k2)
        k4 = self.derivatives(0.0, s + dt * k3)
        self.state = s + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    # ---- Outputs ----
    def contact_force_total(self) -> float:
        """Downward force applied to the bridge when on the span."""
        return (self.params.m_s + self.params.m_u) * self.params.g + self.contact_force_dynamic

    def outputs(self):
        return {
            "z_s": self.state[0],
            "z_u": self.state[1],
            "v_s": self.state[2],
            "v_u": self.state[3],
            "contact_force_dynamic": self.contact_force_dynamic,
            "contact_force_total": self.contact_force_total(),
            "road": self.road_displacement,
        }


if __name__ == "__main__":
    p = QuarterCarParams()
    fmu = QuarterCarFMU(p, velocity=15.0)
    print("QuarterCarFMU created. Params:", p)
    print("Initial state:", fmu.state)
