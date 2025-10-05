What is being simulated
-----------------------
This model demonstrates a coupled simulation of a vehicle (quarter car model) moving across a flexible bridge modeled with Euler–Bernoulli beam finite elements. 

- The vehicle is a 2-DOF quarter car (sprung and unsprung masses) represented as an FMU created by `create_quarter_car_fmu.py`.
- The bridge is a simply supported beam discretized into Hermite beam elements and solved with Newmark-β integration and Rayleigh damping.
- The interaction is bidirectional:
  * The vehicle applies a dynamic contact force on the bridge.
  * The bridge displacement at the contact point is fed back to the vehicle.
- Road inputs such as bumps, potholes, or sinusoidal roughness can be added on top of the bridge deflection.

The simulation illustrates:
- Bridge mid-span deflection (tuned to ~1–2 mm under vehicle load),
- Vehicle ride response (sprung vs unsprung displacements),
- Contact force variations at the wheel–bridge interface,
- Ride comfort via sprung mass acceleration.

Results are visualized as:
- Vehicle position vs time,
- Contact force vs time,
- Bridge mid-span displacement,
- Vehicle body and wheel displacements relative to equilibrium,
- Sprung mass acceleration,
- Bridge deflection shape at key times.

This setup highlights how co-simulation enables coupling of structural FE solvers with vehicle dynamics FMUs.

Steps to run the model
----------------------

1. Requirements
   - Python 3.8+
   - Install dependencies:
     pip install numpy matplotlib

2. Files required
   - create_quarter_car_fmu.py (creates the quarter car FMU)
   - bridge_fem_simulation.py (bridge model and co-simulation driver)

   Keep both files in the same folder.

3. Run the simulation
   a) First generate the FMU:
      python create_quarter_car_fmu.py

   b) Then run the coupled bridge–vehicle simulation:
      python bridge_fem_simulation.py

4. View results
   - Vehicle trajectory across the bridge,
   - Contact force applied to the bridge,
   - Bridge displacement (mid-span and at contact point),
   - Vehicle sprung/unsprung displacements and acceleration,
   - Bridge deflection profiles at entry, mid-span, and exit.

5. Adjust parameters
   - Vehicle speed: set `velocity` in create_quarter_car_fmu.py
   - Road profile: choose `RoadProfile(kind="none"|"bump"|"pothole"|"sin")` in bridge_fem_simulation.py
   - Bridge stiffness: adjust `I` in BeamParams for desired deflection (default tuned for ~1–2 mm)
   - Damping: edit `cR` (Rayleigh damping mass term) or `cK` (stiffness term).
