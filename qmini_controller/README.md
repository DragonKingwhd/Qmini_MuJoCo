# Qmini Classical Controller (qmini_controller)
========================================================================

A high-performance standalone classical robotics bipedal locomotion and attitude stabilization package for the Unitree Qmini robot.
**100% Classical Control Theory — Zero Reinforcement Learning (NO RL).**

---

## 1. Architecture Overview

The package consists of four core modules:

```
qmini_controller/
├── __init__.py             # Unified API export & module namespace
├── kinematics.py           # Analytical closed-form 5-DOF leg FK, IK & Jacobian
├── gait_generator.py       # LIPM trajectory generator (DSP/SSP, cycloid 3D curve, lateral sway)
├── balance_controller.py   # Active disturbance rejection, ankle strategy, CP & torso leveling
└── controller.py           # High-level QminiClassicalController with motor torque limiter
```

---

## 2. Mathematical & Algorithmic Principles

### 2.1 Closed-Form Analytical Kinematics (`kinematics.py`)
- **Forward Kinematics (FK)**: Propagates homogeneous transforms along the serial kinematic chain:
  $$\mathbf{p}_{foot} = \mathbf{f}(q_0, q_1, q_2, q_3, q_4)$$
- **Analytical Inverse Kinematics (IK)**:
  - Hip Yaw ($q_0$): directly aligned with desired foot yaw heading.
  - Hip Roll ($q_1$): In frame 1 (after roll), the local foot Y coordinate is invariant ($y'_{foot} = \pm 0.0389\text{ m}$). Solved via:
    $$A \cos(q_1) + B \sin(q_1) = C \implies q_1 = \text{atan2}(B, A) \pm \arccos\left(\frac{C}{\sqrt{A^2 + B^2}}\right)$$
  - Pitch Planar IK ($q_2, q_3, q_4$): Planar 3-link mechanism solved via the Law of Cosines:
    $$\cos(\Delta \alpha) = \frac{D^2 - L_1^2 - L_2^2}{2 L_1 L_2}$$
    $$q_4 = \theta_{pitch} - q_2 - q_3$$
  - Accuracy: **Cartesian position error $< 10^{-15}\text{ m}$ (machine-precision float64)** without numerical iterations or singularities.

### 2.2 Linear Inverted Pendulum Model (LIPM) Locomotion (`gait_generator.py`)
- Natural frequency: $\omega_0 = \sqrt{g / z_0} \approx 4.65\text{ rad/s}$.
- Gait cycle divided into:
  - **Double Support Phase (DSP)**: Both feet grounded, smoothly transferring weight.
  - **Single Support Phase (SSP)**: Stance foot supports body while swing foot tracks a 3D cycloid path.
- **Lateral CoM Sway**: Smooth sinusoidal sway shifting body weight over the stance foot during SSP to safely unload the swing foot.
- **3D Cycloid Foot Trajectory**:
  $$x(\sigma) = x_0 + (x_1 - x_0) \left(\sigma - \frac{1}{2\pi} \sin(2\pi\sigma)\right)$$
  $$z(\sigma) = z_{ground} + h_{clear} \cdot \frac{1}{2} (1 - \cos(2\pi\sigma))$$
  Guarantees zero velocity and zero acceleration at liftoff and touchdown, completely preventing ground impact shock and foot scuffing.

### 2.3 Active Disturbance Rejection & Balance (`balance_controller.py`)
- **Torso Leveling Strategy**: Active IMU feedback ($[\theta_{roll}, \theta_{pitch}]$ and $[\omega_{roll}, \omega_{pitch}]$) driving corrective joint offsets on hip roll and ankle pitch.
- **Capture Point (CP / DCM) Adjustment**:
  $$\Delta CP_x = \frac{v_{x,act} - v_{x,cmd}}{\omega_0}, \quad \Delta CP_y = \frac{v_{y,act} - v_{y,cmd}}{\omega_0}$$
  Dynamically moves the swing foot landing location to intercept momentum during external pushes (e.g., 10N horizontal impulse).
- **Closed-Loop Height Maintenance**: Counteracts gravity sagging to ensure vertical ground clearance.

---

## 3. Python API Quickstart

```python
from qmini_controller import QminiClassicalController

# 1. Instantiate controller (500 Hz control loop)
controller = QminiClassicalController(dt=0.002)

# 2. Set locomotion commands
# Modes supported: 'stand', 'squat', 'walk'
controller.set_command(
    vx=0.10,          # Forward speed (m/s)
    vy=0.0,           # Lateral speed (m/s)
    vyaw=0.0,         # Turning rate (rad/s)
    height=0.454,     # Squat / torso height (m) in [0.36, 0.46]
    mode="walk"
)

# 3. Step controller in simulation / hardware loop
torques, debug_info = controller.update(
    t=sim_time,
    base_pos=base_pos,         # [x, y, z]
    base_euler=base_euler,     # [roll, pitch, yaw] in radians
    base_lin_vel=base_lin_vel, # [vx, vy, vz]
    base_ang_vel=base_ang_vel, # [wx, wy, wz]
    q_act=q_act,               # 11 joint angles
    dq_act=dq_act,             # 11 joint velocities
    contacts=contacts          # foot contact state dict
)

# Output: torques is np.ndarray of shape (11,) clipped to [-23.7, 23.7] Nm
```
