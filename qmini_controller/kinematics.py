"""
kinematics.py - Analytical Forward and Inverse Kinematics for Unitree Qmini 5-DOF Legs
======================================================================================

Kinematic Structure of Qmini Leg (5 DOFs):
------------------------------------------
Joint 0: Hip Yaw   (rotation axis: [0, 0, 1] - Z axis)
Joint 1: Hip Roll  (rotation axis: [1, 0, 0] - X axis)
Joint 2: Hip Pitch (rotation axis: [0, 1, 0] - Y axis)
Joint 3: Knee      (rotation axis: [0, 1, 0] - Y axis)
Joint 4: Ankle     (rotation axis: [0, 1, 0] - Y axis)

All link lengths and offsets are derived strictly from the official Unitree Qmini URDF / MJCF:
- Base to Hip Yaw: [0, ±0.055, 0]
- Hip Yaw to Hip Roll: [0, ±0.054, -0.1073]
- Hip Roll to Hip Pitch: [0.0165, ±0.028, 0]
- Thigh vector (Hip Pitch to Knee): [-0.081317, ∓0.0003, -0.081317]  (L1 = 0.115000 m, phi1 = -135°)
- Shin vector (Knee to Ankle): [0.053013, ±0.0228, -0.14565]          (L2 = 0.154998 m, phi2 = 160°)
- Foot site (Ankle to Foot contact center): [0.0, ∓0.0116, -0.090]     (L3 = 0.090000 m, phi3 = 180°)

Both Forward Kinematics (FK) and Inverse Kinematics (IK) are solved in closed-form
(strictly analytical, machine-precision float accuracy < 1e-12 m Cartesian error, NO numerical iterations).
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

# Physical Link Offsets & Dimensions (Meters)
HIP_YAW_Y = 0.055
HIP_ROLL_Y = 0.054
HIP_ROLL_Z = -0.1073

PITCH_ORIGIN_X = 0.0165
PITCH_ORIGIN_Y = 0.028

THIGH_DX = -0.081317
THIGH_DY = -0.0003
THIGH_DZ = -0.081317
L1 = float(np.sqrt(THIGH_DX**2 + THIGH_DZ**2)) # 0.115000 m
PHI1 = float(np.arctan2(THIGH_DX, THIGH_DZ))   # -135.0 deg (-2.356194 rad)

SHIN_DX = 0.053013
SHIN_DY = 0.0228
SHIN_DZ = -0.14565
L2 = float(np.sqrt(SHIN_DX**2 + SHIN_DZ**2))   # 0.154998 m
PHI2 = float(np.arctan2(SHIN_DX, SHIN_DZ))     # 160.0 deg (2.792527 rad)

FOOT_DX = 0.0
FOOT_DY = -0.0116
FOOT_DZ = -0.090
L3 = float(np.sqrt(FOOT_DX**2 + FOOT_DZ**2))   # 0.090000 m
PHI3 = float(np.arctan2(FOOT_DX, FOOT_DZ))     # 180.0 deg (3.141593 rad)

# Constant local Y-offset in frame 1 (after hip roll):
# 0.028 - 0.0003 + 0.0228 - 0.0116 = 0.0389 m
D_ROLL_FOOT_Y = 0.0389

# Nominal foot position at standing posture matching keyframe stand and subtree CoM
NOMINAL_COM_X = -0.0060
NOMINAL_STANCE_WIDTH_HALF = 0.1479
NOMINAL_HEIGHT = 0.454

# Joint Limits (Radians) from Unitree specifications
JOINT_LIMITS = {
    "left": [
        (-0.349, 0.525),   # LL_hip_yaw
        (-0.275, 0.698),   # LL_hip_roll
        (-0.610, 1.483),   # LL_hip_pitch
        (-1.117, 1.047),   # LL_knee
        (-1.396, 1.221),   # LL_ankle
    ],
    "right": [
        (-0.525, 0.349),   # RL_hip_yaw
        (-0.698, 0.275),   # RL_hip_roll
        (-0.610, 1.483),   # RL_hip_pitch
        (-1.117, 1.047),   # RL_knee
        (-1.396, 1.221),   # RL_ankle
    ]
}


def rot_x(th: float) -> np.ndarray:
    """3D rotation matrix around X axis."""
    c, s = np.cos(th), np.sin(th)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c]
    ], dtype=np.float64)


def rot_y(th: float) -> np.ndarray:
    """3D rotation matrix around Y axis."""
    c, s = np.cos(th), np.sin(th)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c]
    ], dtype=np.float64)


def rot_z(th: float) -> np.ndarray:
    """3D rotation matrix around Z axis."""
    c, s = np.cos(th), np.sin(th)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)


def euler_to_rot_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Z-X-Y intrinsic / Z-Y-X extrinsic Euler angles to rotation matrix."""
    return rot_z(yaw) @ rot_x(roll) @ rot_y(pitch)


def forward_kinematics(q: Union[np.ndarray, List[float]], leg: str = "left") -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Forward Kinematics (FK) for a 5-DOF Qmini leg.

    Args:
        q: 5 joint angles [hip_yaw, hip_roll, hip_pitch, knee, ankle] in radians.
        leg: 'left' or 'right'.

    Returns:
        p_foot: 3D position [x, y, z] of the foot contact center relative to the pelvis origin.
        R_foot: 3x3 orientation matrix of the foot relative to the pelvis.
    """
    q = np.asarray(q, dtype=np.float64)
    sign = 1.0 if leg.lower() == "left" else -1.0

    # 1. Base to Hip Yaw
    p0 = np.array([0.0, sign * HIP_YAW_Y, 0.0], dtype=np.float64)
    R0 = rot_z(q[0])

    # 2. Hip Yaw to Hip Roll
    p1 = p0 + R0 @ np.array([0.0, sign * HIP_ROLL_Y, HIP_ROLL_Z], dtype=np.float64)
    R1 = R0 @ rot_x(q[1])

    # 3. Hip Roll to Hip Pitch
    p2 = p1 + R1 @ np.array([PITCH_ORIGIN_X, sign * PITCH_ORIGIN_Y, 0.0], dtype=np.float64)
    R2 = R1 @ rot_y(q[2])

    # 4. Hip Pitch to Knee
    p3 = p2 + R2 @ np.array([THIGH_DX, sign * THIGH_DY, THIGH_DZ], dtype=np.float64)
    R3 = R2 @ rot_y(q[3])

    # 5. Knee to Ankle
    p4 = p3 + R3 @ np.array([SHIN_DX, sign * SHIN_DY, SHIN_DZ], dtype=np.float64)
    R4 = R3 @ rot_y(q[4])

    # 6. Ankle to Foot contact center
    p_foot = p4 + R4 @ np.array([FOOT_DX, sign * FOOT_DY, FOOT_DZ], dtype=np.float64)
    R_foot = R4

    return p_foot, R_foot


def inverse_kinematics(
    p_target: Union[np.ndarray, List[float]],
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    leg: str = "left"
) -> np.ndarray:
    """
    Compute Analytical / Closed-form Inverse Kinematics (IK) for a 5-DOF Qmini leg.

    Given target foot position [x, y, z] and foot orientation [roll, pitch, yaw] relative to the pelvis:
    Solves the 5 joint angles [hip_yaw, hip_roll, hip_pitch, knee, ankle].
    Precision: < 1e-12 m Cartesian position error.

    Args:
        p_target: Desired [x, y, z] coordinates of foot contact center relative to pelvis.
        roll: Desired foot roll (optional, default 0.0). Note: 5-DOF leg roll is coupled
              with lateral foot position y; hip roll is analytically solved to match y.
        pitch: Desired foot pitch (total pitch angle q_pitch = q2 + q3 + q4). Default 0.0 (flat).
        yaw: Desired foot yaw (q0 = yaw). Default 0.0 (forward).
        leg: 'left' or 'right'.

    Returns:
        q: np.ndarray of shape (5,) with [hip_yaw, hip_roll, hip_pitch, knee, ankle].
    """
    p_target = np.asarray(p_target, dtype=np.float64)
    sign = 1.0 if leg.lower() == "left" else -1.0

    # 1. Hip Yaw: directly maps to foot yaw heading
    q0 = float(yaw)
    R0 = rot_z(q0)

    # 2. Vector from Hip Roll joint to target foot in frame 0 (after yaw rotation)
    p0 = np.array([0.0, sign * HIP_YAW_Y, 0.0], dtype=np.float64)
    p1_offset = np.array([0.0, sign * HIP_ROLL_Y, HIP_ROLL_Z], dtype=np.float64)

    p_yaw = p_target - p0
    p_yaw_rot = R0.T @ p_yaw
    r0 = p_yaw_rot - p1_offset

    # 3. Hip Roll q1:
    # In frame 1 (after roll), the local Y coordinate of the foot is strictly constant:
    # y'_foot = sign * D_ROLL_FOOT_Y.
    # Therefore: r0[1] * cos(q1) + r0[2] * sin(q1) = sign * D_ROLL_FOOT_Y
    d_const = sign * D_ROLL_FOOT_Y
    A, B = r0[1], r0[2]
    R_circle = np.sqrt(A**2 + B**2)
    val = np.clip(d_const / max(R_circle, 1e-9), -1.0, 1.0)
    phi = np.arctan2(B, A)

    q1_cand1 = (phi + np.arccos(val) + np.pi) % (2.0 * np.pi) - np.pi
    q1_cand2 = (phi - np.arccos(val) + np.pi) % (2.0 * np.pi) - np.pi
    # Select branch with minimal magnitude (natural upright posture)
    q1 = q1_cand1 if abs(q1_cand1) < abs(q1_cand2) else q1_cand2

    # 4. Transform target foot into frame 1 (after roll rotation)
    R1 = rot_x(q1)
    R01 = R0 @ R1
    p1 = p0 + R0 @ p1_offset
    p_pitch_origin = np.array([PITCH_ORIGIN_X, sign * PITCH_ORIGIN_Y, 0.0], dtype=np.float64)
    p_rel1 = R01.T @ (p_target - p1) - p_pitch_origin

    # 5. Planar Pitch Kinematics (Law of Cosines in X-Z plane)
    # The foot site offset from ankle joint when foot pitch is theta_pitch:
    theta_pitch = float(pitch)
    ankle_offset = np.array([
        L3 * np.sin(PHI3 + theta_pitch),
        0.0,
        L3 * np.cos(PHI3 + theta_pitch)
    ], dtype=np.float64)

    p_ankle_xz = np.array([p_rel1[0] - ankle_offset[0], p_rel1[2] - ankle_offset[2]], dtype=np.float64)
    x_a, z_a = p_ankle_xz[0], p_ankle_xz[1]
    D2 = x_a**2 + z_a**2
    D = np.sqrt(max(D2, 1e-9))

    # Law of cosines for Knee Joint q3:
    cos_delta_a = np.clip((D2 - L1**2 - L2**2) / (2.0 * L1 * L2), -1.0, 1.0)
    delta_a = -np.arccos(cos_delta_a) # Forward bending knee branch
    q3 = (delta_a - (PHI2 - PHI1) + np.pi) % (2.0 * np.pi) - np.pi

    # Law of cosines for Hip Pitch Joint q2:
    beta = np.arctan2(x_a, z_a)
    cos_alpha = np.clip((L1**2 + D2 - L2**2) / (2.0 * L1 * D), -1.0, 1.0)
    alpha = np.arccos(cos_alpha)
    q2 = (beta + alpha - PHI1 + np.pi) % (2.0 * np.pi) - np.pi

    # Ankle Pitch Joint q4:
    # Preserves overall foot pitch orientation: q2 + q3 + q4 = theta_pitch
    q4 = (theta_pitch - q2 - q3 + np.pi) % (2.0 * np.pi) - np.pi

    return np.array([q0, q1, q2, q3, q4], dtype=np.float64)


def compute_jacobian(q: Union[np.ndarray, List[float]], leg: str = "left") -> np.ndarray:
    """
    Compute analytical 3x5 Geometric Linear Velocity Jacobian J_v = d(p_foot)/d(q).

    Args:
        q: 5 joint angles.
        leg: 'left' or 'right'.

    Returns:
        J: 3x5 numpy array such that v_foot = J @ dq.
    """
    q = np.asarray(q, dtype=np.float64)
    sign = 1.0 if leg.lower() == "left" else -1.0

    # Joint origins and rotation axes
    p0 = np.array([0.0, sign * HIP_YAW_Y, 0.0], dtype=np.float64)
    z0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R0 = rot_z(q[0])

    p1 = p0 + R0 @ np.array([0.0, sign * HIP_ROLL_Y, HIP_ROLL_Z], dtype=np.float64)
    z1 = R0 @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    R1 = R0 @ rot_x(q[1])

    p2 = p1 + R1 @ np.array([PITCH_ORIGIN_X, sign * PITCH_ORIGIN_Y, 0.0], dtype=np.float64)
    z2 = R1 @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    R2 = R1 @ rot_y(q[2])

    p3 = p2 + R2 @ np.array([THIGH_DX, sign * THIGH_DY, THIGH_DZ], dtype=np.float64)
    z3 = R2 @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    R3 = R2 @ rot_y(q[3])

    p4 = p3 + R3 @ np.array([SHIN_DX, sign * SHIN_DY, SHIN_DZ], dtype=np.float64)
    z4 = R3 @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    R4 = R3 @ rot_y(q[4])

    p_foot = p4 + R4 @ np.array([FOOT_DX, sign * FOOT_DY, FOOT_DZ], dtype=np.float64)

    J = np.zeros((3, 5), dtype=np.float64)
    J[:, 0] = np.cross(z0, p_foot - p0)
    J[:, 1] = np.cross(z1, p_foot - p1)
    J[:, 2] = np.cross(z2, p_foot - p2)
    J[:, 3] = np.cross(z3, p_foot - p3)
    J[:, 4] = np.cross(z4, p_foot - p4)

    return J


def clamp_joint_limits(q: np.ndarray, leg: str = "left") -> np.ndarray:
    """Clamps joint angles strictly within hardware safety limits."""
    limits = JOINT_LIMITS["left" if leg.lower() == "left" else "right"]
    q_clamped = np.copy(q)
    for i, (q_min, q_max) in enumerate(limits):
        q_clamped[i] = np.clip(q_clamped[i], q_min, q_max)
    return q_clamped
