"""
qmini_controller - Standalone Classical Bipedal Control Algorithm Package for Unitree Qmini
===========================================================================================

Classical Robotics Algorithms (NO Reinforcement Learning):
- Analytical Closed-Form 5-DOF Leg Kinematics (FK & IK)
- LIPM-Based Bipedal Locomotion with DSP/SSP and 3D Cycloid Foot Trajectory
- Active Disturbance Rejection with IMU State Feedback (Ankle Strategy, Torso Leveling, Capture Point)
- High-Performance Joint-Space PD with GO-M8010-6 Torque Limiting

Quickstart:
    from qmini_controller import QminiClassicalController

    controller = QminiClassicalController(dt=0.002)
    controller.set_command(vx=0.1, vy=0.0, vyaw=0.0, height=0.454, mode="walk")
    torques, debug_info = controller.update(t, base_pos, base_euler, base_lin_vel, base_ang_vel, q_act, dq_act, contacts)
"""

from .kinematics import (
    forward_kinematics,
    inverse_kinematics,
    compute_jacobian,
    clamp_joint_limits,
    rot_x,
    rot_y,
    rot_z,
    euler_to_rot_mat,
    NOMINAL_HEIGHT,
    NOMINAL_COM_X,
    NOMINAL_STANCE_WIDTH_HALF,
    JOINT_LIMITS,
)
from .gait_generator import GaitGenerator
from .balance_controller import BalanceController
from .controller import (
    QminiClassicalController,
    JOINT_NAMES,
    TORQUE_LIMIT_NM,
    DEFAULT_KP,
    DEFAULT_KD,
)

__version__ = "1.0.0"
__all__ = [
    "QminiClassicalController",
    "GaitGenerator",
    "BalanceController",
    "forward_kinematics",
    "inverse_kinematics",
    "compute_jacobian",
    "clamp_joint_limits",
    "rot_x",
    "rot_y",
    "rot_z",
    "euler_to_rot_mat",
    "JOINT_NAMES",
    "TORQUE_LIMIT_NM",
    "DEFAULT_KP",
    "DEFAULT_KD",
    "NOMINAL_HEIGHT",
    "NOMINAL_COM_X",
    "NOMINAL_STANCE_WIDTH_HALF",
    "JOINT_LIMITS",
]
