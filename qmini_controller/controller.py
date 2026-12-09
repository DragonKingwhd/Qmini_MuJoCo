"""
controller.py - Unified Classical Bipedal Locomotion and Balance Controller for Qmini
====================================================================================

Exports:
    QminiClassicalController: Unified controller integrating Kinematics, Gait Generation,
                              Active Disturbance Rejection, and Hardware Torque Protection.
    100% Classical Control (NO Reinforcement Learning).
"""

from typing import Dict, Any, Tuple, Optional, Union, List
import numpy as np

from .kinematics import (
    forward_kinematics,
    inverse_kinematics,
    compute_jacobian,
    clamp_joint_limits,
    NOMINAL_HEIGHT,
    NOMINAL_COM_X,
    NOMINAL_STANCE_WIDTH_HALF,
)
from .gait_generator import GaitGenerator
from .balance_controller import BalanceController

# Hardware torque rating for Unitree GO-M8010-6 actuator (Peak 23.7 Nm)
TORQUE_LIMIT_NM = 23.7

# Joint order mapping
JOINT_NAMES = [
    # Left leg (0..4)
    "LL_hip_yaw", "LL_hip_roll", "LL_hip_pitch", "LL_knee", "LL_ankle",
    # Right leg (5..9)
    "RL_hip_yaw", "RL_hip_roll", "RL_hip_pitch", "RL_knee", "RL_ankle",
    # Head (10)
    "head_yaw"
]

# Tuned high-performance joint space PD control parameters
DEFAULT_KP = np.array([
    85.0, 100.0, 110.0, 110.0, 85.0,   # Left leg
    85.0, 100.0, 110.0, 110.0, 85.0,   # Right leg
    30.0                               # Head
], dtype=np.float64)

DEFAULT_KD = np.array([
    3.5, 4.0, 4.5, 4.5, 3.5,           # Left leg
    3.5, 4.0, 4.5, 4.5, 3.5,           # Right leg
    1.0                                # Head
], dtype=np.float64)


class QminiClassicalController:
    """
    Unified Classical Bipedal Controller for Unitree Qmini.

    Clean API:
        controller = QminiClassicalController(dt=0.002)
        controller.set_command(vx=0.0, vy=0.0, vyaw=0.0, height=0.454, mode="walk"|"squat"|"stand"|"turn")
        torques, debug_info = controller.update(t, base_pos, base_euler, base_lin_vel, base_ang_vel, q_act, dq_act, contacts)
    """

    def __init__(
        self,
        dt: float = 0.002,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
        torque_limit: float = TORQUE_LIMIT_NM,
        step_period: float = 0.28,
        step_height: float = 0.065,
    ):
        self.dt = float(dt)
        self.torque_limit = float(torque_limit)

        self.kp = np.array(kp if kp is not None else DEFAULT_KP, dtype=np.float64)
        self.kd = np.array(kd if kd is not None else DEFAULT_KD, dtype=np.float64)

        # Core sub-modules
        self.gait_generator = GaitGenerator(
            dt=self.dt,
            step_period=step_period,
            step_height=step_height,
            nominal_height=NOMINAL_HEIGHT,
        )
        self.balance_controller = BalanceController(
            dt=self.dt,
            nominal_height=NOMINAL_HEIGHT,
        )

        # State cache
        self.q_des = np.zeros(11, dtype=np.float64)
        self.dq_des = np.zeros(11, dtype=np.float64)
        self.last_q_des = np.zeros(11, dtype=np.float64)
        self.last_t = 0.0
        self.last_cp_x = 0.0
        self.last_cp_y = 0.0

        # Command targets
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_vyaw = 0.0
        self.target_height = NOMINAL_HEIGHT
        self.current_mode = "stand"

    def set_command(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        height: Optional[float] = None,
        mode: str = "walk"
    ):
        """
        Update controller command inputs.
        """
        self.target_vx = float(vx)
        self.target_vy = float(vy)
        self.target_vyaw = float(vyaw)
        if height is not None:
            self.target_height = float(np.clip(height, 0.36, 0.46))

        mode = mode.lower()
        if mode in ["stand", "squat", "walk", "turn"]:
            self.current_mode = mode

        self.gait_generator.set_command(
            vx=self.target_vx,
            vy=self.target_vy,
            vyaw=self.target_vyaw,
            height=self.target_height,
            mode=self.current_mode
        )

    def reset(self):
        """Reset internal gait and balance states."""
        self.gait_generator.reset()
        self.balance_controller.reset()
        self.last_t = 0.0
        self.q_des[:] = 0.0
        self.dq_des[:] = 0.0
        self.last_q_des[:] = 0.0
        self.last_cp_x = 0.0
        self.last_cp_y = 0.0

    def update(
        self,
        t: float,
        base_pos: Union[np.ndarray, List[float]],
        base_euler: Union[np.ndarray, List[float]],
        base_lin_vel: Union[np.ndarray, List[float]],
        base_ang_vel: Union[np.ndarray, List[float]],
        q_act: Union[np.ndarray, List[float]],
        dq_act: Union[np.ndarray, List[float]],
        contacts: Optional[Any] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Main classical control update step.
        """
        t = float(t)
        base_pos = np.asarray(base_pos, dtype=np.float64)
        base_euler = np.asarray(base_euler, dtype=np.float64)
        base_lin_vel = np.asarray(base_lin_vel, dtype=np.float64)
        base_ang_vel = np.asarray(base_ang_vel, dtype=np.float64)
        q_act = np.asarray(q_act, dtype=np.float64)
        dq_act = np.asarray(dq_act, dtype=np.float64)

        dt = self.dt if self.last_t <= 0.0 else max(t - self.last_t, 1e-4)
        self.last_t = t

        # Closed-loop height compensation offset
        z_err = self.target_height - float(base_pos[2])
        h_offset = float(np.clip(0.60 * z_err - 0.03 * float(base_lin_vel[2]), -0.010, 0.015))

        # 1. Single-pass Gait Generation (LIPM + Cycloid)
        gait_info = self.gait_generator.update(
            t=t,
            dt=dt,
            height_offset=h_offset,
            cp_offset_x=self.last_cp_x,
            cp_offset_y=self.last_cp_y,
        )

        left_pos = gait_info["left_pos"]
        right_pos = gait_info["right_pos"]
        yaw_l = gait_info["left_yaw"]
        yaw_r = gait_info["right_yaw"]
        stance_leg = gait_info.get("stance_leg", "double")
        sub_phase = gait_info.get("sub_phase", "dsp")
        roll_des = gait_info.get("roll_des", 0.0)

        # 2. Active Disturbance Rejection Feedback
        balance_info = self.balance_controller.compute(
            base_pos=base_pos,
            base_euler=base_euler,
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            target_height=self.target_height,
            target_vx=self.target_vx,
            target_vy=self.target_vy,
            target_vyaw=self.target_vyaw,
            roll_des=roll_des,
            mode=self.current_mode,
        )

        self.last_cp_x = balance_info["cp_offset_x"]
        self.last_cp_y = balance_info["cp_offset_y"]

        # 3. Closed-Form Analytical Inverse Kinematics
        q_left = inverse_kinematics(
            p_target=left_pos,
            pitch=0.0,
            yaw=yaw_l,
            leg="left"
        )
        q_right = inverse_kinematics(
            p_target=right_pos,
            pitch=0.0,
            yaw=yaw_r,
            leg="right"
        )

        # 4. Apply Active Balance Feedback Corrections to Joint Angles
        roll_corr = balance_info["roll_corr"]
        pitch_corr = balance_info["pitch_corr"]
        yaw_corr = balance_info.get("yaw_corr", 0.0)

        is_turning = abs(self.target_vyaw) > 0.05
        pitch_st_gain = 0.20 if is_turning else 0.35
        eff_yaw_corr = 0.0 if is_turning else yaw_corr

        # Ankle pitch leveling (保持转弯时温和俯仰自平抑，防止后倾)
        ankle_pitch_mult = 0.30 if is_turning else 1.0
        q_left[4] += ankle_pitch_mult * pitch_corr
        q_right[4] += ankle_pitch_mult * pitch_corr

        # Apply attitude corrections with smooth stance leg blending during DSP
        # In DSP, weight is smoothly shared between both legs to eliminate step-transition jump
        if sub_phase == "dsp":
            w_left = 0.5
            w_right = 0.5
        elif stance_leg == "left":
            w_left = 1.0
            w_right = 0.0
        elif stance_leg == "right":
            w_left = 0.0
            w_right = 1.0
        else:
            w_left = 0.5
            w_right = 0.5

        q_left[1] += w_left * roll_corr
        q_right[1] += w_right * roll_corr
        q_left[2] += w_left * pitch_st_gain * pitch_corr
        q_right[2] += w_right * pitch_st_gain * pitch_corr
        q_left[0] -= w_left * eff_yaw_corr
        q_right[0] -= w_right * eff_yaw_corr

        # Clamp to hardware mechanical limits
        q_left = clamp_joint_limits(q_left, leg="left")
        q_right = clamp_joint_limits(q_right, leg="right")

        # Assemble desired 11 joint angles
        self.q_des[0:5] = q_left
        self.q_des[5:10] = q_right
        self.q_des[10] = 0.0  # Head yaw

        # Desired joint velocities for feedforward
        self.dq_des = (self.q_des - self.last_q_des) / dt
        self.last_q_des = np.copy(self.q_des)

        # 5. High-Performance Joint PD Torque Control
        pos_err = self.q_des - q_act
        tau = self.kp * pos_err - self.kd * dq_act

        # Hardware torque saturation protection (GO-M8010-6: 23.7 Nm peak)
        torques = np.clip(tau, -self.torque_limit, self.torque_limit)

        debug_info = {
            "q_des": np.copy(self.q_des),
            "dq_des": np.copy(self.dq_des),
            "torques": np.copy(torques),
            "pos_err_deg": np.degrees(pos_err),
            "max_joint_err_deg": float(np.max(np.abs(np.degrees(pos_err)))),
            "gait_info": gait_info,
            "balance_info": balance_info,
            "stance_leg": stance_leg,
            "tilt_deg": balance_info["tilt_deg"],
            "base_height": float(base_pos[2]),
        }

        return torques, debug_info
