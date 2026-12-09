"""
balance_controller.py - Active Disturbance Rejection and Attitude Stabilization
===============================================================================

100% Classical Robotics Control (ZERO Reinforcement Learning):
1. IMU State Feedback: base Euler angles [roll, pitch, yaw] and angular velocity [wx, wy, wz].
2. Torso Leveling Strategy: High-bandwidth PD attitude stabilization on stance hip roll and hip pitch.
3. Heading Stabilization: Integral heading tracking to prevent yaw drift during straight locomotion.
4. Capture Point (CP / DCM) Adjustment: Real-time swing foot landing relocation for push recovery.
5. Closed-loop Height Maintenance: Prevents vertical torso sagging under gravity and dynamic loads.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np


class BalanceController:
    """
    Classical Feedback Balance Controller for Bipedal Disturbance Rejection.
    """

    def __init__(
        self,
        dt: float = 0.002,
        kp_roll: float = 0.40,
        kd_roll: float = 0.04,
        kp_pitch: float = 0.45,
        kd_pitch: float = 0.04,
        kp_yaw: float = 0.35,
        kd_yaw: float = 0.03,
        kp_height: float = 0.60,
        kd_height: float = 0.03,
        nominal_height: float = 0.454,
    ):
        self.dt = float(dt)
        self.kp_roll = float(kp_roll)
        self.kd_roll = float(kd_roll)
        self.kp_pitch = float(kp_pitch)
        self.kd_pitch = float(kd_pitch)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)

        self.kp_height = float(kp_height)
        self.kd_height = float(kd_height)

        self.nominal_height = float(nominal_height)
        self.omega0 = float(np.sqrt(9.81 / max(self.nominal_height, 0.2)))

        self.target_yaw = 0.0
        self.roll_int = 0.0
        self.pitch_int = 0.0

    def reset(self):
        """Reset internal heading and adaptive balance integrals."""
        self.target_yaw = 0.0
        self.roll_int = 0.0
        self.pitch_int = 0.0

    def compute(
        self,
        base_pos: np.ndarray,
        base_euler: np.ndarray,
        base_lin_vel: np.ndarray,
        base_ang_vel: np.ndarray,
        target_height: float,
        target_vx: float = 0.0,
        target_vy: float = 0.0,
        target_vyaw: float = 0.0,
        roll_des: float = 0.0,
        mode: str = "walk",
    ) -> Dict[str, Any]:
        """
        Compute active stabilization corrections based on IMU and odometry state.
        """
        roll = float(base_euler[0])
        pitch = float(base_euler[1])
        yaw = float(base_euler[2])

        droll = float(base_ang_vel[0])
        dpitch = float(base_ang_vel[1])
        dyaw = float(base_ang_vel[2])

        tilt_rad = float(np.linalg.norm([roll, pitch]))
        tilt_deg = float(np.degrees(tilt_rad))

        # 1. Transform roll and pitch into robot local heading frame
        cy = float(np.cos(yaw))
        sy = float(np.sin(yaw))
        roll_b = cy * roll + sy * pitch
        pitch_b = -sy * roll + cy * pitch

        # 2. Torso Leveling Feedback (Roll & Pitch)
        # Note: roll_des from gait generator is NOT fighting CoM shift; in walk/turn,
        # lateral sway relies primarily on pelvis kinematic displacement.
        roll_err = roll_b - roll_des
        roll_corr = self.kp_roll * roll_err + self.kd_roll * droll
        pitch_corr = self.kp_pitch * pitch_b + self.kd_pitch * dpitch

        # Anti-Windup Integral Compensation:
        # Crucial for bipedal stability: ONLY integrate roll in single support walking
        # or when explicitly requested, NEVER accumulate windup during closed-chain stand/squat!
        if self.kp_roll > 0.0 and mode in ("walk", "turn"):
            self.roll_int = float(np.clip(0.990 * self.roll_int + 0.20 * roll_err * self.dt, -0.05, 0.05))
            roll_corr += self.roll_int
        else:
            self.roll_int = 0.0

        if self.kp_pitch > 0.0:
            if mode in ("stand", "squat"):
                self.pitch_int = float(np.clip(0.995 * self.pitch_int + 0.25 * pitch_b * self.dt, -0.12, 0.12))
            else:
                self.pitch_int = float(np.clip(0.998 * self.pitch_int, -0.12, 0.12))
            pitch_corr += self.pitch_int
        else:
            self.pitch_int = 0.0

        # 3. Heading (Yaw) Stabilization
        if abs(target_vyaw) < 0.01:
            # Straight walking: anchor heading to target_yaw
            yaw_err = self.target_yaw - yaw
            yaw_corr = float(np.clip(self.kp_yaw * yaw_err - self.kd_yaw * dyaw, -0.20, 0.20))
        else:
            # Turning: target_yaw tracks turning command
            self.target_yaw += target_vyaw * self.dt
            yaw_corr = 0.0

        # 4. Closed-Loop Height Maintenance (Anti-Sagging)
        z_act = float(base_pos[2])
        vz_act = float(base_lin_vel[2])
        z_err = float(target_height - z_act)

        height_offset = float(np.clip(
            self.kp_height * z_err - self.kd_height * vz_act,
            -0.010, 0.015
        ))

        # 5. Capture Point (CP) Adjustment for Push Disturbance Recovery
        # Longitudinal CP: catches forward momentum when vx >= 0; inactive for backward walking
        vx_act = float(base_lin_vel[0])
        if target_vx >= 0.0:
            cp_offset_x = float(np.clip(0.50 * (vx_act - target_vx) / self.omega0, -0.045, 0.045))
        else:
            cp_offset_x = 0.0

        # Lateral CP: catches lateral momentum and keeps robot centered
        if np.allclose(base_lin_vel, 0.0) and abs(float(base_pos[1])) < 1e-6:
            # Real robot without odometry: use IMU-driven lateral Capture Point to step into tip
            cp_offset_y = float(np.clip(-0.18 * (roll_b + 0.12 * droll), -0.035, 0.035))
        else:
            vy_act = float(base_lin_vel[1])
            vy_des = float(np.clip(-1.0 * float(base_pos[1]), -0.15, 0.15))
            cp_offset_y = float(np.clip(0.30 * (vy_act - vy_des) / self.omega0, -0.030, 0.030))

        return {
            "roll_corr": roll_corr,
            "pitch_corr": pitch_corr,
            "yaw_corr": yaw_corr,
            "height_offset": height_offset,
            "cp_offset_x": cp_offset_x,
            "cp_offset_y": cp_offset_y,
            "tilt_deg": tilt_deg,
            "roll_deg": float(np.degrees(roll)),
            "pitch_deg": float(np.degrees(pitch)),
            "roll_int": self.roll_int,
            "pitch_int": self.pitch_int,
        }
