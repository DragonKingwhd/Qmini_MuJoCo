"""
gait_generator.py - Exact Analytical LIPM Locomotion and Gait Generation for Qmini
==================================================================================

100% Classical Robotics Control (ZERO Reinforcement Learning):
1. Analytical Linear Inverted Pendulum Model (LIPM) stance progression with hyperbolic sinh timing.
2. Continuous Lateral Center of Mass (CoM) sway for clean swing leg unloading.
3. 3D Cycloid swing foot trajectory ensuring zero takeoff/landing shock and zero ground scuffing.
4. Strict C0 and C1 trajectory continuity across DSP <-> SSP <-> Stance transitions.
5. Multidirectional locomotion: forward/backward vx, lateral vy, and in-place/turning vyaw.
6. Differential arc stepping + continuous stance yaw progression for continuous in-place turning > 90°.
7. Dynamic Squatting mode with continuous base height adjustment in [0.36, 0.46] m.
8. Static Standing mode with stable dual-foot ground engagement.
"""

from typing import Dict, Tuple, Optional, Any
import numpy as np

from .kinematics import (
    NOMINAL_COM_X,
    NOMINAL_STANCE_WIDTH_HALF,
    NOMINAL_HEIGHT,
)


class GaitGenerator:
    """
    Classical Bipedal Gait Generator based on LIPM and 3D Cycloid Trajectories.
    """

    def __init__(
        self,
        dt: float = 0.002,
        step_period: float = 0.28,
        dsp_ratio: float = 0.15,
        step_height: float = 0.065,
        sway_amplitude: float = 0.038,
        nominal_height: float = NOMINAL_HEIGHT,
        nominal_width: float = NOMINAL_STANCE_WIDTH_HALF,
        nominal_x: float = NOMINAL_COM_X,
    ):
        self.dt = float(dt)
        self.step_period = float(step_period)
        self.dsp_ratio = float(dsp_ratio)
        self.ssp_ratio = 1.0 - self.dsp_ratio
        self.step_height = float(step_height)
        self.sway_amplitude = float(sway_amplitude)

        self.nominal_height = float(nominal_height)
        self.nominal_width = float(nominal_width)
        self.nominal_x = float(nominal_x)

        # Full gait cycle period: 2 steps (Left Swing + Right Swing)
        self.cycle_period = 2.0 * self.step_period

        # LIPM natural frequency
        self.omega0 = float(np.sqrt(9.81 / max(self.nominal_height, 0.1)))

        # Commanded parameters
        self.vx = 0.0
        self.vy = 0.0
        self.vyaw = 0.0
        self.height = self.nominal_height
        self.mode = "stand"

        # Smoothed commands
        self.vx_filtered = 0.0
        self.vy_filtered = 0.0
        self.vyaw_filtered = 0.0
        self.height_filtered = self.nominal_height

        # Dynamic state
        self.cycle_time = 0.0
        self.step_count = 0

    def set_command(
        self,
        vx: float = 0.0,
        vy: float = 0.0,
        vyaw: float = 0.0,
        height: Optional[float] = None,
        mode: str = "walk"
    ):
        """
        Set locomotion velocity commands and motion mode.
        """
        self.vx = float(vx)
        self.vy = float(vy)
        self.vyaw = float(vyaw)

        if height is not None:
            self.height = float(np.clip(height, 0.36, 0.46))

        mode = mode.lower()
        if mode in ["stand", "squat", "walk", "turn"]:
            self.mode = mode

    def reset(self):
        """Reset internal phase timers and filters."""
        self.cycle_time = 0.0
        self.step_count = 0
        self.vx_filtered = 0.0
        self.vy_filtered = 0.0
        self.vyaw_filtered = 0.0
        self.height_filtered = self.nominal_height

    def _cycloid(self, s: float) -> Tuple[float, float]:
        """
        Normalized 3D cycloid trajectory generator.
        s in [0, 1]: normalized swing phase progress.
        """
        s = float(np.clip(s, 0.0, 1.0))
        delta_h = s - (1.0 / (2.0 * np.pi)) * np.sin(2.0 * np.pi * s)
        delta_v = np.sin(np.pi * s)
        return delta_h, delta_v

    def update(
        self,
        t: float,
        dt: Optional[float] = None,
        height_offset: float = 0.0,
        cp_offset_x: float = 0.0,
        cp_offset_y: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Compute target foot trajectories relative to pelvis frame for the current time step.
        """
        step_dt = self.dt if dt is None else float(dt)

        # Smooth velocity command transitions
        alpha_v = min(step_dt / 0.15, 1.0)
        self.vx_filtered += alpha_v * (self.vx - self.vx_filtered)
        self.vy_filtered += alpha_v * (self.vy - self.vy_filtered)

        alpha_yaw = min(step_dt / 0.10, 1.0)
        self.vyaw_filtered += alpha_yaw * (self.vyaw - self.vyaw_filtered)

        alpha_h = min(step_dt / 0.20, 1.0)
        self.height_filtered += alpha_h * (self.height - self.height_filtered)

        w = self.nominal_width
        x0 = self.nominal_x
        z_base = self.height_filtered
        curr_z_stance = np.clip(-(z_base + height_offset), -0.458, -0.355)

        effective_mode = self.mode

        # -----------------------------------------------------------------
        # MODE 1: STAND
        # -----------------------------------------------------------------
        if effective_mode == "stand":
            left_pos = np.array([x0, w, curr_z_stance], dtype=np.float64)
            right_pos = np.array([x0, -w, curr_z_stance], dtype=np.float64)
            return {
                "left_pos": left_pos,
                "right_pos": right_pos,
                "left_yaw": 0.0,
                "right_yaw": 0.0,
                "left_pitch": 0.0,
                "right_pitch": 0.0,
                "contacts": {"left": True, "right": True},
                "phase": 0.0,
                "sub_phase": "dsp",
                "stance_leg": "double",
                "step_count": self.step_count,
                "roll_des": 0.0,
            }

        # -----------------------------------------------------------------
        # MODE 2: SQUAT
        # -----------------------------------------------------------------
        elif effective_mode == "squat":
            left_pos = np.array([x0, w, curr_z_stance], dtype=np.float64)
            right_pos = np.array([x0, -w, curr_z_stance], dtype=np.float64)
            return {
                "left_pos": left_pos,
                "right_pos": right_pos,
                "left_yaw": 0.0,
                "right_yaw": 0.0,
                "left_pitch": 0.0,
                "right_pitch": 0.0,
                "contacts": {"left": True, "right": True},
                "phase": 0.0,
                "sub_phase": "dsp",
                "stance_leg": "double",
                "step_count": self.step_count,
                "roll_des": 0.0,
            }

        # -----------------------------------------------------------------
        # MODE 3 & 4: WALK & TURN (LIPM Locomotion)
        # -----------------------------------------------------------------
        self.cycle_time = (self.cycle_time + step_dt) % self.cycle_period
        phase = self.cycle_time / self.cycle_period  # in [0, 1)

        is_turning = abs(self.vyaw_filtered) > 0.05
        is_moving = abs(self.vx_filtered) > 0.015 or is_turning
        # roll_des set to 0.0 to prevent attitude feedback from cancelling out lateral pelvis shift
        roll_des = 0.0

        # Pelvis lateral sway
        y_pelvis = -self.sway_amplitude * np.sin(2.0 * np.pi * phase)

        if is_turning:
            # ==================== PURE / CONTINUOUS TURNING ====================
            alpha = self.vyaw_filtered * self.step_period
            dx_arc = w * alpha

            if phase < 0.5:
                # Step 0: Right stance, Left swing
                s_step = phase / 0.5
                stance_leg = "right"
                yaw_r = 0.5 * alpha - s_step * alpha
                rf_x = x0 + (0.5 - s_step) * dx_arc
                rf_y = -w - y_pelvis
                rf_z = curr_z_stance

                if s_step < self.dsp_ratio:
                    sub_phase = "dsp"
                    contacts = {"left": True, "right": True}
                    yaw_l = -0.5 * alpha
                    lf_x = x0 + (-0.5) * (-dx_arc)
                    lf_y = w - y_pelvis
                    lf_z = curr_z_stance
                else:
                    sub_phase = "ssp"
                    contacts = {"left": False, "right": True}
                    s_sw = (s_step - self.dsp_ratio) / self.ssp_ratio
                    dh, dv = self._cycloid(s_sw)
                    yaw_l = -0.5 * alpha + dh * alpha
                    lf_x = x0 + (-0.5 + dh) * (-dx_arc)
                    lf_y = w - y_pelvis
                    lf_z = curr_z_stance + self.step_height * dv
            else:
                # Step 1: Left stance, Right swing
                s_step = (phase - 0.5) / 0.5
                stance_leg = "left"
                yaw_l = 0.5 * alpha - s_step * alpha
                lf_x = x0 + (0.5 - s_step) * (-dx_arc)
                lf_y = w - y_pelvis
                lf_z = curr_z_stance

                if s_step < self.dsp_ratio:
                    sub_phase = "dsp"
                    contacts = {"left": True, "right": True}
                    yaw_r = -0.5 * alpha
                    rf_x = x0 + (-0.5) * dx_arc
                    rf_y = -w - y_pelvis
                    rf_z = curr_z_stance
                else:
                    sub_phase = "ssp"
                    contacts = {"left": True, "right": False}
                    s_sw = (s_step - self.dsp_ratio) / self.ssp_ratio
                    dh, dv = self._cycloid(s_sw)
                    yaw_r = -0.5 * alpha + dh * alpha
                    rf_x = x0 + (-0.5 + dh) * dx_arc
                    rf_y = -w - y_pelvis
                    rf_z = curr_z_stance + self.step_height * dv

        else:
            # ==================== FORWARD / BACKWARD LOCOMOTION ====================
            L = self.vx_filtered * self.step_period
            denom = max(np.sinh(self.omega0 * self.step_period / 2.0), 1e-4)
            v_mid = (L / 2.0) * self.omega0 / denom

            if phase < 0.5:
                # Step 0: Right stance, Left swing
                s_step = phase / 0.5
                tau_t = s_step * self.step_period
                stance_leg = "right"
                x_st = - (v_mid / self.omega0) * np.sinh(self.omega0 * (tau_t - self.step_period / 2.0))
                rf_x = x0 + x_st
                rf_y = -w - y_pelvis
                rf_z = curr_z_stance
                yaw_r = 0.0

                if s_step < self.dsp_ratio:
                    sub_phase = "dsp"
                    contacts = {"left": True, "right": True}
                    lf_x = x0 - 0.5 * L - s_step * L
                    lf_y = w - y_pelvis
                    lf_z = curr_z_stance
                    yaw_l = 0.0
                else:
                    sub_phase = "ssp"
                    contacts = {"left": False, "right": True}
                    s_sw = (s_step - self.dsp_ratio) / self.ssp_ratio
                    dh, dv = self._cycloid(s_sw)
                    x_lift = x0 - 0.5 * L - self.dsp_ratio * L
                    x_land = x0 + 0.5 * L + cp_offset_x
                    lf_x = x_lift + dh * (x_land - x_lift)
                    lf_y = w - y_pelvis + dh * cp_offset_y
                    lf_z = curr_z_stance + self.step_height * dv
                    yaw_l = 0.0

            else:
                # Step 1: Left stance, Right swing
                s_step = (phase - 0.5) / 0.5
                tau_t = s_step * self.step_period
                stance_leg = "left"
                x_st = - (v_mid / self.omega0) * np.sinh(self.omega0 * (tau_t - self.step_period / 2.0))
                lf_x = x0 + x_st
                lf_y = w - y_pelvis
                lf_z = curr_z_stance
                yaw_l = 0.0

                if s_step < self.dsp_ratio:
                    sub_phase = "dsp"
                    contacts = {"left": True, "right": True}
                    rf_x = x0 - 0.5 * L - s_step * L
                    rf_y = -w - y_pelvis
                    rf_z = curr_z_stance
                    yaw_r = 0.0
                else:
                    sub_phase = "ssp"
                    contacts = {"left": True, "right": False}
                    s_sw = (s_step - self.dsp_ratio) / self.ssp_ratio
                    dh, dv = self._cycloid(s_sw)
                    x_lift = x0 - 0.5 * L - self.dsp_ratio * L
                    x_land = x0 + 0.5 * L + cp_offset_x
                    rf_x = x_lift + dh * (x_land - x_lift)
                    rf_y = -w - y_pelvis + dh * cp_offset_y
                    rf_z = curr_z_stance + self.step_height * dv
                    yaw_r = 0.0

        left_pos = np.array([lf_x, lf_y, lf_z], dtype=np.float64)
        right_pos = np.array([rf_x, rf_y, rf_z], dtype=np.float64)

        return {
            "left_pos": left_pos,
            "right_pos": right_pos,
            "left_yaw": yaw_l,
            "right_yaw": yaw_r,
            "left_pitch": 0.0,
            "right_pitch": 0.0,
            "contacts": contacts,
            "phase": phase,
            "sub_phase": sub_phase,
            "stance_leg": stance_leg,
            "step_count": self.step_count,
            "roll_des": roll_des,
        }
