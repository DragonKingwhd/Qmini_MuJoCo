#!/usr/bin/env python3
"""Unit & integration tests for ActionSafetyGuardian and run_qmini_real.py."""

import os
import subprocess
import sys
import unittest
from unittest.mock import MagicMock

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from safety_guardian import ActionSafetyGuardian, DEFAULT_JOINT_NAMES
from calib_dashboard.calibration_manager import CalibrationManager


class TestActionSafetyGuardian(unittest.TestCase):
    def setUp(self) -> None:
        self.g = ActionSafetyGuardian(joint_names=DEFAULT_JOINT_NAMES)
        self.zero = np.zeros(11, dtype=np.float64)

    def test_nan_and_inf_interception(self) -> None:
        bad = self.zero.copy()
        bad[3] = float("nan")
        res = self.g.validate_and_guard(q_des=bad, q_act=self.zero, prev_q_cmd=self.zero)
        self.assertFalse(res.safe)
        self.assertEqual(res.action, "HOLD_STAND_ALERT")
        self.assertEqual(res.fault_type, "nan_inf")
        self.assertEqual(res.joint_name, "LL_knee")
        self.g.clear_hold_alert()

        bad_inf = self.zero.copy()
        bad_inf[7] = float("inf")
        res2 = self.g.validate_and_guard(q_des=bad_inf, q_act=self.zero, prev_q_cmd=self.zero)
        self.assertFalse(res2.safe)
        self.assertEqual(res2.action, "HOLD_STAND_ALERT")
        self.assertEqual(res2.fault_type, "nan_inf")
        self.assertEqual(res2.joint_name, "RL_hip_pitch")

    def test_step_jump_interception(self) -> None:
        nxt = self.zero.copy()
        nxt[3] = 0.20  # <= 0.25 rad: safe
        ok = self.g.validate_and_guard(q_des=nxt, q_act=self.zero, prev_q_cmd=self.zero, alpha=0.5)
        self.assertTrue(ok.safe)
        self.assertEqual(ok.action, "ALLOW")

        nxt_bad = self.zero.copy()
        nxt_bad[8] = 0.32  # RL_knee > 0.25 rad -> Tier 1 HOLD_STAND_ALERT (never cuts leg torque)
        res = self.g.validate_and_guard(q_des=nxt_bad, q_act=self.zero, prev_q_cmd=self.zero, alpha=0.5)
        self.assertFalse(res.safe)
        self.assertEqual(res.action, "HOLD_STAND_ALERT")
        self.assertEqual(res.fault_type, "step_jump")
        self.assertEqual(res.joint_name, "RL_knee")
        self.assertAlmostEqual(res.value, 0.32, places=3)
        self.assertTrue(self.g.hold_alert_active)
        hold_cmd = self.g.get_hold_stand_command(now=self.g._hold_start_t + 0.167)
        self.assertAlmostEqual(float(hold_cmd[8]), 0.0, places=5)
        self.assertGreater(abs(float(hold_cmd[10])), 0.10)  # head_yaw shaking ±0.22 rad

    def test_tracking_error_stall_protection(self) -> None:
        q_act = self.zero.copy()
        q_act[3] = 0.10  # LL_knee current angle
        q_des = self.zero.copy()
        q_des[2] = 0.80  # LL_hip_pitch error = 0.80 > 0.72

        # During soft-start (alpha < 1.0) tracking error check is deferred
        res_soft = self.g.validate_and_guard(q_des=q_des, q_act=q_act, prev_q_cmd=q_des, alpha=0.5)
        self.assertTrue(res_soft.safe)

        # Once alpha >= 1.0, tracking error triggers Tier 1 position lock (HOLD_STAND_ALERT)
        res_hard = self.g.validate_and_guard(q_des=q_des, q_act=q_act, prev_q_cmd=q_des, alpha=1.0)
        self.assertFalse(res_hard.safe)
        self.assertEqual(res_hard.action, "HOLD_STAND_ALERT")
        self.assertEqual(res_hard.fault_type, "track_err")
        self.assertEqual(res_hard.joint_name, "LL_hip_pitch")
        self.assertTrue(self.g.hold_alert_active)
        self.assertTrue(np.allclose(self.g.hold_pose, q_act))
        self.g.clear_hold_alert()

    def test_tilt_motor_err_and_power_interception(self) -> None:
        # Tilt triggers HOLD_STAND_ALERT (locks position in MODE_FOC, never cuts power)
        dummy_act = self.zero.copy()
        dummy_act[3] = 0.15
        res_tilt = self.g.validate_and_guard(q_des=self.zero, q_act=dummy_act, tilt_deg=26.5)
        self.assertFalse(res_tilt.safe)
        self.assertEqual(res_tilt.action, "HOLD_STAND_ALERT")
        self.assertEqual(res_tilt.fault_type, "tilt")
        self.assertTrue(self.g.hold_alert_active)
        self.assertTrue(np.allclose(self.g.hold_pose, dummy_act))
        self.g.clear_hold_alert()

        # Hardware & power crises trigger HARD_BRAKE
        errs = [0] * 11
        errs[4] = 2
        res_err = self.g.validate_and_guard(q_des=self.zero, motor_errors=errs)
        self.assertFalse(res_err.safe)
        self.assertEqual(res_err.action, "HARD_BRAKE")
        self.assertEqual(res_err.fault_type, "motor_err")
        self.assertEqual(res_err.joint_name, "LL_ankle")

        res_uv = self.g.validate_and_guard(
            q_des=self.zero, battery={"undervoltage_now": True, "ext_5v_volt": 4.95}
        )
        self.assertFalse(res_uv.safe)
        self.assertEqual(res_uv.action, "HARD_BRAKE")
        self.assertEqual(res_uv.fault_type, "undervoltage")

        res_5v = self.g.validate_and_guard(
            q_des=self.zero, battery={"undervoltage_now": False, "ext_5v_volt": 4.68}
        )
        self.assertFalse(res_5v.safe)
        self.assertEqual(res_5v.action, "HARD_BRAKE")
        self.assertEqual(res_5v.fault_type, "low_5v")

    def test_soft_head_shake_and_hard_fault_estop(self) -> None:
        self.g.trigger_soft_head_shake(base_head_q=0.0, now=10.0)
        q1 = self.g.apply_head_shake_if_active(self.zero, now=10.125)
        q2 = self.g.apply_head_shake_if_active(self.zero, now=10.375)
        self.assertGreater(abs(q1[10]), 0.05)
        self.assertGreater(abs(q2[10]), 0.05)
        self.assertLess(q1[10] * q2[10], 0.0)  # oscillates left and right

        mock_bridge = MagicMock()
        self.g.trigger_hard_fault_alert("[守护程序已拦截] test", bridge=mock_bridge, blink_led=False)
        mock_bridge.emergency_stop.assert_called_once()

    def test_run_qmini_real_jump_injection_interception(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(PROJECT_ROOT, "run_qmini_real.py"),
                "--mock",
                "--duration",
                "2.0",
                "--inject-jump",
                "0.40",
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("[守护拦截: 电机已原地锁死保持(MODE_FOC)，请勿断电软倒]", proc.stdout)
        self.assertIn("LL_knee", proc.stdout)
        self.assertIn("已达到设定运行时长", proc.stdout)

    def test_run_qmini_real_default_walk_unlocked(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(PROJECT_ROOT, "run_qmini_real.py"),
                "--mock",
                "--gamepad",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("步行与转向已解锁 (balance_scale=1.00, 守护卫士实时激活, 按手柄 [B] 键随时急停)", proc.stdout)

    def test_auto_unwrap_leg_joints_rl_ankle(self) -> None:
        cm = CalibrationManager()
        j = cm.get_joint("RL_ankle")
        j.sign = -1
        j.zero_offset = 4.43039526535661
        raw_motors = {joint.name: joint.joint_to_motor(joint.sim_nominal) for joint in cm.joints}
        raw_motors["RL_ankle"] = 0.3940
        notes = cm.auto_unwrap_leg_joints(raw_motors)
        self.assertTrue(any("RL_ankle" in n for n in notes), msg=notes)
        self.assertAlmostEqual(j.zero_offset, 4.43039526535661 - 2.0 * np.pi, places=5)
        self.assertAlmostEqual(j.motor_to_joint(0.3940), -0.35494, places=3)

    def test_upside_down_imu_gyro_derivative_sign(self) -> None:
        from run_qmini_real import accel_to_rpy
        cm = CalibrationManager()
        cm.imu.roll_offset = np.pi
        cm.imu.roll_sign = -1
        cm.imu.pitch_sign = -1
        a0 = np.array([0.0, 0.0, -1.0])
        dt = 1e-4
        for idx, omega in [(0, np.array([1.0, 0.0, 0.0])), (1, np.array([0.0, 1.0, 0.0]))]:
            a1 = a0 + (-np.cross(omega, a0)) * dt
            cal0 = np.array(cm.imu.apply(accel_to_rpy(a0)))
            cal1 = np.array(cm.imu.apply(accel_to_rpy(a1)))
            dcal = (cal1 - cal0) / dt
            rg = omega.copy()
            if a0[2] < 0.0:
                rg[1] = -rg[1]
            cal_g = np.array(cm.imu.apply_gyro(rg))
            self.assertGreater(dcal[idx] * cal_g[idx], 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
