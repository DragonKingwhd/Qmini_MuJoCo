#!/usr/bin/env python3
"""
test_gamepad.py - Automated Verification Suite for Xbox Gamepad Control
=======================================================================

Validates:
1. Joystick deadzone (0.15) and explicit trigger isolation (Axis 4/5 = -1.0 or +1.0).
2. Forward (+0.12 m/s), backward (-0.08 m/s), and yaw turn (+/-0.38 rad/s) limits.
3. Smooth height adjustment via D-pad Hat 0 & Y/X buttons, clamped to [0.360, 0.454] m.
4. Button A: instant nominal stand reset (H=0.454 m, vx=0, vyaw=0).
5. Button B: E-STOP latch (vx=0, vyaw=0, estop=True).
6. Disconnect watchdog: zeroing velocities immediately on controller disconnect.
7. End-to-end execution of `run_qmini_real.py --mock --gamepad --duration 1.5`.
"""

import os
import sys
import subprocess
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from gamepad_controller import XboxGamepadController


class TestXboxGamepadController(unittest.TestCase):
    """Unit and integration tests for XboxGamepadController and run_qmini_real.py --gamepad."""

    def setUp(self):
        self.gp = XboxGamepadController(mock=True)

    def test_01_deadzone_and_trigger_isolation(self):
        """Sticks inside deadzone (0.15) and triggers (Axis 4/5 at -1.0 or +1.0) produce zero motion."""
        cmd = self.gp.map_raw_inputs(
            axes={0: 0.10, 1: -0.14, 2: 0.14, 3: -0.12, 4: -1.0, 5: -1.0},
            buttons={},
            hat=(0, 0),
        )
        self.assertEqual(cmd.vx, 0.0)
        self.assertEqual(cmd.vyaw, 0.0)
        self.assertEqual(cmd.mode, "stand")
        self.assertTrue(cmd.connected)

        # Even if triggers are fully depressed (+1.0), they must never trigger locomotion
        cmd_trig = self.gp.map_raw_inputs(
            axes={1: 0.0, 2: 0.0, 4: 1.0, 5: 1.0},
            buttons={},
        )
        self.assertEqual(cmd_trig.vx, 0.0)
        self.assertEqual(cmd_trig.vyaw, 0.0)
        self.assertEqual(cmd_trig.mode, "stand")

    def test_02_velocity_and_yaw_limits(self):
        """Full stick deflections map to exact forward/backward/yaw limits."""
        # Full forward (Axis 1 = -1.0)
        cmd_fwd = self.gp.map_raw_inputs(axes={1: -1.0, 2: 0.0}, buttons={})
        self.assertAlmostEqual(cmd_fwd.vx, 0.12, places=4)
        self.assertEqual(cmd_fwd.vyaw, 0.0)
        self.assertEqual(cmd_fwd.mode, "walk")

        # Full backward (Axis 1 = +1.0)
        cmd_rev = self.gp.map_raw_inputs(axes={1: 1.0, 2: 0.0}, buttons={})
        self.assertAlmostEqual(cmd_rev.vx, -0.08, places=4)
        self.assertEqual(cmd_rev.mode, "walk")

        # Full left turn (Axis 2 = -1.0 -> +0.38 rad/s)
        cmd_left = self.gp.map_raw_inputs(axes={1: 0.0, 2: -1.0}, buttons={})
        self.assertAlmostEqual(cmd_left.vyaw, 0.38, places=4)
        self.assertEqual(cmd_left.mode, "walk")

        # Full right turn (Axis 2 = +1.0 -> -0.38 rad/s)
        cmd_right = self.gp.map_raw_inputs(axes={1: 0.0, 2: 1.0}, buttons={})
        self.assertAlmostEqual(cmd_right.vyaw, -0.38, places=4)
        self.assertEqual(cmd_right.mode, "walk")

    def test_03_height_range_and_clamping(self):
        """D-pad Hat 0 and Y/X buttons slew height smoothly within [0.360, 0.454] m."""
        # Lower with Hat 0 down for 3.0s simulated time -> clamps at 0.360
        for _ in range(150):
            cmd = self.gp.map_raw_inputs(axes={}, buttons={}, hat=(0, -1), dt=0.02)
        self.assertAlmostEqual(cmd.height, 0.360, places=4)

        # Raise with Y button for 3.0s simulated time -> clamps at 0.454
        for _ in range(150):
            cmd = self.gp.map_raw_inputs(axes={}, buttons={self.gp.BTN_Y: 1}, hat=(0, 0), dt=0.02)
        self.assertAlmostEqual(cmd.height, 0.454, places=4)

        # Lower with X button -> drops smoothly below 0.454
        cmd_x = self.gp.map_raw_inputs(axes={}, buttons={self.gp.BTN_X: 1}, hat=(0, 0), dt=0.5)
        self.assertLess(cmd_x.height, 0.454)
        self.assertGreaterEqual(cmd_x.height, 0.360)

    def test_04_button_a_stand_reset_and_b_estop(self):
        """Button A resets to nominal stand (0.454m, zero velocity); Button B latches E-STOP."""
        # Squat down and walk first
        for _ in range(50):
            self.gp.map_raw_inputs(axes={1: -1.0, 2: -1.0}, buttons={}, hat=(0, -1), dt=0.02)
        self.assertLess(self.gp.height, 0.430)

        # Press A -> instant stand reset
        cmd_a = self.gp.map_raw_inputs(axes={1: -1.0, 2: -1.0}, buttons={self.gp.BTN_A: 1})
        self.assertAlmostEqual(cmd_a.height, 0.454, places=4)
        self.assertEqual(cmd_a.vx, 0.0)
        self.assertEqual(cmd_a.vyaw, 0.0)
        self.assertEqual(cmd_a.mode, "stand")
        self.assertFalse(cmd_a.estop)

        # Press B -> E-STOP latched
        cmd_b = self.gp.map_raw_inputs(axes={1: -1.0, 2: -1.0}, buttons={self.gp.BTN_B: 1})
        self.assertTrue(cmd_b.estop)
        self.assertEqual(cmd_b.vx, 0.0)
        self.assertEqual(cmd_b.vyaw, 0.0)
        self.assertEqual(cmd_b.mode, "stand")

    def test_05_disconnect_watchdog(self):
        """Disconnecting controller immediately zeroes velocities and forces safe stand."""
        cmd_active = self.gp.update(dt=0.02, mock_state={"axes": {1: -1.0, 2: -1.0}, "connected": True})
        self.assertAlmostEqual(cmd_active.vx, 0.12, places=4)

        cmd_disc = self.gp.update(dt=0.02, mock_state={"axes": {1: -1.0, 2: -1.0}, "connected": False})
        self.assertFalse(cmd_disc.connected)
        self.assertEqual(cmd_disc.vx, 0.0)
        self.assertEqual(cmd_disc.vyaw, 0.0)
        self.assertEqual(cmd_disc.mode, "stand")

    def test_06_run_qmini_real_mock_gamepad_e2e(self):
        """Verify end-to-end execution of `run_qmini_real.py --mock --gamepad` in dry-run and closed-loop."""
        script_path = os.path.join(ROOT_DIR, "run_qmini_real.py")

        # 1. Dry-run mode with --gamepad prints device status & gp telemetry
        proc_dry = subprocess.run(
            [sys.executable, script_path, "--mock", "--gamepad", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_dry.returncode, 0, f"dry-run failed:\n{proc_dry.stderr}\n{proc_dry.stdout}")
        self.assertIn("Xbox", proc_dry.stdout)
        self.assertIn("gp=(", proc_dry.stdout)

        # 2. Closed-loop 1.5s mock execution with --gamepad
        proc_run = subprocess.run(
            [sys.executable, script_path, "--mock", "--gamepad", "--duration", "1.5"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_run.returncode, 0, f"closed-loop --mock --gamepad failed:\n{proc_run.stderr}\n{proc_run.stdout}")
        self.assertIn("已达到设定运行时长 1.5s", proc_run.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
