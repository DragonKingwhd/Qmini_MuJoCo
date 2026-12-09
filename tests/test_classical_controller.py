#!/usr/bin/env python3
"""
test_classical_controller.py - Unit Test Suite for Qmini Classical Controller
============================================================================
100% Classical Robotics Control Unit Tests:
1. Analytical Inverse Kinematics precision across reachable workspace
2. Continuous forward walking dynamic stability
3. Continuous in-place turning > 90°
4. Dynamic deep squatting depth > 8.0 cm with vertical balance recovery
5. 10.0N horizontal disturbance impulse rejection
"""

import unittest
import os
import sys
import numpy as np
import mujoco

current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from qmini_controller import (
    QminiClassicalController,
    inverse_kinematics,
    forward_kinematics,
    NOMINAL_HEIGHT,
    NOMINAL_COM_X,
    NOMINAL_STANCE_WIDTH_HALF,
)
from verify_locomotion_e2e import run_e2e_test


class TestClassicalController(unittest.TestCase):

    def test_01_analytical_ik_workspace_accuracy(self):
        """1. Validate analytical IK accuracy across 1000 reachable workspace points."""
        np.random.seed(42)
        n_samples = 1000
        max_err_l, max_err_r = 0.0, 0.0

        for _ in range(n_samples):
            x = NOMINAL_COM_X + np.random.uniform(-0.06, 0.06)
            y_l = NOMINAL_STANCE_WIDTH_HALF + np.random.uniform(-0.02, 0.02)
            y_r = -NOMINAL_STANCE_WIDTH_HALF + np.random.uniform(-0.02, 0.02)
            z = -NOMINAL_HEIGHT + np.random.uniform(0.01, 0.08)

            target_l = np.array([x, y_l, z])
            q_l = inverse_kinematics(target_l, leg="left")
            fk_l, _ = forward_kinematics(q_l, leg="left")
            err_l = np.linalg.norm(fk_l - target_l)
            if err_l > max_err_l:
                max_err_l = err_l

            target_r = np.array([x, y_r, z])
            q_r = inverse_kinematics(target_r, leg="right")
            fk_r, _ = forward_kinematics(q_r, leg="right")
            err_r = np.linalg.norm(fk_r - target_r)
            if err_r > max_err_r:
                max_err_r = err_r

        print(f"\n[Test 1] Max IK Cartesian Error (1000 samples): Left: {max_err_l*1000:.6f} mm, Right: {max_err_r*1000:.6f} mm")
        self.assertLess(max_err_l, 1e-10)
        self.assertLess(max_err_r, 1e-10)

    def test_02_continuous_walking_5s(self):
        """2. Validate continuous walking forward for 4s without falling."""
        res = run_e2e_test("前进运动", mode="walk", vx=0.20, duration=4.0)
        print(f"\n[Test 2] Continuous Walking: dx={res['dx']:+.3f}m, min_z={res['min_height']:.3f}m, max_tilt={res['max_tilt']:.1f}°")
        self.assertFalse(res["fell"])
        self.assertGreaterEqual(res["dx"], 0.15)
        self.assertLess(res["max_tilt"], 11.0)

    def test_03_in_place_turning_90_degrees(self):
        """3. Validate in-place turning by >= 90 degrees with stable balance."""
        res = run_e2e_test("原地左转", mode="turn", vyaw=0.55, duration=7.5)
        print(f"\n[Test 3] In-Place Turning: turned={res['total_yaw_deg']:+.1f}°, max_tilt={res['max_tilt']:.1f}°")
        self.assertFalse(res["fell"])
        self.assertGreaterEqual(res["total_yaw_deg"], 90.0)
        self.assertLess(res["max_tilt"], 11.0)

    def test_04_deep_squatting_motion(self):
        """4. Validate deep squatting depth >= 8.0 cm with upright balance."""
        res = run_e2e_test("深蹲起伏", mode="squat", squat_target_h=0.365, duration=3.0)
        depth = res["max_height"] - res["min_height"]
        print(f"\n[Test 4] Deep Squatting: delta_h={depth*100:.1f}cm, max_tilt={res['max_tilt']:.1f}°")
        self.assertFalse(res["fell"])
        self.assertGreaterEqual(depth, 0.080)
        self.assertLess(res["max_tilt"], 3.5)

    def test_05_disturbance_rejection_10n(self):
        """5. Validate 10.0N horizontal disturbance impulse rejection."""
        res = run_e2e_test("10N 抗扰动冲击", mode="walk", vx=0.20, push_force=10.0, push_time_start=1.50, push_duration=0.10, duration=4.0)
        print(f"\n[Test 5] 10N Push: dx={res['dx']:+.3f}m, end_z={res['end_pos'][2]:.3f}m, max_tilt={res['max_tilt']:.1f}°")
        self.assertFalse(res["fell"])
        self.assertGreaterEqual(res["dx"], 0.08)
        self.assertGreaterEqual(res["end_pos"][2], 0.440)
        self.assertLess(res["max_tilt"], 11.5)


if __name__ == "__main__":
    unittest.main()
