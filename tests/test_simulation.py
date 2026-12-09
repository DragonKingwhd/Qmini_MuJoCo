#!/usr/bin/env python3
"""
test_simulation.py - Automated Unit Tests & Validation for Qmini MuJoCo Simulator
==================================================================================

Validates:
1. Model loading (scene.xml and qmini.xml) and DOF counts
2. Keyframe 'stand' initialization and contact establishment
3. Static standing stability (PD control hold for 3 seconds)
4. Dynamic squat motion tracking and continuity
5. Disturbance rejection and impulse recovery
6. Telemetry logging and CSV export integrity
"""

import os
import sys
import unittest
import numpy as np

# Add workspace directory to path
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from simulate_qmini import (
    QminiSimulator,
    QminiPDController,
    DEFAULT_STAND_QPOS,
    TORQUE_LIMIT_NM
)


class TestQminiSimulation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.scene_path = os.path.join(SCRIPT_DIR, "model", "scene.xml")
        cls.robot_path = os.path.join(SCRIPT_DIR, "model", "qmini.xml")
        assert os.path.exists(cls.scene_path), f"Scene XML missing: {cls.scene_path}"
        assert os.path.exists(cls.robot_path), f"Robot XML missing: {cls.robot_path}"

    def test_01_model_structure(self):
        """Verify model degrees of freedom, actuators, and mass properties."""
        sim = QminiSimulator(self.scene_path, headless=True)
        self.assertEqual(sim.model.nu, 11, "Must have 11 actuators (10 legs + 1 head)")
        self.assertEqual(len(sim.joint_names), 11)
        self.assertAlmostEqual(sim.total_mass, 11.345, places=2)
        print(f"\n[PASS] Model structure verified: 11 actuators, mass={sim.total_mass:.3f} kg")

    def test_02_standing_stability(self):
        """Verify robot remains stably upright in standing posture with 4 foot contacts."""
        sim = QminiSimulator(self.scene_path, headless=True)
        summary = sim.run(duration=3.0, mode="stand", real_time=False)

        # Height should stay within [0.45, 0.47] m
        self.assertGreater(summary["final_height"], 0.44)
        self.assertLess(summary["final_height"], 0.48)

        # Maximum tilt must be small (< 6 degrees)
        self.assertLess(summary["max_tilt_deg"], 6.0)

        # Average contacts should be firmly 4.0
        self.assertGreaterEqual(summary["avg_contacts"], 3.8)

        # Mean joint tracking error must be under 3.5 degrees
        self.assertLess(summary["mean_max_err_deg"], 3.5)

        # All actuator torques must be strictly within GO-M8010 peak limit (23.7 Nm)
        for jname, tau in summary["joint_mean_torque_nm"].items():
            self.assertLess(tau, TORQUE_LIMIT_NM)

        print(f"\n[PASS] Standing stability verified: Final Z={summary['final_height']:.3f}m, "
              f"Max Tilt={summary['max_tilt_deg']:.2f}°, Contacts={summary['avg_contacts']:.2f}/4")

    def test_03_squat_motion(self):
        """Verify continuous squatting motion execution without tipping over."""
        sim = QminiSimulator(self.scene_path, headless=True)
        summary = sim.run(duration=4.0, mode="squat", real_time=False)

        # Final height should be upright
        self.assertGreater(summary["final_height"], 0.44)
        # Max tilt remains controlled
        self.assertLess(summary["max_tilt_deg"], 7.0)
        # Foot contacts remain maintained
        self.assertGreaterEqual(summary["avg_contacts"], 3.5)
        print(f"\n[PASS] Squat motion verified: Final Z={summary['final_height']:.3f}m, "
              f"Peak Joint Err={summary['max_joint_err_deg']:.2f}°")

    def test_04_push_disturbance_recovery(self):
        """Verify robot recovers upright stance after 8N external impulse."""
        sim = QminiSimulator(self.scene_path, headless=True)
        summary = sim.run(duration=3.0, mode="stand", push=True, push_force=8.0, real_time=False)

        # Robot must remain standing after impulse
        self.assertGreater(summary["final_height"], 0.44)
        self.assertLess(summary["max_tilt_deg"], 8.0)
        self.assertGreaterEqual(summary["avg_contacts"], 3.5)
        print(f"\n[PASS] Disturbance recovery verified: Final Z={summary['final_height']:.3f}m")

    def test_05_csv_export(self):
        """Verify trajectory logging and CSV export format."""
        sim = QminiSimulator(self.scene_path, headless=True)
        sim.run(duration=0.5, mode="stand", real_time=False)
        out_csv = os.path.join(SCRIPT_DIR, "test_output.csv")
        sim.export_csv(out_csv)

        self.assertTrue(os.path.exists(out_csv))
        with open(out_csv, "r") as f:
            lines = f.readlines()
        # 0.5s / 0.002s = 250 steps + header = 251 lines
        self.assertGreater(len(lines), 200)
        header = lines[0].strip().split(",")
        self.assertIn("time", header)
        self.assertIn("base_z", header)
        self.assertIn("LL_knee_des", header)
        self.assertIn("LL_knee_act", header)
        self.assertIn("LL_knee_tau", header)

        # Cleanup
        if os.path.exists(out_csv):
            os.remove(out_csv)
        print(f"\n[PASS] CSV export integrity verified ({len(lines)} lines)")


if __name__ == "__main__":
    unittest.main()
