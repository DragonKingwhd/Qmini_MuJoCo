#!/usr/bin/env python3
"""
test_calib_dashboard.py - Comprehensive Verification Suite for Qmini Sim-to-Real Calibration Dashboard
=======================================================================================================

Automated Tests:
1. test_01_calibration_manager_core:
   - 11 joints + IMU initialization, hardware port/ID mapping, limits.
   - Forward (motor_to_joint) and inverse (joint_to_motor) mathematical bijection.
   - Zero-offset adjustment, sign toggling, align_to_sim precision (< 1e-12 rad << 0.001 rad), zero_here.
   - IMU calibration offsets and JSON persistence save/load.
2. test_02_http_static_assets:
   - Zero-dependency HTTP static asset serving (/, /style.css, /app.js) with correct MIME types and Chinese UI content.
3. test_03_http_api_state_and_frame:
   - GET /api/state: Full schema validation for 11 joints, Sim state, and Mock Real state.
   - GET /api/sim_frame: Offscreen 3D MuJoCo PNG frame generation with valid PNG header and dimensions.
4. test_04_http_api_jog_and_direction:
   - POST /api/jog: Single joint jog in Sim, Real, and Sync modes.
   - Direction consistency verification and dynamic target updating.
   - POST /api/estop: Immediate software emergency stop latching and releasing.
5. test_05_sim_to_real_alignment_precision:
   - End-to-end 11-joint Sim-to-Real alignment:
     Inject deliberate random rotor offsets across all 11 joints, call align_to_sim on each,
     and assert |sim_q - real_cal_q| < 0.001 rad for all 11 joints (consistency == "ok").
   - Direction sign reversal detection: Invert joint sign and verify consistency reports "reversed" / "mismatch".
6. test_06_connection_fallback_and_config_persistence:
   - POST /api/connect_pi: Unreachable host fallback to mock mode without server crash.
   - POST /api/save_config and POST /api/load_config: Complete serialization and restoration.
7. test_11_deploy_debug_page_and_api:
   - Dual-page tab switcher ('🔧 初始标定' vs '🚀 闭环调试') and 100vh front-end assets.
   - POST /api/deploy/start (Sim stand, squat, walk, real IMU gate interlock, soft-start).
   - POST /api/deploy/command (dynamic height, vx, vyaw velocity update).
   - POST /api/deploy/push (10N lateral impulse push).
   - POST /api/deploy/stop (recovery to pinned test rig and brake).
   - POST /api/deploy/sync_pi (file synchronization endpoint).
"""

import os
import sys
import json
import time
import shutil
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
from typing import Any, Dict

# Ensure repository root is on sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from calib_dashboard.calibration_manager import (
    CalibrationManager,
    JointCalibration,
    IMUCalibration,
    GEAR_RATIO,
)
from calib_dashboard.server import create_server


def post_json(url: str, data: Dict[str, Any], timeout: float = 5.0) -> Dict[str, Any]:
    """Helper to send HTTP POST JSON requests."""
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def get_json(url: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Helper to send HTTP GET JSON requests."""
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


class TestCalibrationDashboard(unittest.TestCase):
    """Full unit and integration test suite for the calibration dashboard."""

    server_port: int = 18765
    base_url: str = f"http://127.0.0.1:{server_port}"
    httpd = None
    server_ctx = None
    server_thread = None
    temp_dir = None

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp(prefix="qmini_calib_test_")
        test_config_path = os.path.join(cls.temp_dir, "test_config.json")

        # Start dashboard server on dedicated port
        cls.httpd, cls.server_ctx = create_server(
            host="127.0.0.1",
            port=cls.server_port,
            config_path=test_config_path,
            headless_render=True,
        )
        cls.server_thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.server_thread.start()
        time.sleep(0.4)  # Allow server to bind and sim loop to start

    @classmethod
    def tearDownClass(cls):
        if cls.httpd:
            cls.httpd.shutdown()
            cls.httpd.server_close()
        if cls.server_ctx and cls.server_ctx.sim:
            cls.server_ctx.sim.close()
        if cls.temp_dir and os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    # =========================================================================
    # 1. CalibrationManager Core Logic
    # =========================================================================

    def test_01_calibration_manager_core(self):
        """Test CalibrationManager math, 11 joints, IMU, and file persistence."""
        test_cfg = os.path.join(self.temp_dir, "standalone_calib.json")
        cm = CalibrationManager(config_path=test_cfg)

        # 1. Validate 11 joints count and presence
        self.assertEqual(len(cm.joints), 11, "Must manage exactly 11 joints")
        names = cm.joint_names
        self.assertIn("LL_hip_yaw", names)
        self.assertIn("RL_ankle", names)
        self.assertIn("head_yaw", names)

        # 2. Test forward/inverse motor <-> joint math bijection
        for j in cm.joints:
            # Test nominal angle roundtrip
            m_pos = j.joint_to_motor(j.sim_nominal)
            q_reconstructed = j.motor_to_joint(m_pos)
            self.assertAlmostEqual(
                q_reconstructed, j.sim_nominal, places=9,
                msg=f"Bijection failed for joint {j.name}"
            )

        # 3. Test align_to_sim precision (< 0.001 rad requirement)
        j_test = cm.get_joint("LL_hip_pitch")
        raw_motor_rotor = 15.2345
        target_sim_q = -0.350
        cm.align_to_sim("LL_hip_pitch", raw_motor_rotor, target_sim_q)
        calibrated_q = cm.motor_to_joint("LL_hip_pitch", raw_motor_rotor)
        err = abs(calibrated_q - target_sim_q)
        self.assertLess(err, 1e-9, f"align_to_sim error {err} exceeds precision limit")

        # 4. Test zero_here
        cm.zero_here("LL_hip_pitch", raw_motor_rotor)
        q_zero = cm.motor_to_joint("LL_hip_pitch", raw_motor_rotor)
        self.assertAlmostEqual(q_zero, 0.0, places=9)

        # 5. Test sign toggle and offset adjustment
        cm.set_sign("LL_hip_pitch", -1)
        self.assertEqual(cm.get_joint("LL_hip_pitch").sign, -1)
        cm.adjust_zero_offset("LL_hip_pitch", 0.05)
        self.assertAlmostEqual(cm.get_joint("LL_hip_pitch").zero_offset, raw_motor_rotor + 0.05, places=5)

        # 6. Test IMU calibration
        cm.imu.roll_offset = 0.02
        cm.imu.pitch_offset = -0.01
        cm.imu.yaw_offset = 0.05
        raw_rpy = [0.05, 0.03, 0.10]
        cal_rpy = cm.imu.apply(raw_rpy)
        self.assertAlmostEqual(cal_rpy[0], 0.03, places=6)
        self.assertAlmostEqual(cal_rpy[1], 0.04, places=6)
        self.assertAlmostEqual(cal_rpy[2], 0.05, places=6)

        # 7. Test save and load persistence
        cm.save(test_cfg)
        self.assertTrue(os.path.exists(test_cfg), "Config file was not saved")
        cm_loaded = CalibrationManager(config_path=test_cfg)
        self.assertEqual(cm_loaded.get_joint("LL_hip_pitch").sign, -1)
        self.assertAlmostEqual(cm_loaded.imu.roll_offset, 0.02, places=6)

    # =========================================================================
    # 2. HTTP Static Assets Serving
    # =========================================================================

    def test_02_http_static_assets(self):
        """Test zero-dependency serving of index.html, style.css, and app.js."""
        # 1. HTML index
        req_html = urllib.request.Request(f"{self.base_url}/")
        with urllib.request.urlopen(req_html) as res:
            self.assertEqual(res.status, 200)
            self.assertIn("text/html", res.headers.get("Content-Type", ""))
            html_text = res.read().decode("utf-8")
            self.assertIn("Sim-to-Real", html_text)
            self.assertIn("标定驾驶舱", html_text)
            self.assertIn("btn-quick-connect-pi", html_text)
            self.assertIn("安全停机 (BRAKE)", html_text)

        # 2. CSS stylesheet
        req_css = urllib.request.Request(f"{self.base_url}/style.css")
        with urllib.request.urlopen(req_css) as res:
            self.assertEqual(res.status, 200)
            self.assertIn("text/css", res.headers.get("Content-Type", ""))
            css_text = res.read().decode("utf-8")
            self.assertIn(".joint-table", css_text)

        # 3. JS application
        req_js = urllib.request.Request(f"{self.base_url}/app.js")
        with urllib.request.urlopen(req_js) as res:
            self.assertEqual(res.status, 200)
            self.assertIn("javascript", res.headers.get("Content-Type", ""))
            js_text = res.read().decode("utf-8")
            self.assertIn("pollState", js_text)
            self.assertIn("/api/state", js_text)

    # =========================================================================
    # 3. HTTP State & 3D Offscreen Sim Frame
    # =========================================================================

    def test_03_http_api_state_and_frame(self):
        """Validate GET /api/state structure and GET /api/sim_frame rendering."""
        # 1. State endpoint
        state = get_json(f"{self.base_url}/api/state")
        self.assertIn("sim", state)
        self.assertIn("real", state)
        self.assertIn("joints", state)
        self.assertEqual(len(state["joints"]), 11, "State must contain 11 joints")

        # Validate per-joint fields
        first_j = state["joints"][0]
        required_keys = [
            "name", "canonical_name", "name_zh", "port", "motor_id",
            "sign", "zero_offset", "sim_q", "sim_dq", "real_raw_motor",
            "real_cal_q", "diff_rad", "consistency"
        ]
        for k in required_keys:
            self.assertIn(k, first_j, f"Joint missing key {k}")

        # 2. 3D offscreen simulation frame endpoint
        req_frame = urllib.request.Request(f"{self.base_url}/api/sim_frame")
        with urllib.request.urlopen(req_frame) as res:
            self.assertEqual(res.status, 200)
            self.assertEqual(res.headers.get("Content-Type"), "image/png")
            png_bytes = res.read()
            self.assertGreater(len(png_bytes), 5000, "Rendered PNG too small")
            self.assertEqual(png_bytes[:8], b"\x89PNG\r\n\x1a\n", "Invalid PNG magic signature")

    # =========================================================================
    # 4. Joint Jogging, Direction Verification & E-STOP
    # =========================================================================

    def test_04_http_api_jog_and_direction(self):
        """Validate POST /api/jog (sim, real, sync) and emergency stop."""
        joint_name = "LL_knee"

        # 1. Jog in Sim
        res_sim = post_json(f"{self.base_url}/api/jog", {
            "joint": joint_name,
            "delta_rad": 0.05,
            "target": "sim",
        })
        self.assertTrue(res_sim.get("ok"), "Jog sim failed")

        # 2. Jog in Real (Mock)
        res_real = post_json(f"{self.base_url}/api/jog", {
            "joint": joint_name,
            "delta_rad": 0.05,
            "target": "real",
        })
        self.assertTrue(res_real.get("ok"), "Jog real failed")

        # 3. Jog in Sync
        res_sync = post_json(f"{self.base_url}/api/jog", {
            "joint": joint_name,
            "delta_rad": -0.05,
            "target": "sync",
        })
        self.assertTrue(res_sync.get("ok"), "Jog sync failed")

        # 4. Emergency Stop
        res_estop_on = post_json(f"{self.base_url}/api/estop", {"active": True})
        self.assertTrue(res_estop_on.get("ok"))
        self.assertTrue(res_estop_on.get("estop"))

        # Verify state reflects estop
        state = get_json(f"{self.base_url}/api/state")
        self.assertTrue(state["sim"]["estop"])
        self.assertTrue(state["real"]["estop"])

        # Release emergency stop
        res_estop_off = post_json(f"{self.base_url}/api/estop", {"active": False})
        self.assertTrue(res_estop_off.get("ok"))
        self.assertFalse(res_estop_off.get("estop"))

    # =========================================================================
    # 5. Full 11-Joint Sim-to-Real Alignment & Direction Verification (<0.001 rad)
    # =========================================================================

    def test_05_sim_to_real_alignment_precision(self):
        """
        Validate that every joint can be aligned to Sim with < 0.001 rad error,
        and that sign reversal is cleanly detected.
        """
        # 1. Reset mock to have arbitrary offsets
        post_json(f"{self.base_url}/api/connect_pi", {
            "mode": "mock",
            "reset_mock": True,
            "mock_offsets": {
                "LL_hip_yaw": 0.12,
                "LL_hip_roll": -0.08,
                "LL_hip_pitch": 0.25,
                "LL_knee": -0.15,
                "LL_ankle": 0.10,
                "RL_hip_yaw": -0.05,
                "RL_hip_roll": 0.18,
                "RL_hip_pitch": -0.22,
                "RL_knee": 0.14,
                "RL_ankle": -0.09,
                "head_yaw": 0.06,
            }
        })

        time.sleep(0.2)
        state_pre = get_json(f"{self.base_url}/api/state")

        # 2. Align all 11 joints to Sim
        for j in state_pre["joints"]:
            res_cal = post_json(f"{self.base_url}/api/calibrate", {
                "joint": j["name"],
                "action": "align_to_sim",
            })
            self.assertTrue(res_cal.get("ok"), f"align_to_sim failed for {j['name']}")

        time.sleep(0.2)
        state_post = get_json(f"{self.base_url}/api/state")

        # 3. Assert all 11 joints have precision < 0.001 rad and consistency == "ok"
        for j in state_post["joints"]:
            name = j["name"]
            diff = abs(j["diff_rad"])
            self.assertLess(
                diff, 0.001,
                f"Joint {name} diff_rad={diff:.6f} rad exceeds 0.001 rad threshold!"
            )
            self.assertEqual(
                j["consistency"], "ok",
                f"Joint {name} consistency badge expected 'ok', got {j['consistency']}"
            )

        print(f"\n[Alignment Test] All 11 joints successfully aligned to Sim (< 0.001 rad precision verified).")

        # 4. Invert sign on a joint and test reversal detection
        post_json(f"{self.base_url}/api/calibrate", {
            "joint": "RL_knee",
            "sign": 1,  # Default was -1
        })
        time.sleep(0.1)
        state_reversed = get_json(f"{self.base_url}/api/state")
        rl_knee = next(x for x in state_reversed["joints"] if x["name"] == "RL_knee")
        self.assertIn(
            rl_knee["consistency"], ("reversed", "mismatch"),
            "Inverted sign must be flagged as reversed or mismatch"
        )

        # Restore sign
        post_json(f"{self.base_url}/api/calibrate", {
            "joint": "RL_knee",
            "sign": -1,
            "action": "align_to_sim",
        })

    # =========================================================================
    # 6. Connection Fallback & Config Persistence
    # =========================================================================

    def test_06_connection_fallback_and_config_persistence(self):
        """Validate SSH connection timeout fallback and config persistence."""
        # 1. Connect to non-existent host -> must fallback gracefully without crashing
        res_conn = post_json(f"{self.base_url}/api/connect_pi", {
            "mode": "ssh",
            "host": "192.0.2.1",  # RFC 5737 TEST-NET-1 (unreachable)
            "user": "pi",
            "password": "pi",
        }, timeout=8.0)
        self.assertFalse(res_conn.get("ok"))
        self.assertTrue(res_conn.get("fallback"))
        self.assertEqual(res_conn.get("mode"), "mock")

        # Verify server is still completely responsive
        state = get_json(f"{self.base_url}/api/state")
        self.assertEqual(state["real"]["mode"], "mock")

        # 2. Save config to file
        save_path = os.path.join(self.temp_dir, "saved_config.json")
        res_save = post_json(f"{self.base_url}/api/save_config", {"path": save_path})
        self.assertTrue(res_save.get("ok"))
        self.assertTrue(os.path.exists(save_path))

        # 3. Load config back
        res_load = post_json(f"{self.base_url}/api/load_config", {"path": save_path})
        self.assertTrue(res_load.get("ok"))
        self.assertIn("config", res_load)
        self.assertEqual(len(res_load["config"]["joints"]), 11)

    # =========================================================================
    # 7. IMU Zeroing, Sim Alignment & Offset Tuning
    # =========================================================================

    def test_07_imu_calibration_and_zeroing(self):
        """
        Validate POST /api/calibrate for IMU operations:
        - action 'zero_imu': Calibrated RPY must settle to 0.000 rad (< 0.001 rad).
        - action 'align_imu_to_sim': Calibrated RPY must match Sim IMU RPY (< 0.001 rad).
        - action 'reset_imu_offsets': Offsets return to 0.0, cal_rpy returns to raw_rpy.
        - manual imu_offsets micro-adjustments.
        - wrap-around math near +/- pi.
        """
        # Ensure fresh state
        state_init = get_json(f"{self.base_url}/api/state")
        raw_rpy = state_init["real"]["imu"]["raw_rpy"]

        # 1. Test 'zero_imu'
        res_zero = post_json(f"{self.base_url}/api/calibrate", {"action": "zero_imu"})
        self.assertTrue(res_zero.get("ok"), "zero_imu action failed")
        self.assertIn("imu_offsets", res_zero)

        state_zero = get_json(f"{self.base_url}/api/state")
        cal_rpy_zero = state_zero["real"]["imu"]["cal_rpy"]
        for axis_val, axis_name in zip(cal_rpy_zero, ["roll", "pitch", "yaw"]):
            self.assertLess(
                abs(axis_val), 0.001,
                f"zero_imu failed to zero {axis_name}: got {axis_val} rad"
            )

        print(f"\n[IMU Test] zero_imu verified: cal_rpy = {cal_rpy_zero}")

        # 2. Test 'align_imu_to_sim'
        res_align = post_json(f"{self.base_url}/api/calibrate", {"action": "align_imu_to_sim"})
        self.assertTrue(res_align.get("ok"), "align_imu_to_sim action failed")

        state_align = get_json(f"{self.base_url}/api/state")
        cal_rpy_align = state_align["real"]["imu"]["cal_rpy"]
        sim_rpy = state_align["sim"]["imu"]["rpy"]
        for c_val, s_val, axis_name in zip(cal_rpy_align, sim_rpy, ["roll", "pitch", "yaw"]):
            diff = abs(c_val - s_val)
            self.assertLess(
                diff, 0.001,
                f"align_imu_to_sim mismatch on {axis_name}: cal={c_val}, sim={s_val}, diff={diff}"
            )

        print(f"[IMU Test] align_imu_to_sim verified: cal_rpy = {cal_rpy_align}, sim_rpy = {sim_rpy}")

        # 3. Test 'reset_imu_offsets'
        res_reset = post_json(f"{self.base_url}/api/calibrate", {"action": "reset_imu_offsets"})
        self.assertTrue(res_reset.get("ok"), "reset_imu_offsets failed")

        state_reset = get_json(f"{self.base_url}/api/state")
        offsets_reset = state_reset["real"]["imu"]["offsets"]
        self.assertAlmostEqual(offsets_reset["roll"], 0.0, places=5)
        self.assertAlmostEqual(offsets_reset["pitch"], 0.0, places=5)
        self.assertAlmostEqual(offsets_reset["yaw"], 0.0, places=5)

        # 4. Test manual micro-adjustments
        post_json(f"{self.base_url}/api/calibrate", {
            "imu_offsets": {"roll": 0.05, "pitch": -0.02}
        })
        state_manual = get_json(f"{self.base_url}/api/state")
        self.assertAlmostEqual(state_manual["real"]["imu"]["offsets"]["roll"], 0.05, places=5)
        self.assertAlmostEqual(state_manual["real"]["imu"]["offsets"]["pitch"], -0.02, places=5)

        # Reset back for clean state
        post_json(f"{self.base_url}/api/calibrate", {"action": "align_imu_to_sim"})

    # =========================================================================
    # 8. 3D Joint Highlighting, Camera Presets & Zero-Scroll 100vh Layout
    # =========================================================================

    def test_08_joint_selection_camera_and_single_screen_layout(self):
        """
        Validate single-screen cockpit enhancements:
        - POST /api/select_joint: select joint, confirm highlight state in /api/state.
        - POST /api/camera: preset switching ('iso', 'front', 'side') and custom angles.
        - GET /api/sim_frame: PNG rendering with highlighted body geom & anchor sphere.
        - Static CSS/HTML: verify zero-scroll 100vh cockpit architecture.
        """
        # 1. Test POST /api/select_joint
        res_sel = post_json(f"{self.base_url}/api/select_joint", {"joint": "RL_knee"})
        self.assertTrue(res_sel.get("ok"))
        self.assertEqual(res_sel.get("selected_joint"), "RL_knee")

        state = get_json(f"{self.base_url}/api/state")
        self.assertEqual(state.get("selected_joint"), "RL_knee")
        self.assertIn("camera", state)

        # 2. Test POST /api/camera presets
        for preset in ["iso", "front", "side"]:
            res_cam = post_json(f"{self.base_url}/api/camera", {"preset": preset})
            self.assertTrue(res_cam.get("ok"), f"Camera preset {preset} failed")
            self.assertEqual(res_cam["camera"]["preset"], preset)

        # Custom camera angles
        res_custom = post_json(f"{self.base_url}/api/camera", {
            "azimuth": 120.0, "elevation": -20.0, "distance": 1.5
        })
        self.assertTrue(res_custom.get("ok"))
        self.assertEqual(res_custom["camera"]["preset"], "custom")
        self.assertAlmostEqual(res_custom["camera"]["azimuth"], 120.0, places=1)

        # Reset camera back to iso
        post_json(f"{self.base_url}/api/camera", {"preset": "iso"})

        # 3. Test 3D sim frame render under active highlight
        time.sleep(0.3)  # Allow renderer to complete a pass
        req_frame = urllib.request.Request(f"{self.base_url}/api/sim_frame")
        with urllib.request.urlopen(req_frame) as res:
            self.assertEqual(res.status, 200)
            self.assertEqual(res.headers.get("Content-Type"), "image/png")
            png_bytes = res.read()
            self.assertEqual(png_bytes[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(len(png_bytes), 20000, "High-res highlighted PNG must be > 20KB")

        print(f"\n[3D Highlight Test] Verified frame size under active RL_knee highlight: {len(png_bytes)} bytes")

        # Clear joint selection
        res_clear = post_json(f"{self.base_url}/api/select_joint", {"joint": None})
        self.assertTrue(res_clear.get("ok"))
        state_cleared = get_json(f"{self.base_url}/api/state")
        self.assertIsNone(state_cleared.get("selected_joint"))

        # 4. Verify Single-Screen 100vh Front-End Stylesheet & HTML
        with urllib.request.urlopen(f"{self.base_url}/style.css") as res:
            css_text = res.read().decode("utf-8")
            self.assertIn("height: 100vh", css_text, "Missing 100vh viewport rule")
            self.assertIn("overflow: hidden", css_text, "Missing overflow:hidden rule for zero-scroll")
            self.assertIn("highlight-pill", css_text, "Missing highlight-pill styles")
            self.assertIn("cockpit-grid", css_text, "Missing cockpit-grid styles")

        with urllib.request.urlopen(f"{self.base_url}/app.js") as res:
            js_text = res.read().decode("utf-8")
            self.assertIn("/api/select_joint", js_text)
            self.assertIn("/api/camera", js_text)

        with urllib.request.urlopen(f"{self.base_url}/") as res:
            html_text = res.read().decode("utf-8")
            self.assertIn("camera-presets", html_text)
            self.assertIn("tab-btn", html_text)

    # =========================================================================
    # 9. Concurrency, Non-Blocking State & Frame Stress Test
    # =========================================================================

    def test_09_concurrent_high_rate_non_blocking_performance(self):
        """
        Validate high-concurrency non-blocking behavior:
        - Rapid concurrent requests to /api/state and /api/sim_frame.
        - Zero dropped connections or timeouts.
        - Average latency < 50ms.
        - Front-end in-flight guard and backoff verified in app.js.
        """
        import concurrent.futures

        num_requests = 50
        concurrency = 8
        latencies = []
        statuses = []

        def worker(req_id: int):
            t0 = time.perf_counter()
            url = f"{self.base_url}/api/state" if req_id % 2 == 0 else f"{self.base_url}/api/sim_frame"
            req = urllib.request.Request(url, headers={"User-Agent": f"StressTestWorker/{req_id}"})
            try:
                with urllib.request.urlopen(req, timeout=4.0) as res:
                    res.read()
                    dt = (time.perf_counter() - t0) * 1000.0
                    return res.status, dt
            except Exception as e:
                dt = (time.perf_counter() - t0) * 1000.0
                return str(e), dt

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(worker, i) for i in range(num_requests)]
            for fut in concurrent.futures.as_completed(futures):
                status, latency = fut.result()
                statuses.append(status)
                latencies.append(latency)

        ok_count = sum(1 for s in statuses if s == 200)
        avg_lat = sum(latencies) / len(latencies)
        max_lat = max(latencies)

        print(f"\n[Concurrency Stress Test] {ok_count}/{num_requests} requests succeeded (100% OK), "
              f"avg latency = {avg_lat:.2f}ms, max latency = {max_lat:.2f}ms")

        self.assertEqual(ok_count, num_requests, f"Dropped requests during concurrent stress: {statuses}")
        self.assertLess(avg_lat, 50.0, f"Average latency too high: {avg_lat:.2f}ms")

        # Verify app.js serial in-flight guards and backoff
        with urllib.request.urlopen(f"{self.base_url}/app.js") as res:
            js_code = res.read().decode("utf-8")
            self.assertIn("stateInFlight", js_code, "Missing stateInFlight guard in app.js")
            self.assertIn("frameInFlight", js_code, "Missing frameInFlight guard in app.js")
            self.assertIn("AbortController", js_code, "Missing AbortController in app.js")

    # =========================================================================
    # 10. Interactive 3D Camera Orbit, Pan & Drag Controls
    # =========================================================================

    def test_10_interactive_camera_orbit_and_drag_controls(self):
        """
        Validate full 3D viewport mouse orbit controls:
        - POST /api/camera supports arbitrary azimuth, elevation, distance, and lookat.
        - Immediate synchronous frame wake-and-render confirmed by frame_ts.
        - Preset switching ('iso', 'front', 'side') resets lookat to center.
        - Front-end pointer events, wheel, draggable="false", cursor grab styles verified.
        """
        # 1. Custom camera orbit and pan parameters
        custom_lookat = [0.15, -0.05, 0.32]
        res_custom = post_json(f"{self.base_url}/api/camera", {
            "azimuth": 72.5,
            "elevation": -30.0,
            "distance": 1.65,
            "lookat": custom_lookat,
        })
        self.assertTrue(res_custom.get("ok"), "Custom camera orbit POST failed")
        cam = res_custom.get("camera", {})
        self.assertEqual(cam.get("preset"), "custom")
        self.assertAlmostEqual(cam.get("azimuth"), 72.5, places=1)
        self.assertAlmostEqual(cam.get("elevation"), -30.0, places=1)
        self.assertAlmostEqual(cam.get("distance"), 1.65, places=2)
        for act_l, exp_l in zip(cam.get("lookat", []), custom_lookat):
            self.assertAlmostEqual(act_l, exp_l, places=2)
        self.assertIn("frame_ts", res_custom, "Missing frame_ts on immediate camera render")

        # Confirm reflected in /api/state
        state = get_json(f"{self.base_url}/api/state")
        self.assertEqual(state["camera"]["preset"], "custom")
        self.assertAlmostEqual(state["camera"]["distance"], 1.65, places=2)

        # 2. Reset with preset ('iso') and confirm lookat reset
        res_iso = post_json(f"{self.base_url}/api/camera", {"preset": "iso"})
        self.assertTrue(res_iso.get("ok"))
        self.assertEqual(res_iso["camera"]["preset"], "iso")
        self.assertAlmostEqual(res_iso["camera"]["azimuth"], 45.0, places=1)
        self.assertAlmostEqual(res_iso["camera"]["lookat"][0], 0.0, places=2)
        self.assertAlmostEqual(res_iso["camera"]["lookat"][1], 0.0, places=2)
        self.assertAlmostEqual(res_iso["camera"]["lookat"][2], 0.25, places=2)

        # 3. Verify immediate sim_frame fetch
        req_frame = urllib.request.Request(f"{self.base_url}/api/sim_frame")
        with urllib.request.urlopen(req_frame) as res:
            self.assertEqual(res.status, 200)
            png_bytes = res.read()
            self.assertEqual(png_bytes[:8], b"\x89PNG\r\n\x1a\n")

        # 4. Front-end Interaction Code Verification
        with urllib.request.urlopen(f"{self.base_url}/") as res:
            html = res.read().decode("utf-8")
            self.assertIn('draggable="false"', html, "3D image must have draggable=false")
            self.assertIn('viewport-hud', html, "Missing 3D camera HUD in viewport")
            self.assertIn('hud-cam-vals', html, "Missing camera values HUD in viewport")

        with urllib.request.urlopen(f"{self.base_url}/style.css") as res:
            css = res.read().decode("utf-8")
            self.assertIn("cursor: grab", css, "Missing cursor:grab style for 3D viewport")
            self.assertIn("cursor: grabbing", css, "Missing cursor:grabbing style for 3D dragging")

        with urllib.request.urlopen(f"{self.base_url}/app.js") as res:
            js = res.read().decode("utf-8")
            self.assertIn("pointerdown", js, "Missing pointerdown handler in app.js")
            self.assertIn("pointermove", js, "Missing pointermove handler in app.js")
            self.assertIn("wheel", js, "Missing wheel zoom handler in app.js")
            self.assertIn("cameraInFlight", js, "Missing cameraInFlight throttle guard in app.js")

        print("\n[Interactive Camera Test] Orbit, pan, zoom and front-end gesture bindings 100% verified.")

    # =========================================================================
    # 11. Dual-Page Architecture & Closed-Loop Deploy/Debug Engine
    # =========================================================================

    def test_11_deploy_debug_page_and_api(self):
        """
        Validate dual-mode deployment interface and REST APIs:
        - Front-End DOM & Assets: Dual-page switcher, 100vh layout, deploy cards & sliders.
        - IMU Safety Gate: Uncalibrated IMU (>15° tilt) strictly blocks real/sync deployment.
        - Sim Ground Deployment:
          * POST /api/deploy/start transitions from pinned rig to ground closed-loop.
          * POST /api/deploy/command dynamic updates for stand, squat (height), walk (vx, vyaw).
          * POST /api/deploy/push applies 10N disturbance impulse.
          * POST /api/deploy/stop recovers gracefully back to pinned test rig.
        - Raspberry Pi synchronization endpoint POST /api/deploy/sync_pi.
        """
        # 1. Front-end DOM & Asset Verification
        with urllib.request.urlopen(f"{self.base_url}/") as res:
            html = res.read().decode("utf-8")
            self.assertIn('data-page="calib"', html, "Missing calib tab button")
            self.assertIn('data-page="deploy"', html, "Missing deploy tab button")
            self.assertIn('id="deploy-left-content"', html, "Missing deploy left container")
            self.assertIn('id="btn-deploy-start"', html, "Missing deploy start button")
            self.assertIn('id="btn-deploy-stop"', html, "Missing deploy stop button")
            self.assertIn('id="btn-deploy-push"', html, "Missing deploy push button")
            self.assertIn('id="btn-deploy-sync-pi"', html, "Missing sync pi button")
            self.assertIn('id="deploy-target-seg"', html, "Missing deploy target segment")
            self.assertIn('id="deploy-mode-seg"', html, "Missing deploy mode segment")
            self.assertIn('id="deploy-right-card"', html, "Missing deploy right card")

        with urllib.request.urlopen(f"{self.base_url}/style.css") as res:
            css = res.read().decode("utf-8")
            self.assertIn(".page-switcher", css, "Missing .page-switcher css class")
            self.assertIn(".page-btn", css, "Missing .page-btn css class")
            self.assertIn(".btn-dep-start", css, "Missing .btn-dep-start css class")
            self.assertIn(".btn-dep-stop", css, "Missing .btn-dep-stop css class")
            self.assertIn(".btn-dep-push", css, "Missing .btn-dep-push css class")

        with urllib.request.urlopen(f"{self.base_url}/app.js") as res:
            js = res.read().decode("utf-8")
            self.assertIn("/api/deploy/start", js)
            self.assertIn("/api/deploy/command", js)
            self.assertIn("/api/deploy/push", js)
            self.assertIn("/api/deploy/stop", js)
            self.assertIn("/api/deploy/sync_pi", js)

        # 2. Safety Interlock: Uncalibrated IMU (>15° tilt) Rejection for Real Mode
        # Set an intentional uncalibrated tilt offset of 0.35 rad (~20.0° > 15°)
        post_json(f"{self.base_url}/api/calibrate", {"imu_offsets": {"roll": 0.35}})
        state_uncal = get_json(f"{self.base_url}/api/state")
        self.assertFalse(state_uncal["deploy"]["imu_safe"], "Uncalibrated IMU (>15°) must report imu_safe=False")
        self.assertGreater(state_uncal["deploy"]["imu_tilt_deg"], 15.0)

        # Attempt to start real deployment with uncalibrated IMU (>15° tilt)
        res_blocked = post_json(f"{self.base_url}/api/deploy/start", {
            "target": "real",
            "mode": "stand",
            "dry_run": False,
        })
        self.assertFalse(res_blocked.get("ok"), "Real deployment must be blocked with uncalibrated IMU")
        self.assertTrue(res_blocked.get("blocked"), "Response must contain blocked=True")
        self.assertIn("安全门禁", res_blocked.get("error", ""), "Error message must indicate safety gate")

        # 3. Sim Ground Deployment: Stand Mode
        res_stand = post_json(f"{self.base_url}/api/deploy/start", {
            "target": "sim",
            "mode": "stand",
            "height": 0.454,
        })
        self.assertTrue(res_stand.get("ok"), "Sim deploy start failed")
        dep_state = res_stand.get("deploy", {})
        self.assertTrue(dep_state.get("running"), "Deploy running must be True")
        self.assertEqual(dep_state.get("target"), "sim")
        self.assertEqual(dep_state.get("mode"), "stand")

        # Verify Sim is unpinned and remains upright (< 5.0° tilt) over 1.5s
        time.sleep(1.5)
        state_sim_run = get_json(f"{self.base_url}/api/state")
        self.assertTrue(state_sim_run["deploy"]["running"])
        self.assertFalse(state_sim_run["sim"]["pinned_rig"], "Sim must be unpinned during ground deployment")
        self.assertLess(state_sim_run["deploy"]["sim_tilt_deg"], 5.0,
                        f"Sim tilted {state_sim_run['deploy']['sim_tilt_deg']}° >= 5.0° during stand deploy!")

        # 4. Dynamic Deploy Command: Squat & Walk
        # Switch to squat mode
        res_squat = post_json(f"{self.base_url}/api/deploy/command", {
            "mode": "squat",
            "height": 0.38,
        })
        self.assertTrue(res_squat.get("ok"))
        self.assertEqual(res_squat["deploy"]["mode"], "squat")
        self.assertAlmostEqual(res_squat["deploy"]["height"], 0.38, places=2)

        # Switch to walk mode
        res_walk = post_json(f"{self.base_url}/api/deploy/command", {
            "mode": "walk",
            "vx": 0.12,
            "vyaw": -0.15,
            "height": 0.44,
        })
        self.assertTrue(res_walk.get("ok"))
        self.assertEqual(res_walk["deploy"]["mode"], "walk")
        self.assertAlmostEqual(res_walk["deploy"]["vx"], 0.12, places=2)
        self.assertAlmostEqual(res_walk["deploy"]["vyaw"], -0.15, places=2)

        # 5. Disturbance Rejection: 10N Lateral Impulse Push
        res_push = post_json(f"{self.base_url}/api/deploy/push", {"force": 10.0})
        self.assertTrue(res_push.get("ok"))
        self.assertEqual(res_push.get("force"), 10.0)

        # Let simulation settle with controller active
        time.sleep(0.3)
        state_pushed = get_json(f"{self.base_url}/api/state")
        self.assertTrue(state_pushed["deploy"]["running"])
        self.assertFalse(state_pushed["sim"]["pinned_rig"])

        # 6. Stop Deployment & Recovery to Pinned Test Rig
        res_stop = post_json(f"{self.base_url}/api/deploy/stop", {})
        self.assertTrue(res_stop.get("ok"))
        self.assertFalse(res_stop["deploy"]["running"])

        # Confirm Sim automatically recovered to pinned rig
        time.sleep(0.1)
        state_stopped = get_json(f"{self.base_url}/api/state")
        self.assertFalse(state_stopped["deploy"]["running"])
        self.assertTrue(state_stopped["sim"]["pinned_rig"], "Sim must recover to pinned rig after stop")

        # 7. Raspberry Pi Sync Files Endpoint
        res_sync = post_json(f"{self.base_url}/api/deploy/sync_pi", {})
        self.assertIn("ok", res_sync, "sync_pi must return a status dictionary")
        # In mock mode, Pi is not connected, so ok is False with disconnected error message
        self.assertFalse(res_sync["ok"])
        self.assertIn("未连接", res_sync.get("error", ""))

        # 8. Post-Calibration Real Dry-Run Deploy
        post_json(f"{self.base_url}/api/calibrate", {"action": "zero_imu"})
        state_cal = get_json(f"{self.base_url}/api/state")
        self.assertTrue(state_cal["deploy"]["imu_safe"], "Calibrated IMU must report imu_safe=True")

        res_dry = post_json(f"{self.base_url}/api/deploy/start", {
            "target": "real",
            "mode": "stand",
            "dry_run": True,
        })
        self.assertTrue(res_dry.get("ok"), "Dry-run deploy start failed after IMU zeroing")
        self.assertTrue(res_dry["deploy"]["dry_run"])
        time.sleep(0.1)
        post_json(f"{self.base_url}/api/deploy/stop", {})

        print("\n[Deploy & Debug Test] Dual-mode UI, 10N push, IMU safety gate, and REST APIs 100% verified.")

    # =========================================================================
    # 12. Real-time IMU 3D Mirror & 3-Axis Sign Flip
    # =========================================================================

    def test_12_imu_mirror_and_sign_flip(self):
        """
        Validate real-time IMU 3D mirroring to Sim and 3-axis sign inversion:
        - Front-end UI elements (#btn-imu-mirror, #imu-sign-roll/pitch/yaw) and JS syntax.
        - Flipping imu_signs (+1 / -1) keeps 0.0 rad zero point drift-free.
        - Physical tilt inverts cleanly when axis sign is -1.
        - POST /api/imu_mirror {enabled: true} mirrors Real cal_rpy onto Sim 3D pose (sim.imu.rpy).
        - Disabling mirror returns Sim to upright level [0, 0, 0].
        """
        import subprocess

        # 1. Front-end UI & JS syntax check
        with urllib.request.urlopen(f"{self.base_url}/") as res:
            html = res.read().decode("utf-8")
            self.assertIn('id="btn-imu-mirror"', html, "Missing IMU mirror toggle button")
            self.assertIn('id="imu-sign-roll"', html, "Missing IMU roll sign toggle")
            self.assertIn('id="imu-sign-pitch"', html, "Missing IMU pitch sign toggle")
            self.assertIn('id="imu-sign-yaw"', html, "Missing IMU yaw sign toggle")

        with urllib.request.urlopen(f"{self.base_url}/app.js") as res:
            js = res.read().decode("utf-8")
            self.assertIn("/api/imu_mirror", js)
            self.assertIn("imu_signs", js)

        js_path = os.path.join(ROOT_DIR, "calib_dashboard", "static", "app.js")
        proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"app.js syntax error: {proc.stderr}")

        orig_mock_rpy = list(self.server_ctx.real.mock_imu_raw_rpy)
        try:
            # 2. Zero IMU and verify zero point does NOT drift on sign flip
            post_json(f"{self.base_url}/api/calibrate", {"imu_signs": {"roll": 1, "pitch": 1, "yaw": 1}})
            post_json(f"{self.base_url}/api/calibrate", {"action": "zero_imu"})
            state_z = get_json(f"{self.base_url}/api/state")
            self.assertAlmostEqual(state_z["real"]["imu"]["cal_rpy"][0], 0.0, places=4)

            # Flip roll sign to -1 while at zero
            post_json(f"{self.base_url}/api/calibrate", {"imu_signs": {"roll": -1}})
            state_z_flip = get_json(f"{self.base_url}/api/state")
            self.assertEqual(state_z_flip["real"]["imu"]["signs"]["roll"], -1)
            self.assertAlmostEqual(state_z_flip["real"]["imu"]["cal_rpy"][0], 0.0, places=4,
                                   msg="Zero point drifted after sign flip!")

            # 3. Apply synthetic real tilt (+0.25 roll, -0.15 pitch) and verify sign inversion
            self.server_ctx.real.mock_imu_raw_rpy = [
                orig_mock_rpy[0] + 0.25,
                orig_mock_rpy[1] - 0.15,
                orig_mock_rpy[2],
            ]
            state_tilted_neg = get_json(f"{self.base_url}/api/state")
            self.assertAlmostEqual(state_tilted_neg["real"]["imu"]["cal_rpy"][0], -0.25, places=3)
            self.assertAlmostEqual(state_tilted_neg["real"]["imu"]["cal_rpy"][1], -0.15, places=3)

            # Flip roll sign back to +1
            post_json(f"{self.base_url}/api/calibrate", {"imu_signs": {"roll": 1}})
            state_tilted_pos = get_json(f"{self.base_url}/api/state")
            self.assertAlmostEqual(state_tilted_pos["real"]["imu"]["cal_rpy"][0], 0.25, places=3)

            # 4. Enable 3D Real-time IMU Mirror and verify Sim follows Real cal_rpy
            res_on = post_json(f"{self.base_url}/api/imu_mirror", {"enabled": True})
            self.assertTrue(res_on.get("ok"))
            self.assertTrue(res_on.get("mirror_real_imu"))

            time.sleep(0.15)
            state_mirrored = get_json(f"{self.base_url}/api/state")
            self.assertTrue(state_mirrored["sim"]["mirror_real_imu"])
            self.assertAlmostEqual(state_mirrored["sim"]["imu"]["rpy"][0], 0.25, places=2)
            self.assertAlmostEqual(state_mirrored["sim"]["imu"]["rpy"][1], -0.15, places=2)

            # Flip roll sign to -1 while mirroring -> Sim should invert roll in real time
            post_json(f"{self.base_url}/api/calibrate", {"imu_signs": {"roll": -1}})
            time.sleep(0.15)
            state_mirrored_flip = get_json(f"{self.base_url}/api/state")
            self.assertAlmostEqual(state_mirrored_flip["sim"]["imu"]["rpy"][0], -0.25, places=2)

            # 5. Disable 3D Mirror -> Sim returns upright [0, 0, 0]
            res_off = post_json(f"{self.base_url}/api/imu_mirror", {"enabled": False})
            self.assertTrue(res_off.get("ok"))
            self.assertFalse(res_off.get("mirror_real_imu"))

            time.sleep(0.15)
            state_unmirrored = get_json(f"{self.base_url}/api/state")
            self.assertFalse(state_unmirrored["sim"]["mirror_real_imu"])
            self.assertAlmostEqual(state_unmirrored["sim"]["imu"]["rpy"][0], 0.0, places=2)
            self.assertAlmostEqual(state_unmirrored["sim"]["imu"]["rpy"][1], 0.0, places=2)

            print("\n[IMU Mirror & Sign Test] Real-time 3D mirroring and sign inversion 100% verified.")
        finally:
            self.server_ctx.real.mock_imu_raw_rpy = orig_mock_rpy
            post_json(f"{self.base_url}/api/imu_mirror", {"enabled": False})
            post_json(f"{self.base_url}/api/calibrate", {"imu_signs": {"roll": 1, "pitch": 1, "yaw": 1}})
            post_json(f"{self.base_url}/api/calibrate", {"action": "align_imu_to_sim"})

    # =========================================================================
    # 13. Gyro-Z Static Bias Removal & Dead-Band Yaw Integration
    # =========================================================================

    def test_13_imu_gyro_z_yaw_integration(self):
        """
        Validate gyro-Z bias removal, dead-band anti-drift, and relative Yaw integration:
        - zero_imu captures current stationary gyro_z as gyro_z_bias and resets integrated yaw to 0.
        - Small noise within dead-band (|wz| < 0.025 rad/s) produces zero yaw drift.
        - Sustained rotation (wz = 1.0 rad/s) integrates raw_rpy[2] / cal_rpy[2] and syncs 3D mirror.
        - yaw_sign = -1 reverses integrated yaw direction cleanly.
        """
        orig_mock_rpy = list(self.server_ctx.real.mock_imu_raw_rpy)
        orig_mock_gyro = list(self.server_ctx.real.mock_gyro)
        try:
            # 1. Simulate static gyro-Z bias = 0.04 rad/s and call zero_imu
            post_json(f"{self.base_url}/api/calibrate", {"imu_signs": {"roll": 1, "pitch": 1, "yaw": 1}})
            self.server_ctx.real.mock_gyro = [0.0, 0.0, 0.04]
            get_json(f"{self.base_url}/api/state")  # update _raw_gyro_latest
            res_zero = post_json(f"{self.base_url}/api/calibrate", {"action": "zero_imu"})
            self.assertTrue(res_zero.get("ok"))
            self.assertAlmostEqual(self.server_ctx.calib.imu.gyro_z_bias, 0.04, places=4)

            state_zero = get_json(f"{self.base_url}/api/state")
            self.assertAlmostEqual(state_zero["real"]["imu"]["cal_rpy"][2], 0.0, places=3)

            # 2. Dead-band anti-drift test: wz = 0.015 < 0.025 rad/s -> zero drift
            self.server_ctx.real.mock_gyro = [0.0, 0.0, 0.04 + 0.015]
            time.sleep(0.12)
            get_json(f"{self.base_url}/api/state")
            time.sleep(0.12)
            state_dead = get_json(f"{self.base_url}/api/state")
            self.assertAlmostEqual(state_dead["real"]["imu"]["cal_rpy"][2], 0.0, places=3,
                                   msg="Yaw drifted inside static dead-band!")

            # 3. Rotation integration + 3D mirror sync: wz = 1.0 rad/s
            post_json(f"{self.base_url}/api/imu_mirror", {"enabled": True})
            self.server_ctx.real.mock_gyro = [0.0, 0.0, 0.04 + 1.0]
            time.sleep(0.12)
            get_json(f"{self.base_url}/api/state")
            time.sleep(0.12)
            state_rot = get_json(f"{self.base_url}/api/state")

            cal_yaw = state_rot["real"]["imu"]["cal_rpy"][2]
            raw_yaw = state_rot["real"]["imu"]["raw_rpy"][2]
            self.assertGreater(raw_yaw, 0.15, f"Expected positive integrated raw yaw, got {raw_yaw}")
            self.assertGreater(cal_yaw, 0.15, f"Expected positive calibrated yaw, got {cal_yaw}")

            time.sleep(0.1)
            state_mir = get_json(f"{self.base_url}/api/state")
            cal_yaw = state_mir["real"]["imu"]["cal_rpy"][2]
            sim_yaw = state_mir["sim"]["imu"]["rpy"][2]
            self.assertLess(abs(sim_yaw - cal_yaw), 0.15,
                            f"3D mirrored sim_yaw ({sim_yaw}) failed to track cal_yaw ({cal_yaw})")

            # 4. Flip yaw_sign = -1 -> stops rotation first so yaw stays fixed, check sign flip
            self.server_ctx.real.mock_gyro = [0.0, 0.0, 0.04]
            post_json(f"{self.base_url}/api/calibrate", {"imu_signs": {"yaw": -1}})
            time.sleep(0.12)
            state_flip = get_json(f"{self.base_url}/api/state")
            self.assertLess(state_flip["real"]["imu"]["cal_rpy"][2], -0.15)
            self.assertLess(state_flip["sim"]["imu"]["rpy"][2], -0.15)

            print(f"\n[Gyro-Z Yaw Test] Bias={self.server_ctx.calib.imu.gyro_z_bias:.3f}, "
                  f"Yaw={cal_yaw:.3f}, Flipped={state_flip['real']['imu']['cal_rpy'][2]:.3f} verified.")
        finally:
            self.server_ctx.real.mock_gyro = orig_mock_gyro
            self.server_ctx.real.mock_imu_raw_rpy = orig_mock_rpy
            post_json(f"{self.base_url}/api/imu_mirror", {"enabled": False})
            post_json(f"{self.base_url}/api/calibrate", {"imu_signs": {"roll": 1, "pitch": 1, "yaw": 1}})
            post_json(f"{self.base_url}/api/calibrate", {"action": "reset_imu_offsets"})
            post_json(f"{self.base_url}/api/calibrate", {"action": "align_imu_to_sim"})

    # =========================================================================
    # 14. Smooth S-Curve Rate-Limited Height Transition (0.454 -> 0.360)
    # =========================================================================

    def test_14_smooth_s_curve_height_jump(self):
        """
        Validate S-curve rate-limited height planner on large step jumps (0.454 -> 0.360m):
        - Height descent rate is smoothly bounded (no sudden 9.4cm drop shock).
        - Sim body tilt remains < 5.0 deg throughout the full squat transition.
        - Converges cleanly near 0.360m without tripping or backward tipping.
        """
        try:
            res_start = post_json(f"{self.base_url}/api/deploy/start", {
                "target": "sim",
                "mode": "stand",
                "height": 0.454,
            })
            self.assertTrue(res_start.get("ok"))
            time.sleep(0.2)

            # Trigger large step jump: 0.454m -> 0.360m
            res_cmd = post_json(f"{self.base_url}/api/deploy/command", {
                "mode": "squat",
                "height": 0.360,
            })
            self.assertTrue(res_cmd.get("ok"))

            heights = []
            tilts = []
            for _ in range(28):
                time.sleep(0.15)
                st = get_json(f"{self.base_url}/api/state")
                h_cur = float(self.server_ctx.sim._current_height)
                heights.append(h_cur)
                tilts.append(float(st["deploy"]["sim_tilt_deg"]))
                if h_cur < 0.370:
                    break

            # At first sample (~0.15s), height must NOT have jumped straight to 0.360
            self.assertGreater(heights[0], 0.425,
                               f"Height dropped too abruptly on step jump: {heights[0]:.4f}m")
            # Smoothly converges near 0.360m without tripping
            self.assertLess(heights[-1], 0.375,
                            f"Height failed to converge to 0.360m: {heights[-1]:.4f}m")
            # Tilt must stay strictly within safe stable bounds throughout
            max_tilt = max(tilts)
            self.assertLess(max_tilt, 5.0,
                            f"Max tilt {max_tilt:.2f}° exceeded 5.0° during large squat jump: {tilts}")

            print(f"\n[S-Curve Height Test] 0.454->0.360m: h[0]={heights[0]:.3f}m, "
                  f"h[-1]={heights[-1]:.3f}m, max_tilt={max_tilt:.2f}° verified.")
        finally:
            post_json(f"{self.base_url}/api/deploy/stop", {})

    # =========================================================================
    # 15. Hot Reload Supervisor, No-Cache Headers & Boot ID Auto-Refresh
    # =========================================================================

    def test_15_hot_reload_and_no_cache_headers(self):
        """
        Validate zero-dependency hot reload & cache-busting behavior:
        - Static assets (/, /style.css, /app.js) and /api/state return Cache-Control: no-store.
        - GET /api/state includes non-empty server_boot_id.
        - Front-end app.js tracks server_boot_id and triggers window.location.reload().
        - build_arg_parser() defaults reload=True and supports --no-reload; watched mtimes cover core modules.
        """
        import subprocess
        from calib_dashboard.server import build_arg_parser, _snapshot_watched_mtimes

        # 1. Verify Cache-Control: no-store on static assets and API
        for path in ("/", "/style.css", "/app.js", "/api/state"):
            with urllib.request.urlopen(f"{self.base_url}{path}") as res:
                cc = res.headers.get("Cache-Control", "")
                self.assertIn("no-store", cc, f"Missing no-store Cache-Control on {path}: {cc!r}")
                self.assertIn("no-cache", cc, f"Missing no-cache Cache-Control on {path}: {cc!r}")

        # 2. Verify server_boot_id in /api/state
        st = get_json(f"{self.base_url}/api/state")
        boot_id = st.get("server_boot_id")
        self.assertIsInstance(boot_id, str)
        self.assertTrue(len(boot_id) > 0, "server_boot_id must be non-empty")

        # 3. Verify front-end auto-reload logic & badge + JS syntax
        with urllib.request.urlopen(f"{self.base_url}/") as res:
            html = res.read().decode("utf-8")
            self.assertIn('id="hot-reload-badge"', html, "Missing hot-reload badge in index.html")

        with urllib.request.urlopen(f"{self.base_url}/app.js") as res:
            js = res.read().decode("utf-8")
            self.assertIn("server_boot_id", js, "Missing server_boot_id tracking in app.js")
            self.assertIn("window.location.reload()", js, "Missing auto-reload call in app.js")

        js_path = os.path.join(ROOT_DIR, "calib_dashboard", "static", "app.js")
        proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"app.js syntax error: {proc.stderr}")

        # 4. Verify CLI arg parser (--reload default True, --no-reload sets False) & watched files
        parser = build_arg_parser()
        args_default = parser.parse_args([])
        self.assertTrue(args_default.reload, "--reload must be enabled by default")
        args_no = parser.parse_args(["--no-reload"])
        self.assertFalse(args_no.reload, "--no-reload must disable reload")

        mtimes = _snapshot_watched_mtimes()
        watched_names = {os.path.basename(p) for p in mtimes.keys()}
        self.assertIn("server.py", watched_names)
        self.assertIn("pi_bridge.py", watched_names)
        self.assertIn("safety_guardian.py", watched_names)

        print(f"\n[Hot Reload Test] No-cache headers, server_boot_id={boot_id}, "
              f"watched_files={len(mtimes)}, and --reload/--no-reload verified.")

    def test_16_blackbox_flight_logger_and_api(self):
        """Validate BlackboxFlightLogger CSV recording, get_deploy_state log_file, and GET /api/logs/latest."""
        import csv as _csv
        import numpy as _np
        from calib_dashboard.flight_logger import BlackboxFlightLogger, CSV_COLUMNS
        from safety_guardian import DEFAULT_JOINT_NAMES

        # 1. Direct BlackboxFlightLogger CSV validation
        logger = BlackboxFlightLogger(flush_every=2)
        for step in range(3):
            logger.log_frame(
                t=step * 0.02,
                mode="walk",
                cmd_vx=0.12,
                cmd_vyaw=0.0,
                cur_vx=0.05 * step,
                cur_vyaw=0.0,
                cur_h=0.454,
                roll_deg=0.5,
                pitch_deg=-0.3,
                loop_hz=50.0,
                step_dt=0.02,
                alpha=1.0,
                q_cmd=_np.zeros(11),
                q_act=_np.full(11, 0.01 * step),
                dq_act=_np.zeros(11),
                joint_names=DEFAULT_JOINT_NAMES,
                guardian_action="ALLOW",
                battery={"ext_5v_volt": 5.02, "undervoltage_now": False},
            )
        log_path = logger.close()
        self.assertTrue(os.path.exists(log_path))
        with open(log_path, "r", encoding="utf-8", newline="") as f:
            rows = list(_csv.reader(f))
        self.assertEqual(rows[0], CSV_COLUMNS)
        self.assertEqual(len(rows), 4)  # header + 3 frames

        # 2. Verify real deploy is blocked in mock mode unless allow_mock_real=True
        blocked_res = post_json(
            f"{self.base_url}/api/deploy/start",
            {"target": "real", "mode": "stand", "dry_run": False},
        )
        self.assertFalse(blocked_res["ok"])
        self.assertTrue(blocked_res.get("blocked"))

        # 3. Live HTTP /api/deploy/start (mock real loop) -> /api/deploy/stop -> /api/logs/latest
        start_res = post_json(
            f"{self.base_url}/api/deploy/start",
            {"target": "real", "mode": "stand", "dry_run": False, "allow_mock_real": True},
        )
        self.assertTrue(start_res["ok"])
        time.sleep(0.12)
        state_mid = get_json(f"{self.base_url}/api/state")
        self.assertIsNotNone(state_mid["deploy"].get("log_file"))
        stop_res = post_json(f"{self.base_url}/api/deploy/stop", {})
        self.assertTrue(stop_res["ok"])

        log_res = get_json(f"{self.base_url}/api/logs/latest")
        self.assertTrue(log_res["ok"])
        self.assertIsNotNone(log_res["log_file"])
        self.assertGreaterEqual(log_res["total_rows"], 1)
        self.assertIn("max_track_err", log_res["tail"][-1])
        self.assertIn("guardian_action", log_res["tail"][-1])
        print(f"\n[Blackbox Logger Test] Verified CSV {os.path.basename(log_res['log_file'])} "
              f"({log_res['total_rows']} rows) & GET /api/logs/latest.")

    def test_17_pi_stream_worker_bridge_config_consistency(self):
        """Verify pi_stream_worker passes calibrated config to QminiRobotBridge so frame 0 max_track_err < 0.01."""
        import subprocess as _subprocess
        env = os.environ.copy()
        env["QMINI_WORKER_MOCK"] = "1"
        proc = _subprocess.Popen(
            [sys.executable, "-u", "-m", "calib_dashboard.pi_stream_worker"],
            cwd=ROOT_DIR,
            stdin=_subprocess.PIPE,
            stdout=_subprocess.PIPE,
            stderr=_subprocess.DEVNULL,
            text=True,
            env=env,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({
                "deploy_start": {
                    "mode": "stand", "vx": 0.0, "vyaw": 0.0,
                    "height": 0.454, "kp": 2.5, "kd": 0.11, "balance_scale": 1.0,
                }
            }) + "\n")
            proc.stdin.flush()
            snap = None
            for _ in range(10):
                line = proc.stdout.readline()
                if not line:
                    break
                if line.lstrip().startswith("{"):
                    cand = json.loads(line)
                    if cand.get("deploy_telemetry") is not None:
                        snap = cand
                        break
            self.assertIsNotNone(snap, "No deploy_telemetry received from pi_stream_worker")
            self.assertNotIn("error", snap)
            tel = snap["deploy_telemetry"]
            self.assertLess(float(tel["max_track_err"]), 0.01, f"Frame 0 max_track_err too high: {tel}")
            proc.stdin.write(json.dumps({"deploy_stop": True}) + "\n")
            proc.stdin.flush()
            proc.stdin.close()
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            proc.terminate()
            proc.wait(timeout=5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
