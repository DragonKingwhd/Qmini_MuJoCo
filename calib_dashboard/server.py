#!/usr/bin/env python3
"""
server.py - Qmini Sim-to-Real Calibration & Joint Alignment Dashboard Server
============================================================================

Zero-external-dependency (stdlib ThreadingHTTPServer) HTTP + JSON REST API server
for the Qmini 11-joint Sim-to-Real Calibration Dashboard.

Endpoints:
  GET  /                    -> static index.html
  GET  /<static_file>       -> static assets from calib_dashboard/static/
  GET  /api/state           -> live Sim + Real + Calibration + Consistency state
  GET  /api/sim_frame       -> offscreen rendered MuJoCo PNG image
  POST /api/jog             -> jog joint in Sim, Real, or Sync
  POST /api/calibrate       -> update sign, zero_offset, align_to_sim, zero_here, IMU offsets
  POST /api/estop           -> engage/release emergency stop
  POST /api/connect_pi      -> switch between Mock mode and live Raspberry Pi SSH mode
  POST /api/save_config     -> save calibration_config.json
  POST /api/load_config     -> load calibration_config.json
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import math
import mimetypes
import os
import signal
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

import mujoco
import numpy as np

# Ensure parent project directory is importable when run as a script
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from calib_dashboard.calibration_manager import (
    CalibrationManager,
    DEFAULT_CONFIG_PATH,
    GEAR_RATIO,
)
from calib_dashboard.flight_logger import BlackboxFlightLogger, read_latest_log
from qmini_controller import QminiClassicalController
from safety_guardian import ActionSafetyGuardian

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
SCENE_XML_PATH = os.path.join(PROJECT_ROOT, "model", "scene.xml")


def _quat_to_rpy(w: float, x: float, y: float, z: float) -> List[float]:
    """Convert quaternion (w, x, y, z) to [roll, pitch, yaw] in radians."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return [roll, pitch, yaw]


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> List[float]:
    """Convert [roll, pitch, yaw] (rad) to quaternion [w, x, y, z]."""
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _encode_png_rgb(rgb: np.ndarray) -> bytes:
    """Encode an HxWx3 uint8 numpy array to PNG bytes (PIL if available, else pure-Python)."""
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        h, w, _ = rgb.shape
        raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
        compressed = zlib.compress(raw_rows, level=6)

        def chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack("!I", len(data))
                + tag
                + data
                + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")


class SimEngine:
    """Thread-safe MuJoCo simulation & offscreen rendering engine for calibration."""

    def __init__(self, xml_path: str, calib: CalibrationManager, headless_render: bool = True):
        self.calib = calib
        self.lock = threading.Lock()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Reset to 'stand' keyframe if present
        stand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if stand_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, stand_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        # Suspend robot on virtual calibration rig (z=0.58m, upright) so feet never hit the ground
        self._pinned_root_qpos = np.array([0.0, 0.0, 0.58, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.data.qpos[0:7] = self._pinned_root_qpos
        self.data.qvel[0:6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Map joint names -> qpos/qvel/actuator/joint indices
        self.joint_id_map: Dict[str, int] = {}
        self.joint_qpos_idx: Dict[str, int] = {}
        self.joint_qvel_idx: Dict[str, int] = {}
        self.joint_act_idx: Dict[str, int] = {}
        for j in self.calib.joints:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j.name)
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, j.name)
            self.joint_id_map[j.name] = int(jid)
            self.joint_qpos_idx[j.name] = int(self.model.jnt_qposadr[jid])
            self.joint_qvel_idx[j.name] = int(self.model.jnt_dofadr[jid])
            self.joint_act_idx[j.name] = int(aid)

        self.target_q: Dict[str, float] = {
            j.name: float(self.data.qpos[self.joint_qpos_idx[j.name]]) for j in self.calib.joints
        }
        self.kp: float = 60.0
        self.kd: float = 4.0
        self.estop: bool = False

        # Sensor IDs
        self._acc_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_acc")
        self._gyro_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self._quat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "base_quat")
        self._pos_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "base_pos")
        self._touch_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, n)
            for n in ("left_toe_touch", "left_heel_touch", "right_toe_touch", "right_heel_touch")
        ]

        # Closed-loop deploy mode state (pinned_rig=True for calibration, False for ground deploy)
        self.pinned_rig: bool = True
        self.mirror_real_imu: bool = False
        self._mirror_rpy: List[float] = [0.0, 0.0, 0.0]
        self.deploy_active: bool = False
        self.deploy_mode: str = "stand"
        self.deploy_vx: float = 0.0
        self.deploy_vyaw: float = 0.0
        self.deploy_height: float = 0.454
        self._height_rate_tgt: float = 0.454
        self._current_height: float = 0.454
        self.controller = QminiClassicalController(dt=0.002)
        self._push_force_ticks: int = 0
        self._push_force_vec = np.zeros(3, dtype=np.float64)

        # Selected joint & camera presets for 3D highlighting
        self.selected_joint: Optional[str] = None
        self.camera_preset: str = "iso"
        self.DEFAULT_LOOKAT: List[float] = [0.0, 0.0, 0.25]
        self.CAMERA_PRESETS: Dict[str, Dict[str, float]] = {
            "iso": {"azimuth": 45.0, "elevation": -18.0, "distance": 1.25},
            "front": {"azimuth": 0.0, "elevation": -12.0, "distance": 1.25},
            "side": {"azimuth": 90.0, "elevation": -12.0, "distance": 1.25},
        }

        # Offscreen renderer setup (created & used on _thread so OpenGL context stays thread-affine)
        self._headless_render = headless_render
        self.render_available = False
        self.renderer: Optional[mujoco.Renderer] = None
        self._latest_png: Optional[bytes] = None
        self._render_dirty = True
        self._render_ready = threading.Event()
        self._render_wake = threading.Event()
        self._render_done = threading.Event()
        self._cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self._cam)
        self._cam.lookat[:] = self.DEFAULT_LOOKAT
        self._cam.distance = self.CAMERA_PRESETS["iso"]["distance"]
        self._cam.azimuth = self.CAMERA_PRESETS["iso"]["azimuth"]
        self._cam.elevation = self.CAMERA_PRESETS["iso"]["elevation"]

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._render_ready.wait(timeout=3.0)

    def _init_renderer_on_thread(self) -> None:
        if self._headless_render:
            try:
                self.renderer = mujoco.Renderer(self.model, height=480, width=640)
                self.render_available = True
                with self.lock:
                    self._render_frame_locked()
            except Exception as exc:
                print(f"[SimEngine] Headless offscreen GL unavailable ({exc}); continuing without video.")
                self.renderer = None
                self.render_available = False
        self._render_ready.set()

    def _render_frame_locked(self) -> None:
        if not self.render_available or self.renderer is None:
            return
        saved_rgba: List[Tuple[int, np.ndarray]] = []
        try:
            jid = self.joint_id_map.get(self.selected_joint) if self.selected_joint else None
            if jid is not None:
                body_id = int(self.model.jnt_bodyid[jid])
                for gid in range(self.model.ngeom):
                    if int(self.model.geom_bodyid[gid]) == body_id:
                        saved_rgba.append((gid, self.model.geom_rgba[gid].copy()))
                        self.model.geom_rgba[gid] = np.array([1.0, 0.55, 0.05, 1.0], dtype=np.float32)

            self.renderer.update_scene(self.data, camera=self._cam)

            if jid is not None:
                anchor = self.data.xanchor[jid].copy()
                axis = self.data.xaxis[jid].copy()
                axis_norm = float(np.linalg.norm(axis))
                if axis_norm > 1e-6:
                    axis = axis / axis_norm
                cyan = np.array([0.0, 0.92, 1.0, 0.95], dtype=np.float32)
                if self.renderer.scene.ngeom < self.renderer.scene.maxgeom:
                    g_sphere = self.renderer.scene.geoms[self.renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        g_sphere,
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.028, 0.0, 0.0], dtype=np.float64),
                        anchor,
                        np.eye(3, dtype=np.float64).flatten(),
                        cyan,
                    )
                    self.renderer.scene.ngeom += 1
                if axis_norm > 1e-6 and self.renderer.scene.ngeom < self.renderer.scene.maxgeom:
                    g_axis = self.renderer.scene.geoms[self.renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        g_axis,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3, dtype=np.float64),
                        np.zeros(3, dtype=np.float64),
                        np.eye(3, dtype=np.float64).flatten(),
                        cyan,
                    )
                    mujoco.mjv_connector(
                        g_axis,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        0.008,
                        anchor - 0.11 * axis,
                        anchor + 0.11 * axis,
                    )
                    self.renderer.scene.ngeom += 1

            rgb = self.renderer.render()
            self._latest_png = _encode_png_rgb(rgb)
            self._render_dirty = False
        except Exception as exc:
            print(f"[SimEngine] Offscreen render failed ({exc}); disabling render.")
            self.render_available = False
        finally:
            for gid, orig in saved_rgba:
                self.model.geom_rgba[gid] = orig

    def _step_locked(self, n_substeps: int = 10) -> None:
        for _ in range(n_substeps):
            if self.deploy_active and not self.pinned_rig:
                if self.estop:
                    for j in self.calib.joints:
                        v_idx = self.joint_qvel_idx[j.name]
                        a_idx = self.joint_act_idx[j.name]
                        self.data.ctrl[a_idx] = max(-23.7, min(23.7, -1.5 * float(self.data.qvel[v_idx])))
                else:
                    base_pos = self.data.qpos[0:3].copy()
                    quat = self.data.qpos[3:7]
                    base_euler = np.array(_quat_to_rpy(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])), dtype=np.float64)
                    base_lin_vel = self.data.qvel[0:3].copy()
                    base_ang_vel = self.data.qvel[3:6].copy()
                    q_act = np.array([self.data.qpos[self.joint_qpos_idx[j.name]] for j in self.calib.joints], dtype=np.float64)
                    dq_act = np.array([self.data.qvel[self.joint_qvel_idx[j.name]] for j in self.calib.joints], dtype=np.float64)
                    t_vals = [
                        float(self.data.sensordata[int(self.model.sensor_adr[tid])]) if tid >= 0 else 0.0
                        for tid in self._touch_ids
                    ]
                    contacts = ((t_vals[0] + t_vals[1]) > 0.5, (t_vals[2] + t_vals[3]) > 0.5)
                    dh = self.deploy_height - self._height_rate_tgt
                    max_dh = 0.08 * 0.002
                    if abs(dh) <= max_dh:
                        self._height_rate_tgt = self.deploy_height
                    else:
                        self._height_rate_tgt += max_dh if dh > 0 else -max_dh
                    self._current_height += (0.002 / (0.15 + 0.002)) * (self._height_rate_tgt - self._current_height)
                    h_cmd = float(np.clip(self._current_height, 0.36, 0.46))
                    self.controller.target_height = h_cmd
                    self.controller.gait_generator.target_height = h_cmd
                    torques, _ = self.controller.update(
                        float(self.data.time),
                        base_pos,
                        base_euler,
                        base_lin_vel,
                        base_ang_vel,
                        q_act,
                        dq_act,
                        contacts,
                    )
                    for idx, j in enumerate(self.calib.joints):
                        self.data.ctrl[self.joint_act_idx[j.name]] = float(torques[idx])

                if self._push_force_ticks > 0:
                    self.data.xfrc_applied[1, 0:3] = self._push_force_vec
                    self._push_force_ticks -= 1
                else:
                    self.data.xfrc_applied[1, :] = 0.0

                mujoco.mj_step(self.model, self.data)
            else:
                # Keep torso in virtual test rig (level or mirrored to Real IMU)
                if self.mirror_real_imu:
                    self._pinned_root_qpos[3:7] = _rpy_to_quat(
                        self._mirror_rpy[0], self._mirror_rpy[1], self._mirror_rpy[2]
                    )
                else:
                    self._pinned_root_qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                self.data.qpos[0:7] = self._pinned_root_qpos
                self.data.qvel[0:6] = 0.0

                for j in self.calib.joints:
                    q_idx = self.joint_qpos_idx[j.name]
                    v_idx = self.joint_qvel_idx[j.name]
                    a_idx = self.joint_act_idx[j.name]
                    q = float(self.data.qpos[q_idx])
                    dq = float(self.data.qvel[v_idx])
                    if self.estop:
                        tau = -1.5 * dq
                    else:
                        err = self.target_q[j.name] - q
                        tau = self.kp * err - self.kd * dq
                    self.data.ctrl[a_idx] = max(-23.7, min(23.7, tau))

                mujoco.mj_step(self.model, self.data)
                self.data.qpos[0:7] = self._pinned_root_qpos
                self.data.qvel[0:6] = 0.0

    def _run_loop(self) -> None:
        self._init_renderer_on_thread()
        tick = 0
        while not self._stop_event.is_set():
            with self.lock:
                self._step_locked(n_substeps=10)
                if (tick % 2 == 0 or self._render_dirty) and self.render_available:
                    self._render_frame_locked()
                    self._render_done.set()
            tick += 1
            self._render_wake.wait(timeout=0.02)
            self._render_wake.clear()
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass

    def start_deploy(
        self,
        mode: str = "stand",
        vx: float = 0.0,
        vyaw: float = 0.0,
        height: Optional[float] = None,
    ) -> None:
        with self.lock:
            stand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
            if stand_id >= 0:
                mujoco.mj_resetDataKeyframe(self.model, self.data, stand_id)
            else:
                mujoco.mj_resetData(self.model, self.data)
            self.data.qvel[:] = 0.0
            self.data.xfrc_applied[:, :] = 0.0
            mujoco.mj_forward(self.model, self.data)

            self.deploy_mode = str(mode)
            self.deploy_vx = float(vx)
            self.deploy_vyaw = float(vyaw)
            self.deploy_height = float(height) if height is not None else (0.40 if mode == "squat" else 0.454)
            self._height_rate_tgt = 0.454
            self._current_height = 0.454
            self.controller = QminiClassicalController(dt=0.002)
            self.controller.set_command(
                vx=self.deploy_vx,
                vy=0.0,
                vyaw=self.deploy_vyaw,
                height=self._current_height,
                mode=self.deploy_mode,
            )
            self.pinned_rig = False
            self.mirror_real_imu = False
            self._pinned_root_qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            self.deploy_active = True
            self.estop = False
            self._push_force_ticks = 0
            self._step_locked(n_substeps=10)
            self._render_dirty = True
        self._render_wake.set()

    def update_deploy_command(
        self,
        mode: Optional[str] = None,
        vx: Optional[float] = None,
        vyaw: Optional[float] = None,
        height: Optional[float] = None,
    ) -> None:
        with self.lock:
            if mode is not None:
                self.deploy_mode = str(mode)
            if vx is not None:
                self.deploy_vx = float(vx)
            if vyaw is not None:
                self.deploy_vyaw = float(vyaw)
            if height is not None:
                self.deploy_height = float(height)
            elif mode is not None and height is None:
                self.deploy_height = 0.40 if self.deploy_mode == "squat" else 0.454
            self.controller.set_command(
                vx=self.deploy_vx,
                vy=0.0,
                vyaw=self.deploy_vyaw,
                height=self._current_height,
                mode=self.deploy_mode,
            )

    def apply_push(self, force: float = 10.0) -> None:
        with self.lock:
            self._push_force_vec = np.array([0.0, float(force), 0.0], dtype=np.float64)
            self._push_force_ticks = 50  # 50 * 0.002s = 0.10s lateral impulse

    def mirror_real_pose(
        self,
        q_act: Sequence[float],
        roll_rad: float,
        pitch_rad: float,
        yaw_rad: float = 0.0,
    ) -> None:
        """Mirror real-robot joint angles and IMU attitude onto the 3D MuJoCo rig in real time."""
        with self.lock:
            self.deploy_active = False
            self.pinned_rig = True
            self.estop = False
            self.mirror_real_imu = True
            self._mirror_rpy = [float(roll_rad), float(pitch_rad), float(yaw_rad)]
            self.kp = 120.0
            self.kd = 5.0
            for idx, j in enumerate(self.calib.joints):
                if idx < len(q_act):
                    q_val = float(q_act[idx])
                    self.target_q[j.name] = q_val
                    self.data.qpos[self.joint_qpos_idx[j.name]] = q_val
                    self.data.qvel[self.joint_qvel_idx[j.name]] = 0.0
            self._pinned_root_qpos[3:7] = _rpy_to_quat(float(roll_rad), float(pitch_rad), float(yaw_rad))
            self.data.qpos[0:7] = self._pinned_root_qpos
            self.data.qvel[0:6] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self._render_dirty = True
        self._render_wake.set()

    def stop_deploy(self) -> None:
        with self.lock:
            self.deploy_active = False
            self.pinned_rig = True
            self._push_force_ticks = 0
            self.data.xfrc_applied[:, :] = 0.0
            stand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
            if stand_id >= 0:
                mujoco.mj_resetDataKeyframe(self.model, self.data, stand_id)
            else:
                mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[0:7] = self._pinned_root_qpos
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            for j in self.calib.joints:
                self.target_q[j.name] = float(self.data.qpos[self.joint_qpos_idx[j.name]])
            self._render_dirty = True
        self._render_wake.set()

    def set_joint_target(self, joint_name: str, target_rad: float, kp: Optional[float] = None, kd: Optional[float] = None) -> float:
        j = self.calib.get_joint(joint_name)
        clamped = max(j.range_min, min(j.range_max, float(target_rad)))
        with self.lock:
            self.estop = False
            self.target_q[j.name] = clamped
            if kp is not None:
                self.kp = max(1.0, min(200.0, float(kp)))
            if kd is not None:
                self.kd = max(0.1, min(20.0, float(kd)))
            # Step immediately so synchronous API callers observe movement right away
            self._step_locked(n_substeps=25)
            self._render_dirty = True
        return clamped

    def set_selected_joint(self, joint_name: Optional[str]) -> Optional[str]:
        resolved: Optional[str] = None
        if joint_name:
            resolved = self.calib.get_joint(str(joint_name)).name
        with self.lock:
            self.selected_joint = resolved
            self._render_dirty = True
            self._render_done.clear()
        self._render_wake.set()
        if self.render_available:
            self._render_done.wait(timeout=0.12)
        return resolved

    def set_camera(
        self,
        preset: Optional[str] = None,
        azimuth: Optional[float] = None,
        elevation: Optional[float] = None,
        distance: Optional[float] = None,
        lookat: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if preset is not None:
                key = str(preset).lower()
                if key not in self.CAMERA_PRESETS:
                    raise ValueError(f"Unknown camera preset {preset!r}; expected 'iso', 'front', or 'side'")
                p = self.CAMERA_PRESETS[key]
                self._cam.azimuth = p["azimuth"]
                self._cam.elevation = p["elevation"]
                self._cam.distance = p["distance"]
                self._cam.lookat[:] = self.DEFAULT_LOOKAT
                self.camera_preset = key
            else:
                self.camera_preset = "custom"
            if azimuth is not None:
                self._cam.azimuth = float(azimuth)
            if elevation is not None:
                self._cam.elevation = max(-89.0, min(89.0, float(elevation)))
            if distance is not None:
                self._cam.distance = max(0.35, min(5.0, float(distance)))
            if lookat is not None and len(lookat) == 3:
                self._cam.lookat[:] = [float(lookat[0]), float(lookat[1]), float(lookat[2])]
            self._render_dirty = True
            self._render_done.clear()
            cam_info = {
                "preset": self.camera_preset,
                "azimuth": float(self._cam.azimuth),
                "elevation": float(self._cam.elevation),
                "distance": float(self._cam.distance),
                "lookat": [float(x) for x in self._cam.lookat],
            }
        self._render_wake.set()
        if self.render_available:
            self._render_done.wait(timeout=0.12)
        return cam_info

    def set_mirror_real_imu(self, enabled: bool, initial_rpy: Optional[Sequence[float]] = None) -> bool:
        with self.lock:
            self.mirror_real_imu = bool(enabled)
            if initial_rpy is not None:
                self._mirror_rpy = [float(initial_rpy[0]), float(initial_rpy[1]), float(initial_rpy[2])]
            if not self.mirror_real_imu:
                self._pinned_root_qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            if self.pinned_rig and not self.deploy_active:
                self._step_locked(n_substeps=2)
                self._render_dirty = True
                self._render_done.clear()
        self._render_wake.set()
        if self.render_available:
            self._render_done.wait(timeout=0.12)
        return self.mirror_real_imu

    def update_mirror_rpy(self, rpy: Sequence[float]) -> None:
        with self.lock:
            self._mirror_rpy = [float(rpy[0]), float(rpy[1]), float(rpy[2])]
            if self.mirror_real_imu and self.pinned_rig and not self.deploy_active:
                self._pinned_root_qpos[3:7] = _rpy_to_quat(
                    self._mirror_rpy[0], self._mirror_rpy[1], self._mirror_rpy[2]
                )
                self.data.qpos[0:7] = self._pinned_root_qpos
                mujoco.mj_forward(self.model, self.data)
                self._render_dirty = True

    def set_estop(self, active: bool = True) -> bool:
        with self.lock:
            self.estop = bool(active)
            if self.estop:
                for j in self.calib.joints:
                    self.target_q[j.name] = float(self.data.qpos[self.joint_qpos_idx[j.name]])
            self._step_locked(n_substeps=2)
        return self.estop

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            joints: Dict[str, Dict[str, float]] = {}
            for j in self.calib.joints:
                joints[j.name] = {
                    "q": float(self.data.qpos[self.joint_qpos_idx[j.name]]),
                    "dq": float(self.data.qvel[self.joint_qvel_idx[j.name]]),
                    "target": float(self.target_q[j.name]),
                }

            acc = [0.0, 0.0, 9.81]
            gyro = [0.0, 0.0, 0.0]
            rpy = [0.0, 0.0, 0.0]
            if self._acc_id >= 0:
                adr = int(self.model.sensor_adr[self._acc_id])
                acc = [float(x) for x in self.data.sensordata[adr:adr + 3]]
            if self._gyro_id >= 0:
                adr = int(self.model.sensor_adr[self._gyro_id])
                gyro = [float(x) for x in self.data.sensordata[adr:adr + 3]]
            if self._quat_id >= 0:
                adr = int(self.model.sensor_adr[self._quat_id])
                quat = self.data.sensordata[adr:adr + 4]
                rpy = _quat_to_rpy(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))

            return {
                "running": True,
                "pinned_rig": self.pinned_rig,
                "mirror_real_imu": self.mirror_real_imu,
                "render_available": self.render_available,
                "estop": self.estop,
                "kp": self.kp,
                "kd": self.kd,
                "selected_joint": self.selected_joint,
                "camera": {
                    "preset": self.camera_preset,
                    "azimuth": float(self._cam.azimuth),
                    "elevation": float(self._cam.elevation),
                    "distance": float(self._cam.distance),
                    "lookat": [float(x) for x in self._cam.lookat],
                },
                "joints": joints,
                "imu": {
                    "rpy": rpy,
                    "gyro": gyro,
                    "accel": acc,
                },
            }

    def get_png_frame(self) -> Optional[bytes]:
        return self._latest_png

    def close(self) -> None:
        self._stop_event.set()
        self._render_wake.set()
        self._thread.join(timeout=2.0)


class RealEngine:
    """
    Manages Real robot state & commands in either:
    - 'mock' mode (simulated hardware with realistic configurable offset/sign mismatch)
    - 'ssh' mode (live Raspberry Pi polling & jogging via SSH)
    """

    def __init__(self, calib: CalibrationManager):
        self.calib = calib
        self.lock = threading.Lock()
        self.mode: str = "mock"
        self.connected: bool = False
        self.host: str = "192.168.31.134"
        self.user: str = "pi"
        self.password: str = "pi"
        self.last_error: Optional[str] = None
        self.estop: bool = False

        # Mock hardware internal state (rotor radians, temperatures, IMU raw RPY)
        self.mock_motor_pos: Dict[str, float] = {}
        self.mock_motor_vel: Dict[str, float] = {}
        self.mock_true_sign: Dict[str, int] = {}
        self.mock_imu_raw_rpy: List[float] = [0.035, -0.024, 0.060]
        self.mock_gyro: List[float] = [0.0, 0.0, 0.0]
        self._raw_gyro_latest: List[float] = [0.0, 0.0, 0.0]
        self._integrated_yaw: float = 0.0
        self._last_yaw_t: Optional[float] = None
        self._init_mock_state()

        # Active FOC targets for SSH mode: joint_name -> (motor_q, rotor_kp, rotor_kd)
        self._active_foc_targets: Dict[str, Tuple[float, float, float]] = {}
        self._real_target_q: Dict[str, float] = {}

        # Persistent SSH streaming process & cached state
        self._ssh_cache: Optional[Dict[str, Any]] = None
        self._latest_deploy_telemetry: Optional[Dict[str, Any]] = None
        self._last_ssh_poll: float = 0.0
        self._ssh_proc: Optional[subprocess.Popen] = None
        self._ssh_reader_thread: Optional[threading.Thread] = None
        self._ssh_write_lock = threading.Lock()
        self._ssh_stop = threading.Event()

    def _stop_ssh_stream(self) -> None:
        proc = self._ssh_proc
        self._ssh_proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _send_ssh_msg(self, payload: Dict[str, Any]) -> bool:
        proc = self._ssh_proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return False
        try:
            with self._ssh_write_lock:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
            return True
        except Exception:
            return False

    def _ssh_reader_loop(self, proc: subprocess.Popen, host: str) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if self._ssh_stop.is_set() or self._ssh_proc is not proc:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    snapshot = json.loads(line)
                except Exception:
                    continue
                with self.lock:
                    if self.mode == "ssh" and self.host == host and self._ssh_proc is proc:
                        self._ssh_cache = snapshot
                        self._latest_deploy_telemetry = snapshot.get("deploy_telemetry")
                        self._last_ssh_poll = time.time()
                        raw_g = snapshot.get("imu", {}).get("gyro_rad_s", [0.0, 0.0, 0.0])
                        self._raw_gyro_latest = [float(raw_g[0]), float(raw_g[1]), float(raw_g[2])]
                        self._integrate_yaw_locked(self._raw_gyro_latest[2])
        except Exception:
            pass
        finally:
            with self.lock:
                if self.mode == "ssh" and self._ssh_proc is proc and not self._ssh_stop.is_set():
                    rc = proc.poll()
                    self.mode = "mock"
                    self.connected = False
                    self._active_foc_targets.clear()
                    self._real_target_q.clear()
                    self._latest_deploy_telemetry = None
                    self.last_error = f"SSH stream ended (exit={rc}), switched to mock"

    def get_deploy_telemetry(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            return dict(self._latest_deploy_telemetry) if self._latest_deploy_telemetry else None

    def close(self) -> None:
        self._ssh_stop.set()
        self._stop_ssh_stream()
        if self._ssh_reader_thread is not None:
            self._ssh_reader_thread.join(timeout=1.5)

    def _init_mock_state(self, custom_joint_offsets: Optional[Dict[str, float]] = None) -> None:
        """Initialize mock rotor positions near sim_nominal with realistic calibration offsets."""
        default_mismatches = {
            "LL_hip_pitch": 0.12,
            "RL_knee": -0.14,
            "RL_ankle": 0.09,
        }
        mismatches = custom_joint_offsets if custom_joint_offsets is not None else default_mismatches
        for j in self.calib.joints:
            self.mock_true_sign[j.name] = j.sign
            joint_offset = mismatches.get(j.name, 0.0)
            # True physical angle = sim_nominal + joint_offset
            self.mock_motor_pos[j.name] = j.joint_to_motor(j.sim_nominal + joint_offset)
            self.mock_motor_vel[j.name] = 0.0
        self.mock_imu_raw_rpy = [0.035, -0.024, 0.060]

    def _build_ssh_cmd(self, remote_cmd: str) -> List[str]:
        ssh_opts = [
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=3",
            "-o", "ServerAliveInterval=2",
        ]
        target = f"{self.user}@{self.host}"
        if self.password and shutil.which("sshpass"):
            return ["sshpass", "-p", self.password, "ssh", *ssh_opts, target, remote_cmd]
        return ["ssh", "-o", "BatchMode=yes", *ssh_opts, target, remote_cmd]

    def _run_ssh_json(self, python_snippet: str, timeout: float = 4.0) -> Dict[str, Any]:
        cmd = self._build_ssh_cmd(f"python3 -c {json.dumps(python_snippet)}")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"SSH exit {proc.returncode}").strip()
            raise RuntimeError(err)
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def connect(
        self,
        mode: str = "mock",
        host: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        reset_mock: bool = False,
        mock_offsets: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if host:
                self.host = host.strip()
            if user:
                self.user = user.strip()
            if password is not None:
                self.password = password

            if mode == "mock":
                self._stop_ssh_stream()
                self.mode = "mock"
                self.connected = False
                self.last_error = None
                self._active_foc_targets.clear()
                self._real_target_q.clear()
                if reset_mock or mock_offsets is not None:
                    self._init_mock_state(custom_joint_offsets=mock_offsets)
                return {
                    "ok": True,
                    "mode": "mock",
                    "connected": False,
                    "fallback": False,
                    "error": None,
                }

            # Attempt persistent SSH streaming connection to Pi (on-Pi 60Hz worker)
            self._stop_ssh_stream()
            try:
                cmd = self._build_ssh_cmd("cd ~/Qmini_MuJoCo && python3 -u -m calib_dashboard.pi_stream_worker")
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
                # Wait up to 4.0s for the first valid JSON state line
                import select as _sel
                assert proc.stdout is not None
                ready, _, _ = _sel.select([proc.stdout], [], [], 4.0)
                if not ready:
                    err_txt = ""
                    if proc.poll() is not None and proc.stderr:
                        err_txt = proc.stderr.read().strip()
                    proc.kill()
                    raise RuntimeError(err_txt or "SSH stream startup timed out")
                first_line = proc.stdout.readline().strip()
                if not first_line:
                    err_txt = proc.stderr.read().strip() if proc.stderr else ""
                    proc.kill()
                    raise RuntimeError(err_txt or "SSH stream closed before first state")
                first_snapshot = json.loads(first_line)

                self._ssh_proc = proc
                self._ssh_cache = first_snapshot
                self._last_ssh_poll = time.time()
                self.mode = "ssh"
                self.connected = True
                self.last_error = None
                self._active_foc_targets.clear()
                self._real_target_q.clear()
                self._ssh_reader_thread = threading.Thread(
                    target=self._ssh_reader_loop, args=(proc, self.host), daemon=True
                )
                self._ssh_reader_thread.start()
                return {
                    "ok": True,
                    "mode": "ssh",
                    "connected": True,
                    "fallback": False,
                    "host": self.host,
                    "error": None,
                }
            except Exception as exc:
                self._stop_ssh_stream()
                self.mode = "mock"
                self.connected = False
                self.last_error = f"Pi unreachable ({self.host}): {exc}"
                return {
                    "ok": False,
                    "mode": "mock",
                    "connected": False,
                    "fallback": True,
                    "error": self.last_error,
                }

    def get_target_q(self, joint_name: str, fallback_q: float) -> float:
        with self.lock:
            return float(self._real_target_q.get(joint_name, fallback_q))

    @staticmethod
    def auto_gains_for_joint(joint_name: str) -> Tuple[float, float]:
        """Return safe rotor-domain (kp, kd) tailored to joint inertia/load."""
        light_joints = {"head_yaw", "LL_ankle", "RL_ankle", "LL_hip_yaw", "RL_hip_yaw"}
        if joint_name in light_joints:
            return 1.5, 0.12
        return 2.0, 0.15

    def jog_joint(
        self,
        joint_name: str,
        target_joint_rad: float,
        kp: Optional[float] = None,
        kd: Optional[float] = None,
    ) -> None:
        j = self.calib.get_joint(joint_name)
        motor_q = j.joint_to_motor(target_joint_rad)
        auto_kp, auto_kd = self.auto_gains_for_joint(j.name)
        if kp is None or str(kp).lower() == "auto":
            rotor_kp = auto_kp
        else:
            raw_kp = float(kp)
            rotor_kp = max(1.2, raw_kp) if raw_kp <= 5.0 else min(3.5, max(1.2, raw_kp / 25.0))
        if kd is None or str(kd).lower() == "auto":
            rotor_kd = auto_kd
        else:
            rotor_kd = min(0.5, max(0.08, float(kd) if float(kd) <= 1.0 else 0.12))

        with self.lock:
            self.estop = False
            self._real_target_q[j.name] = float(target_joint_rad)
            if self.mode == "mock":
                self.mock_motor_pos[j.name] = motor_q
                return
            self._active_foc_targets[j.name] = (motor_q, rotor_kp, rotor_kd)
            foc_payload = {
                self.calib.get_joint(name).canonical_name: list(vals)
                for name, vals in self._active_foc_targets.items()
            }

        # Push updated FOC targets immediately over persistent SSH stream (< 1ms)
        if not self._send_ssh_msg({"foc": foc_payload}):
            with self.lock:
                self.mode = "mock"
                self.connected = False
                self._active_foc_targets.clear()
                self.last_error = "SSH stream disconnected during jog, switched to mock"
                self.mock_motor_pos[j.name] = motor_q
            return
        # Allow 1-2 ~30Hz control cycles so motor physically starts moving before /api/jog returns
        time.sleep(0.08)

    def reset_nominal_stand(self, kp: float = 2.0, kd: float = 0.12) -> Dict[str, Any]:
        """One-click reset of all leg joints to nominal stand pose (FOC mode)."""
        nominal_map = {
            "LL_hip_yaw": 0.0, "LL_hip_roll": 0.0, "LL_hip_pitch": -0.30, "LL_knee": 0.60, "LL_ankle": -0.30,
            "RL_hip_yaw": 0.0, "RL_hip_roll": 0.0, "RL_hip_pitch": -0.30, "RL_knee": 0.60, "RL_ankle": -0.30,
            "head_yaw": 0.0,
        }
        with self.lock:
            self.estop = False
            for name, q_nom in nominal_map.items():
                j = self.calib.get_joint(name)
                m_q = j.joint_to_motor(q_nom)
                self._real_target_q[name] = q_nom
                if self.mode == "mock":
                    self.mock_motor_pos[name] = m_q
                else:
                    self._active_foc_targets[name] = (m_q, kp, kd)

            if self.mode == "mock":
                return {"ok": True, "mode": "mock", "message": "已复位至默认标称站立姿态"}

            foc_payload = {
                self.calib.get_joint(name).canonical_name: list(vals)
                for name, vals in self._active_foc_targets.items()
            }

        if not self._send_ssh_msg({"foc": foc_payload}):
            return {"ok": False, "error": "无法向树莓派下发复位指令"}
        return {"ok": True, "mode": "ssh", "message": "已向真机下发默认标称站立指令"}

    def set_selected_joint(self, joint_name: Optional[str]) -> Optional[str]:
        resolved: Optional[str] = None
        if joint_name:
            resolved = self.calib.get_joint(str(joint_name)).name
        with self.lock:
            self.selected_joint = resolved
            self._render_dirty = True
            self._render_done.clear()
        self._render_wake.set()
        if self.render_available:
            self._render_done.wait(timeout=0.12)
        return resolved

    def set_camera(
        self,
        preset: Optional[str] = None,
        azimuth: Optional[float] = None,
        elevation: Optional[float] = None,
        distance: Optional[float] = None,
        lookat: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if preset is not None:
                key = str(preset).lower()
                if key not in self.CAMERA_PRESETS:
                    raise ValueError(f"Unknown camera preset {preset!r}; expected 'iso', 'front', or 'side'")
                p = self.CAMERA_PRESETS[key]
                self._cam.azimuth = p["azimuth"]
                self._cam.elevation = p["elevation"]
                self._cam.distance = p["distance"]
                self._cam.lookat[:] = self.DEFAULT_LOOKAT
                self.camera_preset = key
            else:
                self.camera_preset = "custom"
            if azimuth is not None:
                self._cam.azimuth = float(azimuth)
            if elevation is not None:
                self._cam.elevation = max(-89.0, min(89.0, float(elevation)))
            if distance is not None:
                self._cam.distance = max(0.35, min(5.0, float(distance)))
            if lookat is not None and len(lookat) == 3:
                self._cam.lookat[:] = [float(lookat[0]), float(lookat[1]), float(lookat[2])]
            self._render_dirty = True
            self._render_done.clear()
            cam_info = {
                "preset": self.camera_preset,
                "azimuth": float(self._cam.azimuth),
                "elevation": float(self._cam.elevation),
                "distance": float(self._cam.distance),
                "lookat": [float(x) for x in self._cam.lookat],
            }
        self._render_wake.set()
        if self.render_available:
            self._render_done.wait(timeout=0.12)
        return cam_info

    def set_foc_batch(
        self,
        joint_targets: Dict[str, float],
        kp: float = 2.0,
        kd: float = 0.07,
        direct: bool = True,
        joint_vels: Optional[Dict[str, float]] = None,
    ) -> bool:
        """Send a batch of joint-space targets (+ optional velocity feedforward) to all motors."""
        rotor_kp = max(0.5, min(3.5, float(kp)))
        rotor_kd = max(0.04, min(0.35, float(kd)))
        vmap = joint_vels or {}
        with self.lock:
            self.estop = False
            foc_payload: Dict[str, List[float]] = {}
            for name, q_rad in joint_targets.items():
                j = self.calib.get_joint(name)
                mq = j.joint_to_motor(float(q_rad))
                mdq = float(j.sign) * float(vmap.get(name, 0.0)) * j.gear_ratio
                self._real_target_q[j.name] = float(q_rad)
                if self.mode == "mock":
                    self.mock_motor_pos[j.name] = mq
                else:
                    self._active_foc_targets[j.name] = (mq, rotor_kp, rotor_kd)
                    foc_payload[j.canonical_name] = [mq, rotor_kp, rotor_kd, mdq]
            if self.mode == "mock":
                return True
        return self._send_ssh_msg({"foc": foc_payload, "direct": bool(direct)})

    def sync_files_to_pi(self) -> Dict[str, Any]:
        """Copy calibration_config.json, run_qmini_real.py, pi_bridge.py, and qmini_controller/ to Pi."""
        with self.lock:
            host = self.host
            user = self.user
            pw = self.password
            connected = self.connected
        if not connected:
            return {"ok": False, "error": "树莓派未连接，请先在顶部切换并连接真实树莓派 SSH。"}
        try:
            mkdir_cmd = self._build_ssh_cmd("mkdir -p ~/Qmini_MuJoCo/qmini_controller ~/Qmini_MuJoCo/calib_dashboard")
            proc = subprocess.run(mkdir_cmd, capture_output=True, text=True, timeout=6.0)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or f"mkdir exit {proc.returncode}")

            scp_opts = ["-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=4", "-r"]
            prefix = ["sshpass", "-p", pw, "scp"] if (pw and shutil.which("sshpass")) else ["scp", "-o", "BatchMode=yes"]
            files_to_copy = [
                self.calib.config_path,
                os.path.join(PROJECT_ROOT, "run_qmini_real.py"),
                os.path.join(PROJECT_ROOT, "pi_bridge.py"),
                os.path.join(PROJECT_ROOT, "safety_guardian.py"),
                os.path.join(PROJECT_ROOT, "qmini_controller"),
            ]
            dest = f"{user}@{host}:~/Qmini_MuJoCo/"
            scp_cmd = [*prefix, *scp_opts, *files_to_copy, dest]
            proc2 = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=15.0)
            if proc2.returncode != 0:
                raise RuntimeError(proc2.stderr.strip() or f"scp exit {proc2.returncode}")

            calib_pkg_files = [
                os.path.join(PROJECT_ROOT, "calib_dashboard", "__init__.py"),
                os.path.join(PROJECT_ROOT, "calib_dashboard", "calibration_manager.py"),
                os.path.join(PROJECT_ROOT, "calib_dashboard", "flight_logger.py"),
                os.path.join(PROJECT_ROOT, "calib_dashboard", "pi_stream_worker.py"),
            ]
            calib_dest = f"{user}@{host}:~/Qmini_MuJoCo/calib_dashboard/"
            proc3 = subprocess.run([*prefix, *scp_opts, *calib_pkg_files, calib_dest], capture_output=True, text=True, timeout=15.0)
            if proc3.returncode != 0:
                raise RuntimeError(proc3.stderr.strip() or f"scp calib_dashboard exit {proc3.returncode}")

            all_names = [os.path.basename(p) for p in files_to_copy] + ["calib_dashboard/__init__.py", "calib_dashboard/calibration_manager.py"]
            return {"ok": True, "dest": dest, "files": all_names}
        except Exception as exc:
            return {"ok": False, "error": f"同步到树莓派失败: {exc}"}

    def _integrate_yaw_locked(self, raw_gyro_z: float, now: Optional[float] = None) -> float:
        t_now = time.perf_counter() if now is None else float(now)
        dt = min(0.2, max(0.0, t_now - self._last_yaw_t)) if self._last_yaw_t is not None else 0.0
        self._last_yaw_t = t_now
        wz = float(raw_gyro_z) - self.calib.imu.gyro_z_bias
        if abs(wz) < 0.025:
            wz = 0.0
        self._integrated_yaw = self.calib.imu._wrap_pi(self._integrated_yaw + wz * dt)
        return self._integrated_yaw

    def reset_yaw(self, capture_gyro_z_bias: bool = False, explicit_bias: Optional[float] = None) -> float:
        with self.lock:
            self._integrated_yaw = 0.0
            self._last_yaw_t = time.perf_counter()
            if self.mode == "mock":
                self.mock_imu_raw_rpy[2] = 0.0
                raw_gz = float(self.mock_gyro[2])
            else:
                raw_gz = float(self._raw_gyro_latest[2])
            if explicit_bias is not None:
                self.calib.imu.gyro_z_bias = float(explicit_bias)
            elif capture_gyro_z_bias:
                self.calib.imu.gyro_z_bias = raw_gz
            return self.calib.imu.gyro_z_bias

    def set_estop(self, active: bool = True) -> bool:
        with self.lock:
            self.estop = bool(active)
            if self.estop:
                self._active_foc_targets.clear()
                self._real_target_q.clear()
            is_ssh_estop = (self.mode == "ssh" and self.estop)
        if is_ssh_estop:
            if not self._send_ssh_msg({"estop": True}):
                with self.lock:
                    self.mode = "mock"
                    self.connected = False
                    self.last_error = "SSH estop failed, switched to mock"
        return self.estop

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            if self.mode == "ssh" and self._ssh_cache is not None:
                s = self._ssh_cache
                by_name = s.get("joints", {}).get("by_name", {})
                head = s.get("joints", {}).get("head", {})
                raw_motors_map = s.get("raw_motors", {})
                motors: Dict[str, Dict[str, Any]] = {}
                for j in self.calib.joints:
                    if j.name == "head_yaw":
                        raw_motor = float(raw_motors_map.get("head_yaw", head.get("position", 0.0)))
                        motors[j.name] = {
                            "raw_motor": raw_motor,
                            "dq": float(head.get("velocity", 0.0)),
                            "temp": int(head.get("temperature", 0)),
                            "error": int(head.get("error", 0)),
                        }
                    else:
                        info = by_name.get(j.name, by_name.get(j.canonical_name, {}))
                        if j.canonical_name in raw_motors_map:
                            raw_motor = float(raw_motors_map[j.canonical_name])
                        else:
                            q_bridge = float(info.get("position", 0.0))
                            raw_motor = j.joint_to_motor(q_bridge)
                        motors[j.name] = {
                            "raw_motor": raw_motor,
                            "dq": float(info.get("velocity", 0.0)),
                            "temp": int(info.get("temp", 0)),
                            "error": int(info.get("error", 0)),
                        }

                imu_raw = s.get("imu", {})
                acc = imu_raw.get("accel_g", [0.0, 0.0, 1.0])
                roll = math.atan2(acc[1], acc[2]) if abs(acc[2]) > 1e-4 or abs(acc[1]) > 1e-4 else 0.0
                pitch = math.atan2(-acc[0], math.sqrt(acc[1] ** 2 + acc[2] ** 2))
                raw_rpy = [roll, pitch, self._integrated_yaw]
                return {
                    "mode": "ssh",
                    "connected": True,
                    "host": self.host,
                    "user": self.user,
                    "status": "connected",
                    "error": self.last_error,
                    "estop": self.estop,
                    "motors": motors,
                    "imu": {
                        "raw_rpy": raw_rpy,
                        "cal_rpy": self.calib.imu.apply(raw_rpy),
                        "gyro": self.calib.imu.apply_gyro([
                            float(imu_raw.get("gyro_rad_s", [0.0, 0.0, 0.0])[0]),
                            (-1.0 if (len(acc) >= 3 and float(acc[2]) < 0.0) else 1.0)
                            * float(imu_raw.get("gyro_rad_s", [0.0, 0.0, 0.0])[1]),
                            float(imu_raw.get("gyro_rad_s", [0.0, 0.0, 0.0])[2]),
                        ]),
                        "accel": acc,
                        "offsets": {
                            "roll": self.calib.imu.roll_offset,
                            "pitch": self.calib.imu.pitch_offset,
                            "yaw": self.calib.imu.yaw_offset,
                            "gyro_z_bias": self.calib.imu.gyro_z_bias,
                        },
                        "signs": {
                            "roll": self.calib.imu.roll_sign,
                            "pitch": self.calib.imu.pitch_sign,
                            "yaw": self.calib.imu.yaw_sign,
                        },
                    },
                    "battery": s.get("battery", {}),
                }

            # Mock mode state
            self._raw_gyro_latest = list(self.mock_gyro)
            if abs(self.mock_gyro[2]) > 0.0:
                self.mock_imu_raw_rpy[2] = self._integrate_yaw_locked(self.mock_gyro[2])
            else:
                # Keep _last_yaw_t fresh while stationary
                self._integrate_yaw_locked(0.0)
            motors = {
                j.name: {
                    "raw_motor": float(self.mock_motor_pos[j.name]),
                    "dq": float(self.mock_motor_vel[j.name]),
                    "temp": 29,
                    "error": 0,
                }
                for j in self.calib.joints
            }
            return {
                "mode": "mock",
                "connected": False,
                "host": self.host,
                "user": self.user,
                "status": "mock",
                "error": self.last_error,
                "estop": self.estop,
                "motors": motors,
                "imu": {
                    "raw_rpy": list(self.mock_imu_raw_rpy),
                    "cal_rpy": self.calib.imu.apply(self.mock_imu_raw_rpy),
                    "gyro": self.calib.imu.apply_gyro(self.mock_gyro),
                    "accel": [0.0, 0.0, 1.0],
                    "offsets": {
                        "roll": self.calib.imu.roll_offset,
                        "pitch": self.calib.imu.pitch_offset,
                        "yaw": self.calib.imu.yaw_offset,
                        "gyro_z_bias": self.calib.imu.gyro_z_bias,
                    },
                    "signs": {
                        "roll": self.calib.imu.roll_sign,
                        "pitch": self.calib.imu.pitch_sign,
                        "yaw": self.calib.imu.yaw_sign,
                    },
                },
                "battery": {
                    "ext_5v_volt": 5.03,
                    "undervoltage_now": False,
                    "status": "mock",
                },
            }


class DashboardContext:
    """Shared application state passed to HTTP request handlers."""

    def __init__(self, calib: CalibrationManager, sim: SimEngine, real: RealEngine):
        self.calib = calib
        self.sim = sim
        self.real = real
        self.last_jog_direction_match: Dict[str, Optional[bool]] = {}
        self._boot_ts = int(time.time() * 1000)

        # Closed-loop deploy manager state
        self._deploy_lock = threading.Lock()
        self._deploy_running = False
        self._deploy_target = "sim"
        self._deploy_mode = "stand"
        self._deploy_dry_run = False
        self._deploy_alpha = 0.0
        self._deploy_vx = 0.0
        self._deploy_vyaw = 0.0
        self._deploy_height = 0.454
        self._deploy_kp = 2.5
        self._deploy_kd = 0.11
        self._deploy_balance_scale = 1.0
        self._deploy_log_file: Optional[str] = None
        self._deploy_error: Optional[str] = None
        self._deploy_stop_evt = threading.Event()
        self._deploy_thread: Optional[threading.Thread] = None

    def _compute_real_imu_tilt(self) -> Tuple[bool, float]:
        real_imu = self.real.get_state()["imu"]["cal_rpy"]
        tilt_deg = max(abs(math.degrees(real_imu[0])), abs(math.degrees(real_imu[1])))
        return (tilt_deg <= 15.0), round(tilt_deg, 2)

    def start_deploy(
        self,
        target: str = "sim",
        mode: str = "stand",
        vx: float = 0.0,
        vyaw: float = 0.0,
        height: Optional[float] = None,
        kp: float = 2.5,
        kd: float = 0.11,
        dry_run: bool = False,
        balance_scale: float = 1.0,
        allow_mock_real: bool = False,
    ) -> Dict[str, Any]:
        target = str(target).lower()
        mode = str(mode).lower()
        if target not in ("sim", "real", "sync"):
            raise ValueError(f"Invalid deploy target {target!r}")
        if mode not in ("stand", "squat", "walk"):
            raise ValueError(f"Invalid deploy mode {mode!r}")

        self.stop_deploy()
        h = float(height) if height is not None else (0.40 if mode == "squat" else 0.454)

        imu_safe, tilt_deg = self._compute_real_imu_tilt()
        if target in ("real", "sync") and not dry_run and not imu_safe:
            msg = (
                f"安全门禁拦截：真机校准后 IMU 倾角为 {tilt_deg:.2f}°（超过 ±15°），"
                "拒绝进入 MODE_FOC！请先在【初始标定】->【IMU 姿态校准】执行一键归零。"
            )
            with self._deploy_lock:
                self._deploy_error = msg
            return {"ok": False, "blocked": True, "error": msg, "imu_tilt_deg": tilt_deg}

        if target in ("real", "sync") and not dry_run and not allow_mock_real and self.real.mode != "ssh":
            msg = "树莓派未连接（当前处于 Mock 离线模式），请先在顶部连接真实树莓派 SSH 后再启动真机闭环！"
            with self._deploy_lock:
                self._deploy_error = msg
            return {"ok": False, "blocked": True, "error": msg}

        with self._deploy_lock:
            self._deploy_running = True
            self._deploy_target = target
            self._deploy_mode = mode
            self._deploy_dry_run = bool(dry_run)
            self._deploy_alpha = 0.0 if target in ("real", "sync") else 1.0
            self._deploy_vx = float(vx)
            self._deploy_vyaw = float(vyaw)
            self._deploy_height = h
            self._deploy_kp = float(kp)
            self._deploy_kd = float(kd)
            self._deploy_balance_scale = max(0.0, min(1.0, float(balance_scale)))
            self._deploy_error = None
            self._deploy_stop_evt.clear()

        if target in ("sim", "sync"):
            self.sim.start_deploy(mode=mode, vx=vx, vyaw=vyaw, height=h)

        if target in ("real", "sync") and not dry_run:
            self._deploy_thread = threading.Thread(target=self._deploy_real_loop, daemon=True)
            self._deploy_thread.start()

        return {"ok": True, "deploy": self.get_deploy_state()}

    def _deploy_ssh_loop(self, logger: BlackboxFlightLogger, joint_names: List[str]) -> None:
        """Delegate 60Hz closed-loop to Pi worker; Mac only sends high-level commands and logs telemetry."""
        with self._deploy_lock:
            mode0 = self._deploy_mode
            vx0 = self._deploy_vx
            vyaw0 = self._deploy_vyaw
            h0 = self._deploy_height
            kp0 = self._deploy_kp
            kd0 = self._deploy_kd
            bal0 = self._deploy_balance_scale

        if not self.real._send_ssh_msg({
            "deploy_start": {
                "mode": mode0,
                "vx": vx0,
                "vyaw": vyaw0,
                "height": h0,
                "kp": kp0,
                "kd": kd0,
                "balance_scale": bal0,
                "com_pitch_trim": 0.04,
            }
        }):
            with self._deploy_lock:
                self._deploy_running = False
                self._deploy_error = "无法向树莓派下发 deploy_start 指令"
            return

        last_cmd = (mode0, vx0, vyaw0, h0)
        last_tel_t = -1.0
        hold_warned = False
        try:
            while not self._deploy_stop_evt.is_set():
                with self._deploy_lock:
                    cur_cmd = (self._deploy_mode, self._deploy_vx, self._deploy_vyaw, self._deploy_height)
                if cur_cmd != last_cmd:
                    self.real._send_ssh_msg({
                        "deploy_cmd": {
                            "mode": cur_cmd[0],
                            "vx": cur_cmd[1],
                            "vyaw": cur_cmd[2],
                            "height": cur_cmd[3],
                        }
                    })
                    last_cmd = cur_cmd

                tel = self.real.get_deploy_telemetry()
                rst = self.real.get_state()
                if tel and float(tel.get("t", -1.0)) != last_tel_t:
                    last_tel_t = float(tel["t"])
                    g_act = str(tel.get("guardian_action", "ALLOW"))
                    g_reason = str(tel.get("guardian_reason", ""))
                    logger.log_frame(
                        t=float(tel.get("t", 0.0)),
                        mode=str(tel.get("mode", cur_cmd[0])),
                        cmd_vx=float(tel.get("cmd_vx", cur_cmd[1])),
                        cmd_vyaw=float(tel.get("cmd_vyaw", cur_cmd[2])),
                        cur_vx=float(tel.get("cur_vx", 0.0)),
                        cur_vyaw=float(tel.get("cur_vyaw", 0.0)),
                        cur_h=float(tel.get("cur_h", 0.454)),
                        roll_deg=float(tel.get("roll_deg", 0.0)),
                        pitch_deg=float(tel.get("pitch_deg", 0.0)),
                        loop_hz=float(tel.get("loop_hz", 0.0)),
                        step_dt=float(tel.get("step_dt", 0.017)),
                        alpha=float(tel.get("alpha", 0.0)),
                        q_cmd=tel.get("q_cmd", [0.0] * 11),
                        q_act=tel.get("q_act", [0.0] * 11),
                        dq_act=tel.get("dq_act", [0.0] * 11),
                        joint_names=joint_names,
                        guardian_action=g_act,
                        battery=rst.get("battery"),
                    )
                    with self._deploy_lock:
                        self._deploy_alpha = round(float(tel.get("alpha", 0.0)), 3)
                        if g_reason:
                            self._deploy_error = g_reason
                        mirror_sim = (self._deploy_target == "real")
                    if mirror_sim:
                        self.sim.mirror_real_pose(
                            tel.get("q_act", [0.0] * 11),
                            math.radians(float(tel.get("roll_deg", 0.0))),
                            math.radians(float(tel.get("pitch_deg", 0.0))),
                            0.0,
                        )
                    if g_act == "HOLD_STAND_ALERT":
                        logger.flush()
                        if not hold_warned:
                            print(f"\a\033[91m[守护拦截: 电机已原地锁死保持(MODE_FOC)] {g_reason}\033[0m", flush=True)
                            hold_warned = True
                    elif g_act == "HARD_BRAKE":
                        print(f"\a\033[91m{g_reason}\033[0m", flush=True)
                        with self._deploy_lock:
                            self._deploy_running = False
                        break
                time.sleep(0.02)
        finally:
            self.real._send_ssh_msg({"deploy_stop": True})
            self.sim.set_mirror_real_imu(False)
            log_path = logger.close()
            print(f"[黑匣子日志] 已保存至: {log_path}", flush=True)

    def _deploy_real_loop(self) -> None:
        joint_names = [j.name for j in self.calib.joints]
        logger = BlackboxFlightLogger()
        with self._deploy_lock:
            self._deploy_log_file = logger.file_path
        if self.real.mode == "ssh":
            self._deploy_ssh_loop(logger, joint_names)
            return
        dt = 0.02
        ctrl = QminiClassicalController(dt=dt)
        # Soft, well-damped attitude gains for lightweight battery-less real rig (default 0.0 = pure joint PD stand)
        bal_scale = float(getattr(self, "_deploy_balance_scale", 1.0))
        ctrl.balance_controller.kp_roll = 0.50 * bal_scale
        ctrl.balance_controller.kd_roll = 0.070 * bal_scale
        ctrl.balance_controller.kp_pitch = 0.35 * bal_scale
        ctrl.balance_controller.kd_pitch = 0.050 * bal_scale
        ctrl.balance_controller.kp_yaw = 0.0
        ctrl.balance_controller.kd_yaw = 0.0
        ctrl.gait_generator.step_period = 0.36
        ctrl.gait_generator.cycle_period = 0.72
        ctrl.gait_generator.step_height = 0.032
        ctrl.gait_generator.dsp_ratio = 0.22
        ctrl.gait_generator.ssp_ratio = 0.78
        ctrl.gait_generator.sway_amplitude = 0.038

        real_st = self.real.get_state()
        raw_motors = {j.name: real_st["motors"][j.name]["raw_motor"] for j in self.calib.joints}
        unwrap_notes = self.calib.auto_unwrap_leg_joints(raw_motors)
        if unwrap_notes:
            print("[开机整圈对齐]", "; ".join(unwrap_notes), flush=True)
        q_init = np.array(
            [self.calib.joints[i].motor_to_joint(raw_motors[self.calib.joints[i].name]) for i in range(11)],
            dtype=np.float64,
        )
        # Complementary filter + gyro LPF state to reject IMU jitter
        roll_f = float(real_st["imu"]["cal_rpy"][0])
        pitch_f = float(real_st["imu"]["cal_rpy"][1])
        gyro_f = np.zeros(3, dtype=np.float64)
        h_rate = 0.454
        cur_h = 0.454
        prev_q_cmd = q_init.copy()
        dq_ff = np.zeros(11, dtype=np.float64)
        guardian = ActionSafetyGuardian(joint_names=[j.name for j in self.calib.joints])
        pitch_int = 0.0
        com_pitch_trim = 0.04
        prev_mode = "stand"
        mode_blend_t = -1.0
        mode_blend_start_q = q_init.copy()
        cur_vx = 0.0
        cur_vyaw = 0.0
        ctrl_t = 0.0
        t_start = time.perf_counter()
        last_t = t_start
        try:
            while not self._deploy_stop_evt.is_set():
                t_loop = time.perf_counter()
                elapsed = t_loop - t_start
                with self._deploy_lock:
                    mode = self._deploy_mode
                    vx = self._deploy_vx
                    vyaw = self._deploy_vyaw
                    h = self._deploy_height
                    kp = self._deploy_kp
                    kd = self._deploy_kd

                # S-curve height planner: 0.070 m/s rate limit + tau=0.18s first-order smoothing (aligned with run_qmini_real.py)
                h_clamped = max(0.380, min(0.454, float(h)))
                dh = h_clamped - h_rate
                max_dh = 0.070 * dt
                h_rate = h_clamped if abs(dh) <= max_dh else h_rate + (max_dh if dh > 0 else -max_dh)
                cur_h += (dt / (0.18 + dt)) * (h_rate - cur_h)
                is_walk_idle = (mode == "walk" and abs(vx) < 0.015 and abs(vyaw) < 0.03 and abs(cur_vx) < 0.015 and abs(cur_vyaw) < 0.03)
                eff_mode = "stand" if (elapsed < 1.5 or is_walk_idle) else mode
                if eff_mode != prev_mode:
                    if eff_mode in ("walk", "turn") and prev_mode in ("stand", "squat"):
                        ctrl.gait_generator.cycle_time = 0.0
                    mode_blend_t = elapsed
                    mode_blend_start_q = prev_q_cmd.copy()
                    prev_mode = eff_mode
                step_dt = max(0.005, t_loop - last_t) if elapsed > 0.01 else dt
                max_dvx = 0.25 * step_dt
                max_dvyaw = 0.80 * step_dt
                tgt_vx = 0.0 if elapsed < 1.5 else vx
                tgt_vyaw = 0.0 if elapsed < 1.5 else vyaw
                cur_vx = tgt_vx if abs(tgt_vx - cur_vx) <= max_dvx else cur_vx + (max_dvx if tgt_vx > cur_vx else -max_dvx)
                cur_vyaw = tgt_vyaw if abs(tgt_vyaw - cur_vyaw) <= max_dvyaw else cur_vyaw + (max_dvyaw if tgt_vyaw > cur_vyaw else -max_dvyaw)
                ctrl.set_command(vx=cur_vx, vy=0.0, vyaw=cur_vyaw, height=cur_h, mode=eff_mode)

                rst = self.real.get_state()
                cal_rpy = rst["imu"]["cal_rpy"]
                gyro = rst["imu"]["gyro"]
                gyro_f = 0.55 * gyro_f + 0.45 * np.array(gyro, dtype=np.float64)
                roll_f = 0.94 * (roll_f + float(gyro_f[0]) * dt) + 0.06 * float(cal_rpy[0])
                pitch_f = 0.94 * (pitch_f + float(gyro_f[1]) * dt) + 0.06 * float(cal_rpy[1])
                filtered_rpy = [roll_f, pitch_f, float(cal_rpy[2])]

                tilt_deg = max(abs(math.degrees(roll_f)), abs(math.degrees(pitch_f)))
                errs = [rst["motors"][j.name]["error"] for j in self.calib.joints]

                q_act = np.array(
                    [self.calib.joints[i].motor_to_joint(rst["motors"][self.calib.joints[i].name]["raw_motor"]) for i in range(11)],
                    dtype=np.float64,
                )
                dq_act = np.array([rst["motors"][j.name]["dq"] for j in self.calib.joints], dtype=np.float64)
                step_dt = max(0.005, t_loop - last_t) if elapsed > 0.01 else dt
                ctrl_t += min(step_dt, 0.025)
                pitch_int = 0.0
                effective_pitch = pitch_f - com_pitch_trim + pitch_int
                _, dbg = ctrl.update(
                    ctrl_t,
                    np.array([0.0, 0.0, cur_h]),
                    np.array([roll_f, effective_pitch, 0.0]),
                    np.zeros(3),
                    gyro_f,
                    q_act,
                    dq_act,
                    (True, True),
                )
                q_des_ctrl = dbg["q_des"]
                if mode_blend_t >= 0.0 and (elapsed - mode_blend_t) < 0.50:
                    beta = max(0.0, min(1.0, (elapsed - mode_blend_t) / 0.50))
                    q_des_ctrl = (1.0 - beta) * mode_blend_start_q + beta * q_des_ctrl
                alpha = min(1.0, elapsed / 1.5)
                q_cmd = (1.0 - alpha) * q_init + alpha * q_des_ctrl
                if guardian.hold_alert_active:
                    q_cmd = guardian.get_hold_stand_command()
                    guard_res = guardian.validate_and_guard(
                        q_des=q_cmd,
                        q_act=q_act,
                        prev_q_cmd=prev_q_cmd,
                        alpha=alpha,
                        tilt_deg=tilt_deg,
                        motor_errors=errs,
                        battery=rst.get("battery"),
                    )
                    if not guard_res.safe and guard_res.action == "HARD_BRAKE":
                        self.real.set_estop(True)
                        guardian.trigger_hard_fault_alert(guard_res.reason, bridge=None)
                        with self._deploy_lock:
                            self._deploy_running = False
                            self._deploy_error = guard_res.reason
                        break
                    dq_ff = np.zeros(11, dtype=np.float64)
                else:
                    guard_res = guardian.validate_and_guard(
                        q_des=q_cmd,
                        q_act=q_act,
                        prev_q_cmd=prev_q_cmd,
                        alpha=alpha,
                        tilt_deg=tilt_deg,
                        motor_errors=errs,
                        battery=rst.get("battery"),
                    )
                    if not guard_res.safe:
                        if guard_res.action == "HARD_BRAKE":
                            self.real.set_estop(True)
                            guardian.trigger_hard_fault_alert(guard_res.reason, bridge=None)
                            with self._deploy_lock:
                                self._deploy_running = False
                                self._deploy_error = guard_res.reason
                            break
                        guardian.trigger_hold_stand_alert(guard_res.reason)
                        q_cmd = guardian.get_hold_stand_command()
                        dq_ff = np.zeros(11, dtype=np.float64)
                    else:
                        if mode == "stand" and abs(h_clamped - cur_h) < 0.002 and alpha >= 1.0:
                            dq_ff = np.zeros(11, dtype=np.float64)
                        else:
                            raw_dq = np.clip((q_cmd - prev_q_cmd) / step_dt, -3.0, 3.0)
                            dq_ff = 0.85 * dq_ff + 0.15 * raw_dq
                            dq_ff = np.where(np.abs(dq_ff) < 0.08, 0.0, dq_ff)
                last_t = t_loop
                prev_q_cmd = q_cmd.copy()
                eff_kd = max(float(kd), 0.16) if guardian.hold_alert_active else float(kd)
                self.real.set_foc_batch(
                    {j.name: float(q_cmd[i]) for i, j in enumerate(self.calib.joints)},
                    kp=kp,
                    kd=eff_kd,
                    direct=(alpha >= 1.0),
                    joint_vels={j.name: float(dq_ff[i]) for i, j in enumerate(self.calib.joints)},
                )
                loop_hz = 1.0 / max(1e-4, step_dt)
                logger.log_frame(
                    t=elapsed,
                    mode=mode,
                    cmd_vx=vx,
                    cmd_vyaw=vyaw,
                    cur_vx=cur_vx,
                    cur_vyaw=cur_vyaw,
                    cur_h=cur_h,
                    roll_deg=math.degrees(roll_f),
                    pitch_deg=math.degrees(pitch_f),
                    loop_hz=loop_hz,
                    step_dt=step_dt,
                    alpha=alpha,
                    q_cmd=q_cmd,
                    q_act=q_act,
                    dq_act=dq_act,
                    joint_names=joint_names,
                    guardian_action=(guard_res.action if not guard_res.safe else ("HOLD_STAND_ALERT" if guardian.hold_alert_active else "ALLOW")),
                    battery=rst.get("battery"),
                )
                if not guard_res.safe and guard_res.action == "HOLD_STAND_ALERT":
                    logger.flush()
                with self._deploy_lock:
                    self._deploy_alpha = round(alpha, 3)
                    mirror_sim = (self._deploy_target == "real")
                if mirror_sim:
                    self.sim.mirror_real_pose(q_act, roll_f, pitch_f, 0.0)

                spent = time.perf_counter() - t_loop
                if spent < dt:
                    time.sleep(dt - spent)
        finally:
            self.sim.set_mirror_real_imu(False)
            log_path = logger.close()
            print(f"[黑匣子日志] 已保存至: {log_path}", flush=True)

    def update_deploy_command(
        self,
        mode: Optional[str] = None,
        vx: Optional[float] = None,
        vyaw: Optional[float] = None,
        height: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._deploy_lock:
            if mode is not None:
                self._deploy_mode = str(mode).lower()
            if vx is not None:
                self._deploy_vx = float(vx)
            if vyaw is not None:
                self._deploy_vyaw = float(vyaw)
            if height is not None:
                self._deploy_height = float(height)
            elif mode is not None and height is None:
                self._deploy_height = 0.40 if self._deploy_mode == "squat" else 0.454
            target = self._deploy_target
        if target in ("sim", "sync"):
            self.sim.update_deploy_command(mode=mode, vx=vx, vyaw=vyaw, height=height)
        return {"ok": True, "deploy": self.get_deploy_state()}

    def stop_deploy(self) -> Dict[str, Any]:
        self._deploy_stop_evt.set()
        if self._deploy_thread is not None and self._deploy_thread.is_alive():
            self._deploy_thread.join(timeout=1.5)
        self._deploy_thread = None
        if self.sim.deploy_active:
            self.sim.stop_deploy()
        with self._deploy_lock:
            was_real = self._deploy_running and self._deploy_target in ("real", "sync") and not self._deploy_dry_run
            self._deploy_running = False
            self._deploy_alpha = 0.0
        if was_real:
            self.real.set_estop(True)
        return {"ok": True, "deploy": self.get_deploy_state()}

    def get_deploy_state(self) -> Dict[str, Any]:
        imu_safe, imu_tilt_deg = self._compute_real_imu_tilt()
        sim_imu = self.sim.get_state()["imu"]["rpy"]
        sim_tilt_deg = round(max(abs(math.degrees(sim_imu[0])), abs(math.degrees(sim_imu[1]))), 2)
        with self._deploy_lock:
            return {
                "running": self._deploy_running,
                "target": self._deploy_target,
                "mode": self._deploy_mode,
                "dry_run": self._deploy_dry_run,
                "soft_start_alpha": self._deploy_alpha,
                "imu_safe": imu_safe,
                "imu_tilt_deg": imu_tilt_deg,
                "vx": self._deploy_vx,
                "vyaw": self._deploy_vyaw,
                "height": self._deploy_height,
                "sim_tilt_deg": sim_tilt_deg,
                "log_file": self._deploy_log_file,
                "last_error": self._deploy_error,
            }

    def build_full_state(self, include_frame: bool = False) -> Dict[str, Any]:
        real_state = self.real.get_state()
        if self.sim.mirror_real_imu and self.sim.pinned_rig and not self.sim.deploy_active:
            self.sim.update_mirror_rpy(real_state["imu"]["cal_rpy"])
        sim_state = self.sim.get_state()

        joints_payload: List[Dict[str, Any]] = []
        for idx, j in enumerate(self.calib.joints):
            sj = sim_state["joints"][j.name]
            rm = real_state["motors"][j.name]
            raw_motor = float(rm["raw_motor"])
            real_cal_q = j.motor_to_joint(raw_motor)
            sim_q = float(sj["q"])
            diff_rad = real_cal_q - sim_q
            consistency = self.calib.check_consistency(
                sim_q,
                real_cal_q,
                direction_mismatch=(
                    False if self.last_jog_direction_match.get(j.name) is None
                    else not self.last_jog_direction_match[j.name]
                ),
            )
            joints_payload.append({
                "index": idx,
                "name": j.name,
                "canonical_name": j.canonical_name,
                "name_zh": j.name_zh,
                "port": j.port,
                "motor_id": j.motor_id,
                "sign": j.sign,
                "zero_offset": round(j.zero_offset, 6),
                "sim_nominal": j.sim_nominal,
                "range": [j.range_min, j.range_max],
                "sim_q": round(sim_q, 6),
                "sim_dq": round(float(sj["dq"]), 6),
                "sim_target": round(float(sj["target"]), 6),
                "real_raw_motor": round(raw_motor, 6),
                "real_cal_q": round(real_cal_q, 6),
                "real_dq": round(float(rm["dq"]), 6),
                "real_temp": int(rm["temp"]),
                "real_error": int(rm["error"]),
                "diff_rad": round(diff_rad, 6),
                "consistency": consistency,
            })

        sim_block: Dict[str, Any] = {
            "running": sim_state["running"],
            "pinned_rig": sim_state.get("pinned_rig", True),
            "mirror_real_imu": sim_state.get("mirror_real_imu", False),
            "render_available": sim_state["render_available"],
            "sim_frame_url": "/api/sim_frame",
            "estop": sim_state["estop"],
            "kp": sim_state["kp"],
            "kd": sim_state["kd"],
            "selected_joint": sim_state["selected_joint"],
            "camera": sim_state["camera"],
            "imu": sim_state["imu"],
        }
        if include_frame:
            png = self.sim.get_png_frame()
            sim_block["sim_frame_b64"] = base64.b64encode(png).decode("ascii") if png else None

        static_mtime = 0
        try:
            for p in glob.glob(os.path.join(STATIC_DIR, "*")):
                static_mtime = max(static_mtime, int(os.stat(p).st_mtime_ns))
        except OSError:
            pass

        return {
            "timestamp": time.time(),
            "server_boot_id": f"{self._boot_ts}-{static_mtime}",
            "selected_joint": sim_state["selected_joint"],
            "camera": sim_state["camera"],
            "deploy": self.get_deploy_state(),
            "sim": sim_block,
            "real": {
                "mode": real_state["mode"],
                "connected": real_state["connected"],
                "host": real_state["host"],
                "user": real_state["user"],
                "status": real_state["status"],
                "error": real_state["error"],
                "estop": real_state["estop"],
                "battery": real_state["battery"],
                "imu": real_state["imu"],
            },
            "joints": joints_payload,
            "config_path": self.calib.config_path,
        }


def make_handler_class(ctx: DashboardContext):
    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep server console clean; errors still logged via log_error
            pass

        def handle(self) -> None:
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                pass

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/state":
                qs = parse_qs(parsed.query)
                include_frame = qs.get("include_frame", ["0"])[0] in ("1", "true", "yes")
                self._send_json(200, ctx.build_full_state(include_frame=include_frame))
                return

            if path == "/api/logs/latest":
                with ctx._deploy_lock:
                    cur_log = ctx._deploy_log_file
                self._send_json(200, read_latest_log(tail_rows=60, explicit_path=cur_log))
                return

            if path == "/api/sim_frame":
                png = ctx.sim.get_png_frame()
                if png is None:
                    self._send_json(503, {"ok": False, "error": "Offscreen rendering unavailable"})
                else:
                    self._send_bytes(200, "image/png", png)
                return

            # Static files from calib_dashboard/static/
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            safe_path = os.path.normpath(os.path.join(STATIC_DIR, rel))
            if not safe_path.startswith(os.path.abspath(STATIC_DIR)):
                self._send_json(403, {"ok": False, "error": "Forbidden"})
                return
            if not os.path.isfile(safe_path):
                self._send_json(404, {"ok": False, "error": f"Not found: {path}"})
                return

            mime, _ = mimetypes.guess_type(safe_path)
            if safe_path.endswith(".js"):
                mime = "application/javascript; charset=utf-8"
            elif safe_path.endswith(".css"):
                mime = "text/css; charset=utf-8"
            elif safe_path.endswith(".html"):
                mime = "text/html; charset=utf-8"
            with open(safe_path, "rb") as f:
                self._send_bytes(200, mime or "application/octet-stream", f.read())

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON body: {exc}"})
                return

            try:
                if path == "/api/jog":
                    self._handle_jog(body)
                elif path == "/api/calibrate":
                    self._handle_calibrate(body)
                elif path == "/api/estop":
                    active = body.get("active", True)
                    if "release" in body:
                        active = not bool(body["release"])
                    if bool(active):
                        ctx.stop_deploy()
                    ctx.sim.set_estop(bool(active))
                    ctx.real.set_estop(bool(active))
                    self._send_json(200, {"ok": True, "estop": bool(active)})
                elif path == "/api/connect_pi":
                    res = ctx.real.connect(
                        mode=str(body.get("mode", "mock")),
                        host=body.get("host"),
                        user=body.get("user"),
                        password=body.get("password"),
                        reset_mock=bool(body.get("reset_mock", False)),
                        mock_offsets=body.get("mock_offsets"),
                    )
                    self._send_json(200, res)
                elif path == "/api/save_config":
                    saved_path = ctx.calib.save(body.get("path"))
                    self._send_json(200, {"ok": True, "path": saved_path})
                elif path == "/api/load_config":
                    req_path = body.get("path") or ctx.calib.config_path
                    if not os.path.exists(req_path):
                        ctx.calib.save(req_path)
                        self._send_json(200, {
                            "ok": True,
                            "path": req_path,
                            "config": ctx.calib.to_dict(),
                            "message": "尚未找到配置文件，已自动初始化为默认出厂配置",
                        })
                    else:
                        loaded = ctx.calib.load(req_path)
                        self._send_json(200, {"ok": True, "path": ctx.calib.config_path, "config": loaded})
                elif path == "/api/select_joint":
                    selected = ctx.sim.set_selected_joint(body.get("joint"))
                    self._send_json(200, {"ok": True, "selected_joint": selected})
                elif path == "/api/camera":
                    cam = ctx.sim.set_camera(
                        preset=body.get("preset"),
                        azimuth=body.get("azimuth"),
                        elevation=body.get("elevation"),
                        distance=body.get("distance"),
                        lookat=body.get("lookat"),
                    )
                    self._send_json(200, {"ok": True, "camera": cam, "frame_ts": time.time()})
                elif path == "/api/deploy/start":
                    res = ctx.start_deploy(
                        target=str(body.get("target", "sim")),
                        mode=str(body.get("mode", "stand")),
                        vx=float(body.get("vx", 0.0)),
                        vyaw=float(body.get("vyaw", 0.0)),
                        height=body.get("height"),
                        kp=float(body.get("kp", 2.5)),
                        kd=float(body.get("kd", 0.11)),
                        dry_run=bool(body.get("dry_run", False)),
                        balance_scale=float(body.get("balance_scale", 1.0)),
                        allow_mock_real=bool(body.get("allow_mock_real", False)),
                    )
                    self._send_json(200, res)
                elif path == "/api/deploy/command":
                    res = ctx.update_deploy_command(
                        mode=body.get("mode"),
                        vx=body.get("vx"),
                        vyaw=body.get("vyaw"),
                        height=body.get("height"),
                    )
                    self._send_json(200, res)
                elif path == "/api/deploy/push":
                    ctx.sim.apply_push(force=float(body.get("force", 10.0)))
                    self._send_json(200, {"ok": True, "force": float(body.get("force", 10.0))})
                elif path == "/api/reset_stand":
                    res = ctx.real.reset_nominal_stand(
                        kp=float(body.get("kp", 2.0)),
                        kd=float(body.get("kd", 0.12)),
                    )
                    self._send_json(200, res)
                elif path == "/api/deploy/stop":
                    res = ctx.stop_deploy()
                    self._send_json(200, res)
                elif path == "/api/deploy/sync_pi":
                    res = ctx.real.sync_files_to_pi()
                    self._send_json(200, res)
                elif path == "/api/imu_mirror":
                    enabled = bool(body.get("enabled", False))
                    real_rpy = ctx.real.get_state()["imu"]["cal_rpy"]
                    mirrored = ctx.sim.set_mirror_real_imu(enabled, initial_rpy=real_rpy)
                    self._send_json(200, {"ok": True, "mirror_real_imu": mirrored})
                else:
                    self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})
            except KeyError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

        def _handle_jog(self, body: Dict[str, Any]) -> None:
            joint_name = str(body.get("joint", ""))
            j = ctx.calib.get_joint(joint_name)
            target = str(body.get("target", "sync")).lower()
            if target not in ("sim", "real", "sync"):
                raise ValueError(f"Invalid target {target!r}; expected 'sim', 'real', or 'sync'")

            kp_arg = body.get("kp")
            kd_arg = body.get("kd")
            is_auto = (kp_arg is None or str(kp_arg).lower() == "auto")
            auto_sim_kp = 40.0 if j.name in {"head_yaw", "LL_ankle", "RL_ankle", "LL_hip_yaw", "RL_hip_yaw"} else 60.0
            auto_sim_kd = 2.0 if auto_sim_kp <= 40.0 else 3.0
            sim_kp = auto_sim_kp if is_auto else float(kp_arg)
            sim_kd = auto_sim_kd if (kd_arg is None or str(kd_arg).lower() == "auto") else float(kd_arg)

            sim_before = ctx.sim.get_state()["joints"][j.name]
            real_before_motor = ctx.real.get_state()["motors"][j.name]["raw_motor"]
            real_before_q = j.motor_to_joint(real_before_motor)

            action = body.get("action")
            if action == "nominal":
                sim_target = j.sim_nominal
                real_target = j.sim_nominal
            elif action == "zero":
                sim_target = 0.0
                real_target = 0.0
            elif "target_rad" in body and body["target_rad"] is not None:
                sim_target = float(body["target_rad"])
                real_target = float(body["target_rad"])
            elif "delta_rad" in body and body["delta_rad"] is not None:
                delta = float(body["delta_rad"])
                sim_target = float(sim_before["target"]) + delta
                real_base_q = ctx.real.get_target_q(j.name, real_before_q)
                real_target = real_base_q + delta
            else:
                raise ValueError("Must provide delta_rad, target_rad, or action ('nominal'|'zero')")

            if target in ("sim", "sync"):
                sim_target = ctx.sim.set_joint_target(j.name, sim_target, kp=sim_kp, kd=sim_kd)
            if target in ("real", "sync"):
                if target == "real":
                    # In Real-only zero-finding mode, allow +-2 full turns so uncalibrated offset doesn't block movement
                    clamped_real = max(-12.56, min(12.56, real_target))
                else:
                    clamped_real = max(j.range_min, min(j.range_max, real_target))
                ctx.real.jog_joint(
                    j.name,
                    clamped_real,
                    kp=None if is_auto else float(kp_arg),
                    kd=None if (kd_arg is None or str(kd_arg).lower() == "auto") else float(kd_arg),
                )

            sim_after_q = ctx.sim.get_state()["joints"][j.name]["q"]
            real_after_q = j.motor_to_joint(ctx.real.get_state()["motors"][j.name]["raw_motor"])

            direction_match: Optional[bool] = None
            if target == "sync":
                d_sim = sim_after_q - float(sim_before["q"])
                d_real = real_after_q - real_before_q
                if abs(d_sim) > 1e-4 and abs(d_real) > 1e-4:
                    direction_match = (d_sim * d_real) > 0
                    ctx.last_jog_direction_match[j.name] = direction_match

            self._send_json(200, {
                "ok": True,
                "joint": j.name,
                "target": target,
                "sim_q": round(sim_after_q, 6),
                "real_cal_q": round(real_after_q, 6),
                "direction_match": direction_match,
            })

        def _handle_calibrate(self, body: Dict[str, Any]) -> None:
            action = body.get("action")

            # IMU calibration actions
            if action == "zero_imu":
                ctx.real.reset_yaw(capture_gyro_z_bias=True)
                raw_rpy = ctx.real.get_state()["imu"]["raw_rpy"]
                offsets = ctx.calib.zero_imu(raw_rpy)
                self._send_json(200, {"ok": True, "imu_offsets": offsets})
                return
            if action == "align_imu_to_sim":
                ctx.real.reset_yaw(capture_gyro_z_bias=True)
                raw_rpy = ctx.real.get_state()["imu"]["raw_rpy"]
                sim_rpy = ctx.sim.get_state()["imu"]["rpy"]
                offsets = ctx.calib.align_imu_to_sim(raw_rpy, sim_rpy)
                self._send_json(200, {"ok": True, "imu_offsets": offsets})
                return
            if action == "reset_imu_offsets":
                ctx.real.reset_yaw(explicit_bias=0.0)
                offsets = ctx.calib.set_imu_offsets(0.0, 0.0, 0.0)
                self._send_json(200, {"ok": True, "imu_offsets": offsets})
                return

            if action == "align_all_to_sim":
                real_st = ctx.real.get_state()
                sim_st = ctx.sim.get_state()
                raw_motors = {j.name: real_st["motors"][j.name]["raw_motor"] for j in ctx.calib.joints}
                sim_q = {j.name: sim_st["joints"][j.name]["q"] for j in ctx.calib.joints}
                for j in ctx.calib.joints:
                    ctx.calib.align_to_sim(j.name, raw_motors[j.name], sim_q[j.name])
                ctx.calib.save()
                self._send_json(200, {"ok": True, "message": "全部 11 关节已一键对齐到当前 Sim 标称姿态并保存配置"})
                return

            if action == "auto_unwrap":
                real_st = ctx.real.get_state()
                raw_motors = {j.name: real_st["motors"][j.name]["raw_motor"] for j in ctx.calib.joints}
                notes = ctx.calib.auto_unwrap_leg_joints(raw_motors)
                ctx.calib.save()
                msg = "；".join(notes) if notes else "全部腿部关节圈数已处于最优对齐状态，无需额外吸附"
                self._send_json(200, {"ok": True, "message": msg, "notes": notes})
                return
            if ("imu_offsets" in body and isinstance(body["imu_offsets"], dict)) or (
                "imu_signs" in body and isinstance(body["imu_signs"], dict)
            ):
                offsets = ctx.calib.imu.to_dict()
                if "imu_offsets" in body and isinstance(body["imu_offsets"], dict):
                    ioff = body["imu_offsets"]
                    offsets = ctx.calib.set_imu_offsets(
                        roll=ioff.get("roll"),
                        pitch=ioff.get("pitch"),
                        yaw=ioff.get("yaw"),
                    )
                if "imu_signs" in body and isinstance(body["imu_signs"], dict):
                    isgn = body["imu_signs"]
                    offsets = ctx.calib.set_imu_signs(
                        roll=isgn.get("roll"),
                        pitch=isgn.get("pitch"),
                        yaw=isgn.get("yaw"),
                    )
                self._send_json(200, {"ok": True, "imu_offsets": offsets})
                return

            # Joint calibration actions
            joint_name = str(body.get("joint", ""))
            j = ctx.calib.get_joint(joint_name)

            if "sign" in body and body["sign"] is not None:
                ctx.calib.set_sign(j.name, int(body["sign"]))
                ctx.last_jog_direction_match.pop(j.name, None)

            if "zero_offset" in body and body["zero_offset"] is not None:
                ctx.calib.set_zero_offset(j.name, float(body["zero_offset"]))

            if "delta_offset" in body and body["delta_offset"] is not None:
                ctx.calib.adjust_zero_offset(j.name, float(body["delta_offset"]))

            if action == "align_to_sim":
                raw_motor = ctx.real.get_state()["motors"][j.name]["raw_motor"]
                sim_q = ctx.sim.get_state()["joints"][j.name]["q"]
                ctx.calib.align_to_sim(j.name, raw_motor, sim_q)
            elif action == "zero_here":
                raw_motor = ctx.real.get_state()["motors"][j.name]["raw_motor"]
                ctx.calib.zero_here(j.name, raw_motor)

            raw_motor = ctx.real.get_state()["motors"][j.name]["raw_motor"]
            real_cal_q = j.motor_to_joint(raw_motor)
            sim_q = ctx.sim.get_state()["joints"][j.name]["q"]
            self._send_json(200, {
                "ok": True,
                "joint": j.name,
                "sign": j.sign,
                "zero_offset": round(j.zero_offset, 6),
                "real_cal_q": round(real_cal_q, 6),
                "sim_q": round(sim_q, 6),
                "diff_rad": round(real_cal_q - sim_q, 6),
            })

    return DashboardHandler


class QminiHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def create_server(
    host: str = "0.0.0.0",
    port: int = 8765,
    config_path: Optional[str] = None,
    headless_render: bool = True,
) -> Tuple[ThreadingHTTPServer, DashboardContext]:
    """Create and configure the calibration dashboard server (usable in tests)."""
    calib = CalibrationManager(config_path=config_path or DEFAULT_CONFIG_PATH)
    sim = SimEngine(SCENE_XML_PATH, calib, headless_render=headless_render)
    real = RealEngine(calib)
    ctx = DashboardContext(calib, sim, real)
    handler_cls = make_handler_class(ctx)
    httpd = QminiHTTPServer((host, port), handler_cls)
    return httpd, ctx


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qmini Sim-to-Real Calibration Dashboard Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to calibration_config.json")
    parser.add_argument(
        "--headless-render",
        dest="headless_render",
        action="store_true",
        default=True,
        help="Enable MuJoCo offscreen PNG rendering (default: enabled)",
    )
    parser.add_argument(
        "--no-headless-render",
        dest="headless_render",
        action="store_false",
        help="Disable MuJoCo offscreen rendering",
    )
    parser.add_argument(
        "--reload",
        dest="reload",
        action="store_true",
        default=True,
        help="Auto-restart server when Python files change (default: enabled)",
    )
    parser.add_argument(
        "--no-reload",
        dest="reload",
        action="store_false",
        help="Disable auto-reload supervisor",
    )
    return parser


def _snapshot_watched_mtimes() -> Dict[str, int]:
    patterns = [
        os.path.join(PROJECT_ROOT, "calib_dashboard", "*.py"),
        os.path.join(PROJECT_ROOT, "pi_bridge.py"),
        os.path.join(PROJECT_ROOT, "safety_guardian.py"),
        os.path.join(PROJECT_ROOT, "qmini_controller", "*.py"),
    ]
    mtimes: Dict[str, int] = {}
    for pat in patterns:
        for path in glob.glob(pat):
            try:
                mtimes[path] = int(os.stat(path).st_mtime_ns)
            except OSError:
                pass
    return mtimes


def _run_reload_supervisor(args: argparse.Namespace) -> None:
    child_cmd = [
        sys.executable,
        "-m",
        "calib_dashboard.server",
        "--no-reload",
        "--host",
        str(args.host),
        "--port",
        str(args.port),
        "--config",
        str(args.config),
        "--headless-render" if args.headless_render else "--no-headless-render",
    ]
    print("[Hot-Reload] Supervisor active (watching calib_dashboard/*.py, pi_bridge.py, safety_guardian.py, qmini_controller/*.py)")
    stop_supervisor = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_supervisor
        stop_supervisor = True

    signal.signal(signal.SIGTERM, _on_sigterm)

    proc: Optional[subprocess.Popen[bytes]] = None
    last_mtimes = _snapshot_watched_mtimes()
    try:
        while not stop_supervisor:
            proc = subprocess.Popen(child_cmd, cwd=PROJECT_ROOT)
            while not stop_supervisor:
                if proc.poll() is not None:
                    if stop_supervisor:
                        break
                    time.sleep(0.5)
                    break
                time.sleep(0.8)
                cur_mtimes = _snapshot_watched_mtimes()
                changed = [
                    os.path.basename(p)
                    for p, m in cur_mtimes.items()
                    if last_mtimes.get(p) != m
                ]
                if changed:
                    print(f"[Hot-Reload] Detected change in {', '.join(changed)}, restarting server...")
                    last_mtimes = cur_mtimes
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    break
    except KeyboardInterrupt:
        print("\n[Hot-Reload] Supervisor shutting down...")
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.reload:
        _run_reload_supervisor(args)
        return

    httpd, ctx = create_server(
        host=args.host,
        port=args.port,
        config_path=args.config,
        headless_render=args.headless_render,
    )

    def _graceful_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _graceful_sigterm)
    print(f"[Qmini Calib Dashboard] Serving at http://localhost:{args.port} (headless_render={ctx.sim.render_available})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Qmini Calib Dashboard] Shutting down...")
    finally:
        ctx.stop_deploy()
        httpd.server_close()
        ctx.real.close()
        ctx.sim.close()


if __name__ == "__main__":
    main()
