#!/usr/bin/env python3
"""
pi_stream_worker.py - On-Pi 60Hz Closed-Loop & Telemetry Streaming Worker
=========================================================================

Runs directly on the Raspberry Pi over persistent SSH stdin/stdout so the
60Hz QminiClassicalController + ActionSafetyGuardian loop has ZERO Wi-Fi/SSH
jitter or round-trip phase lag. Mac only sends high-level deploy commands
and records returned `deploy_telemetry` into BlackboxFlightLogger.
"""

from __future__ import annotations

import json
import math
import os
import select
import sys
import time
from typing import Any, Dict, Optional

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from calib_dashboard.calibration_manager import CalibrationManager, DEFAULT_CONFIG_PATH
from pi_bridge import GEAR_RATIO, QminiRobotBridge
from qmini_controller import QminiClassicalController
from run_qmini_real import build_bridge_config
from safety_guardian import ActionSafetyGuardian

SOFT_START_SEC = 1.5
MAX_ROTOR_VEL = 1.5 * GEAR_RATIO
MAX_ROTOR_LEAD = 2.5


def _accel_to_rpy(accel_g: Any) -> list[float]:
    ax, ay, az = float(accel_g[0]), float(accel_g[1]), float(accel_g[2])
    roll = math.atan2(ay, az) if (abs(ay) > 1e-4 or abs(az) > 1e-4) else 0.0
    pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
    return [roll, pitch, 0.0]


def main(mock: Optional[bool] = None) -> None:
    use_mock = bool(int(os.environ.get("QMINI_WORKER_MOCK", "0"))) if mock is None else bool(mock)
    config_path = os.path.join(PROJECT_ROOT, "calibration_config.json")
    calib = CalibrationManager(config_path=config_path)
    b = QminiRobotBridge(config=build_bridge_config(calib), mock=use_mock)
    joint_names = [j.name for j in calib.joints]

    foc: Dict[str, Any] = {}
    ramp_q: Dict[str, float] = {}
    last_raw: Dict[str, float] = {}
    direct_mode = False

    # On-Pi 60Hz closed-loop deploy state
    deploy_active = False
    ctrl: Optional[QminiClassicalController] = None
    guardian: Optional[ActionSafetyGuardian] = None
    d_mode = "stand"
    d_vx = 0.0
    d_vyaw = 0.0
    d_height = 0.454
    d_kp = 2.5
    d_kd = 0.11
    d_com_trim = 0.04
    cur_vx = 0.0
    cur_vyaw = 0.0
    h_rate = 0.454
    cur_h = 0.454
    roll_f = 0.0
    pitch_f = 0.0
    gyro_f = np.zeros(3, dtype=np.float64)
    q_init = np.zeros(11, dtype=np.float64)
    prev_q_cmd = np.zeros(11, dtype=np.float64)
    dq_ff = np.zeros(11, dtype=np.float64)
    prev_mode = "stand"
    mode_blend_t = -1.0
    mode_blend_start_q = np.zeros(11, dtype=np.float64)
    d_start_t = time.perf_counter()
    ctrl_t = 0.0
    next_foc: Optional[Dict[str, Any]] = None

    last_t = time.perf_counter()

    try:
        while True:
            while select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise EOFError()
                msg = json.loads(line)
                if msg.get("estop"):
                    foc = {}
                    ramp_q = {}
                    direct_mode = False
                    deploy_active = False
                    next_foc = None
                    b.emergency_stop()
                elif msg.get("deploy_stop"):
                    deploy_active = False
                    next_foc = None
                    foc = {}
                    ramp_q = {}
                    b.emergency_stop()
                elif "deploy_start" in msg:
                    try:
                        cfg = msg["deploy_start"] or {}
                        calib.load()
                        b.config = build_bridge_config(calib)
                        s0 = b.get_full_robot_state(foc_targets=None)
                        by0 = s0["joints"]["by_name"]
                        raw0 = {"head_yaw": float(s0["joints"]["head"]["position"])}
                        for j in calib.joints:
                            if j.name != "head_yaw":
                                c = b.config[j.canonical_name]
                                raw0[j.name] = float(c.sign) * float(by0[j.canonical_name]["position"]) * GEAR_RATIO + float(c.zero_motor_rad)
                        calib.auto_unwrap_leg_joints(raw0)
                        for j in calib.joints:
                            if j.name != "head_yaw" and j.canonical_name in b.config:
                                b.config[j.canonical_name].zero_motor_rad = float(j.zero_offset)
                        q_init = np.array([j.motor_to_joint(raw0[j.name]) for j in calib.joints], dtype=np.float64)
                        q_act0 = np.zeros(11, dtype=np.float64)
                        for idx, j in enumerate(calib.joints):
                            if j.name == "head_yaw":
                                q_act0[idx] = j.motor_to_joint(raw0["head_yaw"])
                            else:
                                c = b.config[j.canonical_name]
                                q_act0[idx] = float(c.sign) * (raw0[j.name] - float(c.zero_motor_rad)) / GEAR_RATIO
                        init_diff = float(np.max(np.abs(q_init - q_act0)))
                        if init_diff > 0.05:
                            raise RuntimeError(f"Initial q_init vs q_act0 mismatch ({init_diff:.4f} rad > 0.05 rad); refusing FOC!")
                        prev_q_cmd = q_init.copy()
                        mode_blend_start_q = q_init.copy()
                        dq_ff = np.zeros(11, dtype=np.float64)

                        acc0 = s0["imu"].get("accel_g", [0.0, 0.0, 1.0])
                        cal_rpy0 = calib.imu.apply(_accel_to_rpy(acc0))
                        roll_f = float(cal_rpy0[0])
                        pitch_f = float(cal_rpy0[1])
                        gyro_f = np.zeros(3, dtype=np.float64)

                        d_mode = str(cfg.get("mode", "stand")).lower()
                        d_vx = float(cfg.get("vx", 0.0))
                        d_vyaw = float(cfg.get("vyaw", 0.0))
                        d_height = max(0.380, min(0.454, float(cfg.get("height", 0.454))))
                        d_kp = float(cfg.get("kp", 2.5))
                        d_kd = float(cfg.get("kd", 0.11))
                        d_com_trim = float(cfg.get("com_pitch_trim", 0.04))
                        bal_scale = max(0.0, min(1.0, float(cfg.get("balance_scale", 1.0))))

                        ctrl = QminiClassicalController(dt=0.017)
                        ctrl.balance_controller.kp_roll = 0.40 * bal_scale
                        ctrl.balance_controller.kd_roll = 0.050 * bal_scale
                        ctrl.balance_controller.kp_pitch = 0.35 * bal_scale
                        ctrl.balance_controller.kd_pitch = 0.050 * bal_scale
                        ctrl.balance_controller.kp_yaw = 0.0
                        ctrl.balance_controller.kd_yaw = 0.0
                        ctrl.gait_generator.step_period = 0.40
                        ctrl.gait_generator.cycle_period = 0.80
                        ctrl.gait_generator.step_height = 0.035
                        ctrl.gait_generator.dsp_ratio = 0.28
                        ctrl.gait_generator.ssp_ratio = 0.72
                        ctrl.gait_generator.sway_amplitude = 0.040

                        guardian = ActionSafetyGuardian(joint_names=joint_names)
                        cur_vx = 0.0
                        cur_vyaw = 0.0
                        h_rate = 0.454
                        cur_h = 0.454
                        prev_mode = d_mode
                        mode_blend_t = -1.0
                        d_start_t = time.perf_counter()
                        ctrl_t = 0.0
                        next_foc = None
                        deploy_active = True
                    except Exception as exc:
                        deploy_active = False
                        next_foc = None
                        b.emergency_stop()
                        print(json.dumps({"error": f"deploy_start failed: {exc}"}), flush=True)
                elif "deploy_cmd" in msg:
                    cmd_p = msg["deploy_cmd"] or {}
                    if cmd_p.get("mode") is not None:
                        d_mode = str(cmd_p["mode"]).lower()
                    if cmd_p.get("vx") is not None:
                        d_vx = float(cmd_p["vx"])
                    if cmd_p.get("vyaw") is not None:
                        d_vyaw = float(cmd_p["vyaw"])
                    if cmd_p.get("height") is not None:
                        d_height = max(0.380, min(0.454, float(cmd_p["height"])))
                elif "foc" in msg:
                    foc = msg["foc"]
                    direct_mode = bool(msg.get("direct", False))

            now = time.perf_counter()
            dt = min(0.10, max(0.005, now - last_t))
            last_t = now

            if deploy_active and ctrl is not None and guardian is not None:
                s = b.get_full_robot_state(foc_targets=next_foc)
                by_name = s["joints"]["by_name"]
                raw_motors = {"head_yaw": float(s["joints"]["head"]["position"])}
                q_act = np.zeros(11, dtype=np.float64)
                dq_act = np.zeros(11, dtype=np.float64)
                errs = []
                for idx, j in enumerate(calib.joints):
                    if j.name == "head_yaw":
                        rm = float(s["joints"]["head"]["position"])
                        q_act[idx] = j.motor_to_joint(rm)
                        dq_act[idx] = 0.0
                        errs.append(int(s["joints"]["head"].get("error", 0)))
                    else:
                        info = by_name[j.canonical_name]
                        q_act[idx] = float(info["position"])
                        dq_act[idx] = float(info["velocity"])
                        errs.append(int(info.get("error", 0)))
                        rm = float(j.sign) * q_act[idx] * GEAR_RATIO + float(j.zero_offset)
                    raw_motors[j.name] = rm

                acc = s["imu"].get("accel_g", [0.0, 0.0, 1.0])
                raw_g = [float(x) for x in s["imu"].get("gyro_rad_s", [0.0, 0.0, 0.0])]
                if len(acc) >= 3 and float(acc[2]) < 0.0:
                    raw_g[1] = -raw_g[1]
                cal_rpy = calib.imu.apply(_accel_to_rpy(acc))
                cal_gyro = calib.imu.apply_gyro(raw_g)
                gyro_f = 0.55 * gyro_f + 0.45 * np.array(cal_gyro, dtype=np.float64)
                roll_f = 0.94 * (roll_f + float(gyro_f[0]) * dt) + 0.06 * float(cal_rpy[0])
                pitch_f = 0.94 * (pitch_f + float(gyro_f[1]) * dt) + 0.06 * float(cal_rpy[1])

                elapsed = now - d_start_t
                h_clamped = max(0.380, min(0.454, float(d_height)))
                dh = h_clamped - h_rate
                max_dh = 0.070 * dt
                h_rate = h_clamped if abs(dh) <= max_dh else h_rate + (max_dh if dh > 0 else -max_dh)
                cur_h += (dt / (0.18 + dt)) * (h_rate - cur_h)

                is_walk_idle = (d_mode == "walk" and abs(d_vx) < 0.015 and abs(d_vyaw) < 0.03 and abs(cur_vx) < 0.015 and abs(cur_vyaw) < 0.03)
                eff_mode = "stand" if (elapsed < SOFT_START_SEC or is_walk_idle) else d_mode
                if eff_mode != prev_mode:
                    if eff_mode in ("walk", "turn") and prev_mode in ("stand", "squat"):
                        ctrl.gait_generator.cycle_time = 0.0
                    mode_blend_t = elapsed
                    mode_blend_start_q = prev_q_cmd.copy()
                    prev_mode = eff_mode
                max_dvx = 0.25 * dt
                max_dvyaw = 0.80 * dt
                tgt_vx = 0.0 if elapsed < SOFT_START_SEC else d_vx
                tgt_vyaw = 0.0 if elapsed < SOFT_START_SEC else d_vyaw
                cur_vx = tgt_vx if abs(tgt_vx - cur_vx) <= max_dvx else cur_vx + (max_dvx if tgt_vx > cur_vx else -max_dvx)
                cur_vyaw = tgt_vyaw if abs(tgt_vyaw - cur_vyaw) <= max_dvyaw else cur_vyaw + (max_dvyaw if tgt_vyaw > cur_vyaw else -max_dvyaw)
                ctrl.set_command(vx=cur_vx, vy=0.0, vyaw=cur_vyaw, height=cur_h, mode=eff_mode)

                ctrl_t += min(dt, 0.025)
                effective_pitch = pitch_f - d_com_trim
                _, dbg = ctrl.update(
                    t=ctrl_t,
                    base_pos=np.array([0.0, 0.0, cur_h]),
                    base_euler=np.array([roll_f, effective_pitch, 0.0]),
                    base_lin_vel=np.zeros(3),
                    base_ang_vel=gyro_f,
                    q_act=q_act,
                    dq_act=dq_act,
                    contacts=(True, True),
                )
                q_des_ctrl = dbg["q_des"]
                if mode_blend_t >= 0.0 and (elapsed - mode_blend_t) < 0.50:
                    beta = max(0.0, min(1.0, (elapsed - mode_blend_t) / 0.50))
                    q_des_ctrl = (1.0 - beta) * mode_blend_start_q + beta * q_des_ctrl
                alpha = min(1.0, elapsed / SOFT_START_SEC)
                q_cmd = (1.0 - alpha) * q_init + alpha * q_des_ctrl
                if np.all(np.isfinite(q_cmd)):
                    q_cmd = prev_q_cmd + np.clip(q_cmd - prev_q_cmd, -0.22, 0.22)

                roll_deg = math.degrees(roll_f)
                pitch_deg = math.degrees(pitch_f)
                tilt_deg = max(abs(roll_deg), abs(pitch_deg))
                guard_action = "ALLOW"
                guard_reason = ""

                if guardian.hold_alert_active:
                    q_cmd = guardian.get_hold_stand_command()
                    guard_res = guardian.validate_and_guard(
                        q_des=q_cmd, q_act=q_act, prev_q_cmd=prev_q_cmd, alpha=alpha,
                        tilt_deg=tilt_deg, motor_errors=errs, battery=s.get("battery"),
                    )
                    if not guard_res.safe and guard_res.action == "HARD_BRAKE":
                        guard_action = "HARD_BRAKE"
                        guard_reason = guard_res.reason
                        deploy_active = False
                        next_foc = None
                        b.emergency_stop()
                    else:
                        guard_action = "HOLD_STAND_ALERT"
                        guard_reason = guardian.hold_alert_reason
                    dq_ff = np.zeros(11, dtype=np.float64)
                else:
                    guard_res = guardian.validate_and_guard(
                        q_des=q_cmd, q_act=q_act, prev_q_cmd=prev_q_cmd, alpha=alpha,
                        tilt_deg=tilt_deg, motor_errors=errs, battery=s.get("battery"),
                    )
                    if not guard_res.safe:
                        if guard_res.action == "HARD_BRAKE":
                            guard_action = "HARD_BRAKE"
                            guard_reason = guard_res.reason
                            deploy_active = False
                            next_foc = None
                            b.emergency_stop()
                        else:
                            guard_action = "HOLD_STAND_ALERT"
                            guard_reason = guard_res.reason
                            guardian._hold_printed = True
                            q_cmd = guardian.get_hold_stand_command()
                            dq_ff = np.zeros(11, dtype=np.float64)
                    else:
                        if d_mode == "stand" and abs(h_clamped - cur_h) < 0.002 and alpha >= 1.0:
                            dq_ff = np.zeros(11, dtype=np.float64)
                        else:
                            raw_dq = np.clip((q_cmd - prev_q_cmd) / dt, -3.0, 3.0)
                            # Responsive feedforward to eliminate knee landing lag
                            dq_ff = 0.50 * dq_ff + 0.50 * raw_dq
                            dq_ff = np.where(np.abs(dq_ff) < 0.04, 0.0, dq_ff)

                prev_q_cmd = q_cmd.copy()
                if deploy_active:
                    eff_kd = max(d_kd, 0.16) if guardian.hold_alert_active else d_kd
                    nf: Dict[str, Any] = {}
                    for idx, j in enumerate(calib.joints):
                        mq = j.joint_to_motor(float(q_cmd[idx]))
                        mdq = float(j.sign) * float(dq_ff[idx]) * GEAR_RATIO
                        nf[j.canonical_name] = (mq, d_kp, eff_kd, mdq)
                    next_foc = nf

                track_errs = np.abs(q_cmd - q_act)
                max_idx = int(np.argmax(track_errs))
                s["deploy_telemetry"] = {
                    "active": deploy_active,
                    "t": round(elapsed, 4),
                    "mode": d_mode,
                    "cmd_vx": round(d_vx, 4),
                    "cmd_vyaw": round(d_vyaw, 4),
                    "cur_vx": round(cur_vx, 4),
                    "cur_vyaw": round(cur_vyaw, 4),
                    "cur_h": round(cur_h, 4),
                    "roll_deg": round(roll_deg, 3),
                    "pitch_deg": round(pitch_deg, 3),
                    "loop_hz": round(1.0 / max(1e-4, dt), 2),
                    "step_dt": round(dt, 5),
                    "alpha": round(alpha, 3),
                    "max_track_err": round(float(track_errs[max_idx]), 4),
                    "max_track_joint": joint_names[max_idx],
                    "guardian_action": guard_action,
                    "guardian_reason": guard_reason,
                    "q_cmd": [round(float(x), 5) for x in q_cmd],
                    "q_act": [round(float(x), 5) for x in q_act],
                    "dq_act": [round(float(x), 4) for x in dq_act],
                }
            else:
                max_step = (6.0 * GEAR_RATIO if direct_mode else MAX_ROTOR_VEL) * dt
                ramped_foc = {}
                for k in list(ramp_q.keys()):
                    if k not in foc:
                        ramp_q.pop(k, None)
                for k, vals in foc.items():
                    tgt_q, rkp, rkd = float(vals[0]), float(vals[1]), float(vals[2])
                    tvel = float(vals[3]) if len(vals) > 3 else 0.0
                    act_q = last_raw.get(k, tgt_q)
                    cur_q = ramp_q.get(k, act_q)
                    if direct_mode:
                        nxt_q = tgt_q
                        eff_vel = tvel
                    else:
                        diff = tgt_q - cur_q
                        if abs(diff) <= max_step:
                            nxt_q = tgt_q
                        else:
                            nxt_q = cur_q + (max_step if diff > 0 else -max_step)
                        eff_vel = tvel
                    if nxt_q - act_q > MAX_ROTOR_LEAD:
                        nxt_q = act_q + MAX_ROTOR_LEAD
                    elif act_q - nxt_q > MAX_ROTOR_LEAD:
                        nxt_q = act_q - MAX_ROTOR_LEAD
                    ramp_q[k] = nxt_q
                    ramped_foc[k] = [nxt_q, rkp, rkd, eff_vel]

                s = b.get_full_robot_state(foc_targets=ramped_foc)
                by_name = s["joints"]["by_name"]
                raw_motors = {"head_yaw": s["joints"]["head"]["position"]}
                for n, c in b.config.items():
                    raw_motors[n] = (c.sign * by_name[n]["position"] * GEAR_RATIO) + c.zero_motor_rad

            last_raw = raw_motors
            s["raw_motors"] = raw_motors
            print(json.dumps(s), flush=True)
            time.sleep(0.001)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        b.emergency_stop()
        b.close()


if __name__ == "__main__":
    main()
