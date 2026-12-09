#!/usr/bin/env python3
"""
run_qmini_real.py - Real Hardware Deployment Entrypoint for Unitree Qmini
=========================================================================

Runs the classical bipedal controller (qmini_controller) on the physical
Unitree Qmini robot via pi_bridge.py using calibrated parameters from
calibration_config.json.

Triple Safety Protections:
  1. Pre-start IMU Calibration Gate: rejects MODE_FOC if calibrated |roll| or |pitch| > 15 deg.
  2. 1.5s Soft-Start Ramp: smoothly interpolates from power-on joint angles to q_des.
  3. Runtime Tilt (> 25 deg), Motor Error (err != 0), & Ctrl+C Watchdog -> MODE_BRAKE.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from calib_dashboard.calibration_manager import (
    CalibrationManager,
    DEFAULT_CONFIG_PATH,
    JointCalibration,
)
from pi_bridge import (
    GEAR_RATIO,
    HEAD_MOTOR_ID,
    HEAD_MOTOR_PORT,
    MODE_BRAKE,
    MODE_FOC,
    MotorBusMapping,
    QminiRobotBridge,
)
from qmini_controller import QminiClassicalController
from gamepad_controller import XboxGamepadController
from safety_guardian import ActionSafetyGuardian
from calib_dashboard.flight_logger import BlackboxFlightLogger

IMU_GATE_DEG = 15.0
IMU_FAULT_DEG = 25.0
SOFT_START_SEC = 1.5
MAX_REAL_HEIGHT_RATE = 0.070
REAL_HEIGHT_TAU = 0.18
REAL_HEIGHT_MIN = 0.380


def accel_to_rpy(accel_g: List[float]) -> List[float]:
    """Estimate [roll, pitch, yaw] (rad) from 3-axis accelerometer (in g)."""
    ax, ay, az = float(accel_g[0]), float(accel_g[1]), float(accel_g[2])
    roll = math.atan2(ay, az) if (abs(ay) > 1e-4 or abs(az) > 1e-4) else 0.0
    pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
    return [roll, pitch, 0.0]


def build_bridge_config(calib: CalibrationManager) -> Dict[str, MotorBusMapping]:
    """Build pi_bridge MotorBusMapping dict from CalibrationManager (10 leg joints)."""
    cfg: Dict[str, MotorBusMapping] = {}
    for j in calib.joints:
        if j.name == "head_yaw":
            continue
        cfg[j.canonical_name] = MotorBusMapping(
            port=j.port,
            motor_id=j.motor_id,
            sign=float(j.sign),
            zero_motor_rad=float(j.zero_offset),
        )
    return cfg


def read_calibrated_state(
    bridge: QminiRobotBridge,
    calib: CalibrationManager,
    foc_targets: Optional[Dict[str, Tuple[float, float, float]]] = None,
    mock: bool = False,
    yaw_state: Optional[Dict[str, Any]] = None,
    state_out: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[float], List[float], List[int]]:
    """
    Poll all 11 motors + IMU and return:
      q_act (11,), dq_act (11,), cal_rpy [r,p,y], gyro [wx,wy,wz], errors (11,)
    """
    state = bridge.get_full_robot_state(foc_targets=foc_targets)
    if state_out is not None:
        state_out["battery"] = state.get("battery", {})
    joints_data = state["joints"]
    by_name = joints_data["by_name"]

    q_act = np.zeros(11, dtype=np.float64)
    dq_act = np.zeros(11, dtype=np.float64)
    errors: List[int] = []

    raw_motors: Dict[str, float] = {}
    for idx, j in enumerate(calib.joints):
        if j.name == "head_yaw":
            raw_motor = float(joints_data["head"]["position"])
            q_act[idx] = j.motor_to_joint(raw_motor)
            dq_act[idx] = 0.0
            errors.append(int(joints_data["head"].get("error", 0)))
            raw_motors[j.name] = raw_motor
        else:
            info = by_name[j.canonical_name]
            q_act[idx] = float(info["position"])
            dq_act[idx] = float(info["velocity"])
            errors.append(int(info.get("error", 0)))
            raw_motors[j.name] = j.joint_to_motor(q_act[idx])
    if state_out is not None:
        state_out["raw_motors"] = raw_motors

    imu = state["imu"]
    accel_g = imu.get("accel_g", [0.0, 0.0, 1.0])
    # In mock mode, simulate Qmini's upside-down mounted GY-91 when offsets are uncalibrated (0,0) or ~pi-calibrated
    if mock and (
        (abs(calib.imu.roll_offset) < 1e-6 and abs(calib.imu.pitch_offset) < 1e-6)
        or abs(calib.imu.roll_offset) > 1.5
    ):
        raw_rpy = [3.11, 0.04, 0.0]
    else:
        raw_rpy = accel_to_rpy(accel_g)

    raw_gyro = [float(x) for x in imu.get("gyro_rad_s", [0.0, 0.0, 0.0])]
    if yaw_state is not None:
        now = time.perf_counter()
        last_t = yaw_state.get("last_t")
        dt = min(0.2, max(0.0, now - last_t)) if last_t is not None else 0.0
        yaw_state["last_t"] = now
        wz = raw_gyro[2] - calib.imu.gyro_z_bias
        if abs(wz) < 0.025:
            wz = 0.0
        yaw_state["yaw"] = calib.imu._wrap_pi(yaw_state.get("yaw", 0.0) + wz * dt)
        raw_rpy[2] = yaw_state["yaw"]

    cal_rpy = calib.imu.apply(raw_rpy)
    # When IMU is mounted upside-down (az < 0), d(atan2(-ax, sqrt(ay^2+az^2)))/dt = -gy;
    # negate raw_gyro[1] so cal_gy matches d(cal_pitch)/dt in sign for complementary filter & kd_pitch.
    if len(accel_g) >= 3 and float(accel_g[2]) < 0.0:
        raw_gyro[1] = -raw_gyro[1]
    gyro = calib.imu.apply_gyro(raw_gyro)
    return q_act, dq_act, cal_rpy, gyro, errors


def check_imu_gate(cal_rpy: List[float], limit_deg: float = IMU_GATE_DEG) -> Tuple[bool, float, float]:
    """Check whether calibrated roll/pitch are within safe startup threshold."""
    roll_deg = math.degrees(cal_rpy[0])
    pitch_deg = math.degrees(cal_rpy[1])
    ok = (abs(roll_deg) <= limit_deg) and (abs(pitch_deg) <= limit_deg)
    return ok, roll_deg, pitch_deg


def main() -> int:
    parser = argparse.ArgumentParser(description="Qmini Real Robot Classical Control Deployment")
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "calibration_config.json"), help="Path to calibration_config.json")
    parser.add_argument("--mode", choices=["stand", "squat"], default="stand", help="Control mode (default: stand)")
    parser.add_argument("--hz", type=float, default=100.0, help="Control loop rate in Hz (default: 100)")
    parser.add_argument("--kp", type=float, default=2.5, help="Rotor-domain Kp gain (default: 2.5)")
    parser.add_argument("--kd", type=float, default=0.11, help="Rotor-domain Kd gain (default: 0.11)")
    parser.add_argument("--duration", type=float, default=None, help="Run duration in seconds (default: unlimited for --gamepad, 10s otherwise; 0 = unlimited)")
    parser.add_argument("--mock", action="store_true", help="Run in offline mock hardware mode")
    parser.add_argument("--dry-run", action="store_true", help="Read sensors for 1s and check safety without sending FOC")
    parser.add_argument("--gamepad", action="store_true", help="Enable Xbox Series X Controller teleop")
    parser.add_argument("--balance-scale", type=float, default=1.0, help="IMU balance feedback scale (default: 1.0; 0.0=pure joint PD stand)")
    parser.add_argument("--com-pitch-trim", type=float, default=0.04, help="Forward CoM pitch trim (rad, default: 0.04 for rear 6S battery)")
    parser.add_argument("--no-balance", action="store_true", help="Disable IMU balance feedback (equivalent to --balance-scale 0.0)")
    parser.add_argument("--allow-walk", dest="allow_walk", action="store_true", default=True, help="Allow stick walk/turn commands (default: enabled)")
    parser.add_argument("--no-walk", dest="allow_walk", action="store_false", help="Lock stick walk/turn commands (stand/squat debugging only)")
    parser.add_argument("--inject-jump", type=float, default=0.0, help="Inject synthetic step jump (rad) after 0.3s to test ActionSafetyGuardian")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"[错误] 未找到标定文件: {args.config}")
        return 1

    calib = CalibrationManager(config_path=args.config)
    bridge_cfg = build_bridge_config(calib)
    bridge = QminiRobotBridge(config=bridge_cfg, mock=args.mock)
    gamepad: Optional[XboxGamepadController] = XboxGamepadController(mock=args.mock) if args.gamepad else None
    logger: Optional[BlackboxFlightLogger] = None

    dt = 1.0 / max(10.0, float(args.hz))
    target_height = 0.454 if args.mode == "stand" else 0.400
    bal_scale = 0.0 if args.no_balance else max(0.0, min(1.0, float(args.balance_scale)))
    controller = QminiClassicalController(dt=dt)
    controller.balance_controller.kp_roll = 0.50 * bal_scale
    controller.balance_controller.kd_roll = 0.070 * bal_scale
    controller.balance_controller.kp_pitch = 0.35 * bal_scale
    controller.balance_controller.kd_pitch = 0.050 * bal_scale
    controller.balance_controller.kp_yaw = 0.0
    controller.balance_controller.kd_yaw = 0.0
    # Real-hardware battery-loaded low-sway high-damping gait parameters
    controller.gait_generator.step_period = 0.36
    controller.gait_generator.cycle_period = 0.72
    controller.gait_generator.step_height = 0.032
    controller.gait_generator.dsp_ratio = 0.22
    controller.gait_generator.ssp_ratio = 0.78
    controller.gait_generator.sway_amplitude = 0.038
    controller.set_command(vx=0.0, vy=0.0, vyaw=0.0, height=target_height, mode=args.mode)

    duration = (0.0 if args.gamepad else 10.0) if args.duration is None else float(args.duration)

    print("=" * 68)
    print(f"  Qmini 实机经典控制部署 | mode={args.mode} | hz={args.hz:.0f} | kp={args.kp} | kd={args.kd} | mock={args.mock}")
    print(f"  标定文件: {args.config}")
    if args.gamepad:
        if duration <= 0.0:
            print("  手柄持续遥控模式已启动（无时长限制，按手柄 [B] 键或 Ctrl+C 安全停机）")
        if args.allow_walk and bal_scale > 0.0:
            print(f"  步行与转向已解锁 (balance_scale={bal_scale:.2f}, 守护卫士实时激活, 按手柄 [B] 键随时急停)")
        else:
            print("  [安全锁] 当前为站立/深蹲调试模式（防误触已锁定行走），去掉 --no-walk 并确保 balance_scale > 0 即可解锁")
    print("=" * 68)

    try:
        yaw_state: Dict[str, Any] = {"yaw": 0.0, "last_t": None}
        init_meta: Dict[str, Any] = {}
        # 1. Read initial state in MODE_BRAKE
        q_init, dq_init, cal_rpy, gyro, errors = read_calibrated_state(
            bridge, calib, mock=args.mock, yaw_state=yaw_state, state_out=init_meta
        )
        unwrap_notes = calib.auto_unwrap_leg_joints(init_meta.get("raw_motors", {}))
        if unwrap_notes:
            print("[开机整圈对齐] 自动消除单圈编码器 2π 跨圈偏差:")
            for note in unwrap_notes:
                print(f"    {note}")
            for idx, j in enumerate(calib.joints):
                if j.name != "head_yaw" and j.canonical_name in bridge.config:
                    bridge.config[j.canonical_name].zero_motor_rad = float(j.zero_offset)
                if j.name in init_meta.get("raw_motors", {}):
                    q_init[idx] = j.motor_to_joint(init_meta["raw_motors"][j.name])
        rl_ankle_idx = next((i for i, j in enumerate(calib.joints) if j.name == "RL_ankle"), None)
        if rl_ankle_idx is not None:
            print(f"[初始关节] RL_ankle cal_q={q_init[rl_ankle_idx]:+.4f} rad ({math.degrees(q_init[rl_ankle_idx]):+.2f}°)")
        if any(e != 0 for e in errors):
            print(f"[安全门禁拦截] 检测到电机错误码非零: {errors}，拒绝进入 FOC 闭环！")
            return 2

        imu_ok, roll_deg, pitch_deg = check_imu_gate(cal_rpy, limit_deg=IMU_GATE_DEG)
        print(f"[初始状态] 校准后 IMU: Roll={roll_deg:+.2f}°, Pitch={pitch_deg:+.2f}° | 门禁阈值: ±{IMU_GATE_DEG:.0f}°")

        if args.dry_run:
            print("[Dry-Run] 只读传感器巡检 1.0s（不下发 FOC 力矩）...")
            if gamepad is not None:
                gp0 = gamepad.update(dt=0.2)
                print(f"[手柄状态] connected={gp0.connected} | device={gp0.device_name or 'N/A'}")
            t_end = time.perf_counter() + 1.0
            while time.perf_counter() < t_end:
                q_cur, _, rpy_cur, _, errs_cur = read_calibrated_state(bridge, calib, mock=args.mock)
                gp_info = ""
                if gamepad is not None:
                    gp = gamepad.update(dt=0.2)
                    gp_info = f" | gp=(vx={gp.vx:+.2f}, vyaw={gp.vyaw:+.2f}, H={gp.height:.3f}, conn={gp.connected})"
                print(
                    f"  IMU=[{math.degrees(rpy_cur[0]):+6.2f}°, {math.degrees(rpy_cur[1]):+6.2f}°] "
                    f"q[0..4]={np.round(q_cur[:5], 3).tolist()} errs={errs_cur}{gp_info}"
                )
                time.sleep(0.2)
            print("[Dry-Run] 完成，安全退出。")
            return 0 if imu_ok else 2

        if not imu_ok:
            print(
                f"[安全门禁拦截] 校准后 IMU 倾角过大 (Roll={roll_deg:+.2f}°, Pitch={pitch_deg:+.2f}°, 超过 ±{IMU_GATE_DEG:.0f}°)。\n"
                "  可能原因: calibration_config.json 中的 IMU 偏置尚未归零（如仍为 0.0 时倒装 IMU 显示约 178°）。\n"
                "  已拒绝进入 MODE_FOC！请先在标定面板完成【IMU 一键归零】并保存后再启动。"
            )
            return 2

        # 2. Closed-loop control with 1.5s soft-start ramp & S-curve height planner
        print(f"[启动闭环] IMU 门禁通过！开始 {SOFT_START_SEC:.1f}s 软启斜坡至 {args.mode} 姿态...")
        roll_f = float(cal_rpy[0])
        pitch_f = float(cal_rpy[1])
        gyro_f = np.zeros(3, dtype=np.float64)
        h_rate = 0.454
        cur_h = 0.454
        t_start = time.perf_counter()
        step = 0
        foc_targets: Optional[Dict[str, Tuple[float, float, float, float]]] = None
        q_cur = q_init.copy()
        dq_cur = dq_init.copy()
        prev_q_cmd = q_init.copy()
        dq_ff = np.zeros(11, dtype=np.float64)
        last_loop_t = t_start

        guardian = ActionSafetyGuardian(joint_names=[j.name for j in calib.joints])
        sensor_meta: Dict[str, Any] = {}
        walk_locked_warned = False
        pitch_int = 0.0
        com_pitch_trim = float(args.com_pitch_trim)
        prev_cmd_mode = args.mode
        mode_blend_t = -1.0
        mode_blend_start_q = q_init.copy()
        cur_vx = 0.0
        cur_vyaw = 0.0
        ctrl_t = 0.0
        joint_names = [j.name for j in calib.joints]
        logger = BlackboxFlightLogger()
        while True:
            t_loop = time.perf_counter()
            elapsed = t_loop - t_start
            if duration > 0 and elapsed >= duration:
                print(f"[完成] 已达到设定运行时长 {duration:.1f}s，准备安全停机。")
                break

            q_cur, dq_cur, cal_rpy, gyro, errors = read_calibrated_state(
                bridge, calib, foc_targets=foc_targets, mock=args.mock, yaw_state=yaw_state, state_out=sensor_meta
            )

            # Complementary filter + gyro LPF (alpha=0.45) to minimize phase lag while rejecting jitter
            gyro_f = 0.55 * gyro_f + 0.45 * np.array(gyro, dtype=np.float64)
            roll_f = 0.94 * (roll_f + float(gyro_f[0]) * dt) + 0.06 * float(cal_rpy[0])
            pitch_f = 0.94 * (pitch_f + float(gyro_f[1]) * dt) + 0.06 * float(cal_rpy[1])
            filtered_rpy = [roll_f, pitch_f, float(cal_rpy[2])]

            _, r_deg, p_deg = check_imu_gate(filtered_rpy, limit_deg=IMU_FAULT_DEG)
            tilt_deg = max(abs(r_deg), abs(p_deg))

            # Gentle 5.0s period squat (0.454 <-> 0.385m) + 0.10 m/s rate limit + tau=0.14s LPF
            cmd_vx, cmd_vyaw, cmd_mode = 0.0, 0.0, "stand"
            if gamepad is not None:
                gp_cmd = gamepad.update(dt=dt)
                if gp_cmd.estop:
                    print("[手柄急停] 检测到 B 键按下，立即执行 MODE_BRAKE 阻尼停机！")
                    return 0
                if gp_cmd.stand_reset and guardian.hold_alert_active:
                    guardian.clear_hold_alert()
                    print("[守护解除] 收到手柄 A 键指令，已清除算法跳变警报并恢复正常站立控制。")
                h_des = gp_cmd.height
                if args.allow_walk and bal_scale > 0.0:
                    cmd_vx = gp_cmd.vx
                    cmd_vyaw = gp_cmd.vyaw
                    cmd_mode = gp_cmd.mode
                elif abs(gp_cmd.vx) > 1e-4 or abs(gp_cmd.vyaw) > 1e-4:
                    if not walk_locked_warned:
                        print("[安全锁] 当前为站立/深蹲调试模式（防误触已锁定行走），已触发摇头物理提醒！确认装电池并开启平衡后再加 --allow-walk --balance-scale 0.25")
                        base_head = float(q_init[guardian.head_yaw_index]) if guardian.head_yaw_index is not None else 0.0
                        guardian.trigger_soft_head_shake(base_head_q=base_head)
                        walk_locked_warned = True
            elif args.mode == "squat":
                h_des = 0.417 + 0.037 * math.cos(2.0 * math.pi * elapsed / 5.0)
            else:
                h_des = 0.454
            h_des = max(REAL_HEIGHT_MIN, min(0.454, float(h_des)))
            dh = h_des - h_rate
            max_dh = MAX_REAL_HEIGHT_RATE * dt
            h_rate = h_des if abs(dh) <= max_dh else h_rate + (max_dh if dh > 0 else -max_dh)
            cur_h += (dt / (REAL_HEIGHT_TAU + dt)) * (h_rate - cur_h)
            if cmd_mode != prev_cmd_mode:
                mode_blend_t = elapsed
                mode_blend_start_q = prev_q_cmd.copy()
                prev_cmd_mode = cmd_mode
            step_dt = max(0.002, t_loop - last_loop_t) if step > 0 else dt
            max_dvx = 0.25 * step_dt
            max_dvyaw = 0.80 * step_dt
            cur_vx = cmd_vx if abs(cmd_vx - cur_vx) <= max_dvx else cur_vx + (max_dvx if cmd_vx > cur_vx else -max_dvx)
            cur_vyaw = cmd_vyaw if abs(cmd_vyaw - cur_vyaw) <= max_dvyaw else cur_vyaw + (max_dvyaw if cmd_vyaw > cur_vyaw else -max_dvyaw)
            controller.set_command(vx=cur_vx, vy=0.0, vyaw=cur_vyaw, height=cur_h, mode=cmd_mode)

            ctrl_t += min(step_dt, 0.025)
            pitch_int = 0.0
            effective_pitch = pitch_f - com_pitch_trim + pitch_int

            _, debug_info = controller.update(
                t=ctrl_t,
                base_pos=np.array([0.0, 0.0, cur_h]),
                base_euler=np.array([roll_f, effective_pitch, 0.0]),
                base_lin_vel=np.zeros(3),
                base_ang_vel=gyro_f,
                q_act=q_cur,
                dq_act=dq_cur,
                contacts=(True, True),
            )
            q_des_ctrl = debug_info["q_des"]
            if mode_blend_t >= 0.0 and (elapsed - mode_blend_t) < 0.50:
                beta = max(0.0, min(1.0, (elapsed - mode_blend_t) / 0.50))
                q_des_ctrl = (1.0 - beta) * mode_blend_start_q + beta * q_des_ctrl

            # 1.5s soft-start ramp from q_init -> q_des_ctrl
            alpha = min(1.0, elapsed / SOFT_START_SEC)
            q_cmd = (1.0 - alpha) * q_init + alpha * q_des_ctrl
            if np.all(np.isfinite(q_cmd)):
                q_cmd = prev_q_cmd + np.clip(q_cmd - prev_q_cmd, -0.22, 0.22)
            q_cmd = guardian.apply_head_shake_if_active(q_cmd)

            if args.inject_jump != 0.0 and elapsed >= 0.30:
                q_cmd = np.array(q_cmd, dtype=np.float64, copy=True)
                q_cmd[3] = prev_q_cmd[3] + float(args.inject_jump)

            if guardian.hold_alert_active:
                q_cmd = guardian.get_hold_stand_command()
                guard_res = guardian.validate_and_guard(
                    q_des=q_cmd,
                    q_act=q_cur,
                    prev_q_cmd=prev_q_cmd,
                    alpha=alpha,
                    tilt_deg=tilt_deg,
                    motor_errors=errors,
                    battery=sensor_meta.get("battery"),
                )
                if not guard_res.safe and guard_res.action == "HARD_BRAKE":
                    logger.log_frame(
                        t=elapsed, mode=cmd_mode, cmd_vx=cmd_vx, cmd_vyaw=cmd_vyaw,
                        cur_vx=cur_vx, cur_vyaw=cur_vyaw, cur_h=cur_h,
                        roll_deg=r_deg, pitch_deg=p_deg, loop_hz=(1.0 / max(1e-4, step_dt)),
                        step_dt=step_dt, alpha=alpha, q_cmd=q_cmd, q_act=q_cur, dq_act=dq_cur,
                        joint_names=joint_names, guardian_action="HARD_BRAKE",
                        battery=sensor_meta.get("battery"),
                    )
                    guardian.trigger_hard_fault_alert(guard_res.reason, bridge=bridge)
                    return 3
                dq_ff = np.zeros(11, dtype=np.float64)
            else:
                # Hard pre-actuation safety guardian check BEFORE building FOC commands
                guard_res = guardian.validate_and_guard(
                    q_des=q_cmd,
                    q_act=q_cur,
                    prev_q_cmd=prev_q_cmd,
                    alpha=alpha,
                    tilt_deg=tilt_deg,
                    motor_errors=errors,
                    battery=sensor_meta.get("battery"),
                )
                if not guard_res.safe:
                    if guard_res.action == "HARD_BRAKE":
                        logger.log_frame(
                            t=elapsed, mode=cmd_mode, cmd_vx=cmd_vx, cmd_vyaw=cmd_vyaw,
                            cur_vx=cur_vx, cur_vyaw=cur_vyaw, cur_h=cur_h,
                            roll_deg=r_deg, pitch_deg=p_deg, loop_hz=(1.0 / max(1e-4, step_dt)),
                            step_dt=step_dt, alpha=alpha, q_cmd=q_cmd, q_act=q_cur, dq_act=dq_cur,
                            joint_names=joint_names, guardian_action="HARD_BRAKE",
                            battery=sensor_meta.get("battery"),
                        )
                        guardian.trigger_hard_fault_alert(guard_res.reason, bridge=bridge)
                        return 3
                    guardian.trigger_hold_stand_alert(guard_res.reason)
                    q_cmd = guardian.get_hold_stand_command()
                    dq_ff = np.zeros(11, dtype=np.float64)
                else:
                    # Smooth velocity feedforward with deadzone (0.08 rad/s) so static stand has spd_des == 0.0
                    if cmd_mode == "stand" and abs(h_des - cur_h) < 0.002 and alpha >= 1.0:
                        dq_ff = np.zeros(11, dtype=np.float64)
                    else:
                        raw_dq_ff = np.clip((q_cmd - prev_q_cmd) / step_dt, -3.0, 3.0)
                        dq_ff = 0.85 * dq_ff + 0.15 * raw_dq_ff
                        dq_ff = np.where(np.abs(dq_ff) < 0.08, 0.0, dq_ff)
            last_loop_t = t_loop
            prev_q_cmd = q_cmd.copy()

            # Build rotor-domain FOC targets with velocity feedforward for next cycle
            eff_kd = max(float(args.kd), 0.16) if guardian.hold_alert_active else float(args.kd)
            next_foc: Dict[str, Tuple[float, float, float, float]] = {}
            for idx, j in enumerate(calib.joints):
                motor_q = j.joint_to_motor(float(q_cmd[idx]))
                motor_dq = float(j.sign) * float(dq_ff[idx]) * GEAR_RATIO
                next_foc[j.canonical_name] = (motor_q, float(args.kp), eff_kd, motor_dq)
            foc_targets = next_foc
            logger.log_frame(
                t=elapsed, mode=cmd_mode, cmd_vx=cmd_vx, cmd_vyaw=cmd_vyaw,
                cur_vx=cur_vx, cur_vyaw=cur_vyaw, cur_h=cur_h,
                roll_deg=r_deg, pitch_deg=p_deg, loop_hz=(1.0 / max(1e-4, step_dt)),
                step_dt=step_dt, alpha=alpha, q_cmd=q_cmd, q_act=q_cur, dq_act=dq_cur,
                joint_names=joint_names,
                guardian_action=("HOLD_STAND_ALERT" if guardian.hold_alert_active else "ALLOW"),
                battery=sensor_meta.get("battery"),
            )
            if guardian.hold_alert_active:
                logger.flush()

            if step % max(1, int(args.hz // 2)) == 0:
                avg_hz = (step + 1) / max(1e-3, elapsed) if elapsed > 0.05 else args.hz
                print(
                    f"  t={elapsed:5.2f}s | {avg_hz:5.1f}Hz | alpha={alpha:4.2f} | H={cur_h:.3f} | "
                    f"IMU=[{r_deg:+5.2f}°, {p_deg:+5.2f}°] | q_cmd[LL_knee]={q_cmd[3]:+6.3f}"
                )

            step += 1
            spent = time.perf_counter() - t_loop
            if spent < dt:
                time.sleep(dt - spent)

        return 0

    except KeyboardInterrupt:
        print("\n[Ctrl+C] 收到中断信号，立即执行 MODE_BRAKE 阻尼停机...")
        return 0
    finally:
        if logger is not None:
            log_path = logger.close()
            print(f"[黑匣子日志] 已保存至: {log_path}")
        if gamepad is not None:
            gamepad.close()
        try:
            bridge.emergency_stop()
        except Exception:
            pass
        bridge.close()
        print("[安全停机] 全部电机已切回 MODE_BRAKE 并关闭串口。")


if __name__ == "__main__":
    sys.exit(main())
