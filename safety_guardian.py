#!/usr/bin/env python3
"""
safety_guardian.py - Two-Tier Pre-Actuation Safety Guardian & Physical Alert System
===================================================================================

Tier 1 - Position Lock & Alert (HOLD_STAND_ALERT):
  - Triggered by command anomalies (NaN/Inf in q_des, step jump > 0.25 rad)
    or dynamic attitude/tracking limits (tilt > max_tilt_deg, track_err > max_track_err).
  - NEVER cuts leg torque! Discards bad commands, latches the robot in MODE_FOC
    (holding position with high stiffness/damping so motors firmly lock without collapsing),
    zeroes target velocities, and shakes head_yaw (±0.22 rad) as a physical warning until cleared.

Tier 2 - Hardware Emergency Cutoff (HARD_BRAKE):
  - Triggered ONLY by physical hardware/power crises where closed-loop FOC cannot continue:
    motor hardware error != 0, undervoltage_now == True, ext_5v_volt < min_ext_5v (4.75V),
    or sensor feedback q_act NaN/Inf.
  - Immediately cuts all 11 motors to MODE_BRAKE + Pi ACT LED blink + audible/terminal alarm.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

DEFAULT_JOINT_NAMES: Tuple[str, ...] = (
    "LL_hip_yaw",
    "LL_hip_roll",
    "LL_hip_pitch",
    "LL_knee",
    "LL_ankle",
    "RL_hip_yaw",
    "RL_hip_roll",
    "RL_hip_pitch",
    "RL_knee",
    "RL_ankle",
    "head_yaw",
)


@dataclass
class GuardResult:
    """Result returned by ActionSafetyGuardian.validate_and_guard()."""

    safe: bool
    action: str = "ALLOW"  # "ALLOW" | "HOLD_STAND_ALERT" | "HARD_BRAKE"
    reason: str = ""
    fault_type: str = ""
    joint_name: Optional[str] = None
    value: float = 0.0
    threshold: float = 0.0


class ActionSafetyGuardian:
    """Two-tier pre-actuation safety guardian for real-robot deployment."""

    def __init__(
        self,
        joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
        max_step_jump: float = 0.25,
        max_track_err: float = 0.72,
        max_tilt_deg: float = 25.0,
        min_ext_5v: float = 4.75,
        head_shake_amp: float = 0.18,
        head_shake_duration: float = 1.0,
        hold_shake_amp: float = 0.22,
        hold_shake_hz: float = 1.5,
    ) -> None:
        self.joint_names = list(joint_names)
        self.max_step_jump = float(max_step_jump)
        self.max_track_err = float(max_track_err)
        self.max_tilt_deg = float(max_tilt_deg)
        self.min_ext_5v = float(min_ext_5v)
        self.head_shake_amp = float(head_shake_amp)
        self.head_shake_duration = float(head_shake_duration)
        self.hold_shake_amp = float(hold_shake_amp)
        self.hold_shake_hz = float(hold_shake_hz)

        self.head_yaw_index: Optional[int] = (
            self.joint_names.index("head_yaw") if "head_yaw" in self.joint_names else None
        )
        self._shake_start_t: Optional[float] = None
        self._shake_base_q: float = 0.0

        self.hold_alert_active: bool = False
        self.hold_pose: Optional[np.ndarray] = None
        self.hold_alert_reason: str = ""
        self._hold_start_t: float = 0.0
        self._hold_printed: bool = False

    def trigger_soft_head_shake(self, base_head_q: float = 0.0, now: Optional[float] = None) -> None:
        """Start a non-blocking ±0.18 rad double head-shake on unloaded head_yaw."""
        self._shake_start_t = time.perf_counter() if now is None else float(now)
        self._shake_base_q = float(base_head_q)

    def clear_hold_alert(self) -> None:
        """Clear latched HOLD_STAND_ALERT state (e.g. on gamepad Button A reset)."""
        self.hold_alert_active = False
        self.hold_pose = None
        self.hold_alert_reason = ""
        self._hold_printed = False
        self._shake_start_t = None

    def apply_head_shake_if_active(
        self,
        q_cmd: np.ndarray,
        now: Optional[float] = None,
    ) -> np.ndarray:
        """Overlay the soft-warning head_yaw double-shake onto q_cmd if active."""
        if self._shake_start_t is None or self.head_yaw_index is None:
            return q_cmd
        t_now = time.perf_counter() if now is None else float(now)
        elapsed = t_now - self._shake_start_t
        if elapsed < 0.0 or elapsed >= self.head_shake_duration:
            self._shake_start_t = None
            return q_cmd
        phase = 2.0 * math.pi * 2.0 * (elapsed / self.head_shake_duration)
        envelope = math.sin(math.pi * (elapsed / self.head_shake_duration))
        out = np.array(q_cmd, dtype=np.float64, copy=True)
        out[self.head_yaw_index] = self._shake_base_q + self.head_shake_amp * envelope * math.sin(phase)
        return out

    def get_hold_stand_command(self, now: Optional[float] = None) -> np.ndarray:
        """Return safe standing leg pose + continuous ±0.22 rad head_yaw warning shake."""
        base = self.hold_pose if self.hold_pose is not None else np.zeros(len(self.joint_names), dtype=np.float64)
        out = np.array(base, dtype=np.float64, copy=True)
        if self.head_yaw_index is not None:
            t_now = time.perf_counter() if now is None else float(now)
            dt_hold = max(0.0, t_now - self._hold_start_t)
            base_h = float(base[self.head_yaw_index]) if len(base) > self.head_yaw_index else 0.0
            out[self.head_yaw_index] = base_h + self.hold_shake_amp * math.sin(2.0 * math.pi * self.hold_shake_hz * dt_hold)
        return out

    def trigger_hold_stand_alert(self, reason: str, now: Optional[float] = None) -> None:
        """Emit red Tier-1 hold-stand + head-shake alert without cutting leg torque (motors stay locked in MODE_FOC)."""
        if not self._hold_printed:
            print(
                f"\a\033[91m[守护拦截: 电机已原地锁死保持(MODE_FOC)，请勿断电软倒] {reason}\033[0m",
                flush=True,
            )
            self._hold_printed = True
            self._hold_start_t = time.perf_counter() if now is None else float(now)

    def _joint_label(self, idx: int) -> str:
        if 0 <= idx < len(self.joint_names):
            return self.joint_names[idx]
        return f"joint_{idx}"

    def validate_and_guard(
        self,
        q_des: Sequence[float] | np.ndarray,
        q_act: Optional[Sequence[float] | np.ndarray] = None,
        prev_q_cmd: Optional[Sequence[float] | np.ndarray] = None,
        alpha: float = 1.0,
        tilt_deg: float = 0.0,
        motor_errors: Optional[Sequence[int]] = None,
        battery: Optional[Dict[str, Any]] = None,
    ) -> GuardResult:
        """Validate target commands and robot health before sending MODE_FOC."""
        q_des_arr = np.asarray(q_des, dtype=np.float64)

        if q_act is not None:
            q_act_arr = np.asarray(q_act, dtype=np.float64)
            if not np.all(np.isfinite(q_act_arr)):
                bad_indices = np.where(~np.isfinite(q_act_arr))[0]
                j_name = self._joint_label(int(bad_indices[0])) if len(bad_indices) > 0 else "unknown"
                return GuardResult(
                    safe=False,
                    action="HARD_BRAKE",
                    reason=f"[守护程序已拦截] 检测到非有限反馈角度 (NaN/Inf): 关节 {j_name}",
                    fault_type="nan_inf",
                    joint_name=j_name,
                    value=float("nan"),
                    threshold=0.0,
                )
        else:
            q_act_arr = None

        # Tier 2 (HARD_BRAKE): Hardware & power crises where closed-loop cannot continue
        if motor_errors is not None:
            for idx, err in enumerate(motor_errors):
                if int(err) != 0:
                    j_name = self._joint_label(idx)
                    return GuardResult(
                        safe=False,
                        action="HARD_BRAKE",
                        reason=f"[守护程序已拦截] 电机 {j_name} 返回错误码 err={int(err)}，立即切回 MODE_BRAKE！",
                        fault_type="motor_err",
                        joint_name=j_name,
                        value=float(err),
                        threshold=0.0,
                    )

        if battery is not None:
            if bool(battery.get("undervoltage_now", False)):
                return GuardResult(
                    safe=False,
                    action="HARD_BRAKE",
                    reason="[守护程序已拦截] 树莓派检测到实时欠压 (undervoltage_now=True)，提前切回 MODE_BRAKE 防止掉电重启！",
                    fault_type="undervoltage",
                    value=1.0,
                    threshold=0.0,
                )
            ext_5v = battery.get("ext_5v_volt")
            if ext_5v is not None and float(ext_5v) < self.min_ext_5v:
                return GuardResult(
                    safe=False,
                    action="HARD_BRAKE",
                    reason=(
                        f"[守护程序已拦截] 树莓派 5V 供电电压过低: {float(ext_5v):.2f}V < {self.min_ext_5v:.2f}V，"
                        "提前切回 MODE_BRAKE 防止掉电！"
                    ),
                    fault_type="low_5v",
                    value=float(ext_5v),
                    threshold=self.min_ext_5v,
                )

        # Tier 1 (HOLD_STAND_ALERT): Position Lock & Warning (NEVER cut to MODE_BRAKE)
        # Check 1: Dynamic attitude tilt limit
        if not math.isfinite(float(tilt_deg)) or float(tilt_deg) > self.max_tilt_deg:
            reason = (
                f"机身倾角超限: {float(tilt_deg):.2f}° > {self.max_tilt_deg:.1f}°，"
                "电机已原地锁死保持(MODE_FOC)防摔倒"
            )
            self._latch_hold_alert(q_act_arr, prev_q_cmd, reason)
            return GuardResult(
                safe=False,
                action="HOLD_STAND_ALERT",
                reason=reason,
                fault_type="tilt",
                value=float(tilt_deg),
                threshold=self.max_tilt_deg,
            )

        # Check 2: Joint tracking error / stall protection
        if (
            float(alpha) >= 1.0
            and q_act_arr is not None
            and q_act_arr.shape == q_des_arr.shape
            and np.all(np.isfinite(q_des_arr))
        ):
            track_errs = np.abs(q_des_arr - q_act_arr)
            max_idx = int(np.argmax(track_errs))
            max_err = float(track_errs[max_idx])
            if max_err > self.max_track_err:
                j_name = self._joint_label(max_idx)
                reason = (
                    f"关节堵转/跟踪误差过大: {j_name} 偏差 {max_err:.3f} rad "
                    f"> {self.max_track_err:.2f} rad，电机已原地锁死保持(MODE_FOC)"
                )
                self._latch_hold_alert(q_act_arr, prev_q_cmd, reason)
                return GuardResult(
                    safe=False,
                    action="HOLD_STAND_ALERT",
                    reason=reason,
                    fault_type="track_err",
                    joint_name=j_name,
                    value=max_err,
                    threshold=self.max_track_err,
                )

        # Tier 1 (HOLD_STAND_ALERT): Algorithm command anomalies -> hold safe stand + head_yaw shake
        if not np.all(np.isfinite(q_des_arr)):
            bad_indices = np.where(~np.isfinite(q_des_arr))[0]
            j_name = self._joint_label(int(bad_indices[0])) if len(bad_indices) > 0 else "unknown"
            self._latch_hold_alert(prev_q_cmd, q_act_arr, f"非有限目标指令 (NaN/Inf): 关节 {j_name}")
            return GuardResult(
                safe=False,
                action="HOLD_STAND_ALERT",
                reason=f"检测到非有限目标指令 (NaN/Inf): 关节 {j_name}",
                fault_type="nan_inf",
                joint_name=j_name,
                value=float("nan"),
                threshold=0.0,
            )

        if prev_q_cmd is not None:
            prev_arr = np.asarray(prev_q_cmd, dtype=np.float64)
            if prev_arr.shape == q_des_arr.shape and np.all(np.isfinite(prev_arr)):
                diffs = np.abs(q_des_arr - prev_arr)
                max_idx = int(np.argmax(diffs))
                max_jump = float(diffs[max_idx])
                if max_jump > self.max_step_jump:
                    j_name = self._joint_label(max_idx)
                    reason = (
                        f"单步指令跳变过大: 关节 {j_name} 跳变 {max_jump:.3f} rad "
                        f"> {self.max_step_jump:.2f} rad，已锁定安全站立"
                    )
                    self._latch_hold_alert(q_act_arr, prev_arr, reason)
                    return GuardResult(
                        safe=False,
                        action="HOLD_STAND_ALERT",
                        reason=reason,
                        fault_type="step_jump",
                        joint_name=j_name,
                        value=max_jump,
                        threshold=self.max_step_jump,
                    )

        return GuardResult(safe=True, action="ALLOW")

    def _latch_hold_alert(
        self,
        prefer_pose: Optional[Sequence[float] | np.ndarray],
        fallback_pose: Optional[Sequence[float] | np.ndarray] = None,
        reason: str = "",
    ) -> None:
        if not self.hold_alert_active:
            self.hold_alert_active = True
            self.hold_alert_reason = reason
            self._hold_start_t = time.perf_counter()
            if prefer_pose is not None and np.all(np.isfinite(prefer_pose)):
                self.hold_pose = np.array(prefer_pose, dtype=np.float64, copy=True)
            elif fallback_pose is not None and np.all(np.isfinite(fallback_pose)):
                self.hold_pose = np.array(fallback_pose, dtype=np.float64, copy=True)
            else:
                self.hold_pose = np.zeros(len(self.joint_names), dtype=np.float64)

    @staticmethod
    def _blink_pi_led(led_paths: Sequence[str] = ("/sys/class/leds/ACT/brightness", "/sys/class/leds/PWR/brightness")) -> None:
        """Best-effort Raspberry Pi LED blink alert; silently no-ops if unavailable."""
        target_path = None
        for p in led_paths:
            if os.path.exists(p) and os.access(p, os.W_OK):
                target_path = p
                break
        if target_path is None:
            return
        try:
            for _ in range(4):
                with open(target_path, "w", encoding="utf-8") as f:
                    f.write("1")
                time.sleep(0.08)
                with open(target_path, "w", encoding="utf-8") as f:
                    f.write("0")
                time.sleep(0.08)
        except Exception:
            pass

    def trigger_hard_fault_alert(
        self,
        reason: str,
        bridge: Any = None,
        blink_led: bool = True,
    ) -> None:
        """Cut all 11 motors to MODE_BRAKE and emit terminal bell + red report + Pi LED blink."""
        if bridge is not None:
            try:
                bridge.emergency_stop()
            except Exception:
                pass
        print(f"\a\033[91m{reason}\033[0m", flush=True)
        if blink_led:
            threading.Thread(target=self._blink_pi_led, daemon=True).start()
