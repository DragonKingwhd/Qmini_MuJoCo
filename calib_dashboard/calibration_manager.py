#!/usr/bin/env python3
"""
calibration_manager.py - 11-Joint & IMU Calibration Configuration Manager
=========================================================================

Manages the Sim-to-Real calibration parameters for the Unitree Qmini robot:
- 10 leg joints + 1 head_yaw motor (11 Unitree GO-M8010-6 actuators)
- RS-485 bus mapping (port /dev/ttyUSB0..3, motor_id)
- Rotor-to-joint conversion:
    q_joint = sign * (q_motor - zero_offset) / GEAR_RATIO
    q_motor = (sign * q_joint * GEAR_RATIO) + zero_offset
- IMU RPY offsets (roll, pitch, yaw)
- Persistence to/from calibration_config.json
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

GEAR_RATIO: float = 6.33
DEFAULT_CONFIG_PATH: str = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "calibration_config.json",
)


@dataclass
class JointCalibration:
    """Calibration and hardware mapping for a single Qmini joint."""

    name: str            # MuJoCo MJCF joint name (e.g. 'LL_hip_yaw', 'head_yaw')
    canonical_name: str  # Canonical RL/bridge name (e.g. 'hip_yaw_l', 'head_yaw')
    name_zh: str         # Chinese display name
    port: str            # RS-485 serial port (/dev/ttyUSB0..3)
    motor_id: int        # Motor ID on that bus (0..2)
    sign: int            # +1 or -1
    zero_offset: float   # Motor rotor zero offset (rad)
    sim_nominal: float   # Nominal standing angle in MuJoCo (rad)
    range_min: float     # Lower joint limit (rad)
    range_max: float     # Upper joint limit (rad)
    gear_ratio: float = GEAR_RATIO

    def motor_to_joint(self, motor_pos_rad: float) -> float:
        """Convert raw motor rotor position (rad) to calibrated joint angle (rad)."""
        return float(self.sign) * (motor_pos_rad - self.zero_offset) / self.gear_ratio

    def joint_to_motor(self, joint_pos_rad: float) -> float:
        """Convert desired joint angle (rad) to raw motor rotor position (rad)."""
        return (float(self.sign) * joint_pos_rad * self.gear_ratio) + self.zero_offset

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JointCalibration":
        return cls(
            name=str(data["name"]),
            canonical_name=str(data["canonical_name"]),
            name_zh=str(data["name_zh"]),
            port=str(data["port"]),
            motor_id=int(data["motor_id"]),
            sign=1 if int(data["sign"]) >= 0 else -1,
            zero_offset=float(data["zero_offset"]),
            sim_nominal=float(data["sim_nominal"]),
            range_min=float(data["range_min"]),
            range_max=float(data["range_max"]),
            gear_ratio=float(data.get("gear_ratio", GEAR_RATIO)),
        )


@dataclass
class IMUCalibration:
    """RPY zero offsets (rad), gyro Z bias, and axis signs (+1/-1) for the onboard GY-91 IMU."""

    roll_offset: float = 0.0
    pitch_offset: float = 0.0
    yaw_offset: float = 0.0
    roll_sign: int = 1
    pitch_sign: int = 1
    yaw_sign: int = 1
    gyro_z_bias: float = 0.0

    @staticmethod
    def _wrap_pi(angle: float) -> float:
        """Wrap angle in radians to [-pi, pi]."""
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def apply(self, raw_rpy: Sequence[float]) -> List[float]:
        """Subtract calibrated offsets, wrap to [-pi, pi], and apply axis signs."""
        return [
            self.roll_sign * self._wrap_pi(float(raw_rpy[0]) - self.roll_offset),
            self.pitch_sign * self._wrap_pi(float(raw_rpy[1]) - self.pitch_offset),
            self.yaw_sign * self._wrap_pi(float(raw_rpy[2]) - self.yaw_offset),
        ]

    def apply_gyro(self, raw_gyro: Sequence[float]) -> List[float]:
        """Subtract gyro_z_bias and apply calibrated axis signs to [wx, wy, wz]."""
        return [
            self.roll_sign * float(raw_gyro[0]),
            self.pitch_sign * float(raw_gyro[1]),
            self.yaw_sign * (float(raw_gyro[2]) - self.gyro_z_bias),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roll_offset": float(self.roll_offset),
            "pitch_offset": float(self.pitch_offset),
            "yaw_offset": float(self.yaw_offset),
            "roll_sign": int(self.roll_sign),
            "pitch_sign": int(self.pitch_sign),
            "yaw_sign": int(self.yaw_sign),
            "gyro_z_bias": float(self.gyro_z_bias),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IMUCalibration":
        return cls(
            roll_offset=float(data.get("roll_offset", 0.0)),
            pitch_offset=float(data.get("pitch_offset", 0.0)),
            yaw_offset=float(data.get("yaw_offset", 0.0)),
            roll_sign=1 if int(data.get("roll_sign", 1)) >= 0 else -1,
            pitch_sign=1 if int(data.get("pitch_sign", 1)) >= 0 else -1,
            yaw_sign=1 if int(data.get("yaw_sign", 1)) >= 0 else -1,
            gyro_z_bias=float(data.get("gyro_z_bias", 0.0)),
        )


def _default_joints() -> List[JointCalibration]:
    """Return the 11 Qmini joints in MuJoCo / hardware order."""
    return [
        JointCalibration(
            name="LL_hip_yaw", canonical_name="hip_yaw_l", name_zh="左髋偏航",
            port="/dev/ttyUSB0", motor_id=1, sign=-1, zero_offset=3.3199,
            sim_nominal=0.0, range_min=-0.349, range_max=0.525,
        ),
        JointCalibration(
            name="LL_hip_roll", canonical_name="hip_roll_l", name_zh="左髋横滚",
            port="/dev/ttyUSB1", motor_id=1, sign=-1, zero_offset=3.6568,
            sim_nominal=0.0, range_min=-0.275, range_max=0.698,
        ),
        JointCalibration(
            name="LL_hip_pitch", canonical_name="hip_pitch_l", name_zh="左髋俯仰",
            port="/dev/ttyUSB3", motor_id=0, sign=1, zero_offset=13.6215,
            sim_nominal=-0.30, range_min=-0.610, range_max=1.483,
        ),
        JointCalibration(
            name="LL_knee", canonical_name="knee_pitch_l", name_zh="左膝俯仰",
            port="/dev/ttyUSB3", motor_id=1, sign=-1, zero_offset=8.7163,
            sim_nominal=0.60, range_min=-1.117, range_max=1.047,
        ),
        JointCalibration(
            name="LL_ankle", canonical_name="ankle_pitch_l", name_zh="左踝俯仰",
            port="/dev/ttyUSB3", motor_id=2, sign=-1, zero_offset=-8.0044,
            sim_nominal=-0.30, range_min=-1.396, range_max=1.221,
        ),
        JointCalibration(
            name="RL_hip_yaw", canonical_name="hip_yaw_r", name_zh="右髋偏航",
            port="/dev/ttyUSB0", motor_id=2, sign=-1, zero_offset=-1.1203,
            sim_nominal=0.0, range_min=-0.525, range_max=0.349,
        ),
        JointCalibration(
            name="RL_hip_roll", canonical_name="hip_roll_r", name_zh="右髋横滚",
            port="/dev/ttyUSB1", motor_id=0, sign=1, zero_offset=4.0827,
            sim_nominal=0.0, range_min=-0.698, range_max=0.275,
        ),
        JointCalibration(
            name="RL_hip_pitch", canonical_name="hip_pitch_r", name_zh="右髋俯仰",
            port="/dev/ttyUSB2", motor_id=0, sign=1, zero_offset=-8.6650,
            sim_nominal=-0.30, range_min=-0.610, range_max=1.483,
        ),
        JointCalibration(
            name="RL_knee", canonical_name="knee_pitch_r", name_zh="右膝俯仰",
            port="/dev/ttyUSB2", motor_id=1, sign=-1, zero_offset=-4.8309,
            sim_nominal=0.60, range_min=-1.117, range_max=1.047,
        ),
        JointCalibration(
            name="RL_ankle", canonical_name="ankle_pitch_r", name_zh="右踝俯仰",
            port="/dev/ttyUSB2", motor_id=2, sign=1, zero_offset=-7.9709,
            sim_nominal=-0.30, range_min=-1.396, range_max=1.221,
        ),
        JointCalibration(
            name="head_yaw", canonical_name="head_yaw", name_zh="头部偏航",
            port="/dev/ttyUSB0", motor_id=0, sign=1, zero_offset=2.497,
            sim_nominal=0.0, range_min=-1.570, range_max=1.570,
        ),
    ]


class CalibrationManager:
    """Manages calibration parameters for all 11 Qmini joints and the IMU."""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path: str = config_path or DEFAULT_CONFIG_PATH
        self.joints: List[JointCalibration] = _default_joints()
        self.imu: IMUCalibration = IMUCalibration()
        self._rebuild_index()

        if os.path.exists(self.config_path):
            try:
                self.load(self.config_path)
            except Exception:
                # Keep defaults if existing file is corrupted
                pass
        else:
            try:
                self.save(self.config_path)
            except Exception:
                pass

    def _rebuild_index(self) -> None:
        self._by_name: Dict[str, JointCalibration] = {}
        for j in self.joints:
            self._by_name[j.name] = j
            self._by_name[j.canonical_name] = j

    @property
    def joint_names(self) -> List[str]:
        """Return ordered list of MuJoCo joint names."""
        return [j.name for j in self.joints]

    def get_joint(self, name: str) -> JointCalibration:
        """Look up a joint by MuJoCo name or canonical name."""
        if name not in self._by_name:
            raise KeyError(f"Unknown joint name: {name!r}")
        return self._by_name[name]

    def motor_to_joint(self, name: str, motor_pos_rad: float) -> float:
        return self.get_joint(name).motor_to_joint(motor_pos_rad)

    def joint_to_motor(self, name: str, joint_pos_rad: float) -> float:
        return self.get_joint(name).joint_to_motor(joint_pos_rad)

    def set_sign(self, name: str, sign: int) -> int:
        if int(sign) not in (-1, 1):
            raise ValueError(f"Sign must be +1 or -1, got {sign!r}")
        j = self.get_joint(name)
        j.sign = int(sign)
        return j.sign

    def set_zero_offset(self, name: str, zero_offset: float) -> float:
        j = self.get_joint(name)
        j.zero_offset = float(zero_offset)
        return j.zero_offset

    def adjust_zero_offset(self, name: str, delta: float) -> float:
        j = self.get_joint(name)
        j.zero_offset = float(j.zero_offset) + float(delta)
        return j.zero_offset

    def auto_unwrap_leg_joints(self, raw_motors: Dict[str, float]) -> List[str]:
        """
        Align leg joint zero_offsets by integer multiples of 2*pi rotor turns
        so single-turn GO-M8010-6 encoders match sim_nominal within ±pi/gear_ratio at boot.
        """
        notes: List[str] = []
        for j in self.joints:
            if j.name == "head_yaw":
                continue
            if j.name in raw_motors:
                raw_m = float(raw_motors[j.name])
            elif j.canonical_name in raw_motors:
                raw_m = float(raw_motors[j.canonical_name])
            else:
                continue
            cal_q = j.motor_to_joint(raw_m)
            turn_joint = (2.0 * math.pi) / float(j.gear_ratio)
            k = round((cal_q - float(j.sim_nominal)) / turn_joint)
            if k != 0:
                j.zero_offset = float(j.zero_offset) + float(j.sign) * float(k) * (2.0 * math.pi)
                new_q = j.motor_to_joint(raw_m)
                notes.append(
                    f"{j.name}: k={k:+d}*2pi ({k * math.degrees(turn_joint):+.1f}°), "
                    f"cal_q {cal_q:+.3f} -> {new_q:+.3f} rad"
                )
        return notes

    def align_to_sim(self, name: str, real_motor_raw_rad: float, sim_joint_rad: float) -> float:
        """
        Compute and store zero_offset so that:
            sign * (real_motor_raw_rad - zero_offset) / gear_ratio == sim_joint_rad
        """
        j = self.get_joint(name)
        j.zero_offset = float(real_motor_raw_rad) - float(j.sign) * float(sim_joint_rad) * j.gear_ratio
        return j.zero_offset

    def zero_here(self, name: str, real_motor_raw_rad: float) -> float:
        """Set zero_offset so the current real motor position reads 0.0 rad."""
        j = self.get_joint(name)
        j.zero_offset = float(real_motor_raw_rad)
        return j.zero_offset

    def set_imu_offsets(
        self,
        roll: Optional[float] = None,
        pitch: Optional[float] = None,
        yaw: Optional[float] = None,
    ) -> Dict[str, Any]:
        if roll is not None:
            self.imu.roll_offset = float(roll)
        if pitch is not None:
            self.imu.pitch_offset = float(pitch)
        if yaw is not None:
            self.imu.yaw_offset = float(yaw)
        return self.imu.to_dict()

    def set_imu_signs(
        self,
        roll: Optional[int] = None,
        pitch: Optional[int] = None,
        yaw: Optional[int] = None,
    ) -> Dict[str, Any]:
        for val, attr in ((roll, "roll_sign"), (pitch, "pitch_sign"), (yaw, "yaw_sign")):
            if val is not None:
                if int(val) not in (-1, 1):
                    raise ValueError(f"IMU sign must be +1 or -1, got {val!r}")
                setattr(self.imu, attr, int(val))
        return self.imu.to_dict()

    def zero_imu(self, raw_rpy: Sequence[float]) -> Dict[str, Any]:
        """Set IMU offsets so current raw_rpy calibrates to [0, 0, 0]."""
        return self.set_imu_offsets(raw_rpy[0], raw_rpy[1], raw_rpy[2])

    def align_imu_to_sim(self, raw_rpy: Sequence[float], sim_rpy: Sequence[float]) -> Dict[str, Any]:
        """Set IMU offsets so current calibrated RPY matches sim_rpy."""
        return self.set_imu_offsets(
            float(raw_rpy[0]) - self.imu.roll_sign * float(sim_rpy[0]),
            float(raw_rpy[1]) - self.imu.pitch_sign * float(sim_rpy[1]),
            float(raw_rpy[2]) - self.imu.yaw_sign * float(sim_rpy[2]),
        )

    @staticmethod
    def check_consistency(
        sim_rad: float,
        real_cal_rad: float,
        tol_ok: float = 0.05,
        tol_warn: float = 0.15,
        direction_mismatch: Optional[bool] = None,
    ) -> str:
        """
        Classify Sim vs Real joint consistency:
        - 'reversed': explicit jog direction mismatch, or significant opposite-sign angles
        - 'mismatch': |sim - real| > tol_ok
        - 'ok': |sim - real| <= tol_ok
        """
        if direction_mismatch is True:
            return "reversed"
        if abs(sim_rad) > 0.12 and abs(real_cal_rad) > 0.12 and (sim_rad * real_cal_rad < 0):
            return "reversed"
        diff = abs(sim_rad - real_cal_rad)
        if diff <= tol_ok:
            return "ok"
        if diff > tol_warn and abs(sim_rad + real_cal_rad) < 0.08 and abs(sim_rad) > 0.08:
            return "reversed"
        return "mismatch"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "gear_ratio": GEAR_RATIO,
            "joints": [j.to_dict() for j in self.joints],
            "imu": self.imu.to_dict(),
        }

    def save(self, path: Optional[str] = None) -> str:
        target = path or self.config_path
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        self.config_path = target
        return target

    def load(self, path: Optional[str] = None) -> Dict[str, Any]:
        target = path or self.config_path
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)

        defaults_by_name = {j.name: j for j in _default_joints()}
        loaded_joints: List[JointCalibration] = []
        seen = set()
        for item in data.get("joints", []):
            jc = JointCalibration.from_dict(item)
            loaded_joints.append(jc)
            seen.add(jc.name)

        # Preserve any missing joints from defaults
        for j in _default_joints():
            if j.name not in seen:
                loaded_joints.append(defaults_by_name[j.name])

        self.joints = loaded_joints
        self._rebuild_index()

        if "imu" in data and isinstance(data["imu"], dict):
            self.imu = IMUCalibration.from_dict(data["imu"])
        else:
            self.imu = IMUCalibration()

        self.config_path = target
        return self.to_dict()
