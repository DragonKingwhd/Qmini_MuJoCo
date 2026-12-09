#!/usr/bin/env python3
"""
flight_logger.py - Non-Blocking Blackbox Flight Logger for Real-Robot Deployments
=================================================================================

Buffers per-frame telemetry in memory and flushes in batches to
`<PROJECT_ROOT>/logs/deploy_YYYYMMDD_HHMMSS.csv` without stalling 50-60Hz loops.
"""

from __future__ import annotations

import csv
import glob
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

CSV_COLUMNS: List[str] = (
    [
        "t",
        "mode",
        "cmd_vx",
        "cmd_vyaw",
        "cur_vx",
        "cur_vyaw",
        "cur_h",
        "roll_deg",
        "pitch_deg",
        "loop_hz",
        "step_dt",
        "alpha",
        "max_track_err",
        "max_track_joint",
        "guardian_action",
    ]
    + [f"q_cmd_{i}" for i in range(11)]
    + [f"q_act_{i}" for i in range(11)]
    + [f"dq_act_{i}" for i in range(11)]
    + ["ext_5v", "undervoltage"]
)


class BlackboxFlightLogger:
    """Buffered CSV flight recorder for real-robot closed-loop deployments."""

    def __init__(self, log_dir: str = DEFAULT_LOG_DIR, flush_every: int = 25) -> None:
        self.log_dir = str(log_dir)
        os.makedirs(self.log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = os.path.join(self.log_dir, f"deploy_{ts}.csv")
        # Avoid millisecond collisions in rapid tests
        if os.path.exists(self.file_path):
            ts_ms = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.file_path = os.path.join(self.log_dir, f"deploy_{ts_ms}.csv")
        self._flush_every = max(1, int(flush_every))
        self._buffer: List[List[Any]] = []
        self._fh = open(self.file_path, "w", newline="", encoding="utf-8", buffering=65536)
        self._writer = csv.writer(self._fh)
        self._writer.writerow(CSV_COLUMNS)
        self._fh.flush()
        self.row_count = 0

    def log_frame(
        self,
        *,
        t: float,
        mode: str,
        cmd_vx: float,
        cmd_vyaw: float,
        cur_vx: float,
        cur_vyaw: float,
        cur_h: float,
        roll_deg: float,
        pitch_deg: float,
        loop_hz: float,
        step_dt: float,
        alpha: float,
        q_cmd: Sequence[float] | np.ndarray,
        q_act: Sequence[float] | np.ndarray,
        dq_act: Sequence[float] | np.ndarray,
        joint_names: Sequence[str],
        guardian_action: str = "ALLOW",
        battery: Optional[Dict[str, Any]] = None,
    ) -> None:
        q_cmd_arr = np.asarray(q_cmd, dtype=np.float64)
        q_act_arr = np.asarray(q_act, dtype=np.float64)
        dq_act_arr = np.asarray(dq_act, dtype=np.float64)

        if q_cmd_arr.shape == q_act_arr.shape and np.all(np.isfinite(q_cmd_arr)) and np.all(np.isfinite(q_act_arr)):
            errs = np.abs(q_cmd_arr - q_act_arr)
            max_idx = int(np.argmax(errs))
            max_track_err = float(errs[max_idx])
            max_track_joint = str(joint_names[max_idx]) if 0 <= max_idx < len(joint_names) else f"joint_{max_idx}"
        else:
            max_track_err = float("nan")
            max_track_joint = "invalid"

        bat = battery or {}
        ext_5v = bat.get("ext_5v_volt", "")
        undervoltage = bool(bat.get("undervoltage_now", False))

        row: List[Any] = [
            f"{float(t):.4f}",
            str(mode),
            f"{float(cmd_vx):.4f}",
            f"{float(cmd_vyaw):.4f}",
            f"{float(cur_vx):.4f}",
            f"{float(cur_vyaw):.4f}",
            f"{float(cur_h):.4f}",
            f"{float(roll_deg):.3f}",
            f"{float(pitch_deg):.3f}",
            f"{float(loop_hz):.2f}",
            f"{float(step_dt):.5f}",
            f"{float(alpha):.3f}",
            f"{max_track_err:.4f}",
            max_track_joint,
            str(guardian_action),
        ]
        row.extend(f"{float(x):.5f}" for x in q_cmd_arr[:11])
        row.extend(f"{float(x):.5f}" for x in q_act_arr[:11])
        row.extend(f"{float(x):.4f}" for x in dq_act_arr[:11])
        row.append("" if ext_5v is None or ext_5v == "" else f"{float(ext_5v):.3f}")
        row.append(1 if undervoltage else 0)

        self._buffer.append(row)
        self.row_count += 1
        if len(self._buffer) >= self._flush_every:
            self.flush()

    def flush(self) -> None:
        if self._buffer and not self._fh.closed:
            self._writer.writerows(self._buffer)
            self._buffer.clear()
            self._fh.flush()

    def close(self) -> str:
        if not self._fh.closed:
            self.flush()
            self._fh.close()
        return self.file_path


def read_latest_log(log_dir: str = DEFAULT_LOG_DIR, tail_rows: int = 60, explicit_path: Optional[str] = None) -> Dict[str, Any]:
    """Return latest deploy_*.csv path, total row count, and last `tail_rows` records."""
    target = explicit_path
    if not target or not os.path.exists(target):
        files = sorted(glob.glob(os.path.join(log_dir, "deploy_*.csv")), key=os.path.getmtime, reverse=True)
        target = files[0] if files else None
    if not target or not os.path.exists(target):
        return {"ok": True, "log_file": None, "total_rows": 0, "tail": []}

    rows: List[Dict[str, Any]] = []
    with open(target, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    n = max(1, int(tail_rows))
    return {
        "ok": True,
        "log_file": target,
        "total_rows": len(rows),
        "tail": rows[-n:],
    }
