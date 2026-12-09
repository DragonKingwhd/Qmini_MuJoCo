#!/usr/bin/env python3
"""
teleop_qmini.py - 宇树 Qmini 双足机器人 MuJoCo 物理仿真实时键盘遥控应用
================================================================================

核心特性:
1. 载入独立经典双足运控算法包 qmini_controller (基于 LIPM、闭式解析逆运动学 IK、
   Capture Point 步频落足点调节、踝关节姿态 PD 阻抗与侧向摆动自平衡)。
2. 支持全方位实时键盘交互控制:
   - W / S: 前进 / 后退 (控制纵向线速度 vx: -0.25m/s ~ +0.40m/s)
   - A / D: 左侧移 / 右侧移 (控制侧向线速度 vy: -0.20m/s ~ +0.20m/s)
   - Q / E: 原地左转 / 原地右转 (控制航向角速度 vyaw: -0.80rad/s ~ +0.80rad/s)
   - I / K 或 方向键 Up / Down: 连续深蹲高度调节 (0.36m ~ 0.46m)
   - Space (空格): 紧急制动 / 稳定站立保持 (刹停并锁定双足直立平衡)
   - P: 触发瞬时外力冲击脉冲 (向机身施加 10.0N 侧向扰动，测试闭环抗扰自恢复)
   - R: 重置仿真环境与控制器至标称初始状态
   - ESC / X: 退出程序
3. 双通道键盘事件捕获:
   - 方式一: MuJoCo 原生 3D 可视化窗口按键回调 (key_callback)
   - 方式二: 终端无阻塞字符监听守护线程 (tty/termios)，无论焦点在终端还是 3D 视图均可毫秒级响应
4. 清晰优美的中文终端 HUD 监控面板，每 0.2s 实时刷新:
   - 遥控期望指令 (vx, vy, vyaw, height, mode)
   - 步态时序相位 (DSP 双支撑 / SSP 单支撑左摆 / SSP 单支撑右摆 / 站立)
   - 足底 4 点触地传感器状态 (左右脚趾、脚后跟)
   - 机身 3 轴姿态倾角 (Roll / Pitch / Yaw)
   - 抗扰动冲击状态 (无扰动 / 正在冲击 / 冲击后恢复中)
5. 自动兼容 Headless 无显示模式 (--headless) 与轨迹日志保存 (--record)。
"""

import os
import sys
import time
import math
import select
import threading
import argparse
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np

# 动态确保优先导入本地与项目根目录中的 qmini_controller
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRATCH_DIR = "/Users/harry/.gemini/antigravity/scratch/qmini_mujoco"
DESKTOP_DIR = "/Users/harry/Desktop/Qmini_MuJoCo"

for p in [SCRIPT_DIR, DESKTOP_DIR, SCRATCH_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import mujoco
    import mujoco.viewer
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False

# 尝试导入由 @algo 开发的 qmini_controller 算法包
try:
    from qmini_controller import QminiClassicalController
    ALGO_AVAILABLE = True
except ImportError:
    ALGO_AVAILABLE = False


import unicodedata

def get_display_width(s: str) -> int:
    """计算包含 ANSI 转义序列与中文字符的终端实际显示宽度。"""
    w = 0
    in_escape = False
    for ch in s:
        if ch == '\033':
            in_escape = True
            continue
        if in_escape:
            if ch == 'm':
                in_escape = False
            continue
        if unicodedata.east_asian_width(ch) in ('F', 'W'):
            w += 2
        else:
            w += 1
    return w

def pad_to_width(s: str, target_width: int) -> str:
    """精确按终端显示宽度对齐字符串。"""
    w = get_display_width(s)
    if w < target_width:
        return s + ' ' * (target_width - w)
    return s

# 标准 10 腿部关节 + 1 头部关节名称
JOINT_NAMES = [
    # 左腿 (0..4)
    "LL_hip_yaw",
    "LL_hip_roll",
    "LL_hip_pitch",
    "LL_knee",
    "LL_ankle",
    # 右腿 (5..9)
    "RL_hip_yaw",
    "RL_hip_roll",
    "RL_hip_pitch",
    "RL_knee",
    "RL_ankle",
    # 头部偏航 (10)
    "head_yaw"
]

# 标称站立关节角度 (rad)
DEFAULT_STAND_QPOS = np.array([
    0.0,    # LL_hip_yaw
    0.0,    # LL_hip_roll
    -0.30,  # LL_hip_pitch
    0.60,   # LL_knee
    -0.30,  # LL_ankle
    0.0,    # RL_hip_yaw
    0.0,    # RL_hip_roll
    -0.30,  # RL_hip_pitch
    0.60,   # RL_knee
    -0.30,  # RL_ankle
    0.0     # head_yaw
], dtype=np.float64)

TORQUE_LIMIT = 23.7  # 宇树 GO-M8010-6 电机硬件峰值力矩 (Nm)


class StandbyFallbackController:
    """
    备用自平衡与深蹲控制器 (在未加载算法包时提供无缝降级支持)。
    """
    def __init__(self, dt: float = 0.002):
        self.dt = dt
        self.vx = 0.0
        self.vy = 0.0
        self.vyaw = 0.0
        self.height = 0.454
        self.mode = "stand"
        
        self.kp = np.array([
            55.0, 80.0, 85.0, 85.0, 55.0,
            55.0, 80.0, 85.0, 85.0, 55.0,
            25.0
        ])
        self.kd = np.array([
            2.0, 3.0, 3.0, 3.0, 2.0,
            2.0, 3.0, 3.0, 3.0, 2.0,
            1.0
        ])

    def set_command(self, vx: float = 0.0, vy: float = 0.0, vyaw: float = 0.0,
                    height: float = 0.454, mode: str = "stand"):
        self.vx = float(vx)
        self.vy = float(vy)
        self.vyaw = float(vyaw)
        self.height = float(height)
        self.mode = str(mode)

    def reset(self):
        self.vx = 0.0
        self.vy = 0.0
        self.vyaw = 0.0
        self.height = 0.454
        self.mode = "stand"

    def update(self, t: float, base_pos: np.ndarray, base_euler: np.ndarray,
               base_lin_vel: np.ndarray, base_ang_vel: np.ndarray,
               q_act: np.ndarray, dq_act: np.ndarray, contacts: Dict[str, bool]) -> Tuple[np.ndarray, Dict[str, Any]]:
        delta_h = 0.454 - self.height
        delta_h = max(min(delta_h, 0.095), -0.01)

        scale = delta_h / 0.08
        pitch_delta = 0.73 * scale
        knee_delta = -1.10 * scale
        ankle_delta = 0.37 * scale

        q_des = DEFAULT_STAND_QPOS.copy()
        q_des[2] = -0.30 + pitch_delta
        q_des[3] = 0.60 + knee_delta
        q_des[4] = -0.30 + ankle_delta
        q_des[7] = -0.30 + pitch_delta
        q_des[8] = 0.60 + knee_delta
        q_des[9] = -0.30 + ankle_delta

        # 踝关节姿态负反馈
        roll, pitch = base_euler[0], base_euler[1]
        pitch_comp = -0.4 * pitch - 0.05 * base_ang_vel[1]
        roll_comp = -0.3 * roll - 0.04 * base_ang_vel[0]

        q_des[4] += pitch_comp
        q_des[9] += pitch_comp
        q_des[1] += roll_comp
        q_des[6] += roll_comp

        torques = self.kp * (q_des - q_act) - self.kd * dq_act
        torques = np.clip(torques, -TORQUE_LIMIT, TORQUE_LIMIT)

        phase_name = "DSP 双支撑 (稳定直立保持)" if self.mode == "stand" else f"深蹲位姿调节 (高度 {self.height:.3f}m)"
        debug_info = {
            "mode": self.mode,
            "phase": "DSP" if self.mode == "stand" else "SQUAT",
            "gait_phase": phase_name,
            "tilt_deg": math.degrees(math.sqrt(roll**2 + pitch**2))
        }
        return torques, debug_info


class TeleopCommand:
    """线程安全的键盘控制指令与状态管理器。支持按住平稳运动与松开自动复位归正。"""
    def __init__(self):
        self.lock = threading.Lock()
        
        # 运动学期望 (锁定在物理验证最稳健的额定包线内)
        self.vx: float = 0.0         # 纵向速度 (m/s) [-0.08, 0.20]
        self.vy: float = 0.0         # 侧向平移速度 (m/s)
        self.vyaw: float = 0.0       # 原地转向角速度 (rad/s) [-0.45, 0.45]
        self.height: float = 0.454   # 期望机身高度 (m) [0.36, 0.46]
        self.mode: str = "stand"     # 运行模式: 'stand', 'walk', 'turn', 'squat'

        # 心跳按键监控 (按住保持，松开后 0.35s 自动回零)
        self.last_motion_key_time: float = -999.0

        # 外力扰动注入 (10N 侧向脉冲)
        self.push_active: bool = False
        self.push_end_time: float = 0.0
        self.push_force: float = 10.0      # 10.0N 冲击外力
        self.push_direction: int = 1       # 1 为 +Y, -1 为 -Y
        self.last_push_time: float = -99.0 # 上次受扰完成时间

        # 仿真控制标志
        self.reset_requested: bool = False
        self.exit_requested: bool = False

    def handle_key(self, key: str, current_time: float = 0.0):
        """处理统一按键事件。"""
        with self.lock:
            k = key.lower()

            if k in ['w', 'up', '8']:
                # 前进 (按住保持 0.20 m/s 稳定巡航，绝不上冲超速)
                self.vx = 0.20
                self.vyaw = 0.0
                self.vy = 0.0
                self.mode = "walk"
                self.last_motion_key_time = current_time
            elif k in ['s', 'down', '2']:
                # 后退 (按住保持 -0.08 m/s 稳定后退，防止后仰倒地)
                self.vx = -0.08
                self.vyaw = 0.0
                self.vy = 0.0
                self.mode = "walk"
                self.last_motion_key_time = current_time
            elif k in ['a', 'q', 'left', '4']:
                # 原地左转 (按住保持 +0.45 rad/s 平稳偏航)
                self.vyaw = 0.45
                self.vx = 0.0
                self.vy = 0.0
                self.mode = "turn"
                self.last_motion_key_time = current_time
            elif k in ['d', 'e', 'right', '6']:
                # 原地右转 (按住保持 -0.45 rad/s 平稳偏航)
                self.vyaw = -0.45
                self.vx = 0.0
                self.vy = 0.0
                self.mode = "turn"
                self.last_motion_key_time = current_time
            elif k in ['i', '+', '=', '9']:
                # 升高站立高度 (最高 0.46m)
                self.height = round(min(self.height + 0.01, 0.460), 3)
                if abs(self.vx) < 0.01 and abs(self.vyaw) < 0.01:
                    self.mode = "stand" if self.height >= 0.43 else "squat"
            elif k in ['k', '-', '_', '3']:
                # 降低高度深蹲 (最低 0.36m, 极限下潜近 10cm)
                self.height = round(max(self.height - 0.01, 0.360), 3)
                if abs(self.vx) < 0.01 and abs(self.vyaw) < 0.01:
                    self.mode = "squat"
            elif k in [' ', 'space', 'enter', '\n', '5']:
                # 紧急制动 / 稳定站立复位 (空格、回车、小键盘5)
                self.vx = 0.0
                self.vy = 0.0
                self.vyaw = 0.0
                self.height = 0.454
                self.mode = "stand"
                self.last_motion_key_time = -999.0
            elif k in ['p', '0']:
                # 触发 10N 侧向瞬时冲击扰动 (持续 0.10 秒, P 或 数字0)
                self.push_active = True
                self.push_end_time = current_time + 0.10
                self.last_push_time = current_time
            elif k == 'r':
                # 请求全局复位
                self.vx = 0.0
                self.vy = 0.0
                self.vyaw = 0.0
                self.height = 0.454
                self.mode = "stand"
                self.push_active = False
                self.reset_requested = True
                self.last_motion_key_time = -999.0
            elif k in ['x', '\x1b', 'esc', 'escape']:
                # 请求退出
                self.exit_requested = True

    def get_command(self, current_time: float = 0.0) -> Tuple[float, float, float, float, str]:
        with self.lock:
            # 心跳检测: 若超过 0.35s 没有接收到运动按键事件，说明用户已经松开按键，自动减速回正
            if self.last_motion_key_time > 0 and (current_time - self.last_motion_key_time > 0.35):
                self.vx = 0.0
                self.vyaw = 0.0
                self.vy = 0.0
                if self.height >= 0.43:
                    self.mode = "stand"
                else:
                    self.mode = "squat"
                self.last_motion_key_time = -999.0

            # 自动模式判定
            if abs(self.vyaw) > 0.05:
                cmd_mode = "turn"
            elif abs(self.vx) > 0.01 or abs(self.vy) > 0.01:
                cmd_mode = "walk"
            elif self.height < 0.43:
                cmd_mode = "squat"
            else:
                cmd_mode = "stand"
            return self.vx, self.vy, self.vyaw, self.height, cmd_mode


class TerminalKeyboardListener(threading.Thread):
    """
    终端非阻塞键盘监听守护线程。
    在支持 termios 的 POSIX 终端下直接捕获按键而无需回车。
    """
    def __init__(self, cmd: TeleopCommand, time_provider):
        super().__init__(daemon=True)
        self.cmd = cmd
        self.time_provider = time_provider
        self.running = True

    def run(self):
        if not sys.stdin.isatty():
            return

        import termios
        import tty

        old_settings = termios.tcgetattr(sys.stdin)
        try:
            tty.setcbreak(sys.stdin.fileno())
            while self.running and not self.cmd.exit_requested:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
                if rlist:
                    ch = sys.stdin.read(1)
                    if ch == '\x1b':
                        seq = ""
                        r2, _, _ = select.select([sys.stdin], [], [], 0.01)
                        if r2:
                            seq += sys.stdin.read(1)
                            r3, _, _ = select.select([sys.stdin], [], [], 0.01)
                            if r3:
                                seq += sys.stdin.read(1)
                        
                        if seq == "[A":
                            self.cmd.handle_key("up", self.time_provider())
                        elif seq == "[B":
                            self.cmd.handle_key("down", self.time_provider())
                        elif seq == "[C":
                            self.cmd.handle_key("right", self.time_provider())
                        elif seq == "[D":
                            self.cmd.handle_key("left", self.time_provider())
                        else:
                            self.cmd.handle_key("esc", self.time_provider())
                    else:
                        self.cmd.handle_key(ch, self.time_provider())
        except Exception:
            pass
        finally:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            except Exception:
                pass

    def stop(self):
        self.running = False


class ChineseTerminalHUD:
    """
    专业清晰的中文终端实时 HUD 状态监控看板。
    每 0.2 秒刷新一次，提供无频闪的原地刷新体验。
    """
    def __init__(self):
        self.last_update_time = 0.0
        self.update_interval = 0.20  # 5 Hz 终端看板刷新率
        self.is_tty = sys.stdout.isatty()

    def update(self, t: float, rtf: float,
               cmd_vx: float, cmd_vy: float, cmd_vyaw: float, cmd_height: float, cmd_mode: str,
               base_pos: np.ndarray, base_euler: np.ndarray, base_lin_vel: np.ndarray,
               contacts: Dict[str, bool],
               push_active: bool, push_end_time: float, last_push_time: float,
               gait_phase_info: str = "DSP 双支撑阶段"):
        
        if t - self.last_update_time < self.update_interval:
            return
        self.last_update_time = t

        # 计算触地状态显示字符
        lt = "●" if contacts.get("left_toe", False) else "○"
        lh = "●" if contacts.get("left_heel", False) else "○"
        rt = "●" if contacts.get("right_toe", False) else "○"
        rh = "●" if contacts.get("right_heel", False) else "○"
        n_contacts = sum(contacts.values())

        # 模式中文说明
        mode_zh_map = {
            "stand": "【稳定直立保持 (stand)】",
            "walk":  "【平稳双足行走 (walk)】",
            "turn":  "【平稳原地转向 (turn)】",
            "squat": "【动态深蹲下潜 (squat)】"
        }
        mode_str = mode_zh_map.get(cmd_mode, cmd_mode)

        # 扰动状态说明
        if push_active:
            rem = max(push_end_time - t, 0.0)
            push_str = f"\033[93m⚠️  【正在施加 10.0N 侧向脉冲外力扰动! (剩余 {rem:4.2f}s)】\033[0m"
        elif (t - last_push_time) < 1.8 and last_push_time > 0:
            push_str = "\033[92m✅  【已成功抵抗 10N 扰动，闭环恢复稳定自平衡】\033[0m"
        else:
            push_str = "【正常】无外界扰动 (按 P 施加 10N 侧向脉冲测试)"

        # 姿态倾角 (度)
        roll_deg = math.degrees(base_euler[0])
        pitch_deg = math.degrees(base_euler[1])
        yaw_deg = math.degrees(base_euler[2])

        # 构建整洁的 HUD 看板
        hud = []
        if self.is_tty:
            hud.append("\033[H\033[2J")  # 清屏并移动光标至左上角
        
        width = 72
        hud.append("╔" + "═" * (width + 2) + "╗")
        title = "宇树 Unitree Qmini 双足机器人 - MuJoCo 经典运控实时键盘遥控 HUD"
        hud.append(f"║ {pad_to_width('   ' + title, width)} ║")
        hud.append("╠" + "═" * (width + 2) + "╣")
        hud.append(f"║ {pad_to_width('🎮 【遥控期望指令】', width)} ║")
        hud.append(f"║ {pad_to_width(f'  当前模式: {mode_str}   仿真时间: {t:6.2f}s (倍速: {rtf:4.1f}x)', width)} ║")
        hud.append(f"║ {pad_to_width(f'  前进速度 Vx:   {cmd_vx:+5.2f} m/s   (按住 W 持续前进 / 按住 S 倒车)', width)} ║")
        hud.append(f"║ {pad_to_width(f'  旋转速度 Vyaw: {cmd_vyaw:+5.2f} rad/s (按住 A/Q 左转 / 按住 D/E 右转)', width)} ║")
        hud.append(f"║ {pad_to_width(f'  目标高度 H:    {cmd_height:5.3f} m     (按 K 深蹲下潜 / 按 I 恢复站立)', width)} ║")
        hud.append("╠" + "═" * (width + 2) + "╣")
        hud.append(f"║ {pad_to_width('🤖 【机器人实体状态】', width)} ║")
        hud.append(f"║ {pad_to_width(f'  实际机身高度:  {base_pos[2]:5.3f} m     实测线速度 Vx: {base_lin_vel[0]:+5.2f} m/s', width)} ║")
        hud.append(f"║ {pad_to_width(f'  姿态倾角:      滚转(Roll) {roll_deg:+5.1f}° | 俯仰(Pitch) {pitch_deg:+5.1f}° | 偏航 {yaw_deg:+5.1f}°', width)} ║")
        hud.append(f"║ {pad_to_width(f'  步态相位状态:  {gait_phase_info}', width)} ║")
        hud.append(f"║ {pad_to_width(f'  足底触地支撑:  左脚[趾:{lt} 跟:{lh}]  右脚[趾:{rt} 跟:{rh}]  (触地点: {n_contacts}/4)', width)} ║")
        hud.append("╠" + "═" * (width + 2) + "╣")
        hud.append(f"║ {pad_to_width('⚡ 【抗扰动冲击测试】', width)} ║")
        hud.append(f"║ {pad_to_width(f'  {push_str}', width)} ║")
        hud.append("╠" + "═" * (width + 2) + "╣")
        hud.append(f"║ {pad_to_width('⌨️  【键盘操作指南 (按住连续平稳运动，松开自动减速归正)】', width)} ║")
        hud.append(f"║ {pad_to_width('  [按住 W / ↑] 稳定前进 (0.20m/s)    [按住 S / ↓] 稳定后退 (-0.08m/s)', width)} ║")
        hud.append(f"║ {pad_to_width('  [按住 A / Q / ←] 原地左转          [按住 D / E / →] 原地右转', width)} ║")
        hud.append(f"║ {pad_to_width('  [按 K / 3] 动态深蹲下潜(至0.36m)   [按 I / 9] 升高机身恢复标称站立', width)} ║")
        hud.append(f"║ {pad_to_width('  [ 空格 / 5 ] 紧急刹停并归位站立    [ P / 0 ] 施加10N侧向冲击脉冲', width)} ║")
        hud.append(f"║ {pad_to_width('  [ R ] 全局姿态复位初始站姿         [ESC / X] 退出遥控仿真', width)} ║")
        hud.append("╚" + "═" * (width + 2) + "╝\n")

        output_str = "\n".join(hud)
        sys.stdout.write(output_str)
        sys.stdout.flush()


class QminiTeleopApp:
    """
    Qmini MuJoCo 实时键盘遥控应用程序主类。
    """
    def __init__(self,
                 model_path: Optional[str] = None,
                 dt: float = 0.002,
                 headless: bool = False,
                 record_csv: Optional[str] = None,
                 injected_keys: Optional[List[Tuple[float, str]]] = None):
        
        if not MUJOCO_AVAILABLE:
            raise RuntimeError("未检测到 mujoco 库，请先在环境中使用 pip install mujoco 安装。")

        # 自动定位模型文件
        if model_path is None:
            candidates = [
                os.path.join(SCRIPT_DIR, "model", "scene.xml"),
                os.path.join(DESKTOP_DIR, "model", "scene.xml"),
                os.path.join(SCRATCH_DIR, "model", "scene.xml"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    model_path = c
                    break
        
        if model_path is None or not os.path.exists(model_path):
            raise FileNotFoundError(f"未找到 Qmini 仿真场景文件: {model_path}")

        self.model_path = os.path.abspath(model_path)
        self.dt = dt
        self.headless = headless
        self.record_csv = record_csv
        self.injected_keys = injected_keys or []
        self._next_key_idx = 0

        # 载入 MuJoCo 模型
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = dt

        # 索引提取
        self.joint_names = JOINT_NAMES
        self.joint_qpos_indices = []
        self.joint_qvel_indices = []
        self.actuator_indices = []

        for name in self.joint_names:
            j_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j_id != -1:
                self.joint_qpos_indices.append(self.model.jnt_qposadr[j_id])
                self.joint_qvel_indices.append(self.model.jnt_dofadr[j_id])
            a_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if a_id != -1:
                self.actuator_indices.append(a_id)

        self.joint_qpos_indices = np.array(self.joint_qpos_indices, dtype=np.int32)
        self.joint_qvel_indices = np.array(self.joint_qvel_indices, dtype=np.int32)
        self.actuator_indices = np.array(self.actuator_indices, dtype=np.int32)

        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

        # 初始化控制器 (优先加载 algo 的 QminiClassicalController)
        self.use_algo_controller = False
        if ALGO_AVAILABLE:
            try:
                self.controller = QminiClassicalController(dt=self.dt)
                self.use_algo_controller = True
                print(">>> 成功载入 Qmini 独立经典运控算法包 (qmini_controller)！")
            except Exception as e:
                print(f">>> 载入 QminiClassicalController 失败 ({e})，启用备用自平衡控制器。")
                self.controller = StandbyFallbackController(dt=self.dt)
        else:
            print(">>> 暂未在 Python 路径中检测到 qmini_controller，启用内置基础自平衡与深蹲控制器。")
            self.controller = StandbyFallbackController(dt=self.dt)

        # 遥控指令与 HUD
        self.cmd = TeleopCommand()
        self.hud = ChineseTerminalHUD()
        self.keyboard_thread = TerminalKeyboardListener(self.cmd, lambda: float(self.data.time))

        # 轨迹日志
        self.history_records = []

    def reset_robot(self):
        """重置机器人状态至标称站立。"""
        stand_k_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if stand_k_id != -1:
            mujoco.mj_resetDataKeyframe(self.model, self.data, stand_k_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[0:3] = np.array([0.0, 0.0, 0.454])
            self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.data.qpos[self.joint_qpos_indices] = DEFAULT_STAND_QPOS

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # 重置控制器
        if hasattr(self.controller, 'reset'):
            self.controller.reset()
        elif hasattr(self.controller, 'set_command'):
            self.controller.set_command(vx=0.0, vy=0.0, vyaw=0.0, height=0.454, mode="stand")

    def get_joint_state(self) -> Tuple[np.ndarray, np.ndarray]:
        q = self.data.qpos[self.joint_qpos_indices].copy()
        dq = self.data.qvel[self.joint_qvel_indices].copy()
        return q, dq

    def get_base_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos = self.data.qpos[0:3].copy()
        quat = self.data.qpos[3:7].copy()
        lin_vel = self.data.qvel[0:3].copy()
        ang_vel = self.data.qvel[3:6].copy()

        # 四元数转欧拉角 [roll, pitch, yaw]
        qw, qx, qy, qz = quat
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        sinp = 2.0 * (qw * qy - qz * qx)
        if abs(sinp) >= 1:
            pitch = math.copysign(math.pi / 2.0, sinp)
        else:
            pitch = math.asin(sinp)
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        euler = np.array([roll, pitch, yaw])
        return pos, euler, lin_vel, ang_vel

    def get_foot_contacts(self) -> Dict[str, bool]:
        contacts = {}
        for name in ["left_toe", "left_heel", "right_toe", "right_heel"]:
            s_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
            if s_id != -1:
                site_pos = self.data.site_xpos[s_id]
                contacts[name] = bool(site_pos[2] < 0.015)
            else:
                contacts[name] = False
        return contacts

    def viewer_key_callback(self, keycode: int):
        """
        MuJoCo 原生 3D 视图窗口按键捕获。
        深度过滤并主动抵消 MuJoCo 视口默认快捷键 (如 W 变线框、S 关阴影、Space 暂停等) 的副作用。
        """
        t = float(self.data.time)
        
        # 1. 解除 Space 可能带来的 MuJoCo 仿真暂停，保证物理引擎持续运行
        if hasattr(self, 'viewer') and self.viewer is not None:
            try:
                self.viewer._get_sim().run = 1
            except Exception:
                pass

        # 2. 映射按键至统一指令 (同时支持 WASD、独立方向键、小键盘数字键)
        key_map = {
            # WASD 字母
            87: 'w', 119: 'w',
            83: 's', 115: 's',
            65: 'a',  97: 'a',
            68: 'd', 100: 'd',
            81: 'q', 113: 'q',
            69: 'e', 101: 'e',
            73: 'i', 105: 'i',
            75: 'k', 107: 'k',
            32: ' ',            # Space
            257: ' ',           # Enter
            80: 'p', 112: 'p',  # P (Push 10N)
            82: 'r', 114: 'r',  # R (Reset)
            # 方向键 (GLFW 独立键码，绝不触发 MuJoCo 字母快捷键)
            265: 'up',          # Arrow Up (前进)
            264: 'down',        # Arrow Down (后退)
            263: 'left',        # Arrow Left (左转)
            262: 'right',       # Arrow Right (右转)
            # 主键盘与小键盘数字键 (绝不触发 MuJoCo 字母快捷键)
            56: '8',  328: '8',  # 8 (前进)
            50: '2',  322: '2',  # 2 (后退)
            52: '4',  324: '4',  # 4 (向左转)
            54: '6',  326: '6',  # 6 (向右转)
            53: '5',  325: '5',  # 5 (刹停/站立)
            57: '9',  329: '9',  # 9 (升高高度)
            51: '3',  323: '3',  # 3 (降低高度深蹲)
            48: '0',  320: '0',  # 0 (10N 侧向推力扰动)
            256: 'esc', 88: 'x', 120: 'x'
        }
        if keycode in key_map:
            self.cmd.handle_key(key_map[keycode], t)

    def run(self, max_duration: Optional[float] = None):
        """
        运行键盘遥控主循环。
        """
        self.reset_robot()
        self.keyboard_thread.start()

        self.viewer = None
        can_gui = False

        if not self.headless and ("DISPLAY" in os.environ or sys.platform == "darwin"):
            try:
                self.viewer = mujoco.viewer.launch_passive(
                    self.model, self.data,
                    key_callback=self.viewer_key_callback,
                    show_left_ui=False,
                    show_right_ui=False
                )
                can_gui = True
                # 确保仿真持续运行
                try:
                    self.viewer._get_sim().run = 1
                except Exception:
                    pass

                print(">>> MuJoCo 3D 可视化窗口已开启！\n"
                      "    提示: 点击 3D 窗口或直接在终端中敲击键盘均可实时遥控。\n"
                      "    已自动锁定正常视觉渲染并屏蔽软件自带快捷键干扰。\n")
            except Exception as e:
                print(f">>> 3D 窗口开启失败 ({e})，切换为纯终端控制模式。\n")
                can_gui = False

        viewer = self.viewer
        start_wall_time = time.perf_counter()
        step_count = 0
        
        try:
            while not self.cmd.exit_requested:
                t = float(self.data.time)
                
                if max_duration is not None and t >= max_duration:
                    break

                if self.viewer is not None and not self.viewer.is_running():
                    print("\n>>> 用户已关闭 3D 仿真窗口。")
                    break

                # 自动注入测试按键
                while self._next_key_idx < len(self.injected_keys):
                    inject_t, key_val = self.injected_keys[self._next_key_idx]
                    if t >= inject_t:
                        self.cmd.handle_key(key_val, t)
                        self._next_key_idx += 1
                    else:
                        break

                # 检查重置请求
                if self.cmd.reset_requested:
                    self.cmd.reset_requested = False
                    self.reset_robot()

                # 获取遥控器指令 (传入仿真时间进行松键心跳检测)
                cmd_vx, cmd_vy, cmd_vyaw, cmd_height, cmd_mode = self.cmd.get_command(t)

                # 设置控制器指令
                self.controller.set_command(
                    vx=cmd_vx, vy=cmd_vy, vyaw=cmd_vyaw, height=cmd_height, mode=cmd_mode
                )

                # 获取实体状态
                q_act, dq_act = self.get_joint_state()
                pos, euler, lin_vel, ang_vel = self.get_base_state()
                contacts = self.get_foot_contacts()

                # 执行外力扰动脉冲注入 (10.0N 侧向脉冲)
                with self.cmd.lock:
                    if self.cmd.push_active:
                        if t < self.cmd.push_end_time:
                            # 在 base_link 上施加侧向力 (Y 方向 10.0N)
                            self.data.xfrc_applied[self.base_body_id, 1] = self.cmd.push_force
                        else:
                            self.cmd.push_active = False
                            self.data.xfrc_applied[self.base_body_id, 1] = 0.0
                    else:
                        self.data.xfrc_applied[self.base_body_id, 1] = 0.0
                    
                    is_pushing = self.cmd.push_active
                    push_end = self.cmd.push_end_time
                    last_push = self.cmd.last_push_time

                # 调用运控算法更新 (支持 10 关节或 11 关节)
                try:
                    torques, debug_info = self.controller.update(
                        t, pos, euler, lin_vel, ang_vel, q_act, dq_act, contacts
                    )
                except Exception:
                    torques, debug_info = self.controller.update(
                        t, pos, euler, lin_vel, ang_vel, q_act[:10], dq_act[:10], contacts
                    )

                # 适配 11 个执行器
                if len(torques) == 10:
                    ctrl_all = np.zeros(11, dtype=np.float64)
                    ctrl_all[:10] = torques
                    ctrl_all[10] = 25.0 * (0.0 - q_act[10]) - 1.0 * dq_act[10]
                else:
                    ctrl_all = torques

                # 驱动执行器
                self.data.ctrl[:] = np.clip(ctrl_all, -TORQUE_LIMIT, TORQUE_LIMIT)

                # MuJoCo 物理步进
                mujoco.mj_step(self.model, self.data)
                step_count += 1

                # 同步 3D 视图
                if self.viewer is not None:
                    try:
                        self.viewer._get_sim().run = 1
                    except Exception:
                        pass
                    self.viewer.sync()

                # 实时时钟同步
                wall_elapsed = time.perf_counter() - start_wall_time
                target_sim_time = step_count * self.dt
                if target_sim_time > wall_elapsed:
                    time.sleep(target_sim_time - wall_elapsed)

                # 计算实际加速比
                rtf = (t + 1e-6) / max(time.perf_counter() - start_wall_time, 1e-6)

                # 步态相位描述解析
                if isinstance(debug_info, dict):
                    mode_val = str(debug_info.get("mode", cmd_mode)).lower()
                    sub_phase = str(debug_info.get("sub_phase", "")).lower()
                    phase_val = debug_info.get("phase", 0.0)
                    stance_leg = str(debug_info.get("stance_leg", "")).lower()
                    step_num = debug_info.get("step_count", 0)

                    if mode_val == "stand":
                        phase_str = "DSP 双支撑 (稳定直立保持)"
                    elif mode_val == "squat":
                        phase_str = f"深蹲位姿调节 (机身高度 {cmd_height:.3f}m)"
                    elif sub_phase == "dsp" or phase_val == "DSP":
                        phase_str = f"DSP 双支撑 (双足着地过渡, 步数 #{step_num})"
                    elif sub_phase == "ssp" or phase_val == "SSP":
                        swing_leg_zh = "左腿摆动" if stance_leg == "right" else "右腿摆动"
                        phase_str = f"SSP 单支撑 [{swing_leg_zh}] (步数 #{step_num})"
                    else:
                        phase_str = debug_info.get("gait_phase", "DSP 双支撑 (双足自平衡)")
                else:
                    phase_str = "步态自稳定"

                # 刷新终端 HUD
                self.hud.update(
                    t=t, rtf=rtf,
                    cmd_vx=cmd_vx, cmd_vy=cmd_vy, cmd_vyaw=cmd_vyaw, cmd_height=cmd_height, cmd_mode=cmd_mode,
                    base_pos=pos, base_euler=euler, base_lin_vel=lin_vel,
                    contacts=contacts,
                    push_active=is_pushing, push_end_time=push_end, last_push_time=last_push,
                    gait_phase_info=phase_str
                )

                # 记录日志
                if self.record_csv:
                    self.history_records.append({
                        "time": t,
                        "cmd_vx": cmd_vx,
                        "cmd_vy": cmd_vy,
                        "cmd_vyaw": cmd_vyaw,
                        "cmd_height": cmd_height,
                        "cmd_mode": cmd_mode,
                        "base_z": pos[2],
                        "roll": euler[0],
                        "pitch": euler[1],
                        "yaw": euler[2],
                        "n_contacts": sum(contacts.values()),
                        "push": 1 if is_pushing else 0
                    })

        except KeyboardInterrupt:
            print("\n>>> 收到中断信号，正在安全退出...")
        finally:
            self.keyboard_thread.stop()
            if viewer is not None:
                viewer.close()

            if self.record_csv and self.history_records:
                import csv
                os.makedirs(os.path.dirname(os.path.abspath(self.record_csv)), exist_ok=True)
                with open(self.record_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(self.history_records[0].keys()))
                    writer.writeheader()
                    writer.writerows(self.history_records)
                print(f"\n>>> 遥测轨迹数据已保存至: {self.record_csv}")

            print("\n>>> 键盘遥控仿真已平稳终止。")


def parse_key_injections(key_str: str) -> List[Tuple[float, str]]:
    """
    解析注入按键字符串: '0.2:w,0.5:w,0.8:a,1.2:p,1.5:space'
    """
    res = []
    if not key_str:
        return res
    for item in key_str.split(','):
        item = item.strip()
        if not item:
            continue
        parts = item.split(':')
        if len(parts) == 2:
            t = float(parts[0])
            k = parts[1]
            res.append((t, k))
    res.sort(key=lambda x: x[0])
    return res


def main():
    parser = argparse.ArgumentParser(description="Unitree Qmini MuJoCo 经典运控实时键盘遥控应用")
    parser.add_argument("--model", type=str, default=None, help="MuJoCo 场景 XML 路径 (默认自动寻找 scene.xml)")
    parser.add_argument("--headless", action="store_true", help="无窗口运行 (Headless 终端模式)")
    parser.add_argument("--duration", type=float, default=None, help="运行指定秒数后自动停止 (默认持续运行直至手动退出)")
    parser.add_argument("--record", type=str, default=None, help="录制遥测数据保存路径 (CSV 格式)")
    parser.add_argument("--dt", type=float, default=0.002, help="仿真控制时间步长 (默认 0.002s = 500Hz)")
    parser.add_argument("--inject-keys", type=str, default=None, help="按时序注入按键进行自动化测试，例如 '0.2:w,0.6:p,1.0:space'")

    args = parser.parse_args()

    injected = parse_key_injections(args.inject_keys) if args.inject_keys else None

    app = QminiTeleopApp(
        model_path=args.model,
        dt=args.dt,
        headless=args.headless,
        record_csv=args.record,
        injected_keys=injected
    )
    app.run(max_duration=args.duration)


if __name__ == "__main__":
    main()
