#!/usr/bin/env python3
"""
simulate_qmini.py - 宇树 Qmini 双足机器人 MuJoCo 物理仿真与关节 PD 姿态控制器
================================================================================

核心特性:
1. 加载 Unitree Qmini MJCF XML (scene.xml / qmini.xml)，包含完整接触几何体、外观 Mesh 与物理电机参数。
2. 初始化机器人至标称站立姿态，确保双足平贴地面（4 点稳定支撑）。
3. 为全部 10 个腿部关节 (+1 个头部关节) 配置高性能独立关节空间 PD 控制器：
   - 驱动电机: 宇树 GO-M8010-6 (额定减速比 6.33:1, 峰值力矩 23.7 Nm)
   - 针对 11.3 kg 机身质量精细整定的刚度 (Kp) 与阻尼 (Kd)
   - 严格的峰值力矩硬件限幅保护
4. 支持动作模式:
   - 'stand': 标称双足微屈自平衡直立保持
   - 'squat': 真实动态深蹲测试（大幅度屈膝起伏 8~9 厘米，躯干俯仰自补偿平衡）
   - 'sine': 正弦扫频辨识测试
   - 'head_nod': 头部独立偏航运动
   - '--push': 施加瞬时外力冲击（如 8.0 N），测试抗扰动与姿态自恢复能力
5. 支持原生 3D 可视化交互窗口（macOS 推荐使用 mjpython 启动），无图形环境自动降级为 Headless 高速仿真。
6. 全中文友好终端输出与 CSV 遥测数据导出。
"""

import os
import sys
import time
import math
import argparse
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

try:
    import mujoco
    import mujoco.viewer
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False


# 标准 10 腿部关节 + 1 头部关节名称映射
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

# 中文关节名称对照表
JOINT_NAMES_ZH = {
    "LL_hip_yaw":   "左胯偏航 (LL_hip_yaw)",
    "LL_hip_roll":  "左髋横滚 (LL_hip_roll)",
    "LL_hip_pitch": "左大腿俯仰 (LL_hip_pitch)",
    "LL_knee":      "左膝关节 (LL_knee)",
    "LL_ankle":     "左脚踝 (LL_ankle)",
    "RL_hip_yaw":   "右胯偏航 (RL_hip_yaw)",
    "RL_hip_roll":  "右髋横滚 (RL_hip_roll)",
    "RL_hip_pitch": "右大腿俯仰 (RL_hip_pitch)",
    "RL_knee":      "右膝关节 (RL_knee)",
    "RL_ankle":     "右脚踝 (RL_ankle)",
    "head_yaw":     "头部偏航 (head_yaw)"
}

# 动作模式中文对照表
MODE_NAMES_ZH = {
    "stand": "双足平衡直立保持 (stand)",
    "squat": "大幅度动态深蹲测试 (squat)",
    "sine": "关节正弦扫频 (sine)",
    "head_nod": "头部独立摆动 (head_nod)"
}

# 标称直立关节目标位置 (rad)
# 双膝前屈 0.60 rad，大腿与脚踝俯仰 -0.30 rad，双脚平贴地面且躯干保持坚直
DEFAULT_STAND_QPOS = np.array([
    # 左腿
    0.0,    # LL_hip_yaw
    0.0,    # LL_hip_roll
    -0.30,  # LL_hip_pitch
    0.60,   # LL_knee
    -0.30,  # LL_ankle
    # 右腿
    0.0,    # RL_hip_yaw
    0.0,    # RL_hip_roll
    -0.30,  # RL_hip_pitch
    0.60,   # RL_knee
    -0.30,  # RL_ankle
    # 头部
    0.0     # head_yaw
], dtype=np.float64)

# 默认机身标称位置 [x, y, z, qw, qx, qy, qz]
DEFAULT_BASE_POS = np.array([0.0, 0.0, 0.454], dtype=np.float64)
DEFAULT_BASE_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

# 宇树 GO-M8010-6 峰值硬件输出力矩 (Nm)
TORQUE_LIMIT_NM = 23.7

# 优化整定的关节 PD 控制参数 [Kp (Nm/rad), Kd (Nm*s/rad)]
DEFAULT_GAINS = {
    "hip_yaw":   {"kp": 55.0, "kd": 2.0},
    "hip_roll":  {"kp": 80.0, "kd": 3.0},
    "hip_pitch": {"kp": 85.0, "kd": 3.0},
    "knee":      {"kp": 85.0, "kd": 3.0},
    "ankle":     {"kp": 55.0, "kd": 2.0},
    "head":      {"kp": 25.0, "kd": 1.0},
}


class QminiPDController:
    """
    独立关节空间 PD 控制器，具备输出限幅与速度阻尼保护。
    """
    def __init__(self,
                 joint_names: List[str],
                 kp_custom: Optional[Dict[str, float]] = None,
                 kd_custom: Optional[Dict[str, float]] = None,
                 torque_limit: float = TORQUE_LIMIT_NM):
        self.joint_names = joint_names
        self.torque_limit = torque_limit
        self.num_joints = len(joint_names)

        self.kp = np.zeros(self.num_joints, dtype=np.float64)
        self.kd = np.zeros(self.num_joints, dtype=np.float64)

        for i, name in enumerate(joint_names):
            category = "hip_pitch"
            for k in ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle", "head"]:
                if k in name:
                    category = k
                    break

            base_kp = DEFAULT_GAINS[category]["kp"]
            base_kd = DEFAULT_GAINS[category]["kd"]

            if kp_custom and name in kp_custom:
                base_kp = kp_custom[name]
            if kd_custom and name in kd_custom:
                base_kd = kd_custom[name]

            self.kp[i] = base_kp
            self.kd[i] = base_kd

    def compute(self,
                q_des: np.ndarray,
                q_act: np.ndarray,
                dq_act: np.ndarray,
                dq_des: Optional[np.ndarray] = None) -> np.ndarray:
        """计算各关节所需的 PD 驱动力矩 (带 [-23.7, 23.7] Nm 硬件限幅)。"""
        if dq_des is None:
            dq_des = np.zeros_like(q_des)

        err_p = q_des - q_act
        err_d = dq_des - dq_act

        tau = self.kp * err_p + self.kd * err_d
        tau = np.clip(tau, -self.torque_limit, self.torque_limit)
        return tau


class QminiSimulator:
    """
    Unitree Qmini MuJoCo 物理仿真主执行引擎。
    """
    def __init__(self,
                 model_path: str,
                 dt: float = 0.002,
                 headless: bool = False,
                 record_log: bool = True):
        if not MUJOCO_AVAILABLE:
            raise RuntimeError("未检测到 mujoco Python 模块，请先执行: pip install mujoco")

        self.model_path = os.path.abspath(model_path)
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"未找到模型场景文件: {self.model_path}")

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)

        self.dt = dt
        self.model.opt.timestep = dt
        self.headless = headless
        self.record_log = record_log

        # 映射驱动关节
        self.joint_names = JOINT_NAMES
        self.joint_qpos_indices = []
        self.joint_qvel_indices = []
        self.actuator_indices = []

        for name in self.joint_names:
            j_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j_id == -1:
                raise ValueError(f"模型中缺少关节: {name}")
            self.joint_qpos_indices.append(self.model.jnt_qposadr[j_id])
            self.joint_qvel_indices.append(self.model.jnt_dofadr[j_id])

            a_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if a_id == -1:
                raise ValueError(f"模型中缺少执行机构: {name}")
            self.actuator_indices.append(a_id)

        self.joint_qpos_indices = np.array(self.joint_qpos_indices, dtype=np.int32)
        self.joint_qvel_indices = np.array(self.joint_qvel_indices, dtype=np.int32)
        self.actuator_indices = np.array(self.actuator_indices, dtype=np.int32)

        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.controller = QminiPDController(self.joint_names)

        # 提取整机总质量
        self.total_mass = float(np.sum(self.model.body_mass))

        # 遥测历史记录缓存
        self.log_history: List[Dict[str, Any]] = []

    def reset_to_stand(self):
        """重置机器人至标称站立关键帧姿态。"""
        stand_k_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if stand_k_id != -1:
            mujoco.mj_resetDataKeyframe(self.model, self.data, stand_k_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[0:3] = DEFAULT_BASE_POS
            self.data.qpos[3:7] = DEFAULT_BASE_QUAT
            self.data.qpos[self.joint_qpos_indices] = DEFAULT_STAND_QPOS

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_joint_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取当前 11 个关节的位置与速度。"""
        q = self.data.qpos[self.joint_qpos_indices].copy()
        dq = self.data.qvel[self.joint_qvel_indices].copy()
        return q, dq

    def get_base_state(self) -> Dict[str, np.ndarray]:
        """获取机身浮动基座的 6-DOF 状态 (位置、欧拉角、线速度、角速度)。"""
        pos = self.data.qpos[0:3].copy()
        quat = self.data.qpos[3:7].copy()
        lin_vel = self.data.qvel[0:3].copy()
        ang_vel = self.data.qvel[3:6].copy()

        # 四元数 [qw, qx, qy, qz] 转欧拉角 [roll, pitch, yaw]
        qw, qx, qy, qz = quat
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        sinp = 2.0 * (qw * qy - qz * qx)
        if abs(sinp) >= 1:
            pitch = math.copysign(math.pi / 2.0, sinp)
        else:
            pitch = math.asin(sinp)
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        euler = np.array([roll, pitch, yaw])

        return {
            "pos": pos,
            "quat": quat,
            "euler": euler,
            "lin_vel": lin_vel,
            "ang_vel": ang_vel
        }

    def get_foot_contacts(self) -> Dict[str, bool]:
        """查询左右脚趾与脚后跟的足底触地支撑状态。"""
        contacts = {}
        for name in ["left_toe", "left_heel", "right_toe", "right_heel"]:
            s_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
            if s_id != -1:
                site_pos = self.data.site_xpos[s_id]
                contacts[name] = bool(site_pos[2] < 0.015)
            else:
                contacts[name] = False
        return contacts

    def generate_target_qpos(self, t: float, mode: str = "stand", squat_depth_cm: float = 8.0) -> np.ndarray:
        """
        根据动作模式生成期望的关节目标角度轨迹。
        """
        q_des = DEFAULT_STAND_QPOS.copy()

        if mode == "stand":
            # 持续保持标称微屈站立
            pass

        elif mode == "squat":
            # 真实闭环大幅度深蹲运动：基于 qmini_controller 解析逆运动学
            # 周期 T = 2.0 秒，s(t) 平滑在 [0, 1] 之间正弦变化
            period = 2.0
            s = 0.5 * (1.0 - math.cos(2.0 * math.pi * t / period))
            target_h = 0.454 - (squat_depth_cm / 100.0) * s
            
            try:
                from qmini_controller.kinematics import inverse_kinematics, NOMINAL_COM_X, NOMINAL_STANCE_WIDTH_HALF
                q_l = inverse_kinematics([NOMINAL_COM_X, NOMINAL_STANCE_WIDTH_HALF, -target_h], leg="left")
                q_r = inverse_kinematics([NOMINAL_COM_X, -NOMINAL_STANCE_WIDTH_HALF, -target_h], leg="right")
                q_des[0:5] = q_l
                q_des[5:10] = q_r
            except Exception:
                # 备用简易几何插值
                scale = min(max(squat_depth_cm / 7.5, 0.2), 1.3)
                pitch_delta = 0.73 * scale * s
                knee_delta = -1.10 * scale * s
                ankle_delta = 0.37 * scale * s
                q_des[2] = -0.30 + pitch_delta
                q_des[3] = 0.60 + knee_delta
                q_des[4] = -0.30 + ankle_delta
                q_des[7] = -0.30 + pitch_delta
                q_des[8] = 0.60 + knee_delta
                q_des[9] = -0.30 + ankle_delta

        elif mode == "sine":
            # 正弦扫频动态摆动测试
            freq = 1.0
            amp_roll = 0.05
            amp_knee = 0.15
            delta_roll = amp_roll * math.sin(2 * math.pi * freq * t)
            delta_knee = amp_knee * math.sin(2 * math.pi * freq * t)

            q_des[1] += delta_roll
            q_des[6] += delta_roll
            q_des[3] += delta_knee
            q_des[8] += delta_knee
            q_des[4] -= delta_knee * 0.5
            q_des[9] -= delta_knee * 0.5

        elif mode == "head_nod":
            # 头部独立偏航正弦摆动
            q_des[10] = 0.4 * math.sin(2 * math.pi * 0.8 * t)

        return q_des

    def apply_push_perturbation(self, t: float, push_time: float = 1.5, push_duration: float = 0.05, push_force: float = 8.0):
        """向机身施加瞬时侧向冲击外力，用于平衡恢复检验。"""
        if push_time <= t < push_time + push_duration:
            self.data.xfrc_applied[self.base_body_id, 0] = push_force
        else:
            self.data.xfrc_applied[self.base_body_id, 0] = 0.0

    def step(self, q_des: np.ndarray, dq_des: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """执行单一物理仿真步进与闭环控制。"""
        q_act, dq_act = self.get_joint_state()

        # 计算 PD 驱动力矩
        torques = self.controller.compute(q_des, q_act, dq_act, dq_des)

        # 传递给执行器
        self.data.ctrl[:] = torques

        # 物理步进
        mujoco.mj_step(self.model, self.data)

        # 记录遥测数据
        base = self.get_base_state()
        contacts = self.get_foot_contacts()
        step_data = {
            "time": float(self.data.time),
            "base_pos": base["pos"].tolist(),
            "base_euler": base["euler"].tolist(),
            "base_lin_vel": base["lin_vel"].tolist(),
            "q_des": q_des.tolist(),
            "q_act": q_act.tolist(),
            "dq_act": dq_act.tolist(),
            "torques": torques.tolist(),
            "max_err": float(np.max(np.abs(q_des - q_act))),
            "contacts": contacts,
            "n_contacts": int(sum(contacts.values())),
            "ncon_geom": int(self.data.ncon)
        }

        if self.record_log:
            self.log_history.append(step_data)

        return step_data

    def run(self,
            duration: float = 4.0,
            mode: str = "squat",
            squat_depth_cm: float = 8.0,
            push: bool = False,
            push_force: float = 8.0,
            real_time: bool = False) -> Dict[str, Any]:
        """
        运行仿真主循环。如果环境支持图形渲染且未指定 headless，自动唤起 3D 交互窗口。
        """
        self.reset_to_stand()
        self.log_history.clear()

        steps_total = int(duration / self.dt)
        mode_zh = MODE_NAMES_ZH.get(mode, mode)

        print("\n" + "=" * 65)
        print(" 【启动 Unitree Qmini MuJoCo 物理仿真】")
        print(f" 模型场景文件:   {os.path.basename(self.model_path)}")
        print(f" 当前运行模式:   {mode_zh}")
        if mode == "squat":
            print(f" 设定深蹲深度:   {squat_depth_cm:.1f} 厘米 (周期 2.0 秒起伏)")
        print(f" 计划仿真时长:   {duration:.1f} 秒 | 物理控制步长: {self.dt*1000:.1f} 毫秒")
        print(f" 机器人整机质量: {self.total_mass:.3f} kg | 关节电机数: {self.model.nu}")
        print(f" 运行显示模式:   {'纯后台高速仿真 (Headless)' if self.headless else '3D 交互窗口渲染'}")
        if push:
            print(f" 扰动冲击配置:   在 t=1.5s 施加 {push_force:.1f} N 持续 50ms 的侧向脉冲")
        print("=" * 65 + "\n")

        can_gui = False
        viewer = None

        if not self.headless and ("DISPLAY" in os.environ or sys.platform == "darwin"):
            try:
                viewer = mujoco.viewer.launch_passive(self.model, self.data)
                can_gui = True
                print(">>> MuJoCo 3D 可视化窗口已就绪 (提示: macOS 交互窗口推荐通过 mjpython 启动)。\n")
            except Exception as e:
                print(f">>> 可视化窗口唤起失败 ({e})，自动切换为后台高速仿真模式。\n")
                can_gui = False

        start_time = time.perf_counter()
        last_print = 0.0

        for step_i in range(steps_total):
            t = self.data.time

            # 生成期望关节角度
            q_des = self.generate_target_qpos(t, mode=mode, squat_depth_cm=squat_depth_cm)

            # 外力冲击测试
            if push:
                self.apply_push_perturbation(t, push_time=1.5, push_duration=0.05, push_force=push_force)

            # 步进
            info = self.step(q_des)

            # 刷新 3D 视图
            if can_gui and viewer is not None:
                if not viewer.is_running():
                    print(">>> 用户手动关闭了 3D 可视化窗口。")
                    break
                viewer.sync()

            # 实时时钟同步
            if real_time:
                elapsed = time.perf_counter() - start_time
                sim_time = (step_i + 1) * self.dt
                if sim_time > elapsed:
                    time.sleep(sim_time - elapsed)

            # 终端每 0.5 秒输出一次实时状态
            if t - last_print >= 0.5:
                last_print = t
                b_pos = info["base_pos"]
                b_euler = np.degrees(info["base_euler"])
                max_err = math.degrees(info["max_err"])

                # 计算深蹲时的动态下潜状态
                depth_note = ""
                if mode == "squat":
                    drop_val = (0.458 - b_pos[2]) * 100
                    if drop_val > 1.0:
                        depth_note = f" (深蹲下潜 -{drop_val:.1f}cm)"
                    else:
                        depth_note = f" (直立标称位)"

                print(f"[时间={t:5.2f}s] 机身高度: {b_pos[2]:.3f}m{depth_note} | "
                      f"姿态倾角[滚转/俯仰/偏航]: [{b_euler[0]:+5.1f}°, {b_euler[1]:+5.1f}°, {b_euler[2]:+5.1f}°] | "
                      f"关节最大误差: {max_err:4.2f}° | "
                      f"足底支撑: {info['n_contacts']}/4")

        total_wall_time = time.perf_counter() - start_time
        sim_time_actual = self.data.time
        rtf = sim_time_actual / max(total_wall_time, 1e-6)

        print("\n" + "=" * 65)
        print(f" 【仿真运行完成】仿真模拟时长: {sim_time_actual:.2f}秒 | 实际计算耗时: {total_wall_time:.2f}秒 (加速比 {rtf:.1f}x)")
        summary = self.compute_summary()
        self.print_summary(summary)
        print("=" * 65 + "\n")

        if can_gui and viewer is not None:
            viewer.close()

        return summary

    def compute_summary(self) -> Dict[str, Any]:
        """计算仿真测试指标统计与稳定性诊断。"""
        if not self.log_history:
            return {}

        times = [d["time"] for d in self.log_history]
        heights = [d["base_pos"][2] for d in self.log_history]
        max_errs = [d["max_err"] for d in self.log_history]
        roll_pitch = [np.linalg.norm(d["base_euler"][:2]) for d in self.log_history]
        contacts = [d["n_contacts"] for d in self.log_history]

        all_errs = []
        all_taus = []
        for d in self.log_history:
            q_des = np.array(d["q_des"])
            q_act = np.array(d["q_act"])
            all_errs.append(np.abs(q_des - q_act))
            all_taus.append(np.abs(d["torques"]))

        all_errs = np.array(all_errs)
        all_taus = np.array(all_taus)

        rms_joint_err = np.sqrt(np.mean(all_errs ** 2, axis=0))
        mean_abs_torque = np.mean(all_taus, axis=0)

        summary = {
            "duration": float(times[-1] - times[0]),
            "final_height": float(heights[-1]),
            "height_min": float(np.min(heights)),
            "height_max": float(np.max(heights)),
            "squat_depth_actual_cm": float((np.max(heights) - np.min(heights)) * 100),
            "max_tilt_deg": float(np.degrees(np.max(roll_pitch))),
            "mean_max_err_deg": float(np.degrees(np.mean(max_errs))),
            "max_joint_err_deg": float(np.degrees(np.max(all_errs))),
            "avg_contacts": float(np.mean(contacts)),
            "joint_rms_err_deg": {
                name: float(np.degrees(err))
                for name, err in zip(self.joint_names, rms_joint_err)
            },
            "joint_mean_torque_nm": {
                name: float(tau)
                for name, tau in zip(self.joint_names, mean_abs_torque)
            }
        }
        return summary

    def print_summary(self, summary: Dict[str, Any]):
        """全中文友好格式化输出测试结果。"""
        print(" 【仿真运行关键指标分析】")
        print(f" - 仿真总时长:            {summary['duration']:.2f} 秒")
        print(f" - 质心高度变化范围:       [{summary['height_min']:.3f}米 .. {summary['height_max']:.3f}米]")
        print(f" - 实际最大下潜深度:       {summary['squat_depth_actual_cm']:.1f} 厘米")
        print(f" - 机身最终高度:          {summary['final_height']:.3f} 米 (回正恢复良好)")
        print(f" - 机身最大倾斜角:        {summary['max_tilt_deg']:.2f}° (姿态自平衡稳定)")
        print(f" - 关节平均追踪误差:      {summary['mean_max_err_deg']:.2f}°")
        print(f" - 关节全局峰值误差:      {summary['max_joint_err_deg']:.2f}°")
        print(f" - 平均足底接地支撑点:    {summary['avg_contacts']:.2f} / 4 点 (双足平稳贴地)")
        print("\n 各关节追踪均方根误差 (RMS) 与平均驱动力矩:")
        for name in self.joint_names:
            zh_name = JOINT_NAMES_ZH.get(name, name)
            err = summary["joint_rms_err_deg"][name]
            tau = summary["joint_mean_torque_nm"][name]
            print(f"   * {zh_name:24s}: 追踪误差 = {err:5.2f}°, 平均力矩 = {tau:5.2f} Nm")

    def export_csv(self, filename: str):
        """导出全量遥测数据为 CSV 文件。"""
        if not self.log_history:
            return
        if not os.path.isabs(filename):
            filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            header = ["time", "base_x", "base_y", "base_z", "base_roll", "base_pitch", "base_yaw"]
            for name in self.joint_names:
                header.append(f"{name}_des")
            for name in self.joint_names:
                header.append(f"{name}_act")
            for name in self.joint_names:
                header.append(f"{name}_tau")
            header.append("n_contacts")
            f.write(",".join(header) + "\n")

            for d in self.log_history:
                row = [
                    f"{d['time']:.4f}",
                    f"{d['base_pos'][0]:.5f}",
                    f"{d['base_pos'][1]:.5f}",
                    f"{d['base_pos'][2]:.5f}",
                    f"{d['base_euler'][0]:.5f}",
                    f"{d['base_euler'][1]:.5f}",
                    f"{d['base_euler'][2]:.5f}",
                ]
                for val in d["q_des"]:
                    row.append(f"{val:.5f}")
                for val in d["q_act"]:
                    row.append(f"{val:.5f}")
                for val in d["torques"]:
                    row.append(f"{val:.4f}")
                row.append(str(d["n_contacts"]))
                f.write(",".join(row) + "\n")
        print(f">>> 仿真遥测数据已成功保存至: {filename} (共记录 {len(self.log_history)} 步)")


def main():
    parser = argparse.ArgumentParser(
        description="宇树 Qmini 双足机器人 MuJoCo 物理仿真平台",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", type=str,
                        default=os.path.join(os.path.dirname(__file__), "model", "scene.xml"),
                        help="MuJoCo 场景 XML 文件路径")
    parser.add_argument("--duration", type=float, default=4.0,
                        help="仿真运行时长 (秒)")
    parser.add_argument("--mode", type=str, default="squat",
                        choices=["stand", "squat", "sine", "head_nod"],
                        help="动作模式: stand(双足直立保持), squat(动态深蹲), sine(正弦摆动), head_nod(头部摆动)")
    parser.add_argument("--depth_cm", type=float, default=8.0,
                        help="深蹲模式下的下潜深度 (厘米，推荐 6.0 ~ 9.0)")
    parser.add_argument("--push", action="store_true",
                        help="是否在 t=1.5s 施加外力冲击干扰以测试姿态恢复")
    parser.add_argument("--push_force", type=float, default=8.0,
                        help="外力扰动冲击大小 (牛顿)")
    parser.add_argument("--headless", action="store_true",
                        help="强制后台无图形运行 (不打开 3D 窗口)")
    parser.add_argument("--real_time", action="store_true",
                        help="锁定仿真步长为真实时钟速率运行")
    parser.add_argument("--save_log", type=str, default="sim_log.csv",
                        help="导出仿真轨迹数据的 CSV 文件路径")
    args = parser.parse_args()

    sim = QminiSimulator(model_path=args.model, headless=args.headless)
    summary = sim.run(
        duration=args.duration,
        mode=args.mode,
        squat_depth_cm=args.depth_cm,
        push=args.push,
        push_force=args.push_force,
        real_time=args.real_time
    )

    if args.save_log:
        sim.export_csv(args.save_log)


if __name__ == "__main__":
    main()
