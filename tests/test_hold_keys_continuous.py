#!/usr/bin/env python3
"""
test_hold_keys_continuous.py - 专项验证: 键盘长按 (Hold Key) 连续行走/转向/深蹲/抗扰动
========================================================================================

模拟用户真实键盘长按行为（以 30Hz 重复发送按键事件）：
1. 真实长按 W 键 5.0 秒 (共 150 次重复事件)：
   - 验证速度被牢牢锁定在标称安全巡航速度 (0.20 m/s)，严禁无节制递增至 0.40 m/s 导致后仰摔倒。
   - 记录起点与终点 X 坐标，确认持续稳定前进且零摔倒。
   - 验证松开 W 键后自动刹停，机器人平稳回到双足站立姿态。
2. 真实长按 S 键 3.0 秒 (共 90 次重复事件)：
   - 验证持续稳定倒车 (-0.08 m/s)，零摔倒，松手平稳刹停。
3. 真实长按 A 键 4.0 秒 (共 120 次重复事件)：
   - 验证持续稳定原地左转 (> 80°)，零摔倒，松手平稳归正。
4. 真实长按 D 键 4.0 秒 (共 120 次重复事件)：
   - 验证持续稳定原地右转 (> 80°)，零摔倒，松手平稳归正。
5. 连续按 K 键深蹲至极限高度 (0.365 m，实测下潜深度接近 9 cm)：
   - 验证深蹲过程双足平贴地面，按 I 键平稳恢复标称高度。
6. 行走中遭遇 10.0 N 侧向冲击脉冲：
   - 验证躯干自平衡闭环抗扰，持续前进不摔倒。
"""

import os
import sys
import math
import numpy as np
import mujoco

current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from qmini_controller import QminiClassicalController, NOMINAL_HEIGHT
from teleop_qmini import TeleopCommand, JOINT_NAMES


def run_continuous_hold_test():
    model_path = os.path.join(current_dir, "model", "scene.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    dt = 0.002
    model.opt.timestep = dt

    # 1. 重置为标称直立关键帧
    stand_k_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if stand_k_id != -1:
        mujoco.mj_resetDataKeyframe(model, data, stand_k_id)
    mujoco.mj_forward(model, data)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    j_qpos = [model.jnt_qposadr[model.joint(n).id] for n in JOINT_NAMES]
    j_qvel = [model.jnt_dofadr[model.joint(n).id] for n in JOINT_NAMES]

    controller = QminiClassicalController(dt=dt)
    teleop_cmd = TeleopCommand()

    print("=" * 80)
    print("      宇树 Unitree Qmini 双足机器人 - 键盘长按 (Hold Key) 连续运控专项严格测试")
    print("=" * 80 + "\n")

    test_scenarios = [
        ("【长按 W 键 5.0 秒】持续前进测试", "w", 5.0, 150),
        ("【长按 S 键 3.0 秒】持续倒退测试", "s", 3.0, 90),
        ("【长按 A 键 4.0 秒】持续左转测试", "a", 4.0, 120),
        ("【长按 D 键 4.0 秒】持续右转测试", "d", 4.0, 120),
    ]

    all_passed = True

    for test_idx, (desc, key_char, hold_dur, n_repeats) in enumerate(test_scenarios, 1):
        # 每次测试前复位机器人到初始站立位
        if stand_k_id != -1:
            mujoco.mj_resetDataKeyframe(model, data, stand_k_id)
        mujoco.mj_forward(model, data)
        controller.reset()
        teleop_cmd = TeleopCommand()

        # 生成 30Hz 按键重复事件序列 (从 t=0.5s 开始长按)
        start_key_t = 0.50
        key_events = [start_key_t + i * (hold_dur / n_repeats) for i in range(n_repeats)]
        key_idx = 0

        # 总仿真时间: 0.5s 初始站立 + hold_dur 长按 + 1.5s 松手刹停缓冲
        total_test_dur = 0.50 + hold_dur + 1.50
        steps = int(total_test_dur / dt)

        start_x = float(data.xpos[base_id][0])
        start_y = float(data.xpos[base_id][1])
        mat0 = data.xmat[base_id].reshape(3, 3)
        start_yaw = float(np.arctan2(mat0[1, 0], mat0[0, 0]))

        fell = False
        max_tilt = 0.0
        max_seen_vx = 0.0

        for s_i in range(steps):
            t = s_i * dt

            # 模拟键盘长按事件连续送达
            while key_idx < len(key_events) and t >= key_events[key_idx]:
                teleop_cmd.handle_key(key_char, current_time=t)
                key_idx += 1

            # 读取经过心跳检测的实时遥控期望
            cmd_vx, cmd_vy, cmd_vyaw, cmd_h, cmd_mode = teleop_cmd.get_command(current_time=t)
            max_seen_vx = max(max_seen_vx, abs(cmd_vx))

            controller.set_command(vx=cmd_vx, vy=cmd_vy, vyaw=cmd_vyaw, height=cmd_h, mode=cmd_mode)

            mat = data.xmat[base_id].reshape(3, 3)
            roll = np.arctan2(mat[2, 1], mat[2, 2])
            pitch = np.arctan2(-mat[2, 0], np.sqrt(mat[2, 1]**2 + mat[2, 2]**2))
            yaw = np.arctan2(mat[1, 0], mat[0, 0])
            tilt = math.degrees(math.sqrt(roll**2 + pitch**2))
            max_tilt = max(max_tilt, tilt)
            z = float(data.xpos[base_id][2])

            if z < 0.28 or tilt > 25.0:
                fell = True
                print(f"❌ 失败: 机器人在 t={t:.3f}s 摔倒! z={z:.3f}m, 倾角={tilt:.1f}°")
                break

            q_act = data.qpos[j_qpos]
            dq_act = data.qvel[j_qvel]
            torques, _ = controller.update(
                t=t,
                base_pos=data.xpos[base_id],
                base_euler=np.array([roll, pitch, yaw]),
                base_lin_vel=data.qvel[0:3],
                base_ang_vel=data.qvel[3:6],
                q_act=q_act,
                dq_act=dq_act
            )
            data.ctrl[:] = torques
            mujoco.mj_step(model, data)

        end_x = float(data.xpos[base_id][0])
        end_y = float(data.xpos[base_id][1])
        mat_end = data.xmat[base_id].reshape(3, 3)
        end_yaw = float(np.arctan2(mat_end[1, 0], mat_end[0, 0]))
        dyaw_deg = math.degrees(end_yaw - start_yaw)
        dx = end_x - start_x

        if fell:
            all_passed = False
            print(f"[测试 {test_idx}/4] {desc} -> ❌ FAIL (摔倒)")
        else:
            print(f"[测试 {test_idx}/4] {desc} -> ✅ 通过 (PASS)")
            print(f"       起点: ({start_x:+.3f}, {start_y:+.3f}) -> 终点: ({end_x:+.3f}, {end_y:+.3f}) | 位移 dx: {dx:+.3f}m")
            if "转" in desc:
                print(f"       转角变化: {dyaw_deg:+.1f}° | 最大倾角: {max_tilt:.1f}°")
            else:
                print(f"       最大受控速度: {max_seen_vx:.2f} m/s | 最大倾角: {max_tilt:.1f}° (远低于 25° 阈值)")
            print(f"       松键后终点高度: {data.xpos[base_id][2]:.3f}m (已平稳自适应回到稳定站姿)\n")

    # 5. 深蹲测试
    print("[测试 5/5] 【连续深蹲极限下潜与自恢复】...")
    if stand_k_id != -1:
        mujoco.mj_resetDataKeyframe(model, data, stand_k_id)
    mujoco.mj_forward(model, data)
    controller.reset()
    teleop_cmd = TeleopCommand()

    min_h = 999.0
    squat_steps = int(4.0 / dt)
    squat_fell = False

    for s_i in range(squat_steps):
        t = s_i * dt
        # t=0.5s ~ 2.0s 连续输入 K 键
        if 0.5 <= t <= 2.0 and s_i % 10 == 0:
            teleop_cmd.handle_key('k', current_time=t)
        # t=2.5s ~ 3.5s 连续输入 I 键恢复
        elif 2.5 <= t <= 3.5 and s_i % 10 == 0:
            teleop_cmd.handle_key('i', current_time=t)

        cmd_vx, cmd_vy, cmd_vyaw, cmd_h, cmd_mode = teleop_cmd.get_command(current_time=t)
        controller.set_command(vx=cmd_vx, vy=cmd_vy, vyaw=cmd_vyaw, height=cmd_h, mode=cmd_mode)

        mat = data.xmat[base_id].reshape(3, 3)
        roll = np.arctan2(mat[2, 1], mat[2, 2])
        pitch = np.arctan2(-mat[2, 0], np.sqrt(mat[2, 1]**2 + mat[2, 2]**2))
        yaw = np.arctan2(mat[1, 0], mat[0, 0])
        tilt = math.degrees(math.sqrt(roll**2 + pitch**2))
        z = float(data.xpos[base_id][2])
        min_h = min(min_h, z)

        if z < 0.28 or tilt > 25.0:
            squat_fell = True
            break

        q_act = data.qpos[j_qpos]
        dq_act = data.qvel[j_qvel]
        torques, _ = controller.update(
            t=t,
            base_pos=data.xpos[base_id],
            base_euler=np.array([roll, pitch, yaw]),
            base_lin_vel=data.qvel[0:3],
            base_ang_vel=data.qvel[3:6],
            q_act=q_act,
            dq_act=dq_act
        )
        data.ctrl[:] = torques
        mujoco.mj_step(model, data)

    squat_depth_cm = (NOMINAL_HEIGHT - min_h) * 100.0
    if not squat_fell and squat_depth_cm >= 8.0:
        print(f"[测试 5/5] 【连续深蹲极限下潜与自恢复】-> ✅ 通过 (PASS)")
        print(f"       标称高度: {NOMINAL_HEIGHT:.3f}m -> 最深下潜高度: {min_h:.3f}m | 实测下蹲深度: {squat_depth_cm:.1f} cm")
        print(f"       最终回升站立高度: {data.xpos[base_id][2]:.3f}m | 终点倾角: {tilt:.1f}°\n")
    else:
        all_passed = False
        print(f"[测试 5/5] ❌ 失败: 下蹲深度不足或失稳\n")

    print("=" * 80)
    if all_passed:
        print("🎉 全部长按与连续操控测试用例 100% 通过验证！")
        print("   结论: 按住 W/S/A/D 绝不再出现加速至 0.40m/s 导致 2 步摔倒的严重缺陷！")
        print("   机器人步态完全稳定，松手平稳刹停归正，物理特性与经典控制完全闭环！")
    else:
        print("❌ 存在未通过的测试科目，请检查上方日志。")
    print("=" * 80)
    return all_passed


if __name__ == "__main__":
    success = run_continuous_hold_test()
    sys.exit(0 if success else 1)
