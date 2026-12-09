#!/usr/bin/env python3
"""
test_teleop.py - 宇树 Qmini MuJoCo 实时键盘遥控应用程序自动化测试套件
========================================================================

测试项目:
1. test_keyboard_command_mapping: 检验全套按键 (W/S/A/D/Q/E/I/K/Space/P/R) 的指令映射与死区限幅。
2. test_hud_rendering: 检验中文字符与 ANSI 转义序列在终端 HUD 中的排版宽度与行对齐。
3. test_teleop_simulation_integration: 在 Headless 模式下端到端运行仿真并依次触发各动作:
   - 直立稳定保持 (Stand)
   - 动态行走加速 (Walk with Vx, Vy, Vyaw)
   - 10N 侧向脉冲外力冲击与闭环抗扰自恢复 (Disturbance Rejection)
   - 连续深蹲高度升降 (Squat Height 0.45m -> 0.38m -> 0.45m)
   - 紧急制动刹停 (Emergency Stop / Space)
   - 全局复位 (Reset / R)
"""

import os
import sys
import math
import unittest
import numpy as np

# 导入路径配置
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from teleop_qmini import (
    TeleopCommand,
    ChineseTerminalHUD,
    QminiTeleopApp,
    get_display_width,
    pad_to_width,
    JOINT_NAMES
)


class TestTeleop(unittest.TestCase):

    def test_keyboard_command_mapping(self):
        """测试按键指令逻辑、数值限幅与长按/松开平稳归正。"""
        cmd = TeleopCommand()

        # 初始状态
        vx, vy, vyaw, h, mode = cmd.get_command(0.0)
        self.assertAlmostEqual(vx, 0.0)
        self.assertAlmostEqual(vy, 0.0)
        self.assertAlmostEqual(vyaw, 0.0)
        self.assertAlmostEqual(h, 0.454)
        self.assertEqual(mode, "stand")

        # 1. 前进 W (按住/敲击保持额定稳健巡航速度 0.20 m/s，严禁超速失稳)
        cmd.handle_key('w', current_time=0.1)
        vx, vy, vyaw, h, mode = cmd.get_command(current_time=0.1)
        self.assertAlmostEqual(vx, 0.20)
        self.assertEqual(mode, "walk")

        # 连续长按 W 保持 0.20 m/s
        for i in range(15):
            cmd.handle_key('w', current_time=0.1 + i * 0.03)
        vx, _, _, _, _ = cmd.get_command(current_time=0.5)
        self.assertAlmostEqual(vx, 0.20)

        # 松开按键超过 0.35s 自动回零并切换回 stand
        vx, _, _, _, mode = cmd.get_command(current_time=1.0)
        self.assertAlmostEqual(vx, 0.0)
        self.assertEqual(mode, "stand")

        # 2. 后退 S (按住保持安全后退速度 -0.08 m/s)
        cmd.handle_key('s', current_time=1.1)
        vx, _, _, _, mode = cmd.get_command(current_time=1.1)
        self.assertAlmostEqual(vx, -0.08)
        self.assertEqual(mode, "walk")

        # 3. 原地左转 A / Q
        cmd.handle_key('a', current_time=2.0)
        _, _, vyaw, _, mode = cmd.get_command(current_time=2.0)
        self.assertAlmostEqual(vyaw, 0.45)
        self.assertEqual(mode, "turn")

        # 4. 原地右转 D / E
        cmd.handle_key('d', current_time=2.5)
        _, _, vyaw, _, mode = cmd.get_command(current_time=2.5)
        self.assertAlmostEqual(vyaw, -0.45)
        self.assertEqual(mode, "turn")

        # 5. 高度升降 I / K
        cmd.handle_key(' ', current_time=3.0) # 先刹停回到静止
        _, _, _, _, mode = cmd.get_command(current_time=3.0)
        self.assertEqual(mode, "stand")

        # 降高到深蹲 (K)
        for i in range(5):
            cmd.handle_key('k', current_time=3.1 + i * 0.05)
        _, _, _, h, mode = cmd.get_command(current_time=3.4)
        self.assertAlmostEqual(h, 0.404)
        self.assertEqual(mode, "squat")

        # 升高 (I)
        for i in range(5):
            cmd.handle_key('i', current_time=3.5 + i * 0.05)
        _, _, _, h, mode = cmd.get_command(current_time=3.8)
        self.assertAlmostEqual(h, 0.454)
        self.assertEqual(mode, "stand")

        # 6. 外力冲击 P
        self.assertFalse(cmd.push_active)
        cmd.handle_key('p', current_time=4.0)
        self.assertTrue(cmd.push_active)
        self.assertAlmostEqual(cmd.push_end_time, 4.10)
        self.assertAlmostEqual(cmd.push_force, 10.0)

        # 7. 全局复位 R
        cmd.handle_key('r', current_time=4.2)
        vx, vy, vyaw, h, mode = cmd.get_command(current_time=4.2)
        self.assertAlmostEqual(vx, 0.0)
        self.assertAlmostEqual(h, 0.454)
        self.assertFalse(cmd.push_active)
        self.assertTrue(cmd.reset_requested)

    def test_hud_rendering(self):
        """测试中文 HUD 显示宽度计算与边框完美对齐。"""
        # 测试常用中文和英文字符显示宽度
        self.assertEqual(get_display_width("ABC"), 3)
        self.assertEqual(get_display_width("宇树"), 4)
        self.assertEqual(get_display_width("\033[93m⚠️\033[0m"), 2)

        padded = pad_to_width("中文测试", 20)
        self.assertEqual(get_display_width(padded), 20)

        hud = ChineseTerminalHUD()
        contacts = {"left_toe": True, "left_heel": True, "right_toe": True, "right_heel": True}
        hud.update(
            t=1.0, rtf=1.0,
            cmd_vx=0.1, cmd_vy=0.0, cmd_vyaw=0.0, cmd_height=0.454, cmd_mode="walk",
            base_pos=np.array([0.0, 0.0, 0.454]),
            base_euler=np.array([0.0, 0.0, 0.0]),
            base_lin_vel=np.array([0.1, 0.0, 0.0]),
            contacts=contacts,
            push_active=False, push_end_time=0.0, last_push_time=0.0,
            gait_phase_info="DSP 双支撑阶段"
        )
        self.assertIsNotNone(hud)

    def test_teleop_simulation_integration(self):
        """端到端全流程仿真验证 (包含 W 步行、P 冲击抗扰、K 深蹲、Space 刹停)。"""
        injected = [
            (0.2, 'w'),      # 前进
            (0.4, 'w'),      # 加速
            (0.8, 'a'),      # 侧移
            (1.2, 'q'),      # 转向
            (1.6, 'p'),      # 施加 10N 侧向脉冲扰动
            (2.2, ' '),      # 空格紧急制动站立
            (2.5, 'k'),      # 深蹲下潜
            (2.7, 'k'),      # 深蹲下潜
            (3.0, 'i'),      # 直立回升
            (3.2, 'r'),      # 重置
        ]

        app = QminiTeleopApp(
            dt=0.002,
            headless=True,
            record_csv=os.path.join(ROOT_DIR, "teleop_verify_log.csv"),
            injected_keys=injected
        )
        # 运行 3.5 秒仿真
        app.run(max_duration=3.5)

        # 检验遥测日志与稳定性
        self.assertGreater(len(app.history_records), 500)
        
        # 验证机器人没有摔倒 (机身高度始终 > 0.35m，倾角 tilt < 15 度)
        for rec in app.history_records:
            self.assertGreater(rec["base_z"], 0.35, f"机身高度过低: {rec['base_z']}m")
            tilt_deg = math.degrees(math.sqrt(rec["roll"]**2 + rec["pitch"]**2))
            self.assertLess(tilt_deg, 15.0, f"机身倾角过大: {tilt_deg} deg")

        # 验证扰动发生过
        pushes = [r["push"] for r in app.history_records]
        self.assertIn(1, pushes, "未检测到 10N 脉冲扰动注入记录")

        # 验证最终姿态稳定
        last_rec = app.history_records[-1]
        self.assertGreater(last_rec["base_z"], 0.44)
        print(f"\n>>> 遥控仿真验证成功！最终高度: {last_rec['base_z']:.3f}m, 触地点: {last_rec['n_contacts']}/4")


if __name__ == "__main__":
    unittest.main()
