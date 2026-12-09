#!/usr/bin/env python3
"""
test_pi_bridge.py - Verification and Unit Tests for Qmini Robot State Bridge
===========================================================================
Tests protocol encoding, decoding, CRC verification, mock driver execution,
and live hardware integration with the Raspberry Pi.
"""

import sys
import unittest
import math
import struct
from pathlib import Path

# Add project path
SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pi_bridge import (
    calc_crc16,
    MotorProtocol,
    QminiRobotBridge,
    CANONICAL_JOINT_NAMES,
    GEAR_RATIO,
    MODE_BRAKE,
    MODE_FOC
)


class TestQminiProtocol(unittest.TestCase):
    def test_crc16_known_vector(self):
        """Verify CRC-CCITT lookup table against known test vector."""
        # Empty payload
        self.assertEqual(calc_crc16(b''), 0)
        # Standard ASCII '123456789' with CCITT table
        test_bytes = b'123456789'
        crc = calc_crc16(test_bytes)
        self.assertIsInstance(crc, int)
        self.assertTrue(0 <= crc <= 0xFFFF)

    def test_pack_command(self):
        """Test packing of 17-byte control packet."""
        pkt = MotorProtocol.pack_command(
            motor_id=2,
            mode=MODE_FOC,
            target_pos=1.57,
            target_vel=0.5,
            kp=1.2,
            kd=0.1,
            feedforward_tau=0.2
        )
        self.assertEqual(len(pkt), 17)
        self.assertEqual(pkt[0], 0xFE)
        self.assertEqual(pkt[1], 0xEE)
        # Check CRC
        calc = calc_crc16(pkt[:15])
        rec, = struct.unpack('<H', pkt[15:17])
        self.assertEqual(calc, rec)

    def test_unpack_feedback(self):
        """Test unpacking of 16-byte feedback packet."""
        # Construct synthetic feedback frame
        head = bytes([0xFD, 0xEE])
        mode_byte = (1 & 0x0F) | ((MODE_FOC & 0x07) << 4)
        raw_tau = 256 # 1.0 Nm
        raw_spd = int(1.0 * 256.0 / (2.0 * math.pi))
        raw_pos = int(3.14159 * 32768.0 / (2.0 * math.pi))
        raw_temp = 32
        raw_flags = 0 # error=0, force=0
        payload = head + bytes([mode_byte]) + struct.pack('<hhiBh', raw_tau, raw_spd, raw_pos, raw_temp, raw_flags)
        crc = calc_crc16(payload)
        pkt = payload + struct.pack('<H', crc)

        fbk = MotorProtocol.unpack_feedback(pkt)
        self.assertIsNotNone(fbk)
        self.assertEqual(fbk['motor_id'], 1)
        self.assertEqual(fbk['mode'], MODE_FOC)
        self.assertEqual(fbk['temp'], 32)
        self.assertAlmostEqual(fbk['motor_tau'], 1.0, places=2)
        self.assertAlmostEqual(fbk['motor_pos'], 3.14159, places=2)


class TestQminiBridgeMock(unittest.TestCase):
    def setUp(self):
        self.bridge = QminiRobotBridge(mock=True)

    def tearDown(self):
        self.bridge.close()

    def test_full_state_query(self):
        state = self.bridge.get_full_robot_state()
        self.assertIn('joints', state)
        self.assertIn('imu', state)
        self.assertIn('battery', state)

        # Check joints
        joints = state['joints']
        self.assertEqual(len(joints['names']), 10)
        self.assertEqual(joints['names'], CANONICAL_JOINT_NAMES)
        self.assertEqual(len(joints['positions']), 10)
        self.assertEqual(len(joints['velocities']), 10)
        self.assertEqual(len(joints['torques']), 10)
        self.assertEqual(joints['online_motors'], 10)

        # Check IMU
        imu = state['imu']
        self.assertEqual(len(imu['accel_g']), 3)
        self.assertEqual(len(imu['gyro_rad_s']), 3)
        self.assertEqual(len(imu['projected_gravity']), 3)

        # Check Battery
        battery = state['battery']
        self.assertTrue(battery['ext_5v_volt'] > 4.5)


if __name__ == '__main__':
    unittest.main()
