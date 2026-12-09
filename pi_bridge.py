#!/usr/bin/env python3
"""
pi_bridge.py - Raspberry Pi Robot State & Motor Bus Interface for Unitree Qmini
================================================================================

This module provides an interface to the Unitree Qmini robot hardware:
1. RS-485 Motor Bus Interface (11x Unitree GO-M8010-6 actuators across 4 USB ports)
   - 10 leg joints (canonical order: hip_yaw_l, hip_roll_l, hip_pitch_l, knee_pitch_l,
     ankle_pitch_l, hip_yaw_r, hip_roll_r, hip_pitch_r, knee_pitch_r, ankle_pitch_r)
   - 1 neck/head motor (/dev/ttyUSB0 ID=0)
   - Protocol: 4.0 Mbps RS-485 half-duplex, 17-byte control frame, 16-byte feedback frame,
     CRC16-CCITT checksum.
   - Pure Python implementation (with fallback to unitree_actuator_sdk if available),
     allowing execution on Raspberry Pi or remote workstation via mock/SSH mode.
2. Onboard IMU Interface (GY-91 MPU6500/9250 6-axis/9-axis motion sensor on I2C-1)
   - 3-axis accelerometer and 3-axis gyroscope with body-frame transformation
   - Projected gravity vector calculation for RL locomotion policies
3. Battery & Power Interface
   - Monitoring of 5V step-down bus from Unitree 6S Go1 battery pack via Pi PMIC ADC
   - Undervoltage / throttling status and motor bus voltage fault detection
"""

import sys
import os
import time
import math
import struct
import json
import argparse
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field

# =============================================================================
# CRC16-CCITT Table & Implementation
# =============================================================================

CRC16_CCITT_TABLE = [
    0x0000, 0x1189, 0x2312, 0x329B, 0x4624, 0x57AD, 0x6536, 0x74BF,
    0x8C48, 0x9DC1, 0xAF5A, 0xBED3, 0xCA6C, 0xDBE5, 0xE97E, 0xF8F7,
    0x1081, 0x0108, 0x3393, 0x221A, 0x56A5, 0x472C, 0x75B7, 0x643E,
    0x9CC9, 0x8D40, 0xBFDB, 0xAE52, 0xDAED, 0xCB64, 0xF9FF, 0xE876,
    0x2102, 0x308B, 0x0210, 0x1399, 0x6726, 0x76AF, 0x4434, 0x55BD,
    0xAD4A, 0xBCC3, 0x8E58, 0x9FD1, 0xEB6E, 0xFAE7, 0xC87C, 0xD9F5,
    0x3183, 0x200A, 0x1291, 0x0318, 0x77A7, 0x662E, 0x54B5, 0x453C,
    0xBDCB, 0xAC42, 0x9ED9, 0x8F50, 0xFBEF, 0xEA66, 0xD8FD, 0xC974,
    0x4204, 0x538D, 0x6116, 0x709F, 0x0420, 0x15A9, 0x2732, 0x36BB,
    0xCE4C, 0xDFC5, 0xED5E, 0xFCD7, 0x8868, 0x99E1, 0xAB7A, 0xBAF3,
    0x5285, 0x430C, 0x7197, 0x601E, 0x14A1, 0x0528, 0x37B3, 0x263A,
    0xDECD, 0xCF44, 0xFDDF, 0xEC56, 0x98E9, 0x8960, 0xBBFB, 0xAA72,
    0x6306, 0x728F, 0x4014, 0x519D, 0x2522, 0x34AB, 0x0630, 0x17B9,
    0xEF4E, 0xFEC7, 0xCC5C, 0xDDD5, 0xA96A, 0xB8E3, 0x8A78, 0x9BF1,
    0x7387, 0x620E, 0x5095, 0x411C, 0x35A3, 0x242A, 0x16B1, 0x0738,
    0xFFCF, 0xEE46, 0xDCDD, 0xCD54, 0xB9EB, 0xA862, 0x9AF9, 0x8B70,
    0x8408, 0x9581, 0xA71A, 0xB693, 0xC22C, 0xD3A5, 0xE13E, 0xF0B7,
    0x0840, 0x19C9, 0x2B52, 0x3ADB, 0x4E64, 0x5FED, 0x6D76, 0x7CFF,
    0x9489, 0x8500, 0xB79B, 0xA612, 0xD2AD, 0xC324, 0xF1BF, 0xE036,
    0x18C1, 0x0948, 0x3BD3, 0x2A5A, 0x5EE5, 0x4F6C, 0x7DF7, 0x6C7E,
    0xA50A, 0xB483, 0x8618, 0x9791, 0xE32E, 0xF2A7, 0xC03C, 0xD1B5,
    0x2942, 0x38CB, 0x0A50, 0x1BD9, 0x6F66, 0x7EEF, 0x4C74, 0x5DFD,
    0xB58B, 0xA402, 0x9699, 0x8710, 0xF3AF, 0xE226, 0xD0BD, 0xC134,
    0x39C3, 0x284A, 0x1AD1, 0x0B58, 0x7FE7, 0x6E6E, 0x5CF5, 0x4D7C,
    0xC60C, 0xD785, 0xE51E, 0xF497, 0x8028, 0x91A1, 0xA33A, 0xB2B3,
    0x4A44, 0x5BCD, 0x6956, 0x78DF, 0x0C60, 0x1DE9, 0x2F72, 0x3EFB,
    0xD68D, 0xC704, 0xF59F, 0xE416, 0x90A9, 0x8120, 0xB3BB, 0xA232,
    0x5AC5, 0x4B4C, 0x79D7, 0x685E, 0x1CE1, 0x0D68, 0x3FF3, 0x2E7A,
    0xE70E, 0xF687, 0xC41C, 0xD595, 0xA12A, 0xB0A3, 0x8238, 0x93B1,
    0x6B46, 0x7ACF, 0x4854, 0x59DD, 0x2D62, 0x3CEB, 0x0E70, 0x1FF9,
    0xF78F, 0xE606, 0xD49D, 0xC514, 0xB1AB, 0xA022, 0x92B9, 0x8330,
    0x7BC7, 0x6A4E, 0x58D5, 0x495C, 0x3DE3, 0x2C6A, 0x1EF1, 0x0F78
]

def calc_crc16(data: bytes) -> int:
    """Compute CRC16-CCITT over data bytes (init=0, poly=0x1021 reversed)."""
    crc = 0
    for b in data:
        crc = (crc >> 8) ^ CRC16_CCITT_TABLE[(crc ^ b) & 0xFF]
    return crc


# =============================================================================
# Robot Hardware Specification & Constants
# =============================================================================

GEAR_RATIO = 6.33  # Internal planetary gear reduction of GO-M8010-6
TWO_PI = 2.0 * math.pi

# Canonical 10 joint names in RL / deploy order:
CANONICAL_JOINT_NAMES = [
    "hip_yaw_l",     # Left hip yaw (rotation about Z)
    "hip_roll_l",    # Left hip roll (rotation about X)
    "hip_pitch_l",   # Left hip pitch (rotation about Y)
    "knee_pitch_l",  # Left knee pitch (rotation about Y)
    "ankle_pitch_l", # Left ankle pitch (rotation about Y)
    "hip_yaw_r",     # Right hip yaw
    "hip_roll_r",    # Right hip roll
    "hip_pitch_r",   # Right hip pitch
    "knee_pitch_r",  # Right knee pitch
    "ankle_pitch_r", # Right ankle pitch
]

# Aliases matching MuJoCo MJCF model (/Users/harry/.gemini/antigravity/scratch/qmini_mujoco/model/qmini.xml):
MJCF_JOINT_NAMES = [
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
]
NAME_TO_MJCF = dict(zip(CANONICAL_JOINT_NAMES, MJCF_JOINT_NAMES))
MJCF_TO_CANONICAL = dict(zip(MJCF_JOINT_NAMES, CANONICAL_JOINT_NAMES))

@dataclass
class MotorBusMapping:
    port: str
    motor_id: int
    sign: float = 1.0
    zero_motor_rad: float = 0.0

# Hardware bus mapping identified on Qmini (USB0..USB3 via 4-port FTDI):
DEFAULT_MOTOR_CONFIG: Dict[str, MotorBusMapping] = {
    # Left leg
    "hip_yaw_l":     MotorBusMapping(port="/dev/ttyUSB0", motor_id=1, sign=-1.0, zero_motor_rad=3.3199),
    "hip_roll_l":    MotorBusMapping(port="/dev/ttyUSB1", motor_id=1, sign=-1.0, zero_motor_rad=3.6568),
    "hip_pitch_l":   MotorBusMapping(port="/dev/ttyUSB3", motor_id=0, sign=1.0,  zero_motor_rad=13.6215),
    "knee_pitch_l":  MotorBusMapping(port="/dev/ttyUSB3", motor_id=1, sign=-1.0, zero_motor_rad=8.7163),
    "ankle_pitch_l": MotorBusMapping(port="/dev/ttyUSB3", motor_id=2, sign=-1.0, zero_motor_rad=-8.0044),
    # Right leg
    "hip_yaw_r":     MotorBusMapping(port="/dev/ttyUSB0", motor_id=2, sign=-1.0, zero_motor_rad=-1.1203),
    "hip_roll_r":    MotorBusMapping(port="/dev/ttyUSB1", motor_id=0, sign=1.0,  zero_motor_rad=4.0827),
    "hip_pitch_r":   MotorBusMapping(port="/dev/ttyUSB2", motor_id=0, sign=1.0,  zero_motor_rad=-8.6650),
    "knee_pitch_r":  MotorBusMapping(port="/dev/ttyUSB2", motor_id=1, sign=-1.0, zero_motor_rad=-4.8309),
    "ankle_pitch_r": MotorBusMapping(port="/dev/ttyUSB2", motor_id=2, sign=1.0,  zero_motor_rad=-7.9709),
}

# Head motor definition
HEAD_MOTOR_PORT = "/dev/ttyUSB0"
HEAD_MOTOR_ID = 0
HEAD_HOLD_RAD = 2.497

# Operating modes
MODE_BRAKE = 0      # Damped brake
MODE_FOC = 1        # Closed loop FOC position/velocity/torque
MODE_CALIBRATE = 2  # Encoder calibration


# =============================================================================
# GO-M8010-6 Packet Encoder & Decoder
# =============================================================================

class MotorProtocol:
    """Encodes and decodes Unitree GO-M8010-6 RS-485 binary packets."""

    @staticmethod
    def pack_command(motor_id: int, mode: int,
                     target_pos: float = 0.0, target_vel: float = 0.0,
                     kp: float = 0.0, kd: float = 0.0, feedforward_tau: float = 0.0) -> bytes:
        """
        Pack a 17-byte host control command packet:
        - Byte 0-1: Head [0xFE, 0xEE]
        - Byte 2: Mode (id 4-bit, status 3-bit, 1-bit reserved)
        - Byte 3-4: tor_des (int16_t, q8)
        - Byte 5-6: spd_des (int16_t, q7, scaled by 256 / 2pi)
        - Byte 7-10: pos_des (int32_t, q15, scaled by 32768 / 2pi)
        - Byte 11-12: k_pos (uint16_t, q15, scaled by 32768 / 25.6)
        - Byte 13-14: k_spd (uint16_t, q15, scaled by 32768 / 25.6)
        - Byte 15-16: CRC16 (uint16_t, CCITT)
        """
        head = bytes([0xFE, 0xEE])
        mode_byte = (motor_id & 0x0F) | ((mode & 0x07) << 4)

        # Scale parameters to motor rotor domain
        raw_tau = int(max(-127.9, min(127.9, feedforward_tau)) * 256.0)
        raw_spd = int(max(-800.0, min(800.0, target_vel * 256.0 / TWO_PI)))
        raw_pos = int(target_pos * 32768.0 / TWO_PI) & 0xFFFFFFFF
        raw_kp = int(max(0.0, min(25.59, kp)) * 32768.0 / 25.6)
        raw_kd = int(max(0.0, min(25.59, kd)) * 32768.0 / 25.6)

        comd = struct.pack('<hhIHH', raw_tau, raw_spd, raw_pos, raw_kp, raw_kd)
        payload = head + bytes([mode_byte]) + comd
        crc = calc_crc16(payload)
        return payload + struct.pack('<H', crc)

    @staticmethod
    def unpack_feedback(packet: bytes) -> Optional[Dict[str, Any]]:
        """
        Unpack a 16-byte motor feedback packet:
        - Byte 0-1: Head [0xFD, 0xEE]
        - Byte 2: Mode (id: 4-bit, status: 3-bit)
        - Byte 3-4: torque (int16_t, q8, 1/256 Nm)
        - Byte 5-6: speed (int16_t, q7, (2pi / 256) rad/s)
        - Byte 7-10: pos (int32_t, q15, (2pi / 32768) rad)
        - Byte 11: temp (int8_t, deg C)
        - Byte 12-13: MError (3-bit) + foot force (12-bit)
        - Byte 14-15: CRC16 (uint16_t)
        """
        if len(packet) != 16:
            return None
        # Verify CRC16
        crc_calc = calc_crc16(packet[:14])
        crc_recv, = struct.unpack('<H', packet[14:16])
        if crc_calc != crc_recv:
            return None

        # Verify header (0xFD 0xEE or 0xFE 0xEE)
        if packet[0] not in (0xFD, 0xFE) or packet[1] != 0xEE:
            return None

        mode_byte = packet[2]
        motor_id = mode_byte & 0x0F
        motor_mode = (mode_byte >> 4) & 0x07

        raw_tau, raw_spd, raw_pos, raw_temp, raw_flags = struct.unpack('<hhiBh', packet[3:14])
        err = raw_flags & 0x07
        force = (raw_flags >> 3) & 0x0FFF

        motor_tau = raw_tau / 256.0
        motor_spd = (raw_spd / 256.0) * TWO_PI
        motor_pos = (raw_pos / 32768.0) * TWO_PI
        temp_c = int(struct.unpack('b', bytes([raw_temp]))[0])

        return {
            'motor_id': motor_id,
            'mode': motor_mode,
            'motor_pos': motor_pos,
            'motor_spd': motor_spd,
            'motor_tau': motor_tau,
            'temp': temp_c,
            'error': err,
            'force': force,
        }


# =============================================================================
# Hardware Serial / Motor Bus Driver
# =============================================================================

class MotorBusDriver:
    """Manages multi-drop half-duplex RS-485 communication with Unitree motors."""

    def __init__(self, ports: Optional[List[str]] = None, mock: bool = False):
        self.mock = mock
        self.ports = ports or ['/dev/ttyUSB0', '/dev/ttyUSB1', '/dev/ttyUSB2', '/dev/ttyUSB3']
        self._serials: Dict[str, Any] = {}
        self._last_txn_time: Dict[str, float] = {}

        if not self.mock:
            self._open_ports()

    def _open_ports(self):
        try:
            import serial
        except ImportError:
            print("[MotorBusDriver] pyserial not found, falling back to mock mode")
            self.mock = True
            return

        for p in self.ports:
            if os.path.exists(p):
                # Force FTDI USB-serial latency_timer=1ms to avoid 16-32ms read stalls
                dev_name = os.path.basename(p)
                lat_path = f"/sys/bus/usb-serial/devices/{dev_name}/latency_timer"
                if os.path.exists(lat_path):
                    try:
                        with open(lat_path, "w") as lf:
                            lf.write("1\n")
                    except Exception:
                        pass
                try:
                    # 4.0 Mbps, 8N1, timeout 0.015s
                    ser = serial.Serial(
                        port=p,
                        baudrate=4000000,
                        bytesize=serial.EIGHTBITS,
                        parity=serial.PARITY_NONE,
                        stopbits=serial.STOPBITS_ONE,
                        timeout=0.015
                    )
                    self._serials[p] = ser
                    self._last_txn_time[p] = 0.0
                except Exception as e:
                    print(f"[MotorBusDriver] Warning: Failed to open {p}: {e}")
            else:
                print(f"[MotorBusDriver] Port {p} not present on system")

    def transact(self, port: str, motor_id: int, mode: int = MODE_BRAKE,
                 target_pos: float = 0.0, target_vel: float = 0.0,
                 kp: float = 0.0, kd: float = 0.0, tau: float = 0.0,
                 retries: int = 3) -> Optional[Dict[str, Any]]:
        """Send command and read feedback for a specific motor with retries."""
        if self.mock or port not in self._serials:
            # Return synthetic mock feedback for testing
            return {
                'motor_id': motor_id,
                'mode': mode,
                'motor_pos': target_pos if mode == MODE_FOC else 0.0,
                'motor_spd': 0.0,
                'motor_tau': 0.0,
                'temp': 28,
                'error': 0,
                'force': 0,
            }

        ser = self._serials[port]

        cmd_pkt = MotorProtocol.pack_command(
            motor_id=motor_id, mode=mode,
            target_pos=target_pos, target_vel=target_vel,
            kp=kp, kd=kd, feedforward_tau=tau
        )

        for attempt in range(retries):
            # Enforce 2.0ms minimum turnaround gap on half-duplex RS-485 bus
            now = time.perf_counter()
            elapsed = now - self._last_txn_time.get(port, 0.0)
            if elapsed < 0.002:
                time.sleep(0.002 - elapsed)

            try:
                ser.reset_input_buffer()
                ser.write(cmd_pkt)
                ser.flush()
                recv_pkt = ser.read(16)
                self._last_txn_time[port] = time.perf_counter()

                if len(recv_pkt) == 16:
                    fbk = MotorProtocol.unpack_feedback(recv_pkt)
                    if fbk is not None and 0 < fbk['temp'] < 85:
                        return fbk
            except Exception:
                pass
            time.sleep(0.005)

        return None

    def close(self):
        for p, ser in self._serials.items():
            try:
                ser.close()
            except Exception:
                pass
        self._serials.clear()


# =============================================================================
# Onboard IMU Driver (GY-91 MPU6500/9250 on I2C)
# =============================================================================

class IMUDriver:
    """Reads 6-DOF inertial data from MPU6500/9250 at I2C-1 (address 0x68)."""

    def __init__(self, i2c_bus: int = 1, i2c_addr: int = 0x68, mock: bool = False):
        self.mock = mock
        self.bus_num = i2c_bus
        self.addr = i2c_addr
        self.bus = None

        # Gyro zero-rate bias [wx, wy, wz] in body frame (rad/s)
        self.gyro_bias = [0.0, 0.0, 0.0]

        if not self.mock:
            self._init_i2c()

    def _init_i2c(self):
        try:
            import smbus2
            self.bus = smbus2.SMBus(self.bus_num)
            # Wake up MPU from sleep mode (PWR_MGMT_1 register 0x6B = 0x00)
            self.bus.write_byte_data(self.addr, 0x6B, 0x00)
            time.sleep(0.02)
            # Set Accel range to +-2g (ACCEL_CONFIG register 0x1C = 0x00)
            self.bus.write_byte_data(self.addr, 0x1C, 0x00)
            # Set Gyro range to +-250 deg/s (GYRO_CONFIG register 0x1B = 0x00)
            self.bus.write_byte_data(self.addr, 0x1B, 0x00)
        except Exception as e:
            # Fall back to mock mode if I2C is unavailable
            self.mock = True

    def read(self) -> Dict[str, Any]:
        """
        Reads accelerometer (g), gyroscope (rad/s), and computes projected gravity.
        """
        if self.mock or self.bus is None:
            # Synthetic upright resting state: gravity points downwards along -Z
            return {
                'accel_g': [0.0, 0.0, 1.0],           # 1g upward specific force
                'gyro_rad_s': [0.0, 0.0, 0.0],
                'projected_gravity': [0.0, 0.0, -1.0], # Direction of gravity in body frame
                'temperature_c': 25.0,
                'status': 'mock'
            }

        try:
            # Burst read 14 registers starting at 0x3B (ACCEL_XOUT_H)
            data = self.bus.read_i2c_block_data(self.addr, 0x3B, 14)
            ax, ay, az, raw_temp, gx, gy, gz = struct.unpack('>hhhhhhh', bytes(data))

            # Conversion: +-2g scale (16384 LSB/g)
            accel_g = [ax / 16384.0, ay / 16384.0, az / 16384.0]
            # Conversion: +-250 deg/s scale (131.0 LSB / (deg/s)), convert to rad/s
            deg2rad = math.pi / 180.0
            gyro_rad_s = [
                (gx / 131.0) * deg2rad - self.gyro_bias[0],
                (gy / 131.0) * deg2rad - self.gyro_bias[1],
                (gz / 131.0) * deg2rad - self.gyro_bias[2]
            ]
            temp_c = raw_temp / 333.87 + 21.0

            # Body frame transformation:
            # Accelerometer measures specific force upwards (+1g upright).
            # Projected gravity vector points downwards: g_proj = -a / ||a||
            norm = math.sqrt(accel_g[0]**2 + accel_g[1]**2 + accel_g[2]**2)
            if norm > 1e-4:
                proj_g = [-accel_g[0] / norm, -accel_g[1] / norm, -accel_g[2] / norm]
            else:
                proj_g = [0.0, 0.0, -1.0]

            return {
                'accel_g': accel_g,
                'gyro_rad_s': gyro_rad_s,
                'projected_gravity': proj_g,
                'temperature_c': round(temp_c, 1),
                'status': 'ok'
            }
        except Exception as e:
            return {
                'accel_g': [0.0, 0.0, 1.0],
                'gyro_rad_s': [0.0, 0.0, 0.0],
                'projected_gravity': [0.0, 0.0, -1.0],
                'temperature_c': 0.0,
                'status': f'error: {e}'
            }


# =============================================================================
# Battery & Power Monitor Driver
# =============================================================================

class BatteryDriver:
    """Monitors power supply rails and system voltage on Raspberry Pi (cached every 2s)."""

    def __init__(self, mock: bool = False, cache_ttl: float = 2.0):
        self.mock = mock
        self._cache_ttl = float(cache_ttl)
        self._cache: Optional[Dict[str, Any]] = None
        self._last_read: float = 0.0

    def read(self) -> Dict[str, Any]:
        """
        Reads power rail voltage, under-voltage throttling flags, and power health.
        """
        if self.mock:
            return {
                'ext_5v_volt': 5.03,
                'throttled': '0x0',
                'undervoltage_now': False,
                'undervoltage_occurred': False,
                'battery_source': 'Go1 6S Pack (via TPS5450 DCDC to 5.0V)',
                'status': 'mock'
            }

        now = time.perf_counter()
        if self._cache is not None and (now - self._last_read) < self._cache_ttl:
            return self._cache

        ext_volt = 5.0
        throttled_hex = '0x0'
        undervoltage_now = False
        undervoltage_occurred = False

        # Query PMIC ADC via vcgencmd if available
        try:
            import subprocess
            out = subprocess.check_output(['vcgencmd', 'pmic_read_adc'], timeout=0.1).decode()
            for line in out.splitlines():
                if 'EXT5V_V' in line:
                    parts = line.split('=')
                    if len(parts) > 1:
                        ext_volt = float(parts[1].replace('V', '').strip())
        except Exception:
            pass

        # Query throttling register (bit 0 = undervoltage currently detected, bit 16 = undervoltage occurred)
        try:
            import subprocess
            out = subprocess.check_output(['vcgencmd', 'get_throttled'], timeout=0.1).decode()
            throttled_hex = out.split('=')[-1].strip()
            val = int(throttled_hex, 16)
            undervoltage_now = bool(val & 0x1)
            undervoltage_occurred = bool(val & 0x10000)
        except Exception:
            pass

        res = {
            'ext_5v_volt': round(ext_volt, 3),
            'throttled': throttled_hex,
            'undervoltage_now': undervoltage_now,
            'undervoltage_occurred': undervoltage_occurred,
            'battery_source': 'Go1 6S Pack (via TPS5450 DCDC to 5.0V)',
            'status': 'ok' if not undervoltage_now else 'undervoltage_warning'
        }
        self._cache = res
        self._last_read = now
        return res


# =============================================================================
# QminiRobotBridge: Unified State & Control Interface
# =============================================================================

class QminiRobotBridge:
    """
    Unified high-level robot state and actuator interface for Unitree Qmini.
    Synchronizes joint angles, velocities, torques, IMU, and battery status.
    """

    def __init__(self,
                 config: Optional[Dict[str, MotorBusMapping]] = None,
                 ports: Optional[List[str]] = None,
                 mock: bool = False):
        self.mock = mock
        self.config = config or DEFAULT_MOTOR_CONFIG
        self.motor_bus = MotorBusDriver(ports=ports, mock=mock)
        self.imu = IMUDriver(mock=mock)
        self.battery = BatteryDriver(mock=mock)

        # Cache of latest confirmed joint states
        self.joint_positions: Dict[str, float] = {k: 0.0 for k in CANONICAL_JOINT_NAMES}
        self.joint_velocities: Dict[str, float] = {k: 0.0 for k in CANONICAL_JOINT_NAMES}
        self.joint_torques: Dict[str, float] = {k: 0.0 for k in CANONICAL_JOINT_NAMES}
        self.joint_temperatures: Dict[str, int] = {k: 0 for k in CANONICAL_JOINT_NAMES}
        self.joint_errors: Dict[str, int] = {k: 0 for k in CANONICAL_JOINT_NAMES}

        # Head state
        self.head_position: float = 0.0
        self.head_velocity: float = 0.0
        self.head_temperature: int = 0
        self.head_error: int = 0

        # 4-port concurrent executor for ~100Hz RS-485 bus polling
        self._executor = ThreadPoolExecutor(max_workers=4)

    @staticmethod
    def _parse_foc_target(tgt: Any, default_kp: float = 1.5, default_kd: float = 0.12) -> Tuple[int, float, float, float, float]:
        if tgt is None:
            return MODE_BRAKE, 0.0, 0.0, 0.0, 0.0
        if isinstance(tgt, (list, tuple)):
            t_pos = float(tgt[0])
            t_kp = float(tgt[1]) if len(tgt) > 1 else default_kp
            t_kd = float(tgt[2]) if len(tgt) > 2 else default_kd
            t_vel = float(tgt[3]) if len(tgt) > 3 else 0.0
            return MODE_FOC, t_pos, t_kp, t_kd, t_vel
        if isinstance(tgt, dict):
            return (
                MODE_FOC,
                float(tgt.get('target_pos', 0.0)),
                float(tgt.get('kp', default_kp)),
                float(tgt.get('kd', default_kd)),
                float(tgt.get('target_vel', 0.0)),
            )
        return MODE_FOC, float(tgt), default_kp, default_kd, 0.0

    def query_joint_states(self, foc_targets: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Polls all 10 leg joints + head motor concurrently across the 4 USB RS-485 buses.
        If a joint is specified in foc_targets (dict of name -> (target_motor_q, kp, kd[, target_vel])),
        it queries using MODE_FOC with optional velocity feedforward. Otherwise uses MODE_BRAKE.
        """
        foc_map = foc_targets or {}

        # Group motor transactions by USB port so all 4 buses run in parallel
        by_port: Dict[str, List[Tuple[str, Optional[MotorBusMapping], int, Tuple[int, float, float, float, float]]]] = {}
        for idx, name in enumerate(CANONICAL_JOINT_NAMES):
            mjcf_name = MJCF_JOINT_NAMES[idx]
            cfg = self.config[name]
            tgt = foc_map.get(name, foc_map.get(mjcf_name))
            parsed = self._parse_foc_target(tgt, 1.5, 0.12)
            by_port.setdefault(cfg.port, []).append((name, cfg, cfg.motor_id, parsed))

        head_tgt = foc_map.get('head_yaw', foc_map.get('head'))
        head_parsed = self._parse_foc_target(head_tgt, 1.6, 0.12)
        by_port.setdefault(HEAD_MOTOR_PORT, []).append(('head_yaw', None, HEAD_MOTOR_ID, head_parsed))

        def _poll_port(port: str, items: List[Tuple[str, Optional[MotorBusMapping], int, Tuple[int, float, float, float, float]]]) -> int:
            cnt = 0
            for jname, cfg, mid, (mode, t_pos, t_kp, t_kd, t_vel) in items:
                fbk = self.motor_bus.transact(
                    port=port,
                    motor_id=mid,
                    mode=mode,
                    target_pos=t_pos,
                    target_vel=t_vel,
                    kp=t_kp,
                    kd=t_kd,
                )
                if fbk is not None:
                    if cfg is None:
                        self.head_position = fbk['motor_pos']
                        self.head_velocity = fbk['motor_spd'] / GEAR_RATIO
                        self.head_temperature = fbk['temp']
                        self.head_error = fbk['error']
                    else:
                        self.joint_positions[jname] = cfg.sign * (fbk['motor_pos'] - cfg.zero_motor_rad) / GEAR_RATIO
                        self.joint_velocities[jname] = cfg.sign * fbk['motor_spd'] / GEAR_RATIO
                        self.joint_torques[jname] = cfg.sign * fbk['motor_tau'] * GEAR_RATIO
                        self.joint_temperatures[jname] = fbk['temp']
                        self.joint_errors[jname] = fbk['error']
                        cnt += 1
            return cnt

        futures = [self._executor.submit(_poll_port, port, items) for port, items in by_port.items()]
        online_count = sum(f.result() for f in futures)

        # Build convenient name-to-value dictionary supporting both canonical and MJCF names
        by_name = {}
        for idx, name in enumerate(CANONICAL_JOINT_NAMES):
            mjcf_name = MJCF_JOINT_NAMES[idx]
            info = {
                'position': self.joint_positions[name],
                'velocity': self.joint_velocities[name],
                'torque': self.joint_torques[name],
                'temp': self.joint_temperatures[name],
                'error': self.joint_errors[name]
            }
            by_name[name] = info
            by_name[mjcf_name] = info

        return {
            'names': CANONICAL_JOINT_NAMES,
            'mjcf_names': MJCF_JOINT_NAMES,
            'positions': [self.joint_positions[n] for n in CANONICAL_JOINT_NAMES],
            'velocities': [self.joint_velocities[n] for n in CANONICAL_JOINT_NAMES],
            'torques': [self.joint_torques[n] for n in CANONICAL_JOINT_NAMES],
            'temperatures': [self.joint_temperatures[n] for n in CANONICAL_JOINT_NAMES],
            'errors': [self.joint_errors[n] for n in CANONICAL_JOINT_NAMES],
            'by_name': by_name,
            'head': {
                'position': self.head_position,
                'temperature': self.head_temperature,
                'error': self.head_error
            },
            'online_motors': online_count,
            'total_leg_motors': 10
        }

    def get_full_robot_state(self, foc_targets: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Fetches a synchronized snapshot of the entire robot state:
        Joints (angles, velocities, torques), IMU, and Power.
        Optionally maintains active FOC position targets on specified joints.
        """
        timestamp = time.time()
        joints = self.query_joint_states(foc_targets=foc_targets)
        imu = self.imu.read()
        battery = self.battery.read()

        return {
            'timestamp': timestamp,
            'joints': joints,
            'imu': imu,
            'battery': battery
        }

    def send_joint_commands(self,
                            target_positions: Dict[str, float],
                            kp: float = 1.20,
                            kd: float = 0.10,
                            feedforward_torques: Optional[Dict[str, float]] = None) -> None:
        """
        Sends closed-loop FOC PD commands to the leg joints.
        Accepts targets keyed by canonical names (e.g. 'hip_pitch_l') or MJCF names (e.g. 'LL_hip_pitch').
        Motor target: motor_q = (sign * joint_q * GEAR_RATIO) + zero_motor_rad
        """
        ff_tau = feedforward_torques or {}

        for idx, name in enumerate(CANONICAL_JOINT_NAMES):
            mjcf_name = MJCF_JOINT_NAMES[idx]
            joint_q = None
            if name in target_positions:
                joint_q = target_positions[name]
            elif mjcf_name in target_positions:
                joint_q = target_positions[mjcf_name]

            if joint_q is not None:
                cfg = self.config[name]
                motor_q = (cfg.sign * joint_q * GEAR_RATIO) + cfg.zero_motor_rad
                tau = ff_tau.get(name, ff_tau.get(mjcf_name, 0.0)) / GEAR_RATIO

                self.motor_bus.transact(
                    port=cfg.port,
                    motor_id=cfg.motor_id,
                    mode=MODE_FOC,
                    target_pos=motor_q,
                    target_vel=0.0,
                    kp=kp,
                    kd=kd,
                    tau=tau
                )

    def emergency_stop(self) -> None:
        """Sends brake mode (damping) commands to all motors."""
        for name in CANONICAL_JOINT_NAMES:
            cfg = self.config[name]
            self.motor_bus.transact(port=cfg.port, motor_id=cfg.motor_id, mode=MODE_BRAKE)
        self.motor_bus.transact(port=HEAD_MOTOR_PORT, motor_id=HEAD_MOTOR_ID, mode=MODE_BRAKE)

    def close(self):
        self.motor_bus.close()
        self._executor.shutdown(wait=False)


# =============================================================================
# CLI & Diagnostic Tools
# =============================================================================

def print_state_summary(state: Dict[str, Any]):
    print("\n" + "=" * 70)
    print(f"  Unitree Qmini Robot State Snapshot ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    print("=" * 70)

    # Battery
    batt = state['battery']
    print(f"[Power / Battery]")
    print(f"  5V Rail: {batt['ext_5v_volt']}V | Source: {batt['battery_source']}")
    print(f"  Throttling: {batt['throttled']} | Undervoltage: {batt['undervoltage_now']} | Status: {batt['status']}")

    # IMU
    imu = state['imu']
    print(f"\n[IMU (GY-91 MPU6500/9250)] Status: {imu['status']}")
    print(f"  Accel (g):      [{imu['accel_g'][0]:+6.3f}, {imu['accel_g'][1]:+6.3f}, {imu['accel_g'][2]:+6.3f}]")
    print(f"  Gyro (rad/s):   [{imu['gyro_rad_s'][0]:+6.3f}, {imu['gyro_rad_s'][1]:+6.3f}, {imu['gyro_rad_s'][2]:+6.3f}]")
    print(f"  Projected Grav: [{imu['projected_gravity'][0]:+6.3f}, {imu['projected_gravity'][1]:+6.3f}, {imu['projected_gravity'][2]:+6.3f}]")
    print(f"  IMU Temp:       {imu['temperature_c']} °C")

    # Joints
    j = state['joints']
    print(f"\n[Actuator Bus - 10 Leg Joints] Online: {j['online_motors']} / 10")
    print(f"  {'Joint Name':<16} {'Angle (rad)':<12} {'Vel (rad/s)':<12} {'Torque (Nm)':<12} {'Temp':<6} {'Err'}")
    print("  " + "-" * 66)
    for idx, name in enumerate(j['names']):
        pos = j['positions'][idx]
        vel = j['velocities'][idx]
        tau = j['torques'][idx]
        temp = j['temperatures'][idx]
        err = j['errors'][idx]
        print(f"  {name:<16} {pos:+9.4f} rad  {vel:+9.4f} r/s  {tau:+8.3f} Nm  {temp:>3d}°C  {err:>2d}")

    # Head
    head = j['head']
    print(f"\n[Expansion - Head Motor]")
    print(f"  Position: {head['position']:.4f} rad | Temp: {head['temperature']}°C | Error: {head['error']}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Qmini Raspberry Pi Robot State Bridge")
    parser.add_argument('--mock', action='store_true', help="Run in mock/emulation mode")
    parser.add_argument('--scan', action='store_true', help="Scan and diagnose all motors")
    parser.add_argument('--imu', action='store_true', help="Read IMU only")
    parser.add_argument('--battery', action='store_true', help="Read battery / power status only")
    parser.add_argument('--loop', action='store_true', help="Continuously poll and display state")
    parser.add_argument('--hz', type=float, default=20.0, help="Loop polling rate in Hz (default: 20)")
    parser.add_argument('--json', action='store_true', help="Output raw JSON format")
    args = parser.parse_args()

    bridge = QminiRobotBridge(mock=args.mock)

    try:
        if args.imu:
            print(json.dumps(bridge.imu.read(), indent=2))
        elif args.battery:
            print(json.dumps(bridge.battery.read(), indent=2))
        elif args.loop:
            dt = 1.0 / args.hz
            print(f"Starting Qmini state polling loop at {args.hz} Hz (Press Ctrl+C to stop)...")
            while True:
                t0 = time.perf_counter()
                state = bridge.get_full_robot_state()
                if args.json:
                    print(json.dumps(state))
                else:
                    print_state_summary(state)
                elapsed = time.perf_counter() - t0
                sleep_t = max(0.0, dt - elapsed)
                time.sleep(sleep_t)
        else:
            # Single shot full state snapshot
            state = bridge.get_full_robot_state()
            if args.json:
                print(json.dumps(state, indent=2))
            else:
                print_state_summary(state)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        bridge.close()


if __name__ == '__main__':
    main()
