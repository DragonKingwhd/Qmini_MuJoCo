# Unitree Qmini Robot Communication & Hardware Interface Specification

## 1. Physical Layer & Bus Topology

The Unitree Qmini bipedal robot utilizes high-speed **RS-485** serial communication for all 11 Unitree GO-M8010-6 actuator modules, driven by a Raspberry Pi 5 via a quad-channel USB-to-RS485 adapter (FTDI FT4232H).

- **Physical Layer**: Half-duplex RS-485 (differential pair A/B with shared ground)
- **Baud Rate**: **4,000,000 bps (4.0 Mbps)**
- **Framing**: 8 Data Bits, No Parity, 1 Stop Bit (8N1)
- **Turnaround Gap**: $\ge 1.5\text{ ms}$ minimum pause between successive master transactions on a multi-drop bus to avoid packet collisions without hardware termination resistors.

### USB Port & Motor ID Allocation

| Port | Bus Target | Motor ID | Joint / Function | Reduction Ratio | Zero Offset ($q_0$) | Sign |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `/dev/ttyUSB0` | Neck & Hip Yaw | 0 | **Head** (Expansion Neck Motor) | 6.33:1 | Hold at 2.497 rad | +1.0 |
| | | 1 | **LL_HipYaw** (Left Hip Yaw) | 6.33:1 | +3.3199 rad | -1.0 |
| | | 2 | **RL_HipYaw** (Right Hip Yaw) | 6.33:1 | -1.1203 rad | -1.0 |
| `/dev/ttyUSB1` | Hip Roll | 0 | **RL_HipRoll** (Right Hip Roll) | 6.33:1 | +4.0827 rad | +1.0 |
| | | 1 | **LL_HipRoll** (Left Hip Roll) | 6.33:1 | +3.6568 rad | -1.0 |
| `/dev/ttyUSB2` | Right Leg Pitch | 0 | **RL_HipPitch** (Right Hip Pitch) | 6.33:1 | -8.6650 rad | +1.0 |
| | | 1 | **RL_Knee** (Right Knee Pitch) | 6.33:1 | -4.8309 rad | -1.0 |
| | | 2 | **RL_Ankle** (Right Ankle Pitch) | 6.33:1 | -7.9709 rad | +1.0 |
| `/dev/ttyUSB3` | Left Leg Pitch | 0 | **LL_HipPitch** (Left Hip Pitch) | 6.33:1 | +13.6215 rad | +1.0 |
| | | 1 | **LL_Knee** (Left Knee Pitch) | 6.33:1 | +8.7163 rad | -1.0 |
| | | 2 | **LL_Ankle** (Left Ankle Pitch) | 6.33:1 | -8.0044 rad | -1.0 |

---

## 2. GO-M8010-6 Binary Packet Protocol

### 2.1 Master Control Frame (`ControlData_t`, 17 Bytes)
Sent from the Raspberry Pi master to each actuator:

```
+------------+------------+-----------+-----------------------------------+------------+
| Byte 0..1  |   Byte 2   | Byte 3..4 | Byte 5..6 | Byte 7..10| Byte 11..14   | Byte 15..16|
| Header     | Mode/ID    | tor_des   | spd_des   | pos_des   | k_pos / k_spd | CRC16      |
| 0xFE, 0xEE | 1 Byte     | 2 Bytes   | 2 Bytes   | 4 Bytes   | 4 Bytes       | 2 Bytes    |
+------------+------------+-----------+-----------------------------------+------------+
```

1. **Header**: `0xFE, 0xEE`
2. **Mode Byte**: `(id & 0x0F) | ((mode & 0x07) << 4)`
   - `id`: Target motor ID (`0..14`, `15` = broadcast)
   - `mode`: `0` = BRAKE/LOCK, `1` = FOC Closed Loop, `2` = Encoder Calibration
3. **`tor_des`** (`int16_t`, Little-Endian): Feedforward torque $\tau$ on rotor side in $q8$ ($256\text{ LSB / N}\cdot\text{m}$).
4. **`spd_des`** (`int16_t`, Little-Endian): Target rotor velocity $\dot{q}$ in $q7$ ($\text{LSB} = 2\pi / 256\text{ rad/s}$).
5. **`pos_des`** (`int32_t`, Little-Endian): Target rotor position $q$ in $q15$ ($\text{LSB} = 2\pi / 32768\text{ rad}$).
6. **`k_pos`** (`uint16_t`, Little-Endian): Rotor PD stiffness gain in $q15$ ($\text{Scale} = 32768 / 25.6$).
7. **`k_spd`** (`uint16_t`, Little-Endian): Rotor PD damping gain in $q15$ ($\text{Scale} = 32768 / 25.6$).
8. **`CRC16`** (`uint16_t`, Little-Endian): CRC16-CCITT calculated over bytes `0..14`.

### 2.2 Motor Feedback Frame (`MotorData_t`, 16 Bytes)
Returned by the actuator back to the Raspberry Pi:

```
+------------+------------+-----------+-----------+------------+-------+-----------+------------+
| Byte 0..1  |   Byte 2   | Byte 3..4 | Byte 5..6 | Byte 7..10 | Byte11| Byte 12..13|Byte 14..15|
| Header     | Mode/ID    | torque    | speed     | position   | temp  | flags/force| CRC16     |
| 0xFD, 0xEE | 1 Byte     | 2 Bytes   | 2 Bytes   | 4 Bytes    | 1 Byte| 2 Bytes   | 2 Bytes    |
+------------+------------+-----------+-----------+------------+-------+-----------+------------+
```

1. **Header**: `0xFD, 0xEE`
2. **Mode Byte**:
   - `id = byte & 0x0F`
   - `status = (byte >> 4) & 0x07`
3. **`torque`** (`int16_t`): Actual rotor torque $\tau = \text{raw} / 256.0\text{ N}\cdot\text{m}$.
4. **`speed`** (`int16_t`): Actual rotor angular velocity $\dot{q} = (\text{raw} / 256.0) \times 2\pi\text{ rad/s}$.
5. **`position`** (`int32_t`): Actual rotor angular position $q = (\text{raw} / 32768.0) \times 2\pi\text{ rad}$.
6. **`temp`** (`int8_t`): Motor winding temperature ($-128..+127^\circ\text{C}$). Thermal cutoff triggers at $90^\circ\text{C}$.
7. **`flags/force`** (`uint16_t`):
   - Bits `0..2`: `MError` status (0=Normal, 1=Overheat, 2=Overcurrent, 3=Overvoltage, 4=Encoder fault)
   - Bits `3..14`: Foot contact pressure sensor (12-bit ADC, $0..4095$)
8. **`CRC16`** (`uint16_t`): CRC16-CCITT computed over bytes `0..13`.

### 2.3 Kinematic & Rotor-to-Joint Conversions
All actuator communication happens in the **motor rotor coordinate space**. Joint angles and torques map through the 6.33 gear ratio:

$$q_{joint} = \text{sign} \cdot \frac{q_{motor} - q_0}{6.33}$$

$$\dot{q}_{joint} = \text{sign} \cdot \frac{\dot{q}_{motor}}{6.33}$$

$$\tau_{joint} = \text{sign} \cdot \tau_{motor} \cdot 6.33$$

---

## 3. Onboard IMU Sensor Interface

- **Sensor Hardware**: GY-91 10-DOF module featuring **InvenSense MPU6500/9250** motion sensor and Bosch BMP280 barometric pressure sensor.
- **Physical Interface**: I2C Bus 1 (`/dev/i2c-1`) on Raspberry Pi GPIO pins (SDA=GPIO2, SCL=GPIO3).
- **I2C Address**: `0x68` (MPU6500 WHO_AM_I returns `0x70`), `0x76` (BMP280).
- **Configuration**:
  - `PWR_MGMT_1` (`0x6B`) = `0x00` (wake from sleep)
  - `ACCEL_CONFIG` (`0x1C`) = `0x00` ($\pm 2g$, sensitivity: $16384\text{ LSB}/g$)
  - `GYRO_CONFIG` (`0x1B`) = `0x00` ($\pm 250^\circ/\text{s}$, sensitivity: $131\text{ LSB}/(^\circ/\text{s})$)
- **Projected Gravity Vector**:
  $$\mathbf{a}_b = [a_x, a_y, a_z]^T, \quad \hat{\mathbf{g}}_b = -\frac{\mathbf{a}_b}{\|\mathbf{a}_b\|}$$

---

## 4. Battery & Power Interface

- **Battery Pack**: Unitree Go1 6S Li-ion battery pack (nominal 22.2V, full charge 25.2V).
- **Regulator**: TI TPS5450 high-efficiency buck switching converter stepping down 24V motor bus power to 5.0V (3A/5A) for the Raspberry Pi 5.
- **Monitoring Channels**:
  1. Pi 5 PMIC ADC monitoring input rail voltage `EXT5V_V` ($\approx 5.02\text{ V}$).
  2. Raspberry Pi undervoltage / power brownout register (`vcgencmd get_throttled`).
  3. Motor overvoltage error bit (`MError & 0x08`) detecting regenerative braking back-EMF spikes.

---

## 5. Software Deliverables

- `pi_bridge.py`: Complete Python bridge providing high-level class `QminiRobotBridge`:
  - `get_full_robot_state()`: Synchronized snapshot of 10 leg joints, head motor, IMU, and power.
  - `send_joint_commands(...)`: Closed-loop PD position control.
  - CLI commands: `--scan`, `--imu`, `--battery`, `--loop`, `--mock`.
- `test_pi_bridge.py`: Comprehensive test suite verifying CRC calculation, binary serialization, mock driver, and live Pi hardware verification.
