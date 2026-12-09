#!/usr/bin/env python3
"""
gamepad_controller.py - Xbox Series X Controller Interface for Unitree Qmini
=============================================================================

Headless-compatible (SDL_VIDEODRIVER=dummy) pygame joystick reader and
ergonomic command mapper verified on Raspberry Pi 5 (/dev/input/js0):
  - Axis 1 (lefty, inverted): Forward/Backward vx (+0.12 / -0.08 m/s), deadzone 0.15
  - Axis 2 (rightx, inverted): Yaw turn vyaw (+0.38 left / -0.38 right rad/s), deadzone 0.15
  - Axis 4 & 5 (RT/LT triggers): resting at -1.0, explicitly ignored
  - Hat 0 (D-pad Up/Down) & Y/X (Buttons 4/3): smooth height adjust [0.360, 0.454] m
  - Button 0 (A): reset to nominal stand (H=0.454m, vx=0, vyaw=0)
  - Button 1 (B): Emergency Stop (E-STOP -> MODE_BRAKE)
  - Bluetooth disconnect watchdog: zeroes vx/vyaw immediately on disconnect
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class GamepadCommand:
    vx: float = 0.0
    vyaw: float = 0.0
    height: float = 0.454
    mode: str = "stand"
    estop: bool = False
    stand_reset: bool = False
    connected: bool = False
    device_name: str = ""


class XboxGamepadController:
    """Ergonomic Xbox Series X controller mapper with deadzone, limits, and disconnect watchdog."""

    DEADZONE: float = 0.15
    MAX_VX_FWD: float = 0.12
    MAX_VX_REV: float = 0.08
    MAX_VYAW: float = 0.38
    HEIGHT_MIN: float = 0.360
    HEIGHT_MAX: float = 0.454
    HEIGHT_SLEW_SPEED: float = 0.072  # m/s while holding D-pad Up/Down or Y/X

    # Verified Raspberry Pi 5 / SDL Xbox Series X Controller indices
    AXIS_LEFT_Y: int = 1
    AXIS_RIGHT_X: int = 2
    BTN_A: int = 0
    BTN_B: int = 1
    BTN_X: int = 3
    BTN_Y: int = 4

    def __init__(self, mock: bool = False):
        self.mock = bool(mock)
        self._pygame = None
        self._joy = None
        self.device_name: str = "Mock Xbox Series X Controller" if self.mock else ""
        self.connected: bool = self.mock

        self.height: float = self.HEIGHT_MAX
        self.estop_latched: bool = False

        if not self.mock:
            self._init_pygame()

    def _init_pygame(self) -> None:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        try:
            import pygame

            pygame.init()
            pygame.joystick.init()
            self._pygame = pygame
            if pygame.joystick.get_count() > 0:
                self._joy = pygame.joystick.Joystick(0)
                self._joy.init()
                self.device_name = self._joy.get_name()
                self.connected = True
            else:
                self.connected = False
        except Exception:
            self.connected = False

    @classmethod
    def _apply_deadzone(cls, val: float) -> float:
        if abs(val) < cls.DEADZONE:
            return 0.0
        sign = 1.0 if val > 0 else -1.0
        return sign * min(1.0, (abs(val) - cls.DEADZONE) / (1.0 - cls.DEADZONE))

    def map_raw_inputs(
        self,
        axes: Dict[int, float],
        buttons: Dict[int, int],
        hat: Tuple[int, int] = (0, 0),
        dt: float = 0.02,
        connected: bool = True,
    ) -> GamepadCommand:
        """Pure-function style mapper from raw axes/buttons/hat to safe Qmini velocity & height."""
        self.connected = bool(connected)
        if not self.connected:
            return GamepadCommand(
                vx=0.0,
                vyaw=0.0,
                height=self.height,
                mode="stand",
                estop=self.estop_latched,
                connected=False,
                device_name=self.device_name,
            )

        # B button -> immediate E-STOP latch
        if buttons.get(self.BTN_B, 0):
            self.estop_latched = True
            return GamepadCommand(
                vx=0.0,
                vyaw=0.0,
                height=self.height,
                mode="stand",
                estop=True,
                connected=True,
                device_name=self.device_name,
            )

        # A button -> reset to nominal stand (H=0.454, zero velocity)
        if buttons.get(self.BTN_A, 0):
            self.height = self.HEIGHT_MAX
            return GamepadCommand(
                vx=0.0,
                vyaw=0.0,
                height=self.height,
                mode="stand",
                estop=self.estop_latched,
                stand_reset=True,
                connected=True,
                device_name=self.device_name,
            )

        # Axis 1 (lefty): up is -1.0 -> invert for forward (+vx)
        raw_fwd = -float(axes.get(self.AXIS_LEFT_Y, 0.0))
        scaled_fwd = self._apply_deadzone(raw_fwd)
        if scaled_fwd >= 0.0:
            vx = scaled_fwd * self.MAX_VX_FWD
        else:
            vx = scaled_fwd * self.MAX_VX_REV

        # Axis 2 (rightx): left is -1.0 -> invert for CCW (+vyaw)
        raw_turn = -float(axes.get(self.AXIS_RIGHT_X, 0.0))
        scaled_turn = self._apply_deadzone(raw_turn)
        vyaw = scaled_turn * self.MAX_VYAW

        # Height adjust via Hat 0 Up/Down or Y/X buttons
        hy = int(hat[1]) if len(hat) >= 2 else 0
        if buttons.get(self.BTN_Y, 0):
            hy = 1
        elif buttons.get(self.BTN_X, 0):
            hy = -1
        if hy != 0:
            self.height = max(
                self.HEIGHT_MIN,
                min(self.HEIGHT_MAX, self.height + float(hy) * self.HEIGHT_SLEW_SPEED * float(dt)),
            )

        mode = "walk" if (abs(vx) > 1e-4 or abs(vyaw) > 1e-4) else "stand"
        return GamepadCommand(
            vx=round(vx, 4),
            vyaw=round(vyaw, 4),
            height=round(self.height, 4),
            mode=mode,
            estop=self.estop_latched,
            connected=True,
            device_name=self.device_name,
        )

    def update(self, dt: float = 0.02, mock_state: Optional[Dict[str, Any]] = None) -> GamepadCommand:
        """Poll hardware pygame events or apply mock_state for testing."""
        if self.mock:
            if mock_state is None:
                return GamepadCommand(
                    vx=0.0,
                    vyaw=0.0,
                    height=self.height,
                    mode="stand",
                    estop=self.estop_latched,
                    connected=True,
                    device_name=self.device_name,
                )
            return self.map_raw_inputs(
                axes=mock_state.get("axes", {}),
                buttons=mock_state.get("buttons", {}),
                hat=tuple(mock_state.get("hat", (0, 0))),
                dt=dt,
                connected=bool(mock_state.get("connected", True)),
            )

        if self._pygame is None:
            return self.map_raw_inputs({}, {}, (0, 0), dt=dt, connected=False)

        try:
            for ev in self._pygame.event.get():
                if ev.type == getattr(self._pygame, "JOYDEVICEREMOVED", -1):
                    self._joy = None
                    self.connected = False
                    return self.map_raw_inputs({}, {}, (0, 0), dt=dt, connected=False)
                if ev.type == getattr(self._pygame, "JOYDEVICEADDED", -1) and self._joy is None:
                    self._joy = self._pygame.joystick.Joystick(0)
                    self._joy.init()
                    self.device_name = self._joy.get_name()
                    self.connected = True

            if self._joy is None or self._pygame.joystick.get_count() == 0:
                self.connected = False
                return self.map_raw_inputs({}, {}, (0, 0), dt=dt, connected=False)

            n_axes = self._joy.get_numaxes()
            n_btns = self._joy.get_numbuttons()
            n_hats = self._joy.get_numhats()
            axes = {i: float(self._joy.get_axis(i)) for i in range(n_axes)}
            buttons = {i: int(self._joy.get_button(i)) for i in range(n_btns)}
            hat = tuple(self._joy.get_hat(0)) if n_hats > 0 else (0, 0)
            return self.map_raw_inputs(axes, buttons, hat, dt=dt, connected=True)
        except Exception:
            self.connected = False
            return self.map_raw_inputs({}, {}, (0, 0), dt=dt, connected=False)

    def close(self) -> None:
        if self._pygame is not None:
            try:
                self._pygame.quit()
            except Exception:
                pass
            self._pygame = None
            self._joy = None
