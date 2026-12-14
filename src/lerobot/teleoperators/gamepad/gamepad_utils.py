#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

from ..utils import TeleopEvents


class InputController:
    """Base class for input controllers that generate motion deltas."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0):
        self.x_step_size = x_step_size
        self.y_step_size = y_step_size
        self.z_step_size = z_step_size
        self.running = True
        self.episode_end_status = None
        self.intervention_flag = False
        self.open_gripper_command = False
        self.close_gripper_command = False

    def start(self):
        pass

    def stop(self):
        pass

    def get_deltas(self):
        return 0.0, 0.0, 0.0

    def update(self):
        pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def get_episode_end_status(self):
        status = self.episode_end_status
        self.episode_end_status = None
        return status

    def should_intervene(self):
        return self.intervention_flag

    def gripper_command(self):
        if self.open_gripper_command == self.close_gripper_command:
            return "stay"
        elif self.open_gripper_command:
            return "open"
        elif self.close_gripper_command:
            return "close"


class KeyboardController(InputController):
    """Generate motion deltas from keyboard input."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0):
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.key_states = {
            "forward_x": False,
            "backward_x": False,
            "forward_y": False,
            "backward_y": False,
            "forward_z": False,
            "backward_z": False,
            "quit": False,
            "success": False,
            "failure": False,
        }
        self.listener = None

    def start(self):
        from pynput import keyboard

        def on_press(key):
            try:
                if key == keyboard.Key.up:
                    self.key_states["forward_x"] = True
                elif key == keyboard.Key.down:
                    self.key_states["backward_x"] = True
                elif key == keyboard.Key.left:
                    self.key_states["forward_y"] = True
                elif key == keyboard.Key.right:
                    self.key_states["backward_y"] = True
                elif key == keyboard.Key.shift:
                    self.key_states["backward_z"] = True
                elif key == keyboard.Key.shift_r:
                    self.key_states["forward_z"] = True
                elif key == keyboard.Key.esc:
                    self.key_states["quit"] = True
                    self.running = False
                    return False
                elif key == keyboard.Key.enter:
                    self.key_states["success"] = True
                    self.episode_end_status = TeleopEvents.SUCCESS
                elif key == keyboard.Key.backspace:
                    self.key_states["failure"] = True
                    self.episode_end_status = TeleopEvents.FAILURE
            except AttributeError:
                pass

        def on_release(key):
            try:
                if key == keyboard.Key.up:
                    self.key_states["forward_x"] = False
                elif key == keyboard.Key.down:
                    self.key_states["backward_x"] = False
                elif key == keyboard.Key.left:
                    self.key_states["forward_y"] = False
                elif key == keyboard.Key.right:
                    self.key_states["backward_y"] = False
                elif key == keyboard.Key.shift:
                    self.key_states["backward_z"] = False
                elif key == keyboard.Key.shift_r:
                    self.key_states["forward_z"] = False
                elif key == keyboard.Key.enter:
                    self.key_states["success"] = False
                elif key == keyboard.Key.backspace:
                    self.key_states["failure"] = False
            except AttributeError:
                pass

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()

        print("Keyboard controls:")
        print("  Arrow keys: Move in X-Y plane")
        print("  Shift and Shift_R: Move in Z axis")
        print("  Enter: End episode with SUCCESS")
        print("  Backspace: End episode with FAILURE")
        print("  ESC: Exit")

    def stop(self):
        if self.listener and self.listener.is_alive():
            self.listener.stop()

    def get_deltas(self):
        delta_x = delta_y = delta_z = 0.0

        if self.key_states["forward_x"]:
            delta_x += self.x_step_size
        if self.key_states["backward_x"]:
            delta_x -= self.x_step_size
        if self.key_states["forward_y"]:
            delta_y += self.y_step_size
        if self.key_states["backward_y"]:
            delta_y -= self.y_step_size
        if self.key_states["forward_z"]:
            delta_z += self.z_step_size
        if self.key_states["backward_z"]:
            delta_z -= self.z_step_size

        return delta_x, delta_y, delta_z


class GamepadController(InputController):
    """Generate motion deltas from gamepad input (Xbox 360 controller on Linux).

    Xbox 360 controller mapping (Linux/pygame, axes=6, buttons=11, hats=1):
      Left stick:  Axis 0 (X), Axis 1 (Y) -> move in X-Y plane (delta_y / delta_x)
      Right stick: Axis 4 (Y) -> move in Z axis (vertical)
      LT: Axis 2 -> open gripper (range -1 released to +1 pressed)
      RT: Axis 5 -> close gripper (range -1 released to +1 pressed)
      Start: Button 7 -> toggle intervention
      Y: Button 3 -> episode SUCCESS
      A: Button 0 -> episode FAILURE
      X: Button 2 -> rerecord episode
      B: Button 1 -> re-print the control legend
    """

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0, deadzone=0.1):
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.deadzone = deadzone
        self.joystick = None
        self.intervention_flag = False

    def start(self):
        import pygame

        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            logging.error("No gamepad detected. Please connect a gamepad and try again.")
            self.running = False
            return

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()

        logging.info(
            f"Initialized gamepad: {self.joystick.get_name()} "
            f"(axes={self.joystick.get_numaxes()}, buttons={self.joystick.get_numbuttons()}, "
            f"hats={self.joystick.get_numhats()})"
        )

        self._print_controls()

    @staticmethod
    def _print_controls():
        print("\n=== Gamepad Controls ===")
        print("  Left stick      : X-Y plane movement")
        print("  Right stick U/D : Z axis (up/down)")
        print("  LT / RT         : Open / Close gripper")
        print("  START (button 7): Toggle intervention (on=manual, off=idle)")
        print("  Y (button 3)    : SUCCESS - save to success/")
        print("  B (button 1)    : NEAR SUCCESS - save to near_success/")
        print("  A (button 0)    : FAILURE - save to failure/")
        print("  X (button 2)    : RERECORD - discard & redo")
        print("===========================\n")

    def stop(self):
        import pygame

        if pygame.joystick.get_init():
            if self.joystick:
                self.joystick.quit()
            pygame.joystick.quit()
        pygame.quit()

    def update(self):
        import pygame

        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN:
                if event.button == 3:  # Y
                    self.episode_end_status = TeleopEvents.SUCCESS
                    self.intervention_flag = False
                    print("[Gamepad] Y = SUCCESS - saving episode")
                elif event.button == 0:  # A
                    self.episode_end_status = TeleopEvents.FAILURE
                    self.intervention_flag = False
                    print("[Gamepad] A = FAILURE - ending episode")
                elif event.button == 2:  # X
                    self.episode_end_status = TeleopEvents.RERECORD_EPISODE
                    print("[Gamepad] X = RERECORD - discarding current episode")
                elif event.button == 1:  # B
                    self.episode_end_status = TeleopEvents.NEAR_SUCCESS
                    self.intervention_flag = False
                    print("[Gamepad] B = NEAR SUCCESS - saving episode")
                elif event.button == 7:  # Start
                    self.intervention_flag = not self.intervention_flag
                    if self.intervention_flag:
                        print("[Gamepad] START -> Intervention ON (manual control)")
                    else:
                        print("[Gamepad] START -> Intervention OFF (idle)")

        # LT (axis 2): -1 released, +1 fully pressed -> open gripper
        # RT (axis 5): -1 released, +1 fully pressed -> close gripper
        lt_value = self.joystick.get_axis(2)
        rt_value = self.joystick.get_axis(5)
        self.open_gripper_command = lt_value > 0.0
        self.close_gripper_command = rt_value > 0.0

    def get_deltas(self):
        import pygame

        if self.joystick is None:
            return 0.0, 0.0, 0.0

        try:
            # Left stick: axis 0 = left/right, axis 1 = up/down
            y_input = self.joystick.get_axis(0)
            x_input = self.joystick.get_axis(1)

            # Right stick vertical (axis 4): up/down for Z
            z_input = self.joystick.get_axis(4)

            # Apply deadzone
            x_input = 0 if abs(x_input) < self.deadzone else x_input
            y_input = 0 if abs(y_input) < self.deadzone else y_input
            z_input = 0 if abs(z_input) < self.deadzone else z_input

            delta_x = -x_input * self.x_step_size
            delta_y = -y_input * self.y_step_size
            delta_z = -z_input * self.z_step_size

            return delta_x, delta_y, delta_z

        except pygame.error as e:
            logging.error(f"Gamepad read error: {e}")
            return 0.0, 0.0, 0.0


class GamepadControllerHID(InputController):
    """Generate motion deltas from gamepad input using HIDAPI (macOS fallback)."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0, deadzone=0.1):
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.deadzone = deadzone
        self.device = None
        self.device_info = None

        self.left_x = 0.0
        self.left_y = 0.0
        self.right_x = 0.0
        self.right_y = 0.0

        self.buttons = {}
        self._start_pressed = False

    def find_device(self):
        import hid

        devices = hid.enumerate()
        for device in devices:
            device_name = device["product_string"]
            if any(controller in device_name for controller in ["Logitech", "Xbox", "PS4", "PS5"]):
                return device

        logging.error(
            "No gamepad found, check the connection and the product string in HID to add your gamepad"
        )
        return None

    def start(self):
        import hid

        self.device_info = self.find_device()
        if not self.device_info:
            self.running = False
            return

        try:
            logging.info(f"Connecting to gamepad at path: {self.device_info['path']}")
            self.device = hid.device()
            self.device.open_path(self.device_info["path"])
            self.device.set_nonblocking(1)

            manufacturer = self.device.get_manufacturer_string()
            product = self.device.get_product_string()
            logging.info(f"Connected to {manufacturer} {product}")

        except OSError as e:
            logging.error(f"Error opening gamepad: {e}")
            self.running = False

    def stop(self):
        if self.device:
            self.device.close()
            self.device = None

    def update(self):
        for _ in range(10):
            self._update()

    def _update(self):
        if not self.device or not self.running:
            return

        try:
            data = self.device.read(64)
            if data and len(data) >= 8:
                self.left_y = (data[1] - 128) / 128.0
                self.left_x = (data[2] - 128) / 128.0
                self.right_x = (data[3] - 128) / 128.0
                self.right_y = (data[4] - 128) / 128.0

                self.left_y = 0 if abs(self.left_y) < self.deadzone else self.left_y
                self.left_x = 0 if abs(self.left_x) < self.deadzone else self.left_x
                self.right_x = 0 if abs(self.right_x) < self.deadzone else self.right_x
                self.right_y = 0 if abs(self.right_y) < self.deadzone else self.right_y

                buttons = data[5]

                # Toggle intervention on Start button
                start_pressed = bool(data[6] & 0x20) if len(data) > 6 else False
                if start_pressed and not self._start_pressed:
                    self.intervention_flag = not self.intervention_flag
                self._start_pressed = start_pressed

                # LT/RT for gripper
                self.open_gripper_command = data[6] in [8, 10, 12]
                self.close_gripper_command = data[6] in [4, 6, 12]

                # Y = success, A = failure, X = rerecord
                if buttons & 1 << 7:
                    self.episode_end_status = TeleopEvents.SUCCESS
                    self.intervention_flag = False
                elif buttons & 1 << 5:
                    self.episode_end_status = TeleopEvents.FAILURE
                    self.intervention_flag = False
                elif buttons & 1 << 4:
                    self.episode_end_status = TeleopEvents.RERECORD_EPISODE
                else:
                    self.episode_end_status = None

        except OSError as e:
            logging.error(f"Error reading from gamepad: {e}")

    def get_deltas(self):
        delta_x = -self.left_x * self.x_step_size
        delta_y = -self.left_y * self.y_step_size
        delta_z = -self.right_y * self.z_step_size

        return delta_x, delta_y, delta_z
