# To Run on the host
'''
PYTHONPATH=src python -m lerobot.robots.xlerobot.xlerobot_host --robot.id=my_xlerobot
'''

# To Run the teleop:
'''
PYTHONPATH=src python -m examples.xlerobot.teleoperate_joycon
'''

# Base speed control instructions:
# - When holding any base control button (X forward, B backward, Y left turn, A right turn), speed will linearly accelerate to maximum speed
# - After releasing the button, speed will linearly decelerate to 0
# - You can adjust the acceleration and deceleration slopes by modifying the following parameters:
#   * BASE_ACCELERATION_RATE: acceleration slope (speed/second)
#   * BASE_DECELERATION_RATE: deceleration slope (speed/second)
#   * BASE_MAX_SPEED: maximum speed multiplier

import time
import numpy as np
import math

try:
    from pynput import keyboard as pynput_keyboard
except Exception:
    pynput_keyboard = None

from lerobot.robots.xlerobot import XLerobotConfig, XLerobot
# from lerobot.utils.robot_utils import busy_wait
from lerobot.utils.robot_utils import precise_sleep
# from lerobot.utils.visualization_utils import _init_rerun, log_rerun_data
from lerobot.model.SO101Robot import SO101Kinematics
from joyconrobotics import JoyconRobotics

LEFT_JOINT_MAP = {
    "shoulder_pan": "left_arm_shoulder_pan",
    "shoulder_lift": "left_arm_shoulder_lift",
    "elbow_flex": "left_arm_elbow_flex",
    "wrist_flex": "left_arm_wrist_flex",
    "wrist_roll": "left_arm_wrist_roll",
    "gripper": "left_arm_gripper",
}
RIGHT_JOINT_MAP = {
    "shoulder_pan": "right_arm_shoulder_pan",
    "shoulder_lift": "right_arm_shoulder_lift",
    "elbow_flex": "right_arm_elbow_flex",
    "wrist_flex": "right_arm_wrist_flex",
    "wrist_roll": "right_arm_wrist_roll",
    "gripper": "right_arm_gripper",
}

HEAD_MOTOR_MAP = {
    "head_motor_1": "head_motor_1",
    "head_motor_2": "head_motor_2",
}

# ===== Safety posture tuning (degrees) =====
# Tune these values for your hardware so the robot rests stably when teleop stops.
SAFE_ARM_POSE = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -70.0,
    "elbow_flex": 100.0,
    "wrist_flex": -70.0,
    "wrist_roll": 0.0,
    "gripper": 10.0,
}
SAFE_HEAD_POSE = {
    "head_motor_1": 0.0,
    "head_motor_2": 0.0,
}

class FixedAxesJoyconRobotics(JoyconRobotics):
    def __init__(self, device, **kwargs):
        # Protect against race: base class may start update loop before subclass fields are ready.
        self._custom_ready = False
        self.joycon_stick_v_0 = 2048
        self.joycon_stick_h_0 = 2048

        super().__init__(device, **kwargs)
        
        # Set different center values for left and right Joy-Cons
        if self.joycon.is_right():
            self.joycon_stick_v_0 = 1900
            self.joycon_stick_h_0 = 2100
        else:  # left Joy-Con
            self.joycon_stick_v_0 = 2300
            self.joycon_stick_h_0 = 2000
        
        # Gripper control related variables
        self.gripper_speed = 0.4  # Gripper open/close speed (degrees/frame)
        self.gripper_direction = 1  # 1 means open, -1 means close
        self.gripper_min = 0  # Minimum angle (fully closed)
        self.gripper_max = 90  # Maximum angle (fully open)
        self.last_gripper_button_state = 0  # Record previous frame button state for detecting press events

        self._custom_ready = True
    
    def common_update(self):
        # If subclass fields are not ready yet, avoid touching custom calibration fields.
        if not getattr(self, "_custom_ready", False):
            return getattr(self, "position", [0.0, 0.0, 0.0]), getattr(self, "gripper_state", 0.0), 0

        # Modified update logic: joystick only controls fixed axes
        speed_scale = 0.001
        
        # Get current orientation data to print pitch
        orientation_rad = self.get_orientation()
        roll, pitch, yaw = orientation_rad

        
        # Vertical joystick: controls X and Z axes (forward/backward)
        joycon_stick_v = self.joycon.get_stick_right_vertical() if self.joycon.is_right() else self.joycon.get_stick_left_vertical()
        joycon_stick_v_threshold = 300
        joycon_stick_v_range = 1000
        if joycon_stick_v > joycon_stick_v_threshold + self.joycon_stick_v_0:
            self.position[0] += speed_scale * (joycon_stick_v - self.joycon_stick_v_0) / joycon_stick_v_range *self.dof_speed[0] * self.direction_reverse[0] * math.cos(pitch)
            self.position[2] += speed_scale * (joycon_stick_v - self.joycon_stick_v_0) / joycon_stick_v_range *self.dof_speed[1] * self.direction_reverse[1] * math.sin(pitch)
        elif joycon_stick_v < self.joycon_stick_v_0 - joycon_stick_v_threshold:
            self.position[0] += speed_scale * (joycon_stick_v - self.joycon_stick_v_0) / joycon_stick_v_range *self.dof_speed[0] * self.direction_reverse[0] * math.cos(pitch)
            self.position[2] += speed_scale * (joycon_stick_v - self.joycon_stick_v_0) / joycon_stick_v_range *self.dof_speed[1] * self.direction_reverse[1] * math.sin(pitch)
        
        # Horizontal joystick: only controls Y axis (left/right)
        joycon_stick_h = self.joycon.get_stick_right_horizontal() if self.joycon.is_right() else self.joycon.get_stick_left_horizontal()
        joycon_stick_h_threshold = 300
        joycon_stick_h_range = 1000
        if joycon_stick_h > joycon_stick_h_threshold + self.joycon_stick_h_0:
            self.position[1] += speed_scale * (joycon_stick_h - self.joycon_stick_h_0) / joycon_stick_h_range * self.dof_speed[1] * self.direction_reverse[1]
        elif joycon_stick_h < self.joycon_stick_h_0 - joycon_stick_h_threshold:
            self.position[1] += speed_scale * (joycon_stick_h - self.joycon_stick_h_0) / joycon_stick_h_range * self.dof_speed[1] * self.direction_reverse[1]
        
        # Z-axis button control
        joycon_button_up = self.joycon.get_button_r() if self.joycon.is_right() else self.joycon.get_button_l()
        if joycon_button_up == 1:
            self.position[2] += speed_scale * self.dof_speed[2] * self.direction_reverse[2]
        
        joycon_button_down = self.joycon.get_button_r_stick() if self.joycon.is_right() else self.joycon.get_button_l_stick()
        if joycon_button_down == 1:
            self.position[2] -= speed_scale * self.dof_speed[2] * self.direction_reverse[2]
        
        # Home button reset logic (simplified version)
        joycon_button_home = self.joycon.get_button_home() if self.joycon.is_right() else self.joycon.get_button_capture()
        if joycon_button_home == 1:
            self.position = self.offset_position_m.copy()
        
        # Gripper control logic (hold for linear increase/decrease mode)
        for event_type, status in self.button.events():
            if (self.joycon.is_right() and event_type == 'plus' and status == 1) or (self.joycon.is_left() and event_type == 'minus' and status == 1):
                self.reset_button = 1
                self.reset_joycon()
            elif self.joycon.is_right() and event_type == 'a':
                self.next_episode_button = status
            elif self.joycon.is_right() and event_type == 'y':
                self.restart_episode_button = status
            else: 
                self.reset_button = 0
        
        # Gripper button state detection and direction control
        gripper_button_pressed = False
        if self.joycon.is_right():
            # Right Joy-Con uses ZR button
            if not self.change_down_to_gripper:
                gripper_button_pressed = self.joycon.get_button_zr() == 1
            else:
                gripper_button_pressed = self.joycon.get_button_stick_r_btn() == 1
        else:
            # Left Joy-Con uses ZL button
            if not self.change_down_to_gripper:
                gripper_button_pressed = self.joycon.get_button_zl() == 1
            else:
                gripper_button_pressed = self.joycon.get_button_stick_l_btn() == 1
        
        # Detect button press events (from 0 to 1) to change direction
        if gripper_button_pressed and self.last_gripper_button_state == 0:
            # Button just pressed, change direction
            self.gripper_direction *= -1
            print(f"[GRIPPER] Direction changed to: {'Open' if self.gripper_direction == 1 else 'Close'}")
        
        # Update button state record
        self.last_gripper_button_state = gripper_button_pressed
        
        # Linear control of gripper open/close when holding gripper button
        if gripper_button_pressed:
            # Check if exceeding limits
            new_gripper_state = self.gripper_state + self.gripper_direction * self.gripper_speed
            
            # If exceeding limits, stop moving
            if new_gripper_state >= self.gripper_min and new_gripper_state <= self.gripper_max:
                self.gripper_state = new_gripper_state
            # If exceeding limits, stay at current position, don't change direction

        

        # Button control state
        if self.joycon.is_right():
            if self.next_episode_button == 1:
                self.button_control = 1
            elif self.restart_episode_button == 1:
                self.button_control = -1
            elif self.reset_button == 1:
                self.button_control = 8
            else:
                self.button_control = 0
        
        return self.position, self.gripper_state, self.button_control
    
class SimpleTeleopArm:
    def __init__(self, joint_map, initial_obs, kinematics, prefix="right", kp=1):
        self.joint_map = joint_map
        self.prefix = prefix
        self.kp = kp
        self.kinematics = kinematics
        
        # Initial joint positions
        self.joint_positions = {
            "shoulder_pan": initial_obs[f"{prefix}_arm_shoulder_pan.pos"],
            "shoulder_lift": initial_obs[f"{prefix}_arm_shoulder_lift.pos"],
            "elbow_flex": initial_obs[f"{prefix}_arm_elbow_flex.pos"],
            "wrist_flex": initial_obs[f"{prefix}_arm_wrist_flex.pos"],
            "wrist_roll": initial_obs[f"{prefix}_arm_wrist_roll.pos"],
            "gripper": initial_obs[f"{prefix}_arm_gripper.pos"],
        }
        
        # Set initial x/y to fixed values
        self.current_x = 0.1629
        self.current_y = 0.1131
        self.pitch = 0.0
        
        # Set step size
        self.degree_step = 2
        self.xy_step = 0.005

        # IK continuity guard: limit per-cycle IK target change (prevents flips without getting stuck)
        self.max_ik_step_deg = 4.0

        # Input cleanup to avoid post-release drift from tiny Joy-Con bias.
        self.deadzone_xyz = 0.03
        self.deadzone_y = 0.03
        self.deadzone_roll = 0.06
        self.deadzone_pitch = 0.06
        self.idle_freeze_after_s = 0.08
        self.last_active_ts = time.time()

        # P control target positions, set to zero position
        self.target_positions = {
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 0.0,
            "wrist_roll": 0.0,
            "gripper": 0.0,
        }
        self.zero_pos = {
            'shoulder_pan': 0.0,
            'shoulder_lift': 0.0,
            'elbow_flex': 0.0,
            'wrist_flex': 0.0,
            'wrist_roll': 0.0,
            'gripper': 0.0
        }

        # "Safe" parked posture to reduce forward falling when teleop stops.
        self.safe_pos = SAFE_ARM_POSE.copy()

    def move_to_zero_position(self, robot):
        print(f"[{self.prefix}] Moving to Zero Position: {self.zero_pos} ......")
        self.target_positions = self.zero_pos.copy()
        
        # Reset kinematics variables to initial state
        self.current_x = 0.1629
        self.current_y = 0.1131
        self.pitch = 0.0
        
        # Explicitly set wrist_flex
        self.target_positions["wrist_flex"] = 0.0
        
        action = self.p_control_action(robot)
        robot.send_action(action)

    def move_to_safe_position(self, robot):
        print(f"[{self.prefix}] Moving to SAFE Position: {self.safe_pos} ......")
        self.target_positions = self.safe_pos.copy()

    @staticmethod
    def _step_towards(current, target, max_step):
        delta = target - current
        if abs(delta) <= max_step:
            return target
        return current + max_step * (1 if delta > 0 else -1)

    def _ik_candidates_with_branch(self, x, y):
        """Return IK candidates (elbow branches) as (shoulder_lift_deg, elbow_flex_deg)."""
        l1 = self.kinematics.l1
        l2 = self.kinematics.l2

        theta1_offset = math.atan2(0.028, 0.11257)
        theta2_offset = math.atan2(0.0052, 0.1349) + theta1_offset

        r = math.sqrt(x**2 + y**2)
        r_max = l1 + l2
        if r > r_max:
            scale_factor = r_max / r
            x *= scale_factor
            y *= scale_factor
            r = r_max

        r_min = abs(l1 - l2)
        if r < r_min and r > 0:
            scale_factor = r_min / r
            x *= scale_factor
            y *= scale_factor
            r = r_min

        cos_theta2 = -(r**2 - l1**2 - l2**2) / (2 * l1 * l2)
        cos_theta2 = max(-1.0, min(1.0, cos_theta2))
        acos_v = math.acos(cos_theta2)

        beta = math.atan2(y, x)
        candidates = []
        # Two elbow branches
        for theta2 in (math.pi - acos_v, math.pi + acos_v):
            gamma = math.atan2(l2 * math.sin(theta2), l1 + l2 * math.cos(theta2))
            theta1 = beta + gamma

            joint2 = theta1 + theta1_offset
            joint3 = theta2 + theta2_offset

            joint2 = max(-0.1, min(3.45, joint2))
            joint3 = max(-0.2, min(math.pi, joint3))

            joint2_deg = 90 - math.degrees(joint2)
            joint3_deg = math.degrees(joint3) - 90
            candidates.append((joint2_deg, joint3_deg))

        # De-duplicate numerically close candidates
        uniq = []
        for c in candidates:
            if not any(abs(c[0]-u[0]) < 1e-6 and abs(c[1]-u[1]) < 1e-6 for u in uniq):
                uniq.append(c)
        return uniq

    @staticmethod
    def _apply_deadzone(v, dz):
        return 0.0 if abs(v) < dz else v

    def handle_joycon_input(self, joycon_pose, gripper_state, obs=None, now=None):
        """Handle Joy-Con input, update arm control - based on 6_so100_joycon_ee_control.py"""
        x, y, z, roll_, pitch_, yaw = joycon_pose
        now = time.time() if now is None else now

        # Remove tiny resting-stick/IMU bias so release actually stops.
        x = self._apply_deadzone(x, self.deadzone_xyz)
        y = self._apply_deadzone(y, self.deadzone_y)
        z = self._apply_deadzone(z, self.deadzone_xyz)
        roll_ = self._apply_deadzone(roll_, self.deadzone_roll)
        pitch_ = self._apply_deadzone(pitch_, self.deadzone_pitch)

        is_active = any(abs(v) > 0 for v in (x, y, z, roll_, pitch_))
        if is_active:
            self.last_active_ts = now
        elif obs is not None and (now - self.last_active_ts) >= self.idle_freeze_after_s:
            # Freeze targets to current pose after a short idle window.
            for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"):
                self.target_positions[j] = obs[f"{self.prefix}_arm_{j}.pos"]
            return

        # Calculate pitch control - consistent with 6_so100_joycon_ee_control.py
        # Clamp to avoid sudden wrist-driven dives when IMU pitch spikes/wraps.
        pitch = -pitch_ * 60 + 10
        pitch = max(-35.0, min(35.0, pitch))
        
        # Set coordinates - consistent with 6_so100_joycon_ee_control.py
        current_x = 0.1629 + x
        current_y = 0.1131 + z
        
        # Calculate roll - consistent with 6_so100_joycon_ee_control.py
        roll = roll_ * 45
        
        print(f"[{self.prefix}] pitch: {pitch}")
        
        # Add y value to control shoulder_pan joint.
        # Keep range conservative to avoid wrap-around jumps at ±180°.
        y_scale = 120.0
        shoulder_pan_target = y * y_scale
        self.target_positions["shoulder_pan"] = max(-170.0, min(170.0, shoulder_pan_target))
        
        # Use inverse kinematics with branch continuity to avoid elbow-branch flips.
        try:
            prev_joint2 = self.target_positions["shoulder_lift"]
            prev_joint3 = self.target_positions["elbow_flex"]

            candidates = self._ik_candidates_with_branch(current_x, current_y)
            if not candidates:
                raise RuntimeError("No IK candidates")

            # Pick the branch closest to previous target (continuity criterion)
            joint2_target, joint3_target = min(
                candidates,
                key=lambda c: abs(c[0] - prev_joint2) + abs(c[1] - prev_joint3),
            )

            # Never hard-reject IK jumps (that causes lock-up at boundary).
            # Instead move toward the selected branch target with a bounded step.
            self.target_positions["shoulder_lift"] = self._step_towards(
                prev_joint2,
                joint2_target,
                self.max_ik_step_deg,
            )
            self.target_positions["elbow_flex"] = self._step_towards(
                prev_joint3,
                joint3_target,
                self.max_ik_step_deg,
            )
        except Exception as e:
            print(f"[{self.prefix}] IK failed: {e}")
        
        # Set wrist_flex - consistent with 6_so100_joycon_ee_control.py
        self.target_positions["wrist_flex"] = -self.target_positions["shoulder_lift"] - self.target_positions["elbow_flex"] + pitch
        
        # Set wrist_roll - consistent with 6_so100_joycon_ee_control.py
        self.target_positions["wrist_roll"] = roll
        
        # Gripper control - now set directly in main loop, no need to handle here
        pass

    @staticmethod
    def _angle_diff_deg(target, current):
        """Return shortest signed angular difference in degrees ([-180, 180))."""
        return (target - current + 180.0) % 360.0 - 180.0

    def p_control_action(self, robot, obs=None):
        if obs is None:
            obs = robot.get_observation()
        current = {j: obs[f"{self.prefix}_arm_{j}.pos"] for j in self.joint_map}
        action = {}

        angular_joints = {"shoulder_pan", "wrist_roll"}
        for j in self.target_positions:
            if j in angular_joints:
                error = self._angle_diff_deg(self.target_positions[j], current[j])
            else:
                error = self.target_positions[j] - current[j]
            control = self.kp * error
            action[f"{self.joint_map[j]}.pos"] = current[j] + control
        return action

class SimpleHeadControl:
    def __init__(self, initial_obs, kp=1):
        self.kp = kp
        self.degree_step = 2  # Move 2 degrees each time
        # Initialize head motor positions
        self.target_positions = {
            "head_motor_1": initial_obs.get("head_motor_1.pos", 0.0),
            "head_motor_2": initial_obs.get("head_motor_2.pos", 0.0),
        }
        self.zero_pos = {"head_motor_1": 0.0, "head_motor_2": 0.0}

    def move_to_zero_position(self, robot):
        print("[HEAD] Moving to Zero Position: {self.zero_pos} ......")
        self.target_positions = self.zero_pos.copy()
        action = self.p_control_action(robot)
        robot.send_action(action)

    def handle_joycon_input(self, joycon):
        """Handle left Joy-Con directional pad input to control head motors"""
        # Get left Joy-Con directional pad state
        button_up = joycon.joycon.get_button_up()      # Up: head_motor_1+
        button_down = joycon.joycon.get_button_down()  # Down: head_motor_1-
        button_left = joycon.joycon.get_button_left()  # Left: head_motor_2+
        button_right = joycon.joycon.get_button_right() # Right: head_motor_2-
        
        if button_up == 1:
            self.target_positions["head_motor_2"] += self.degree_step
            print(f"[HEAD] head_motor_2: {self.target_positions['head_motor_2']}")
        if button_down == 1:
            self.target_positions["head_motor_2"] -= self.degree_step
            print(f"[HEAD] head_motor_2: {self.target_positions['head_motor_2']}")
        if button_left == 1:
            self.target_positions["head_motor_1"] += self.degree_step
            print(f"[HEAD] head_motor_1: {self.target_positions['head_motor_1']}")
        if button_right == 1:
            self.target_positions["head_motor_1"] -= self.degree_step
            print(f"[HEAD] head_motor_1: {self.target_positions['head_motor_1']}")

    def p_control_action(self, robot, obs=None):
        if obs is None:
            obs = robot.get_observation()
        action = {}
        for motor in self.target_positions:
            current = obs.get(f"{HEAD_MOTOR_MAP[motor]}.pos", 0.0)
            error = self.target_positions[motor] - current
            control = self.kp * error
            action[f"{HEAD_MOTOR_MAP[motor]}.pos"] = current + control
        return action

def get_joycon_base_action(joycon, robot):
    """
    Get base control commands from Joy-Con
    X: forward, B: backward, Y: left turn, A: right turn
    """
    # Get button states
    button_x = joycon.joycon.get_button_x()  # forward
    button_b = joycon.joycon.get_button_b()  # backward
    button_y = joycon.joycon.get_button_y()  # left turn
    button_a = joycon.joycon.get_button_a()  # right turn
    
    # Build key set (simulate keyboard input)
    pressed_keys = set()
    
    if button_x == 1:
        pressed_keys.add('k')  # forward
        print("[BASE] Forward")
    if button_b == 1:
        pressed_keys.add('i')  # backward
        print("[BASE] Backward")
    if button_y == 1:
        pressed_keys.add('u')  # left turn
        print("[BASE] Left turn")
    if button_a == 1:
        pressed_keys.add('o')  # right turn
        print("[BASE] Right turn")
    
    # Convert to numpy array and get base action
    keyboard_keys = np.array(list(pressed_keys))
    base_action = robot._from_keyboard_to_base_action(keyboard_keys) or {}
    
    return base_action

# Base speed control parameters - adjustable slopes
BASE_ACCELERATION_RATE = 2.0  # acceleration slope (speed/second)
BASE_DECELERATION_RATE = 2.5  # deceleration slope (speed/second)
BASE_MAX_SPEED = 3.0          # maximum speed multiplier

# Safety hotkeys:
# - Joy-Con combo: hold L + R + both stick buttons (L3 + R3)
# - Keyboard combo: Ctrl+Shift+S (if pynput is available)
SAFE_HOLD_SECONDS = 0.6


class SafetyHotkeys:
    def __init__(self):
        self.safe_requested = False
        self._pressed = set()
        self._listener = None

    def start(self):
        if pynput_keyboard is None:
            print("[SAFE] pynput not available; keyboard combo disabled.")
            return

        def on_press(key):
            self._pressed.add(key)
            has_ctrl = any(
                k in self._pressed
                for k in [
                    pynput_keyboard.Key.ctrl,
                    pynput_keyboard.Key.ctrl_l,
                    pynput_keyboard.Key.ctrl_r,
                ]
            )
            has_shift = any(
                k in self._pressed
                for k in [
                    pynput_keyboard.Key.shift,
                    pynput_keyboard.Key.shift_l,
                    pynput_keyboard.Key.shift_r,
                ]
            )
            has_s = pynput_keyboard.KeyCode.from_char('s') in self._pressed or pynput_keyboard.KeyCode.from_char('S') in self._pressed
            if has_ctrl and has_shift and has_s:
                self.safe_requested = True
                print("[SAFE] Keyboard combo detected (Ctrl+Shift+S)")

        def on_release(key):
            if key in self._pressed:
                self._pressed.remove(key)

        self._listener = pynput_keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.daemon = True
        self._listener.start()

    def stop(self):
        if self._listener is not None:
            self._listener.stop()


def joycon_safe_combo_pressed(joycon_left, joycon_right):
    """Reliable safety combo detection.

    Primary combo: hold L + R + (stick buttons)
    Fallback combo: hold ZL + ZR + (stick buttons)
    """
    try:
        l = joycon_left.joycon.get_button_l() == 1
        r = joycon_right.joycon.get_button_r() == 1
        zl = joycon_left.joycon.get_button_zl() == 1
        zr = joycon_right.joycon.get_button_zr() == 1
        l3 = joycon_left.joycon.get_button_stick_l_btn() == 1
        r3 = joycon_right.joycon.get_button_stick_r_btn() == 1

        primary = l and r and l3 and r3
        fallback = zl and zr and l3 and r3
        return primary or fallback
    except Exception:
        return False

def get_joycon_speed_control(joycon):
    """
    Get speed control from Joy-Con - linear acceleration and deceleration
    Linearly accelerate to maximum speed when holding any base control button, linearly decelerate to 0 when released
    """
    global current_base_speed, last_update_time, is_accelerating
    
    # Initialize global variables
    if 'current_base_speed' not in globals():
        current_base_speed = 0.0
        last_update_time = time.time()
        is_accelerating = False
    
    current_time = time.time()
    dt = current_time - last_update_time
    last_update_time = current_time
    
    # Check if any base control buttons are pressed
    button_x = joycon.joycon.get_button_x()  # forward
    button_b = joycon.joycon.get_button_b()  # backward
    button_y = joycon.joycon.get_button_y()  # left turn
    button_a = joycon.joycon.get_button_a()  # right turn
    
    any_base_button_pressed = any([button_x, button_b, button_y, button_a])
    
    if any_base_button_pressed:
        # Button pressed - accelerate
        if not is_accelerating:
            is_accelerating = True
            print("[BASE] Starting acceleration")
        
        # Linear acceleration
        current_base_speed += BASE_ACCELERATION_RATE * dt
        current_base_speed = min(current_base_speed, BASE_MAX_SPEED)
        
    else:
        # No button pressed - decelerate
        if is_accelerating:
            is_accelerating = False
            print("[BASE] Starting deceleration")
        
        # Linear deceleration
        current_base_speed -= BASE_DECELERATION_RATE * dt
        current_base_speed = max(current_base_speed, 0.0)
    
    # Print current speed (optional, for debugging)
    if abs(current_base_speed) > 0.01:  # Only print when speed is not 0
        print(f"[BASE] Current speed: {current_base_speed:.2f}")
    
    return current_base_speed


def move_all_to_safe_position(robot, left_arm, right_arm, head_control, steps=45, fps=30):
    print("[SAFE] Moving all actuators to safe posture...")
    left_arm.move_to_safe_position(robot)
    right_arm.move_to_safe_position(robot)
    head_control.target_positions = SAFE_HEAD_POSE.copy()

    for _ in range(steps):
        obs = robot.get_observation()
        left_action = left_arm.p_control_action(robot, obs)
        right_action = right_arm.p_control_action(robot, obs)
        head_action = head_control.p_control_action(robot, obs)
        robot.send_action({**left_action, **right_action, **head_action})
        precise_sleep(1.0 / fps)


def main():
    FPS = 30
    
    # Try to use saved calibration file to avoid recalibrating each time
    # You can modify robot_id here to match your robot configuration
    robot_config = XLerobotConfig(id="Luna")  # Can be modified to your robot ID
    robot = XLerobot(robot_config)
    
    try:
        robot.connect()
        print(f"[MAIN] Successfully connected to robot")
        if robot.is_calibrated:
            print(f"[MAIN] Robot is calibrated and ready to use!")
        else:
            print(f"[MAIN] Robot requires calibration")
    except Exception as e:
        print(f"[MAIN] Failed to connect to robot: {e}")
        print(f"[MAIN] Robot config: {robot_config}")
        print(f"[MAIN] Robot: {robot}")
        return

    # _init_rerun(session_name="xlerobot_teleop_joycon")

    # Initialize right Joy-Con controller - based on 6_so100_joycon_ee_control.py
    print("[MAIN] Initializing right Joy-Con controller...")
    joycon_right = FixedAxesJoyconRobotics(
        "right",
        dof_speed=[2, 2, 2, 1, 1, 1]
    )
    print(f"[MAIN] Right Joy-Con controller connected")
    print("[MAIN] Initializing left Joy-Con controller...")
    joycon_left = FixedAxesJoyconRobotics(
        "left",
        dof_speed=[2, 2, 2, 1, 1, 1]
    )
    print(f"[MAIN] Left Joy-Con controller connected")

    # Force a clean neutral reference after both Joy-Cons are connected.
    try:
        joycon_right.reset_joycon()
        joycon_left.reset_joycon()
        precise_sleep(0.3)
        print("[MAIN] Joy-Con neutral reset complete")
    except Exception as e:
        print(f"[MAIN] Joy-Con neutral reset failed: {e}")

    # Init the arm and head instances
    obs = robot.get_observation()
    kin_left = SO101Kinematics()
    kin_right = SO101Kinematics()
    left_arm = SimpleTeleopArm(LEFT_JOINT_MAP, obs, kin_left, prefix="left")
    right_arm = SimpleTeleopArm(RIGHT_JOINT_MAP, obs, kin_right, prefix="right")
    head_control = SimpleHeadControl(obs)

    # Move both arms and head to zero position at start
    left_arm.move_to_zero_position(robot)
    right_arm.move_to_zero_position(robot)
    head_control.move_to_zero_position(robot)

    safety_hotkeys = SafetyHotkeys()
    safety_hotkeys.start()
    safe_combo_started_at = None

    try:
        while True:
            pose_right, gripper_right, control_button_right = joycon_right.get_control()
            print(f"pose_right: {pose_right}, gripper_right: {gripper_right}, control_button_right: {control_button_right}")
            pose_left, gripper_left, control_button_left = joycon_left.get_control()
            print(f"pose_left: {pose_left}, gripper_left: {gripper_left}, control_button_left: {control_button_left}")

            if control_button_right == 8:  # reset button
                print("[MAIN] Reset to zero position!")
                right_arm.move_to_zero_position(robot)
                left_arm.move_to_zero_position(robot)
                head_control.move_to_zero_position(robot)
                continue

            # Joy-Con safety combo: hold L + R + L3 + R3
            if joycon_safe_combo_pressed(joycon_left, joycon_right):
                if safe_combo_started_at is None:
                    safe_combo_started_at = time.time()
                elif time.time() - safe_combo_started_at >= SAFE_HOLD_SECONDS:
                    print("[SAFE] Joy-Con combo detected")
                    move_all_to_safe_position(robot, left_arm, right_arm, head_control, steps=45, fps=FPS)
                    safe_combo_started_at = None
                    continue
            else:
                safe_combo_started_at = None

            # Keyboard safety combo (Ctrl+Shift+S)
            if safety_hotkeys.safe_requested:
                safety_hotkeys.safe_requested = False
                move_all_to_safe_position(robot, left_arm, right_arm, head_control, steps=45, fps=FPS)
                continue

            # Handle gripper control - directly use Joy-Con gripper state
            right_arm.target_positions["gripper"] = gripper_right
            left_arm.target_positions["gripper"] = gripper_left

            # Single observation read per loop to reduce jitter/stepping.
            obs = robot.get_observation()
            now = time.time()

            right_arm.handle_joycon_input(pose_right, gripper_right, obs=obs, now=now)
            left_arm.handle_joycon_input(pose_left, gripper_left, obs=obs, now=now)
            head_control.handle_joycon_input(joycon_left) # Pass joycon_left to head_control

            right_action = right_arm.p_control_action(robot, obs)
            left_action = left_arm.p_control_action(robot, obs)
            head_action = head_control.p_control_action(robot, obs)

            base_action = get_joycon_base_action(joycon_right, robot)
            speed_multiplier = get_joycon_speed_control(joycon_right)
            
            if base_action:
                for key in base_action:
                    if 'vel' in key or 'velocity' in key:  
                        base_action[key] *= speed_multiplier 

            # Merge all actions
            action = {**left_action, **right_action, **head_action, **{}, **base_action}
            robot.send_action(action)

            # log_rerun_data(obs, action)
            precise_sleep(1.0 / FPS)
    finally:
        try:
            move_all_to_safe_position(robot, left_arm, right_arm, head_control, steps=30, fps=FPS)
        except Exception as e:
            print(f"[SAFE] Failed to move to safe position during shutdown: {e}")

        safety_hotkeys.stop()
        joycon_right.disconnect()
        joycon_left.disconnect()
        robot.disconnect()
        print("Teleoperation ended.")

if __name__ == "__main__":
    main()