import math
import time
from typing import Any

from lerobot.model.SO101Robot import SO101Kinematics
from lerobot.processor import RobotAction
from lerobot.utils.decorators import check_if_not_connected

from ..teleoperator import Teleoperator
from .config_joycon import JoyconTeleopConfig

try:
    from joyconrobotics import JoyconRobotics
except Exception:  # pragma: no cover - optional runtime dependency
    JoyconRobotics = None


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

HEAD_MOTOR_MAP = {"head_motor_1": "head_motor_1", "head_motor_2": "head_motor_2"}


class FixedAxesJoyconRobotics(JoyconRobotics):
    def __init__(self, device: str, **kwargs):
        self._custom_ready = False
        self.joycon_stick_v_0 = 2048
        self.joycon_stick_h_0 = 2048
        super().__init__(device, **kwargs)

        if self.joycon.is_right():
            self.joycon_stick_v_0 = 1900
            self.joycon_stick_h_0 = 2100
        else:
            self.joycon_stick_v_0 = 2300
            self.joycon_stick_h_0 = 2000

        self.gripper_speed = 0.4
        self.gripper_direction = 1
        self.gripper_min = 0
        self.gripper_max = 90
        self.last_gripper_button_state = 0
        self._custom_ready = True

    def common_update(self):
        if not getattr(self, "_custom_ready", False):
            return getattr(self, "position", [0.0, 0.0, 0.0]), getattr(self, "gripper_state", 0.0), 0

        speed_scale = 0.001
        _, pitch, _ = self.get_orientation()

        joycon_stick_v = (
            self.joycon.get_stick_right_vertical() if self.joycon.is_right() else self.joycon.get_stick_left_vertical()
        )
        joycon_stick_v_threshold = 300
        joycon_stick_v_range = 1000
        if joycon_stick_v > joycon_stick_v_threshold + self.joycon_stick_v_0 or joycon_stick_v < self.joycon_stick_v_0 - joycon_stick_v_threshold:
            self.position[0] += (
                speed_scale
                * (joycon_stick_v - self.joycon_stick_v_0)
                / joycon_stick_v_range
                * self.dof_speed[0]
                * self.direction_reverse[0]
                * math.cos(pitch)
            )
            self.position[2] += (
                speed_scale
                * (joycon_stick_v - self.joycon_stick_v_0)
                / joycon_stick_v_range
                * self.dof_speed[1]
                * self.direction_reverse[1]
                * math.sin(pitch)
            )

        joycon_stick_h = (
            self.joycon.get_stick_right_horizontal()
            if self.joycon.is_right()
            else self.joycon.get_stick_left_horizontal()
        )
        joycon_stick_h_threshold = 300
        joycon_stick_h_range = 1000
        if joycon_stick_h > joycon_stick_h_threshold + self.joycon_stick_h_0 or joycon_stick_h < self.joycon_stick_h_0 - joycon_stick_h_threshold:
            self.position[1] += (
                speed_scale
                * (joycon_stick_h - self.joycon_stick_h_0)
                / joycon_stick_h_range
                * self.dof_speed[1]
                * self.direction_reverse[1]
            )

        joycon_button_up = self.joycon.get_button_r() if self.joycon.is_right() else self.joycon.get_button_l()
        if joycon_button_up == 1:
            self.position[2] += speed_scale * self.dof_speed[2] * self.direction_reverse[2]

        joycon_button_down = self.joycon.get_button_r_stick() if self.joycon.is_right() else self.joycon.get_button_l_stick()
        if joycon_button_down == 1:
            self.position[2] -= speed_scale * self.dof_speed[2] * self.direction_reverse[2]

        joycon_button_home = self.joycon.get_button_home() if self.joycon.is_right() else self.joycon.get_button_capture()
        if joycon_button_home == 1:
            self.position = self.offset_position_m.copy()

        for event_type, status in self.button.events():
            if (self.joycon.is_right() and event_type == "plus" and status == 1) or (
                self.joycon.is_left() and event_type == "minus" and status == 1
            ):
                self.reset_joycon()

        if self.joycon.is_right():
            gripper_button_pressed = self.joycon.get_button_zr() == 1
        else:
            gripper_button_pressed = self.joycon.get_button_zl() == 1

        if gripper_button_pressed and self.last_gripper_button_state == 0:
            self.gripper_direction *= -1

        self.last_gripper_button_state = gripper_button_pressed
        if gripper_button_pressed:
            new_gripper_state = self.gripper_state + self.gripper_direction * self.gripper_speed
            if self.gripper_min <= new_gripper_state <= self.gripper_max:
                self.gripper_state = new_gripper_state

        return self.position, self.gripper_state, 0


class _ArmTargetController:
    def __init__(self, prefix: str, shoulder_pan_limit_deg: float, ik_step_deg: float):
        self.prefix = prefix
        self.shoulder_pan_limit_deg = shoulder_pan_limit_deg
        self.ik_step_deg = ik_step_deg
        self.kinematics = SO101Kinematics()
        self.target_positions = {
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 0.0,
            "wrist_roll": 0.0,
            "gripper": 0.0,
        }

    @staticmethod
    def _apply_deadzone(v: float, dz: float) -> float:
        return 0.0 if abs(v) < dz else v

    @staticmethod
    def _step_towards(current: float, target: float, max_step: float) -> float:
        delta = target - current
        if abs(delta) <= max_step:
            return target
        return current + max_step * (1 if delta > 0 else -1)

    def update(self, joycon_pose: list[float], gripper_state: float):
        x, y, z, roll_, pitch_, _ = joycon_pose
        x = self._apply_deadzone(x, 0.03)
        y = self._apply_deadzone(y, 0.03)
        z = self._apply_deadzone(z, 0.03)
        roll_ = self._apply_deadzone(roll_, 0.06)
        pitch_ = self._apply_deadzone(pitch_, 0.06)

        pitch = max(-35.0, min(35.0, (-pitch_ * 60 + 10)))
        current_x = 0.1629 + x
        current_y = 0.1131 + z

        shoulder_pan_target = y * 120.0
        self.target_positions["shoulder_pan"] = max(
            -self.shoulder_pan_limit_deg, min(self.shoulder_pan_limit_deg, shoulder_pan_target)
        )

        try:
            joint2_target, joint3_target = self.kinematics.inverse_kinematics(current_x, current_y)
            self.target_positions["shoulder_lift"] = self._step_towards(
                self.target_positions["shoulder_lift"], joint2_target, self.ik_step_deg
            )
            self.target_positions["elbow_flex"] = self._step_towards(
                self.target_positions["elbow_flex"], joint3_target, self.ik_step_deg
            )
        except Exception:
            pass

        self.target_positions["wrist_flex"] = (
            -self.target_positions["shoulder_lift"] - self.target_positions["elbow_flex"] + pitch
        )
        self.target_positions["wrist_roll"] = roll_ * 45.0
        self.target_positions["gripper"] = gripper_state


class JoyconTeleop(Teleoperator):
    config_class = JoyconTeleopConfig
    name = "joycon"

    def __init__(self, config: JoyconTeleopConfig):
        super().__init__(config)
        self.config = config
        self.joycon_left = None
        self.joycon_right = None
        self.left_arm = _ArmTargetController(
            prefix="left",
            shoulder_pan_limit_deg=config.shoulder_pan_limit_deg,
            ik_step_deg=config.ik_step_deg,
        )
        self.right_arm = _ArmTargetController(
            prefix="right",
            shoulder_pan_limit_deg=config.shoulder_pan_limit_deg,
            ik_step_deg=config.ik_step_deg,
        )
        self.head_targets = {"head_motor_1": 0.0, "head_motor_2": 0.0}
        self._head_step = 2.0
        self._last_poll = time.time()

    @property
    def action_features(self) -> dict:
        keys = [
            *(f"{v}.pos" for v in LEFT_JOINT_MAP.values()),
            *(f"{v}.pos" for v in RIGHT_JOINT_MAP.values()),
            "head_motor_1.pos",
            "head_motor_2.pos",
            "x.vel",
            "y.vel",
            "theta.vel",
        ]
        return {k: float for k in keys}

    @property
    def feedback_features(self) -> dict:
        return {}

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        if JoyconRobotics is None:
            raise ImportError("joyconrobotics is not installed. Please install it to use teleop.type=joycon")

        self.joycon_right = FixedAxesJoyconRobotics("right", dof_speed=list(self.config.dof_speed))
        self.joycon_left = FixedAxesJoyconRobotics("left", dof_speed=list(self.config.dof_speed))

        # establish neutral reference after both connect
        self.joycon_right.reset_joycon()
        self.joycon_left.reset_joycon()
        time.sleep(0.3)

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        pose_right, gripper_right, _ = self.joycon_right.get_control()
        pose_left, gripper_left, _ = self.joycon_left.get_control()

        self.right_arm.update(pose_right, max(self.config.gripper_min, min(self.config.gripper_max, gripper_right)))
        self.left_arm.update(pose_left, max(self.config.gripper_min, min(self.config.gripper_max, gripper_left)))

        # left Joy-Con D-pad controls head motors
        if self.joycon_left.joycon.get_button_up() == 1:
            self.head_targets["head_motor_2"] += self._head_step
        if self.joycon_left.joycon.get_button_down() == 1:
            self.head_targets["head_motor_2"] -= self._head_step
        if self.joycon_left.joycon.get_button_left() == 1:
            self.head_targets["head_motor_1"] += self._head_step
        if self.joycon_left.joycon.get_button_right() == 1:
            self.head_targets["head_motor_1"] -= self._head_step

        action: dict[str, float] = {}
        for j, motor in LEFT_JOINT_MAP.items():
            action[f"{motor}.pos"] = float(self.left_arm.target_positions[j])
        for j, motor in RIGHT_JOINT_MAP.items():
            action[f"{motor}.pos"] = float(self.right_arm.target_positions[j])

        action["head_motor_1.pos"] = float(self.head_targets["head_motor_1"])
        action["head_motor_2.pos"] = float(self.head_targets["head_motor_2"])

        # Keep base stationary by default so action schema matches xlerobot action_features.
        action["x.vel"] = 0.0
        action["y.vel"] = 0.0
        action["theta.vel"] = 0.0

        self._last_poll = time.time()
        return action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        del feedback

    def disconnect(self) -> None:
        if self.joycon_right is not None:
            self.joycon_right.disconnect()
            self.joycon_right = None
        if self.joycon_left is not None:
            self.joycon_left.disconnect()
            self.joycon_left = None

    @property
    def is_connected(self) -> bool:
        return self.joycon_left is not None and self.joycon_right is not None
