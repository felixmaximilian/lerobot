from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("joycon")
@dataclass
class JoyconTeleopConfig(TeleoperatorConfig):
    dof_speed: tuple[float, float, float, float, float, float] = (2, 2, 2, 1, 1, 1)
    shoulder_pan_limit_deg: float = 170.0
    ik_step_deg: float = 4.0
    gripper_min: float = 0.0
    gripper_max: float = 90.0
