from dataclasses import dataclass
from pathlib import Path

from lerobot.sim2real.constant import INPUT_OBSERVATION_SOCKET, OUTPUT_ACTION_SOCKET, SO101_FOLLOWER_NEW_CALIB

from ..config import RobotConfig


@RobotConfig.register_subclass("isaacsim_so101")
@dataclass
class IsaacSimSO101Config(RobotConfig):
    """Isaac Sim SO101 robot backend using the existing ROS/ZMQ bridge."""

    calibration_dir: Path | None = Path("/tmp/lerobot_isaacsim_calibration")
    observation_socket: str = INPUT_OBSERVATION_SOCKET
    action_socket: str = OUTPUT_ACTION_SOCKET
    calibration: str = SO101_FOLLOWER_NEW_CALIB
    camera3_source: str = "camera3"
    image_width: int = 640
    image_height: int = 480
    max_delta_rad: float = 0.0
    dry_run: bool = False
    connect_delay_s: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if self.camera3_source not in {"camera1", "camera2", "camera3"}:
            raise ValueError(
                "camera3_source must be one of 'camera1', 'camera2', or 'camera3', "
                f"got {self.camera3_source!r}."
            )
