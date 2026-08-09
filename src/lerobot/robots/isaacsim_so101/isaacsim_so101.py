import io
import logging
import time
from functools import cached_property
from typing import Any

import cv2
import numpy as np
import zmq

from lerobot.sim2real.constant import JOINT_ORDER
from lerobot.sim2real.utils import joint_state_pos2rad, joint_state_rad2pos
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .config_isaacsim_so101 import IsaacSimSO101Config

logger = logging.getLogger(__name__)


class IsaacSimSO101(Robot):
    """LeRobot-compatible SO101 backend for the Isaac Sim ROS/ZMQ bridge.

    The class keeps the existing low-level transport:
    - observations arrive as npz blobs on the ZMQ observation socket;
    - actions are sent as float32 radians on the ZMQ action socket.

    The public interface is the standard LeRobot Robot API, so policy code can
    use get_observation() and send_action() without knowing about ZMQ.
    """

    config_class = IsaacSimSO101Config
    name = "isaacsim_so101"

    def __init__(self, config: IsaacSimSO101Config):
        super().__init__(config)
        self.config = config
        self._context: zmq.Context | None = None
        self._obs_socket: zmq.Socket | None = None
        self._act_socket: zmq.Socket | None = None
        self._is_connected = False
        self.last_timestamp: float | None = None
        self.last_joints_rad: np.ndarray | None = None
        self.last_action_rad: np.ndarray | None = None

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {
            **{joint: float for joint in JOINT_ORDER},
            "camera1": (self.config.image_height, self.config.image_width, 3),
            "camera2": (self.config.image_height, self.config.image_width, 3),
            "camera3": (self.config.image_height, self.config.image_width, 3),
        }

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {joint: float for joint in JOINT_ORDER}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        self._context = zmq.Context()
        self._obs_socket = self._context.socket(zmq.SUB)
        self._obs_socket.setsockopt(zmq.CONFLATE, 1)
        self._obs_socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._obs_socket.connect(self.config.observation_socket)

        self._act_socket = self._context.socket(zmq.PUB)
        self._act_socket.bind(self.config.action_socket)
        time.sleep(self.config.connect_delay_s)

        self._is_connected = True
        logger.info(
            "%s connected: obs=%s action=%s dry_run=%s",
            self,
            self.config.observation_socket,
            self.config.action_socket,
            self.config.dry_run,
        )

    def calibrate(self) -> None:
        return None

    def configure(self) -> None:
        return None

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected or self._obs_socket is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        payload = self._obs_socket.recv()
        with np.load(io.BytesIO(payload)) as data:
            timestamp = float(data["ts"][0])
            joints = data["joints"].astype(np.float32)
            img1 = self._decode_image(data, "img1")
            img2 = self._decode_image(data, "img2")
            img3 = self._decode_image(data, "img3") if "img3" in data.files else img2.copy()

        if self.config.camera3_source == "camera1":
            img3 = img1.copy()
        elif self.config.camera3_source == "camera2":
            img3 = img2.copy()

        obs = joint_state_rad2pos(joints, calibration=self.config.calibration)
        obs["camera1"] = img1
        obs["camera2"] = img2
        obs["camera3"] = img3

        self.last_timestamp = timestamp
        self.last_joints_rad = joints
        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected or self._act_socket is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        action_rad = joint_state_pos2rad(action, calibration=self.config.calibration)
        sent_rad = action_rad

        if self.config.max_delta_rad > 0:
            if self.last_joints_rad is None:
                raise RuntimeError("Cannot apply max_delta_rad before receiving an observation.")
            delta = np.clip(
                action_rad - self.last_joints_rad,
                -self.config.max_delta_rad,
                self.config.max_delta_rad,
            )
            sent_rad = self.last_joints_rad + delta

        sent_rad = sent_rad.astype(np.float32)
        self.last_action_rad = sent_rad

        if not self.config.dry_run:
            self._act_socket.send(sent_rad.tobytes())

        return joint_state_rad2pos(sent_rad, calibration=self.config.calibration)

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self._obs_socket is not None:
            self._obs_socket.close(linger=0)
        if self._act_socket is not None:
            self._act_socket.close(linger=0)
        if self._context is not None:
            self._context.term()

        self._obs_socket = None
        self._act_socket = None
        self._context = None
        self._is_connected = False
        logger.info("%s disconnected.", self)

    def _decode_image(self, data: np.lib.npyio.NpzFile, name: str) -> np.ndarray:
        vec = data[name]
        encoded = int(data.get(f"{name}_encoded", np.array([1]))[0])
        if encoded == 1:
            raw = np.frombuffer(vec.tobytes(), dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode JPEG image field {name!r}.")
        else:
            image = vec.reshape((self.config.image_height, self.config.image_width, 3))

        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
