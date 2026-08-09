import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zmq
from PIL import Image

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.robots.isaacsim_so101 import IsaacSimSO101Config
from lerobot.robots.utils import make_robot_from_config
from lerobot.sim2real.constant import DATASET_FEATURES, EMPTY_SIGNAL_SOCKET, MODEL_ID, SO101_FOLLOWER_NEW_CALIB
from lerobot.sim2real.utils import log_joint_state, joint_state_pos2rad

logging.basicConfig(level=logging.INFO, force=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SmolVLA on Isaac Sim through the LeRobot Robot interface."
    )
    parser.add_argument("--task", type=str, default="pick the red block")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument(
        "--robot-type",
        type=str,
        default="so101_follower",
        help="Robot type string passed to the policy prompt/processor.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run inference without sending actions.")
    parser.add_argument("--max-steps", type=int, default=0, help="0 means run forever.")
    parser.add_argument(
        "--max-delta-rad",
        type=float,
        default=0.0,
        help="Clip each simulated joint target to current_joint +/- this many radians. 0 disables clipping.",
    )
    parser.add_argument(
        "--camera3-source",
        type=str,
        default="camera3",
        choices=["camera1", "camera2", "camera3"],
        help="Which observed image to expose as camera3 to SmolVLA.",
    )
    parser.add_argument("--log-hz", type=int, default=1)
    parser.add_argument(
        "--replan-interval",
        type=int,
        default=0,
        help=(
            "Clear SmolVLA's internal action queue every N executed actions. "
            "0 keeps the policy default chunk behavior."
        ),
    )
    parser.add_argument("--record-root", type=Path, default=Path(__file__).resolve().parent / "logs")
    parser.add_argument("--record-images", action="store_true")
    parser.add_argument("--record-actions", action="store_true")
    return parser.parse_args()


def save_observation_image(image_tensor: torch.Tensor, path: Path) -> None:
    image = image_tensor.detach().cpu().squeeze().numpy()
    if image.ndim != 3:
        raise ValueError(f"Expected 3D image tensor after squeeze, got shape {image.shape}")
    if image.shape[0] in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    image = np.clip(image, 0.0, 1.0)
    Image.fromarray((image * 255).astype(np.uint8)).save(path)


def should_log(step: int, log_hz: int) -> bool:
    return log_hz > 0 and step % log_hz == 0


def format_rad(values: np.ndarray | None) -> str:
    if values is None:
        return "None"
    return "[" + ", ".join(f"{value:.6f}" for value in values.tolist()) + "]"


def maybe_clear_action_queue(policy: SmolVLAPolicy, signal_socket: zmq.Socket) -> None:
    try:
        empty_msg_bytes = signal_socket.recv(flags=zmq.NOBLOCK)
        empty = np.frombuffer(empty_msg_bytes, dtype=np.float32)[0]
    except zmq.Again:
        empty = 0.0
    if empty:
        policy._queues["action"].clear()
        logging.info("Received safety signal; cleared the current action chunk.")


def action_queue_len(policy: SmolVLAPolicy) -> int | None:
    queue = getattr(policy, "_queues", {}).get("action")
    if queue is None:
        return None
    return len(queue)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    record_folder = None
    if args.record_images or args.record_actions:
        current_time = time.strftime("%Y%m%d_%H%M%S")
        record_folder = args.record_root / current_time
        os.makedirs(record_folder, exist_ok=True)

    robot_cfg = IsaacSimSO101Config(
        id="isaacsim_so101",
        calibration=SO101_FOLLOWER_NEW_CALIB,
        camera3_source=args.camera3_source,
        max_delta_rad=args.max_delta_rad,
        dry_run=args.dry_run,
    )
    robot = make_robot_from_config(robot_cfg)

    signal_context = zmq.Context()
    signal_socket = signal_context.socket(zmq.SUB)
    signal_socket.connect(EMPTY_SIGNAL_SOCKET)
    signal_socket.setsockopt(zmq.SUBSCRIBE, b"")

    recorded_actions: dict[int, dict[str, Any]] = {}

    try:
        robot.connect()

        policy = SmolVLAPolicy.from_pretrained(args.model_id)
        policy.to(device)
        policy.eval()

        logging.info("Model loaded from %s on %s", args.model_id, device)
        logging.info("Policy robot_type=%s task=%s", args.robot_type, args.task)
        logging.info("Robot observation features: %s", robot.observation_features)
        logging.info("Robot action features: %s", robot.action_features)

        preprocess, postprocess = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=args.model_id,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )

        step = 0
        while True:
            observation = robot.get_observation()
            obs_frame = build_inference_frame(
                observation=observation,
                ds_features=DATASET_FEATURES,
                device=device,
                task=args.task,
                robot_type=args.robot_type,
            )
            obs = preprocess(obs_frame)

            if args.record_images and record_folder is not None and should_log(step, args.log_hz):
                save_observation_image(obs["observation.images.camera1"], record_folder / f"obs_cam1_{step}.png")
                save_observation_image(obs["observation.images.camera2"], record_folder / f"obs_cam2_{step}.png")
                save_observation_image(obs["observation.images.camera3"], record_folder / f"obs_cam3_{step}.png")

            maybe_clear_action_queue(policy, signal_socket)
            queue_len_before = action_queue_len(policy)

            if args.replan_interval > 0 and step > 0 and step % args.replan_interval == 0:
                policy._queues["action"].clear()
                logging.info("Replan interval reached at step %s; cleared action queue.", step)
                queue_len_before = action_queue_len(policy)

            action = policy.select_action(obs)
            queue_len_after = action_queue_len(policy)
            action = postprocess(action)
            raw_action = make_robot_action(action, DATASET_FEATURES)
            sent_action = robot.send_action(raw_action)

            if args.record_actions:
                recorded_actions[step] = {
                    "model_action_pos": raw_action,
                    "sent_action_pos": sent_action,
                    "sent_action_rad": None
                    if robot.last_action_rad is None
                    else robot.last_action_rad.astype(float).tolist(),
                }

            if should_log(step, args.log_hz):
                logging.info("step=%s ts=%s action_queue_before=%s after=%s", step, robot.last_timestamp, queue_len_before, queue_len_after)
                logging.info("Current simulated robot joints (radian): %s", format_rad(robot.last_joints_rad))
                log_joint_state(raw_action, "Raw actions from model (calibrated position)")
                log_joint_state(sent_action, "Actions sent through IsaacSimSO101 (calibrated position)")
                logging.info("Actions sent through IsaacSimSO101 (radian): %s", format_rad(robot.last_action_rad))
                if args.max_delta_rad > 0:
                    raw_rad = joint_state_pos2rad(raw_action, calibration=SO101_FOLLOWER_NEW_CALIB)
                    logging.info("Unclipped simulated robot action (radian): %s", format_rad(raw_rad))
                if args.dry_run:
                    logging.info("Dry run: no actions are sent to simulated robot.")
                print()

            step += 1
            if args.max_steps > 0 and step >= args.max_steps:
                logging.info("Reached max steps: %s", args.max_steps)
                break

    except KeyboardInterrupt:
        logging.info("Ctrl-C received")
    finally:
        if args.record_actions and record_folder is not None:
            recorded_actions_json = record_folder / "recorded_actions.json"
            logging.info("Record the current action series into %s", recorded_actions_json)
            with open(recorded_actions_json, "w") as f:
                json.dump(recorded_actions, f, indent=2)

        if robot.is_connected:
            robot.disconnect()
        signal_socket.close(linger=0)
        signal_context.term()


if __name__ == "__main__":
    main()
