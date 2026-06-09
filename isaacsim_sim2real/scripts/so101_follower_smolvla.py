"""
only show current joint state:
$ python so101_follower_sim2real.py

send action to robot to execute:
$ python so101_follower_sim2real.py --send-action

"""

import argparse
import zmq
import json
import os
import numpy as np
import io
import cv2
import torch
import time
from PIL import Image
from pathlib import Path
from typing import Dict
import logging
logging.basicConfig(level=logging.INFO)

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.robots.so101_follower.config_so101_follower import SO101FollowerConfig
from lerobot.robots.so101_follower.so101_follower import SO101Follower
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.sim2real.constant import (
    INPUT_OBSERVATION_SOCKET,
    OUTPUT_ACTION_SOCKET,
    EMPTY_SIGNAL_SOCKET,
    DATASET_FEATURES,
    SO101_FOLLOWER_PORT_ID,
    MODEL_ID,
    RETURN_JOINT_STATE,
    SO101_FOLLOWER_NEW_CALIB,
    HOME_JOINT_STATE,
)
from lerobot.sim2real.utils import (
    move_robot_to_target_pose,
    log_joint_state,
    joint_state_rad2pos,
    joint_state_pos2rad,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # basic config
    parser.add_argument(
        "--robot",
        type=str,
        default="so101_follower",
        help="The robot type",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="pick the red block",
        help="The language instruction to tell the robot what to do",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="The device to run the VLA model",
    )
    parser.add_argument(
        "--send-action",
        default=False,
        action="store_true",
        help="Send the returned action from policy to real robot. " \
        "Without this flag, the script only logs the returned actions " \
        "without sending to real robot.",
    )
    parser.add_argument(
        "--dry-run",
        default=False,
        action="store_true",
        help="Run inference and logging without sending actions to Isaac Sim.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Stop after this many observations. 0 means run forever.",
    )
    parser.add_argument(
        "--max-delta-rad",
        type=float,
        default=0.0,
        help=(
            "Limit each simulated joint target to current_joint +/- this value in radians. "
            "Set 0 to disable."
        ),
    )
    parser.add_argument(
        "--camera3-source",
        type=str,
        default="camera3",
        choices=["camera3", "camera2", "camera1"],
        help=(
            "Which image to feed into observation.images.camera3. "
            "Use camera2/camera1 to test whether a low-information wrist view is hurting inference."
        ),
    )
    # log
    parser.add_argument(
        "--log_hz",
        type=int,
        default=1,
        help="The frequency to print out log info",
    )
    # record
    parser.add_argument(
        "--record_root",
        type=Path,
        default=Path(__file__).resolve().parent / "logs",
        help="The root folder to record results for analysis",
    )
    parser.add_argument(
        "--record_images",
        type=bool,
        default=False,
        help="Whether record the preprocessed images received from zmq socket",
    )
    parser.add_argument(
        "--record_actions",
        type=bool,
        default=False,
        help="Whether record the calibrated normalized actions returned by the VLA model into json",
    )

    return parser.parse_args()


def save_observation_image(image_tensor: torch.Tensor, path: Path) -> None:
    """Save a preprocessed image tensor for debugging."""
    image = image_tensor.detach().cpu().squeeze().numpy()
    if image.ndim != 3:
        raise ValueError(f"Expected 3D image tensor after squeeze, got shape {image.shape}")
    if image.shape[0] in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    image = np.clip(image, 0.0, 1.0)
    image_uint8 = (image * 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(path)


if __name__ == "__main__":

    current_time = time.strftime("%Y%m%d_%H%M%S")
    args = parse_args()
    device = torch.device(args.device)
    if args.record_images or args.record_actions:
        record_folder = args.record_root / current_time
        os.makedirs(record_folder, exist_ok=True)

    # to receive observation as input
    obs_context = zmq.Context()
    obs_socket = obs_context.socket(zmq.SUB)
    obs_socket.setsockopt(zmq.CONFLATE, 1)
    obs_socket.setsockopt(zmq.SUBSCRIBE, b"")
    obs_socket.connect(INPUT_OBSERVATION_SOCKET)

    # to receive a signal to decide if empty current action chunk
    signal_context = zmq.Context()
    signal_socket = signal_context.socket(zmq.SUB)
    signal_socket.connect(EMPTY_SIGNAL_SOCKET)
    signal_socket.setsockopt(zmq.SUBSCRIBE, b"")

    # to send out the proposed action chunk
    act_context = zmq.Context()
    act_socket = act_context.socket(zmq.PUB)
    act_socket.bind(OUTPUT_ACTION_SOCKET)
    time.sleep(0.5) # Give subscribers a short time to connect

    recorded_actions: Dict[int, Dict[str, float]] = dict()

    try:
        if args.send_action:
            robot_cfg = SO101FollowerConfig(
                port=SO101_FOLLOWER_PORT_ID,
                id=SO101_FOLLOWER_NEW_CALIB, # calibration.json name
                cameras={},
                # Set to a positive value to clip large jumps for safety, or None to send the exact target.
                max_relative_target=None,
            )
            robot = SO101Follower(config=robot_cfg)
            robot.connect()
            log_joint_state(
                joint_state=robot.get_observation(),
                logging_label="Initial joint state",
            )
            log_joint_state(
                joint_state=robot.get_current_goal_action(),
                logging_label="Current stored goal position",
            )

            # return to initial joint state
            curr_joint_state = robot.get_observation()
            log_joint_state(
                joint_state=curr_joint_state,
                logging_label="Moving to home pose, current joint state",
            )
            present_velocity, goal_velocity = robot.get_velocity()
            log_joint_state(
                joint_state=present_velocity,
                logging_label="Present velocity",
            )
            log_joint_state(
                joint_state=goal_velocity,
                logging_label="Goal velocity",
            )
            move_robot_to_target_pose(
                robot=robot, 
                target_pose=HOME_JOINT_STATE[SO101_FOLLOWER_NEW_CALIB],
                reverse_order=True,
            )
            logging.info(f"Robot returns to home, wait for 3 seconds......")
            time.sleep(3)
            logging.info(f"Robot ready to go")

        model = SmolVLAPolicy.from_pretrained(MODEL_ID)

        logging.info(f"Model device: {next(model.parameters()).device}")
        logging.info(f"Robot model: {args.robot}")
        logging.info(f"Current task: {args.task}")

        camera_feature_keys = list(model.config.image_features)
        max_supported_cameras = len(camera_feature_keys)
        if max_supported_cameras == 0:
            raise ValueError(f"Policy {MODEL_ID} exposes no camera inputs.")

        preprocess, postprocess = make_pre_post_processors(
            policy_cfg=model.config,
            pretrained_path=MODEL_ID,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )

        count = 0

        while True:

            payload = obs_socket.recv()   # one npz blob
            buf = io.BytesIO(payload)
            data = np.load(buf)

            ts = float(data["ts"][0])
            joints = data["joints"].astype(np.float32)

            # image 1: from topic /camera1_rgb
            img1_vec = data["img1"]
            encoded_flag = int(data.get("img1_encoded", np.array([1]))[0])
            # convert JPEG bytes to numpy image
            if encoded_flag == 1:
                buf1 = np.frombuffer(img1_vec.tobytes(), dtype=np.uint8)
                img1 = cv2.imdecode(buf1, cv2.IMREAD_COLOR)
            else:
                img1 = img1_vec.reshape((480, 640, 3))
            # convert img into RGB
            img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)

            # image 2: from topic /camera2_rgb
            img2_vec = data["img2"]
            encoded_flag = int(data.get("img2_encoded", np.array([1]))[0])
            # convert JPEG bytes to numpy image
            if encoded_flag == 1:
                buf2 = np.frombuffer(img2_vec.tobytes(), dtype=np.uint8)
                img2 = cv2.imdecode(buf2, cv2.IMREAD_COLOR)
            else:
                img2 = img2_vec.reshape((480, 640, 3))
            # convert img into RGB
            img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

            # image 3: optional wrist / additional camera
            if "img3" in data:
                img3_vec = data["img3"]
                encoded_flag = int(data.get("img3_encoded", np.array([1]))[0])
                if encoded_flag == 1:
                    buf3 = np.frombuffer(img3_vec.tobytes(), dtype=np.uint8)
                    img3 = cv2.imdecode(buf3, cv2.IMREAD_COLOR)
                else:
                    img3 = img3_vec.reshape((480, 640, 3))
                img3 = cv2.cvtColor(img3, cv2.COLOR_BGR2RGB)
            else:
                img3 = img2.copy()

            if args.camera3_source == "camera2":
                img3 = img2.copy()
            elif args.camera3_source == "camera1":
                img3 = img1.copy()

            # joint state
            obs = joint_state_rad2pos(
                rad_joint_state=joints,
                calibration=SO101_FOLLOWER_NEW_CALIB,
            )
            obs["camera1"] = img1
            obs["camera2"] = img2
            obs["camera3"] = img3

            # build frame
            obs_frame = build_inference_frame(
                observation=obs, 
                ds_features=DATASET_FEATURES, 
                device=device, 
                task=args.task, 
                robot_type=args.robot,
            )
            obs = preprocess(obs_frame)

            # save images in obs
            if args.record_images and count % args.log_hz == 0:
                save_observation_image(obs["observation.images.camera1"], record_folder / f"obs_cam1_{count}.png")
                save_observation_image(obs["observation.images.camera2"], record_folder / f"obs_cam2_{count}.png")
                save_observation_image(obs["observation.images.camera3"], record_folder / f"obs_cam3_{count}.png")

            # if receive a stop signal from safety estimator,
            # empty the current action chunk
            # get empty signal
            try:
                empty_msg_bytes = signal_socket.recv(flags=zmq.NOBLOCK)
                empty = np.frombuffer(empty_msg_bytes, dtype=np.float32)[0]
            except zmq.Again:
                empty = 0.0
            if empty:
                model._queues["action"].clear()
                print(f"Too many unsafe actions, clear the current chunk......")

            if args.send_action and count % args.log_hz == 0:
                log_joint_state(
                    joint_state=robot.get_observation(),
                    logging_label="Current joint state (calibrated position)",
                )

            ### send action
            action = model.select_action(obs)
            action = postprocess(action)
            raw_action = make_robot_action(action, DATASET_FEATURES)
            if count % args.log_hz == 0:
                log_joint_state(
                    joint_state=raw_action,
                    logging_label="Raw actions from model (calibrated position)",
                )
            if args.record_actions:
                recorded_actions[count] = raw_action

            # send the actions to real robot
            if args.send_action:
                real_action = robot.send_action(raw_action)
                if count % args.log_hz == 0:
                    log_joint_state(
                        joint_state=real_action,
                        logging_label="Actions sent to real robot (calibrated position)",
                    )
            else:
                logging.info("No actions are sent to real robot.")


            # send the actions to simulated robot
            sim_action = joint_state_pos2rad(
                pos_joint_state=raw_action,
                calibration=SO101_FOLLOWER_NEW_CALIB,
            )
            unclipped_sim_action = sim_action.copy()
            if args.max_delta_rad > 0:
                delta = np.clip(sim_action - joints, -args.max_delta_rad, args.max_delta_rad)
                sim_action = joints + delta
            if count % args.log_hz == 0:
                print_joints = ', '.join(f"{value:2f}" for value in joints.tolist())
                logging.info(f"Current simulated robot joints (radian): [{print_joints}]")
                print_action = ', '.join(f"{value:2f}" for value in sim_action.tolist())
                logging.info(f"Actions sent to simulated robot (radian): [{print_action}]")
                if args.max_delta_rad > 0:
                    print_unclipped = ', '.join(f"{value:2f}" for value in unclipped_sim_action.tolist())
                    logging.info(f"Unclipped simulated robot action (radian): [{print_unclipped}]")
            print()

            # send actions to zmq socket
            if args.dry_run:
                logging.info("Dry run: no actions are sent to simulated robot.")
            else:
                act_socket.send(sim_action.tobytes())

            count += 1
            if args.max_steps > 0 and count >= args.max_steps:
                logging.info(f"Reached max steps: {args.max_steps}")
                break

    except KeyboardInterrupt:
        logging.info("Ctrl-C received")

    finally:

        if args.send_action:
        
            if args.record_actions:
                recroded_actions_json = record_folder / "recorded_actions.json"
                logging.info(f"Record the current action series into {recroded_actions_json}")
                with open(recroded_actions_json, "w") as f:
                    json.dump(recorded_actions, f, indent=2)

            logging.info("Releasing robot torque and disconnecting")
            if robot.is_connected:
                try:
                    robot.bus.disable_torque(num_retry=5)
                except Exception as e:
                    logging.warning(f"Could not disable torque: {e}")

                try:
                    # move the robot to return pose
                    move_robot_to_target_pose(
                        robot=robot, 
                        target_pose=RETURN_JOINT_STATE[SO101_FOLLOWER_NEW_CALIB],
                        reverse_order=False,
                    )
                    robot.disconnect()
                except Exception as e:
                    logging.warning(f"Could not disconnect robot: {e}")

        else:
            logging.info(f"No real robot is involved, exit safely.")
