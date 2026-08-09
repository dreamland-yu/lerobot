#!/usr/bin/env python3
"""Scripted grasp baseline for the Isaac Sim SO101 scene.

This bypasses SmolVLA. It reads the current simulated joint state from the
observation ZMQ socket, publishes a hand-written sequence of joint targets to
the action ZMQ socket, and lets us check whether the simulator, gripper physics,
and low-level control can grasp the cube at all.
"""

from __future__ import annotations

import argparse
import io
import time
from dataclasses import dataclass

import numpy as np
import zmq


JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

JOINT_INDEX = {name: idx for idx, name in enumerate(JOINT_NAMES)}

SIM_LIMITS = {
    "shoulder_pan": (-1.92, 1.92),
    "shoulder_lift": (-1.75, 1.75),
    "elbow_flex": (-1.57, 1.57),
    "wrist_flex": (-1.66, 1.66),
    "wrist_roll": (-2.74, 2.84),
    "gripper": (-0.17, 1.74),
}


@dataclass
class Stage:
    name: str
    target: np.ndarray
    duration_s: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a hand-written grasp sequence through the existing ZMQ action path."
    )
    parser.add_argument("--obs-socket", default="tcp://127.0.0.1:5556")
    parser.add_argument("--act-socket", default="tcp://127.0.0.1:5555")
    parser.add_argument("--rate-hz", type=float, default=30.0)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument(
        "--wrist-roll-target",
        type=float,
        default=None,
        help="Absolute wrist_roll target in radians. Omit to keep the current wrist_roll.",
    )
    parser.add_argument(
        "--open-gripper",
        type=float,
        default=0.45,
        help="Absolute gripper target in radians for the open stage.",
    )
    parser.add_argument(
        "--closed-gripper",
        type=float,
        default=-0.12,
        help="Absolute gripper target in radians for the close stage.",
    )
    parser.add_argument(
        "--lower-wrist-delta",
        type=float,
        default=0.35,
        help="Relative wrist_flex delta for lowering. Positive was observed as down.",
    )
    parser.add_argument(
        "--lift-wrist-delta",
        type=float,
        default=-0.45,
        help="Relative wrist_flex delta after closing. Negative usually lifts back from the lowered pose.",
    )
    parser.add_argument(
        "--shoulder-lift-delta",
        type=float,
        default=0.0,
        help="Optional relative shoulder_lift delta during lowering.",
    )
    parser.add_argument(
        "--elbow-flex-delta",
        type=float,
        default=0.0,
        help="Optional relative elbow_flex delta during lowering.",
    )
    parser.add_argument("--stage-duration-s", type=float, default=1.2)
    parser.add_argument("--hold-close-s", type=float, default=0.8)
    return parser.parse_args()


def receive_current_joints(socket_addr: str, timeout_s: float) -> np.ndarray:
    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.CONFLATE, 1)
    sock.connect(socket_addr)

    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    events = dict(poller.poll(int(timeout_s * 1000)))
    if sock not in events:
        raise TimeoutError(
            f"No observation received from {socket_addr} within {timeout_s:.1f}s. "
            "Check Isaac Sim is playing and send_observation_3cam is running."
        )

    payload = sock.recv()
    data = np.load(io.BytesIO(payload))
    joints = data["joints"].astype(np.float32)
    sock.close(linger=0)
    ctx.term()
    if joints.shape != (len(JOINT_NAMES),):
        raise ValueError(f"Expected {len(JOINT_NAMES)} joints, got shape {joints.shape}")
    return joints


def clip_joint(name: str, value: float) -> float:
    lo, hi = SIM_LIMITS[name]
    return float(np.clip(value, lo, hi))


def set_joint(target: np.ndarray, name: str, value: float) -> None:
    target[JOINT_INDEX[name]] = clip_joint(name, value)


def make_stages(start: np.ndarray, args: argparse.Namespace) -> list[Stage]:
    duration = args.stage_duration_s

    orient = start.copy()
    if args.wrist_roll_target is not None:
        set_joint(orient, "wrist_roll", args.wrist_roll_target)

    open_pose = orient.copy()
    set_joint(open_pose, "gripper", args.open_gripper)

    lower_pose = open_pose.copy()
    set_joint(lower_pose, "wrist_flex", lower_pose[JOINT_INDEX["wrist_flex"]] + args.lower_wrist_delta)
    set_joint(
        lower_pose,
        "shoulder_lift",
        lower_pose[JOINT_INDEX["shoulder_lift"]] + args.shoulder_lift_delta,
    )
    set_joint(
        lower_pose,
        "elbow_flex",
        lower_pose[JOINT_INDEX["elbow_flex"]] + args.elbow_flex_delta,
    )

    close_pose = lower_pose.copy()
    set_joint(close_pose, "gripper", args.closed_gripper)

    lift_pose = close_pose.copy()
    set_joint(lift_pose, "wrist_flex", lift_pose[JOINT_INDEX["wrist_flex"]] + args.lift_wrist_delta)

    return [
        Stage("orient_wrist", orient, duration),
        Stage("open_gripper", open_pose, duration),
        Stage("lower_to_cube", lower_pose, duration),
        Stage("close_gripper", close_pose, max(duration, args.hold_close_s)),
        Stage("lift", lift_pose, duration),
    ]


def interpolate(start: np.ndarray, target: np.ndarray, steps: int):
    for i in range(1, steps + 1):
        alpha = i / steps
        smooth = 3 * alpha**2 - 2 * alpha**3
        yield start + smooth * (target - start)


def publish_stages(socket_addr: str, start: np.ndarray, stages: list[Stage], rate_hz: float, dry_run: bool) -> None:
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    if not dry_run:
        sock.bind(socket_addr)
        time.sleep(0.5)

    current = start.copy()
    dt = 1.0 / rate_hz
    for stage in stages:
        steps = max(1, int(stage.duration_s * rate_hz))
        print(f"\nStage: {stage.name} duration={stage.duration_s:.2f}s steps={steps}")
        print("  target: " + format_joints(stage.target))
        for action in interpolate(current, stage.target, steps):
            if not dry_run:
                sock.send(action.astype(np.float32).tobytes())
            time.sleep(dt)
        current = stage.target.copy()

    sock.close(linger=0)
    ctx.term()


def format_joints(joints: np.ndarray) -> str:
    return ", ".join(f"{name}={value:.4f}" for name, value in zip(JOINT_NAMES, joints.tolist()))


def main() -> None:
    args = parse_args()
    start = receive_current_joints(args.obs_socket, args.timeout_s)
    stages = make_stages(start, args)

    print("Current joints:")
    print("  " + format_joints(start))
    print(f"Publishing baseline to {args.act_socket} at {args.rate_hz:.1f}Hz dry_run={args.dry_run}")

    publish_stages(args.act_socket, start, stages, args.rate_hz, args.dry_run)
    print("\nDone.")


if __name__ == "__main__":
    main()
