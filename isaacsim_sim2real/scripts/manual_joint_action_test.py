#!/usr/bin/env python3
"""Send one manual joint command to Isaac Sim through the VLA ZMQ action socket.

This bypasses SmolVLA and is intended for checking action semantics:
gripper open/close direction, wrist direction, and command plumbing.
"""

from __future__ import annotations

import argparse
import io
import time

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

SIM_LIMITS = {
    "shoulder_pan": (-1.92, 1.92),
    "shoulder_lift": (-1.75, 1.75),
    "elbow_flex": (-1.57, 1.57),
    "wrist_flex": (-1.66, 1.66),
    "wrist_roll": (-2.74, 2.84),
    "gripper": (-0.17, 1.74),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read current joints from ZMQ 5556, modify one joint, and publish "
            "a float32[6] action to ZMQ 5555 for get_action.py."
        )
    )
    parser.add_argument(
        "--joint",
        choices=JOINT_NAMES,
        required=True,
        help="Joint to modify.",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=None,
        help="Relative delta in radians added to the current joint value.",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=None,
        help="Absolute target in radians for the selected joint.",
    )
    parser.add_argument(
        "--obs-socket",
        default="tcp://127.0.0.1:5556",
        help="Observation socket published by send_observation_2cam/3cam.",
    )
    parser.add_argument(
        "--act-socket",
        default="tcp://127.0.0.1:5555",
        help="Action socket consumed by get_action.py.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=20,
        help="How many times to publish the same target action.",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=10.0,
        help="Publish rate for repeated target action.",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=5.0,
        help="Timeout while waiting for one observation.",
    )
    parser.add_argument(
        "--no-clip",
        action="store_true",
        help="Do not clip the selected joint to the known SO101 sim range.",
    )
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
            "Check Isaac Sim is playing and send_observation_2cam/3cam is running."
        )

    payload = sock.recv()
    data = np.load(io.BytesIO(payload))
    joints = data["joints"].astype(np.float32)
    if joints.shape != (len(JOINT_NAMES),):
        raise ValueError(f"Expected {len(JOINT_NAMES)} joints, got shape {joints.shape}")
    return joints


def publish_action(socket_addr: str, action: np.ndarray, repeat: int, rate_hz: float) -> None:
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.bind(socket_addr)
    time.sleep(0.5)

    dt = 1.0 / rate_hz
    for _ in range(repeat):
        sock.send(action.astype(np.float32).tobytes())
        time.sleep(dt)


def format_joints(joints: np.ndarray) -> str:
    return ", ".join(f"{name}={value:.4f}" for name, value in zip(JOINT_NAMES, joints.tolist()))


def main() -> None:
    args = parse_args()
    if (args.delta is None) == (args.target is None):
        raise ValueError("Pass exactly one of --delta or --target.")

    joints = receive_current_joints(args.obs_socket, args.timeout_s)
    action = joints.copy()
    joint_idx = JOINT_NAMES.index(args.joint)

    if args.target is None:
        raw_target = float(joints[joint_idx] + args.delta)
    else:
        raw_target = float(args.target)

    target = raw_target
    if not args.no_clip:
        lo, hi = SIM_LIMITS[args.joint]
        target = float(np.clip(target, lo, hi))

    action[joint_idx] = target

    print("Current joints:")
    print("  " + format_joints(joints))
    print(f"Selected joint: {args.joint}")
    print(f"Requested target: {raw_target:.4f} rad")
    if target != raw_target:
        print(f"Clipped target:   {target:.4f} rad")
    print("Action to publish:")
    print("  " + format_joints(action))
    print(f"Publishing to {args.act_socket} repeat={args.repeat} rate={args.rate_hz}Hz")

    publish_action(args.act_socket, action, args.repeat, args.rate_hz)
    print("Done.")


if __name__ == "__main__":
    main()
