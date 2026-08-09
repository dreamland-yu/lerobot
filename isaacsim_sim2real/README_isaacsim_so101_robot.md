# IsaacSimSO101 LeRobot Wrapper

This branch keeps the existing Isaac Sim + ROS2 + ZMQ backend, but exposes it
through the standard LeRobot `Robot` interface.

## Why this wrapper exists

The previous script mixed several responsibilities in one file:

- receive Isaac Sim observations from ZMQ;
- decode camera images;
- convert Isaac Sim joint radians to SO101 normalized motor positions;
- build LeRobot inference frames;
- run SmolVLA;
- convert actions back to Isaac Sim joint radians;
- publish the action through ZMQ.

`IsaacSimSO101` moves the simulator-specific parts into a robot backend:

- `get_observation()` receives the latest ZMQ observation and returns a
  LeRobot-style observation dictionary;
- `send_action(action)` receives a LeRobot-style action dictionary and sends
  the corresponding radian command to Isaac Sim;
- the policy script can then follow the normal LeRobot pattern:

```python
observation = robot.get_observation()
action = policy.select_action(observation)
robot.send_action(action)
```

## Files

- `src/lerobot/robots/isaacsim_so101/config_isaacsim_so101.py`
  Defines `IsaacSimSO101Config`.

- `src/lerobot/robots/isaacsim_so101/isaacsim_so101.py`
  Implements the LeRobot-compatible robot backend.

- `isaacsim_sim2real/scripts/isaacsim_so101_smolvla.py`
  New SmolVLA runner that uses `IsaacSimSO101`.

- `src/lerobot/robots/utils.py`
  Registers `isaacsim_so101` in `make_robot_from_config`.

## Run

Start Isaac Sim and the ROS/ZMQ bridge as before. Then run:

```bash
source /home/dreamland/miniconda3/etc/profile.d/conda.sh
conda activate smolvla

export PYTHONPATH=/home/dreamland/so101-lerobot/src:$PYTHONPATH
export HF_HOME=/smolvla/hf_cache
export HF_HUB_CACHE=/smolvla/hf_cache/hub
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HF_ENDPOINT

cd /home/dreamland/so101-lerobot
python isaacsim_sim2real/scripts/isaacsim_so101_smolvla.py \
  --task "pick the red block" \
  --device cuda \
  --max-steps 80 \
  --max-delta-rad 0.03 \
  --camera3-source camera3 \
  --log-hz 1
```

For a no-action check:

```bash
python isaacsim_sim2real/scripts/isaacsim_so101_smolvla.py \
  --task "pick the red block" \
  --device cuda \
  --dry-run \
  --max-steps 10 \
  --record-images \
  --record-actions
```

## Current scope

This is not yet a full replacement for the whole ROS/ZMQ bridge. ZMQ is still
used internally by `IsaacSimSO101`. The improvement is that policy code no
longer needs to know how the observation/action transport works.

The next step is to validate that this wrapper produces the same observations
and actions as the previous script. After that, we can decide whether to keep
ZMQ internally or implement a deeper LeRobot/Isaac Sim integration.
