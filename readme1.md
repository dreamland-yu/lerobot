# Isaac Sim + SO101 + SmolVLA 当前版本说明

本文档记录当前使用 `/home/dreamland/lerobot_mylovelyaxe` 这套新代码继续推进 Isaac Sim 跑 SmolVLA 的状态。它是作者 MyLovelyAxe 的 LeRobot fork，和我们之前主要改 `/home/dreamland/isaacsim_vla_ws/tools/smolvla_zmq_official.py` 的路线不同。

## 1. 这套新仓库主要做什么

`/home/dreamland/lerobot_mylovelyaxe` 不是 Isaac Sim 场景仓库，而是一个改过的 LeRobot 仓库。它的重点是把 Isaac Sim 里发出来的 SO101 观测，转换成 SmolVLA 能理解的 LeRobot observation，然后把 SmolVLA 输出的动作再转换回 Isaac Sim 的关节弧度命令。

核心脚本是：

```bash
/home/dreamland/lerobot_mylovelyaxe/isaacsim_sim2real/scripts/so101_follower_smolvla.py
```

核心转换工具在：

```bash
/home/dreamland/lerobot_mylovelyaxe/src/lerobot/sim2real/constant.py
/home/dreamland/lerobot_mylovelyaxe/src/lerobot/sim2real/utils.py
```

整体闭环仍然是：

```text
Isaac Sim
  -> ROS2 topic: camera images + joint states
  -> isaacsim_vla_ws 的 vla_center 节点
  -> ZMQ observation socket tcp://localhost:5556
  -> lerobot_mylovelyaxe 的 so101_follower_smolvla.py
  -> SmolVLA inference
  -> ZMQ action socket tcp://127.0.0.1:5555
  -> isaacsim_vla_ws 的 get_action.py
  -> ROS2 /joint_command
  -> Isaac Sim 机械臂执行
```

这里的 ROS2 负责 Isaac Sim 内部消息和仿真控制接口，ZMQ 负责把 ROS2 世界和 VLA Python 推理进程解耦。也就是说 ROS2 和 ZMQ 都是通信层，但它们的边界不同：

- ROS2：仿真机器人、相机、关节状态、关节命令。
- ZMQ：把观测打包给模型进程，把模型动作打包发回 ROS 节点。

## 2. 和旧版我们自己写的 smolvla_zmq_official.py 的区别

旧版核心在：

```bash
/home/dreamland/isaacsim_vla_ws/tools/smolvla_zmq_official.py
```

旧版主要是我们自己把 Isaac Sim 的关节弧度转换到 SmolVLA 所需的状态/动作空间。里面用了类似：

```text
rad -> degree -> sign -> offset
```

也就是我们手写一组符号和角度 offset，例如：

```text
--smolvla-sim-joint-signs=-1,1,-1,1,1,1
--smolvla-state-offsets-deg ...
--smolvla-action-offsets-deg ...
```

这个方法的问题是，它假设 SmolVLA 输入输出可以直接理解成某种“角度制 SO100/SO101 关节值”。但作者新仓库采用的是另一套更接近 LeRobot SO101 follower 配置的语义。

新仓库使用 normalized motor position：

```text
非夹爪:
rad -> [-100, 100] normalized pos

夹爪:
rad -> [0, 100] normalized pos
```

对应函数是：

```python
rad2pos()
pos2rad()
joint_state_rad2pos()
joint_state_pos2rad()
```

这些函数根据 `SIMULATION_RANGE` 做线性映射，例如 SO101 new calibration：

```text
shoulder_pan:  -1.92 -> 1.92 rad
shoulder_lift: -1.75 -> 1.75 rad
elbow_flex:    -1.57 -> 1.57 rad
wrist_flex:    -1.66 -> 1.66 rad
wrist_roll:    -2.74 -> 2.84 rad
gripper:       -0.17 -> 1.74 rad
```

因此新旧区别可以总结为：

```text
旧版:
  我们自己猜/调 sign 和 offset，把 sim rad 转成 degree 风格状态。

新版:
  使用作者 LeRobot fork 里的 sim2real 映射，把 sim rad 转成 LeRobot normalized motor position。
```

另外新版更贴近作者当前维护的 `feature/sim2real` 分支，且近期提交明显在围绕 SO101 做工作。我们现在优先沿用新版，是因为它更像作者实际 intended path。

## 3. 当前代码改动状态

我们在作者脚本上做了一些本地调试增强，主要是为了排查而不是改变模型本身：

文件：

```bash
/home/dreamland/lerobot_mylovelyaxe/isaacsim_sim2real/scripts/so101_follower_smolvla.py
```

增加/修复内容：

```text
--dry-run
  只跑模型推理和日志，不把动作发给 Isaac Sim。

--max-steps
  限制运行步数，避免一直跑。

--max-delta-rad
  限制每次发给仿真的关节目标变化量，避免模型输出目标跳变太大导致动作突然。

--camera3-source camera3|camera2|camera1
  可以测试第三路相机真实输入，或者把 camera2/camera1 复制给 camera3。

record_images 修复
  原作者保存 preprocess 后图像时直接 reshape，导致图像看起来像九宫格。
  我们修成 CHW -> HWC transpose，保存出来的 debug 图现在可信。
```

我们还为了跑通作者 fork，做过少量依赖/导入相关调整。核心目的只是避免导入无关 policy 时要求安装大量暂时不用的包。

## 4. 当前启动流程

### 终端 1：启动 Isaac Sim 场景

```bash
cd /home/dreamland/isaacsim_vla_ws/bash
source setup_isaacsim.sh
./start_isaac_sim_so101_new_calib.sh
```

打开后在 Isaac Sim 里点 Play。需要复位时，通常 Stop 再 Play，让机械臂和方块回到场景初始状态。

### 终端 2：启动观测发送节点

三相机路线：

```bash
cd /home/dreamland/isaacsim_vla_ws
source bash/setup_systemros.sh
source install/setup.bash
ros2 run vla_center send_observation_3cam
```

二相机路线：

```bash
cd /home/dreamland/isaacsim_vla_ws
source bash/setup_systemros.sh
source install/setup.bash
ros2 run vla_center send_observation_2cam
```

注意：不要同时跑 2cam 和 3cam，因为它们都会绑定/占用 observation ZMQ 端口 `5556`。

### 终端 3：启动动作接收节点

```bash
cd /home/dreamland/isaacsim_vla_ws
source bash/setup_systemros.sh
source install/setup.bash
ros2 run vla_center get_action
```

这个节点监听 ZMQ action socket：

```text
tcp://127.0.0.1:5555
```

收到模型动作后发布到 ROS2 关节命令，让 Isaac Sim 机械臂动起来。

### 终端 4：启动 SmolVLA 推理脚本

推荐基础命令：

```bash
source /home/dreamland/miniconda3/etc/profile.d/conda.sh
conda activate smolvla

export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/smolvla/hf_cache
export HF_HUB_CACHE=/smolvla/hf_cache/hub
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HF_ENDPOINT

export PYTHONPATH=/home/dreamland/lerobot_mylovelyaxe/src:$PYTHONPATH

cd /home/dreamland/lerobot_mylovelyaxe/isaacsim_sim2real/scripts
python so101_follower_smolvla.py \
  --task "pick the red block" \
  --device cuda \
  --log_hz 5 \
  --max-steps 500 \
  --max-delta-rad 0.08 \
  --camera3-source camera3
```

如果只想看模型输出，不想让机械臂动：

```bash
python so101_follower_smolvla.py \
  --task "pick the red block" \
  --device cuda \
  --log_hz 1 \
  --dry-run \
  --max-steps 10 \
  --record_images True \
  --record_root /tmp/vla_dryrun_check \
  --camera3-source camera3
```

如果想测试第三路相机是否干扰：

```bash
python so101_follower_smolvla.py \
  --task "pick the red block" \
  --device cuda \
  --log_hz 1 \
  --dry-run \
  --max-steps 10 \
  --record_images True \
  --record_root /tmp/vla_cam3_as_cam2_check \
  --camera3-source camera2
```

## 5. 当前实验结论

### 图像链路

已经确认原始 ZMQ 图像能正常解码：

```text
img1: 480 x 640 x 3
img2: 480 x 640 x 3
img3: 480 x 640 x 3
```

修复 debug 保存后看到：

```text
camera1:
  顶视图，能看到红块，但红块被腕部/夹爪遮挡一部分。

camera2:
  侧视图，红块和机械臂都很清楚。

camera3:
  当前初始状态下主要看到墙和夹爪，看不到红块。
```

测试过把 `camera3` 替换成 `camera2`：

```bash
--camera3-source camera2
```

结果模型动作没有明显变好，说明第三相机看墙可能不是好事，但它不是唯一瓶颈。

### 动作链路

`No actions are sent to real robot.` 是正常日志，意思是没有发送给真实硬件，不代表没有发给 Isaac Sim。真正发给仿真的动作日志是：

```text
Actions sent to simulated robot (radian): [...]
```

真实发送动作时，`get_action.py` 会收到动作，并通过 ROS2 发给 Isaac Sim。

### 任务文本

测试过：

```text
pick the red block from above
pick the red block
```

`pick the red block` 更接近作者默认用法，模型动作更明显，会逐渐向方块附近靠近。

### 当前行为

当前最典型的问题是：

```text
机械臂会从侧面靠近红块，但没有形成稳定、有效的夹取姿态。
```

这说明现在不是完全没有视觉理解，也不是通讯没通。它至少能朝红块附近移动。卡住点更像：

```text
末端姿态/夹爪语义/动作空间细节/模型能力
```

中的一个或多个问题。

## 6. 当前卡住的问题

### 问题 1：接近方式像侧抓，但夹爪没有真正对准

模型能靠近方块，但经常是从侧面过去，末端姿态不稳定，无法把夹爪摆成可以夹住方块的状态。

可能原因：

```text
1. SmolVLA base 本身没有针对当前 Isaac Sim SO101 场景微调。
2. 当前场景、方块位置、相机视角、初始姿态和训练分布不同。
3. wrist_flex / wrist_roll / gripper 的动作语义还有细节偏差。
4. gripper 正负方向或开合范围与模型预期不同。
5. 模型输出 action chunk 每次重规划目标变化较大，执行时看起来不连续。
```

### 问题 2：夹爪语义还没有单独验证

目前还没有做绕开模型的 manual action test。下一步应该直接发固定动作确认：

```text
只张开夹爪
只闭合夹爪
只转 wrist_roll
只动 wrist_flex
```

这样可以确认模型输出的 gripper/wrist 正方向，是否和 Isaac Sim 里实际视觉运动一致。

### 问题 3：动作平滑和动作块策略还没系统整理

当前用：

```bash
--max-delta-rad 0.03
```

限制每一步关节目标变化，避免模型动作突然跳变。不限制时模型会输出较大跳变，容易出现突然伸出去或姿态突变。

但这个只是执行层平滑，不代表模型策略本身是正确的。后面还需要决定：

```text
1. 是否继续使用每步 select_action。
2. 是否明确使用/缓存 SmolVLA action chunk 的前若干步。
3. 是否需要加更合理的低通滤波或轨迹插值。
```

## 7. 后续建议路线

### A. 先做 manual action test

目标：确认执行接口和末端关节语义。

应该绕开 SmolVLA，直接向 `tcp://127.0.0.1:5555` 发几组固定 6 维 rad action：

```text
[current shoulder_pan,
 current shoulder_lift,
 current elbow_flex,
 current wrist_flex,
 current wrist_roll,
 changed gripper]
```

观察：

```text
gripper 增大是张开还是闭合？
gripper 减小是张开还是闭合？
wrist_flex 正方向实际怎么转？
wrist_roll 正方向实际怎么转？
```

### B. 再跑 VLA，必要时尝试 gripper/wrist sign 修正

如果 manual test 发现 gripper 或 wrist 方向和预期相反，再在 `joint_state_pos2rad` 后对对应关节做符号/范围修正，或者在 action 输出层加一个可控开关做对照。

### C. 如果动作语义正确，则进入模型能力判断

如果执行语义都对，但 SmolVLA base 仍然只能靠近不能抓，那么很可能需要：

```text
1. 用当前 Isaac Sim 场景采集 demonstrations。
2. 按 LeRobot 数据格式整理 dataset。
3. 对 smolvla_base 做 finetune。
```

这时问题就从“接入链路”变成“策略训练”。

## 8. 当前推荐使用命令

默认真实仿真测试：

```bash
source /home/dreamland/miniconda3/etc/profile.d/conda.sh
conda activate smolvla

export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/smolvla/hf_cache
export HF_HUB_CACHE=/smolvla/hf_cache/hub
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HF_ENDPOINT
export PYTHONPATH=/home/dreamland/lerobot_mylovelyaxe/src:$PYTHONPATH

cd /home/dreamland/lerobot_mylovelyaxe/isaacsim_sim2real/scripts
python so101_follower_smolvla.py \
  --task "pick the red block" \
  --device cuda \
  --log_hz 1 \
  --max-steps 80 \
  --max-delta-rad 0.03 \
  --camera3-source camera3
```

默认 dry-run 调试：

```bash
source /home/dreamland/miniconda3/etc/profile.d/conda.sh
conda activate smolvla

export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/smolvla/hf_cache
export HF_HUB_CACHE=/smolvla/hf_cache/hub
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset HF_ENDPOINT
export PYTHONPATH=/home/dreamland/lerobot_mylovelyaxe/src:$PYTHONPATH

cd /home/dreamland/lerobot_mylovelyaxe/isaacsim_sim2real/scripts
python so101_follower_smolvla.py \
  --task "pick the red block" \
  --device cuda \
  --log_hz 1 \
  --dry-run \
  --max-steps 10 \
  --record_images True \
  --record_root /tmp/vla_dryrun_check \
  --camera3-source camera3
```

## 9. 文件位置总结

Isaac Sim + ROS workspace：

```bash
/home/dreamland/isaacsim_vla_ws
```

作者 LeRobot fork：

```bash
/home/dreamland/lerobot_mylovelyaxe
```

官方 LeRobot：

```bash
/home/dreamland/lerobot_official
```

SmolVLA conda 环境：

```bash
/home/dreamland/miniconda3/envs/smolvla
```

模型缓存：

```bash
/smolvla/hf_cache
```

临时 debug 图：

```bash
/tmp/vla_*
```

