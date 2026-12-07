# 03 · 推理与实机部署

lerobot 0.7.0 中，实机策略推理使用 **`lerobot-rollout`**（`lerobot-record` 只负责遥操作录制，不接受 policy；`lerobot-eval` 用于仿真环境基准）。

## 3.1 推理前提

- 训练完成的 checkpoint：`/root/autodl-tmp/outputs/pi05_v07_tissue/checkpoints/last/pretrained_model`
- 必须使用 **0.7 环境**（0.7 的 checkpoint 与 0.4.4 不通用）
- `--policy.path` 指向 `pretrained_model/` 目录（不是父目录），会同时加载权重、config 和 processor

```bash
conda activate lerobot_pi05_v07
# 环境变量已由 conda 注入；手动调用二进制时需要 export：
# export HF_ENDPOINT=https://hf-mirror.com
# export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
```

## 3.2 机器人准备

1. **找串口**
   ```bash
   lerobot-find-port
   ```
   拔插一次 USB，记录新出现的 `/dev/ttyACM*`。
2. **找相机**（确认前后相机设备路径与图像）
   ```bash
   lerobot-find-cameras opencv
   ```
3. **校准**（如果这台 SO-101 已经校准过，可跳过并复用原校准文件）
   ```bash
   lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0
   ```

### 相机命名必须与训练一致

训练数据里的图像 key 是：

- `observation.images.front`
- `observation.images.wrist`

因此 rollout 的相机字典必须使用 `front` 和 `wrist` 这两个名字（大小写一致），否则策略找不到输入：

```bash
--robot.cameras="{ front: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}}"
```

相机的分辨率/帧率建议与录制数据一致（640×480 @ 30fps）；策略内部会 resize 到 224×224，但控制循环的 `--fps` 应与训练数据一致（30）。

## 3.3 基础推理（同步模式，先验证）

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=/root/autodl-tmp/outputs/pi05_v07_tissue/checkpoints/last/pretrained_model \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}}" \
  --task="put the tissue into the bowl" \
  --fps=30 \
  --duration=10 \
  --device=cuda
```

- `--strategy.type=base`：直接执行策略
- `--task`：语言指令，必须与训练/任务语义一致
- `--duration=10`：先跑 10 秒验证，稳定后加长
- `--device=cuda`
- Ctrl+C 可随时停止

## 3.4 RTC 推理（推荐用于 pi0.5 这类慢 VLA）

### 3.4.1 Guided RTC（普通 checkpoint 可用）

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=/root/autodl-tmp/outputs/pi05_v07_tissue/checkpoints/last/pretrained_model \
  --inference.type=rtc \
  --inference.rtc.mode=guided \
  --inference.rtc.execution_horizon=10 \
  --inference.rtc.max_guidance_weight=10.0 \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}}" \
  --task="put the tissue into the bowl" \
  --fps=30 --duration=60 --device=cuda
```

### 3.4.2 Trained RTC（checkpoint 用 `--policy.rtc_training_max_delay` 训练过）

```bash
  --inference.type=rtc \
  --inference.rtc.mode=trained \
  --inference.rtc.execution_horizon=10
```

若训练时用了 `--policy.rtc_training_max_delay=10`，`execution_horizon` 应取
**10 ~ (chunk_size - 10) = 10~40** 之间。延迟超出训练范围时，RTC 会丢弃该 chunk 并重试。

## 3.5 MEM checkpoint 推理

如果训练时启用了 `--policy.use_visual_memory=true` / `--policy.use_proprioceptive_memory=true`，
推理命令**不需要额外参数**：MEM 开关保存在 checkpoint 的 `config.json` 中，策略会在内部维护
图像历史，并在 `reset()` 时清空。

注意：

- 控制循环保持训练时的 `--fps=30`，`memory_stride=30` 才对应 1 秒
- MEM 会让单步推理稍慢、显存稍高；如果 24GB 吃紧，可先测 `--duration=10`

## 3.6 常用参数

| 参数 | 说明 |
|---|---|
| `--strategy.type=base` | 最简单的策略执行模式 |
| `--policy.path=.../pretrained_model` | checkpoint 目录 |
| `--robot.type=so101_follower` | SO-101 follower |
| `--robot.port` | 串口，如 `/dev/ttyACM0` |
| `--robot.cameras` | JSON 字典，名字必须为 `front` / `wrist` |
| `--task` | 语言指令 |
| `--fps=30` | 控制频率，与训练数据一致 |
| `--duration` | 运行秒数；不填则持续运行直到手动停止 |
| `--device=cuda` | 推理设备 |
| `--display_data=true` | 可视化相机画面（可选） |

## 3.7 安全建议

1. 首次部署务必用 `--duration=10`，手放在电源/急停上
2. 清空工作空间，固定好相机和纸巾/碗
3. 先用 `--display_data=true` 检查相机视角与训练时一致
4. 确认动作方向和幅度后才延长运行时间
5. 若机器人动作异常（抖动、反向、幅度过大），立即 Ctrl+C 并检查：
   - 相机名字是否 front/wrist
   - 串口是否正确
   - 控制 fps 是否 30
   - checkpoint 是否训练完成（不是 smoke test 的随机权重）

## 3.8 仿真评估（可选）

`lerobot-eval` 只支持仿真环境（`--env.type=libero`、`metaworld` 等）：

```bash
lerobot-eval --env.type=libero --policy.path=... --eval.n_episodes=10
```

实机评估请使用上面的 `lerobot-rollout`。

## 3.9 远程推理（可选）

如果希望把策略放到另一台机器/进程，可用 `lerobot-policy-server` + `--inference.type=remote`。
单卡本机场景无需使用。
