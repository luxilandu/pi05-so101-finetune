# 03 · 数据采集（SO-101 遥操作 → LeRobot 数据集）

本项目使用 `lerobot-record` 采集 SO-101 遥操作示范，保存为 LeRobot **v3.0** 数据集。
数据采集不需要 GPU，也不需要加载模型；在连接机械臂和相机的电脑上运行即可。

## 3.1 数据流

```
SO-101 leader（关闭力矩，人手拖动）
   │  teleop.get_action()：读取 leader 的 Present_Position
   │  5 个关节（度）+ 夹爪（0–100%）
   ▼
SO-101 follower
   │  send_action()：写入 Goal_Position（位置伺服跟随）
   │  get_observation()：读回 Present_Position（observation.state）+ 相机图像
   ▼
lerobot-record（记录循环，30 Hz）
   │  observation.state（follower 实际位置）
   │  action（leader 遥操作动作，即 follower 目标）
   │  observation.images.front / wrist（640×480 RGB）
   │  task = "put the tissue into the bowl"
   ▼
LeRobot v3.0 数据集
   ├── data/chunk-000/file-000.parquet   # state / action / timestamp / frame_index / ...
   ├── videos/observation.images.front/  # AV1 MP4
   ├── videos/observation.images.wrist/  # AV1 MP4
   └── meta/{info.json, stats.json, tasks.parquet, episodes/...}
```

- leader 和 follower 的关节空间完全一致，是**逐关节直接映射**，没有 IK 或末端位姿转换。
- `action` 记录的是 leader 侧遥操作命令（`teleop_action_processor` 的输出）；`observation.state` 是 follower 的实测位置，两者差值即跟踪误差。

## 3.2 准备

### 硬件

- SO-101 follower（6 个 STS3215 舵机：5 关节 + 夹爪）
- SO-101 leader（遥操作臂）
- 两路 USB 相机：正面（`front`）和腕部（`wrist`），建议 640×480 @ 30 fps
- 两条 USB 转串口线（分别连接 leader 和 follower）

### 软件环境（机器人电脑）

Python 3.12 + LeRobot 0.7.0：

```bash
pip install "lerobot[core-scripts,feetech]==0.7.0"
```

- `dataset`：LeRobot 数据集读写、视频编码
- `hardware`：pynput / pyserial 等硬件依赖
- `viz`：`--display_data=true` 的可视化（rerun / foxglove）
- `feetech`：SO-101 舵机串口依赖

如果不需要可视化，也可以只装 `lerobot[dataset,hardware,feetech]==0.7.0`。

### 查找串口

```bash
lerobot-find-port
```

按提示拔插 USB 线，记录新出现的端口：

- Windows：`COM4`、`COM5` 等
- Linux：`/dev/ttyACM0`、`/dev/ttyACM1` 等

本项目采集时 follower 使用 `COM4`，leader 使用 `COM5`（以实际枚举为准）。

### 查找相机

```bash
lerobot-find-cameras opencv
```

逐个打开相机确认画面，记录设备索引：本项目为 `front: 1`、`wrist: 2`（不同电脑/插口会变化）。
相机 key 必须命名为 **`front`** 和 **`wrist`**，与训练数据、远程推理的特征名一致。

## 3.3 标定

每台机械臂（leader 和 follower 各一个）需要一套标定；如果已有同一 `id` 的标定文件，可直接复用，不需要重新标定。

```bash
# follower
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port=COM4 \
  --robot.id=my_so101_follower

# leader
lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port=COM5 \
  --teleop.id=my_so101_leader
```

0.7.0 默认标定文件位置（Windows 下 `~` 为 `C:\Users\<user>`）：

```
~/.cache/huggingface/lerobot/calibration/robots/so_follower/<robot.id>.json
~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/<teleop.id>.json
```

注意：

- 旧版本目录名是 `robots/so101_follower`（以及 `teleoperators/so101_leader`）；0.7.0 使用 `so_follower` / `so_leader`。
  复用旧标定时，把 JSON 复制到新目录，并保持文件名 `id` 与命令里的 `--robot.id` / `--teleop.id` 一致。
- 也通过 `--robot.calibration_dir=...` / `--teleop.calibration_dir=...` 显式指定目录。
- 动作是**绝对关节位置**，采集、训练、部署必须使用同一套标定；否则部署时关节目标会产生系统偏移。
- 标定文件不在数据集内，请单独备份。

## 3.4 录制命令

Windows 示例（本项目实际采集所用参数，已补全 `--dataset.no_stamp=true`）：

```bat
lerobot-record ^
  --robot.type=so101_follower ^
  --robot.port=COM4 ^
  --robot.id=my_so101_follower ^
  --robot.use_degrees=true ^
  --robot.cameras="{ wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" ^
  --teleop.type=so101_leader ^
  --teleop.port=COM5 ^
  --teleop.id=my_so101_leader ^
  --teleop.use_degrees=true ^
  --dataset.repo_id=local/put_tissue_into_bowl ^
  --dataset.root=D:\lerobot_datasets\put_tissue_into_bowl ^
  --dataset.fps=30 ^
  --dataset.num_episodes=50 ^
  --dataset.single_task="put the tissue into the bowl" ^
  --dataset.push_to_hub=false ^
  --dataset.no_stamp=true ^
  --display_data=true
```

Linux 下把续行符 `^` 换成 `\`，端口改为 `/dev/ttyACM*`，相机索引改为 `/dev/video*` 或数字索引。

参数说明：

| 参数 | 说明 |
|---|---|
| `--robot.type=so101_follower` | SO-101 follower（6 自由度） |
| `--robot.use_degrees=true` | 5 个关节输出角度（度），夹爪固定为 0–100% |
| `--robot.cameras=...` | 两路相机；名字必须是 `front` / `wrist`，640×480@30 fps |
| `--teleop.type=so101_leader` | 遥操作 leader 臂 |
| `--dataset.root=...` | 数据集保存目录（包含 `meta/`、`data/`、`videos/`） |
| `--dataset.single_task=...` | 任务文本；本项目固定为 `put the tissue into the bowl`（拼写必须一致） |
| `--dataset.num_episodes=50` | 采集 50 条 episode |
| `--dataset.push_to_hub=false` | 不自动上传 Hugging Face Hub |
| `--dataset.no_stamp=true` | 不自动给 repo_id 追加时间戳（0.7.0 默认会追加 `_YYYYMMDD_HHMMSS`） |
| `--display_data=true` | 打开可视化窗口检查相机画面与动作；无显示环境可去掉 |

可选优化：

- `--dataset.streaming_encoding=true --dataset.encoder_threads=2`：边录边编码视频，保存 episode 更快（LeRobot 推荐）。
- `--dataset.episode_time_s=30 --dataset.reset_time_s=30`：设置单条录制/重置的最长秒数（默认各 60 秒），到时自动结束；一般配合下面的按键提前结束。
- `--resume=true`：在已有数据集上继续追加录制（保持相同 `--dataset.root` 和 `--dataset.repo_id`）。

## 3.5 录制流程与按键

1. 开始前把纸巾和碗摆到固定初始位置，leader 和 follower 放到安全起始姿态。
2. 运行 `lerobot-record`，连接设备后直接开始第 0 条 episode（语音/日志提示 `Recording episode 0`）。
3. 手拖 leader 完成一次“把纸巾放进碗里”，follower 同步跟随；每个控制周期（30 Hz）记录一帧。
4. 任务完成后按 **`→`（或 `n`）** 提前结束当前 episode；进入 reset 阶段后重置纸巾/碗（按 **`→`/`n`** 可提前结束 reset，开始下一条）。
5. 重复直到录满 `num_episodes` 条；或在合适时机按 **`q`（或 `Esc`）** 退出。

| 按键 | 作用 |
|---|---|
| `→` / `n` | 结束当前录制/重置阶段（当前 episode 保存，进入下一阶段） |
| `←` / `r` | 丢弃当前 episode，重新录制 |
| `Esc` / `q` | 停止录制（当前 episode 缓冲也会被保存；建议先按 `n` 结束 episode，再在 reset 阶段按 `q` 退出） |

- `episode_time_s` / `reset_time_s` 是阶段最长时长（默认 60 秒），到时会自动结束，不按按键也不会无限录。
- 本项目 50 条 episode 长度为 374–562 帧（约 12.4–18.7 秒），每条在任务完成后用 `→`/`n` 提前结束。

## 3.6 每帧会记录什么

| 数据集字段 | 来源 | 说明 |
|---|---|---|
| `action` | leader `get_action()` | 6 维绝对关节目标（5 关节度 + 夹爪 0–100%） |
| `observation.state` | follower `get_observation()` 的 `Present_Position` | 6 维实际关节位置 |
| `observation.images.front` | front 相机 | 640×480 RGB |
| `observation.images.wrist` | wrist 相机 | 640×480 RGB |
| `timestamp` / `frame_index` | `DatasetWriter` 自动生成 | `frame_index / fps` |
| `episode_index` / `index` / `task_index` | `save_episode` 自动分配 | episode / 全局帧号 / 任务编号 |

- 视频按 AV1 编码（`info.json` 中 `video.codec=av1`、`pix_fmt=yuv420p`、`fps=30`、无音频）。
- `meta/stats.json` 自动计算 min/max/mean/std 和 **q01/q99**，pi0.5 训练时用 q01/q99 做 QUANTILES 归一化。
- 数据集中不包含 leader 状态、力矩、触觉、深度、reward/success 标签或标定文件。

## 3.7 录制后检查

确认以下文件存在：

```
<root>/meta/info.json
<root>/meta/stats.json
<root>/meta/tasks.parquet
<root>/meta/episodes/chunk-000/file-000.parquet
<root>/data/chunk-000/file-000.parquet
<root>/videos/observation.images.front/...
<root>/videos/observation.images.wrist/...
```

用 Python 快速核对：

```python
import json
root = r"D:\lerobot_datasets\put_tissue_into_bowl"
info = json.load(open(f"{root}/meta/info.json"))
print(info["total_episodes"], info["total_frames"], info["fps"], info["robot_type"])
print(info["features"].keys())

stats = json.load(open(f"{root}/meta/stats.json"))
print("state q01/q99:", "q01" in stats["observation.state"], "q99" in stats["observation.state"])
print("action q01/q99:", "q01" in stats["action"], "q99" in stats["action"])
```

本项目最终数据集（50 条）的期望值：

- `total_episodes = 50`
- `total_frames = 21,716`
- `fps = 30`
- `robot_type = so_follower`
- `features` 包含 `action`(6)、`observation.state`(6)、`observation.images.front`、`observation.images.wrist`
- `stats.json` 中 state/action 均包含 `q01` / `q99`
- `tasks.parquet` 只有一条任务：`put the tissue into the bowl`

## 3.8 常见问题

| 现象 | 处理 |
|---|---|
| 找不到串口 / 端口打开失败 | 拔插 USB 重跑 `lerobot-find-port`；确认 leader/follower 用了不同端口 |
| 提示重新标定 | 0.7.0 标定目录是 `robots/so_follower` 和 `teleoperators/so_leader`；把旧 JSON 复制过去，或确认 `--robot.id` / `--teleop.id` 与文件名一致 |
| 相机打不开或画面顺序不对 | `lerobot-find-cameras opencv` 逐个打开确认；相机名固定 `front` / `wrist` |
| 录制帧率不稳 | 关闭其他占用 USB/CPU 的程序；使用 `--dataset.streaming_encoding=true --dataset.encoder_threads=2` |
| 训练/推理时找不到任务 | `single_task` 必须是 `put the tissue into the bowl`，与训练和 `lerobot-rollout --task` 完全一致 |
| 不想上传 Hub | 加 `--dataset.push_to_hub=false` |
| 目录名多了时间戳 | 加 `--dataset.no_stamp=true`，或直接使用 `--dataset.root` 指定固定目录 |

采集完成后，直接在训练脚本中设置 `DATASET_ROOT=<root>` 即可，处理流程见 [02-training.md](02-training.md) 与 [07-qa.md](07-qa.md) 的 Q37/Q38。
