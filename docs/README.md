# π0.5 + LeRobot 0.7.0 完整流程

> 适用机器：AutoDL，单卡 RTX 3090 24GB
> 数据集：SO-101 双相机，**50 条示范**，30fps，任务 `put the tissue into the bowl`
> 脚本：`scripts/train_pi05_30k.sh`、`scripts/rollout_remote_windows.cmd`

## 文档索引

| 文件 | 内容 |
|---|---|
| [01-environment.md](01-environment.md) | conda 环境、版本选型、镜像/缓存、HF token、验证清单 |
| [02-training.md](02-training.md) | 50 条数据集、30k 步训练、Trackio 监控、checkpoint 与磁盘、loss 曲线 |
| [03-data-collection.md](03-data-collection.md) | SO-101 遥操作采集：准备、标定、`lerobot-record` 命令、按键与数据检查 |
| [04-troubleshooting.md](04-troubleshooting.md) | 已知坑与解决方案（系统盘、gated token、torchcodec、OOM、Trackio） |
| [05-remote-inference.md](05-remote-inference.md) | 远程推理：服务器跑 policy、电脑控制机械臂（SSH 隧道 + Zenoh） |
| [07-qa.md](07-qa.md) | 本次对话问题整理（Q&A 速查） |

[![任务阶段：接近 → 抓取 → 抬起 → 放入碗中](assets/task_stages.jpg)](assets/rtc_25k_eh15_gw10_chunk50.mp4)

实机演示视频（25k checkpoint + guided RTC，带背景音乐）：[rtc_25k_eh15_gw10_chunk50.mp4](assets/rtc_25k_eh15_gw10_chunk50.mp4)

## 快速开始

```bash
# 1. 激活 0.7 环境（环境变量已写入 conda，激活即生效）
conda activate lerobot_pi05_v07

# 2. 30k 步正式训练（输出目录必须不存在）
DATASET_ROOT=/root/autodl-tmp/pi05/datasets/put_tissue_into_bowl \
OUTPUT_DIR=/root/autodl-tmp/pi05/outputs/pi05_v07_tissue_tracked \
STEPS=30000 BATCH_SIZE=4 \
TRACKIO_ENABLE=true TRACKIO_PROJECT=pi05_tissue TRACKIO_RUN_NAME=pi05_v07_tissue_50ep_30k \
bash scripts/train_pi05_30k.sh
```

数据采集见 [03-data-collection.md](03-data-collection.md)，训练说明见 [02-training.md](02-training.md)，远程推理见 [05-remote-inference.md](05-remote-inference.md)。

## 关键事实（实测）

| 项目 | 数值 |
|---|---|
| 环境 | `lerobot_pi05_v07`，Python 3.12.16 |
| lerobot | 0.7.0（含 `pi05` / RTC / MEM） |
| torch | 2.7.1+cu126，CUDA 可用 |
| transformers | 5.22.2 |
| 数据集 | LeRobot v3.0，SO-101，**50 集 / 21,716 帧 / 30fps / 2 相机 480×640** |
| 训练 | 30,000 步，batch 4，约 1.48 秒/步，约 12.4 小时 |
| 最终 loss | 0.022（最低 0.0196，第 28,450 步） |
| 参数量 | 693M 可训练（实际更新约 430M）/ 4.14B 总计 |
| 单个 checkpoint | 约 **11GB**（9.35GB 模型 + 2.2GB optimizer） |
| 远程推理 | 25k guided RTC：`execution_horizon=15`、`max_guidance_weight=10.0`、`chunk_size=50` |
| 训练监控 | Trackio 0.45.1（0.7.0 内置，取代 wandb） |

## 重要提醒

1. **只使用 0.7.0 环境**：`lerobot_pi05_v07`（Python 3.12）。旧 0.4.4 环境与 checkpoint 格式不通用，已不再使用。
2. **系统盘只有 30GB**：HF / pip / Trackio 缓存放数据盘（本环境已配置）。
3. **HF token 不要写进仓库**：token 存在 `~/.cache/huggingface/token`。
4. **24GB 显存**：必须 `--policy.train_expert_only=true` 冻结 VLM，配合 bf16 + gradient checkpointing + batch 4。
