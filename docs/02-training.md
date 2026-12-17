# 02 · 数据与训练

## 2.1 数据集

| 项目 | 值 |
|---|---|
| 路径 | `/root/autodl-tmp/pi05/datasets/put_tissue_into_bowl` |
| 格式 | LeRobot **v3.0**（`meta/episodes/chunk-000/file-000.parquet`） |
| 机器人 | `so_follower`（SO-101 follower，6 自由度） |
| 任务文本 | `put the tissue into the bowl`（1 个任务） |
| 规模 | **50 episodes / 21,716 frames / 30 fps**，总时长约 723.9 秒（12.1 分钟） |
| 单条长度 | 374–562 帧（约 12.4–18.7 秒，平均 434.3 帧） |
| 相机 | `observation.images.front`、`observation.images.wrist`，640×480 RGB，AV1，30 fps，无音频 |
| 状态/动作 | `observation.state` 6 维、`action` 6 维：5 个关节角度（度）+ 夹爪（0–100%） |
| 归一化统计 | `meta/stats.json` 已包含 `q01` / `q99`，pi0.5 默认 QUANTILES 直接可用 |
| 划分 | `splits: train 0:50`，全部用于训练，无独立验证集 |

数据集目录必须是包含 `meta/`、`data/`、`videos/` 的那一层（即 `put_tissue_into_bowl/` 本身）。
采集流程（遥操作、标定、`lerobot-record` 命令与按键）见 [03-data-collection.md](03-data-collection.md)。

## 2.2 预训练权重

- 使用原版 `lerobot/pi05_base`（14.5 GB，F32）
- 0.7.0 能直接读取其 processor 配置（`relative_actions_processor` 已内置），不需要本地 patch checkpoint
- 权重缓存在 `/root/autodl-tmp/hf_cache/hub`，训练时不会重复下载
- 分词器 `google/paligemma-3b-pt-224` 是 gated 仓库，下载前需接受 Gemma 协议并登录 HF

## 2.3 24GB 显存的训练策略

pi0.5 总计约 4.14B 参数，全参数微调需要 80GB 级显存。单卡 RTX 3090 采用：

| 参数 | 作用 |
|---|---|
| `--policy.train_expert_only=true` | 冻结 3.45B 的 PaliGemma VLM，只训练动作 expert + 投影/时间 MLP（693M 可训练参数） |
| `--policy.gradient_checkpointing=true` | 用计算换显存 |
| `--policy.dtype=bfloat16` | 混合精度 |
| `--batch_size=4` | 实测约 1.48 秒/步；显存不足时继续降低 batch |

## 2.4 正式训练（30k 步）

训练脚本：`scripts/train_pi05_30k.sh`（输出目录必须不存在）。

```bash
conda activate lerobot_pi05_v07

DATASET_ROOT=/root/autodl-tmp/pi05/datasets/put_tissue_into_bowl \
OUTPUT_DIR=/root/autodl-tmp/pi05/outputs/pi05_v07_tissue_tracked \
STEPS=30000 BATCH_SIZE=4 \
TRACKIO_ENABLE=true TRACKIO_PROJECT=pi05_tissue TRACKIO_RUN_NAME=pi05_v07_tissue_50ep_30k \
bash scripts/train_pi05_30k.sh
```

关键参数：

| 参数 | 说明 |
|---|---|
| `--dataset.video_backend=torchcodec` | 0.7.0 使用 torchcodec 0.5 解码 AV1 视频 |
| `--policy.pretrained_path=lerobot/pi05_base` | 只加载权重，输入/输出特征从数据集推断 |
| `--policy.empty_cameras=1` | pi0.5 base 使用 3 路相机，本数据集 2 路，补 1 路带 mask 的空相机 |
| `--policy.push_to_hub=false` | 关闭保存时推送 Hub |
| `--steps=30000` | 30,000 步 × batch 4 = 120,000 样本，约 5.5 个 epoch（21,716 帧/epoch） |
| `--save_freq=5000` | 每 5k 步保存一个 checkpoint（约 11GB） |
| `--log_freq=50` | 每 50 步打印一次 loss |

本次实测结果（50 条数据、30k 步）：

- 训练时长约 **12.4 小时**，约 **1.48 秒/步**
- loss：起始 0.292 → 结束 0.022，最低 0.0196（第 28,450 步）
- 日志：`/root/autodl-tmp/pi05/outputs/logs/pi05_v07_tissue_50ep_30k.log`

## 2.5 训练监控（Trackio，0.7.0 已取代 wandb）

> 0.7.0 不再使用 wandb；训练器只读取 `--trackio.*`。不需要 wandb 账号或登录。

```bash
--trackio.enable=true --trackio.project=pi05_tissue --trackio.run_name=pi05_v07_tissue_50ep_30k
```

- 默认写入本地 SQLite：`$TRACKIO_DIR`（本环境为 `/root/autodl-tmp/trackio`）
- 本次数据库：`/root/autodl-tmp/trackio/pi05_tissue.db`（run `pi05_v07_tissue_50ep_30k`，600 个 loss 点）
- 面板：`trackio show --project pi05_tissue`（默认 `127.0.0.1:7860`，远程用 SSH 端口转发访问）
- 记录指标：`loss`、`grad_norm`、`lr`、`dataloading_s`、`preprocessing_s`、`update_s`、`step_s`、`samples_per_s`、`gpu_mem_gb`、steps/samples/episodes/epochs、完整配置、控制台输出等

## 2.6 checkpoint 与磁盘管理

目录结构：

```
/root/autodl-tmp/pi05/outputs/pi05_v07_tissue_tracked/
└── checkpoints/
    ├── 005000/ ... 030000/
    │   ├── pretrained_model/
    │   │   ├── config.json
    │   │   ├── model.safetensors          # 9.35GB
    │   │   ├── policy_preprocessor.json   # 含数据集 q01/q99 归一化统计
    │   │   └── ...
    │   └── training_state/
    │       ├── optimizer_state.safetensors # 2.2GB
    │       └── ...
    └── last -> 030000                     # 最新 checkpoint 的软链
```

- 每个 checkpoint 约 **11GB**，30k 步（`save_freq=5000`）共 6 份，约 66GB；没有自动保留策略
- 部署时使用 `checkpoints/<step>/pretrained_model`
- 查看磁盘：`df -h /root/autodl-tmp`

## 2.7 中断恢复

```bash
lerobot-train \
  ...（其余参数与正式训练一致）... \
  --output_dir=/root/autodl-tmp/pi05/outputs/pi05_v07_tissue_tracked \
  --resume=true
```

要求 `output_dir/checkpoints/` 下已有 checkpoint，`last` 软链指向最新一份。

## 2.8 常见训练问题

- 显存 OOM：把 `--batch_size` 降到 4（或更低），或确认 `train_expert_only` / `gradient_checkpointing` 已开启
- 视频解码报错：尝试把 `--dataset.video_backend=torchcodec` 换成 `pyav`
- 下载/网络报错：确认 `HF_ENDPOINT` / `HF_HUB_CACHE` 已生效，必要时 `HF_HUB_DISABLE_XET=1`
- 更多见 [04-troubleshooting.md](04-troubleshooting.md)

## 2.9 训练 loss 曲线

50 条数据、30k 步的 flow-matching loss（每 50 步记录一次，蓝色实线为 1k 步滑动平均）：

![30k 训练 loss](assets/loss_30k.png)

- 起始 loss：0.292
- 训练结束：0.022
- 最低：0.0196（第 28,450 步）
- 数据来源：Trackio `pi05_tissue.db`；原始数值见 [`assets/loss_30k.csv`](assets/loss_30k.csv)
