# 02 · 数据与训练

## 2.1 数据集

| 项目 | 值 |
|---|---|
| 路径 | `/root/autodl-tmp/datasets/put_tissue_into_bowl` |
| 格式 | LeRobot **v3.0**（`meta/episodes/chunk-000/file-000.parquet`） |
| 机器人 | `so101_follower`（6 自由度 + gripper） |
| 任务文本 | `put the tissue into the bowl` |
| 规模 | 60 episodes / 21348 frames / 30 fps |
| 相机 | `observation.images.front`、`observation.images.wrist`，480×640 |
| 状态/动作 | `observation.state` 6 维、`action` 6 维 |
| 归一化统计 | `meta/stats.json` 已包含 `q01` / `q99`，pi0.5 默认 QUANTILES 直接可用 |

数据集目录必须是包含 `meta/`、`data/`、`videos/` 的那一层（即 `put_tissue_into_bowl/` 本身）。

## 2.2 预训练权重

- 使用原版 `lerobot/pi05_base`（14,467,165,872 字节，F32）
- 0.7.0 能直接读取其 processor 配置（`relative_actions_processor` 已内置），**不需要旧路线里的本地 patch**
- 权重缓存在 `/root/autodl-tmp/hf_cache/hub`，训练时不会重复下载

## 2.3 24GB 显存的训练策略

pi0.5 总计约 4.14B 参数，全参数微调需要 80GB 级显存。单卡 3090 采用：

| 参数 | 作用 |
|---|---|
| `--policy.train_expert_only=true` | 冻结 3B 的 VLM，只训练 action expert + 投影层（约 693M 可训练） |
| `--policy.gradient_checkpointing=true` | 用计算换显存 |
| `--policy.dtype=bfloat16` | 混合精度 |
| `--batch_size=8` | 实测显存约 13.7GB；OOM 时降到 4 |

## 2.4 Smoke test（先验证链路）

```bash
conda activate lerobot_pi05_v07

lerobot-train \
  --dataset.repo_id=local/put_tissue_into_bowl \
  --dataset.root=/root/autodl-tmp/datasets/put_tissue_into_bowl \
  --dataset.video_backend=torchcodec \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.empty_cameras=1 \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=/root/autodl-tmp/outputs/pi05_v07_smoke \
  --job_name=pi05_v07_smoke \
  --batch_size=8 --num_workers=4 \
  --steps=20 --save_freq=20 --log_freq=10 --seed=1000
```

实测结果（2026-12-01）：

- 20/20 步完成，exit 0
- **2.76 秒/步**
- 权重加载：`All keys loaded successfully!`（812 个 key）
- checkpoint：11GB（9.35GB 模型 + 2.2GB optimizer）
- 日志出现 `num_learnable_params=693422112`、`num_total_params=4143404816`

> 约 1 分钟加载模型 + 1 分钟训练 + 10 秒保存。smoke test 产物没有使用价值，可在正式训练前删除。

## 2.5 正式训练（基础版）

```bash
conda activate lerobot_pi05_v07

lerobot-train \
  --dataset.repo_id=local/put_tissue_into_bowl \
  --dataset.root=/root/autodl-tmp/datasets/put_tissue_into_bowl \
  --dataset.video_backend=torchcodec \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.empty_cameras=1 \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=/root/autodl-tmp/outputs/pi05_v07_tissue \
  --job_name=pi05_v07_tissue \
  --batch_size=8 --num_workers=4 \
  --steps=15000 \
  --save_freq=3000 \
  --log_freq=50 \
  --seed=1000
```

关键参数说明：

| 参数 | 说明 |
|---|---|
| `--policy.pretrained_path` | 只加载权重，输入/输出特征从数据集推断；配合 `--policy.type=pi05` 使用 |
| `--policy.empty_cameras=1` | pi0.5 base 预训练使用 3 路相机，本数据集 2 路，补 1 路带 mask 的空相机对齐 |
| `--policy.push_to_hub=false` | 默认是 true，不关会在保存时尝试推送 Hub 而报错 |
| `--steps=15000` | batch 8 下约 5.6 个 epoch（21348 帧 / epoch ≈ 2668 步） |
| `--save_freq=3000` | 每 3k 步存一个 checkpoint（11GB），15k 共 5 个约 55GB |
| `--log_freq=50` | 每 50 步打印一次 loss |

时间估算（实测 2.76 秒/步）：

| steps | 训练时长（约） |
|---|---|
| 10,000 | 7.7 小时 |
| 15,000 | 11.5 小时 |
| 20,000 | 15.3 小时 |

## 2.6 MEM 训练（0.7.0 新特性）

MEM（short-horizon visual/proprioceptive memory）需要在基础命令上增加：

```bash
  --policy.use_visual_memory=true \
  --policy.memory_frames=6 \
  --policy.memory_stride=30 \
  --policy.memory_temporal_attention_every=4 \
```

可选（历史本体感知）：

```bash
  --policy.use_proprioceptive_memory=true \
```

注意事项：

- `memory_stride` 单位是**数据帧**，30fps 数据取 30 = 1 秒间隔（与 MEM 预训练设置一致）
- `memory_frames=6` 包含当前帧，即最近约 5 秒的视觉历史
- MEM 会改变 prompt/序列结构，**必须从训练一开始启用**，不能在中途 checkpoint 上加
- 序列变长，显存和单步时间会增加；建议先用 `--steps=100` 测一次显存
- MEM 是 lerobot 0.7.0 才有的功能（0.6.x 没有）

## 2.7 RTC 训练（0.7.0 新特性）

推理时的 RTC（`rtc_config`）在 0.7 之前的版本就有；**训练时学习 RTC 动作前缀条件**是 0.7.0 新增：

```bash
  --policy.rtc_training_max_delay=10
```

- 取值是预期最大推理延迟（控制步数），必须小于 `chunk_size=50`
- 训练出的 checkpoint 在推理时用 `--inference.rtc.mode=trained`（见 03-inference.md）
- 不加这个参数的普通 checkpoint，推理时仍可用 guided RTC

## 2.8 checkpoint 与磁盘管理

目录结构：

```
/root/autodl-tmp/outputs/pi05_v07_tissue/
└── checkpoints/
    ├── 000003000/
    │   ├── pretrained_model/
    │   │   ├── config.json
    │   │   ├── model.safetensors          # 9.35GB
    │   │   ├── policy_preprocessor.json
    │   │   └── ...
    │   └── training_state/
    │       ├── optimizer_state.safetensors # 2.2GB
    │       └── ...
    ├── ...
    └── last -> 0000xxxx                   # 最新 checkpoint 的软链
```

- 每个 checkpoint **11GB**，没有自动保留策略，`save_freq` 要按磁盘规划
- 部署时用 `checkpoints/last/pretrained_model`
- 训练前可删除 smoke 产物释放约 20GB：
  ```bash
  rm -rf /root/autodl-tmp/outputs/pi05_smoke2 /root/autodl-tmp/outputs/pi05_v07_smoke
  ```
- 查看磁盘：`df -h /root/autodl-tmp`

## 2.9 中断恢复

```bash
lerobot-train \
  ...（其余参数与正式训练完全一致）...
  --output_dir=/root/autodl-tmp/outputs/pi05_v07_tissue \
  --resume=true
```

要求 `output_dir/checkpoints/` 下已有 checkpoint。`last` 软链会指向最新一份。

## 2.10 训练监控（Trackio，0.7.0 已取代 wandb）

> **重要**：lerobot 0.7.0 不再使用 wandb。训练器只读取 `--trackio.*`；旧 checkpoint 里的
> `wandb` 配置会在加载时自动迁移成 `trackio`（只保留 `enable` / `project` / `disable_artifact`）。
> 本环境虽然装着 wandb 包，但训练不会用它。

启用：

```bash
lerobot-train \
  ...（其余参数不变）... \
  --trackio.enable=true \
  --trackio.project=pi05_tissue \
  --trackio.run_name=pi05_v07_tissue_run1
```

- **不需要 wandb 账号，也不需要登录**
- 默认写入本地 SQLite：`$TRACKIO_DIR`（本环境已设为 `/root/autodl-tmp/trackio`，避免占满 30GB 系统盘）
- 查看面板：

```bash
trackio show --project pi05_tissue
```

  远程服务器上默认只监听 `127.0.0.1`，用 SSH 端口转发访问；或加 `--host 0.0.0.0`（注意安全）。
  也可以 `trackio status` / `trackio list` 查看本地项目。

- 想同步到 Hugging Face Space：`--trackio.space_id=用户名/空间名`，需要 HF 写权限 token 且能访问
  huggingface.co；本机镜像环境一般不适用。

每个 `--log_freq` 记录的指标：

| 指标 | 说明 |
|---|---|
| `steps` / `samples` / `episodes` / `epochs` | 训练进度 |
| `loss` | pi05 flow-matching loss（策略返回的其他标量也会记录） |
| `grad_norm` / `lr` | 梯度范数、学习率 |
| `dataloading_s` / `preprocessing_s` / `update_s` / `step_s` / `samples_per_s` | 各阶段耗时与吞吐 |
| `gpu_mem_gb` | CUDA 显存峰值 |
| `eval_loss` | 设置 `--eval_steps=N` 时记录 |
| `sample_weighting/*` | 启用 RA-BC 时记录 |
| `ema/decay` / `ema/step` | 启用 EMA 时记录 |

另外会记录：

- 完整训练配置（`cfg.to_dict()`）
- 控制台输出（`--trackio.capture_console=true`，默认开启）
- checkpoint 作为 artifact：**默认关闭**（`--trackio.disable_artifact=true`），避免每个 11GB
  checkpoint 再复制一份；需要时再显式打开，并注意磁盘/上传空间

终端本身仍可通过 `--log_freq=50` 看到指标；建议另开终端 `watch -n 5 nvidia-smi` 观察显存。

### 实测记录（2026-12-01，20 步 Trackio smoke）

```bash
lerobot-train ... --steps=20 --log_freq=5 --save_checkpoint=false \
  --trackio.enable=true \
  --trackio.project=pi05_trackio_smoke \
  --trackio.run_name=trackio_smoke_run1
```

结果：

- 20/20 步完成，**2.74 秒/步**，显存 13.99GB，exit 0
- Trackio 自动创建 run：`pi05_trackio_smoke / trackio_smoke_run1`
- 数据库：`/root/autodl-tmp/trackio/pi05_trackio_smoke.db`（约 308KB）
- 每 5 步记录一条：loss `0.310 → 0.286 → 0.313 → 0.291`，grad_norm 约 1.36–1.67
- `trackio list metrics` 可见：`train/loss`、`train/grad_norm`、`train/lr`、`train/dataloading_s`、
  `train/preprocessing_s`、`train/update_s`、`train/step_s`、`train/samples_per_s`、
  `train/gpu_mem_gb`、`train/steps/samples/episodes/epochs`
- 系统指标（GPU 利用率、显存、温度、功耗、频率等）写入 `system_metrics` 表
- `configs` 表记录完整训练配置（42 个字段：steps、batch_size、policy 等）

### 面板验证与访问

```bash
trackio show --project pi05_trackio_smoke
```

- 端口默认从 **7860** 开始尝试（可用 `GRADIO_SERVER_PORT` 覆盖）
- 实测 `GET http://127.0.0.1:7860/version` → `200`，返回 `{"version":"0.45.1",...}`
- 实测 `GET http://127.0.0.1:7860/` → `200`，页面标题 `Trackio Dashboard`
- `trackio show` 可能 10–30 秒后才在终端打印 URL（Gradio 初始化）；可直接 curl 7860 确认就绪

AutoDL 远程访问（本地电脑执行）：

```bash
ssh -L 7860:127.0.0.1:7860 root@<autodl-主机> -p <端口>
# 然后浏览器打开 http://127.0.0.1:7860
```

也可以 `--host 0.0.0.0` 直接暴露，但注意安全。

## 2.11 常见训练问题

- 显存 OOM：把 `--batch_size` 降到 4，或确认 `train_expert_only` / `gradient_checkpointing` 已开启
- 视频解码报错：把 `--dataset.video_backend=torchcodec` 换成 `pyav`
- 下载/网络报错：确认 `HF_ENDPOINT` / `HF_HUB_CACHE` 已生效，必要时 `HF_HUB_DISABLE_XET=1`
- 更多见 [04-troubleshooting.md](04-troubleshooting.md)

## 2.12 训练 loss 曲线

50 条数据、30k 步的 flow-matching loss（每 50 步记录一次，蓝色实线为 1k 步滑动平均）：

![30k 训练 loss](assets/loss_30k.png)

log 尺度（更清楚地看后期收敛）：

![30k 训练 loss（log）](assets/loss_30k_log.png)

- 起始 loss：0.292
- 训练结束：0.022
- 最低：0.0196（第 28,450 步）
- 数据来源：Trackio `pi05_tissue.db`；原始数值见 [`assets/loss_30k.csv`](assets/loss_30k.csv)
