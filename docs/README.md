# π0.5 + LeRobot 0.7.0 完整流程

> 适用机器：AutoDL，单卡 RTX 3090 24GB
> 数据集：SO-101 双相机，60 条示范，30fps，任务 `put the tissue into the bowl`
> 最后验证：2026-12-01（所有命令均已在本机实际跑通）

## 文档索引

| 文件 | 内容 |
|---|---|
| [01-environment.md](01-environment.md) | conda 环境、版本选型、镜像/缓存、HF token、验证清单 |
| [02-training.md](02-training.md) | 数据说明、smoke test、正式训练、MEM/RTC 训练、checkpoint 与磁盘 |
| [03-inference.md](03-inference.md) | 实机 rollout、同步/RTC 推理、MEM 模型推理、相机与安全 |
| [04-troubleshooting.md](04-troubleshooting.md) | 已知坑与解决方案（系统盘、gated token、torchcodec、版本矩阵） |
| [05-remote-inference.md](05-remote-inference.md) | 远程推理：服务器跑 policy、电脑控制机械臂（SSH 隧道 + Zenoh） |
| [06-command-log.md](06-command-log.md) | 服务器上实际执行过的命令日志（可复现） |

实机演示：[25k checkpoint + guided RTC（带背景音乐）](assets/rtc_25k_eh15_gw10_chunk50.mp4)

## 快速开始

```bash
# 1. 激活 0.7 环境（环境变量已写入 conda，激活即生效）
conda activate lerobot_pi05_v07

# 2. 20 步 smoke test（约 3 分钟，验证全链路）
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
  --batch_size=8 --num_workers=4 --steps=20 --save_freq=20 --log_freq=10 --seed=1000

# 3. 正式训练（15k 步，约 11.5 小时）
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
  --batch_size=8 --num_workers=4 --steps=15000 \
  --save_freq=3000 --log_freq=50 --seed=1000
```

正式训练时加 `--trackio.enable=true --trackio.project=pi05_tissue` 即可启用 Trackio 监控（无需账号，
见 [02-training.md](02-training.md) 2.10）。

推理命令见 [03-inference.md](03-inference.md)。

## 关键事实（实测）

| 项目 | 数值 |
|---|---|
| 环境 | `lerobot_pi05_v07`，Python 3.12.16 |
| lerobot | 0.7.0（含 `pi05` / RTC / MEM） |
| torch | 2.7.1+cu126，CUDA 可用 |
| transformers | 5.22.2 |
| 数据集 | LeRobot v3.0，SO-101，60 集 / 21348 帧 / 30fps / 2 相机 480×640 |
| 训练速度 | **2.76 秒/步**（batch 8，专家冻结，bf16，gradient checkpointing） |
| 参数量 | 693M 可训练 / 4.14B 总计 |
| 权重加载 | `All keys loaded successfully!`（原版 `lerobot/pi05_base` 直接可用） |
| 单个 checkpoint | **11GB**（9.35GB 模型 + 2.2GB optimizer） |
| 训练监控 | Trackio 0.45.1（0.7.0 内置，取代 wandb）；20 步 smoke 已验证，面板 `127.0.0.1:7860` |

## 重要提醒

1. **两套环境不通用**：
   - `lerobot_pi05`（0.4.4 / Py3.10）：旧路线，需本地 patch checkpoint，无 MEM。
   - `lerobot_pi05_v07`（0.7.0 / Py3.12）：**推荐**，支持 RTC/MEM，checkpoint 格式为 0.7 格式。
   - 0.4.4 训练出的模型要在 0.4.4 环境部署；0.7.0 训练出的模型要在 0.7.0 环境部署。
2. **系统盘只有 30GB**：HF / pip 缓存必须放数据盘（本文档的环境已配置好）。
3. **HF token 不要写进仓库**：token 存在 `~/.cache/huggingface/token`。
4. **24GB 显存**：必须 `--policy.train_expert_only=true` 冻结 VLM，配合 bf16 + gradient checkpointing；batch 建议 8。
