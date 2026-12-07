# 01 · 环境配置

## 1.1 硬件与系统

- GPU：NVIDIA RTX 3090，24GB 显存（单卡）
- 驱动：595.71.05
- 系统盘：`/` 仅 30GB（overlay），数据盘：`/root/autodl-tmp` 约 900GB
- conda：`/root/autodl-tmp/miniconda3`（在数据盘）

> ⚠️ 系统盘很小。任何大文件（模型缓存、pip 缓存、临时文件）都必须放数据盘，否则会下载到一半报 `No space left on device`。

## 1.2 版本选型依据

lerobot 0.7.0 的硬性要求：

| 依赖 | 要求 |
|---|---|
| Python | ≥ 3.12 |
| torch | ≥ 2.7，< 2.16 |
| torchvision | ≥ 0.22，< 0.30 |
| numpy | ≥ 2.0，< 2.3 |
| huggingface-hub | ≥ 1.31，< 3.0 |
| transformers（`[pi]` extra） | ≥ 5.22，< 5.23 |

torchcodec 与 torch 必须按官方兼容表配套（选错会在导入/解码时报版本错误）：

| torchcodec | torch |
|---|---|
| 0.5 | 2.7 |
| 0.6 / 0.7 | 2.8 |
| 0.8 / 0.9 | 2.9 |

本环境选择：**torch 2.7.1 + torchvision 0.22.1 + torchcodec 0.5 + transformers 5.22.x**。

## 1.3 从零创建环境

```bash
# 1) 创建 Python 3.12 环境（envs 位于数据盘的 miniconda3 下）
conda create -n lerobot_pi05_v07 python=3.12 -y
conda activate lerobot_pi05_v07

# 2) 配置华为 PyPI 镜像（环境级 pip.conf）
cat > "$CONDA_PREFIX/pip.conf" <<'EOF'
[global]
index-url = https://repo.huaweicloud.com/repository/pypi/simple
trusted-host = repo.huaweicloud.com
timeout = 60
retries = 5
EOF

# 3) 缓存和临时文件放数据盘
mkdir -p /root/autodl-tmp/pip_cache /root/autodl-tmp/tmp
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
export TMPDIR=/root/autodl-tmp/tmp

# 4) 安装（版本必须配套）
pip install "lerobot[pi,dataset,training]==0.7.0" \
  "torch==2.7.1" "torchvision==0.22.1" "torchcodec==0.5"

# 5) 把关键环境变量固化到 conda 环境
conda env config vars set \
  HF_ENDPOINT=https://hf-mirror.com \
  HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub \
  HF_HUB_DISABLE_XET=1 \
  PIP_CACHE_DIR=/root/autodl-tmp/pip_cache \
  TMPDIR=/root/autodl-tmp/tmp \
  TRACKIO_DIR=/root/autodl-tmp/trackio \
  -n lerobot_pi05_v07

# 6) 重新激活使环境变量生效
conda deactivate && conda activate lerobot_pi05_v07
```

`[pi,dataset,training]` 三个 extras 的作用：

- `pi`：pi05 推理/训练所需的 transformers、scipy、sentencepiece
- `dataset`：`datasets`、`av`、`torchcodec`（读取 v3.0 视频数据集）
- `training`：`accelerate`、`av`

安装后实际解析到的关键版本（2026-12-01 实测）：

| 包 | 版本 |
|---|---|
| lerobot | 0.7.0 |
| torch | 2.7.1+cu126 |
| torchvision | 0.22.1 |
| torchcodec | 0.5 |
| transformers | 5.22.2 |
| numpy | 2.2.6 |
| accelerate | 1.16.0 |
| datasets | 5.2.0 |
| huggingface-hub | 2.5.0 |
| av | 15.1.0 |

## 1.4 Hugging Face 镜像与 token

本机无法直连 huggingface.co，统一走 `hf-mirror.com`。

### 1.4.1 分词器需要 gated 授权

pi05 的预处理器固定使用 `google/paligemma-3b-pt-224` 的分词器，该仓库是 gated：

1. 在能上网的电脑上登录 https://huggingface.co ，打开
   https://huggingface.co/google/paligemma-3b-pt-224 ，接受 Gemma license
2. 在 https://huggingface.co/settings/tokens 创建 read token
3. 在服务器上写入 token（只需一次）：

```bash
python -c "from huggingface_hub import login; login(token='hf_xxx')"
```

token 会保存在 `~/.cache/huggingface/token`，后续 `from_pretrained` 自动读取。
**不要把 token 写进代码或文档仓库。**

### 1.4.2 缓存位置

- HF 模型缓存：`/root/autodl-tmp/hf_cache/hub`（`HF_HUB_CACHE`）
- 已缓存：`lerobot/pi05_base`（14.5GB）与 PaliGemma 分词器
- 训练监控（Trackio）：默认写 `~/.cache/huggingface/trackio`；本环境已用 `TRACKIO_DIR` 指向
  `/root/autodl-tmp/trackio`，避免占用系统盘

## 1.5 验证清单

激活环境后逐项执行，输出应与右列一致（实测）：

```bash
# 1) Python
python -V
# Python 3.12.16

# 2) torch + CUDA
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 2.7.1+cu126 12.6 True

# 3) torchcodec 解码（用你的数据集视频）
python -c "
import torchcodec
from torchcodec.decoders import VideoDecoder
p='/root/autodl-tmp/datasets/put_tissue_into_bowl/videos/observation.images.front/chunk-000/file-000.mp4'
d=VideoDecoder(p, seek_mode='approximate')
print(torchcodec.__version__, tuple(d[0].shape))
"
# 0.5 (3, 480, 640)

# 4) pi05 与 relative action processor
python -c "
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
import lerobot.processor.relative_action_processor
print('pi05 OK')
"

# 5) 训练 CLI
lerobot-train --help | grep -E "pi05|pretrained_path"

# 6) Trackio（训练监控）
trackio --version
# trackio 0.45.1
```

## 1.6 环境变量汇总

| 变量 | 值 | 作用 |
|---|---|---|
| `HF_ENDPOINT` | `https://hf-mirror.com` | HF 镜像 |
| `HF_HUB_CACHE` | `/root/autodl-tmp/hf_cache/hub` | 模型缓存（数据盘） |
| `HF_HUB_DISABLE_XET` | `1` | 禁用 Xet，避免镜像下载报错 |
| `PIP_CACHE_DIR` | `/root/autodl-tmp/pip_cache` | pip 缓存（数据盘） |
| `TMPDIR` | `/root/autodl-tmp/tmp` | 临时文件（数据盘） |
| `TRACKIO_DIR` | `/root/autodl-tmp/trackio` | 训练监控数据（数据盘） |

这些变量已通过 `conda env config vars set` 写入 `lerobot_pi05_v07`，`conda activate` 后自动生效。
如果直接用绝对路径调用二进制（不激活环境），需要手动 export。

## 1.7 与旧环境的关系

| 环境 | 版本 | 用途 |
|---|---|---|
| `lerobot_pi05` | 0.4.4 / Python 3.10 | 旧路线：需本地 patch checkpoint，无 RTC 训练/MEM |
| `lerobot_pi05_v07` | **0.7.0 / Python 3.12** | **推荐**：原版 checkpoint、RTC、MEM |

两套环境共享 `/root/autodl-tmp/hf_cache/hub` 里的模型权重与分词器，但 **Python 包各自独立**。
checkpoint 格式不通用：0.7 训练出的模型请用 0.7 环境推理。
