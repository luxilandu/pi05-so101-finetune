# 06 · 服务器操作命令日志

> 记录本次在 AutoDL 服务器上实际执行的主要命令。诊断性的 `ls` / `grep` / `python` 检查没有全部列出。
> 最后更新：2026-12-03
>
> 2026-12-02：旧 `/root/autodl-tmp/outputs`（25k 模型）已删除；随后用新采集的 50 条数据
> （`/root/autodl-tmp/pi05/datasets/put_tissue_into_bowl`）训练 30k 步，产物在
> `/root/autodl-tmp/pi05/outputs/pi05_v07_tissue_tracked`，当前服务端使用 `030000`。

## 0. 没有做的操作

- **没有 clone huggingface/lerobot**：使用 pip 安装的 lerobot 0.7.0
- 没有修改原始 zip 数据，只做了解压
- 没有安装系统级 apt 包
- 没有改动 `lerobot`（0.1.0）环境

## 1. 数据与 HF 缓存

### 1.1 解压示范数据

```bash
mkdir -p /root/autodl-tmp/datasets
cd /root/autodl-tmp/datasets
unzip -o -q /root/autodl-tmp/mytest/put_tissue_into_bowl.zip
# 结果：/root/autodl-tmp/datasets/put_tissue_into_bowl（187MB）
```

### 1.2 登录 HF 并下载 gated 分词器

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN=hf_xxx

python - <<'EOF'
from huggingface_hub import login, snapshot_download
login(token="hf_xxx")
snapshot_download("google/paligemma-3b-pt-224", allow_patterns=["*.json", "*.model", "*.txt"])
EOF
```

### 1.3 缓存迁到数据盘并重下 pi05_base

第一次下载把 30GB 系统盘写满，删除残 file 后迁移缓存：

```bash
rm -rf /root/.cache/huggingface/hub/models--lerobot--pi05_base
mkdir -p /root/autodl-tmp/hf_cache/hub
mv /root/.cache/huggingface/hub/models--google--paligemma-3b-pt-224 /root/autodl-tmp/hf_cache/hub/

conda env config vars set \
  HF_ENDPOINT=https://hf-mirror.com \
  HF_HUB_DISABLE_XET=1 \
  -n lerobot_pi05

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export HF_HUB_DISABLE_XET=1
hf download lerobot/pi05_base
# 校验：model.safetensors = 14467165872 字节
```

### 1.4 0.4.4 用的本地 patch checkpoint

```bash
SNAP=/root/autodl-tmp/hf_cache/hub/models--lerobot--pi05_base/snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0
D=/root/autodl-tmp/models/pi05_base_local
mkdir -p "$D"
ln -sfn "$SNAP/model.safetensors" "$D/model.safetensors"
ln -sfn "$SNAP/config.json" "$D/config.json"
cp "$SNAP/policy_preprocessor.json" "$D/"
cp "$SNAP/policy_postprocessor.json" "$D/"

python3 - <<'EOF'
import json
D = "/root/autodl-tmp/models/pi05_base_local"
drops = {
    "policy_preprocessor.json": {"relative_actions_processor"},
    "policy_postprocessor.json": {"absolute_actions_processor"},
}
for fn, drop in drops.items():
    p = f"{D}/{fn}"
    d = json.load(open(p))
    d["steps"] = [s for s in d["steps"] if s.get("registry_name") not in drop]
    json.dump(d, open(p, "w"), indent=2)
EOF
```

## 2. 创建 lerobot 0.7.0 环境

```bash
conda create -n lerobot_pi05_v07 python=3.12 -y
conda activate lerobot_pi05_v07

cat > "$CONDA_PREFIX/pip.conf" <<'EOF'
[global]
index-url = https://repo.huaweicloud.com/repository/pypi/simple
trusted-host = repo.huaweicloud.com
timeout = 60
retries = 5
EOF

mkdir -p /root/autodl-tmp/pip_cache /root/autodl-tmp/tmp /root/autodl-tmp/trackio
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
export TMPDIR=/root/autodl-tmp/tmp

pip install "lerobot[pi,dataset,training]==0.7.0" \
  "torch==2.7.1" "torchvision==0.22.1" "torchcodec==0.5"

conda env config vars set \
  HF_ENDPOINT=https://hf-mirror.com \
  HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub \
  HF_HUB_DISABLE_XET=1 \
  PIP_CACHE_DIR=/root/autodl-tmp/pip_cache \
  TMPDIR=/root/autodl-tmp/tmp \
  TRACKIO_DIR=/root/autodl-tmp/trackio \
  -n lerobot_pi05_v07

conda deactivate && conda activate lerobot_pi05_v07
```

验证：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 2.7.1+cu126 12.6 True

python -c "
import torchcodec
from torchcodec.decoders import VideoDecoder
p='/root/autodl-tmp/datasets/put_tissue_into_bowl/videos/observation.images.front/chunk-000/file-000.mp4'
print(torchcodec.__version__, tuple(VideoDecoder(p)[0].shape))
"
# 0.5 (3, 480, 640)

python -c "from lerobot.policies.pi05.modeling_pi05 import PI05Policy; print('pi05 OK')"
python -c "import lerobot.processor.relative_action_processor; print('relative action OK')"
```

## 3. Smoke test

### 3.1 0.4.4（旧路线，20 步）

```bash
conda activate lerobot_pi05
lerobot-train \
  --dataset.repo_id=local/put_tissue_into_bowl \
  --dataset.root=/root/autodl-tmp/datasets/put_tissue_into_bowl \
  --dataset.video_backend=pyav \
  --policy.type=pi05 \
  --policy.pretrained_path=/root/autodl-tmp/models/pi05_base_local \
  --policy.empty_cameras=1 \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=/root/autodl-tmp/outputs/pi05_smoke2 \
  --job_name=pi05_smoke2 \
  --batch_size=8 --num_workers=4 \
  --steps=20 --save_freq=20 --seed=1000
```

结果：20/20 步，2.64 秒/步，显存 13.7GB，checkpoint 9.1GB。

### 3.2 0.7.0（20 步，原版 checkpoint）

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
  --steps=20 --save_freq=20 --seed=1000
```

结果：20/20 步，2.76 秒/步，`All keys loaded successfully!`，checkpoint 11GB。

### 3.3 Trackio 验证（20 步，不存 checkpoint）

```bash
lerobot-train \
  ...（同上，输出改为 /root/autodl-tmp/outputs/pi05_trackio_smoke）...
  --steps=20 --log_freq=5 --save_checkpoint=false \
  --trackio.enable=true \
  --trackio.project=pi05_trackio_smoke \
  --trackio.run_name=trackio_smoke_run1
```

查看：

```bash
conda activate lerobot_pi05_v07
trackio list projects
trackio list runs --project pi05_trackio_smoke
trackio list metrics --project pi05_trackio_smoke --run trackio_smoke_run1
trackio show --project pi05_trackio_smoke
# 面板：http://127.0.0.1:7860
```

## 4. 远程推理服务

### 4.1 安装传输依赖

```bash
conda activate lerobot_pi05_v07
pip install "eclipse-zenoh>=1.9.0,<1.11.0" "msgpack>=1.1.0,<2.0.0"
# eclipse-zenoh 1.10.2, msgpack 1.2.4
```

### 4.2 创建服务文件

```text
/root/autodl-tmp/pi05/remote_inference/server.yaml
/root/autodl-tmp/pi05/remote_inference/serve_pi05.py
/root/autodl-tmp/pi05/remote_inference/start_server.sh
chmod +x /root/autodl-tmp/pi05/remote_inference/start_server.sh
```

第一次启动报错：

```
error: `model`: The fields `trust_remote_code` are not valid for ModelConfig
```

从 `server.yaml` 删除 `model.trust_remote_code` 后重试（0.7.0 不支持该字段）。

### 4.3 启动并常驻 tmux

```bash
tmux kill-session -t pi05_server 2>/dev/null || true
tmux new-session -d -s pi05_server \
  "bash /root/autodl-tmp/pi05/remote_inference/start_server.sh 2>&1 | tee -a /root/autodl-tmp/pi05/remote_inference/server.log"
```

验证：

```bash
tail -f /root/autodl-tmp/pi05/remote_inference/server.log
# Policy server ready: deployment=put_tissue instance=...; awaiting one client

python3 -c "import socket; socket.create_connection(('127.0.0.1',7447),2); print('7447 open')"
# 7447 open

tmux ls
```

## 5. 你的 25k 训练（产生当前模型）

从 checkpoint 的 `train_config.json` 还原，实际生效的命令是：

```bash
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
  --batch_size=4 --num_workers=4 \
  --steps=25000 --save_freq=5000 --log_freq=50 --seed=1000
```

说明：原命令在 `--seed=1000` 后少了一个 `\`，导致后面的
`--trackio.enable=true / --trackio.project / --trackio.run_name` 没有传给训练进程；
checkpoint 的 `train_config.json` 显示 `trackio.enable=False`。

产物：

```text
/root/autodl-tmp/outputs/pi05_v07_tissue/checkpoints/
  005000  010000  015000  020000  025000  last -> 025000
```

## 6. 文档与脚本

本会话创建：

```text
/root/autodl-tmp/pi05/docs/README.md
/root/autodl-tmp/pi05/docs/01-environment.md
/root/autodl-tmp/pi05/docs/02-training.md
/root/autodl-tmp/pi05/docs/03-inference.md
/root/autodl-tmp/pi05/docs/04-troubleshooting.md
/root/autodl-tmp/pi05/docs/05-remote-inference.md
/root/autodl-tmp/pi05/docs/06-command-log.md
/root/autodl-tmp/pi05/remote_inference/server.yaml
/root/autodl-tmp/pi05/remote_inference/serve_pi05.py
/root/autodl-tmp/pi05/remote_inference/start_server.sh
/root/autodl-tmp/mytest/train_pi05_tissue.sh   # 0.4.4 路线训练脚本（未使用）
```

## 7. 当前常驻状态

```text
tmux:       pi05_server（远程推理服务）
端口:       127.0.0.1:7447（Zenoh，仅本机）
GPU:        约 9.7GB / 24GB
日志:       /root/autodl-tmp/pi05/remote_inference/server.log
数据盘:     43GB 可用 / 901GB
系统盘:     6.7GB 可用 / 30GB
```

常用运维命令：

```bash
tmux attach -t pi05_server
tail -f /root/autodl-tmp/pi05/remote_inference/server.log
df -h / /root/autodl-tmp
```
