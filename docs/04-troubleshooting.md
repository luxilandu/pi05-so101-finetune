# 04 · 排错与已知坑

按实际踩坑顺序整理。

## 4.1 下载到一半 `No space left on device`（系统盘 30GB）

**现象**：`hf download` 下到 7.3GB / 14.5GB 时报 `OSError: [Errno 28] No space left on device`，但 `df -h /root/autodl-tmp` 显示还有 100GB+。

**原因**：HF 默认缓存是 `~/.cache/huggingface`，位于 30GB 的系统盘 `/`；数据盘 `/root/autodl-tmp` 是另一块盘。

**处理**：

```bash
# 删除未完成的缓存
rm -rf ~/.cache/huggingface/hub/models--lerobot--pi05_base

# 缓存放到数据盘，并持久化到 conda 环境
mkdir -p /root/autodl-tmp/hf_cache/hub
conda env config vars set HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub -n lerobot_pi05_v07
conda deactivate && conda activate lerobot_pi05_v07

# 重新下载
hf download lerobot/pi05_base
```

同理，pip 的缓存和临时文件也要放数据盘（本环境已配置）：

```bash
export PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
export TMPDIR=/root/autodl-tmp/tmp
```

## 4.2 gated 分词器 403

**现象**：

```
OSError: We couldn't connect to 'https://hf-mirror.com' to load the files...
```

或直接 `curl` 分词器文件返回 **403**（`google/paligemma-3b-pt-224` 是 `gated: manual`）。

**原因**：pi05 的 processor 固定引用 `google/paligemma-3b-pt-224` 的分词器；该仓库需要接受 Gemma license 并提供 token。

**处理**：

1. 在 huggingface.co 登录并接受 license
2. 创建 read token
3. 服务器上执行：
   ```bash
   python -c "from huggingface_hub import login; login(token='hf_xxx')"
   ```
4. 验证：
   ```bash
   python -c "from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained('google/paligemma-3b-pt-224'); print(len(t('test').input_ids))"
   ```

hf-mirror 支持带 token 下载 gated 仓库；镜像站本身不提供登录。

## 4.3 torchcodec 解码报错

**现象（旧环境 0.2.1）**：

```
TypeError: Unknown source type: <class 'fsspec.implementations.local.LocalFileOpener'>
```

**原因**：lerobot 与 torchcodec 版本不匹配。torchcodec 必须与 torch 配套：

| torchcodec | torch |
|---|---|
| 0.2 | 2.6 |
| 0.3 / 0.4 / 0.5 | 2.7 |
| 0.6 / 0.7 | 2.8 |

**处理**：

- 本环境（torch 2.7.1）用 torchcodec 0.5，已实测可解码
- 临时绕过：`--dataset.video_backend=pyav`（需要 `av`，已随 `[dataset]` 安装）
- 不要只升级 torchcodec 而不同步 torch，否则导入直接报版本错误

## 4.4 0.4.4 报 `Processor step 'relative_actions_processor' not found`

**现象**：

```
ImportError: Failed to load processor step from registry.
"Processor step 'relative_actions_processor' not found in registry."
```

**原因**：Hub 上的 `lerobot/pi05_base` 在 2026-06 更新了 processor 配置，加入了
`relative_actions_processor` / `absolute_actions_processor`；lerobot 0.4.4 没有这两个步骤。

**处理（二选一）**：

1. **推荐**：使用 0.7.0 环境（本文档），原生支持，直接用原版 checkpoint
2. 旧环境临时方案：复制一份本地 checkpoint，删掉 processor JSON 里两个 `enabled: false` 的步骤，
   然后 `--policy.pretrained_path=/root/autodl-tmp/models/pi05_base_local`
   （权重用软链，不复制 14.5GB）

## 4.5 0.4.4 加载权重时提示 `Missing key(s): ...embed_tokens.weight`

**结论：无害。** PaliGemma 的配置是 `tie_word_embeddings=True`，`lm_head.weight` 与
`embed_tokens.weight` 共享同一张量；checkpoint 只存 `lm_head` 是正常的，加载后 embedding 会同步。
0.7.0 已修复该加载逻辑，日志显示 `All keys loaded successfully!`。

## 4.6 显存不足（OOM）

**现象**：`torch.OutOfMemoryError`，或进程被 kill。

**处理**：

1. 确认 `--policy.train_expert_only=true`（冻结 VLM）
2. 确认 `--policy.gradient_checkpointing=true`
3. 确认 `--policy.dtype=bfloat16`
4. `--batch_size` 从 8 降到 4
5. 关闭其他占用 GPU 的进程：`nvidia-smi`

实测 batch 8 约占 13.7GB / 24GB。

## 4.7 checkpoint 太大 / 磁盘不足

- 每个 checkpoint **11GB**（9.35GB 模型 + 2.2GB optimizer）
- 没有自动清理策略，`--save_freq=3000` 在 15k 步下是 5 份（约 55GB）
- smoke 产物可删：
  ```bash
  rm -rf /root/autodl-tmp/outputs/pi05_smoke2 /root/autodl-tmp/outputs/pi05_v07_smoke
  ```
- 查看：`df -h /root/autodl-tmp`

## 4.8 版本/特性矩阵

| 特性 | 0.5.1 | 0.6.x | **0.7.0** |
|---|---|---|---|
| Python 要求 | ≥3.12 | ≥3.12 | ≥3.12 |
| `relative_actions_processor`（兼容新 checkpoint） | ✅ | ✅ | ✅ |
| 推理 RTC（`rtc_config`） | ✅ | ✅ | ✅ |
| 训练 RTC（`rtc_training_max_delay`） | ❌ | ❌ | ✅ |
| MEM（`use_visual_memory` 等） | ❌ | ❌ | ✅ |

注意：这里的 0.x 是 **lerobot 库版本**，不是 π 模型版本。lerobot 中的策略是 `pi0` / `pi05` / `pi0_fast`，
MEM 是加在 π0.5 policy 上的可选能力。

## 4.9 其他常见问题

| 现象 | 原因/处理 |
|---|---|
| `push_to_hub` 相关报错 | 加 `--policy.push_to_hub=false`（0.7 默认可能是 true） |
| 找不到数据集 | `--dataset.root` 必须指向包含 `meta/ data/ videos/` 的那一层 |
| 训练 loss 不打印 | 设置 `--log_freq=50`；默认 200 |
| 推理时找不到图像输入 | 机器人相机名必须是 `front` / `wrist`，与训练 key 一致 |
| 控制频率不对 | `--fps=30`，与数据集一致 |
| 0.4.4 训练/0.7 部署 | 不支持；checkpoint 格式不同，需同版本环境 |
| HF 下载报 xet 错误 | `export HF_HUB_DISABLE_XET=1` |

## 4.10 0.7 里没有 wandb，监控用 Trackio

**现象**：按旧文档加 `--wandb.enable=true` 不生效，或报未知参数。

**原因**：lerobot 0.7.0 已把实验追踪从 wandb 换成 **Trackio**，训练器只读取 `--trackio.*`。
旧 checkpoint 里的 `wandb` 配置会在加载时自动迁移（只保留 `enable` / `project` / `disable_artifact`，
其余字段丢弃）。本环境的 wandb 包虽然存在，但训练不会调用它。

**处理**：

```bash
--trackio.enable=true --trackio.project=pi05_tissue --trackio.run_name=run1
```

本地模式不需要账号；数据写在 `TRACKIO_DIR`（本环境为 `/root/autodl-tmp/trackio`），
用 `trackio show --project pi05_tissue` 查看。
只有 `--trackio.space_id=user/space` 远程同步才需要 HF 写权限 token。
如果坚持用 wandb，只能回 0.4.4 环境；且 wandb.ai 在本机通常不可达，需 `WANDB_MODE=offline`。

## 4.11 Trackio 面板打不开 / 看不到 URL

**现象**：`trackio show --project ...` 启动后终端迟迟不打印 URL，或本地浏览器访问不到面板。

**处理**：

- 面板默认只监听 `127.0.0.1:7860`（Gradio 初始化可能需要 10–30 秒才打印 URL）
- 先在服务器上验证：
  ```bash
  curl http://127.0.0.1:7860/version
  # 期望 200，返回 {"version":"0.45.1",...}
  ```
- 本地电脑用 SSH 端口转发访问：
  ```bash
  ssh -L 7860:127.0.0.1:7860 root@<autodl-主机> -p <端口>
  # 浏览器打开 http://127.0.0.1:7860
  ```
- 需要直接暴露时用 `trackio show --project ... --host 0.0.0.0`，但注意安全
- 确认训练和查看面板使用同一个 `TRACKIO_DIR`（本环境为 `/root/autodl-tmp/trackio`）

## 4.12 安全提醒

HF token 曾以明文形式出现在聊天/命令中。训练跑通后建议：

1. 到 https://huggingface.co/settings/tokens revoke 旧 token
2. 重新生成一个 read token
3. 重新 `login()` 更新本地缓存
4. 不要把 token 写入脚本、文档或 git 仓库
