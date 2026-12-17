# 05 · 远程推理（服务器跑 π0.5，电脑控制机械臂）

## 5.1 架构

```
AutoDL GPU 服务器（policy server）                你的电脑（robot client）
┌─────────────────────────────────┐              ┌─────────────────────────────┐
│ lerobot-policy-server           │   SSH 隧道   │ lerobot-rollout             │
│ 25k checkpoint → 动作 chunk      │ <==========> │ SO-101 + front/wrist 相机    │
│ 监听 127.0.0.1:7447             │              │ 连接 tcp/127.0.0.1:7447      │
└─────────────────────────────────┘              └─────────────────────────────┘
```

- 服务器只监听 **127.0.0.1:7447**，不暴露公网端口
- 电脑通过 SSH 本地端口转发接入，客户端 **不加载模型权重**
- 服务器独占一个客户端；客户端断开后 `idle_timeout_s=10` 秒释放，可接受下一个

## 5.2 服务端（本机已配置并验证）

### 依赖

```bash
conda activate lerobot_pi05_v07
pip install "eclipse-zenoh>=1.9.0,<1.11.0" "msgpack>=1.1.0,<2.0.0"
```

（已安装：eclipse-zenoh 1.10.2、msgpack 1.2.4）

### 文件

| 文件 | 作用 |
|---|---|
| `remote_inference/server.yaml`（本机 `/root/autodl-tmp/pi05/remote_inference/server.yaml`） | 部署名、checkpoint、特征契约、Zenoh 监听 |
| `remote_inference/serve_pi05.py` | 启动器；处理 π0.5 的内部空相机 |
| `remote_inference/start_server.sh` | 设置环境变量并启动 server（供 tmux 使用；支持 `LEROBOT_PY`、`SERVER_YAML`） |

关键配置（`server.yaml`）：

- `deployment: put_tissue`
- `model.repo_or_path`: 指向要部署的 checkpoint 的 `pretrained_model/` 目录（仓库模板为占位路径；25k RTC 演示使用 `checkpoints/025000/pretrained_model`）
- `execution.supported_modes: [chunk]`，`action_fps: 30.0`
- `zenoh.listen_endpoints: [tcp/127.0.0.1:7447]`
- `semantics: so101-degrees-gripper-percent-v1`
- `features`: `observation.state`(6)、`observation.images.front`(480×640×3)、
  `observation.images.wrist`(480×640×3)、`action`(6)

### 为什么需要 `serve_pi05.py`

训练时用了 `--policy.empty_cameras=1`，checkpoint 的 `input_features` 里有内部特征
`observation.images.empty_camera_0`。远程协议要求服务端只声明**真实观测**（front/wrist），
且客户端必须提供声明的每个特征，所以不能把空相机写进 wire schema。

启动器只在 `validate_chunk_input_features` 校验期间临时隐藏 `empty_camera_*`，
校验后恢复；策略内部仍按训练时的方式补出第 3 路带 mask 的空相机。

### 启动（tmux，长期运行）

```bash
tmux new -s pi05_server
bash /root/autodl-tmp/pi05/remote_inference/start_server.sh 2>&1 \
  | tee -a /root/autodl-tmp/pi05/remote_inference/server.log
# Ctrl+B 然后 D 分离；tmux attach -t pi05_server 回到会话
```

后台启动/重启：

```bash
tmux kill-session -t pi05_server 2>/dev/null || true
tmux new-session -d -s pi05_server \
  "bash /root/autodl-tmp/pi05/remote_inference/start_server.sh 2>&1 | tee -a /root/autodl-tmp/pi05/remote_inference/server.log"
```

切换 checkpoint：修改 `server.yaml` 的 `model.repo_or_path`，再按上面的后台命令重启（每次加载约 2.5 分钟）。
停止服务：`tmux kill-session -t pi05_server`（或在该 tmux 会话内 Ctrl+C）。

运行状态：测试结束后 server 已停止；需要时按上面的 tmux 命令重启，日志写到
`/root/autodl-tmp/pi05/remote_inference/server.log`。

就绪日志（本机实测）：

```
Deployment warmed: name=put_tissue instance=... modes=chunk action_rate=30.0 Hz
  horizon=1.667s language=False; waiting for transport readiness
Policy server ready: deployment=put_tissue instance=...; awaiting one client
```

启动耗时约 2.5 分钟（加载 8.8GB 权重 + 2 次 warmup）。本机验证：

```bash
python3 -c "import socket; socket.create_connection(('127.0.0.1',7447),2); print('7447 open')"
# 7447 open
```

> 0.7.0 的 `ModelConfig` **没有** `trust_remote_code` 字段（main 文档里的 YAML 是更新版本的写法），
> 写了会报 `The fields trust_remote_code are not valid for ModelConfig`。本配置已移除。

## 5.3 客户端（你的电脑）

### 安装

```bash
conda create -n lerobot_v07_client python=3.12 -y
conda activate lerobot_v07_client

# 无 GPU / 想避免拉 CUDA 版 torch：
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu

pip install "lerobot[dataset,remote,feetech]==0.7.0"
```

- `dataset`：`lerobot-rollout` 通用模块依赖 `datasets`
- `remote`：eclipse-zenoh + msgpack
- `feetech`：SO-101 舵机串口依赖（pyserial + rustypot）
- 客户端不需要 `[pi]`，也不加载模型权重

### SSH 隧道

在电脑上保持一个终端运行：

```bash
ssh -N -L 7447:127.0.0.1:7447 root@<autodl-主机> -p <SSH端口>
```

本地端口可换成任意空闲端口（本次实机使用 17447）；客户端 `--inference.endpoint` 的端口要与本地端口一致。

验证：

```bash
nc -vz 127.0.0.1 7447        # 或 python -c "import socket; socket.create_connection(('127.0.0.1',7447),2)"
```

### 启动 rollout

把端口、相机设备替换成你电脑上的实际值（相机名字必须是 `front` / `wrist`）：

```bash
lerobot-rollout \
  --inference.type=remote \
  --inference.endpoint=tcp/127.0.0.1:7447 \
  --inference.deployment=put_tissue \
  --inference.mode=chunk \
  --inference.chunk_merge=aligned \
  --inference.semantics=so101-degrees-gripper-percent-v1 \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_so101_follower \
  --robot.use_degrees=true \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}" \
  --fps=30 \
  --task="put the tissue into the bowl" \
  --interactive=true
```

- 连接/准入成功后，在终端输入 `/start` 开始，`/stop` 结束
- 不要传 `--policy.path`、`--policy.type`、`--policy.device` 等本地模型参数
- `--fps=30` 必须与服务器的 `action_fps=30.0` 一致
- 相机名必须是 `front` / `wrist`，与训练数据的 `observation.images.*` 一致
- 标定：0.7.0 读取 `...\calibration\robots\so_follower\<robot.id>.json`；旧目录 `so101_follower` 下的 JSON 复制过去，或用 `--robot.calibration_dir` 指定（必须与采集时标定一致）
- RTC 或往返延迟高时，在客户端加 `--inference.encoding=jpeg --inference.jpeg_quality=85` 降低图像传输量

## 5.4 模式

### Chunk（默认模式）

- 客户端 `--inference.mode=chunk`
- `--inference.chunk_merge=aligned`（默认）会丢弃已执行过的步；若服务端不支持对齐契约，改用 `--inference.chunk_merge=append`
- 已执行 horizon 由 `execution.n_action_steps` 决定（30 Hz）：

| `n_action_steps` | horizon | 实测结果 |
|---:|---:|---|
| 50 | 1.667 s | 稳定（`server.yaml` 模板默认） |
| 40 | 1.333 s | 稳定（2026-12-03 两次会话、0 错误 / 0 starvation） |
| 20 | 0.667 s | starvation（turnaround max 0.625s，refill 0.658s） |

- 若 40 出现 starvation，回 50 并配合客户端 `--inference.refill_seconds=0.8`
- `--inference.refill_seconds=0.5` 默认，网络延迟高时可调大

### RTC（可选，需要重启服务端）

π0.5 支持 guided RTC（推理时启用，无需重新训练）。修改 `server.yaml` 的 `execution` 段并重启服务端：

```yaml
execution:
  supported_modes: [rtc_guided]
  action_fps: 30.0
  rtc:
    enabled: true
    mode: guided
    execution_horizon: 15
    max_guidance_weight: 10.0
```

客户端改用 `--inference.mode=rtc_guided --inference.chunk_merge=append`，并建议加
`--inference.encoding=jpeg --inference.jpeg_quality=85` 降低 RTC 往返延迟。
`trained` 模式要求 checkpoint 用 `--policy.rtc_training_max_delay` 训练过。

#### 实机结果：25k + guided RTC（本次演示）

[![RTC 实机演示](assets/rtc_25k_poster.jpg)](assets/rtc_25k_eh15_gw10_chunk50.mp4)

| 配置 | 值 |
|---|---|
| checkpoint | `checkpoints/025000/pretrained_model` |
| RTC 模式 | `rtc_guided`（推理时启用，无需重新训练） |
| `chunk_size` | 50 |
| `execution_horizon` | 15 |
| `max_guidance_weight` | 10.0 |
| 客户端 | `--inference.mode=rtc_guided` |

视频为 H.264 + AAC（122.8 s），背景音乐为《夏日香气》（轻音乐网）。服务端 worker 约 0.45 s/次（普通 chunk 约 0.35 s），
本次运行未出现 starvation 或 `Invalid RTC delay` 报错。

对应 `server.yaml` 片段即上面 5.4 中的 `execution` 段。

> 使用 guided RTC 时不要再设 `execution.n_action_steps`；RTC 不是 chunk-only。
> 若出现 `ProtocolError: Invalid RTC delay`，开启客户端 JPEG 编码（见 5.3）；20 步 chunk 也会导致 starvation，RTC 场景不要使用过小的执行 horizon。

### MEM

- 远程推理要求 MEM **关闭**；本项目 checkpoints 均未启用 MEM
- 如果以后训练 MEM checkpoint，不能走远程推理（官方支持表明确排除 memory 配置）

## 5.5 安全与限制

1. **π0.5 远程推理在官方支持表中是 "candidate"，没有实机验收记录**——先短时间、低速验证
2. 首次运行保持急停可用，清空工作空间；建议 `--interactive=true`，确认相机画面后再 `/start`
3. 服务器一次只接受一个客户端；旧客户端未释放时会 `AdmissionDeniedError`
4. SSH 隧道断开会导致客户端超时/停止；机器人侧有 `action_starvation_grace_s` 保护
5. 网络延迟会直接影响 replan 频率；先看日志里的 effective refill 和 turnaround

## 5.6 排错

| 现象 | 处理 |
|---|---|
| `Connection refused` / 连不上 7447 | SSH 隧道没起；检查 `ssh -N -L ...` 和 `nc -vz 127.0.0.1 7447` |
| `ImportError: 'datasets' is required` | 客户端安装 `lerobot[dataset,remote,feetech]==0.7.0` |
| `Observation feature names/order differ` | 相机名必须 front/wrist，且数量与 server.yaml 一致 |
| `Policy action interval differs` | 客户端 `--fps` 改成 30 |
| `Semantic convention differs` | 两边都必须是 `so101-degrees-gripper-percent-v1` |
| `AdmissionDeniedError` | 已有客户端占用；等 `idle_timeout_s=10` 或关掉旧客户端 |
| `ProtocolError: Invalid RTC delay` | 开 `--inference.encoding=jpeg --inference.jpeg_quality=85`；或增大 chunk（50） |
| `Active motion buffer exhausted` / starvation | 增大 `n_action_steps`（20 → 40/50）或 `--inference.refill_seconds=0.8` |
| 提示重新标定 / 动作关节偏移 | 复制标定 JSON 到 `robots/so_follower/<id>.json`，或 `--robot.calibration_dir` |
| `aligned` 不被支持 | 改用 `--inference.chunk_merge=append` |
| 服务端启动报 `trust_remote_code` 无效 | 0.7.0 不支持该字段，删除 |
| 启动后一直没 ready | 正常需约 2.5 分钟；看日志是否停在加载权重 |

## 5.7 部署检查清单

- [ ] 服务端已加载目标 checkpoint（就绪日志的 `modes` / `horizon` 正确）
- [ ] 服务端端口 7447 已监听；SSH 本地转发（如 17447）已建立并 `nc` 验证通过
- [ ] 客户端相机名为 `front` / `wrist`，画面正常，`--fps=30`
- [ ] 客户端 `--task`、`--inference.semantics`、`--inference.endpoint` 与服务端一致
- [ ] 客户端标定与采集时一致（`so_follower/<robot.id>.json`），没有提示重新标定
- [ ] 首次运行使用 `--interactive=true`，清空工作空间并保持急停可用
- [ ] RTC 模式已设置 `supported_modes: [rtc_guided]`、`rtc.mode: guided`，并开启 JPEG 编码
- [ ] 测试结束后停止服务端（`tmux kill-session -t pi05_server`），释放 GPU
