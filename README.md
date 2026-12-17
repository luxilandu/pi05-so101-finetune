![π0.5 + LeRobot 0.7 · SO-101 banner](docs/assets/banner.png)

<p align="center">
  <img alt="LeRobot 0.7.0" src="docs/assets/badges/lerobot.svg">
  <img alt="Python 3.12" src="docs/assets/badges/python.svg">
  <img alt="PyTorch 2.7.1 + cu126" src="docs/assets/badges/pytorch.svg">
  <img alt="Robot: SO-101" src="docs/assets/badges/robot.svg">
  <img alt="GPU: RTX 3090 24GB" src="docs/assets/badges/gpu.svg">
  <img alt="Task: put the tissue into the bowl" src="docs/assets/badges/task.svg">
</p>

<p align="center">
  <b>Fine-tuning and remote deployment of π0.5 (pi05) on a 6-DoF SO-101 arm</b><br>
  <sub>50 demonstrations · 30k steps · Zenoh remote inference over SSH · guided RTC</sub>
</p>

Fine-tuning and remote deployment of **π0.5 (pi05)** on a 6-DoF SO-101 arm, using
[LeRobot 0.7.0](https://github.com/huggingface/lerobot). The robot runs on a local
computer; the policy runs on a GPU server through LeRobot's remote inference
(Zenoh over an SSH tunnel).

This repository contains the **workflow, configs, scripts and a short real-robot
demo** — not the dataset or model weights (see [What is not included](#what-is-not-included)).

## Demo

[![Task stages: approach, grasp, lift, place in bowl](docs/assets/task_stages.jpg)](docs/assets/rtc_25k_eh15_gw10_chunk50.mp4)

<p align="center">
  <sub>Real-robot run with the 25,000-step checkpoint and guided RTC — click the image to watch the full video (122.8 s, with light background music).</sub>
</p>

<p align="center">
  <img src="docs/assets/task_preview.gif" alt="Animated preview: approach, grasp, lift, place in bowl" width="300">
</p>

| Setting | Value |
|---|---|
| Checkpoint | `checkpoints/025000/pretrained_model` |
| RTC mode | `rtc_guided` (inference-time, no retraining) |
| `chunk_size` | 50 |
| `execution_horizon` | 15 |
| `max_guidance_weight` | 10.0 |
| Client | `--inference.mode=rtc_guided` |

The server worker took ~0.45 s per inference (vs ~0.35 s for plain chunking). The run
completed without starvation or `Invalid RTC delay` errors. Background music: 夏日香气 (轻音乐网).

## Verified setup

| Item | Value |
|---|---|
| Robot | SO-101 follower, 6 actuators (5 joints + gripper) |
| Cameras | `observation.images.front` and `observation.images.wrist`, 640×480 @ 30 fps |
| Demonstrations | 50 episodes, 21,716 frames, LeRobot v3.0 dataset |
| Task text | `put the tissue into the bowl` |
| Base model | `lerobot/pi05_base` (14.5 GB, F32) |
| Fine-tune | 30,000 steps, batch 4, VLM frozen (`train_expert_only`), bf16, gradient checkpointing |
| Training time | ~12.4 h on a single RTX 3090 24 GB (≈1.48 s/step) |
| Final loss | 0.022 (flow-matching) |
| Remote inference | lerobot 0.7.0 + `eclipse-zenoh` / `msgpack`, chunk and guided RTC tested |
| GPU memory (serving) | ~9.7 GB |

## Repository layout

```text
.
├── README.md
├── docs/                    # workflow write-up: environment, training, troubleshooting, remote inference, Q&A
│   └── assets/              # banner, task images, RTC demo video, loss curve
├── remote_inference/
│   ├── server.yaml          # policy-server config template (checkpoint, features, chunk/RTC)
│   ├── serve_pi05.py        # launcher; handles pi05's internal empty camera
│   └── start_server.sh      # parameterised server launcher
└── scripts/
    ├── train_pi05_30k.sh    # training command for the 50-episode dataset
    └── rollout_remote_windows.cmd  # Windows robot-client template
```

See [`docs/README.md`](docs/README.md) for the detailed documentation index.

## Environment

Python 3.12 environment with:

```bash
pip install "lerobot[pi,dataset,training]==0.7.0" \
  "torch==2.7.1" "torchvision==0.22.1" "torchcodec==0.5"
# remote inference deps
pip install "eclipse-zenoh>=1.9.0,<1.11.0" "msgpack>=1.1.0,<2.0.0"
```

The pi05 processor uses the gated `google/paligemma-3b-pt-224` tokenizer: accept the
Gemma license on Hugging Face and log in (`huggingface_hub.login`) before training.
See [`docs/01-environment.md`](docs/01-environment.md) for the full setup and the
24 GB-specific pins.

## Data collection

The 50 expert demonstrations were collected by teleoperating an SO-101 leader arm with
`lerobot-record` (direct joint-space mapping, 30 fps, 640×480 `front`/`wrist` cameras,
LeRobot v3.0). See [`docs/03-data-collection.md`](docs/03-data-collection.md) for the full
guide: ports, cameras, calibration paths, the recording command, episode controls and
post-recording dataset checks.

## Training

```bash
conda activate lerobot_pi05_v07
DATASET_ROOT=/path/to/put_tissue_into_bowl \
OUTPUT_DIR=/path/to/outputs/pi05_tissue \
STEPS=30000 BATCH_SIZE=4 \
TRACKIO_ENABLE=true TRACKIO_PROJECT=pi05_tissue TRACKIO_RUN_NAME=pi05_tissue_run \
bash scripts/train_pi05_30k.sh
```

Key choices for a 24 GB GPU:

- `--policy.train_expert_only=true` — freeze the ~3.4 B VLM, train the action expert
- `--policy.gradient_checkpointing=true`
- `--policy.dtype=bfloat16`
- `--policy.empty_cameras=1` — the checkpoint expects 3 camera slots; the dataset has 2

The checkpoint is saved under `OUTPUT_DIR/checkpoints/`; use
`checkpoints/last/pretrained_model` for serving. Each checkpoint is ~11 GB.

## Training loss

Loss every 50 steps on the 30k-step run (raw plus a 1k-step moving average):

![Fine-tuning loss](docs/assets/loss_30k.png)

## Remote inference

The robot computer does **not** load the 14.5 GB model. It captures observations, sends
them over Zenoh to a GPU server, receives an action chunk, and executes it on the SO-101.
Zenoh traffic is tunnelled through SSH; the policy server listens only on
`127.0.0.1:7447` and is never exposed publicly.

```text
GPU server (AutoDL, RTX 3090 24 GB)                   Robot computer (Windows / Linux)
┌───────────────────────────────────────┐             ┌──────────────────────────────────────┐
│ lerobot-policy-server                 │  SSH tunnel │ lerobot-rollout                      │
│ checkpoint → 50-step action chunk     │◀───────────▶│ SO-101 follower + front/wrist cameras│
│ Zenoh tcp/127.0.0.1:7447              │ 17447→7447  │ Zenoh tcp/127.0.0.1:17447            │
│ ~9.7 GB GPU memory · one client       │             │ no model weights · /start, /stop     │
└───────────────────────────────────────┘             └──────────────────────────────────────┘
```

| | Server (GPU) | Client (robot computer) |
|---|---|---|
| Software | `lerobot[pi,dataset,training]==0.7.0` + `eclipse-zenoh` + `msgpack` | `lerobot[dataset,remote,feetech]==0.7.0` (CPU-only torch is enough) |
| Hardware | NVIDIA GPU (tested: RTX 3090 24 GB) | SO-101 follower + 2 USB cameras |
| Model weights | Loaded and warmed up | Not loaded |
| Command | `lerobot-policy-server` via `serve_pi05.py` | `lerobot-rollout --inference.type=remote` |

### 1. Server (GPU)

Edit [`remote_inference/server.yaml`](remote_inference/server.yaml):

- `deployment: put_tissue`
- `model.repo_or_path`: path to the checkpoint's `pretrained_model/` directory
  (the template contains a placeholder; the 25k RTC demo uses
  `checkpoints/025000/pretrained_model`)
- `execution.supported_modes: [chunk]`, `action_fps: 30.0`, `n_action_steps: 50` (or 40)
- `zenoh.listen_endpoints: [tcp/127.0.0.1:7447]`
- `semantics: so101-degrees-gripper-percent-v1`

Start the server (model load + 2 warm-up calls take about 2.5 minutes):

```bash
LEROBOT_PY=/path/to/env/bin/python \
  bash remote_inference/start_server.sh 2>&1 | tee -a remote_inference/server.log
```

Run it in the background with tmux:

```bash
tmux kill-session -t pi05_server 2>/dev/null || true
tmux new-session -d -s pi05_server \
  "LEROBOT_PY=/path/to/env/bin/python bash remote_inference/start_server.sh 2>&1 | tee -a remote_inference/server.log"
```

Expected ready log:

```text
Deployment warmed: name=put_tissue instance=... modes=chunk action_rate=30.0 Hz
  horizon=1.667s language=False; waiting for transport readiness
Policy server ready: deployment=put_tissue instance=...; awaiting one client
```

Notes:

- [`remote_inference/serve_pi05.py`](remote_inference/serve_pi05.py) is a thin wrapper around
  the stock server. The policy was trained with `--policy.empty_cameras=1`, so its config
  contains a synthetic `observation.images.empty_camera_0`; the wrapper hides that entry only
  during the startup feature check. The policy still pads the masked third camera internally
  at inference, exactly as during training.
- The server is **single-client**: after the client disconnects, the slot is released after
  `idle_timeout_s=10`. Switching checkpoints requires restarting the server (~2.5 min);
  stop it with `tmux kill-session -t pi05_server`.
- Check the port: `python3 -c "import socket; socket.create_connection(('127.0.0.1',7447),2); print('7447 open')"`.
- `ModelConfig` in LeRobot 0.7.0 has no `trust_remote_code` field (remove it if present).

### 2. Client (robot computer)

Install (Python 3.12):

```bash
# optional: avoid pulling CUDA torch on a laptop without an NVIDIA GPU
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install "lerobot[dataset,remote,feetech]==0.7.0"
```

- `dataset`: required by `lerobot-rollout` common modules
- `remote`: eclipse-zenoh + msgpack
- `feetech`: SO-101 servo serial driver

Keep the SSH tunnel open in a separate terminal (local port can be any free port; this
project used 17447):

```bash
ssh -N -L 17447:127.0.0.1:7447 root@<gpu-host> -p <ssh-port>
```

Verify the forward: `nc -vz 127.0.0.1 17447` (or the Python socket check above with 17447).

Run rollout (replace the COM port, camera indices and calibration as needed):

```bash
lerobot-rollout \
  --inference.type=remote \
  --inference.endpoint=tcp/127.0.0.1:17447 \
  --inference.deployment=put_tissue \
  --inference.mode=chunk \
  --inference.chunk_merge=aligned \
  --inference.semantics=so101-degrees-gripper-percent-v1 \
  --robot.type=so101_follower \
  --robot.port=COM4 \
  --robot.id=my_so101_follower \
  --robot.use_degrees=true \
  --robot.cameras="{ front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}" \
  --fps=30 \
  --task="put the tissue into the bowl" \
  --interactive=true
```

The Windows template is [`scripts/rollout_remote_windows.cmd`](scripts/rollout_remote_windows.cmd).
After the connection is admitted, type `/start` to begin and `/stop` to stop.

Checklist:

- Camera keys must be exactly `front` and `wrist` (640×480 @ 30 fps).
- `--fps=30` must equal the server's `action_fps: 30.0`.
- `--task` must match the training task text exactly.
- `--inference.semantics` must equal the server's `semantics`.
- Do **not** pass `--policy.path` / `--policy.type` / `--policy.device` on the remote client.
- Calibration must match the data-collection calibration (and the robot id). LeRobot 0.7.0
  reads `...\calibration\robots\so_follower\<id>.json`; files under the older
  `so101_follower` directory must be copied or passed with `--robot.calibration_dir`.
- Keep the SSH tunnel open; the server accepts one client at a time.

### 3. Wire contract

| Field | Shape | Notes |
|---|---|---|
| `observation.state` | (6,) float32 | degrees + gripper %, order: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` |
| `observation.images.front` | (480, 640, 3) uint8 | RGB, 30 fps |
| `observation.images.wrist` | (480, 640, 3) uint8 | RGB, 30 fps |
| `action` | (6,) float32 | absolute joint targets, same order and units as state |

- `semantics: so101-degrees-gripper-percent-v1` declares the joint order and units.
- The dataset and wire format stay at 480×640; the server resizes/pads to 224×224 and pads
  the third camera slot internally, matching training.

### 4. Chunk vs guided RTC

**Chunk** (default in `server.yaml`): `supported_modes: [chunk]`, `n_action_steps=50`.

| `n_action_steps` | Horizon @ 30 Hz | Observed |
|---:|---:|---|
| 50 | 1.667 s | stable |
| 40 | 1.333 s | stable (two sessions, 0 errors / 0 starvation) |
| 20 | 0.667 s | starved (`Active motion buffer exhausted`) |

If 40 steps ever starves, go back to 50 and/or raise the client
`--inference.refill_seconds` from 0.5 to 0.8. If the server does not support the aligned
chunk contract, use `--inference.chunk_merge=append`.

**Guided RTC** (inference-time, no retraining): set `supported_modes: [rtc_guided]` and the
`rtc` block in `server.yaml` (remove `n_action_steps` — RTC is not chunk-only), and run the
client with `--inference.mode=rtc_guided` and `--inference.chunk_merge=append`:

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

The demo at the top was recorded with the 25k checkpoint in this mode
(`execution_horizon=15`, `max_guidance_weight=10.0`, `chunk_size=50`, 122.8 s, no
starvation or `Invalid RTC delay` errors). The server worker took ~0.45 s per inference vs
~0.35 s for plain chunking.

- **RTC latency tip:** if the round trip is too slow, enable JPEG image encoding on the
  client with `--inference.encoding=jpeg --inference.jpeg_quality=85`. Without it, the
  measured turnaround was ~2.0 s (delay 62 > chunk 50), which triggers
  `ProtocolError: Invalid RTC delay`.
- **Trained RTC** requires training with `--policy.rtc_training_max_delay > 0`; the
  checkpoints here were not trained that way, so only guided RTC is available.
- **MEM** checkpoints cannot be served remotely; all checkpoints here have MEM disabled.

### 5. Safety and troubleshooting

- π0.5 remote inference is a **candidate** in LeRobot's support table (no hardware acceptance
  upstream) — validate on your robot first, clear the workspace, keep the e-stop ready, and
  use `--interactive=true` to check the camera view before `/start`.
- SSH tunnel drops or high latency can cause timeouts / action starvation; the client has an
  `action_starvation_grace_s` guard.
- Common errors:

| Symptom | Fix |
|---|---|
| `Connection refused` / cannot reach port | Start the SSH tunnel and check `nc -vz 127.0.0.1 <local-port>` |
| `ImportError: 'datasets' is required` | `pip install "lerobot[dataset,remote,feetech]==0.7.0"` |
| `AdmissionDeniedError` | Another client is connected; wait `idle_timeout_s=10` or close it |
| `Observation feature names/order differ` | Camera keys must be `front` / `wrist` and match `server.yaml` |
| `Policy action interval differs` | Client `--fps=30`, matching `action_fps: 30.0` |
| `Semantic convention differs` | Both sides must use `so101-degrees-gripper-percent-v1` |
| `Invalid RTC delay` | Enable `--inference.encoding=jpeg --inference.jpeg_quality=85` |
| Action starvation | Increase `n_action_steps` (40 → 50) or `--inference.refill_seconds` |
| Prompted to recalibrate / shifted joints | Copy calibration JSON to `robots/so_follower/<id>.json` or set `--robot.calibration_dir` |

Full details, architecture notes and the server/client walkthrough:
[`docs/05-remote-inference.md`](docs/05-remote-inference.md).

## Evaluation notes

- The final checkpoint is the 30k-step model; 15k/20k/25k are also available.
- Real-robot success rate is the gold standard: fixed initial conditions, 20–50
  trials per checkpoint, record success/time/interventions.
- Offline metrics (held-out flow loss, per-joint action MAE) are useful for
  shortlisting checkpoints but correlate imperfectly with task success.
- The 50-episode dataset used here was fully used for training; a true held-out
  split requires new episodes or `--dataset.eval_split` before training.

## Known limitations

- π0.5 remote inference is a **candidate** in LeRobot's support table (no hardware
  acceptance upstream); validate on your robot.
- π0.5 checkpoints with visual/proprioceptive memory (MEM) are excluded from remote
  serving. The checkpoints here have MEM disabled.
- Calibration must match the data-collection calibration; otherwise the absolute
  joint targets are shifted. Reuse the same calibration JSON / robot id.
- The calibration directory name differs between LeRobot versions
  (`so101_follower` vs `so_follower`); copy the JSON to the expected path.

## What is not included

- `datasets/` — demonstration episodes and their camera videos (record them with `lerobot-record`; see [`docs/03-data-collection.md`](docs/03-data-collection.md))
- `outputs/` — fine-tuned checkpoints (~11 GB each)
- `remote_inference/server.log` — runtime logs
- Any Hugging Face access token

The base model can be downloaded with:

```bash
hf download lerobot/pi05_base
```

## Documentation

| File | Contents |
|---|---|
| [docs/01-environment.md](docs/01-environment.md) | Environment, version pins, mirrors, tokenizer |
| [docs/02-training.md](docs/02-training.md) | Dataset, 30k training, Trackio, checkpoints, loss |
| [docs/03-data-collection.md](docs/03-data-collection.md) | Data collection: SO-101 teleoperation, calibration, `lerobot-record`, dataset checks |
| [docs/04-troubleshooting.md](docs/04-troubleshooting.md) | System disk, gated tokenizer, torchcodec, OOM, Trackio |
| [docs/05-remote-inference.md](docs/05-remote-inference.md) | Remote policy server + robot client, SSH tunnel |
| [docs/07-qa.md](docs/07-qa.md) | Conversation Q&A summary (Chinese) |
