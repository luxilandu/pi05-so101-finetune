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

### Server (GPU)

```bash
# edit remote_inference/server.yaml -> model.repo_or_path
LEROBOT_PY=/path/to/env/bin/python bash remote_inference/start_server.sh
```

The server listens on `127.0.0.1:7447` and prints
`Policy server ready: deployment=put_tissue ...; awaiting one client`.

### Client (robot computer)

Keep an SSH local port forward open:

```bash
ssh -N -L 17447:127.0.0.1:7447 root@<gpu-host> -p <ssh-port>
```

Then run the Windows template (edit COM port, camera indices, endpoint):

```bat
scripts\rollout_remote_windows.cmd
```

Important:

- Camera keys must be exactly `front` and `wrist`
- `--fps=30` must match the server's `action_fps`
- `--task` must match the training task text
- Do **not** pass `--policy.path` / `--policy.type` on the client
- Keep the SSH tunnel open; the server is single-client

### Chunk vs RTC

- **Chunk** (default in `server.yaml`): `supported_modes: [chunk]`, `n_action_steps=50`
  (horizon 1.667 s). 40 steps (1.333 s) also ran stably; 20 steps starved on a
  ~0.6 s round trip.
- **Guided RTC** (inference-time, no retraining): set `supported_modes: [rtc_guided]`
  and the `rtc` block in `server.yaml`, remove `n_action_steps` (RTC is not
  chunk-only), and run the client with `--inference.mode=rtc_guided` (no
  `chunk_merge=aligned`). Measured server worker ~0.45 s vs ~0.35 s for plain chunk.
  The demo above was recorded with the 25k checkpoint using `execution_horizon=15` and
  `max_guidance_weight=10.0`.
- **Trained RTC** requires training with `--policy.rtc_training_max_delay > 0`; the
  checkpoints in this project were not trained that way.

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
