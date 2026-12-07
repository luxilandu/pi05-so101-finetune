#!/usr/bin/env bash
# Start the pi0.5 remote policy server (intended to run inside tmux).
#
# Usage:
#   LEROBOT_PY=/path/to/env/bin/python bash start_server.sh
#
# Optional environment variables:
#   SERVER_YAML   path to server.yaml (default: next to this script)
#   HF_ENDPOINT   default https://hf-mirror.com (set to https://huggingface.co if desired)
#   HF_HUB_CACHE  Hugging Face cache directory
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${LEROBOT_PY:=python}"
: "${SERVER_YAML:=$HERE/server.yaml}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

exec "$LEROBOT_PY" "$HERE/serve_pi05.py" --config_path="$SERVER_YAML"
