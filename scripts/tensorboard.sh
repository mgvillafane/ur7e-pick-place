#!/usr/bin/env bash
# Training curves (rewards per stage, success = Episode_Reward/placed). Open port 6006.
set -euo pipefail
cd "${ISAACLAB_DIR:-/workspace/isaaclab}"
uv run tensorboard --logdir logs/rsl_rl/ur7e_pick_place --bind_all --port 6006
