#!/usr/bin/env bash
# Train the policy headless (fastest). Checkpoints go to logs/rsl_rl/ur7e_pick_place/<date>/.
# Extra arguments are passed through, e.g.:  bash scripts/train.sh --max_iterations 500
set -euo pipefail
cd "${ISAACLAB_DIR:-/workspace/isaaclab}"
uv run isaaclab train --rl_library rsl_rl --task UR7e-PickPlace --num_envs "${NUM_ENVS:-4096}" --viz none "$@"
