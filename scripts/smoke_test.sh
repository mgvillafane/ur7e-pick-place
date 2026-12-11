#!/usr/bin/env bash
# Step 1 after setup: spawn a few environments with random actions and stream them to /viewer/.
# Confirms the robot, gripper, table and cube load and that every name in the config matches the USD.
set -euo pipefail
cd "${ISAACLAB_DIR:-/workspace/isaaclab}"
uv run isaaclab random_agent --task UR7e-PickPlace --num_envs "${NUM_ENVS:-4}" --livestream 2 --viz kit "$@"
