#!/usr/bin/env bash
# Watch the trained policy in the full Isaac Sim viewer: open <your launchable URL>/viewer/
# after "Simulation App Startup Complete" appears. Uses the latest checkpoint by default.
set -euo pipefail
cd "${ISAACLAB_DIR:-/workspace/isaaclab}"
uv run isaaclab play --rl_library rsl_rl --task UR7e-PickPlace --checkpoint "${CHECKPOINT:-latest}" --livestream 2 --viz kit "$@"
