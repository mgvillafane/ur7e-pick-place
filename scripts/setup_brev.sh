#!/usr/bin/env bash
# Install this project into the Isaac Lab environment of the NVIDIA Brev "Isaac Launchable".
# Run it inside the VS Code terminal of the launchable, in the *kit* container (Isaac Sim + PhysX):
#     cd /workspace/isaaclab && docker compose down && ./setup.sh kit     # (once, if you are in kitless)
#     bash /workspace/ur7e-pick-place/scripts/setup_brev.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-/workspace/isaaclab}"

echo ">> Installing ur7e_pick_place (editable) into the Isaac Lab environment at ${ISAACLAB_DIR}"
cd "${ISAACLAB_DIR}"
uv pip install --no-deps -e "${REPO_DIR}"

echo ">> Checking that Isaac Lab sees the task"
if uv run isaaclab list_envs 2>/dev/null | grep -q "UR7e-PickPlace"; then
    echo "OK: task 'UR7e-PickPlace' is registered."
else
    echo "WARNING: 'UR7e-PickPlace' not found in 'uv run isaaclab list_envs'."
    echo "         See 'Troubleshooting' in README.md."
    exit 1
fi
