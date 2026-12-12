#!/usr/bin/env bash
# Run the project's workflows in the container made by setup_vm_container.sh. Run on the VM:
#     bash scripts/vm.sh smoke      # random actions, records logs/random_agent/.../clip_0000.mp4
#     bash scripts/vm.sh train      # trains in the background; follow with: bash scripts/vm.sh log
#     bash scripts/vm.sh log        # last training stats
#     bash scripts/vm.sh video      # records the latest checkpoint: logs/rsl_rl/ur7e_pick_place/<run>/videos/play/
#     bash scripts/vm.sh check      # physics stability check (exploding joints, NaN)
# Extra arguments go to Isaac Lab, e.g.  bash scripts/vm.sh train --max_iterations 500
set -euo pipefail

NAME="${NAME:-isaaclab}"
P=/projects/ur7e-pick-place
cmd="${1:-}"
shift || true
args="$*"
run() { docker exec -w /workspace/isaaclab "${NAME}" bash -lc "$1"; }

case "${cmd}" in
smoke)
    run "/opt/isaaclab-venv/bin/isaaclab random_agent --task UR7e-PickPlace --num_envs 4 --video --video_length 240 --max_steps 260 ${args}"
    ;;
train)
    docker exec -d -w /workspace/isaaclab "${NAME}" bash -lc \
        "/opt/isaaclab-venv/bin/isaaclab train --task UR7e-PickPlace --rl_library rsl_rl --num_envs ${NUM_ENVS:-4096} --viz none ${args} \
         > ${P}/train.log 2>&1; echo \"TRAIN EXIT \$?\" >> ${P}/train.log"
    echo "Training started in the background. Follow it with: bash scripts/vm.sh log"
    ;;
log)
    sed 's/\x1b\[[0-9;]*m//g' "$(dirname "$0")/../train.log" |
        grep -E "Learning iteration|Mean reward|Mean episode length|Episode_Reward/(reach|lift|carry|carry_fine|placed)|ETA|TRAIN EXIT" |
        tail -10
    ;;
video)
    run "/opt/isaaclab-venv/bin/isaaclab play --task UR7e-PickPlace --rl_library rsl_rl --checkpoint ${CHECKPOINT:-latest} \
         --num_envs ${NUM_ENVS:-16} --video --video_length ${VIDEO_LENGTH:-480} ${args}"
    ;;
check)
    run "/opt/isaaclab-venv/bin/isaaclab -p ${P}/scripts/check_stability.py --viz none"
    ;;
*)
    sed -n '2,9p' "$0"
    exit 1
    ;;
esac
