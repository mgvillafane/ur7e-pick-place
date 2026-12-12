#!/usr/bin/env bash
# Set up Isaac Sim + Isaac Lab on a plain GPU VM (e.g. a Brev L40S instance) with NVIDIA's official
# container, and install this project into it. This is the setup the project was tested on.
#
# Run on the VM (not in a container), from anywhere, with the project at ~/projects/ur7e-pick-place:
#     bash ~/projects/ur7e-pick-place/scripts/setup_vm_container.sh
# Needs: NVIDIA driver, Docker with the NVIDIA Container Toolkit, sudo, ~60 GB of disk.
# Running it again is safe: steps that are already done are skipped.
#
# By running this you accept the NVIDIA Isaac Sim license (ACCEPT_EULA=Y). Usage data is not
# shared (PRIVACY_CONSENT=N).
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/isaac-lab:3.0.0}"
NAME="${NAME:-isaaclab}"
PROJECTS="${PROJECTS:-$HOME/projects}"
C_UID=1000 # user the image runs as

echo ">> 1/6 Let the container user write to ${PROJECTS} (logs, checkpoints, videos)"
sudo apt-get install -y -qq acl >/dev/null
sudo setfacl -R -m "u:${C_UID}:rwX,u:$(id -u):rwX" "${PROJECTS}"
sudo setfacl -R -d -m "u:${C_UID}:rwX,u:$(id -u):rwX" "${PROJECTS}"

echo ">> 2/6 Start the container '${NAME}' (pulls ~34 GB the first time)"
if ! docker ps -a --format '{{.Names}}' | grep -qx "${NAME}"; then
    docker run -d --name "${NAME}" --restart unless-stopped --gpus all --network host \
        -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e OPENBLAS_NUM_THREADS=1 \
        -v "${PROJECTS}:/projects" --entrypoint bash "${IMAGE}" -c "sleep infinity"
else
    docker start "${NAME}" >/dev/null
fi

echo ">> 3/6 Container fixes (the same ones NVIDIA's Brev launchable applies, plus one)"
docker exec -u root "${NAME}" bash -c "
set -e
# Kit must be able to write its cache, data and log folders, or it crashes at startup
install -d -o ${C_UID} -g ${C_UID} /isaac-sim/kit/cache /isaac-sim/kit/data /isaac-sim/kit/logs /root/.cache /root/.nv/ComputeCache
chown -R ${C_UID}:${C_UID} /isaac-sim/kit/logs /root/.nv
sed -i -e 's|^PORTABLE_ROOT=\"\$SCRIPT_DIR/portable_root\"\$|PORTABLE_ROOT=\"\$SCRIPT_DIR/kit\"|' \
       -e 's|emptyStageOnStart=1|emptyStageOnStart=0|' /isaac-sim/warmup.sh
# OpenBLAS worker threads can crash Kit when it forks at startup (intermittent). One thread avoids it.
echo 'export OPENBLAS_NUM_THREADS=1' > /etc/profile.d/openblas.sh
"

echo ">> 4/6 Compile shaders once (a few minutes the first time)"
if [ ! -e "${PROJECTS}/.isaac_warmup_done" ]; then
    docker exec -w /isaac-sim "${NAME}" bash -lc "/isaac-sim/warmup.sh > /tmp/warmup.log 2>&1"
    touch "${PROJECTS}/.isaac_warmup_done"
fi

echo ">> 5/6 Install this project and MoviePy (needed for --video)"
docker exec -w /workspace/isaaclab "${NAME}" bash -lc '
uv pip install -q --no-deps -e /projects/ur7e-pick-place
uv pip install -q "moviepy>=1.0.3,<2.0.0.dev0" imageio-ffmpeg
# Isaac Lab writes logs/ under /workspace/isaaclab: keep them in the project folder instead
mkdir -p /projects/ur7e-pick-place/logs
if [ -d logs ] && [ ! -L logs ]; then mv logs logs.orig; fi
ln -sfn /projects/ur7e-pick-place/logs logs
'

echo ">> 6/6 Check that Isaac Lab sees the task"
envs="$(docker exec -w /workspace/isaaclab "${NAME}" bash -lc "/opt/isaaclab-venv/bin/isaaclab list_envs 2>&1")"
if grep -q "UR7e-PickPlace" <<<"${envs}"; then
    echo "OK: 'UR7e-PickPlace' is registered. Next: bash scripts/vm.sh smoke"
else
    echo "WARNING: 'UR7e-PickPlace' was not found by 'isaaclab list_envs'." >&2
    exit 1
fi
