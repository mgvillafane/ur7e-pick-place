# UR7e pick-and-place with reinforcement learning (Isaac Lab 3.0)

A Universal Robots **UR7e** arm with a **Robotiq 2F-85** gripper learns, by trial and error, to pick
a cube from a pick zone and place it on a target in a place zone. The project uses **Isaac Lab 3.0**
and **Isaac Sim 6.2** with **PPO** (RSL-RL), and runs on an NVIDIA cloud GPU (tested on an NVIDIA Brev
L40S instance with NVIDIA's official Isaac Lab container).

> **Status: a full pick-and-place cycle.** The trained policy grasps the cube, places it on the
> target and lets go; then the cell controller ([`scripts/run_cell.py`](scripts/run_cell.py)) ends the
> policy's part and runs a scripted retreat back to the ready pose, like a real robot cell. Over 64
> robots x 30 s: 320 cycles, 0 failures, the cube stayed on the target in 320/320 retreats, ~1.5 s to
> place, ~5.3 s per full cycle, arm joints capped at 1 rad/s.
> **Video: [policy + scripted retreat](media/cell_policy_plus_scripted_retreat.mp4).** Earlier videos:
> [untrained](media/random_agent.mp4), [run 1](media/trained_v1_closeup.mp4) (pokes the cube sideways),
> [run 2](media/run2_final_closeup.mp4) (picks and carries, hovers), [run 3](media/run3_final_closeup.mp4)
> (picks and places, full speed), [speed-capped policy alone](media/run4_speedcap_closeup.mp4) (folds the
> arm away after letting go).

---

## The task

```
              y
              ^     PLACE ZONE (green)  x 0.40–0.60 m, y +0.10…+0.30 m   ← new target every episode
              |     ─────────── table top, z = 0 ───────────
  UR7e base  o┼───► x
              |     PICK ZONE (orange)  x 0.40–0.60 m, y −0.30…−0.10 m   ← cube spawns here
```

| | |
|---|---|
| Robot | UR7e (6 joints) + Robotiq 2F-85, mounted on a 0.75 m pedestal at table height |
| Object | 5 cm cube, 100 g, friction randomized 0.7–1.2 |
| Episode | 8 s = 240 policy steps (policy 30 Hz, physics 120 Hz) |
| Parallel environments | 4096 for training, 16 for play |
| Physics | PhysX (Isaac Sim) |

### What the policy sees: 35 numbers (all in the robot base frame)

| Term | Size | Meaning |
|---|---|---|
| `arm_joint_pos` | 6 | joint angles relative to the ready pose |
| `arm_joint_vel` | 6 | joint speeds |
| `gripper_pos` | 1 | how closed the gripper is |
| `tcp_pos` | 3 | tool centre point (between the fingertips) |
| `cube_pos` | 3 | cube position |
| `target_pos` | 3 | where the cube must go |
| `tcp_to_cube` | 3 | vector gripper → cube |
| `cube_to_target` | 3 | vector cube → target |
| `actions` | 7 | the previous action |

### What the policy does: 7 numbers per step

* 6 **arm joint deltas** (×0.1 rad), added to the current joint targets
* 1 **gripper command**: ≥ 0 opens, < 0 closes

### How it is rewarded: stages that build on each other

| Stage | Term | Weight | Paid when |
|---|---|---|---|
| 1. Reach | `reach` | 1 | gripper close to the cube (`1 − tanh(d / 0.1)`) |
| 2. Lift | `lift` | 15 | cube ≥ 4 cm above its resting height |
| 3. Carry | `carry` | 16 | cube near its carry goal, wide tolerance (`std` 0.3 m) |
| 4. Place precisely | `carry_fine` | 5 | same, tight tolerance (`std` 5 cm) |
| 5. Let go | `placed` | 25 | cube on the target (< 3 cm), on the table, still, **gripper open** |
| Smoothness | `action_rate`, `joint_vel` | −0.001, −0.0001 | jerky motion |

The **carry goal** hovers 10 cm above the target while the cube is still far away and slides down
onto the table as the cube comes within 5 cm. Carrying and lowering become one smooth motion. Each
stage pays more than the one before, and resting on the target after letting go
(25 + 16 + 5 = 46/step) beats hovering with the cube (≤ 15 + 16 + 5 = 36). So the policy always has a
reason to finish the job. `tests/test_static.py` checks that ordering.

**Success metric:** `Episode_Reward/placed` in TensorBoard (1.0 per step while placed).

Episodes end on time-out (8 s) or if the cube leaves the table area.

### Why the UR5e model?

Isaac Sim 6.2 / Isaac Lab 3.0 don't ship a UR7e. Universal Robots' own description
([Universal_Robots_ROS2_Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description),
`config/ur7e/`) gives the UR7e **exactly the UR5e kinematics** and reuses the UR5e meshes. So
we load NVIDIA's `ur5e.usd` with the **UR7e joint limits** (150 Nm base/shoulder/elbow, 28 Nm wrists,
180°/s). To use your own UR7e USD later, set `UR7E_USD_PATH=/path/to/ur7e.usd`.

---

## Project layout

```
ur7e-pick-place/
├── pyproject.toml                    # registers the tasks with Isaac Lab (entry point "isaaclab.tasks")
├── scripts/
│   ├── setup_vm_container.sh         # plain GPU VM: start NVIDIA's container, apply fixes, install (tested)
│   ├── vm.sh                         # plain GPU VM: smoke | train | log | video | check
│   ├── check_reset_pose.py           # where the gripper, cube and target are at reset
│   ├── check_stability.py            # physics check: exploding joints, NaN observations
│   ├── inspect_robot_usd.py          # list a robot USD's articulation roots, joints and links
│   ├── setup_brev.sh                 # Isaac Launchable: install into its Isaac Lab environment
│   ├── smoke_test.sh                 # random actions, streamed to the viewer (first thing to run)
│   ├── train.sh                      # headless training
│   ├── play.sh                       # watch the trained policy in Isaac Sim
│   └── tensorboard.sh                # training curves
├── src/ur7e_pick_place/
│   ├── assets/ur7e.py                # UR7e + Robotiq 2F-85 articulation (joint/body names, limits, gains)
│   └── tasks/pick_place/
│       ├── __init__.py               # gym id "UR7e-PickPlace"
│       ├── pick_place_env_cfg.py     # scene, observations, actions, rewards, resets, terminations
│       ├── mdp/                      # task-specific observation / reward / termination functions
│       └── agents/rsl_rl_ppo_cfg.py  # PPO hyper-parameters
├── docs/explainer.html               # visual explainer of the task (open in a browser)
├── media/                            # Isaac Sim renders: untrained robots, first trained policy
└── tests/test_static.py              # checks that run without a GPU
```

---

## Run it on a plain GPU VM (tested)

This is how the project was run: a Brev **L40S** instance (Ubuntu 22.04, NVIDIA driver, Docker with
the NVIDIA Container Toolkit) and NVIDIA's `nvcr.io/nvidia/isaac-lab:3.0.0` image. On the VM:

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/<your-user>/ur7e-pick-place.git && cd ur7e-pick-place
bash scripts/setup_vm_container.sh   # once: container, fixes, shader warm-up, install (~15 min + image pull)
bash scripts/vm.sh smoke             # random actions -> logs/random_agent/UR7e-PickPlace/videos/play/clip_0000.mp4
bash scripts/vm.sh train             # 4096 envs, 3000 iterations, ~1 h on an L40S, in the background
bash scripts/vm.sh log               # training progress
bash scripts/vm.sh video             # latest checkpoint -> logs/rsl_rl/ur7e_pick_place/<run>/videos/play/
```

Logs, checkpoints and videos land in the project's `logs/` folder (git-ignored), so you can open them
from VS Code connected to the VM. **Stop the instance in the Brev console when you're done.**

`setup_vm_container.sh` applies three fixes the bare image needs:

* Kit's cache, data and log folders must be writable by the container user, or Isaac Sim crashes
  at startup (NVIDIA's launchable does the same).
* `OPENBLAS_NUM_THREADS=1`: OpenBLAS worker threads sometimes crash Kit when it forks at startup.
* MoviePy, which `--video` needs and the image doesn't include.

## Run it on NVIDIA Brev (Isaac Launchable)

*Not tested; the plain VM route above is.*

**Prerequisites:** a Brev account and a running **Isaac Launchable** on a GPU **with RT cores**
(e.g. **L40S**). See NVIDIA's [Isaac Launchable docs](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_advanced_cloud_setup_launchable.html).
Open VS Code through the instance's Secure Link, then use its terminal.

### 1. Switch to the *kit* container (Isaac Sim + PhysX)

The launchable starts in the lighter *kitless* mode. This project needs Isaac Sim:

```bash
cd /workspace/isaaclab
docker compose down
./setup.sh kit
```

(Switching replaces the container's workspace. Do it **before** cloning.)

### 2. Get the project and install it

```bash
cd /workspace
git clone https://github.com/<your-user>/ur7e-pick-place.git
bash ur7e-pick-place/scripts/setup_brev.sh
```

### 3. Smoke test: see the scene

```bash
bash /workspace/ur7e-pick-place/scripts/smoke_test.sh
```

Wait for `Simulation App Startup Complete`, then open **`<your launchable URL>/viewer/`**. You should see
4 robots flailing randomly next to their tables and cubes. `Ctrl+C` to stop.

### 4. Train

```bash
bash /workspace/ur7e-pick-place/scripts/train.sh                     # 4096 envs, 3000 iterations
bash /workspace/ur7e-pick-place/scripts/train.sh --max_iterations 300 # quick trial run
```

Checkpoints land in `/workspace/isaaclab/logs/rsl_rl/ur7e_pick_place/<date>/model_*.pt`. Expect
roughly an hour or two on an L40S for the full run. That's an estimate, so watch the curves.
In a second terminal, run `bash scripts/tensorboard.sh` and watch `Episode_Reward/lift`, then
`carry`, then `placed` climb, in that order.

### 5. Watch the trained robot

```bash
bash /workspace/ur7e-pick-place/scripts/play.sh                       # latest checkpoint
CHECKPOINT=/workspace/isaaclab/logs/rsl_rl/ur7e_pick_place/<date>/model_1500.pt bash scripts/play.sh
```

Open `/viewer/` again. The target is shown as a coordinate frame marker.

### 6. Save your work and stop paying

* `git add -A && git commit -m "..." && git push` (don't commit `logs/`, it's ignored).
* Download the checkpoint you want to keep.
* **Stop the instance in the Brev console** when you're done.

---

## What the first GPU runs found

Each was fixed and checked on the L40S; the scripts in `scripts/` reproduce the checks.

1. **Two articulations under `Robot`.** NVIDIA's `ur5e.usd` marks its `Robotiq_2f_85` gripper variant
   as a second articulation root (`ur10e.usd` doesn't). `assets/ur7e.py` writes a small USD layer over
   `ur5e.usd` that selects the gripper and removes that extra root (`inspect_robot_usd.py`).
2. **Arm facing backwards.** With `shoulder_pan_joint = π` (as for Isaac Lab's UR10e) the gripper
   started 0.5 m behind the robot. The ready pose now uses `0.0`; the gripper starts about 0.35 m above
   the table and the 0.15 m TCP offset points straight down (`check_reset_pose.py`).
3. **Physics blow-up when the gripper hits the table.** The closed-loop finger linkage failed under
   contact and the whole robot went to NaN, which crashed PPO at iteration 4 (325 of 4096 envs failed
   within 300 random steps). Small armature and damping on the gripper joints fixed it
   (`check_stability.py`: no failures in 4096 envs × 1000 steps).

4. **Gripper pointing sideways.** In `ur5e.usd` the gripper sticks out along `wrist_3_link` **+y**,
   not +z, so the tool point 15 cm along +z was empty air and run 1 could never grasp. The TCP is now
   (0, 0.13, 0), the ready pose points the gripper down (`find_ready_pose.py`), and a scripted
   IK pick lifts the cube in 16/16 envs (`check_scripted_grasp.py`).

If you change the robot or its gains, rerun `bash scripts/vm.sh check` before a long training run.

## Running the cell (policy + scripted retreat)

The policy is only in control until the cube is placed. `scripts/run_cell.py` then runs a fixed
retreat, so what the policy does after letting go no longer matters:

| Phase | Who | What |
|---|---|---|
| POLICY | trained policy | grasp the cube, carry it, place it, open the gripper |
| LIFT | script (IK) | gripper straight up 5 cm, keeping its tilt, so the open fingers clear the cube |
| UP | script (IK) | up to 15 cm above the cube, gripper turned to point straight down |
| HOME | script (joints) | back to the ready pose |
| | | the episode ends (`cycle_done` termination), a new cube and target spawn |

"Placed" means the cube rests within 3 cm of the target, has stopped moving and the gripper is
open, for 3 policy steps in a row. The scripted motion goes through the same relative-joint action
as the policy, so the 1 rad/s cap holds there too (measured: <= 1.0 rad/s in UP and HOME, <= 1.35 in
LIFT while the fingers still touch the cube). During the policy phase the wrist joints still spike
above the cap on contact (up to ~6 rad/s); the shoulder and elbow stay at ~1.

On the VM (the video lands in `logs/rsl_rl/ur7e_pick_place/<run>/videos/cell/`; `CELL_STEPS`
sets the length without a video, e.g. `--num_envs 64` for the statistics above):

```bash
docker exec -w /workspace/isaaclab isaaclab bash -lc "/opt/isaaclab-venv/bin/isaaclab -p \
  /projects/ur7e-pick-place/scripts/run_cell.py --task UR7e-PickPlace \
  --checkpoint /projects/ur7e-pick-place/logs/rsl_rl/ur7e_pick_place/<run>/model_<n>.pt \
  --num_envs 1 --video --video_length 900"
```

The training environment is unchanged on purpose: ending *training* episodes on success would
make hovering with the cube (36 per step until the time-out) pay more than finishing, and the
policy would stop placing.

## Training results

**Speed cap and retreat (runs 4-6).** Arm joints are capped at `ARM_MAX_JOINT_SPEED` = 1 rad/s
(57 deg/s, a third of the UR7e's 180 deg/s) by the physics engine, with a penalty for any arm joint
over it (`joint_speed_over_limit`: contacts can still spin the light wrist joints faster), a 10x
`joint_vel` penalty, and a new `retreat` reward (once placed, gripper 15 cm above the cube, pointing
down).

| Run | Change | Result |
|---|---|---|
| 4 | cap + action step shrunk to 0.033 rad | reaches the cube, never grasps: the smaller step cut exploration (action noise collapsed to 0.2) |
| 5 | cap, action step back to 0.1 rad | picks and carries, holds the cube on the target without letting go (`placed` 0) |
| 6 | run 3's policy fine-tuned 1500 iterations under the cap | **places: `placed` 20.3/25**, over-speed penalty ~0.01 |
| | | `retreat` 0.05/5: the post-place swing is **not** fixed |

The scripted IK pick still lifts the cube in 16/16 envs at 1 rad/s, so the cap is physically fine;
learning it from scratch is the hard part. Run 6 is the current policy. To fine-tune from a
checkpoint yourself:

```bash
bash scripts/vm.sh train --checkpoint /projects/ur7e-pick-place/logs/rsl_rl/ur7e_pick_place/<run>/model_<n>.pt --max_iterations 1500
```

Ideas for the retreat (not tried): end the episode on success and hand over to a scripted retreat
(common on real cells), or lower the action noise (run 3's policy explores with std ~10, which makes
any precise post-place pose hard to learn).

**Run 3** (run 2 + `lift` keeps paying while the cube is within `descend_radius` of the target):

| | iteration 150 | iteration 600 | iteration 1732 | iteration 2999 |
|---|---|---|---|---|
| Mean reward | | | 408 | 414 |
| `lift` (max 15) | | | 13.9 | 13.9 |
| `carry` (max 16) | | | 13.6 | 13.7 |
| `placed` (max 25) | 4.2 | 17.8 | 22.3 | 22.4 |
| cube knocked off (episodes) | | | 0.6 % | 0.5 % |

Removing the reward dip during the descent was enough: placing appears within ~150 iterations.
`placed` 22.4/25 means the cube sits released on the target ~90% of every 8 s episode. `reach` is
low (0.07) because the gripper leaves after letting go, which is fine.

Next improvements (not done): reward a calm retreat pose after placing (or end the episode on
success), raise the `gripper_down` weight, and penalise joint speed harder so the motion is smooth
enough for a real arm.

**Run 2** (after the TCP / ready-pose fix, the gripper-down reward and entropy 0.01; 3000 iterations):

| | iteration 118 | iteration 1132 | iteration 2999 |
|---|---|---|---|
| Mean reward | 199 | 255 | 255 |
| `lift` (max 15) | 12.6 | 14.1 | 14.2 |
| `carry` (max 16) | 10.3 | 13.9 | 13.9 |
| `carry_fine` (max 5) | 0.5 | 2.6 | 2.6 |
| `placed` (max 25) | 0.15 | 0 | 0 |

It learned to pick and carry within ~100 iterations, then settled on hovering over the target.
Likely reason, from the reward weights: lowering the cube the last 4 cm switches `lift` (15) off
before `placed` (25) can pay, so the reward per step drops from ~36 (hovering) to ~21 during the
descent, then rises to ~46 only once the cube rests on the target **and** the gripper opens. The
policy doesn't cross that dip. Fix (applied in run 3): keep `lift` paying while the cube is within
`descend_radius` of the target, so setting it down never pays less than holding it up.


**Run 1** (before the TCP fix; 3000 iterations, 4096 envs, 295 M steps, ~55 min on an L40S):

| | iteration 0 | iteration 82 | iteration 2999 |
|---|---|---|---|
| Mean reward | −0.01 | 7.41 | 7.78 |
| `Episode_Reward/reach` (max 1) | 0.00 | 0.93 | 0.97 |
| `lift`, `carry`, `carry_fine`, `placed` | 0 | 0 | 0 |
| Entropy loss | 9.9 | | −9.1 |

The policy learned to park the gripper on the cube within ~80 iterations, then stopped exploring
(entropy collapsed) without ever lifting it: a local optimum where reaching pays and nothing it tries
pays more. The close-up video shows how it reaches: forearm lying on the table, gripper pointing
**sideways** at the cube. `reach` only scores the tool point's position, so this pose earns full
marks even though it can never grasp. Contributors:

* **No orientation term.** Nothing rewards pointing the gripper down at the cube (seen in the video).

* **Slow gripper vs. random actions** (not tested). The gripper drive is limited to 1 rad/s, so closing takes
  ~0.8 s (24 policy steps) of consistent "close" commands. A random policy flips the sign every step,
  so the fingers rarely close on the cube.
* **Nothing pays for grasping itself** (not tested). The first reward after reaching needs the cube 4 cm up.
* **Whether the 2F-85 can hold the cube at all** (finger friction, grip force) hasn't been tested with
  a scripted grasp.

---

## Tuning ideas once it works

* **Faster learning:** reduce `num_envs` if memory is tight, or raise `learning_rate` to 3e-4.
* **Harder task:** randomize cube size/mass, add a box to place into, or random cube colours.
* **Different robot control:** swap `RelativeJointPositionActionCfg` for
  `DifferentialInverseKinematicsActionCfg` (Cartesian control of the TCP).
* **Towards a real UR7e:** add observation noise and latency, then export the policy. In Isaac Lab
  2.x, `play` wrote an `exported/` folder (ONNX/JIT) next to the checkpoint; check whether 3.0 still does.

## References

* Isaac Lab 3.0 source, `v3.0.0` tag: <https://github.com/isaac-sim/IsaacLab> (Lift and UR10 Reach
  tasks were the models for this project)
* Isaac Launchable: <https://github.com/isaac-sim/isaac-launchable>
* UR7e description: <https://github.com/UniversalRobots/Universal_Robots_ROS2_Description>

License: BSD-3-Clause.
