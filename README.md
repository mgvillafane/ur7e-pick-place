# UR7e pick-and-place with reinforcement learning (Isaac Lab 3.0)

A Universal Robots **UR7e** arm with a **Robotiq 2F-85** gripper learns, by trial and error, to pick
a cube from a pick zone and place it on a target in a place zone. The project uses **Isaac Lab 3.0**
and **Isaac Sim 6.2** with **PPO** (RSL-RL), and is meant to run on an NVIDIA cloud GPU (NVIDIA Brev's
"Isaac Launchable").

> **Status: untested first version.** The code follows the Isaac Lab 3.0 API (checked against the
> `v3.0.0` source) and passes the static checks in `tests/`, but it has not yet run on a GPU. Expect
> to fix a name or two on the first run. [First run checklist](#first-run-checklist) covers the
> likely ones.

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
│   ├── setup_brev.sh                 # install into the launchable's Isaac Lab environment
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
└── tests/test_static.py              # checks that run without a GPU
```

---

## Run it on NVIDIA Brev (Isaac Launchable)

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

## First-run checklist

Isaac Lab stops with a clear error listing the **available names** if something doesn't match.
Fix it in `src/ur7e_pick_place/assets/ur7e.py`:

1. **`Gripper` variant not found** on `ur5e.usd`: the UR10e asset has a `Robotiq_2f_85` variant, and
   the UR5e asset is expected to match. If yours doesn't, set `UR7E_GRIPPER_VARIANT` to the name the
   error lists, or use a USD with the gripper attached (`UR7E_USD_PATH`).
2. **Joint name doesn't match** (e.g. `.*_inner_finger_knuckle_joint`): copy the right names from the
   error into `init_state.joint_pos` and the gripper actuators.
3. **Body `wrist_3_link` not found**: set `EE_BODY_NAME` to the last arm link listed.
4. **TCP in the wrong place**: in play mode, check that the gripper closes around the cube. If it
   misses, adjust `TCP_OFFSET` (the tool axis may be +x or +y instead of +z, length ≈ 0.15 m).
5. **Robot points away from the table**: the ready pose uses `shoulder_pan_joint = π` (like Isaac
   Lab's UR10e). If the arm faces −x, set it to `0.0`.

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
