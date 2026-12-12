"""Physics stability check: run many envs with untrained-policy actions and report exploding joints.

Untrained PPO samples actions from N(0, 1), so this uses the same. A healthy setup keeps every
joint speed within a few rad/s and never produces NaN observations. Run inside the container:
    isaaclab -p /projects/ur7e-pick-place/scripts/check_stability.py
Env vars: STAB_ENVS (4096), STAB_STEPS (300), STAB_MODE (all | arm | gripper).
"""

import argparse
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args, _ = parser.parse_known_args()
args.num_envs = int(os.environ.get("STAB_ENVS", 4096))
args.steps = int(os.environ.get("STAB_STEPS", 300))
# all: every action random | arm: gripper held open | gripper: arm held still
args.mode = os.environ.get("STAB_MODE", "all")
sys.argv = sys.argv[:1]  # resolve_task_config parses sys.argv with Hydra

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import ur7e_pick_place.tasks  # noqa: E402, F401

env_cfg, _ = resolve_task_config("UR7e-PickPlace", "")
env_cfg.scene.num_envs = args.num_envs
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = gym.make("UR7e-PickPlace", cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    robot, cube = u.scene["robot"], u.scene["cube"]
    names = robot.joint_names
    max_vel = torch.zeros(len(names), device=u.device)
    bad_envs = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    first_bad = None
    max_cube_speed = 0.0
    nan_obs = 0
    from isaaclab.managers import SceneEntityCfg

    from ur7e_pick_place.tasks.pick_place.mdp.observations import cube_pos_b, tcp_pos_b
    from ur7e_pick_place.tasks.pick_place.pick_place_env_cfg import TCP_PARAMS

    rc = TCP_PARAMS["robot_cfg"]
    rc.resolve(u.scene)
    prev = None
    last_good = []  # (env, step, tcp_b, cube_b, joint_pos) just before the env first explodes
    for step in range(args.steps):
        actions = torch.randn(u.num_envs, u.action_manager.total_action_dim, device=u.device)
        if args.mode == "arm":
            actions[:, 6] = 1.0  # binary gripper action >= 0 means open
        elif args.mode == "gripper":
            actions[:, :6] = 0.0  # relative arm action 0 holds the current joint targets
        obs, rew, *_ = env.step(actions)
        v = robot.data.joint_vel.torch.abs()
        max_vel = torch.maximum(max_vel, torch.nan_to_num(v, nan=1e9).max(dim=0).values)
        bad = (v > 100).any(dim=1) | ~torch.isfinite(v).all(dim=1)
        if bad.any() and first_bad is None:
            first_bad = step
        newly = bad & ~bad_envs
        if prev is not None and newly.any():
            for e in newly.nonzero().flatten().tolist()[:3]:
                if len(last_good) < 12:
                    last_good.append((e, step, prev[0][e], prev[1][e], prev[2][e]))
        bad_envs |= bad
        prev = (
            tcp_pos_b(u, rc, TCP_PARAMS["tcp_offset"]).clone(),
            cube_pos_b(u, SceneEntityCfg("robot"), SceneEntityCfg("cube")).clone(),
            robot.data.joint_pos.torch.clone(),
        )
        nan_obs += int((~torch.isfinite(obs["policy"])).any(dim=1).sum())
        max_cube_speed = max(max_cube_speed, float(cube.data.root_lin_vel_w.torch.norm(dim=1).max()))
    print("\n===== stability report =====")
    print(f"envs: {u.num_envs}  steps: {args.steps}  mode: {args.mode}")
    for n, m in zip(names, max_vel.tolist(), strict=True):
        print(f"  {n:36s} max |vel| = {m:12.2f} rad/s")
    print(f"envs with a joint over 100 rad/s or non-finite: {int(bad_envs.sum())}  (first at step {first_bad})")
    print(f"non-finite observation rows: {nan_obs}")
    print(f"max cube speed: {max_cube_speed:.2f} m/s")
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=200)
    print("last healthy state of exploding envs (robot frame, table top at z=0):")
    for e, st, tcp, cb, q in last_good:
        print(
            f"  env {e:5d} step {st:3d} tcp {tcp.tolist()} cube {cb.tolist()} |tcp-cube| {float((tcp - cb).norm()):.3f}"
        )
        print(f"        joint pos {q}")
    env.close()
