"""Scripted pick: can this robot and gripper grasp and lift the cube at all?

Drives the gripper with inverse kinematics (not the RL action space): above the cube pointing down,
down to the cube, close, lift 15 cm. Reports how many envs lifted the cube. If this fails, no reward
tuning will make RL succeed. Run inside the container:
    isaaclab -p /projects/ur7e-pick-place/scripts/check_scripted_grasp.py
Env vars: GRASP_ENVS (16), GRASP_DOWN (TCP height above cube centre at the grasp, default 0.0 m).
"""

import argparse
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args, _ = parser.parse_known_args()
num_envs = int(os.environ.get("GRASP_ENVS", 16))
grasp_dz = float(os.environ.get("GRASP_DOWN", 0.0))
sys.argv = sys.argv[:1]  # resolve_task_config parses sys.argv with Hydra

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.controllers import DifferentialIKControllerCfg  # noqa: E402
from isaaclab.envs import mdp  # noqa: E402
from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import ur7e_pick_place.tasks  # noqa: E402, F401
from ur7e_pick_place.assets.ur7e import ARM_JOINTS, EE_BODY_NAME, GRIPPER_JOINT, TCP_OFFSET  # noqa: E402

env_cfg, _ = resolve_task_config("UR7e-PickPlace", "")
env_cfg.scene.num_envs = num_envs
env_cfg.observations.policy.enable_corruption = False
env_cfg.events.reset_arm = None  # start every arm in the same ready pose
env_cfg.episode_length_s = 60.0  # the scripted pick (250 steps) must not be cut by a time-out reset
env_cfg.terminations.cube_lost = None
env_cfg.actions.arm_action = mdp.DifferentialInverseKinematicsActionCfg(
    asset_name="robot",
    joint_names=ARM_JOINTS,
    body_name=EE_BODY_NAME,
    controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
    body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=TCP_OFFSET),
)
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = gym.make("UR7e-PickPlace", cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    robot, cube = u.scene["robot"], u.scene["cube"]
    b = robot.body_names.index(EE_BODY_NAME)
    gi = robot.joint_names.index(GRIPPER_JOINT)

    def in_base(pos_w, quat_w=None):
        return subtract_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, pos_w, quat_w)

    # keep the ready pose's tool orientation (pointing down) for the whole pick
    _, quat_down = in_base(robot.data.body_pos_w.torch[:, b], robot.data.body_quat_w.torch[:, b])
    cube0, _ = in_base(cube.data.root_pos_w.torch)
    cube0 = cube0.clone()
    z0 = cube0[:, 2].clone()

    def pose(target):
        return torch.cat([target, quat_down], dim=1)

    phases = [  # (name, steps, TCP target offset from the cube's start position, gripper command)
        ("above", 75, (0.0, 0.0, 0.12), 1.0),
        ("down", 60, (0.0, 0.0, grasp_dz), 1.0),
        ("close", 40, (0.0, 0.0, grasp_dz), -1.0),
        ("lift", 75, (0.0, 0.0, 0.15), -1.0),
    ]
    torch.set_printoptions(precision=3, sci_mode=False, linewidth=160)
    for name, steps, off, grip in phases:
        target = cube0 + torch.tensor(off, device=u.device)
        act = torch.cat([pose(target), torch.full((u.num_envs, 1), grip, device=u.device)], dim=1)
        for _ in range(steps):
            env.step(act)
        from ur7e_pick_place.tasks.pick_place.mdp.observations import tcp_pos_b
        from ur7e_pick_place.tasks.pick_place.pick_place_env_cfg import TCP_PARAMS

        rc = TCP_PARAMS["robot_cfg"]
        rc.resolve(u.scene)
        tcp = tcp_pos_b(u, rc, TCP_OFFSET)
        cb, _ = in_base(cube.data.root_pos_w.torch)
        print(
            f"after {name:6s}: |tcp-target| mean {float((tcp - target).norm(dim=1).mean()):.3f} m, "
            f"cube z mean {float(cb[:, 2].mean()):.3f} m, "
            f"gripper {float(robot.data.joint_pos.torch[:, gi].mean()):.3f} rad"
        )
    cb, _ = in_base(cube.data.root_pos_w.torch)
    lifted = (cb[:, 2] - z0) > 0.10
    print("\n===== scripted grasp report =====")
    print(f"envs: {u.num_envs}   cube lifted > 10 cm: {int(lifted.sum())}/{u.num_envs}")
    print("cube height gain per env [m]:", cb[:, 2] - z0)
    env.close()
