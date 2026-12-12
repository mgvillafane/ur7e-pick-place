"""Print where the gripper TCP, cube and place target are right after reset (robot base frame, metres).

A sanity check before training: the TCP should start above the table (x ~0.3-0.6, z above the cube),
not behind the robot. Run inside the Isaac Lab container:
    isaaclab -p /projects/ur7e-pick-place/scripts/check_reset_pose.py
"""

import argparse
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args, _ = parser.parse_known_args()
sys.argv = sys.argv[:1]  # resolve_task_config parses sys.argv with Hydra

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import ur7e_pick_place.tasks  # noqa: E402, F401

env_cfg, _ = resolve_task_config("UR7e-PickPlace", "")
env_cfg.scene.num_envs = 4
env_cfg.observations.policy.enable_corruption = False
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = gym.make("UR7e-PickPlace", cfg=env_cfg)
    obs, _ = env.reset()
    om = env.unwrapped.observation_manager
    names = om.active_terms["policy"]
    dims = om.group_obs_term_dim["policy"]
    o = obs["policy"]
    i = 0
    torch.set_printoptions(precision=3, sci_mode=False)
    for name, dim in zip(names, dims, strict=True):
        n = dim[0]
        if name in ("tcp_pos", "cube_pos", "target_pos", "tcp_to_cube", "cube_to_target"):
            print(f"{name:16s}", o[:, i : i + n])
        i += n
    robot = env.unwrapped.scene["robot"]
    from isaaclab.utils.math import subtract_frame_transforms

    from ur7e_pick_place.assets.ur7e import EE_BODY_NAME

    b = robot.body_names.index(EE_BODY_NAME)
    flange_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, robot.data.body_pos_w.torch[:, b]
    )
    print(f"{EE_BODY_NAME:16s}", flange_b, "(TCP - flange should be about (0, 0, -0.15))")
    print("joint names :", robot.joint_names)
    print("joint pos[0]:", robot.data.joint_pos.torch[0])
    env.close()
