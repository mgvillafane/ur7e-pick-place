"""Find a ready pose with the gripper pointing straight down, using inverse kinematics.

Moves the TCP to READY_TCP (robot frame) with the gripper axis (wrist_3_link +y) pointing down, then
prints the joint angles to paste into ``init_state.joint_pos`` in ``assets/ur7e.py``. Run in the container:
    isaaclab -p /projects/ur7e-pick-place/scripts/find_ready_pose.py
"""

import argparse
import math
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
add_launcher_args(parser)
args, _ = parser.parse_known_args()
sys.argv = sys.argv[:1]  # resolve_task_config parses sys.argv with Hydra

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.controllers import DifferentialIKControllerCfg  # noqa: E402
from isaaclab.envs import mdp  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_mul, subtract_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import ur7e_pick_place.tasks  # noqa: E402, F401
from ur7e_pick_place.assets.ur7e import ARM_JOINTS, EE_BODY_NAME, TCP_OFFSET  # noqa: E402

READY_TCP = (0.45, 0.0, 0.30)

env_cfg, _ = resolve_task_config("UR7e-PickPlace", "")
env_cfg.scene.num_envs = 1
env_cfg.events.reset_arm = None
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
    robot = u.scene["robot"]
    b = robot.body_names.index(EE_BODY_NAME)
    root_p, root_q = robot.data.root_pos_w.torch, robot.data.root_quat_w.torch
    _, q_now = subtract_frame_transforms(
        root_p, root_q, robot.data.body_pos_w.torch[:, b], robot.data.body_quat_w.torch[:, b]
    )
    # current pose has wrist_3 +z down; rotating +90 deg about the wrist's own x axis brings +y down
    s = math.sin(math.pi / 4)
    q_target = quat_mul(q_now, torch.tensor([[s, 0.0, 0.0, s]], device=u.device))
    target = torch.cat([torch.tensor([READY_TCP], device=u.device), q_target], dim=1)
    act = torch.cat([target, torch.ones(1, 1, device=u.device)], dim=1)
    for _ in range(300):
        env.step(act)
    _, q = subtract_frame_transforms(
        root_p, root_q, robot.data.body_pos_w.torch[:, b], robot.data.body_quat_w.torch[:, b]
    )
    y_axis = quat_apply(q, torch.tensor([[0.0, 1.0, 0.0]], device=u.device))
    names = robot.joint_names
    jp = robot.data.joint_pos.torch[0]
    print("\n===== ready pose =====")
    print("gripper axis (wrist_3 +y) in robot frame:", [round(v, 3) for v in y_axis[0].tolist()], "(want 0, 0, -1)")
    for j in ARM_JOINTS:
        print(f'    "{j}": {float(jp[names.index(j)]):.4f},')
    env.close()
