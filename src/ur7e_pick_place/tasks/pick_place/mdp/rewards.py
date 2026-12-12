"""Reward terms for the pick-and-place task.

The task is learned in stages, each paying more than the one before, so the policy always has a
reason to move on to the next one:

    reach the cube  ->  lift it  ->  carry it over the target  ->  lower it  ->  let go

``carry_goal`` makes "carry" and "lower" one smooth motion: while the cube is far from the target
(horizontally) its goal hovers ``hover_height`` above the target; as the cube gets within
``descend_radius`` the goal slides down onto the table.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

from .observations import cube_pos_b, target_pos_b, tcp_pos_b

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "carry_to_target",
    "cube_lifted",
    "cube_placed",
    "gripper_pointing_down",
    "reach_cube",
    "retreat_after_place",
]


def carry_goal(
    cube_b: torch.Tensor, target_b: torch.Tensor, hover_height: float, descend_radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Goal for the cube centre and the horizontal cube-to-target distance."""
    xy_dist = torch.linalg.norm(cube_b[:, :2] - target_b[:, :2], dim=1)
    blend = torch.clamp(xy_dist / descend_radius, 0.0, 1.0)
    goal = target_b.clone()
    goal[:, 2] += hover_height * blend
    return goal, xy_dist


def reach_cube(
    env: ManagerBasedRLEnv,
    std: float,
    tcp_offset: tuple[float, float, float],
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Stage 1: move the gripper to the cube. ``1 - tanh(distance / std)``, 1 when touching."""
    dist = torch.linalg.norm(cube_pos_b(env, robot_cfg, cube_cfg) - tcp_pos_b(env, robot_cfg, tcp_offset), dim=1)
    return 1.0 - torch.tanh(dist / std)


def gripper_pointing_down(
    env: ManagerBasedRLEnv, axis: tuple[float, float, float], robot_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Gripper points straight down: 1 when its axis is -z, 0.25 when horizontal, 0 when pointing up.

    Without it the first policy reached the cube sideways (forearm on the table), a pose that can
    never grasp.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    quat = robot.data.body_quat_w.torch[:, robot_cfg.body_ids[0]]
    a = torch.tensor(axis, device=quat.device, dtype=quat.dtype).expand(quat.shape[0], 3)
    down = -quat_apply(quat, a)[:, 2]  # cosine between the gripper axis and -z
    return ((1.0 + down) / 2.0) ** 2


def cube_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    command_name: str | None = None,
    descend_radius: float = 0.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Stage 2: 1 while the cube centre is above ``minimal_height`` (robot base frame), else 0.

    With ``command_name``, it also pays while the cube is within ``descend_radius`` of the target
    horizontally. Otherwise lowering the cube onto the target switches this reward off before
    ``cube_placed`` can pay, and the policy learns to hover over the target instead (run 2).
    """
    cube_b = cube_pos_b(env, robot_cfg, cube_cfg)
    active = cube_b[:, 2] > minimal_height
    if command_name is not None:
        xy_dist = torch.linalg.norm(cube_b[:, :2] - target_pos_b(env, command_name)[:, :2], dim=1)
        active = active | (xy_dist < descend_radius)
    return active.float()


def carry_to_target(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    hover_height: float,
    descend_radius: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Stages 3-4: bring the cube to its carry goal.

    Paid only while the cube is lifted, or already within ``descend_radius`` of the target
    horizontally (so lowering it onto the target does not switch the reward off). Use it twice:
    a wide ``std`` to pull the cube across the table and a narrow one for precise placing.
    """
    cube_b = cube_pos_b(env, robot_cfg, cube_cfg)
    goal, xy_dist = carry_goal(cube_b, target_pos_b(env, command_name), hover_height, descend_radius)
    active = (cube_b[:, 2] > minimal_height) | (xy_dist < descend_radius)
    dist = torch.linalg.norm(cube_b - goal, dim=1)
    return active.float() * (1.0 - torch.tanh(dist / std))


def cube_placed(
    env: ManagerBasedRLEnv,
    xy_threshold: float,
    z_threshold: float,
    max_speed: float,
    gripper_open_below: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    gripper_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["finger_joint"]),
) -> torch.Tensor:
    """Stage 5: 1 while the cube rests on the target and the gripper has let go, else 0.

    This is also the success signal reported in the training logs (``Episode_Reward/placed``).
    """
    cube: RigidObject = env.scene[cube_cfg.name]
    robot: Articulation = env.scene[gripper_cfg.name]
    cube_b = cube_pos_b(env, robot_cfg, cube_cfg)
    target_b = target_pos_b(env, command_name)
    on_target_xy = torch.linalg.norm(cube_b[:, :2] - target_b[:, :2], dim=1) < xy_threshold
    on_table = torch.abs(cube_b[:, 2] - target_b[:, 2]) < z_threshold
    still = torch.linalg.norm(cube.data.root_lin_vel_w.torch, dim=1) < max_speed
    released = robot.data.joint_pos.torch[:, gripper_cfg.joint_ids].max(dim=1).values < gripper_open_below
    return (on_target_xy & on_table & still & released).float()


def retreat_after_place(
    env: ManagerBasedRLEnv,
    std: float,
    retreat_height: float,
    tcp_offset: tuple[float, float, float],
    axis: tuple[float, float, float],
    placed_params: dict,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Stage 6: once the cube is placed, rest the gripper ``retreat_height`` above it, pointing down.

    Without it nothing is asked of the arm after letting go, and run 3 swung it away into a
    contorted pose. ``placed_params`` are the parameters of :func:`cube_placed`.
    """
    placed = cube_placed(env, cube_cfg=cube_cfg, **placed_params)
    goal = cube_pos_b(env, robot_cfg, cube_cfg).clone()
    goal[:, 2] += retreat_height
    dist = torch.linalg.norm(tcp_pos_b(env, robot_cfg, tcp_offset) - goal, dim=1)
    return placed * (1.0 - torch.tanh(dist / std)) * gripper_pointing_down(env, axis, robot_cfg)
