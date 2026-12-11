"""Observation terms (and shared geometry helpers) for the pick-and-place task.

Every position is expressed in the robot base frame, so the policy does not care where the
environment sits in the world. In Isaac Lab 3.0 asset data are Warp arrays; ``.torch`` gives a
zero-copy PyTorch view.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "command_position",
    "cube_position_in_robot_frame",
    "cube_to_target",
    "tcp_position_in_robot_frame",
    "tcp_to_cube",
]


##
# Helpers (also used by rewards.py and terminations.py)
##


def to_robot_frame(robot: Articulation, pos_w: torch.Tensor) -> torch.Tensor:
    """Express world positions ``(N, 3)`` in the robot base frame."""
    pos_b, _ = subtract_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, pos_w)
    return pos_b


def tcp_pos_w(
    env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, tcp_offset: tuple[float, float, float]
) -> torch.Tensor:
    """World position of the tool centre point: the end-effector body plus a fixed offset in its frame."""
    robot: Articulation = env.scene[robot_cfg.name]
    body_id = robot_cfg.body_ids[0]
    body_pos = robot.data.body_pos_w.torch[:, body_id]
    body_quat = robot.data.body_quat_w.torch[:, body_id]
    offset = torch.tensor(tcp_offset, device=body_pos.device, dtype=body_pos.dtype).expand_as(body_pos)
    return body_pos + quat_apply(body_quat, offset)


def tcp_pos_b(
    env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, tcp_offset: tuple[float, float, float]
) -> torch.Tensor:
    """Tool centre point in the robot base frame."""
    return to_robot_frame(env.scene[robot_cfg.name], tcp_pos_w(env, robot_cfg, tcp_offset))


def cube_pos_b(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, cube_cfg: SceneEntityCfg) -> torch.Tensor:
    """Cube centre in the robot base frame."""
    cube: RigidObject = env.scene[cube_cfg.name]
    return to_robot_frame(env.scene[robot_cfg.name], cube.data.root_pos_w.torch)


def target_pos_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Place target (cube centre resting on the table) in the robot base frame."""
    return env.command_manager.get_command(command_name)[:, :3]


##
# Observation terms
#
# Terms that use the tool centre point need ``robot_cfg=SceneEntityCfg("robot", body_names=[...])``
# naming the end-effector body, so they take it without a default.
##


def tcp_position_in_robot_frame(
    env: ManagerBasedRLEnv,
    tcp_offset: tuple[float, float, float],
    robot_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Where the gripper is: tool centre point position ``(N, 3)``."""
    return tcp_pos_b(env, robot_cfg, tcp_offset)


def cube_position_in_robot_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Where the cube is ``(N, 3)``."""
    return cube_pos_b(env, robot_cfg, cube_cfg)


def command_position(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Where the cube has to go ``(N, 3)`` (position part of the pose command)."""
    return target_pos_b(env, command_name)


def tcp_to_cube(
    env: ManagerBasedRLEnv,
    tcp_offset: tuple[float, float, float],
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Vector from the gripper to the cube ``(N, 3)``: makes reaching easy to learn."""
    return cube_pos_b(env, robot_cfg, cube_cfg) - tcp_pos_b(env, robot_cfg, tcp_offset)


def cube_to_target(
    env: ManagerBasedRLEnv,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Vector from the cube to the place target ``(N, 3)``."""
    return target_pos_b(env, command_name) - cube_pos_b(env, robot_cfg, cube_cfg)
