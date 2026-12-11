"""Termination terms for the pick-and-place task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

from .observations import cube_pos_b

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["cube_out_of_workspace"]


def cube_out_of_workspace(
    env: ManagerBasedRLEnv,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    min_z: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """End the episode when the cube leaves the table area or falls below ``min_z`` (robot base frame)."""
    p = cube_pos_b(env, robot_cfg, cube_cfg)
    outside_x = (p[:, 0] < x_range[0]) | (p[:, 0] > x_range[1])
    outside_y = (p[:, 1] < y_range[0]) | (p[:, 1] > y_range[1])
    return outside_x | outside_y | (p[:, 2] < min_z)
