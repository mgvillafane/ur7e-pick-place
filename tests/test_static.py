"""Checks that run anywhere (no GPU, no Isaac Lab): syntax, task wiring and reward-stage ordering."""

from __future__ import annotations

import ast
import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "ur7e_pick_place"
TASK = PKG / "tasks" / "pick_place"


def test_every_python_file_parses():
    for path in ROOT.rglob("*.py"):
        if ".venv" in path.parts:
            continue
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_entry_point_targets_tasks_package():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    eps = meta["project"]["entry-points"]["isaaclab.tasks"]
    assert eps == {"ur7e_pick_place": "ur7e_pick_place.tasks"}
    assert (PKG / "tasks" / "__init__.py").exists()


def test_gym_registration_points_at_existing_classes():
    reg = (TASK / "__init__.py").read_text(encoding="utf-8")
    assert 'id="UR7e-PickPlace"' in reg
    env_src = (TASK / "pick_place_env_cfg.py").read_text(encoding="utf-8")
    agent_src = (TASK / "agents" / "rsl_rl_ppo_cfg.py").read_text(encoding="utf-8")
    assert "class UR7ePickPlaceEnvCfg(" in env_src
    assert "class UR7ePickPlacePPORunnerCfg(" in agent_src


def _reward_weights() -> dict[str, float]:
    tree = ast.parse((TASK / "pick_place_env_cfg.py").read_text(encoding="utf-8"))
    rewards = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RewardsCfg")
    weights = {}
    for stmt in rewards.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            for kw in stmt.value.keywords:
                if kw.arg == "weight":
                    weights[stmt.targets[0].id] = ast.literal_eval(kw.value)
    return weights


def test_each_stage_pays_more_than_the_previous_one():
    """Resting on the target after letting go must beat hovering with the cube, or the policy never lets go."""
    w = _reward_weights()
    hover_best = w["lift"] + w["carry"] + w["carry_fine"]  # upper bound while still holding it in the air
    placed_best = w["placed"] + w["carry"] + w["carry_fine"]  # carry terms stay on near the target
    assert w["gripper_down"] < w["reach"] < w["lift"] < placed_best
    assert placed_best > hover_best


def test_mdp_functions_used_by_config_exist():
    env_src = (TASK / "pick_place_env_cfg.py").read_text(encoding="utf-8")
    own = set()
    for name in ("observations", "rewards", "terminations"):
        tree = ast.parse((TASK / "mdp" / f"{name}.py").read_text(encoding="utf-8"))
        own |= {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fn in (
        "reach_cube",
        "cube_lifted",
        "carry_to_target",
        "cube_placed",
        "cube_out_of_workspace",
        "tcp_position_in_robot_frame",
        "cube_position_in_robot_frame",
        "command_position",
        "tcp_to_cube",
        "cube_to_target",
    ):
        assert f"mdp.{fn}" in env_src
        assert fn in own, fn
