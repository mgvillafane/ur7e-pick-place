"""UR7e pick-and-place task: pick a cube in the pick zone and place it on the target in the place zone."""

import gymnasium as gym

from . import agents

gym.register(
    id="UR7e-PickPlace",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pick_place_env_cfg:UR7ePickPlaceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UR7ePickPlacePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
