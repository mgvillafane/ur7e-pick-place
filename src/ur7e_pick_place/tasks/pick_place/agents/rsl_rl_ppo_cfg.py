"""PPO (RSL-RL) settings for the UR7e pick-and-place task."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class UR7ePickPlacePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 4096 envs x 24 steps = ~98k transitions per update
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "ur7e_pick_place"
    run_name = ""

    # actor (the policy) and critic (the value function): small MLPs on the 35-number observation
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,  # 0.006 let exploration collapse in ~300 iterations (run 1)
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
