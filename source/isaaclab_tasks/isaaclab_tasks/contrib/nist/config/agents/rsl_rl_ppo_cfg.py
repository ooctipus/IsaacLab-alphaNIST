# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg

from isaaclab_tasks.utils import PresetCfg, preset

from .models import SimBaModelCfg


@configclass
class FactoryPpoAlgorithmCfg:
    """PPO contract for the pinned Factory training library."""

    class_name: str = "PPO"
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 6e-3
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-4
    schedule: str = "adaptive"
    gamma: float = 0.995
    lam: float = 0.90
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0


@configclass
class FactorySuccessPpoAlgorithmCfg(FactoryPpoAlgorithmCfg):
    """Undiscounted finite-horizon PPO with empirical SGS and success-prediction variation."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.success_ppo:SuccessPPO"
    gamma: float = 1.0
    prediction_std_weight: float = 0.5
    prediction_history_length: int = 20


@configclass
class PpoAlgorithmCfg(PresetCfg):
    actor_critic = FactoryPpoAlgorithmCfg()
    success_sampling = FactorySuccessPpoAlgorithmCfg()
    default = actor_critic


@configclass
class FactoryPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 15000
    save_interval = 200
    experiment_name = "factory"
    obs_groups = preset(
        default={"actor": ["policy"], "critic": ["policy"]},
        actor_critic={"actor": ["policy"], "critic": ["policy"]},
    )  # type: ignore
    actor = RslRlMLPModelCfg(
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
        obs_normalization=True,
        hidden_dims=[512, 256, 128, 64],
        activation="elu",
    )
    critic = RslRlMLPModelCfg(
        obs_normalization=True,
        hidden_dims=[512, 256, 128, 64],
        activation="elu",
    )
    algorithm = PpoAlgorithmCfg()  # type: ignore


@configclass
class FactoryVariantPPORunnerCfg(FactoryPPORunnerCfg):
    """SimBa/point-cloud PPO with bounded state-dependent exploration."""

    max_iterations = 50000
    save_interval = 500
    obs_groups = preset(
        default={"actor": ["policy", "perception"], "critic": ["policy", "perception"]},
        actor_critic={"actor": ["policy", "perception"], "critic": ["policy", "perception"]},
    )  # type: ignore
    actor = SimBaModelCfg(
        distribution_cfg=preset(
            default=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(
                init_std=1.0, std_type="log", std_range=(0.05, 2.0)
            ),
            state_dependent_std=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(
                init_std=1.0, std_type="log", std_range=(0.05, 2.0)
            ),
            scalar_std=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
        ),
        obs_normalization=True,
        hidden_dim=256,
        num_blocks=2,
        expansion_factor=4,
        activation="swish",
        encoder_cfg={
            "perception": SimBaModelCfg.MLPEncoderCfg(
                hidden_dims=[256], output_dim=128, activation="elu", last_activation="elu"
            )
        },
    )
    critic = SimBaModelCfg(
        class_name=preset(
            default="isaaclab_tasks.contrib.nist.config.agents.models:SimBaModel",
            success_sampling="isaaclab_tasks.contrib.nist.config.agents.models:SuccessCritic",
        ),
        obs_normalization=True,
        hidden_dim=256,
        num_blocks=2,
        expansion_factor=4,
        activation="swish",
        encoder_cfg={
            "perception": SimBaModelCfg.MLPEncoderCfg(
                hidden_dims=[256], output_dim=128, activation="elu", last_activation="elu"
            )
        },
    )


@configclass
class FactoryStateTeacherPPORunnerCfg(FactoryVariantPPORunnerCfg):
    """Original SimBa/state-history PPO recipe, with experiment logging."""

    logger = "wandb"
    wandb_project = "fovi-alpha-nist"
    experiment_name = "nist_state_teacher_ppo"
