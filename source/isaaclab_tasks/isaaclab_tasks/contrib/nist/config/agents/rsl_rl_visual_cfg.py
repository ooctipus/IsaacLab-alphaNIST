# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visual policy configurations for depth, uniform and foveated training."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
)

from isaaclab_tasks.utils import PresetCfg

from .models import SimBaModelCfg
from .rsl_rl_ppo_cfg import FactoryPpoAlgorithmCfg, FactoryVariantPPORunnerCfg


@configclass
class VisualRecurrentModelCfg:
    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.visual_models:VisualRecurrentModel"
    fusion_dim: int = 128
    fusion_width: int = 256
    fusion_heads: int = 4
    fusion_blocks: int = 2
    spatial_channels: int = 4
    rnn_type: str = "gru"
    rnn_hidden_dim: int = 256
    rnn_num_layers: int = 1
    simba_blocks: int = 2
    expansion_factor: int = 4
    obs_normalization: bool = True
    use_mixed_precision: bool = False
    compile_vision: bool = True
    distribution_cfg: RslRlMLPModelCfg.GaussianDistributionCfg | None = None


@configclass
class FactoryFoveatedDaggerRunnerCfg(RslRlDistillationRunnerCfg):
    logger = "wandb"
    wandb_project = "fovi-alpha-nist"
    num_steps_per_env = 1
    max_iterations = 15000
    save_interval = 100
    experiment_name = "nist_foveated_dagger"
    obs_groups = {"student": ["proprio", "vision"], "teacher": ["policy", "perception"]}
    student = VisualRecurrentModelCfg(use_mixed_precision=True)
    teacher = FactoryVariantPPORunnerCfg().actor
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=1,
        gradient_length=1,
        learning_rate=1e-4,
        max_grad_norm=1.0,
        loss_type="mse",
    )

    def __post_init__(self) -> None:
        # Upstream distillation updates on complete TBPTT blocks only.
        if self.num_steps_per_env % self.algorithm.gradient_length:
            raise ValueError("DAgger rollout length must be divisible by gradient_length.")


@configclass
class FactoryVisualPPORunnerCfg(FactoryVariantPPORunnerCfg):
    logger = "wandb"
    wandb_project = "fovi-alpha-nist"
    experiment_name = "nist_visual_ppo"
    obs_groups = {"actor": ["proprio", "vision"], "critic": ["policy", "perception"]}
    actor = VisualRecurrentModelCfg(
        use_mixed_precision=True,
        distribution_cfg=FactoryVariantPPORunnerCfg().actor.distribution_cfg,
    )


@configclass
class NistVisualPpoAlgorithmCfg(FactoryPpoAlgorithmCfg):
    """Shared recurrent visual PPO settings for the pinned Factory training library."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.ppo:NistVisualPPO"
    schedule: str = "fixed"
    rnd_cfg: dict | None = None
    symmetry_cfg: dict | None = None


@configclass
class NistOraclePpoAlgorithmCfg(NistVisualPpoAlgorithmCfg):
    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.ppo:NistOraclePPO"
    oracle_weight: float = 1.0
    oracle_std: float = 1e-4


@configclass
class FactoryFoveatedOraclePPORunnerCfg(FactoryVisualPPORunnerCfg):
    experiment_name = "nist_foveated_oracle_ppo"
    algorithm = NistOraclePpoAlgorithmCfg()


@configclass
class FactoryUniformScenePPORunnerCfg(FactoryVisualPPORunnerCfg):
    """Match the recurrent PPO optimizer while removing camera actions and supervision."""

    experiment_name = "nist_uniform_scene_ppo"
    algorithm = NistVisualPpoAlgorithmCfg()


@configclass
class FactoryUniformWristScenePPORunnerCfg(FactoryUniformScenePPORunnerCfg):
    experiment_name = "nist_uniform_wrist_scene_ppo"


@configclass
class NistOracleDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.distillation:NistOracleDistillation"
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    gradient_length: int = 32
    learning_rate: float = 1e-4
    max_grad_norm: float = 1.0
    loss_type: str = "mse"
    oracle_weight: float = 1.0
    oracle_std: float = 1e-4


@configclass
class FactoryFoveatedOracleDaggerRunnerCfg(FactoryFoveatedDaggerRunnerCfg):
    """Match PPO's camera, recurrent window and optimizer reuse for motor imitation."""

    experiment_name = "nist_foveated_oracle_dagger"
    num_steps_per_env = 32
    max_iterations = 15000
    init_at_random_ep_len = True
    student = FactoryFoveatedOraclePPORunnerCfg().actor
    algorithm = NistOracleDistillationAlgorithmCfg()


@configclass
class DepthEncoderCfg(SimBaModelCfg.EncoderCfg):
    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.visual_models:DepthEncoder"
    output_dim: int = 128
    compile: bool = True
    use_mixed_precision: bool = True


@configclass
class DepthActorCfg(SimBaModelCfg):
    """Deployment inputs only: proprioception and two single-channel wrist images."""

    hidden_dim: int = 256
    activation: str = "swish"
    obs_normalization: bool = True
    encoder_cfg = {"wrist_depth_1": DepthEncoderCfg(), "wrist_depth_2": DepthEncoderCfg()}
    distribution_cfg = FactoryVariantPPORunnerCfg().actor.distribution_cfg


@configclass
class FactoryDepthPPORunnerCfg(FactoryVariantPPORunnerCfg):
    """Train the depth actor with vanilla variant PPO and a privileged critic."""

    experiment_name = "factory_depth_ppo"
    obs_groups = {"actor": ["proprio", "wrist_depth_1", "wrist_depth_2"], "critic": ["policy", "perception"]}
    actor: DepthActorCfg = DepthActorCfg()


@configclass
class SharedDecoderActorCfg:
    """Two wrist-depth encoders and a privileged encoder sharing one action decoder."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.visual_models:SharedDecoderActor"
    visual_model_cfg: SimBaModelCfg = DepthActorCfg()
    state_model_cfg: SimBaModelCfg = FactoryVariantPPORunnerCfg().actor
    distribution_cfg = FactoryVariantPPORunnerCfg().actor.distribution_cfg
    latent_dim: int = 64
    hidden_dim: int = 256
    num_blocks: int = 2
    expansion_factor: int = 4
    activation: str = "swish"


@configclass
class SharedDecoderCriticCfg(SimBaModelCfg):
    """Privileged SimBa critic with one value head per behavior branch."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.visual_models:SharedDecoderCritic"
    hidden_dim: int = 256
    activation: str = "swish"
    obs_normalization: bool = True
    encoder_cfg = FactoryVariantPPORunnerCfg().critic.encoder_cfg


@configclass
class SharedDecoderPpoAlgorithmCfg(FactoryPpoAlgorithmCfg):
    """On-policy episode mixing with a cosine state-guidance schedule."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.ppo:SharedDecoderPPO"
    state_rollout_prob: float = 0.5
    state_rollout_prob_final: float = 0.0
    schedule_start: int = 5000
    schedule_end: int = 35000
    alignment_coef: float = 0.1
    alignment_decay: bool = False
    state_rollout_prob_floor: float | None = None
    normalize_advantage_per_mini_batch: bool = False


@configclass
class FactorySharedDecoderPPORunnerCfg(FactoryDepthPPORunnerCfg):
    """Train both branches from scratch while preserving the vanilla task behavior."""

    experiment_name = "factory_shared_decoder_ppo"
    max_iterations = 50000
    seed = 42
    obs_groups = {
        "actor": ["proprio", "wrist_depth_1", "wrist_depth_2"],
        "state_actor": ["policy", "perception"],
        "critic": ["policy", "perception", "proprio"],
    }
    actor: SharedDecoderActorCfg = SharedDecoderActorCfg()
    critic: SharedDecoderCriticCfg = SharedDecoderCriticCfg()
    algorithm: SharedDecoderPpoAlgorithmCfg = SharedDecoderPpoAlgorithmCfg()


@configclass
class FoveatedSharedDecoderPpoAlgorithmCfg(SharedDecoderPpoAlgorithmCfg):
    oracle_weight: float = 1.0
    oracle_std: float = 1e-4


@configclass
class FoveatedRgbEncoderCfg(SimBaModelCfg.EncoderCfg):
    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.visual_models:FoveatedRgbEncoder"
    output_dim: int = 128
    compile: bool = True
    use_mixed_precision: bool = True


@configclass
class FactoryFoveatedFeedForwardPPORunnerCfg(FactorySharedDecoderPPORunnerCfg):
    """Replace the depth encoders with RGB token fusion and supervise gaze."""

    logger = "wandb"
    wandb_project = "fovi-alpha-nist"
    experiment_name = "nist_foveated_feedforward_ppo"
    obs_groups = {
        "actor": ["proprio", "vision"],
        "state_actor": ["policy", "perception", "grasp_confirmation"],
        "critic": ["policy", "perception", "proprio"],
    }
    actor = SharedDecoderActorCfg(
        visual_model_cfg=DepthActorCfg(encoder_cfg={"vision": FoveatedRgbEncoderCfg()}),
        distribution_cfg=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(
            class_name="isaaclab_tasks.contrib.nist.config.agents.visual_models:FoveatedGaussianDistribution",
            init_std=1.0,
            std_type="log",
            std_range=(0.05, 2.0),
        ),
    )
    algorithm = FoveatedSharedDecoderPpoAlgorithmCfg(
        state_rollout_prob=0.0,
        alignment_coef=0.0,
    )


@configclass
class FactoryFoveatedStateGuidedPPORunnerCfg(FactoryFoveatedFeedForwardPPORunnerCfg):
    """Use the shared-depth episode routing and latent alignment with foveated RGB."""

    experiment_name = "nist_foveated_state_guided_ppo"
    algorithm = FoveatedSharedDecoderPpoAlgorithmCfg()


@configclass
class FactoryCameraPPORunnerCfg(PresetCfg):
    foveated = FactoryFoveatedOraclePPORunnerCfg()
    foveated_feedforward = FactoryFoveatedFeedForwardPPORunnerCfg()
    foveated_state_guided = FactoryFoveatedStateGuidedPPORunnerCfg()
    uniform_scene = FactoryUniformScenePPORunnerCfg()
    uniform_wrist_scene = FactoryUniformWristScenePPORunnerCfg()
    scene_v2 = FactoryUniformScenePPORunnerCfg(experiment_name="nist_scene_v2_ppo")
    default = foveated
