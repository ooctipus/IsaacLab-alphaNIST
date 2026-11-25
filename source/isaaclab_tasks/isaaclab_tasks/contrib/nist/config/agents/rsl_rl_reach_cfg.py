# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State-only reach policies using the existing PPO and distribution interfaces."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from isaaclab_tasks.core.reach.config.franka.agents.rsl_rl_ppo_cfg import FrankaReachPPORunnerCfg
from isaaclab_tasks.utils import PresetCfg

from .models import SimBaModelCfg
from .rsl_rl_ppo_cfg import FactoryPpoAlgorithmCfg


@configclass
class ReachBetaDistributionCfg:
    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.reach_policy:ReachBetaDistribution"
    action_range: tuple[float, float] = (-1.0, 1.0)


@configclass
class ReachActorCfg(PresetCfg):
    mlp_hetero = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(init_std=0.5, std_type="log"),
    )
    mlp_gaussian = mlp_hetero.replace(
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5, std_type="log")
    )
    mlp_beta = mlp_hetero.replace(distribution_cfg=ReachBetaDistributionCfg())
    simba_beta = SimBaModelCfg(
        class_name="isaaclab_tasks.contrib.nist.config.agents.reach_policy:ReachSimBaModel",
        hidden_dim=256,
        activation="swish",
        obs_normalization=True,
        distribution_cfg=ReachBetaDistributionCfg(),
    )
    default = mlp_hetero


@configclass
class ReachCriticCfg(PresetCfg):
    mlp_hetero = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    mlp_gaussian = mlp_hetero
    mlp_beta = mlp_hetero
    simba_beta = ReachActorCfg().simba_beta.replace(distribution_cfg=None)
    default = mlp_hetero


@configclass
class ReachObservationSetsCfg(PresetCfg):
    privileged_critic = {"actor": ["policy"], "critic": ["training_state"]}
    default = {"actor": ["policy"], "critic": ["policy"]}


@configclass
class NistReachPPORunnerCfg(FrankaReachPPORunnerCfg):
    """PPO baseline; teacher-assisted training is a separate entry point."""

    experiment_name = "nist_reach"
    max_iterations = 5000
    num_steps_per_env = 32
    save_interval = 100
    clip_actions = None
    obs_groups = ReachObservationSetsCfg()
    actor = ReachActorCfg()
    critic = ReachCriticCfg()
    algorithm = FactoryPpoAlgorithmCfg()
