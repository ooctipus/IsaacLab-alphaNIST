# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in Beta arm exploration for camera-free, depth and recurrent RGB policies."""

from isaaclab.utils import configclass

from ..franka_factory_cfg import FRANKA_ARM_LIMITS, FRANKA_ARM_SCALES
from .rsl_rl_state_cfg import FactoryStatePPORunnerCfg
from .rsl_rl_visual_cfg import (
    FactoryDepthPPORunnerCfg,
    FactoryFoveatedOraclePPORunnerCfg,
    FactorySharedDecoderPPORunnerCfg,
    FactoryUniformScenePPORunnerCfg,
    FactoryUniformWristScenePPORunnerCfg,
)


@configclass
class FactoryDecisionBetaDistributionCfg:
    """Beta concentrations control arm variance; std bounds apply only to the gripper."""

    class_name: str = "isaaclab_tasks.contrib.nist.config.agents.state_policy:FactoryDecisionBetaDistribution"
    arm_action_caps: tuple[float, ...] = tuple(
        FRANKA_ARM_LIMITS[joint][1] / scale for joint, scale in FRANKA_ARM_SCALES.items()
    )
    init_arm_std: float = 1.0
    init_gripper_std: float = 1.0
    gripper_std_range: tuple[float, float] = (0.05, 2.0)


@configclass
class FactoryDepthBetaPPORunnerCfg(FactorySharedDecoderPPORunnerCfg):
    """Keep shared-decoder PPO while selecting bounded, controller-aware actions."""

    experiment_name = "factory_depth_beta_ppo"
    actor = FactorySharedDecoderPPORunnerCfg().actor.replace(
        class_name="isaaclab_tasks.contrib.nist.config.agents.decision_visual_policy:SharedDecoderDecisionActor",
        distribution_cfg=FactoryDecisionBetaDistributionCfg(),
    )


@configclass
class FactoryStateBetaPPORunnerCfg(FactoryStatePPORunnerCfg):
    """Use the camera-free decision actor and existing state controller-aware task."""

    experiment_name = "factory_state_beta_ppo"
    actor = FactoryStatePPORunnerCfg().actor.replace(distribution_cfg=FactoryDecisionBetaDistributionCfg())


@configclass
class FactoryDirectDepthBetaPPORunnerCfg(FactoryDepthPPORunnerCfg):
    """Use Beta arms in the direct depth actor without adding a privileged actor route."""

    experiment_name = "factory_direct_depth_beta_ppo"
    actor = FactoryDepthPPORunnerCfg().actor.replace(
        class_name="isaaclab_tasks.contrib.nist.config.agents.decision_visual_policy:DepthDecisionActor",
        distribution_cfg=FactoryDecisionBetaDistributionCfg(),
    )


@configclass
class FactoryUniformSceneBetaPPORunnerCfg(FactoryUniformScenePPORunnerCfg):
    experiment_name = "factory_uniform_scene_beta_ppo"
    actor = FactoryUniformScenePPORunnerCfg().actor.replace(
        class_name="isaaclab_tasks.contrib.nist.config.agents.decision_visual_policy:VisualRecurrentDecisionModel",
        distribution_cfg=FactoryDecisionBetaDistributionCfg(),
    )


@configclass
class FactoryUniformWristSceneBetaPPORunnerCfg(FactoryUniformWristScenePPORunnerCfg):
    experiment_name = "factory_uniform_wrist_scene_beta_ppo"
    actor = FactoryUniformWristScenePPORunnerCfg().actor.replace(
        class_name="isaaclab_tasks.contrib.nist.config.agents.decision_visual_policy:VisualRecurrentDecisionModel",
        distribution_cfg=FactoryDecisionBetaDistributionCfg(),
    )


@configclass
class FactoryFixedGazeBetaPPORunnerCfg(FactoryUniformSceneBetaPPORunnerCfg):
    """PPO for the historical fixed-gaze observation mode; no learned camera actions."""

    experiment_name = "factory_fixed_gaze_beta_ppo"


@configclass
class FactoryDecisionBetaGazeDistributionCfg(FactoryDecisionBetaDistributionCfg):
    """Keep state-dependent Gaussian gaze and its auxiliary supervision unchanged."""

    init_gaze_std: float = 1.0
    gaze_std_range: tuple[float, float] = (0.05, 2.0)


@configclass
class FactoryFoveatedBetaPPORunnerCfg(FactoryFoveatedOraclePPORunnerCfg):
    experiment_name = "factory_foveated_beta_ppo"
    actor = FactoryFoveatedOraclePPORunnerCfg().actor.replace(
        class_name="isaaclab_tasks.contrib.nist.config.agents.decision_visual_policy:VisualRecurrentDecisionModel",
        distribution_cfg=FactoryDecisionBetaGazeDistributionCfg(),
    )
