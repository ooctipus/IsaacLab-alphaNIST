# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Controller-aware Beta variants preserving each RGB task's camera and reset semantics."""

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from .config.franka_factory_camera_env_cfg import (
    FactoryCameraObservationsCfg,
    FactoryFixedGazeObservationsCfg,
    FactoryFoveatedEnvCfg,
    FactoryFoveatedObservationsCfg,
    FactoryFoveatedOracleEnvCfg,
    FactoryGazeActionsCfg,
    FactoryUniformSceneEnvCfg,
    FactoryUniformWristSceneEnvCfg,
    FrankaFactoryStateTeacherEnvCfg,
)
from .config.franka_factory_cfg import RobotActionsCfg
from .factory_controller_aware_env_cfg import FactoryControllerAwareObservationsCfg, FactoryControllerAwareRewardsCfg
from .mdp.decision_control import factory_gripper_controller_state


@configclass
class FactoryBetaCameraObservationsCfg(FactoryCameraObservationsCfg):
    @configclass
    class PolicyCfg(FactoryCameraObservationsCfg.PolicyCfg):
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    @configclass
    class ProprioCfg(FactoryCameraObservationsCfg.ProprioCfg):
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    policy: PolicyCfg = PolicyCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryBetaFixedGazeObservationsCfg(FactoryFixedGazeObservationsCfg):
    @configclass
    class PolicyCfg(FactoryFixedGazeObservationsCfg.PolicyCfg):
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    @configclass
    class ProprioCfg(FactoryFixedGazeObservationsCfg.ProprioCfg):
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    policy: PolicyCfg = PolicyCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryBetaFoveatedObservationsCfg(FactoryFoveatedObservationsCfg):
    @configclass
    class PolicyCfg(FactoryFoveatedObservationsCfg.PolicyCfg):
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    @configclass
    class ProprioCfg(FactoryFoveatedObservationsCfg.ProprioCfg):
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    policy: PolicyCfg = PolicyCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryStateTeacherBetaEnvCfg(FrankaFactoryStateTeacherEnvCfg):
    observations: FactoryControllerAwareObservationsCfg = FactoryControllerAwareObservationsCfg()
    actions = RobotActionsCfg().rate_limited_gripper
    rewards: FactoryControllerAwareRewardsCfg = FactoryControllerAwareRewardsCfg()


@configclass
class FactoryUniformSceneBetaEnvCfg(FactoryUniformSceneEnvCfg):
    observations: FactoryBetaCameraObservationsCfg = FactoryBetaCameraObservationsCfg()
    actions = RobotActionsCfg().rate_limited_gripper
    rewards: FactoryControllerAwareRewardsCfg = FactoryControllerAwareRewardsCfg()


@configclass
class FactoryUniformWristSceneBetaEnvCfg(FactoryUniformWristSceneEnvCfg):
    observations: FactoryBetaCameraObservationsCfg = FactoryBetaCameraObservationsCfg()
    actions = RobotActionsCfg().rate_limited_gripper
    rewards: FactoryControllerAwareRewardsCfg = FactoryControllerAwareRewardsCfg()


@configclass
class FactoryFixedGazeBetaEnvCfg(FactoryFoveatedEnvCfg):
    observations: FactoryBetaFixedGazeObservationsCfg = FactoryBetaFixedGazeObservationsCfg()
    actions = RobotActionsCfg().rate_limited_gripper
    rewards: FactoryControllerAwareRewardsCfg = FactoryControllerAwareRewardsCfg()


@configclass
class FactoryBetaGazeActionsCfg(FactoryGazeActionsCfg):
    arm_action = RobotActionsCfg().rate_limited_gripper.arm_action
    gripper_action = RobotActionsCfg().rate_limited_gripper.gripper_action


@configclass
class FactoryFoveatedBetaEnvCfg(FactoryFoveatedOracleEnvCfg):
    observations: FactoryBetaFoveatedObservationsCfg = FactoryBetaFoveatedObservationsCfg()
    actions: FactoryBetaGazeActionsCfg = FactoryBetaGazeActionsCfg()
    rewards: FactoryControllerAwareRewardsCfg = FactoryControllerAwareRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # The learned-gaze base selects eight-motor costs; decision policies charge
        # only arm requests and accepted gripper switches, like the other Beta tasks.
        rewards = FactoryControllerAwareRewardsCfg()
        self.rewards.action_l2.func = rewards.action_l2.func
        self.rewards.action_rate_l2.func = rewards.action_rate_l2.func
