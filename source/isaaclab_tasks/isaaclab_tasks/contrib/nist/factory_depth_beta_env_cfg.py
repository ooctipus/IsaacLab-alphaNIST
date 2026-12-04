# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Depth observations and controls for the bounded, decision-aware Beta policy."""

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from .config.franka_factory_camera_env_cfg import FactoryDepthObservationsCfg, FrankaFactoryDepthEnvCfg
from .config.franka_factory_cfg import RobotActionsCfg
from .factory_controller_aware_env_cfg import FactoryControllerAwareRewardsCfg
from .mdp.decision_control import factory_gripper_controller_state


@configclass
class FactoryDepthBetaObservationsCfg(FactoryDepthObservationsCfg):
    """Append current controller state to both routes, after their history features."""

    @configclass
    class PolicyCfg(FactoryDepthObservationsCfg.PolicyCfg):
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    @configclass
    class ProprioCfg(FactoryDepthObservationsCfg.ProprioCfg):
        gripper_controller = ObservationTermCfg(func=factory_gripper_controller_state)

    policy: PolicyCfg = PolicyCfg()
    proprio: ProprioCfg = ProprioCfg()


@configclass
class FactoryDepthBetaEnvCfg(FrankaFactoryDepthEnvCfg):
    """Preserve depth-task physics/resets with 1 Hz decisions and arm-only action costs."""

    observations: FactoryDepthBetaObservationsCfg = FactoryDepthBetaObservationsCfg()
    actions = RobotActionsCfg().rate_limited_gripper
    rewards: FactoryControllerAwareRewardsCfg = FactoryControllerAwareRewardsCfg()
