# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO baseline for precise TCP reaching."""

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg import FactoryPpoAlgorithmCfg
from isaaclab_tasks.core.reach.config.franka.agents.rsl_rl_ppo_cfg import FrankaReachPPORunnerCfg


@configclass
class FrankaPreciseReachPPORunnerCfg(FrankaReachPPORunnerCfg):
    experiment_name = "reach_franka_precise"
    max_iterations = 2000
    actor = FrankaReachPPORunnerCfg().actor.replace(hidden_dims=[256, 128, 64])
    critic = FrankaReachPPORunnerCfg().critic.replace(hidden_dims=[256, 128, 64])
    algorithm = FactoryPpoAlgorithmCfg(
        entropy_coef=0.01, num_learning_epochs=8, learning_rate=1e-3, gamma=0.99, lam=0.95
    )
