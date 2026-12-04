# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static and reset-selectable Factory task registrations.

The task ships one robot, so the robot-specific fields bind the ``default`` of
each robot preset and need no selector. The static task selects one assembly
through the preset system -- e.g.::

    uv run isaaclab train --task IsaacContrib-Factory-Franka \
        presets=peg_insert_4mm physics=newton_mjwarp

The variant task samples the assembly pair at reset. See
:mod:`..factory_presets` for the robot registry and how to add new robots.
"""

import gymnasium as gym

from . import agents

# Imported for its side effect: the module sets each robot-specific field on the
# ``..factory_presets`` classes at import time, and the robot cannot resolve until it has
# run. Keeping it here rather than in ``factory_presets`` leaves that module free of any
# reference to a particular robot.
from . import franka_factory_cfg as _franka_factory_cfg  # noqa: F401

gym.register(
    id="IsaacContrib-Factory-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_env_cfg:FactoryBaseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Factory-Video-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_video_env_cfg:FactoryVideoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_variant_env_cfg:FactoryVariantEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryVariantPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Video-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_video_env_cfg:FactoryVariantVideoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryVariantPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Factory-Variant-Depth-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_factory_camera_env_cfg:FrankaFactoryDepthEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryDepthPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="IsaacContrib-Factory-ControllerAware-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_controller_aware_env_cfg:FactoryControllerAwareEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryVariantPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="IsaacContrib-Factory-SharedDecoder-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_factory_camera_env_cfg:FrankaFactoryDepthEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactorySharedDecoderPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="IsaacContrib-Factory-SharedDecoder-Beta-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_depth_beta_env_cfg:FactoryDepthBetaEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_beta_cfg:FactoryDepthBetaPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="IsaacContrib-Factory-State-Heteroscedastic-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaaclab_tasks.contrib.nist.factory_controller_aware_env_cfg:FactoryControllerAwareEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_state_cfg:FactoryStatePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="IsaacEye-AlphaNIST-StateTeacher-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_factory_camera_env_cfg:FrankaFactoryStateTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryStateTeacherPPORunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FactoryStateTeacherPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

for _name in ("Scene", "WristScene"):
    gym.register(
        id=f"IsaacEye-AlphaNIST-Uniform{_name}-Franka",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.franka_factory_camera_env_cfg:FactoryUniform{_name}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryUniform{_name}PPORunnerCfg",
            "rsl_rl_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryUniform{_name}PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

gym.register(
    id="IsaacEye-AlphaNIST-Foveated-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_factory_camera_env_cfg:FactoryFoveatedOracleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryFoveatedOraclePPORunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryFoveatedOraclePPORunnerCfg",
        "rsl_rl_dagger_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryFoveatedOracleDaggerRunnerCfg",
        "default_agent": "rsl_rl",
    },
)

# Keep the historical hard-coded fixation recipe explicit, for old checkpoints.
gym.register(
    id="IsaacEye-AlphaNIST-FixedGaze-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_factory_camera_env_cfg:FactoryFoveatedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryFoveatedDaggerRunnerCfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="IsaacContrib-Factory-Variant-Camera-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_factory_camera_env_cfg:FactoryCameraEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryCameraPPORunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_visual_cfg:FactoryCameraPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

# Beta remains opt-in for each state, depth and RGB policy family.
for _beta_id, _beta_env, _beta_runner in (
    ("IsaacContrib-Factory-State-Beta-Franka",
     "factory_controller_aware_env_cfg:FactoryControllerAwareEnvCfg", "FactoryStateBetaPPORunnerCfg"),
    ("IsaacEye-AlphaNIST-StateTeacher-Beta-Franka",
     "factory_visual_beta_env_cfg:FactoryStateTeacherBetaEnvCfg", "FactoryStateBetaPPORunnerCfg"),
    ("IsaacContrib-Factory-Variant-Depth-Beta-Franka",
     "factory_depth_beta_env_cfg:FactoryDepthBetaEnvCfg", "FactoryDirectDepthBetaPPORunnerCfg"),
    ("IsaacEye-AlphaNIST-UniformScene-Beta-Franka",
     "factory_visual_beta_env_cfg:FactoryUniformSceneBetaEnvCfg", "FactoryUniformSceneBetaPPORunnerCfg"),
    ("IsaacEye-AlphaNIST-UniformWristScene-Beta-Franka",
     "factory_visual_beta_env_cfg:FactoryUniformWristSceneBetaEnvCfg", "FactoryUniformWristSceneBetaPPORunnerCfg"),
    ("IsaacEye-AlphaNIST-FixedGaze-Beta-Franka",
     "factory_visual_beta_env_cfg:FactoryFixedGazeBetaEnvCfg", "FactoryFixedGazeBetaPPORunnerCfg"),
    ("IsaacEye-AlphaNIST-Foveated-Beta-Franka",
     "factory_visual_beta_env_cfg:FactoryFoveatedBetaEnvCfg", "FactoryFoveatedBetaPPORunnerCfg"),
):
    gym.register(
        id=_beta_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"isaaclab_tasks.contrib.nist.{_beta_env}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_beta_cfg:{_beta_runner}",
            "rsl_rl_ppo_cfg_entry_point": f"{agents.__name__}.rsl_rl_beta_cfg:{_beta_runner}",
            "default_agent": "rsl_rl",
        },
    )
