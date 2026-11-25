# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State-only precise reaching with the NIST Franka deployment contract."""

import math

import isaaclab.envs.mdp as mdp
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.reach import precise_mdp
from isaaclab_tasks.contrib.reach.config.franka.precise_env_cfg import FrankaPreciseReachEnvCfg
from isaaclab_tasks.utils import PresetCfg, preset

from . import reach_mdp
from .config.franka_factory_cfg import FrankaActionsCfg
from .factory_assets_cfg import FRANKA_PANDA_NEWTON_CFG, FRANKA_PANDA_PHYSX_CFG


class NistReachEnv(ManagerBasedRLEnv):
    """Keep rebased targets at the outer physics rate when Newton batches decimation."""

    def _handle_physics_actions(self) -> None:
        super()._handle_physics_actions()
        if not self.action_manager.get_term("arm_action").cfg.hold_target:
            self.sim.backend_manager.set_decimation(1)
            self._physics_handles_decimation = False


@configclass
class ReachActionScaleCfg(PresetCfg):
    """Joint-position offsets [rad] per unit action."""

    nist_scale = FrankaActionsCfg().arm_action.scale
    nist_scale_half = {name: value * 0.5 for name, value in nist_scale.items()}
    nist_scale_quarter = {name: value * 0.25 for name, value in nist_scale.items()}
    reference_scale = 0.02
    default = nist_scale


@configclass
class ReachHistoryCfg(ObservationGroupCfg):
    """Newest-first arm history and one current base-frame TCP goal."""

    ee_target_error = None
    joint_history = ObservationTermCfg(
        func=reach_mdp.ReachJointHistory, params={"history_length": 5, "include_actions": True}
    )
    goal = ObservationTermCfg(func=reach_mdp.reach_goal_rot_6d)
    enable_corruption = False
    concatenate_terms = True


@configclass
class ReachObservationPresetCfg(PresetCfg):
    """State-only observation ablations with one current rotation-6D goal."""

    history = ReachHistoryCfg()
    previous_action = ReachHistoryCfg()
    previous_action.joint_history.params = {"history_length": 1, "include_actions": True}
    minimal = ReachHistoryCfg()
    minimal.joint_history.params = {"history_length": 1, "include_actions": False}
    default = history


@configclass
class ReachObservationsCfg:
    """A single state-only group shared by actor and critic."""

    policy: ReachHistoryCfg = ReachObservationPresetCfg()


@configclass
class ReachPrivilegedStateCfg(ReachHistoryCfg):
    """Give the training critic physical pose errors and TCP speeds."""

    tcp_error = ObservationTermCfg(func=precise_mdp.precise_tcp_error, params={"command_name": "ee_pose"})
    tcp_velocity = ObservationTermCfg(func=precise_mdp.precise_tcp_velocity, params={"command_name": "ee_pose"})


@configclass
class ReachPrivilegedObservationsCfg(ReachObservationsCfg):
    """Keep actor inputs deployable and expose simulator feedback to the critic."""

    training_state: ReachPrivilegedStateCfg = ReachPrivilegedStateCfg()


@configclass
class ReachObservationGroupsCfg(PresetCfg):
    """Shared-state baseline and an optional training-only critic ablation."""

    privileged_critic = ReachPrivilegedObservationsCfg()
    default = ReachObservationsCfg()


@configclass
class ReachRewardsCfg:
    """Broad-to-fine coupled pose rewards and command smoothness."""

    keypoint_distance = RewardTermCfg(func=reach_mdp.reach_keypoint_error, weight=-2.0)
    broad_pose = RewardTermCfg(func=reach_mdp.reach_keypoint_tracking, weight=1.0, params={"scale": 10.0})
    medium_pose = RewardTermCfg(func=reach_mdp.reach_keypoint_tracking, weight=1.0, params={"scale": 50.0})
    fine_pose = RewardTermCfg(func=reach_mdp.reach_keypoint_tracking, weight=1.0, params={"scale": 300.0})
    progress = RewardTermCfg(func=reach_mdp.reach_keypoint_progress, weight=10.0)
    settling = RewardTermCfg(func=precise_mdp.precise_settling, weight=0.5, params={"command_name": "ee_pose"})
    success = RewardTermCfg(func=precise_mdp.precise_first_success, weight=10.0, params={"command_name": "ee_pose"})
    action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.001)
    action_magnitude = RewardTermCfg(func=mdp.action_l2, weight=-0.0001)


@configclass
class NistReachEnvCfg(FrankaPreciseReachEnvCfg):
    """NIST-compensated arm, 25 Hz relative commands held by default, and 79 state-only inputs."""

    class_type: type = NistReachEnv

    def __post_init__(self) -> None:
        super().__post_init__()
        newton_robot = FRANKA_PANDA_NEWTON_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot", joint_ordering="mjwarp", body_ordering="mjwarp"
        )
        physx_robot = FRANKA_PANDA_PHYSX_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot", joint_ordering="physx", body_ordering="physx"
        )
        for robot in (newton_robot, physx_robot):
            robot.init_state.joint_pos["panda_finger_joint1"] = 0.04
            robot.init_state.joint_pos["panda_finger_joint2"] = 0.04
        self.scene.robot = preset(default=newton_robot, newton_mjwarp=newton_robot, isaacsim_physx=physx_robot)
        self.sim.dt = 0.01
        self.sim.physics.newton_mjwarp.num_substeps = 8
        self.sim.physics.default = self.sim.physics.newton_mjwarp.copy()
        self.decimation = 4
        # Bounded measured-position increments need more time than absolute Reach commands.
        self.episode_length_s = 20.0
        self.observations = ReachObservationGroupsCfg()
        self.rewards = ReachRewardsCfg()
        self.curriculum = None
        action = FrankaActionsCfg().arm_action
        self.actions.arm_action = reach_mdp.ReachRelativeJointPositionActionCfg(
            asset_name=action.asset_name,
            joint_names=[f"panda_joint{i}" for i in range(1, 8)],
            preserve_order=True,
            scale=ReachActionScaleCfg(),
            use_zero_offset=True,
        )
        previous = self.commands.ee_pose
        self.commands.ee_pose = reach_mdp.NistReachPoseCommandCfg(
            asset_name="robot",
            body_name="panda_hand",
            ranges=previous.ranges.copy(),
            resampling_time_range=(1.0e9, 1.0e9),
            debug_vis=False,
        )
        # NIST's 180-degree grasp-frame rotation makes a downward hand an identity TCP.
        self.commands.ee_pose.ranges.pitch = (0.0, 0.0)
        self.commands.ee_pose.ranges.yaw = (-math.pi, math.pi)
        self.terminations.success.params["terminate"] = False
