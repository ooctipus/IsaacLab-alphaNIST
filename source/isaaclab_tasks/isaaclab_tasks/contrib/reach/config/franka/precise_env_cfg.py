# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint-position Franka reaching with a shared tool frame and sustained precision success."""

from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from isaaclab_tasks.contrib.reach import precise_mdp
from isaaclab_tasks.core.reach.config.franka.franka_reach_env_cfg import FrankaArmActionCfg, FrankaReachEnvCfg
from isaaclab_tasks.core.reach.reach_env_cfg import ObservationsCfg, ReachPhysicsCfg, RewardsCfg
from isaaclab_tasks.utils import PresetCfg


@configclass
class PreciseReachPhysicsCfg(PresetCfg):
    """Physics runtimes validated for sustained tool-pose precision."""

    isaacsim_physx: PhysxCfg = ReachPhysicsCfg().isaacsim_physx
    newton_mjwarp: NewtonCfg = ReachPhysicsCfg().newton_mjwarp
    default: NewtonCfg = newton_mjwarp


@configclass
class PreciseObservationsCfg(ObservationsCfg):
    """Joint state, target pose, and explicit tool error and velocity observations."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        tcp_error = ObsTerm(func=precise_mdp.precise_tcp_error, params={"command_name": "ee_pose"})
        tcp_velocity = ObsTerm(func=precise_mdp.precise_tcp_velocity, params={"command_name": "ee_pose"})

    policy: PolicyCfg = PolicyCfg()


@configclass
class PreciseRewardsCfg(RewardsCfg):
    """Broad approach penalties, fine tracking, and near-goal settling rewards."""

    coarse_position = RewTerm(
        func=precise_mdp.precise_pose_tracking, weight=0.0, params={"command_name": "ee_pose", "std": 0.1}
    )
    coarse_orientation = RewTerm(
        func=precise_mdp.precise_pose_tracking,
        weight=0.0,
        params={"command_name": "ee_pose", "std": 0.5, "orientation": True},
    )
    fine_position = RewTerm(
        func=precise_mdp.precise_pose_tracking,
        weight=1.0,
        params={"command_name": "ee_pose", "std": 0.01, "orientation_gate_std": None},
    )
    fine_orientation = RewTerm(
        func=precise_mdp.precise_pose_tracking,
        weight=0.5,
        params={"command_name": "ee_pose", "std": 0.05, "orientation": True},
    )
    settling = RewTerm(func=precise_mdp.precise_settling, weight=0.5, params={"command_name": "ee_pose"})


@configclass
class FrankaPreciseReachEnvCfg(FrankaReachEnvCfg):
    """Reach a tool pose within 2.5 mm and 1 degree at low speed for 0.2 seconds."""

    observations: PreciseObservationsCfg = PreciseObservationsCfg()
    rewards: PreciseRewardsCfg = PreciseRewardsCfg()

    def validate_config(self) -> None:
        """Require a physics runtime validated for precise reaching."""
        super().validate_config()
        if not isinstance(self.sim.physics, (PhysxCfg, NewtonCfg)):
            raise ValueError("Precise reaching requires Isaac Sim PhysX or Newton MJWarp.")

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.physics = PreciseReachPhysicsCfg()
        self.actions.arm_action = FrankaArmActionCfg().joint_pos.copy()
        self.observations.policy.ee_target_error = None
        self.teleop_devices = self.teleop_devices.default
        self.rewards.action_rate.weight = self.rewards.action_rate.weight.default
        self.scene.robot.spawn.variants["Colliders"] = "primitives"
        self.scene.robot.spawn.rigid_props = [
            PhysxRigidBodyCfg(disable_gravity=False),
            MujocoRigidBodyCfg(gravcomp=0.0),
        ]
        arm = self.scene.robot.actuators["panda_arm"]
        arm.stiffness = {
            f"panda_joint{index}": value
            for index, value in enumerate((600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0), start=1)
        }
        arm.damping = {
            f"panda_joint{index}": value
            for index, value in enumerate((50.0, 50.0, 50.0, 50.0, 30.0, 25.0, 15.0), start=1)
        }
        command = self.commands.ee_pose
        self.commands.ee_pose = precise_mdp.PrecisePoseCommandCfg(
            asset_name=command.asset_name,
            body_name=command.body_name,
            ranges=command.ranges.copy(),
            # Episode resets sample goals; the timer must not replace a goal just before timeout.
            resampling_time_range=(1.0e9, 1.0e9),
            debug_vis=command.debug_vis,
        )
        self.observations.policy.joint_pos.noise = UniformNoiseCfg(n_min=-0.001, n_max=0.001)
        self.observations.policy.joint_vel.noise = UniformNoiseCfg(n_min=-0.005, n_max=0.005)
        self.rewards.end_effector_position_tracking.func = precise_mdp.precise_pose_error
        self.rewards.end_effector_position_tracking.params = {"command_name": "ee_pose"}
        self.rewards.end_effector_orientation_tracking.func = precise_mdp.precise_pose_error
        self.rewards.end_effector_orientation_tracking.params = {"command_name": "ee_pose", "orientation": True}
        # Prefer finishing the hold over collecting bounded near-goal rewards indefinitely.
        self.rewards.success = RewTerm(
            func=precise_mdp.precise_first_success, weight=300.0, params={"command_name": "ee_pose"}
        )
        self.terminations.success = TerminationTermCfg(
            func=precise_mdp.precise_success, params={"command_name": "ee_pose", "terminate": True}
        )
        self.rewards.action_magnitude.weight = 0.0
        self.curriculum.action_rate = None
        self.curriculum.joint_vel = None
        self.events.reset_robot_fingers = EventTerm(
            func=precise_mdp.precise_reset_fingers,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_finger_joint.*"])},
        )
        self.events.reset_robot_joints.func = precise_mdp.precise_reset_joints
        self.events.reset_robot_joints.params = {
            "position_range": (-0.15, 0.15),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint[1-7]"]),
        }
