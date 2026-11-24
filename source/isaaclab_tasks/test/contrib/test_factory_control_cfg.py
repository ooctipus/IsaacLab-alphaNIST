# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve optional Factory control settings through the launch configuration path."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from isaaclab.envs.mdp import last_action
from isaaclab.managers import ActionManager, ObservationGroupCfg, ObservationManager
from isaaclab.utils import configclass
from isaaclab.utils.string import resolve_matching_names
from isaaclab.utils.warp import ProxyArray

from isaaclab_tasks.contrib.nist.mdp.decision_control import factory_arm_action_l2, factory_arm_action_rate_l2
from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


@pytest.mark.parametrize("task", ["IsaacContrib-Factory-Franka", "IsaacContrib-Factory-Variant-Franka"])
def test_gripper_preset_keeps_task_contract_and_runs_through_action_manager(task: str) -> None:
    """The CLI preset selects gripper timing without changing the surrounding task."""
    baseline, _ = resolve_task_config(task, None, overrides=[])
    controlled, _ = resolve_task_config(
        task, None, overrides=["presets=rate_limited_gripper", "env.actions.gripper_action.control_hz=2.0"]
    )
    base_dict, controlled_dict = baseline.to_dict(), controlled.to_dict()
    base_actions, controlled_actions = base_dict.pop("actions"), controlled_dict.pop("actions")
    assert base_dict == controlled_dict
    controlled_actions["arm_action"]["clip"] = None
    assert base_actions["arm_action"] == controlled_actions["arm_action"]

    joints = ProxyArray(wp.array([0, 1], dtype=wp.int32, device="cpu"))
    commanded = torch.empty((1, 2))

    def set_target(*, target: torch.Tensor, joint_ids) -> None:
        commanded.copy_(target)

    robot = SimpleNamespace(
        find_joints=lambda names, *, as_proxy: (joints, ["panda_finger_joint1", "panda_finger_joint2"]),
        set_joint_position_target_index=set_target,
    )
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.04,
        scene={"robot": robot},
        sim=SimpleNamespace(is_playing=lambda: True),
    )

    @configclass
    class GripperOnlyCfg:
        gripper = controlled.actions.gripper_action

    manager = ActionManager(GripperOnlyCfg(), env)
    manager.process_action(torch.ones(1, 1))
    manager.apply_action()
    torch.testing.assert_close(commanded, torch.full((1, 2), 0.04))
    manager.process_action(-torch.ones(1, 1))
    manager.apply_action()
    torch.testing.assert_close(commanded, torch.full((1, 2), 0.04))


def test_controller_aware_recipe_keeps_physics_and_default_gaussian_policy() -> None:
    """The new policy recipe does not import historical bank, symmetry, or visual task semantics."""
    base, base_runner = resolve_task_config(
        "IsaacContrib-Factory-Variant-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    state, runner = resolve_task_config(
        "IsaacContrib-Factory-ControllerAware-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    for field in ("scene", "events", "terminations"):
        assert getattr(base, field).to_dict() == getattr(state, field).to_dict()
    assert state.actions.arm_action.replace(clip=None).to_dict() == base.actions.arm_action.to_dict()
    assert state.actions.gripper_action.control_hz == 1.0
    assert state.observations.perception.to_dict() == base.observations.perception.to_dict()
    assert runner.clip_actions is None
    assert state.class_type == base.class_type
    assert runner.to_dict() == base_runner.to_dict()


@pytest.mark.parametrize("presets", ["", "rate_limited_gripper", "state_dependent_std", "joint_diagnostics"])
def test_flexiv_binds_robot_without_changing_shared_factory_mdp(presets: str) -> None:
    """Bind the robot at the composition root, including inactive reset/diagnostic choices."""
    from isaaclab_tasks.contrib.nist.assembly_keypoints import GN01
    from isaaclab_tasks.contrib.nist.config.flexiv_factory_cfg import FLEXIV_ARM_JOINT_NAMES

    overrides = [f"presets={presets}"] if presets else []
    franka, franka_runner = resolve_task_config(
        "IsaacContrib-Factory-Variant-Franka", "rsl_rl_cfg_entry_point", overrides=overrides
    )
    flexiv, flexiv_runner = resolve_task_config(
        "IsaacContrib-Factory-Variant-Flexiv", "rsl_rl_cfg_entry_point", overrides=overrides
    )
    assert flexiv.sim.to_dict() == franka.sim.to_dict()
    assert flexiv.rewards.joint_effort.params["asset_cfg"].joint_names == "joint[1-6]"
    rewards = flexiv.rewards.to_dict()
    rewards["joint_effort"]["params"] = franka.rewards.joint_effort.to_dict()["params"]
    assert rewards == franka.rewards.to_dict()
    assert flexiv_runner.to_dict() == franka_runner.to_dict()
    # Compare actuator units at the GN01's closed-jaw lever, rather than copying linear gains into rotary joints.
    hand = franka.scene.robot.actuators["panda_hand"]
    drive = flexiv.scene.robot.actuators["gripper_drive"]
    lever = GN01.joint_kinematics.link_length
    assert drive.joint_effort_limit / lever == pytest.approx(hand.joint_effort_limit)
    assert drive.stiffness / lever**2 == pytest.approx(hand.stiffness)
    assert drive.damping / lever**2 == pytest.approx(hand.damping)
    fingers = franka.scene.robot.actuators["panda_finger2_passive"]
    count = len(GN01.joint_kinematics.joint_multipliers)
    assert drive.armature * count / lever**2 == pytest.approx(hand.armature + fingers.armature)
    assert flexiv.actions.arm_action.joint_names == list(FLEXIV_ARM_JOINT_NAMES)
    assert flexiv.observations.policy.end_effector_vel_lin_ang_b.params["target_asset_cfg"].body_names == "flange"
    assert (
        flexiv.observations.policy.end_effector_vel_lin_ang_b.params["target_asset_offset"]
        == GN01.gripper_center_grasp_point
    )
    assert "panda" not in str(flexiv.events.to_dict())
    assert "panda" not in str(flexiv.terminations.to_dict())
    assert "panda" not in str(flexiv.observations.to_dict())
    # A Flexiv config must not mutate the defaults used by a subsequently constructed Franka task.
    again, _ = resolve_task_config("IsaacContrib-Factory-Variant-Franka", "rsl_rl_cfg_entry_point", overrides=overrides)
    assert again.to_dict() == franka.to_dict()


def test_command_observation_caps_arm_history_without_changing_requests() -> None:
    """The real managers retain requests/costs while observing capped commands and resetting one history."""
    cfg, _ = resolve_task_config("IsaacContrib-Factory-ControllerAware-Franka", None, overrides=[])
    joint_names = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]

    def find_joints(names, *, as_proxy, preserve_order=False):
        indices, names = resolve_matching_names(names, joint_names, preserve_order=preserve_order)
        return ProxyArray(wp.array(indices, dtype=wp.int32, device="cpu")), names

    robot = SimpleNamespace(find_joints=find_joints, num_joints=9)
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        step_dt=0.04,
        scene={"robot": robot},
        sim=SimpleNamespace(is_playing=lambda: True),
    )
    env.action_manager = ActionManager(cfg.actions, env)

    @configclass
    class HistoryCfg(ObservationGroupCfg):
        prev_action = cfg.observations.policy.prev_action

    assert cfg.observations.policy.prev_action.func is last_action
    observations = ObservationManager({"policy": HistoryCfg()}, env)
    assert observations.compute()["policy"].shape == (2, 40)
    requests = torch.tensor([[10, -10, 10, -10, 20, -20, 10, 3], [0.5] * 8], dtype=torch.float32)
    original = requests.clone()
    env.action_manager.process_action(requests)
    first = observations.compute(update_history=True)["policy"].reshape(2, 5, 8)
    expected_arm = [7, -7, 6.5, -5.5, 10.5, -16.5, 3.15]
    expected_first = torch.tensor(expected_arm + [3], dtype=torch.float32)
    torch.testing.assert_close(first[0], expected_first.expand(5, -1))
    torch.testing.assert_close(first[1], torch.full((5, 8), 0.5))
    torch.testing.assert_close(requests, original)
    torch.testing.assert_close(env.action_manager.action, original)
    torch.testing.assert_close(factory_arm_action_l2(env), torch.tensor([1300, 1.75]))

    requests = original.clone()
    requests[0, :7] *= 2
    requests[0, 7] = -3
    env.action_manager.process_action(requests)
    second = observations.compute(update_history=True)["policy"].reshape(2, 5, 8)
    torch.testing.assert_close(second[0, :-1], expected_first.expand(4, -1))
    torch.testing.assert_close(second[0, -1], torch.tensor(expected_arm + [-3], dtype=torch.float32))
    torch.testing.assert_close(env.action_manager.action, requests)
    torch.testing.assert_close(env.action_manager.prev_action, original)
    torch.testing.assert_close(factory_arm_action_l2(env), torch.tensor([5000, 1.75]))
    torch.testing.assert_close(factory_arm_action_rate_l2(env), torch.tensor([1300.0, 0.0]))
    # The observation keeps the latest gripper request, even while its controller holds open.
    assert env.action_manager.get_term("gripper_action").controller_state[0, 0] == 1

    # Reset does not clear the arm's processed buffer: history must use reset manager requests.
    env.action_manager.reset([0])
    observations.reset([0])
    reset = observations.compute(update_history=True)["policy"].reshape(2, 5, 8)
    torch.testing.assert_close(reset[0], torch.zeros(5, 8))
    torch.testing.assert_close(reset[1], second[1])
    # Previously returned observations remain independent snapshots.
    torch.testing.assert_close(first[0], expected_first.expand(5, -1))
