# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reach frame conventions, sustained success, command bounds and deployment history."""

import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.warp import ProxyArray

from isaaclab_tasks.contrib.nist.reach_mdp import (
    ReachJointHistory,
    ReachRelativeJointPositionAction,
    ReachRelativeJointPositionActionCfg,
    reach_goal_rot_6d,
)
from isaaclab_tasks.contrib.reach.precise_mdp import PrecisePoseCommand, PrecisePoseCommandCfg, precise_first_success
from isaaclab_tasks.utils import resolve_task_config

pytestmark = pytest.mark.kitless


def _precise_command():
    cfg = PrecisePoseCommandCfg(
        asset_name="robot",
        body_name="panda_hand",
        debug_vis=False,
        resampling_time_range=(1e9, 1e9),
        ranges=PrecisePoseCommandCfg.Ranges(
            pos_x=(0.35, 0.65), pos_y=(-0.2, 0.2), pos_z=(0.15, 0.5), roll=(0, 0), pitch=(0, 0), yaw=(0, 0)
        ),
    )
    poses = torch.zeros(2, 1, 7)
    poses[:, :, 6] = 1
    robot = SimpleNamespace(
        find_bodies=lambda name: ([0], [name]),
        data=SimpleNamespace(
            body_link_pose_w=SimpleNamespace(torch=poses),
            body_link_vel_w=SimpleNamespace(torch=torch.zeros(2, 1, 6)),
            root_pos_w=SimpleNamespace(torch=torch.zeros(2, 3)),
            root_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)),
        ),
    )
    env = SimpleNamespace(
        scene={"robot": robot},
        num_envs=2,
        device="cpu",
        step_dt=0.04,
        common_step_counter=0,
        extras={},
        termination_manager=SimpleNamespace(time_outs=torch.zeros(2).bool()),
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda term: None)),
    )
    command = PrecisePoseCommand(cfg, env)
    command.pose_command_b[:, 2] = cfg.tcp_offset[2]
    command.pose_command_b[:, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    env.command_manager = SimpleNamespace(get_term=lambda name: command)
    return command, env


def test_success_requires_continuous_hold_counts_once_and_captures_partial_reset():
    command, env = _precise_command()
    command.robot.data.body_link_vel_w.torch[1, 0, 0] = 0.03
    for step in range(1, 6):
        env.common_step_counter = step
        expected = torch.tensor([step == 5, False])
        with torch.inference_mode():
            torch.testing.assert_close(command.compute_success(), expected)
            command._update_metrics()
            torch.testing.assert_close(command.compute_success(), expected)
        torch.testing.assert_close(precise_first_success(env, "ee_pose"), expected.float())
    goal = command.command[0].clone()
    command.reset(torch.tensor([0]))
    terminal = env.extras["reach_terminal"]
    assert terminal["env_ids"].tolist() == [0]
    assert terminal["success"].tolist() == [True]
    torch.testing.assert_close(terminal["goals"][0], goal)
    assert not torch.equal(command.command[0], goal)
    command.robot.data.body_link_vel_w.torch.zero_()
    for step in range(6, 10):
        env.common_step_counter = step
        assert not command.compute_success().any()
    env.common_step_counter = 10
    assert command.compute_success()[1]
    assert not precise_first_success(env, "ee_pose")[0]


@pytest.mark.parametrize("violation", ["position", "orientation", "angular_speed"])
def test_strict_success_rejects_pose_and_speed_violations(violation):
    command, env = _precise_command()
    if violation == "position":
        command.pose_command_b[:, 0] = 0.003
    elif violation == "orientation":
        command.pose_command_b[:, 3] = math.sin(math.radians(1))
        command.pose_command_b[:, 6] = math.cos(math.radians(1))
    else:
        command.robot.data.body_link_vel_w.torch[:, 0, 5] = 0.11
    for step in range(1, 7):
        env.common_step_counter = step
        assert not command.compute_success().any()


def test_tcp_offset_velocity_and_rotation_rows_have_explicit_frame_conventions():
    command, _ = _precise_command()
    command.robot.data.body_link_pose_w.torch[:, 0, 3:] = torch.tensor([0.0, 2**-0.5, 0.0, 2**-0.5])
    command.robot.data.body_link_vel_w.torch[:, 0, 5] = 2
    position, _, velocity, _ = command.tcp_state_w()
    torch.testing.assert_close(position, torch.tensor([[0.107, 0.0, 0.0]]).repeat(2, 1), atol=1e-7, rtol=0)
    torch.testing.assert_close(velocity, torch.tensor([[0.0, 0.214, 0.0]]).repeat(2, 1), atol=1e-7, rtol=0)
    goal = torch.tensor([[0.4, 0.0, 0.3, 0.0, 0.0, 2**-0.5, 2**-0.5]])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(command=goal)))
    torch.testing.assert_close(
        reach_goal_rot_6d(env), torch.tensor([[0.4, 0.0, 0.3, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0]]), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("held", [True, False])
def test_real_action_term_optional_clip_before_scaling_and_holds_or_rebases_actual_targets(held):
    positions = torch.zeros(1, 9)
    captured = []
    ids = ProxyArray(wp.array(list(range(7)), dtype=wp.int32, device="cpu"))
    names = [f"panda_joint{i}" for i in range(1, 8)]
    robot = SimpleNamespace(
        num_joints=9,
        find_joints=lambda *args, **kwargs: (ids, names),
        data=SimpleNamespace(
            joint_pos=SimpleNamespace(torch=positions),
            soft_joint_pos_limits=SimpleNamespace(torch=torch.tensor([[[-0.1, 0.1]] * 9])),
        ),
        set_joint_position_target_index=lambda *, target, joint_ids: captured.append(target.clone()),
    )
    env = SimpleNamespace(scene={"robot": robot}, num_envs=1, device="cpu", sim=SimpleNamespace())
    cfg = ReachRelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=names,
        preserve_order=True,
        scale={name: 0.2 if i == 6 else 0.02 for i, name in enumerate(names)},
        use_zero_offset=True,
        hold_target=held,
        normalized_action_limit=1.0,
    )
    action = ReachRelativeJointPositionAction(cfg, env)
    requested = torch.tensor([[-2.0, -0.5, 0.0, 0.5, 2.0, 0.0, 3.0]])
    original = requested.clone()
    action.process_actions(requested)
    action.apply_actions()
    torch.testing.assert_close(requested, original)
    torch.testing.assert_close(action.raw_actions, torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0, 0.0, 1.0]]))
    first = torch.tensor([[-0.02, -0.01, 0.0, 0.01, 0.02, 0.0, 0.1]])
    torch.testing.assert_close(captured[0], first)
    positions[:, :6] = 0.04
    positions[:, 6] = -0.04
    action.apply_actions()
    expected = first if held else torch.tensor([[0.02, 0.03, 0.04, 0.05, 0.06, 0.04, 0.1]])
    torch.testing.assert_close(captured[1], expected)


def test_history_is_newest_first_advances_once_and_resets_only_selected_rows():
    positions = torch.arange(14).float().reshape(2, 7)
    requests = torch.zeros(2, 7)
    robot = SimpleNamespace(
        data=SimpleNamespace(joint_pos=SimpleNamespace(torch=positions)),
        find_joints=lambda *args, **kwargs: (list(range(7)), []),
    )
    env = SimpleNamespace(
        scene={"robot": robot},
        num_envs=2,
        device="cpu",
        common_step_counter=0,
        action_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(raw_actions=requests)),
    )
    history = ReachJointHistory(ObservationTermCfg(func=ReachJointHistory, params={"history_length": 5}), env)
    initial = history(env).clone()
    assert initial.shape == (2, 70)
    positions.add_(0.1)
    requests.fill_(0.5)
    env.common_step_counter = 1
    current = history(env).clone()
    torch.testing.assert_close(current[:, :7], positions)
    torch.testing.assert_close(current[:, 7:14], initial[:, :7])
    torch.testing.assert_close(current[:, 35:42], requests)
    torch.testing.assert_close(history(env), current)
    history.reset(torch.tensor([0]))
    after = history(env)
    torch.testing.assert_close(after[1], current[1])
    assert not after[0, 35:].any()
    torch.testing.assert_close(after[0, :35].reshape(5, 7), positions[0].expand(5, -1))


@pytest.mark.parametrize(
    "task,overrides",
    [
        ("IsaacContrib-Reach-Franka-Precise", []),
        ("IsaacContrib-Reach-Franka-NIST", ["presets=simba_beta"]),
        ("IsaacContrib-Reach-Franka-NIST", ["physics=isaacsim_physx"]),
    ],
)
def test_reach_recipes_resolve_through_the_launch_path(task, overrides):
    env, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=overrides)
    env.validate()
    assert env.commands.ee_pose.position_success_threshold == 0.0025
    assert env.commands.ee_pose.hold_time == 0.2
    if task == "IsaacContrib-Reach-Franka-NIST" and not overrides[0].startswith("physics="):
        assert env.sim.physics.num_substeps == 8
    assert agent.actor.to_dict()["class_name"]
    # A reached goal ends the general baseline, while NIST keeps the full settling deadline.
    reached = SimpleNamespace(
        command_manager=SimpleNamespace(
            get_term=lambda name: SimpleNamespace(compute_success=lambda: torch.tensor([True]))
        )
    )
    success = env.terminations.success
    assert success.func(reached, **success.params).item() == (task == "IsaacContrib-Reach-Franka-Precise")
    # Construct the pinned PPO, including its actor/distribution contract and accepted kwargs.
    width = 44 if task == "IsaacContrib-Reach-Franka-Precise" else 79
    observations = TensorDict({"policy": torch.randn(2, width)}, batch_size=[2])
    settings = agent.to_dict()
    settings.update(num_steps_per_env=2, multi_gpu=None)
    algorithm = PPO.construct_algorithm(observations, SimpleNamespace(num_envs=2, num_actions=7), settings, "cpu")
    with torch.inference_mode():
        assert algorithm.act(observations).shape == (2, 7)


def test_real_action_term_is_unbounded_by_default():
    positions = torch.zeros(1, 9)
    targets = []
    ids = ProxyArray(wp.array(list(range(7)), dtype=wp.int32, device="cpu"))
    names = [f"panda_joint{i}" for i in range(1, 8)]
    robot = SimpleNamespace(
        num_joints=9,
        find_joints=lambda *args, **kwargs: (ids, names),
        data=SimpleNamespace(
            joint_pos=SimpleNamespace(torch=positions),
            soft_joint_pos_limits=SimpleNamespace(torch=torch.tensor([[[-1.0, 1.0]] * 9])),
        ),
        set_joint_position_target_index=lambda *, target, joint_ids: targets.append(target.clone()),
    )
    env = SimpleNamespace(scene={"robot": robot}, num_envs=1, device="cpu", sim=SimpleNamespace())
    cfg = ReachRelativeJointPositionActionCfg(
        asset_name="robot", joint_names=names, preserve_order=True, scale=0.02, use_zero_offset=True
    )
    action = ReachRelativeJointPositionAction(cfg, env)
    action.process_actions(torch.tensor([[-5.0, -2.0, 0.0, 2.0, 5.0, 0.0, 3.0]]))
    action.apply_actions()
    torch.testing.assert_close(targets[0], torch.tensor([[-0.1, -0.04, 0.0, 0.04, 0.1, 0.0, 0.06]]))
