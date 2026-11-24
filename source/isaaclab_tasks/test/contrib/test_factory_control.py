# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Behavioral contracts for NIST gripper command timing."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.utils import instantiate
from isaaclab.utils.warp import ProxyArray

from isaaclab_tasks.contrib.nist.mdp.actions_cfg import RateLimitedBinaryJointPositionActionCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_flexiv_calibrated_plant_preserves_source_torques_and_gn01_coupling():
    """The standard robot config reproduces fitted effort once and preserves gripper effort."""
    from isaaclab_tasks.contrib.nist.robots.flexiv_nov19_calibrated_cfg import FLEXIV_RIZON4S_CALIBRATED_CFG

    from scripts.sysid.replay_flexiv_calibrated import Replay

    replay = Replay(FLEXIV_RIZON4S_CALIBRATED_CFG, "cpu")
    model = replay.model
    gripper = "/Rizon4s/Grav_gripper"
    leader = model.joint_label.index(f"{gripper}/finger_joint")
    followers = [
        model.joint_label.index(f"{gripper}/right_outer_knuckle/right_outer_finger_joint"),
        model.joint_label.index(f"{gripper}/gripper_base/right_inner_knuckle_joint"),
    ]
    np.testing.assert_array_equal(model.joint_mimic_joint.numpy()[followers], leader)
    np.testing.assert_array_equal(model.joint_mimic_coeffs.numpy()[followers], [[0.0, -1.0], [0.0, 1.0]])

    state, control = model.state(), model.control()
    positions = state.joint_q.numpy()
    positions[replay.position_indices] = replay.reference_positions + [-0.03, 0.02, -0.01, 0, 0.01, -0.02, 0.03]
    velocities = np.zeros(model.joint_dof_count, dtype=np.float32)
    velocities[replay.velocity_indices] = [-0.07, -0.02, -0.005, 0, 0.005, 0.02, 0.07]
    state.joint_q.assign(positions)
    state.joint_qd.assign(velocities)
    commanded = np.zeros(model.joint_dof_count, dtype=np.float32)
    commanded[replay.velocity_indices] = np.arange(1, 8)
    command = wp.array(commanded, dtype=wp.float32, device=model.device)
    control.joint_f.fill_(17.0)
    # Independent oracle recorded from the original capture's RobotEffects.apply().
    expected = [1.3885037485, 1.9630668405, 2.7549617874, 6.3361567449, 4.4218274081, 6.0565768402, 5.8526189560]
    for _ in range(2):
        replay.apply(state, control, command)
        total = control.joint_f.numpy() - model.joint_damping.numpy() * velocities
        np.testing.assert_allclose(total[replay.velocity_indices], expected, rtol=1e-6, atol=2e-6)
        gripper_dofs = np.ones(model.joint_dof_count, dtype=bool)
        gripper_dofs[replay.velocity_indices] = False
        np.testing.assert_array_equal(control.joint_f.numpy()[gripper_dofs], 17.0)
        np.testing.assert_array_equal(command.numpy(), commanded)
    with pytest.raises(ValueError, match="must not alias"):
        replay.apply(state, control, control.joint_f)
    # A config edit reaches the plant instead of being shadowed by USD coefficients.
    cfg = FLEXIV_RIZON4S_CALIBRATED_CFG.copy()
    cfg.actuators["arm"].viscous_friction = 0.0
    cfg.actuators["arm"].armature = 0.0
    nominal_losses = Replay(cfg, "cpu").model
    np.testing.assert_array_equal(nominal_losses.joint_damping.numpy()[replay.velocity_indices], 0.0)
    np.testing.assert_array_equal(nominal_losses.joint_armature.numpy()[replay.velocity_indices], 0.0)


def _make_action(control_hz: float):
    """Construct the real action against a two-finger articulation interface."""
    joints = ProxyArray(wp.array([0, 1], dtype=wp.int32, device="cpu"))
    robot = SimpleNamespace(
        find_joints=lambda names, *, as_proxy: (joints, ["finger_left", "finger_right"]),
    )
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=0.04, scene={"robot": robot})
    cfg = RateLimitedBinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_.*"],
        open_command_expr={"finger_.*": 0.04},
        close_command_expr={"finger_.*": 0.0},
        control_hz=control_hz,
    )
    return instantiate(cfg, env)


@pytest.mark.parametrize("flexible", [False, True])
def test_flexiv_reset_grasp_matches_imported_pad_geometry_and_has_arm_colliders(flexible: bool) -> None:
    """Check the production grasp reset against native FK and measured GN01 pad faces."""
    import newton

    from isaaclab.managers import SceneEntityCfg

    from isaaclab_tasks.contrib.nist.assembly_keypoints import GN01
    from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS
    from isaaclab_tasks.contrib.nist.mdp.events import grasp_held_asset
    from isaaclab_tasks.contrib.nist.robots.flexiv_nov19_calibrated_cfg import FLEXIV_RIZON4S_CALIBRATED_CFG

    from scripts.sysid.replay_flexiv_calibrated import Replay

    model = Replay(FLEXIV_RIZON4S_CALIBRATED_CFG, "cpu").model
    flags, bodies = model.shape_flags.numpy(), model.shape_body.numpy()
    for name in ["base_link", *(f"link{i}" for i in range(1, 8))]:
        body = model.body_label.index(f"/Rizon4s/{name}")
        assert np.any(flags[bodies == body] & int(newton.ShapeFlags.COLLIDE_SHAPES)), name

    gripper_names = [
        "finger_joint",
        "left_outer_finger_joint",
        "left_inner_knuckle_joint",
        "right_inner_knuckle_joint",
        "right_outer_knuckle_joint",
        "right_outer_finger_joint",
    ]
    joints = [
        next(i for i, label in enumerate(model.joint_label) if label.rsplit("/", 1)[-1] == name)
        for name in gripper_names
    ]
    q_starts = model.joint_q_start.numpy()[joints]
    diameters = torch.tensor([variant.held_grasp_diameter for variant in ASSEMBLY_VARIANTS])
    result = torch.empty((len(diameters), 6))
    robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=wp.zeros((len(diameters), 6), dtype=wp.float32, device="cpu"),
            joint_pos_limits=wp.array(
                np.tile([[-0.155, 0.7854]], (len(diameters), 6, 1)), dtype=wp.float32, device="cpu"
            ),
        ),
        write_joint_position_to_sim=lambda positions, *_: result.copy_(positions),
    )
    env = SimpleNamespace(device="cpu", scene={"robot": robot})
    torch.manual_seed(35)
    openings = diameters * 1.05
    if flexible:
        openings = openings + (0.1 - openings) * torch.rand(len(diameters))
    torch.manual_seed(35)
    grasp_held_asset(
        env,
        torch.arange(len(diameters)),
        SceneEntityCfg("robot", joint_ids=list(range(6))),
        diameters,
        flexible_angle=flexible,
        gripper_kinematics=GN01.joint_kinematics,
    )

    flange = model.body_label.index("/Rizon4s/flange")
    pads = [
        next(i for i, label in enumerate(model.body_label) if label.endswith(f"/{side}_finger_tip"))
        for side in ("left", "right")
    ]
    state = model.state()
    for opening, angles in zip(openings.numpy(), result.numpy(), strict=True):
        q = model.joint_q.numpy()
        q[q_starts] = angles
        model.joint_q.assign(q)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        poses = state.body_q.numpy()
        inverse = wp.transform_inverse(wp.transform(*poses[flange]))
        local = [wp.transform_multiply(inverse, wp.transform(*poses[index])) for index in pads]
        # Inner pad face and tip extent measured from the packaged mesh, independently of the jaw formula.
        inner = np.asarray([wp.transform_point(pose, wp.vec3(0.0, 0.0135, 0.032)) for pose in local])
        np.testing.assert_allclose(abs(inner[0, 1] - inner[1, 1]), opening, atol=4e-5)
        np.testing.assert_allclose(inner.mean(axis=0)[:2], GN01.gripper_center_grasp_point.pos[:2], atol=5e-6)
        tips = np.asarray([wp.transform_point(pose, wp.vec3(0.0, 0.0135, 0.036)) for pose in local])
        depth = tips[:, 2] - GN01.gripper_center_grasp_point.pos[2]
        if not flexible:
            assert np.all((depth > 0.0) & (depth < 0.007)), depth
        parents, coefficients = model.joint_mimic_joint.numpy(), model.joint_mimic_coeffs.numpy()
        for joint in joints[1:]:
            parent = parents[joint]
            np.testing.assert_allclose(
                q[model.joint_q_start.numpy()[joint]],
                coefficients[joint, 0] + coefficients[joint, 1] * q[model.joint_q_start.numpy()[parent]],
                atol=1e-7,
            )


@pytest.mark.parametrize("boolean_commands", [False, True])
def test_gripper_holds_commands_and_resets_individual_environments(boolean_commands: bool) -> None:
    """A reset accepts immediately without advancing the other environment's decision time."""
    action = _make_action(1.0)
    close = torch.full((2, 1), False if boolean_commands else -1.0)
    opened = torch.full((2, 1), True if boolean_commands else 1.0)
    action.process_actions(close)
    torch.testing.assert_close(action.processed_actions, torch.zeros(2, 2))
    torch.testing.assert_close(action.controller_state[:, 1], torch.full((2,), 0.96))

    action.reset([0])
    for _ in range(24):
        action.process_actions(opened)
        torch.testing.assert_close(action.processed_actions, torch.tensor([[0.04, 0.04], [0.0, 0.0]]))
    torch.testing.assert_close(action.controller_state, torch.tensor([[1.0, 0.04], [0.0, 0.0]]))
    action.process_actions(opened)
    torch.testing.assert_close(action.processed_actions, torch.full((2, 2), 0.04))

    action.reset()
    action.process_actions(close)
    torch.testing.assert_close(action.processed_actions, torch.zeros(2, 2))


def test_unlimited_gripper_accepts_every_policy_step() -> None:
    """The unlimited setting preserves immediate binary command processing."""
    action = _make_action(float("inf"))
    for command, expected in [(1.0, 0.04), (-1.0, 0.0), (0.0, 0.04)]:
        action.process_actions(torch.full((2, 1), command))
        torch.testing.assert_close(action.processed_actions, torch.full((2, 2), expected))
        torch.testing.assert_close(action.controller_state[:, 1], torch.zeros(2))


def test_fractional_gripper_period_preserves_average_rate() -> None:
    """A 2.5-step period alternates three- and two-step command intervals."""
    action = _make_action(10.0)
    accepted = []
    for step in range(11):
        action.process_actions(torch.full((2, 1), float(step + 1)))
        if action.raw_actions[0, 0] == step + 1:
            accepted.append(step)
    assert accepted == [0, 3, 5, 8, 10]


@pytest.mark.parametrize("control_hz", [0.0, -1.0, float("nan")])
def test_gripper_rejects_invalid_rates(control_hz: float) -> None:
    """Invalid rates fail at construction, rather than silently holding forever."""
    with pytest.raises(ValueError, match="control_hz.*positive"):
        _make_action(control_hz)


def test_state_terms_use_accepted_commands_and_reset_switch_cost_per_environment() -> None:
    """Ignored requests are free, each episode's first command is free, and arm costs exclude gripper."""
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg

    from isaaclab_tasks.contrib.nist.mdp.decision_control import (
        FactoryAcceptedGripperSwitch,
        factory_arm_action_l2,
        factory_arm_action_rate_l2,
        factory_gripper_controller_state,
        factory_normalized_joint_velocity,
    )

    action = _make_action(12.5)
    env = action._env
    env.action_manager = SimpleNamespace(
        get_term=lambda name: action,
        action=torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0]]).expand(2, -1),
        prev_action=torch.zeros(2, 8),
    )
    reward = FactoryAcceptedGripperSwitch(RewardTermCfg(func=FactoryAcceptedGripperSwitch), env)
    action.process_actions(torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.zeros(2))
    torch.testing.assert_close(factory_gripper_controller_state(env), torch.tensor([[1.0, 0.5], [1.0, 0.5]]))
    action.process_actions(-torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.zeros(2))
    action.reset([0])
    reward.reset([0])
    action.process_actions(-torch.ones(2, 1))
    torch.testing.assert_close(reward(env), torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(factory_arm_action_l2(env), torch.full((2,), 140.0))
    torch.testing.assert_close(factory_arm_action_rate_l2(env), torch.full((2,), 140.0))

    env.scene["robot"].data = SimpleNamespace(
        joint_vel=SimpleNamespace(torch=torch.tensor([[1.0, -2.0], [3.0, -4.0]])),
        soft_joint_vel_limits=SimpleNamespace(torch=torch.tensor([[2.0, 4.0], [6.0, 8.0]])),
    )
    torch.testing.assert_close(
        factory_normalized_joint_velocity(env, SceneEntityCfg("robot")), torch.tensor([[0.5, -0.5], [0.5, -0.5]])
    )
