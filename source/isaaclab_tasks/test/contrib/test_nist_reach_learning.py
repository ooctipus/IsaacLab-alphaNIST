# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Teacher units, replay pairing, mean-policy learning and deployable checkpoint exports."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rsl_rl.modules.distribution import BetaDistribution
from tensordict import TensorDict

from isaaclab_tasks.contrib.nist.config.agents.reach_policy import ReachBetaDistribution
from isaaclab_tasks.contrib.nist.reach_learning import (
    ReachDeploymentActor,
    ReachReplay,
    ReachTeacher,
    load_actor_checkpoint,
    make_actor,
    save_actor_checkpoint,
    velocity_to_offset,
)
from isaaclab_tasks.utils import resolve_task_config

pytestmark = pytest.mark.kitless


def test_velocity_conversion_matches_integrated_first_order_pd_displacement():
    for period in (0.04, 0.01):
        offset = velocity_to_offset(torch.tensor(0.2), torch.tensor(100.0), torch.tensor(10.0), period).item()
        position = 0.0
        for _ in range(1000):
            position += 10 * (offset - position) * period / 1000
        assert position / period == pytest.approx(0.2, rel=3e-4)


def test_teacher_rotates_root_error_into_world_jacobian_and_respects_joint_limits():
    pose = torch.zeros(1, 2, 7)
    pose[:, :, 6] = 1
    position = torch.zeros(1, 7)
    robot = SimpleNamespace(
        is_fixed_base=True,
        find_joints=lambda *args, **kwargs: (list(range(7)), []),
        data=SimpleNamespace(
            joint_pos=SimpleNamespace(torch=position),
            soft_joint_pos_limits=SimpleNamespace(torch=torch.tensor([[[-1.0, 1.0]] * 7])),
            joint_stiffness=SimpleNamespace(torch=torch.ones(1, 7) * 100),
            joint_damping=SimpleNamespace(torch=torch.ones(1, 7) * 10),
            body_link_pose_w=SimpleNamespace(torch=pose),
            body_link_jacobian_w=SimpleNamespace(torch=torch.eye(6, 7).reshape(1, 1, 6, 7)),
            root_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 2**-0.5, 2**-0.5]])),
        ),
    )
    command = SimpleNamespace(
        robot=robot,
        body_idx=1,
        _tcp_offset=torch.zeros(1, 3),
        pose_error_b=lambda: torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0, 0.0]]),
    )
    action = SimpleNamespace(cfg=SimpleNamespace(hold_target=True), scales=torch.ones(1, 7) * 0.02)
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: command),
        action_manager=SimpleNamespace(get_term=lambda name: action),
        step_dt=0.04,
        physics_dt=0.01,
        device="cpu",
    )
    teacher = ReachTeacher(env)
    labels = teacher()
    assert labels[0, 1] > 0
    torch.testing.assert_close(labels[0, [0, 2, 3, 4, 5, 6]], torch.zeros(6), atol=1e-6, rtol=0)
    position[0, 1] = 1.0
    assert teacher()[0, 1] == 0


def test_replay_retains_latest_states_and_keeps_labels_paired_after_wraparound():
    replay = ReachReplay(5, 1, "cpu")
    for start, end in ((0, 3), (3, 7)):
        observations = torch.arange(start, end).float().unsqueeze(-1)
        labels = (observations + 10).expand(-1, 7)
        replay.add(observations, labels)
        observations.fill_(-100)
    batch, labels = replay.sample(100)
    assert ((batch["policy"] >= 2) & (batch["policy"] <= 6)).all()
    torch.testing.assert_close(labels, (batch["policy"] + 10).expand(-1, 7))


def test_flat_beta_adapter_preserves_pinned_density_and_deterministic_mean():
    raw = torch.randn(8, 14)
    flat, native = ReachBetaDistribution(7), BetaDistribution(7)
    flat.update(raw)
    native.update(raw.reshape(8, 2, 7))
    actions = flat.sample()
    torch.testing.assert_close(flat.log_prob(actions), native.log_prob(actions))
    torch.testing.assert_close(flat.deterministic_output(raw), native.deterministic_output(raw.reshape(8, 2, 7)))


@pytest.mark.parametrize("preset", ["mlp_hetero", "simba_beta"])
def test_mean_training_checkpoint_normalization_and_scripted_deployment(tmp_path, preset):
    torch.manual_seed(12)
    _, runner = resolve_task_config(
        "IsaacContrib-Reach-Franka-NIST", "rsl_rl_cfg_entry_point", overrides=[f"presets={preset}"]
    )
    cfg = runner.actor.to_dict()
    actor = make_actor(cfg, 79, "cpu")
    obs = TensorDict({"policy": torch.randn(16, 79) + 1.5}, batch_size=[16])
    actor.update_normalization(obs)
    actor.eval()
    labels = torch.full((16, 7), 0.2)
    optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=1e-3)
    initial = (actor(obs) - labels).square().mean().item()
    for _ in range(15):
        loss = (actor(obs) - labels).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert (actor(obs) - labels).square().mean().item() < initial
    path = tmp_path / "model.pt"
    save_actor_checkpoint(path, actor, {"actor_cfg": cfg, "observation_dim": 79, "controller": {"hold_target": True}})
    loaded, metadata = load_actor_checkpoint(path)
    assert metadata["controller"]["hold_target"]
    torch.testing.assert_close(loaded.obs_normalizer.count, torch.tensor(16))
    expected = actor(obs).clamp(-1, 1)
    torch.testing.assert_close(loaded(obs).clamp(-1, 1), expected)
    exported = torch.jit.script(ReachDeploymentActor(loaded))
    exported.save(str(tmp_path / "actor.pt"))
    torch.testing.assert_close(torch.jit.load(str(tmp_path / "actor.pt"))(obs["policy"]), expected)


def test_onnx_deployment_matches_dynamic_batch_after_normalization(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    _, runner = resolve_task_config(
        "IsaacContrib-Reach-Franka-NIST", "rsl_rl_cfg_entry_point", overrides=["presets=simba_beta"]
    )
    actor = make_actor(runner.actor.to_dict(), 79, "cpu")
    obs = TensorDict({"policy": torch.randn(4, 79) + 2}, batch_size=[4])
    actor.update_normalization(obs)
    actor.eval()
    exported = ReachDeploymentActor(actor)
    path = tmp_path / "actor.onnx"
    torch.onnx.export(
        exported,
        (torch.zeros(1, 79),),
        path,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    actual = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"obs": obs["policy"].numpy()}
    )[0]
    np.testing.assert_allclose(actual, actor(obs).detach().clamp(-1, 1).numpy(), atol=1e-6, rtol=1e-5)
