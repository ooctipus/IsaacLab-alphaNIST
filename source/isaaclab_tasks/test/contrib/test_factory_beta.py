# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded action likelihoods, gripper decisions, PPO storage and visual deployment."""

import math
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torch.distributions import AffineTransform, Beta, Normal, TransformedDistribution, kl_divergence

from isaaclab_tasks.contrib.nist.config.agents.state_policy import FactoryDecisionBetaDistribution
from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_beta_likelihood_statistics_and_kl_use_action_units_and_rollout_decision_mask():
    """Compare against independent transformed distributions and known Beta(2,3) moments."""
    caps = torch.arange(2.0, 9.0)
    distribution = FactoryDecisionBetaDistribution(8, tuple(caps.tolist()), init_arm_std=0.5, init_gripper_std=0.7)
    ready = torch.tensor([[True], [False]])
    held = torch.tensor([[-1.0], [1.0]])
    distribution.set_controller_state(ready, held)
    output = torch.zeros(2, 15, requires_grad=True)
    with torch.no_grad():
        output[:, :7] = math.log(math.expm1(1.0))  # alpha=2
        output[:, 7:14] = math.log(math.expm1(2.0))  # beta=3
        output[:, 14] = 0.4
    distribution.update(output)
    reference = TransformedDistribution(
        Beta(torch.full((2, 7), 2.0), torch.full((2, 7), 3.0)), AffineTransform(-caps, 2 * caps)
    )
    grip = Normal(torch.full((2, 1), 0.4), torch.full((2, 1), 0.7))
    actions = distribution.sample()
    assert torch.all(actions[:, :7].abs() < caps)
    assert actions[1, 7] == 1.0
    torch.testing.assert_close(distribution.mean[:, :7], (-caps / 5).expand(2, -1))
    torch.testing.assert_close(distribution.std[:, :7], (0.4 * caps).expand(2, -1))
    torch.testing.assert_close(distribution.std[:, 7], torch.tensor([0.7, 0.0]))
    expected = reference.log_prob(actions[:, :7]).sum(-1) + (grip.log_prob(actions[:, 7:]) * ready).sum(-1)
    torch.testing.assert_close(distribution.log_prob(actions), expected)
    entropy = (Beta(torch.tensor(2.0), torch.tensor(3.0)).entropy() + torch.log(2 * caps)).sum()
    torch.testing.assert_close(distribution.entropy, entropy + (grip.entropy() * ready).sum(-1))
    changed = actions.clone()
    changed[1, 7] += 100.0
    torch.testing.assert_close(distribution.log_prob(changed), distribution.log_prob(actions))
    old = tuple(v.detach().clone() for v in distribution.params)
    new_output = output.detach().clone()
    new_output[:, :7], new_output[:, 7:14] = output.detach()[:, 7:14], output.detach()[:, :7]
    new_output[:, 14] = -0.2
    distribution.set_controller_state(~ready, held)
    distribution.update(new_output)
    expected_kl = 7 * kl_divergence(
        Beta(torch.tensor(2.0), torch.tensor(3.0)), Beta(torch.tensor(3.0), torch.tensor(2.0))
    )
    expected_grip_kl = kl_divergence(grip, Normal(torch.full((2, 1), -0.2), torch.full((2, 1), 0.7)))
    torch.testing.assert_close(
        distribution.kl_divergence(old, distribution.params), expected_kl + (expected_grip_kl * ready).sum(-1)
    )
    distribution.set_controller_state(ready, held)
    distribution.update(output)
    (-distribution.log_prob(actions).mean() - 0.01 * distribution.entropy.mean()).backward()
    assert torch.isfinite(output.grad).all()
    assert output.grad[1, 14] == 0.0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"arm_action_caps": (1.0,) * 6, "init_arm_std": 0.1}, "arm_action_caps"),
        ({"arm_action_caps": (1.0,) * 6 + (float("inf"),), "init_arm_std": 0.1}, "arm_action_caps"),
        ({"arm_action_caps": (1.0,) * 7, "init_arm_std": 1.0}, "init_arm_std"),
    ],
)
def test_beta_rejects_invalid_bounds_or_infeasible_initial_variance(options, message):
    with pytest.raises(ValueError, match=message):
        FactoryDecisionBetaDistribution(8, **options)


def _observations():
    generator = torch.Generator().manual_seed(12)
    obs = TensorDict(
        {
            "proprio": torch.randn(6, 4, generator=generator),
            "policy": torch.randn(6, 4, generator=generator),
            "perception": torch.randn(6, 6, generator=generator),
            "wrist_depth_1": torch.rand(6, 16, 16, 1, generator=generator),
            "wrist_depth_2": torch.rand(6, 16, 16, 1, generator=generator),
        },
        batch_size=[6],
    )
    controller = torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 0.5], [0.0, 0.5], [1.0, 1.0], [0.0, 0.25]])
    obs["proprio"][:, -2:] = controller
    obs["policy"][:, -2:] = 1 - controller  # Raw deployment state must own the decision for both routes.
    return obs


@pytest.fixture(scope="module")
def beta_algorithm():
    pytest.importorskip("isaaceye", reason="Depth policies require the alphanist extra")
    from isaaclab_tasks.contrib.nist.config.agents.ppo import SharedDecoderPPO

    torch.manual_seed(42)
    env, runner = resolve_task_config(
        "IsaacContrib-Factory-SharedDecoder-Beta-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    runner.num_steps_per_env = 2
    runner.actor.hidden_dim = 16
    runner.actor.num_blocks = 0
    runner.actor.latent_dim = 8
    for model in [runner.actor.visual_model_cfg, runner.actor.state_model_cfg, runner.critic]:
        model.hidden_dim = 16
        model.num_blocks = 0
    for encoder in runner.actor.visual_model_cfg.encoder_cfg.values():
        encoder.compile = False
        encoder.use_mixed_precision = False
    config = runner.to_dict()
    config["multi_gpu"] = None
    config["algorithm"].update(num_learning_epochs=1, num_mini_batches=2, schedule="fixed")
    algorithm = SharedDecoderPPO.construct_algorithm(
        _observations(), SimpleNamespace(num_envs=6, num_actions=8), config, "cpu"
    )
    return env, algorithm


def test_registered_beta_recipe_trains_through_ppo_and_exports_ready_and_held_actions(beta_algorithm):
    from isaaclab_tasks.contrib.nist.config.agents.visual_models import POLICY_BRANCH

    env, algorithm = beta_algorithm
    actor = algorithm.actor
    baseline, _ = resolve_task_config(
        "IsaacContrib-Factory-SharedDecoder-Franka", "rsl_rl_cfg_entry_point", overrides=[]
    )
    for field in ("scene", "events", "terminations", "sim"):
        assert getattr(env, field).to_dict() == getattr(baseline, field).to_dict()
    caps = actor.distribution.caps
    torch.testing.assert_close(caps, torch.tensor([7.0, 7.0, 6.5, 5.5, 10.5, 16.5, 3.15]))
    assert env.actions.gripper_action.control_hz == 1.0
    assert not hasattr(env.observations.proprio, "joint_velocity_ratio")
    obs = _observations()
    actor(obs, stochastic_output=True)
    torch.testing.assert_close(actor.output_mean[:, :7], torch.zeros(6, 7))
    torch.testing.assert_close(actor.output_std[:, :7], torch.ones(6, 7))
    before = [p.detach().clone() for p in actor.mlp.parameters()]
    with torch.inference_mode():
        for step in range(2):
            actions = algorithm.act(obs)
            assert torch.all(actions[:, :7].abs() <= caps)
            torch.testing.assert_close(actions[2:, 7], torch.tensor([1.0, -1.0, 1.0, -1.0]))
            algorithm.process_env_step(obs, torch.arange(6.0).add(step), torch.zeros(6), {})
        algorithm.compute_returns(obs)
    assert len(algorithm.storage.distribution_params) == 6
    metrics = algorithm.update()
    assert all(math.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(p, b) for p, b in zip(actor.mlp.parameters(), before))
    for route in (False, True):
        obs[POLICY_BRANCH] = torch.full((6, 1), route)
        torch.testing.assert_close(actor(obs)[2:, 7], torch.tensor([1.0, -1.0, 1.0, -1.0]))
    del obs[POLICY_BRANCH]
    expected = actor(obs)
    deployment = obs.select("proprio", "wrist_depth_1", "wrist_depth_2")
    torch.testing.assert_close(actor(deployment), expected)
    script = torch.jit.script(actor.as_jit())
    torch.testing.assert_close(
        script(*(deployment[k] for k in ["proprio", "wrist_depth_1", "wrist_depth_2"])), expected
    )
    assert torch.all(expected[:, :7].abs() <= caps)


def test_beta_visual_onnx_matches_dynamic_batch_and_cooldown(beta_algorithm, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    _, algorithm = beta_algorithm
    actor = algorithm.actor
    model = actor.as_onnx(verbose=False)
    obs = _observations()
    inputs = tuple(obs[k] for k in model.image_groups)
    tensors = (obs["proprio"], *inputs)
    path = tmp_path / "beta.onnx"
    torch.onnx.export(
        model,
        tensors,
        path,
        input_names=model.input_names,
        output_names=model.output_names,
        dynamic_axes={k: {0: "batch"} for k in [*model.input_names, *model.output_names]},
        opset_version=18,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    dynamic = tuple(t[:4] for t in tensors)
    actual = session.run(None, {k: t.numpy() for k, t in zip(model.input_names, dynamic)})[0]
    torch.testing.assert_close(torch.from_numpy(actual), actor(_observations()[:4]), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("task", "base"),
    [
        ("IsaacContrib-Factory-State-Beta-Franka", "IsaacContrib-Factory-State-Heteroscedastic-Franka"),
        ("IsaacEye-AlphaNIST-StateTeacher-Beta-Franka", "IsaacEye-AlphaNIST-StateTeacher-Franka"),
        ("IsaacContrib-Factory-Variant-Depth-Beta-Franka", "IsaacContrib-Factory-Variant-Depth-Franka"),
        ("IsaacEye-AlphaNIST-UniformScene-Beta-Franka", "IsaacEye-AlphaNIST-UniformScene-Franka"),
        ("IsaacEye-AlphaNIST-UniformWristScene-Beta-Franka", "IsaacEye-AlphaNIST-UniformWristScene-Franka"),
        ("IsaacEye-AlphaNIST-FixedGaze-Beta-Franka", "IsaacEye-AlphaNIST-FixedGaze-Franka"),
        ("IsaacEye-AlphaNIST-Foveated-Beta-Franka", "IsaacEye-AlphaNIST-Foveated-Franka"),
    ],
)
def test_beta_variants_preserve_each_camera_scene_reset_and_gaze_contract(task, base):
    if task != "IsaacContrib-Factory-State-Beta-Franka":
        pytest.importorskip("isaaceye", reason="Camera recipes require the alphanist extra")
    from isaaclab.managers import ObservationTermCfg

    from isaaclab_tasks.contrib.nist.factory_controller_aware_env_cfg import FactoryControllerAwareRewardsCfg

    env, runner = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    original, _ = resolve_task_config(base, "rsl_rl_cfg_entry_point", overrides=[])
    for field in ("scene", "events", "terminations", "sim"):
        assert getattr(env, field).to_dict() == getattr(original, field).to_dict()
    for group in ("vision", "wrist_depth_1", "wrist_depth_2", "oracle"):
        if hasattr(original.observations, group):
            assert getattr(env.observations, group).to_dict() == getattr(original.observations, group).to_dict()
    assert env.actions.gripper_action.control_hz == 1.0
    assert env.rewards.action_l2.func == FactoryControllerAwareRewardsCfg().action_l2.func
    assert env.rewards.action_rate_l2.func == FactoryControllerAwareRewardsCfg().action_rate_l2.func
    for group in ("policy", "proprio"):
        if hasattr(env.observations, group):
            terms = [
                name
                for name, value in vars(getattr(env.observations, group)).items()
                if isinstance(value, ObservationTermCfg)
            ]
            assert terms[-1] == "gripper_controller"
    if hasattr(original.actions, "gaze"):
        assert env.actions.gaze.to_dict() == original.actions.gaze.to_dict()
        assert runner.algorithm.oracle_weight > 0


def test_learned_gaze_gaussians_are_not_masked_by_gripper_cooldown():
    caps = (7.0, 7.0, 6.5, 5.5, 10.5, 16.5, 3.15)
    distribution = FactoryDecisionBetaDistribution(10, caps, init_gaze_std=0.4, gaze_std_range=(0.1, 0.8))
    distribution.set_controller_state(torch.zeros(2, 1, dtype=torch.bool), torch.ones(2, 1))
    head = torch.nn.Sequential(torch.nn.Linear(3, 19))
    distribution.init_mlp_weights(head)
    output = head(torch.zeros(2, 3))
    distribution.update(output)
    torch.testing.assert_close(distribution.std[:, 8:], torch.full((2, 2), 0.4))
    original = distribution.sample()
    assert torch.all(original[:, 7] == 1.0)
    changed = original.clone()
    changed[:, 7] = 100.0
    torch.testing.assert_close(distribution.log_prob(original), distribution.log_prob(changed))
    original[:, 8:] = 0.0
    changed = original.clone()
    changed[:, 8:] += 0.3
    reference = Normal(torch.zeros(2, 2), torch.full((2, 2), 0.4))
    torch.testing.assert_close(
        distribution.log_prob(changed) - distribution.log_prob(original),
        reference.log_prob(changed[:, 8:]).sum(-1) - reference.log_prob(original[:, 8:]).sum(-1),
        atol=1e-5,
        rtol=1e-5,
    )
    old = tuple(v.detach().clone() for v in distribution.params)
    new_output = output.detach().clone()
    new_output[:, 15:17] = 0.2
    distribution.update(new_output)
    expected = kl_divergence(reference, Normal(torch.full((2, 2), 0.2), torch.full((2, 2), 0.4))).sum(-1)
    torch.testing.assert_close(distribution.kl_divergence(old, distribution.params), expected)
    scripted = torch.jit.script(distribution.as_deterministic_output_module())
    # The standalone decoder returns requests; controller holding belongs to the actor wrapper.
    distribution.set_controller_state(torch.ones(2, 1, dtype=torch.bool), torch.ones(2, 1))
    torch.testing.assert_close(scripted(new_output), distribution.deterministic_output(new_output))
    assert scripted(new_output).shape == (2, 10)


@pytest.mark.parametrize(
    "task",
    [
        "IsaacContrib-Factory-State-Beta-Franka",
        "IsaacContrib-Factory-Variant-Depth-Beta-Franka",
    ],
)
def test_standalone_beta_actor_runs_ppo_without_a_shared_state_visual_decoder(task):
    if task != "IsaacContrib-Factory-State-Beta-Franka":
        pytest.importorskip("isaaceye", reason="Depth policies require the alphanist extra")
    from rsl_rl.algorithms import PPO

    env, runner = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    runner.num_steps_per_env = 2
    runner.actor.hidden_dim = 16
    runner.actor.num_blocks = 0
    runner.critic.hidden_dim = 16
    runner.critic.num_blocks = 0
    for encoder in (runner.actor.encoder_cfg or {}).values():
        encoder.compile = False
        if hasattr(encoder, "use_mixed_precision"):
            encoder.use_mixed_precision = False
    cfg = runner.to_dict()
    cfg["multi_gpu"] = None
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1, schedule="fixed")
    obs = _observations()
    obs["policy"][:, -2:] = obs["proprio"][:, -2:]
    alg = PPO.construct_algorithm(obs, SimpleNamespace(num_envs=6, num_actions=8), cfg, "cpu")
    before = [p.detach().clone() for p in alg.actor.mlp.parameters()]
    with torch.inference_mode():
        for step in range(2):
            actions = alg.act(obs)
            assert torch.all(actions[:, :7].abs() <= alg.actor.distribution.caps)
            torch.testing.assert_close(actions[2:, 7], torch.tensor([1.0, -1.0, 1.0, -1.0]))
            alg.process_env_step(obs, torch.arange(6.0) + step, torch.zeros(6), {})
        alg.compute_returns(obs)
    metrics = alg.update()
    assert all(math.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(p, b) for p, b in zip(alg.actor.mlp.parameters(), before))
    if task == "IsaacContrib-Factory-State-Beta-Franka":
        expected = alg.actor(obs)
        script = torch.jit.script(alg.actor.as_jit())
        torch.testing.assert_close(script(obs["policy"], obs["perception"]), expected)
    else:
        expected = alg.actor(obs)
        deployment = obs.select("proprio", "wrist_depth_1", "wrist_depth_2")
        torch.testing.assert_close(alg.actor(deployment), expected)


@pytest.mark.parametrize("gaze", [False, True])
def test_recurrent_beta_ppo_masks_padded_decisions_and_keeps_gaze_supervision(gaze):
    pytest.importorskip("isaaceye", reason="DINO policies require the alphanist extra")
    from rsl_rl.utils import split_and_pad_trajectories

    from isaaclab_tasks.contrib.nist.config.agents.ppo import NistOraclePPO, NistVisualPPO

    task = "IsaacEye-AlphaNIST-Foveated-Beta-Franka" if gaze else "IsaacEye-AlphaNIST-UniformScene-Beta-Franka"
    _, runner = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    runner.num_steps_per_env = 4
    runner.actor.fusion_width = 16
    runner.actor.fusion_heads = 2
    runner.actor.fusion_dim = 8
    runner.actor.rnn_hidden_dim = 16
    runner.actor.simba_blocks = 0
    runner.actor.compile_vision = False
    runner.actor.use_mixed_precision = False
    runner.critic.hidden_dim = 16
    runner.critic.num_blocks = 0
    cfg = runner.to_dict()
    cfg["multi_gpu"] = None
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
    generator = torch.Generator().manual_seed(43)

    def obs_at(step):
        obs = TensorDict(
            {
                "proprio": torch.randn(4, 5, generator=generator),
                "vision": torch.rand(4, 8, 12, generator=generator),
                "policy": torch.rand(4, 4, generator=generator),
                "perception": torch.rand(4, 6, generator=generator),
            },
            batch_size=[4],
        )
        obs["proprio"][:, -2] = (torch.arange(4) + step) % 2
        obs["proprio"][:, -1] = ((torch.arange(4) + step) % 3 != 0).float() * 0.5
        if gaze:
            obs["oracle"] = torch.tensor([0.2, -0.1, 1.0]).expand(4, -1).clone()
        return obs

    observations = [obs_at(step) for step in range(5)]
    num_actions = 10 if gaze else 8
    alg = (NistOraclePPO if gaze else NistVisualPPO).construct_algorithm(
        observations[0], SimpleNamespace(num_envs=4, num_actions=num_actions), cfg, "cpu"
    )
    dones = torch.zeros(4, 4, dtype=torch.bool)
    dones[1, 0] = True
    dones[2, 1] = True
    with torch.inference_mode():
        for step in range(4):
            actions = alg.act(observations[step])
            cooldown = observations[step]["proprio"][:, -1] > 0
            torch.testing.assert_close(actions[cooldown, 7], 2 * observations[step]["proprio"][cooldown, -2] - 1)
            assert torch.all(actions[:, :7].abs() <= alg.actor.distribution.caps)
            alg.process_env_step(observations[step + 1], torch.arange(4.0) + step, dones[step], {})
        alg.compute_returns(observations[-1])
    assert len(alg.storage.distribution_params) == (8 if gaze else 6)
    before = [p.detach().clone() for p in alg.actor.mlp.parameters()]
    metrics = alg.update()
    assert all(math.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(p, b) for p, b in zip(alg.actor.mlp.parameters(), before))
    if gaze:
        assert metrics["oracle"] > 0
    # Padding must never turn a held command into an artificial ready decision.
    padded, masks = split_and_pad_trajectories(torch.stack(observations[:4]), dones.unsqueeze(-1))
    with torch.no_grad():
        outputs = alg.actor(padded, masks=masks, hidden_state=torch.zeros(1, padded.batch_size[1], 16))
    original = torch.stack(observations[:4])["proprio"]
    held = original[..., -1] > 0
    torch.testing.assert_close(outputs[..., 7][held], (2 * original[..., -2] - 1)[held])


def test_state_beta_config_and_actor_do_not_require_image_packages():
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import importlib.abc
        import sys
        class NoImages(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'isaaceye','fovi'}:
                    raise AssertionError('State Beta imported image dependency: '+fullname)
        sys.meta_path.insert(0,NoImages())
        import torch
        from tensordict import TensorDict
        from rsl_rl.utils import resolve_callable
        from isaaclab_tasks.utils import resolve_task_config
        _,cfg=resolve_task_config('IsaacContrib-Factory-State-Beta-Franka','rsl_rl_cfg_entry_point',overrides=[])
        options=cfg.actor.to_dict();cls=resolve_callable(options.pop('class_name'))
        obs=TensorDict({'policy':torch.zeros(2,4),'perception':torch.ones(2,6)},batch_size=[2])
        model=cls(obs,cfg.obs_groups,'actor',8,**options)
        assert model(obs).shape==(2,8)
    """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
