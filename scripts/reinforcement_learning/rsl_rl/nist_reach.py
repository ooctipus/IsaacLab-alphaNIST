# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train, evaluate and export a teacher-assisted NIST reach actor.

Examples are in docs/nist_reach.md. Training checkpoints contain deployable actors;
--checkpoint starts a new weight-based continuation, not an interrupted-run resume.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from tensordict import TensorDict

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate
from isaaclab.utils.io import dump_yaml

from isaaclab_tasks.contrib.nist.reach_learning import (
    ReachDeploymentActor,
    ReachReplay,
    ReachTeacher,
    controller_contract,
    load_actor_checkpoint,
    make_actor,
    portable_overrides,
    save_actor_checkpoint,
)
from isaaclab_tasks.utils import resolve_task_config

TASK = "IsaacContrib-Reach-Franka-NIST"


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "export"))
    parser.add_argument("--output", required=True, type=Path, help="Training/export directory or evaluation JSON path.")
    parser.add_argument("--checkpoint", type=Path, help="Actor checkpoint produced by this entry point.")
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--calibration_steps", type=int, default=500)
    parser.add_argument("--rollout_steps", type=int, default=6)
    parser.add_argument("--teacher_warmup", type=int, default=100)
    parser.add_argument("--teacher_decay", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--updates_per_iteration", type=int, default=16)
    parser.add_argument("--replay_capacity", type=int, default=1048576)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--final_learning_rate", type=float, default=3e-5)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument(
        "--episodes", type=int, default=1024, help="Evaluation rollouts; each may contain multiple goals."
    )
    parser.add_argument("--goals_per_sequence", type=int, default=1)
    add_launcher_args(parser)
    args, overrides = parser.parse_known_args()
    if args.command != "train" and args.checkpoint is None:
        parser.error("evaluate/export requires --checkpoint")
    if args.command == "export" and overrides:
        parser.error("export uses the saved control contract; environment overrides apply to train/evaluate")
    for name in (
        "num_envs",
        "iterations",
        "rollout_steps",
        "batch_size",
        "updates_per_iteration",
        "replay_capacity",
        "save_interval",
        "episodes",
        "goals_per_sequence",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    if not 0 <= args.teacher_warmup < args.teacher_decay or args.calibration_steps < 1:
        parser.error("Require 0 <= teacher_warmup < teacher_decay and calibration_steps >= 1")
    if not 0 < args.final_learning_rate <= args.learning_rate:
        parser.error("Require 0 < final_learning_rate <= learning_rate")
    return args, overrides


def _merged_overrides(*groups):
    values = {}
    for group in groups:
        for override in group:
            key = override.partition("=")[0]
            values[key] = override
    return list(values.values())


def _metadata(env, actor_cfg, width, overrides, args):
    return {
        "actor_cfg": actor_cfg,
        "observation_dim": width,
        "environment_overrides": _merged_overrides(overrides, portable_overrides(env)),
        "controller": controller_contract(env),
        "training": {
            "method": "teacher-assisted mean-action regression with dataset aggregation",
            "seed": args.seed,
            "source_checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "normalization": "calibrated then frozen" if args.checkpoint is None else "frozen checkpoint statistics",
            "critic_trained": False,
            "uncertainty_calibrated": False,
            "exact_training_resume": False,
            "teacher_at_deployment": False,
        },
    }


def train(args, cfg, agent, overrides):
    if (args.output / "recipe.json").exists():
        raise FileExistsError(f"Choose a new training output directory: {args.output}")
    if args.replay_capacity < args.num_envs:
        raise ValueError("replay_capacity must cover num_envs")
    args.output.mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, args):
        env = instantiate(cfg)
        try:
            raw_obs, _ = env.reset()
            obs = TensorDict(raw_obs, batch_size=[env.num_envs], device=env.device)
            width = obs["policy"].shape[-1]
            if args.checkpoint:
                actor, saved = load_actor_checkpoint(args.checkpoint, env.device)
                if saved["observation_dim"] != width:
                    raise ValueError("Continuation observation width differs from the saved actor")
                actor_cfg = saved["actor_cfg"]
            else:
                actor_cfg = agent.actor.to_dict()
                actor = make_actor(actor_cfg, width, env.device)
            teacher = ReachTeacher(env)
            replay = ReachReplay(args.replay_capacity, width, env.device)
            metadata = _metadata(env, actor_cfg, width, overrides, args)
            metadata["training"].update(
                teacher=asdict(teacher.cfg),
                arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            )
            dump_yaml(str(args.output / "params/env.yaml"), cfg)
            agent_snapshot = agent.to_dict()
            agent_snapshot["actor"] = copy.deepcopy(actor_cfg)
            dump_yaml(str(args.output / "params/agent.yaml"), agent_snapshot)
            (args.output / "recipe.json").write_text(json.dumps(metadata, indent=2) + "\n")
            # Calibrate only fresh actors. Forward passes never update the frozen statistics.
            actor.train(not bool(args.checkpoint))
            with torch.inference_mode():
                for _ in range(args.calibration_steps):
                    if args.checkpoint is None:
                        actor.update_normalization(obs)
                    labels = teacher()
                    replay.add(obs["policy"], labels)
                    raw_obs, _, _, _, _ = env.step(labels)
                    obs = TensorDict(raw_obs, batch_size=[env.num_envs], device=env.device)
            actor.eval()
            optimizer = torch.optim.Adam(actor.mlp.parameters(), lr=args.learning_rate)
            metadata["training"]["iteration"] = 0
            save_actor_checkpoint(args.output / "model_0.pt", actor, metadata)
            with (args.output / "metrics.jsonl").open("w") as metrics_file:
                for iteration in range(1, args.iterations + 1):
                    fraction = max(
                        0.0, min(1.0, (args.teacher_decay - iteration) / (args.teacher_decay - args.teacher_warmup))
                    )
                    rate = args.final_learning_rate + 0.5 * (args.learning_rate - args.final_learning_rate) * (
                        1 + math.cos(math.pi * (iteration - 1) / args.iterations)
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = rate
                    with torch.inference_mode():
                        for _ in range(args.rollout_steps):
                            labels = teacher()
                            requested = actor(obs)
                            selected = torch.rand(env.num_envs, 1, device=env.device) < fraction
                            replay.add(obs["policy"], labels)
                            raw_obs, _, _, _, _ = env.step(torch.where(selected, labels, requested))
                            obs = TensorDict(raw_obs, batch_size=[env.num_envs], device=env.device)
                    losses = []
                    for _ in range(args.updates_per_iteration):
                        batch, labels = replay.sample(args.batch_size)
                        loss = (actor(batch) - labels).square().mean()
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Non-finite reach regression loss")
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
                        optimizer.step()
                        losses.append(loss.item())
                    metrics = {
                        "iteration": iteration,
                        "action_mse": sum(losses) / len(losses),
                        "teacher_fraction": fraction,
                        "learning_rate": rate,
                        "replay_states": replay.count,
                    }
                    metrics_file.write(json.dumps(metrics) + "\n")
                    metrics_file.flush()
                    print(json.dumps(metrics), flush=True)
                    if iteration % args.save_interval == 0 or iteration == args.iterations:
                        metadata["training"]["iteration"] = iteration
                        save_actor_checkpoint(args.output / f"model_{iteration}.pt", actor, metadata)
        finally:
            env.close()


def evaluate(args, cfg):
    """Evaluate exact rollout quotas with fixed goal deadlines and pre-reset measurements."""
    cfg.scene.num_envs = min(args.num_envs, args.episodes)
    steps_per_goal = math.ceil(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation))
    # Goals switch without resetting joints/history. Keep automatic episode reset beyond the sequence deadline.
    cfg.episode_length_s = (steps_per_goal * args.goals_per_sequence + 1) * cfg.sim.dt * cfg.decimation
    records = []
    total_commands = 0
    with launch_simulation(cfg, args):
        env = instantiate(cfg)
        try:
            actor, checkpoint = load_actor_checkpoint(args.checkpoint, env.device)
            contract = controller_contract(env)
            command = env.command_manager.get_term("ee_pose")
            action = env.action_manager.get_term("arm_action")
            saturated = torch.zeros((), dtype=torch.long, device=env.device)
            clipped = torch.zeros_like(saturated)
            for first in range(0, args.episodes, env.num_envs):
                count = min(env.num_envs, args.episodes - first)
                # Actor construction must not change the sampled evaluation goals.
                raw_obs, _ = env.reset(seed=args.seed + first)
                obs = TensorDict(raw_obs, batch_size=[env.num_envs], device=env.device)
                if obs["policy"].shape[-1] != checkpoint["observation_dim"]:
                    raise ValueError("Evaluation observation width differs from the checkpoint")
                for goal in range(args.goals_per_sequence):
                    goals = command.command[:count].clone()
                    with torch.inference_mode():
                        for _ in range(steps_per_goal):
                            requested = actor(obs)
                            saturated.add_((requested[:count].abs() >= 1 - 1e-6).sum())
                            raw_obs, _, terminated, truncated, _ = env.step(requested)
                            clipped.add_(action.joint_limit_clipped[:count].sum())
                            total_commands += count * 7
                            if (terminated | truncated).any():
                                raise RuntimeError("Evaluation reset before the fixed sequence deadline")
                            obs = TensorDict(raw_obs, batch_size=[env.num_envs], device=env.device)
                    for index in range(count):
                        records.append(
                            {
                                "rollout": first + index,
                                "goal_index": goal,
                                "goal_root_xyzw": goals[index].tolist(),
                                "success": bool(command._succeeded[index]),
                                "terminal_settled": bool(command._success[index]),
                                "errors": command.last_errors[index].tolist(),
                            }
                        )
                    if goal + 1 < args.goals_per_sequence:
                        command.reset()
                        raw_obs = env.observation_manager.compute(update_history=False)
                        obs = TensorDict(raw_obs, batch_size=[env.num_envs], device=env.device)
            errors = torch.tensor([record["errors"] for record in records])
            sequence_success = [
                all(record["success"] for record in records if record["rollout"] == index)
                for index in range(args.episodes)
            ]
            report = {
                "checkpoint": str(args.checkpoint),
                "seed": args.seed,
                "rollouts": args.episodes,
                "num_envs": env.num_envs,
                "batch_seed_rule": "seed + first rollout index",
                "goals_per_sequence": args.goals_per_sequence,
                "deadline_per_goal_s": steps_per_goal * env.step_dt,
                "success_rate": sum(record["success"] for record in records) / len(records),
                "terminal_settled_rate": sum(record["terminal_settled"] for record in records) / len(records),
                "sequence_success_rate": sum(sequence_success) / len(sequence_success),
                "normalized_action_saturation_fraction": (saturated / total_commands).item(),
                "joint_limit_clip_fraction_last_target": (clipped / total_commands).item(),
                "error_columns": ["position_m", "orientation_rad", "linear_speed_m_s", "angular_speed_rad_s"],
                "terminal_error_p50": errors.quantile(0.5, dim=0).tolist(),
                "terminal_error_p95": errors.quantile(0.95, dim=0).tolist(),
                "controller": contract,
                "records": records,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps({key: value for key, value in report.items() if key not in ("records", "controller")}),
                flush=True,
            )
        finally:
            env.close()


def export(args):
    actor, checkpoint = load_actor_checkpoint(args.checkpoint)
    exported = ReachDeploymentActor(actor).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    scripted = torch.jit.script(exported)
    scripted.save(str(args.output / "actor.pt"))
    dummy = torch.zeros(1, checkpoint["observation_dim"])
    torch.onnx.export(
        exported,
        (dummy,),
        args.output / "actor.onnx",
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    manifest = copy.deepcopy(checkpoint["controller"])
    manifest.update(
        observation_dim=checkpoint["observation_dim"],
        source_checkpoint=str(args.checkpoint),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        teacher_at_deployment=False,
        output="deterministic mean in normalized policy units (unbounded)",
    )
    manifest["sha256"] = {
        name: hashlib.sha256((args.output / name).read_bytes()).hexdigest() for name in ("actor.pt", "actor.onnx")
    }
    (args.output / "controller.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported actor and controller contract to {args.output}")


def main():
    args, overrides = _parse_args()
    if args.command == "export":
        export(args)
        return
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else {}
    overrides = _merged_overrides(saved.get("environment_overrides", []), overrides)
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=overrides)
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    torch.manual_seed(args.seed)
    if args.command == "train":
        train(args, cfg, agent, overrides)
    else:
        evaluate(args, cfg)


if __name__ == "__main__":
    main()
