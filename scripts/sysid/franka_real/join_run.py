#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Join one capture's 1 kHz controller rows with the streamed targets and summarize it.

Input  <run_dir>/thor/{state_1khz.csv, command_1khz.csv}, <run_dir>/player/{sent.csv, run.json}
Output <run_dir>/joined_1khz.npz, summary.json, tracking.png

Rows are paired by robot_time (identical clock in both logs). Only control steps of the dynamic
impedance skill have command rows, so the joined data covers exactly the streamed motion.
"""

import json
import os
import sys

import numpy as np


def load_csv(path):
    with open(path) as f:
        names = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return names, data


def cols(names, data, prefix, n):
    idx = [names.index(f"{prefix}_{k}") for k in range(n)] if n > 1 else [names.index(prefix)]
    return data[:, idx] if n > 1 else data[:, idx[0]]


def main(run_dir):
    sn, s = load_csv(os.path.join(run_dir, "thor", "state_1khz.csv"))
    if s.shape[0] == 0 or s.shape[1] < 2:
        print(f"join_run: no 1 kHz log in {run_dir}/thor; skipping")
        return
    cn, c = load_csv(os.path.join(run_dir, "thor", "command_1khz.csv"))
    _, sent = load_csv(os.path.join(run_dir, "player", "sent.csv"))
    with open(os.path.join(run_dir, "player", "run.json")) as f:
        run = json.load(f)

    s_key = np.round(cols(sn, s, "robot_time", 1) * 1000).astype(np.int64)
    c_key = np.round(cols(cn, c, "robot_time", 1) * 1000).astype(np.int64)
    resolution_ok = len(np.unique(s_key)) > 0.9 * len(s_key)
    if not resolution_ok:
        raise SystemExit("robot_time in the state log is too coarse to join (logger precision fix missing?)")
    common, si, ci = np.intersect1d(s_key, c_key, return_indices=True)
    order = np.argsort(common)
    si, ci = si[order], ci[order]

    t = (common[order] - common[order][0]) / 1000.0
    j = {
        "t": t,
        "robot_time": cols(sn, s, "robot_time", 1)[si],
        "msg_id": cols(cn, c, "msg_id", 1)[ci].astype(int),
        "q_target": cols(cn, c, "q_target", 7)[ci],
        "tau_pd": cols(cn, c, "tau_pd", 7)[ci],
        "tau_sent": cols(cn, c, "tau_sent", 7)[ci],
    }
    for f in ["q", "q_d", "dq", "tau_J", "tau_J_d", "dtau_J", "theta", "dtheta", "tau_ext_hat_filtered"]:
        j[f] = cols(sn, s, f, 7)[si]
    for f, n in [("joint_contact", 7), ("joint_collision", 7), ("current_errors", 37), ("last_motion_errors", 37)]:
        j[f] = cols(sn, s, f, n)[si]
    j["control_command_success_rate"] = cols(sn, s, "control_command_success_rate", 1)[si]
    np.savez_compressed(os.path.join(run_dir, "joined_1khz.npz"), **j)

    streamed = j["msg_id"] >= 0
    err = j["q"][streamed] - j["q_target"][streamed]
    sat = np.abs(j["tau_pd"] - j["tau_sent"]) > 1e-6
    dt = np.diff(j["robot_time"])
    # relative apply latency: first control step using msg i vs its send time (constant offset removed)
    sent_ids = sent[:, 0].astype(int)
    first_step = {}
    for rt, mid in zip(j["robot_time"], j["msg_id"]):
        if mid >= 0 and mid not in first_step:
            first_step[mid] = rt
    ids = np.array([i for i in sent_ids if i in first_step])
    rel = np.array([first_step[i] for i in ids]) - sent[ids, 1]
    rel -= rel.min() if len(rel) else 0
    # How far the target in use lagged the newest sent target because of skipped messages.
    q_sent = sent[:, 3:10]
    skip_err, last = 0.0, None
    for i in range(len(q_sent)):
        if i in first_step:
            last = i
        elif last is not None:
            skip_err = max(skip_err, float(np.abs(q_sent[i] - q_sent[last]).max()))
    moving = np.flatnonzero(np.ptp(j["q_target"][streamed], axis=0) > 1e-6) if streamed.any() else np.array([], int)

    summary = {
        "profile": run.get("profile"),
        "result": run.get("result"),
        "joined_rows": int(len(t)),
        "state_rows": int(len(s)),
        "command_rows": int(len(c)),
        "duration_s": float(t[-1]) if len(t) else 0.0,
        "control_dt_ms": {
            "median": float(np.median(dt) * 1e3),
            "max": float(dt.max() * 1e3),
            "gaps_over_1.5ms": int(np.sum(dt > 0.0015)),
        },
        "msgs": {
            "sent": int(len(sent_ids)),
            "applied": int(len(first_step)),
            "never_applied": int(len(set(sent_ids) - set(first_step))),
            "max_target_error_from_skips_rad": skip_err,
        },
        "apply_latency_jitter_ms": {
            "p50": float(np.percentile(rel, 50) * 1e3) if len(rel) else None,
            "p95": float(np.percentile(rel, 95) * 1e3) if len(rel) else None,
            "max": float(rel.max() * 1e3) if len(rel) else None,
        },
        "active_joints": [int(k + 1) for k in moving],
        "tracking_rmse_rad": np.sqrt(np.mean(err**2, axis=0)).round(6).tolist(),
        "tracking_max_abs_rad": np.abs(err).max(axis=0).round(6).tolist(),
        "torque_saturated_fraction": sat.mean(axis=0).round(4).tolist(),
        "max_abs_tau_sent": np.abs(j["tau_sent"]).max(axis=0).round(3).tolist(),
        "any_joint_contact": bool(j["joint_contact"].any()),
        "any_joint_collision": bool(j["joint_collision"].any()),
        "any_current_error": bool(j["current_errors"].any()),
        "min_control_command_success_rate": float(j["control_command_success_rate"].min()),
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        show = moving if len(moving) else [6]
        fig, ax = plt.subplots(len(show) + 1, 1, figsize=(11, 2.6 * (len(show) + 1)), sharex=True)
        ax = np.atleast_1d(ax)
        for a, k in zip(ax, show):
            a.plot(t, j["q_target"][:, k], label=f"J{k + 1} target (in use)")
            a.plot(t, j["q"][:, k], label=f"J{k + 1} measured", alpha=0.8)
            a.set_ylabel("rad")
            a.legend(loc="upper right")
        for k in range(7):
            ax[-1].plot(t, j["tau_sent"][:, k], label=f"J{k + 1}")
        ax[-1].set_ylabel("tau_sent (Nm)")
        ax[-1].set_xlabel("time since first streamed step (s)")
        ax[-1].legend(ncol=7, fontsize=7, loc="upper right")
        fig.suptitle(f"{run.get('profile')}  ({run.get('result')})")
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, "tracking.png"), dpi=110)
    except Exception as exc:  # plotting is optional
        print(f"plot skipped: {exc}")


if __name__ == "__main__":
    main(sys.argv[1])
