#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the arm sysid suite in Elena's README order; stop at the first problem.

Usage: run_suite.py --session s002 --repeats 1 [--only j1_slow_reversal ...] [--start-at NAME]
Each run starts at HOME (every profile starts and ends there). After a clean run the local raw CSVs
are removed (joined_1khz.npz keeps the joined 1 kHz data; raw extracts stay on Thor in ~/sysid_runs).
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
J = range(1, 8)
ORDER = (
    [f"fit/j{k}_slow_reversal" for k in J]
    + [f"fit/j{k}_{kind}" for k in J for kind in ("gravity_hold", "transient")]
    + [f"fit/j{k}_{kind}" for k in J for kind in ("multisine", "chirp")]
    + ["fit/coupled_j1_j2", "fit/coupled_j2_j4", "fit/coupled_j4_j6", "fit/coupled_j5_j7", "fit/arm_multiaxis"]
    + [
        f"heldout/{n}"
        for n in (
            "shoulder_pair",
            "elbow_wrist",
            "wrist_pair",
            "diagonal",
            "all_joints",
            "elbow_reversal",
            "shoulder_hold",
        )
    ]
)


def problems(summary):
    out = []
    if summary.get("result") != "complete":
        out.append(f"result={summary.get('result')}")
    for k in ("any_joint_contact", "any_joint_collision", "any_current_error"):
        if summary.get(k):
            out.append(k)
    # Targets can be superseded before the controller reads them (bunched ROS delivery, or the
    # shared buffer busy that 1 ms step; more frequent when franka-thor is loaded). The applied
    # target is logged, so the data stays exact; stop only if the skips shifted the target
    # materially or the link is clearly degraded.
    msgs = summary.get("msgs", {})
    if msgs.get("max_target_error_from_skips_rad", 0.0) > 0.015:
        out.append(f"skipped targets shifted the target by {msgs['max_target_error_from_skips_rad'] * 1e3:.1f} mrad")
    if msgs.get("never_applied", 0) > 0.10 * max(1, msgs.get("sent", 0)):
        out.append(f"{msgs['never_applied']} of {msgs.get('sent')} targets never applied")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--only", nargs="*")
    p.add_argument("--start-at")
    p.add_argument("--keep-raw", action="store_true")
    a = p.parse_args()

    order = [x for x in ORDER if not a.only or x.split("/")[1] in a.only]
    if a.start_at:
        order = order[[x.split("/")[1] for x in order].index(a.start_at) :]
    log_path = os.path.join(HERE, "data", a.session, "suite_log.jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"{len(order)} profiles x {a.repeats} repeats", flush=True)

    for r in range(a.repeats):
        for prof in order:
            name = prof.split("/")[1]
            run_dir = os.path.join(HERE, "data", a.session, f"{name}_r{r}")
            if os.path.exists(os.path.join(run_dir, "summary.json")):
                continue  # already captured (resume)
            t0 = time.time()
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(HERE, "run_profile.py"),
                    "--profile",
                    prof,
                    "--session",
                    a.session,
                    "--repeat",
                    str(r),
                    "--goto-start",
                ],
                text=True,
                capture_output=True,
            )
            summary = {}
            try:
                with open(os.path.join(run_dir, "summary.json")) as f:
                    summary = json.load(f)
            except FileNotFoundError:
                summary = {"result": f"no summary (rc={proc.returncode}): {proc.stderr[-400:]}"}
            issues = problems(summary)
            rec = {
                "profile": prof,
                "repeat": r,
                "seconds": round(time.time() - t0, 1),
                "issues": issues,
                "rmse": summary.get("tracking_rmse_rad"),
                "sat": summary.get("torque_saturated_fraction"),
                "max_tau": summary.get("max_abs_tau_sent"),
                "gaps": summary.get("control_dt_ms", {}).get("gaps_over_1.5ms"),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            act = summary.get("active_joints", [])
            rm = summary.get("tracking_rmse_rad") or []
            print(
                f"[r{r}] {name:22s} {rec['seconds']:5.1f}s  active {act}  "
                f"rmse(active) {[round(rm[k - 1], 4) for k in act] if rm else '-'}  "
                f"maxsat {max(rec['sat']) if rec['sat'] else '-'}  "
                f"{'OK' if not issues else 'STOP: ' + '; '.join(issues)}",
                flush=True,
            )
            if issues:
                sys.exit(1)
            if not a.keep_raw:
                for fn in ("state_1khz.csv", "command_1khz.csv"):
                    path = os.path.join(run_dir, "thor", fn)
                    if os.path.exists(path):
                        os.remove(path)


if __name__ == "__main__":
    main()
