#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Capture all policy-speed profiles (../policy_speed_motions): preflight, then HOME -> start -> profile -> HOME per run.

Rerunning the same --session resumes; it stops at the first problem.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_profile import CONTAINER, DATA, ROS_ENV, ROS_SRC, THOR, docker, sh  # noqa: E402
from run_suite import problems  # noqa: E402
from walls import HOME, link_frames, wall_clearance  # noqa: E402

PROFILES = os.path.join(HERE, "..", "policy_speed_motions")
GOTO_SPEED = 0.15  # rad/s, as player.py

# Within 12 mm of franka-interface's walls; run last. j2/j6 start inside frankapy's wall boxes.
WALL_CHIRPS = {"j1_task_range_linear_chirp", "j2_task_range_linear_chirp", "j6_task_range_linear_chirp"}
SKIP_FRANKAPY_GOAL_CHECK = {"j2_task_range_linear_chirp", "j6_task_range_linear_chirp"}
ORDER = [
    "gear_mesh_small_env016_recorded_timing",
    "dsub_env038_recorded_timing",
    "rod_insert_12mm_env006_recorded_timing",
    "rj45_env043_recorded_timing",
    "gear_mesh_small_env016_slower_path",
    "dsub_env038_slower_path",
    "rod_insert_12mm_env006_slower_path",
    "rj45_env043_slower_path",
    "j5_gear_08hz_higher",
    "j5_gear_12hz_higher",
    "j5_rj45_08hz_higher",
    "j5_rj45_12hz_higher",
    "j1_gear_reversal_long",
    "j3_gear_reversal_long",
    "j5_gear_reversal_long",
    "j3_task_range_linear_chirp",
    "j4_task_range_linear_chirp",
    "j5_task_range_linear_chirp",
    "j7_task_range_linear_chirp",
    "j1_task_range_linear_chirp",
    "j2_task_range_linear_chirp",
    "j6_task_range_linear_chirp",
]
MODES = {
    0: "other",
    1: "idle (ready)",
    2: "move",
    3: "guiding",
    4: "reflex",
    5: "user stopped (e-stop)",
    6: "automatic error recovery",
}
RECOVERY = """
Nothing is moving now (the controller stopped the skill). To continue:
  1. Clear the cause in Desk (https://172.16.0.2): release the e-stop, unlock the joints, activate FCI (blue).
  2. ./thor_restart.sh
  3. python run_policy_speed_session.py --preflight-only
  4. Rerun the same command (same --session); finished runs are skipped.
  If one profile keeps failing, leave it out with --only <the others> and note it for Patrick/Elena.
"""


def plan(a):
    manifest = json.load(open(os.path.join(PROFILES, "manifest.json")))
    by_name = {os.path.basename(p["file"])[:-4]: p for p in manifest["profiles"]}
    missing = set(by_name) - set(ORDER)
    if missing:
        raise SystemExit(f"manifest profiles without a place in ORDER: {sorted(missing)}")
    todo = []
    for name in ORDER:
        if (a.skip_wall_chirps and name in WALL_CHIRPS) or (a.only and name not in a.only):
            continue
        prof = by_name[name]
        d = np.loadtxt(os.path.join(PROFILES, prof["file"]), delimiter=",", skiprows=1)
        q = d[:, 1:8]
        moves = sum(max(5.0, float(np.max(np.abs(x - HOME))) / GOTO_SPEED) for x in (q[0], q[-1]))
        reps = a.repeats if a.repeats is not None else int(prof.get("repeats", 3))
        todo.append(
            {
                "name": name,
                "profile": prof["file"][:-4],
                "duration": float(d[-1, 0]),
                "repeats": reps,
                "est_s": reps * (float(d[-1, 0]) + moves + 20.0),
            }
        )
    return todo


def preflight():
    """Read-only checks. Returns (ok, report)."""
    rep, ok = {}, True
    try:
        sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", THOR, "true"])
        pane = sh(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                THOR,
                "docker exec franka-interface tmux capture-pane -p -t 0:0.1 | grep -v '^$' | tail -6",
            ]
        )
    except subprocess.CalledProcessError as exc:
        return False, {"control_pc": THOR, "error": (exc.stderr or "")[-300:], "fix": f"cannot reach {THOR} over ssh"}
    flat = pane.replace("\n", "")
    rep["franka_interface_tail"] = pane.strip().replace("\n", " | ")
    if "FCI" in flat and "refused" in flat:
        ok = False
        rep["fix"] = "FCI is off: activate FCI in Desk (https://172.16.0.2), then ./thor_restart.sh"
    sh(docker(["cp", os.path.join(HERE, "preflight_state.py"), f"{CONTAINER}:/tmp/preflight_state.py"]))
    out = sh(docker(["exec"] + ROS_ENV + [CONTAINER, "bash", "-c", f"{ROS_SRC}; python /tmp/preflight_state.py"]))
    st = json.loads(out.strip().splitlines()[-1])
    rep["robot"] = {k: st.get(k) for k in ("live", "messages", "robot_mode", "errors", "gripper", "gripper_width_m")}
    checks = [
        (
            not st.get("live"),
            "robot state is not live (robot_time frozen or no messages): fix Desk, then ./thor_restart.sh",
        ),
        (
            st.get("live") and st.get("robot_mode") != 1,
            f"robot mode is {MODES.get(st.get('robot_mode'))}; it must be idle (blue)",
        ),
        (bool(st.get("errors")), f"robot errors {st.get('errors')}: clear them in Desk, then ./thor_restart.sh"),
        (not st.get("gripper"), "gripper node is not publishing: ./thor_restart.sh (pane 3 is the gripper)"),
    ]
    for bad, fix in checks:
        if bad:
            ok = False
            rep.setdefault("fix", fix)
    if st.get("q"):
        q = np.array(st["q"])
        c, where = wall_clearance(q)
        rep["wall_clearance_mm"] = round(c * 1e3, 1)
        rep["distance_from_home_rad"] = round(float(np.max(np.abs(q - HOME))), 3)
        rep["flange_z_m"] = round(float(link_frames(q)[7][2, 3]), 3)
        if c < 0.03:
            ok = False
            rep.setdefault(
                "fix",
                f"arm is {c * 1e3:.0f} mm from a franka-interface wall ({where}): hand-guide it toward the middle "
                "of the table first",
            )
    return ok, rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="policy_speed_" + datetime.date.today().strftime("%Y%m%d"))
    p.add_argument("--only", nargs="*", help="profile names (no split, no .csv)")
    p.add_argument("--repeats", type=int, help="override the manifest's repeats")
    p.add_argument("--skip-wall-chirps", action="store_true", help="leave out the j1/j2/j6 task-range chirps")
    p.add_argument("--yes-each", action="store_true", help="no per-profile Enter prompt after the first confirmation")
    p.add_argument(
        "--operator-confirmed",
        default="",
        metavar="WHO",
        help="skip the typed 'yes'; records who confirmed",
    )
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()

    todo = plan(a)
    print(
        f"session {a.session}: {len(todo)} profiles, {sum(t['repeats'] for t in todo)} runs, "
        f"~{sum(t['est_s'] for t in todo) / 60:.0f} min"
    )
    for t in todo:
        print(f"  {t['profile']:48s} {t['duration']:5.1f} s x{t['repeats']}")
    if a.list:
        return

    ok, rep = preflight()
    print("preflight:", json.dumps(rep, indent=1))
    if not ok:
        sys.exit("preflight FAILED: " + rep.get("fix", "see above"))
    if a.preflight_only:
        print("preflight OK")
        return

    print(
        "\nBefore any motion, confirm ALL of these:\n"
        "  - the NIST board and loose objects are off the table in front of the robot (board-free setup)\n"
        "  - nobody is inside the robot's reach\n"
        "  - you are holding the e-stop and will stay at it for the whole session\n"
        "  - the arm first moves slowly to HOME from where it is now"
    )
    if a.operator_confirmed:
        print(f"Confirmed outside this terminal by: {a.operator_confirmed}")
    elif input("Type 'yes' to start: ").strip().lower() != "yes":
        sys.exit("not confirmed; nothing moved")

    session_dir = os.path.join(DATA, a.session)
    os.makedirs(session_dir, exist_ok=True)
    log_path = os.path.join(session_dir, "session_log.jsonl")
    for t in todo:
        if t["name"] in WALL_CHIRPS:
            print(
                "  note: this chirp runs 12 mm inside franka-interface's wall threshold. A wall stop is a safe halt;"
                " recover and continue (or add --skip-wall-chirps)."
            )
        if not a.yes_each:
            r = input(
                f"\nnext: {t['profile']} ({t['duration']:.1f} s x{t['repeats']}). Enter = run, s = skip, q = quit: "
            )
            if r.strip().lower() == "q":
                break
            if r.strip().lower() == "s":
                continue
        for rep_i in range(t["repeats"]):
            run = f"{t['name']}_r{rep_i}"
            run_dir = os.path.join(session_dir, run)
            summary_path = os.path.join(run_dir, "summary.json")
            if os.path.exists(summary_path) and not problems(json.load(open(summary_path))):
                print(f"  {run}: already done")
                continue
            if os.path.exists(run_dir):
                os.rename(run_dir, run_dir + "_aborted_" + time.strftime("%H%M%S"))
            t0 = time.time()
            cmd = [
                sys.executable,
                os.path.join(HERE, "run_profile.py"),
                "--profiles-dir",
                PROFILES,
                "--profile",
                t["profile"],
                "--session",
                a.session,
                "--repeat",
                str(rep_i),
                "--goto-start",
                "--via-home",
            ] + (["--ignore-virtual-walls"] if t["name"] in SKIP_FRANKAPY_GOAL_CHECK else [])
            proc = subprocess.run(cmd, text=True, capture_output=True)
            try:
                summary = json.load(open(summary_path))
            except FileNotFoundError:
                summary = {"result": f"no summary (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-600:]}"}
            issues = problems(summary)
            rmse = summary.get("tracking_rmse_rad") or []
            rec = {
                "run": run,
                "seconds": round(time.time() - t0, 1),
                "issues": issues,
                "rmse_mrad": [round(x * 1e3, 1) for x in rmse],
                "max_tau": summary.get("max_abs_tau_sent"),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            status = "OK" if not issues else "STOP: " + "; ".join(issues)
            print(f"  {run:48s} {rec['seconds']:5.1f} s  {status}", flush=True)
            if issues:
                print(proc.stdout[-1500:], proc.stderr[-1500:], sep="\n")
                sys.exit(RECOVERY)

    tar = os.path.join(DATA, f"franka_sysid_{a.session}.tar")
    subprocess.run(
        ["tar", "--exclude=state_1khz.csv", "--exclude=command_1khz.csv", "-cf", tar, "-C", DATA, a.session],
        check=True,
    )
    print(
        f"\ndone: {session_dir}\npackaged: {tar} ({os.path.getsize(tar) / 1e6:.0f} MB); upload it and send the link to Elena"
    )


if __name__ == "__main__":
    main()
