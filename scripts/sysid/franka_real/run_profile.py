#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Host-side orchestration for one sysid capture (policy PC).

  1. note the byte offsets of franka-interface's 1 kHz logs on franka-thor
  2. run player.py in the frankapy_policy container (streams the profile)
  3. note the end offsets, cut that range out on Thor (thor_extract.py), copy it back
  4. join the 1 kHz state/command rows with the sent targets (join_run.py)

Usage: run_profile.py --profile fit/j7_slow_reversal --session s001 [--repeat 0] [--goto-start]
       run_profile.py --profiles-dir <dir> --profile task/<name> --session t001 --goto-start --task-replay
"""

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Installation-specific settings; defaults are the SRL Franka bench where the first capture ran.
PROFILES = os.environ.get("SYSID_PROFILES", os.path.join(HERE, "profiles_200hz"))  # generate_franka_profiles.py output
DATA = os.environ.get("SYSID_DATA", os.path.join(HERE, "data"))
THOR = os.environ.get("SYSID_CONTROL_PC", "franka-thor")  # ssh host running franka-interface
THOR_LOGS = os.environ.get("SYSID_CONTROL_PC_LOGS", "~/nv_srl_tutorials/franka_real_robot/logs")  # its --logdir
THOR_EXTRAS = os.environ.get("SYSID_CONTROL_PC_EXTRAS", "~/nv_srl_tutorials/franka_real_robot/robot_extras.conf")
THOR_TOOLS = "~/sysid_tools"
THOR_RUNS = "~/sysid_runs"
CONTAINER = os.environ.get("SYSID_CONTAINER", "frankapy_policy")  # frankapy container on this PC


def _ros_master():
    """$SYSID_ROS_MASTER_URI, else the first candidate with roscore listening (it has run on both PCs)."""
    if "SYSID_ROS_MASTER_URI" in os.environ:
        return os.environ["SYSID_ROS_MASTER_URI"]
    candidates = ["http://10.29.92.249:11311", "http://10.29.92.26:11311"]  # this policy PC, then Thor
    for uri in candidates:
        host, port = uri.split("//")[1].split(":")
        try:
            socket.create_connection((host, int(port)), timeout=0.5).close()
            return uri
        except OSError:
            pass
    return candidates[0]


ROS_ENV = [
    "-e",
    f"ROS_MASTER_URI={_ros_master()}",
    "-e",
    f"ROS_IP={os.environ.get('SYSID_ROS_IP', '10.29.92.249')}",
]
ROS_SRC = "source /opt/ros/noetic/setup.bash; source /root/catkin_ws/devel/setup.bash"


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout


def ssh(cmd):
    return sh(["ssh", "-o", "BatchMode=yes", THOR, cmd])


def docker(args):
    return ["sg", "docker", "-c", " ".join(shlex.quote(x) for x in ["docker"] + args)]


def thor_log_files():
    out = ssh(f"cd {THOR_LOGS} && ls robot_state_data_*.txt command_data_*.txt")

    def newest(prefix):
        names = [n for n in out.split() if n.startswith(prefix)]
        return max(names, key=lambda n: int(n[len(prefix) : -4]))

    return newest("robot_state_data_"), newest("command_data_")


def sizes(state, cmd):
    a, b = ssh(f"cd {THOR_LOGS} && stat -c %s {state} {cmd}").split()
    return int(a), int(b)


def read_extras_conf():
    """robot_extras.conf on the control PC (payload, torque bias, velocity cap, torque filter cutoff)."""
    try:
        return ssh(f"cat {THOR_EXTRAS} 2>/dev/null || echo '# no robot_extras.conf'")
    except subprocess.CalledProcessError as exc:
        return f"# could not read {THOR_EXTRAS}: {exc}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True, help="e.g. fit/j7_slow_reversal")
    p.add_argument("--session", required=True)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--goto-start", action="store_true")
    p.add_argument("--profiles-dir", default=PROFILES)
    p.add_argument("--task-replay", action="store_true", help="passed to player.py")
    p.add_argument("--ignore-virtual-walls", action="store_true", help="passed to player.py")
    p.add_argument("--via-home", action="store_true", help="passed to player.py")
    p.add_argument("--step-test", action="store_true", help="passed to player.py")
    p.add_argument("--k-gains", default="", help="passed to player.py (7 comma-separated values)")
    p.add_argument("--d-gains", default="", help="passed to player.py (7 comma-separated values)")
    a = p.parse_args()
    extras_conf = read_extras_conf()

    csv_path = os.path.join(a.profiles_dir, a.profile + ".csv")
    split, name = a.profile.split("/")
    run = f"{name}_r{a.repeat}"
    run_dir = os.path.join(DATA, a.session, run)
    if os.path.exists(run_dir):
        raise SystemExit(f"{run_dir} exists")
    os.makedirs(run_dir)

    ssh(f"mkdir -p {THOR_TOOLS} {THOR_RUNS}")
    sh(["scp", "-q", os.path.join(HERE, "thor_extract.py"), f"{THOR}:{THOR_TOOLS}/thor_extract.py"])
    state_f, cmd_f = thor_log_files()
    s0, c0 = sizes(state_f, cmd_f)

    tmp = f"/tmp/sysid_{a.session}_{run}"
    sh(docker(["cp", csv_path, f"{CONTAINER}:/tmp/profile_{run}.csv"]))
    sh(docker(["cp", os.path.join(HERE, "player.py"), f"{CONTAINER}:/tmp/player.py"]))
    player = (
        f"{ROS_SRC}; rm -rf {tmp}; python /tmp/player.py --profile /tmp/profile_{run}.csv "
        f"--split {split} --repeat {a.repeat} --out {tmp}"
        + (" --goto-start" if a.goto_start else "")
        + (" --task-replay" if a.task_replay else "")
        + (" --ignore-virtual-walls" if a.ignore_virtual_walls else "")
        + (" --via-home" if a.via_home else "")
        + (" --step-test" if a.step_test else "")
        + (f" --k-gains {shlex.quote(a.k_gains)}" if a.k_gains else "")
        + (f" --d-gains {shlex.quote(a.d_gains)}" if a.d_gains else "")
    )
    t_start = time.time()
    proc = subprocess.run(
        docker(["exec"] + ROS_ENV + [CONTAINER, "bash", "-c", player]), text=True, capture_output=True
    )
    print(proc.stdout[-2000:], proc.stderr[-2000:], sep="\n", flush=True)
    time.sleep(1.5)  # franka-interface flushes its log buffers every 100 ms
    s1, c1 = sizes(state_f, cmd_f)
    sh(docker(["cp", f"{CONTAINER}:{tmp}", os.path.join(run_dir, "player")]))

    thor_out = f"{THOR_RUNS}/{a.session}/{run}"
    # An earlier aborted attempt may have left this folder; keep it, renamed, rather than fail.
    ssh(
        f"mkdir -p {THOR_RUNS}/{a.session} && "
        f"if [ -e {thor_out} ]; then mv {thor_out} {thor_out}.prev_$(date +%H%M%S); fi && "
        f"python3 -I {THOR_TOOLS}/thor_extract.py "
        f"--state-file {THOR_LOGS}/{state_f} --cmd-file {THOR_LOGS}/{cmd_f} "
        f"--state-range {s0} {s1} --cmd-range {c0} {c1} --out {thor_out}"
    )
    sh(["scp", "-q", "-r", f"{THOR}:{thor_out}", os.path.join(run_dir, "thor")])

    info = {
        "profile": a.profile,
        "profiles_dir": a.profiles_dir,
        "task_replay": a.task_replay,
        "via_home": a.via_home,
        "step_test": a.step_test,
        "k_gains": a.k_gains or "default",
        "d_gains": a.d_gains or "default",
        "session": a.session,
        "repeat": a.repeat,
        "run_dir": run_dir,
        "thor_state_file": state_f,
        "thor_cmd_file": cmd_f,
        "state_range": [s0, s1],
        "cmd_range": [c0, c1],
        "host_start_wall": t_start,
        "player_returncode": proc.returncode,
        "robot_extras_conf": extras_conf,
    }
    with open(os.path.join(run_dir, "capture.json"), "w") as f:
        json.dump(info, f, indent=1)
    subprocess.run([sys.executable, os.path.join(HERE, "join_run.py"), run_dir], check=False)
    if proc.returncode != 0:
        raise SystemExit(f"player failed (rc={proc.returncode}); data kept in {run_dir}")


if __name__ == "__main__":
    main()
