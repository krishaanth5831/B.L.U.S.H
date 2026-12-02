#!/usr/bin/env python3
"""Can the two fixed cameras see the cut point when the policy decides the close? (v7 20k failure analysis,
2026-12-01: the far half of the row fails 2.5x as often, and both fixed cameras stand at the house's left end, so a
far target lies behind the arm.) No policy runs and nothing is recorded: each traced scene is built again from its
seed (world crate23, layout rig base, rig trio, jaw v5, as the test), the arm is set to the joint positions the trace
logged at the policy's last look before the close (and, as controls, at the start and at the close), and rays go
from each lens ("high", "low") to the start frame's cut point and 4 mm above and below it. A point counts as seen
when its ray arrives (nothing hit more than VIS_TOL_M before it, camera_score.py's rule). The plants are as built:
whatever the arm had pushed by then is not in this model (a small error near the stalk).
    python sim/scripts/sightlines.py <trace.jsonl>... --log <the same run's eval logs>... [--out sightlines.jsonl]
lerobot-mj4, outside the sandbox (EGL), as the eval jobs.
"""
import argparse
import collections
import glob
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # sim/
sys.path.insert(0, SIM)
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import expert  # noqa: E402
import truss_scene as ts  # noqa: E402

VIS_TOL_M = 0.005          # whatif/camera_score.py: arrives = nothing hit more than this before the point
GROUPS = np.array([1, 1, 1, 0, 0, 0], np.uint8)   # what a MuJoCo camera draws by default (camera_score.py)
AT_M = (-0.004, 0.0, 0.004)  # along z around the cut point (camera_score.STALK_AT_M is along the stalk; ~vertical)
CLOSE_CMD, OPEN_CMD = 20.0, 30.0   # eval_truss.PRE_CLOSE_CMD / PRE_CLOSE_OPEN

ap = argparse.ArgumentParser()
ap.add_argument("traces", nargs="+")
ap.add_argument("--log", nargs="+", required=True)
ap.add_argument("--n-action-steps", type=int, default=100)
ap.add_argument("--out", default=None)
a = ap.parse_args()

rows, frames = {}, collections.defaultdict(list)
for pat in a.log:
    for f in glob.glob(pat):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if not r.get("summary") and r.get("target"):
                    rows[r["seed"]] = r
for pat in a.traces:
    for f in glob.glob(pat):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                frames[r["seed"]].append(r)

from lerobot.utils.import_utils import register_third_party_plugins  # noqa: E402
register_third_party_plugins()
from lerobot_robot_so101_mujoco import SO101Mujoco, SO101MujocoConfig  # noqa: E402

ts.set_world("crate23")
rob = SO101Mujoco(SO101MujocoConfig(
    id="sim", seed=0, viewer=False, overlay="true_box", realtime=False, fps=expert.FPS, domain_rand=False,
    settle_s=1.0, snap_to_first_action=False, yolo_weights=None, state_log_dir=None, rig="trio", layout_rig="base",
    jaw="v5", layout_jaw=None))
rob.connect()


def bucket(r):
    if r["success"]:
        return "ok"
    if not r["cut"]:
        return "never cut"
    if r.get("in_crate_part"):
        return "spoiled"
    return "lost at the cut" if not r.get("held_05s") else "lost later"


def look_at(m, d, cam, pts):
    """per point: 'seen', 'arm' (an arm geom is hit first) or 'other' (plant, rig, ...)"""
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    o = d.cam_xpos[cid].copy()
    out = []
    for p in pts:
        v = p - o
        dist = float(np.linalg.norm(v))
        gid = np.array([-1], np.int32)
        h = mujoco.mj_ray(m, d, o, v / dist, GROUPS, 1, -1, gid)
        if h < 0 or h >= dist - VIS_TOL_M:
            out.append("seen")
        else:
            body = m.body(m.geom_bodyid[gid[0]]).name or ""
            HIT_NAMES[body] += 1
            out.append("arm" if body.startswith("arm/") else "other")
    return out


HIT_NAMES = collections.Counter()    # which bodies stop the rays (printed at the end: checks the arm/ test)


res = []
fo = open(a.out, "w") if a.out else None
for seed in sorted(frames):
    if seed not in rows:
        continue
    fr = sorted(frames[seed], key=lambda r: r["t"])
    close, was_open = None, False
    for i, r in enumerate(fr):
        if r.get("cut"):
            break
        if r["cmd_gripper"] >= OPEN_CMD:
            was_open = True
        elif was_open and r["cmd_gripper"] < CLOSE_CMD:
            close = i
            break
    if close is None:
        continue
    look = (close // a.n_action_steps) * a.n_action_steps
    rob.new_scene(seed, log=False)
    rob.get_observation()
    cut = np.asarray(rows[seed]["cut_xyz_mm"], float) / 1000.0
    pts = [cut + np.array([0.0, 0.0, dz]) for dz in AT_M]
    one = dict(seed=seed, bucket=bucket(rows[seed]), x=float(rows[seed]["cut_xyz_mm"][0]), look=look, close=close)
    for name, k in (("start", 0), ("look", look), ("close", close)):
        rob.d.qpos[rob.qidx] = rob.fm.norm_to_rad(np.asarray(fr[k]["q"], float))
        mujoco.mj_forward(rob.m, rob.d)
        for cam in ("high", "low"):
            v = look_at(rob.m, rob.d, cam, pts)
            one[f"{name}_{cam}"] = "seen" if "seen" in v else ("arm" if "arm" in v else "other")
    res.append(one)
    if fo:
        fo.write(json.dumps(one) + "\n")
        fo.flush()
    print(json.dumps(one), flush=True)

print(f"\n{len(res)} scenes; the cut point (or 4 mm above/below it) seen by a fixed camera, by moment:")
HALVES = (("near x<300", lambda d: d["x"] < 300), ("far x>=300", lambda d: d["x"] >= 300), ("all", lambda d: True))
for half, sel in HALVES:
    for b in ("ok", "fail"):
        h = [d for d in res if sel(d) and ((d["bucket"] == "ok") == (b == "ok"))]
        if not h:
            continue
        s = []
        for mom in ("start", "look", "close"):
            hi = sum(d[f"{mom}_high"] == "seen" for d in h)
            lo = sum(d[f"{mom}_low"] == "seen" for d in h)
            none = sum(d[f"{mom}_high"] != "seen" and d[f"{mom}_low"] != "seen" for d in h)
            arm = sum(d[f"{mom}_high"] == "arm" or d[f"{mom}_low"] == "arm" for d in h)
            s.append(f"{mom}: high {hi} low {lo} neither {none} arm-in-the-way {arm}")
        print(f"  {half:11s} {b:4s} n{len(h):3d} | " + " | ".join(s))
print("\nbodies that stopped a ray:", dict(HIT_NAMES.most_common(25)))
