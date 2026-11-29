#!/usr/bin/env python3
"""Does the policy go where the target cue says? (Day 2, 2026-11-29, outputs/notes/2026-11-29_day2/PREDICTIONS.md 4:
the cue moved 30 px right on the high camera with eval_truss.py --cue-shift 30 0 --cue-shift-what numbers|overlay|both.)
Run in the lerobot-mj4 env, from sim/ (builds each scene once to place the camera's pixels in the world; renders nothing):
    python scripts/cue_follow.py --base "<glob of the unshifted run>" --floor "<glob of another unshifted run>"... \
        --shifted both="<glob>" numbers="<glob>" overlay="<glob>"
Per scene: what 30 px right on the high camera means at the target's cut point (the smallest world move that shifts
its pixel by (DU, DV): a direction and a length in mm), and how far the jaw's position at the close (aim_close.jaw_mm,
the frame the gripper command first fell below 10) moved ALONG that direction against the base run. The floor: the same
signed number between two unshifted runs (an unsigned distance is > 0 between any two runs: GPU flips, Day 1 rerun noise).
"""
import argparse
import glob
import json
import pathlib
import statistics as st
import sys

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "plugin"))
import truss_scene as ts  # noqa: E402
from cameras import CAM_IN_MODEL, RIG_FIXED  # noqa: E402
from lens import LENSES  # noqa: E402

CAM = "high"                 # cameras.RIG_CAMERAS["trio"][0]: the camera that carries the box + cross
FD_M = 0.002                 # finite-difference step for the pixel Jacobian (2 mm; the lens is smooth at this scale)


def rows(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            r = json.loads(line) if line.strip() else {}
            if "seed" in r and not r.get("hold") and not r.get("summary"):
                out[r["seed"]] = r
    return out


def pixel(m, d, p):
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAM_IN_MODEL[CAM])
    R = d.cam_xmat[cid].reshape(3, 3)
    c = (np.atleast_2d(p) - d.cam_xpos[cid]) @ R
    return LENSES[CAM].project(np.c_[c[:, 0], -c[:, 1], -c[:, 2]])[0]   # as cameras.SimCameras.project


def world_move(seed, target, du, dv):
    """The smallest world move (m) of the target's cut point that moves its pixel on CAM by (du, dv)."""
    m, d, info = ts.build(seed, mounts=RIG_FIXED["base"], show_mounts=RIG_FIXED["trio"], jaw="v5")  # as eval_truss
    t = next(t for t in info["trusses"] if t["name"] == target)
    p, _ = ts.cut_target_now(t, d, m, 0.5)        # the plugin's cut_u at the start frame (so101_mujoco.cut_u = 0.5)
    p = np.asarray(p, float)
    J = np.stack([(pixel(m, d, p + FD_M * e) - pixel(m, d, p - FD_M * e)) / (2 * FD_M) for e in np.eye(3)], 1)  # 2x3
    return J.T @ np.linalg.solve(J @ J.T, np.array([du, dv], float)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="glob of the unshifted run the shifts are compared with")
    ap.add_argument("--floor", nargs="+", default=[], help="globs of other unshifted runs (the noise floor)")
    ap.add_argument("--shifted", nargs="+", required=True, help='label="glob" per shifted run')
    ap.add_argument("--shift", type=float, nargs=2, default=(30.0, 0.0), metavar=("DU", "DV"))
    ap.add_argument("--world", default="crate23")
    a = ap.parse_args()
    ts.set_world(a.world)
    base = rows(a.base)
    runs = [(f"floor{i}", rows(g)) for i, g in enumerate(a.floor)]
    runs += [tuple(s.split("=", 1)) for s in a.shifted]
    runs = [(lab, rows(g) if isinstance(g, str) else g) for lab, g in runs]
    seeds = sorted(set(base).intersection(*(set(r) for _, r in runs)))
    print(f"scenes in every run: {len(seeds)}")
    moves = {}
    for s in seeds:
        w, _ = world_move(s, base[s]["target"], *a.shift)
        moves[s] = w
    lens_mm = [float(np.linalg.norm(w)) * 1000 for w in moves.values()]
    dirs = np.array([w / np.linalg.norm(w) for w in moves.values()])
    print(f"what {a.shift[0]:g},{a.shift[1]:g} px means at the cut point: median {st.median(lens_mm):.1f} mm "
          f"(range {min(lens_mm):.1f}-{max(lens_mm):.1f}); mean direction (world x, y, z) "
          f"{np.round(dirs.mean(0) / np.linalg.norm(dirs.mean(0)), 2).tolist()}")
    print("| Run | Scenes with a close in both | Jaw moved along the cue's direction, median (mm) | mean (mm) | "
          "share of the 30 px move | sideways/other, median |mm| | Success (new rule) | Success, base, same scenes |")
    print("|---|---|---|---|---|---|---|---|")
    for lab, r in runs:
        along, other, frac = [], [], []
        for s in seeds:
            if not (r[s].get("aim_close") and base[s].get("aim_close")):
                continue
            dj = (np.asarray(r[s]["aim_close"]["jaw_mm"]) - np.asarray(base[s]["aim_close"]["jaw_mm"])) / 1000
            u = moves[s] / np.linalg.norm(moves[s])
            a_ = float(dj @ u)
            along.append(a_ * 1000)
            other.append(float(np.linalg.norm(dj - a_ * u)) * 1000)
            frac.append(a_ / float(np.linalg.norm(moves[s])))
        print(f"| {lab} | {len(along)} | {st.median(along):+.1f} | {st.mean(along):+.1f} | {st.median(frac):+.2f} | "
              f"{st.median(other):.1f} | {sum(r[s]['success'] for s in seeds)}/{len(seeds)} | "
              f"{sum(base[s]['success'] for s in seeds)}/{len(seeds)} |")


if __name__ == "__main__":
    main()
