#!/usr/bin/env python3
"""Does the jaw change a test scene? (K7 2026-11-29: "try the 20k policy with the new grippers".)

truss_scene.build decides which truss is ripe with the arm IN the model (truss_expert.approach_ok: a closing jaw
that only touches its stalk; _touching_arm: nothing hanging into the arm at the start pose), so the same seed can
give another target, or other plants, with the v6 jaw than with the v5 jaw every dataset and test list was made
with. Builds each listed seed twice, as eval_truss.py builds it (--world crate23, scene decided with the base rig's
bracket and shown with rig trio's), once per jaw, and writes one JSON line per seed: the ready trusses, the truss
names, and how far the settled fruit sit apart between the two builds.
    python whatif/jaw_scene_check.py ../sim/heldout_v5.jsonl --out ../outputs/notes/2026-11-29_day1/jaw_scene_check.jsonl
Run in the lerobot-mj4 env, from sim/ (needs no EGL: nothing is rendered).
"""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "plugin"))
import scene  # noqa: E402
import truss_scene as ts  # noqa: E402
from cameras import RIG_FIXED  # noqa: E402


def built(seed, jaw):
    # as so101_mujoco._build with rig="trio", layout_rig="base" (eval_truss.py --layout-rig base)
    m, d, info = ts.build(seed, mounts=RIG_FIXED["base"], show_mounts=RIG_FIXED["trio"], jaw=jaw)
    assert scene.jaw_of(m) == jaw, (seed, jaw, scene.jaw_of(m))
    fruit = {f["geom"]: d.geom_xpos[m.geom(f["geom"]).id].copy() for f in info["fruit"]}
    return info, fruit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds_from", type=pathlib.Path, help="a held-out list (rows with seed, kept)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--world", default="crate23")
    a = ap.parse_args()
    ts.set_world(a.world)
    rows = [json.loads(x) for x in a.seeds_from.read_text().splitlines() if x.strip()]
    seeds = [r["seed"] for r in rows if r.get("kept") is True and not r.get("hold")]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", buffering=1) as o:
        for s in seeds:
            i5, f5 = built(s, "v5")
            i6, f6 = built(s, "v6")
            names5 = [t["name"] for t in i5["trusses"]]
            names6 = [t["name"] for t in i6["trusses"]]
            common = sorted(set(f5) & set(f6))
            gap = max((float(np.linalg.norm(f5[g] - f6[g])) for g in common), default=float("nan"))
            row = dict(seed=s, ready_v5=[names5[k] for k in i5["ready"]], ready_v6=[names6[k] for k in i6["ready"]],
                       same_trusses=names5 == names6, same_fruit=sorted(f5) == sorted(f6),
                       fruit_gap_max_mm=round(gap * 1000, 2))
            row["same_scene"] = (row["ready_v5"] == row["ready_v6"] and row["same_trusses"] and row["same_fruit"])
            o.write(json.dumps(row) + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    main()
