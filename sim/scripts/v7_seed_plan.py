#!/usr/bin/env python3
"""Seed plans for dataset v7's wobble episodes (K7 2026-11-29: "about 300 of the wobbly episodes"; the trial part
p00 is seed_plan_v7/p00.jsonl). Plain python3, no env, from sim/:
    python3 scripts/v7_seed_plan.py --episodes 275 --first-part 1 --out seed_plan_v7          # p01.jsonl ... p11.jsonl
    python3 scripts/v7_seed_plan.py --episodes 275 --first-part 1 --dry                       # only the table
Seeds come from dataset v6's census (seed_plan_v6/census.jsonl: seed, target, cut_mm of fresh scenes built in the
dataset's world with the recording's scene generator) minus every seed a plan already lists (seed_plan_v6/p*.jsonl,
seed_plan_v7/*.jsonl) and the held-out lists. Unlike v6_seed_plan.py there are no old episodes to level against: the
new episodes go one at a time to the cell with the fewest so far, while the census still has MIN_SUPPLY seeds per
episode for it, so the cells end level where the supply allows (x2z2 has almost none left: v6 used them). Each
part gets a quota per cell (generate_truss.py --seeds reads it) and up to OVERSUPPLY seeds per episode, cells taking
turns. No nothing-ripe episodes (the wobble is at the stalk).
"""
import argparse
import collections
import glob
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent
STEM_X = (0.20, 0.48)          # truss_scene.STEM_X
BALANCE_BINS = 4               # generate_truss.BALANCE_BINS (cell_of: 4 parts along the row)
CELL_Z_EDGES = (0.20, 0.26)    # generate_truss.CELL_Z_EDGES
MIN_SUPPLY = 1.8               # as v6_seed_plan.py: the teacher keeps ~56 % of a cell's seeds at worst
OVERSUPPLY = 3.0               # as v6_seed_plan.py


def cell_of(cut_mm):
    """generate_truss.cell_of, from a census row's cut_mm (mm)."""
    x, z = cut_mm[0] / 1000, cut_mm[2] / 1000
    bx = min(BALANCE_BINS - 1, max(0, int((x - STEM_X[0]) / (STEM_X[1] - STEM_X[0]) * BALANCE_BINS)))
    return f"x{bx}z{sum(z >= e for e in CELL_Z_EDGES)}"


def seeds_in(paths):
    out = set()
    for p in paths:
        for line in open(p):
            r = json.loads(line) if line.strip().startswith("{") else {}
            if "seed" in r:
                out.add(int(r["seed"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=275)
    ap.add_argument("--part-size", type=int, default=25)
    ap.add_argument("--first-part", type=int, default=1)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    used = seeds_in(glob.glob(str(HERE / "seed_plan_v6" / "p*.jsonl")) + glob.glob(str(HERE / "seed_plan_v7" / "*.jsonl"))
                    + glob.glob(str(HERE / "heldout*.jsonl")))
    pool = collections.defaultdict(list)
    for line in open(HERE / "seed_plan_v6" / "census.jsonl"):
        r = json.loads(line)
        if r.get("target") and r["seed"] not in used:
            pool[cell_of(r["cut_mm"])].append(r["seed"])
    cells = sorted(pool)
    want = dict.fromkeys(cells, 0)
    for _ in range(a.episodes):
        free = [c for c in cells if len(pool[c]) >= MIN_SUPPLY * (want[c] + 1)]
        if not free:
            break
        want[min(free, key=lambda c: (want[c], c))] += 1
    n_parts = -(-a.episodes // a.part_size)
    print(f"{sum(want.values())} of {a.episodes} episodes planned over {n_parts} parts; per cell (free seeds):")
    print("  " + ", ".join(f"{c} {want[c]} ({len(pool[c])})" for c in cells))
    parts = [dict(quota=collections.Counter(), seeds=collections.defaultdict(list)) for _ in range(n_parts)]
    for c in sorted(cells, key=lambda c: want[c]):     # each episode to the emptiest part: parts end at part_size
        for _ in range(want[c]):
            best = min(parts, key=lambda p: (sum(p["quota"].values()), p["quota"][c]))
            best["quota"][c] += 1
    for c in cells:                                    # its seeds: the same supply per episode in every part
        per = min(OVERSUPPLY, len(pool[c]) / max(want[c], 1))
        for p in parts:
            take = int(p["quota"][c] * per)
            p["seeds"][c], pool[c] = pool[c][:take], pool[c][take:]
    for i, p in enumerate(parts):
        print(f"  p{a.first_part + i:02d}: quota {sum(p['quota'].values())}, seeds {sum(map(len, p['seeds'].values()))}")
    if a.dry or a.out is None:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(parts):
        rows, order = [], [c for c in cells if p["seeds"][c]]
        while any(p["seeds"][c] for c in order):       # cells taking turns
            for c in order:
                if p["seeds"][c]:
                    rows.append(dict(seed=p["seeds"][c].pop(0), cell=c, hold=False))
        with open(a.out / f"p{a.first_part + i:02d}.jsonl", "w") as f:
            f.write(json.dumps(dict(quota=dict(p["quota"]))) + "\n")
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"wrote {n_parts} plans to {a.out}")


if __name__ == "__main__":
    main()
