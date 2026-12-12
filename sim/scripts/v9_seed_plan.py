#!/usr/bin/env python3
"""Seed lists for v9 step 6's reset episodes (generate_truss.py --reset-at-stalk). Plain python3, no env, from sim/:
    python3 scripts/v9_seed_plan.py --crate 20 --near 10 --out seed_plan_v9/dry.jsonl          # a list, no quota
    python3 scripts/v9_seed_plan.py --episodes 25 --out seed_plan_v9/p00.jsonl                 # one part of 25
    python3 scripts/v9_seed_plan.py --episodes 25 --crate 19 --near 14 --out seed_plan_v9/p01.jsonl   # seeds per half given
Seeds come from dataset v6's census (seed_plan_v6/census.jsonl: fresh scenes built in the dataset's world) minus
every seed a recording plan already lists (seed_plan_v6/p*.jsonl, seed_plan_v7/*.jsonl, seed_plan_v9/p*.jsonl) and
the held-out lists. A dry-run list (seed_plan_v9/dry*.jsonl) stores nothing, so its scenes stay free for a recording.
The plan's row split: about 65 % of the kept episodes in the crate half of the row (cut point x >= 300 mm,
research_notes/Policy generalisation and recovery/data_coverage_quality.md, "Row split for F and G"). A part gets a
{"quota_half": ...} line (generate_truss.read_seed_plan) and OVERSUPPLY seeds per episode, the two halves in turn.
⚠️ The census is short of crate-half scenes: 339 unused on 2026-12-09, v6 and v7 took most. A full recording needs a
new census of fresh seeds first (base_grid.py --build-only) or more than one reset per scene (--reset-draws).
"""
import argparse
import glob
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent
HALF_X_MM = 300.0              # generate_truss.HALF_X_M
CRATE_SHARE = 0.65             # the plan's "about 65 % of targets at x >= 300 mm"
OVERSUPPLY = 2.5               # seeds listed per episode wanted; v7's wobble kept 300 of 567 tried scenes


def seeds_in(paths):
    out = set()
    for p in paths:
        for line in open(p):
            line = line.strip()
            if line.startswith("{"):
                r = json.loads(line)
                if "seed" in r:
                    out.add(int(r["seed"]))
            elif line:
                out.add(int(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=0, help="a part: this many kept episodes, with a quota per half")
    ap.add_argument("--crate", type=int, default=0,
                    help="a plain list: this many crate-half seeds ... (with --episodes: the crate-half seeds listed)")
    ap.add_argument("--near", type=int, default=0,
                    help="... and this many near-half seeds (no quota line; with --episodes: the near-half seeds listed)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    used = seeds_in(glob.glob(str(HERE / "seed_plan_v6" / "p*.jsonl"))
                    + glob.glob(str(HERE / "seed_plan_v7" / "*.jsonl"))
                    + glob.glob(str(HERE / "seed_plan_v9" / "p*.jsonl")) + glob.glob(str(HERE / "heldout*.jsonl")))
    pool = {"crate": [], "near": []}
    for line in open(HERE / "seed_plan_v6" / "census.jsonl"):
        r = json.loads(line)
        if r.get("target") and r["seed"] not in used:
            pool["crate" if r["cut_mm"][0] >= HALF_X_MM else "near"].append(r["seed"])
    lines = []
    if a.episodes:
        n_crate = round(CRATE_SHARE * a.episodes)
        want = {"crate": round(n_crate * OVERSUPPLY), "near": round((a.episodes - n_crate) * OVERSUPPLY)}
        if a.crate or a.near:
            # 2026-12-12 (K7's yes to the recording, two offsets per scene): the seeds listed per half are given, because
            # a scene then yields up to 2 kept clips and OVERSUPPLY per episode would list more crate-half seeds than
            # the census has left (339 unused on 2026-12-09). Seeds listed and never tried are lost to later parts.
            want = {"crate": a.crate, "near": a.near}
        lines.append(json.dumps({"quota_half": {"crate": n_crate, "near": a.episodes - n_crate}}))
    else:
        want = {"crate": a.crate, "near": a.near}
    take = {h: pool[h][:want[h]] for h in pool}
    for h in pool:
        if len(take[h]) < want[h]:
            print(f"⚠️ only {len(take[h])} unused {h}-half seeds, wanted {want[h]}")
    # the two halves in turn, in proportion, so a short run still sees both
    i = {"crate": 0, "near": 0}
    total = len(take["crate"]) + len(take["near"])
    for k in range(total):
        h = "crate" if i["crate"] * total <= k * len(take["crate"]) and i["crate"] < len(take["crate"]) else "near"
        if i[h] >= len(take[h]):
            h = "near" if h == "crate" else "crate"
        lines.append(json.dumps({"seed": take[h][i[h]], "half": h}))
        i[h] += 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n")
    print(f"{a.out}: {i['crate']} crate-half + {i['near']} near-half seeds (unused left after this: "
          f"{len(pool['crate']) - i['crate']} crate, {len(pool['near']) - i['near']} near)")


if __name__ == "__main__":
    main()
