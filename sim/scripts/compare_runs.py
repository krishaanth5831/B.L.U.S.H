#!/usr/bin/env python3
"""Compare test runs scene by scene, each run given as one or more eval_truss.py logs (a 100-scene test split over
workers is three logs). Plain python3, no env. Day 1 of 2026-11-29 (K7: the 20k policy on the v6 jaw, the blend).
    python3 sim/scripts/compare_runs.py base="outputs/eval/act_teacher_v6b64_020000_20261129_115145_*.jsonl" \
        jaw_v6="outputs/notes/2026-11-29_day1/logs/jaw_v6/*.jsonl" [--subset dropped.jsonl] [--subset-of base]
The FIRST run is the baseline. Prints per run: success, cut, lost at the cut (cut, stalk not in the jaw 0.5 s
later), cut + held but not in the crate, in the crate with fruit off; then each run against the baseline scene by
scene (only-base / only-run, exact two-sided sign test). --subset-of base picks the scenes the baseline cut but did
not deliver ("the 20 dropped"); --subset a jsonl of seeds.
"""
import argparse
import glob
import json
import math


def load(pattern):
    rows = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            r = json.loads(line) if line.strip() else {}
            if "seed" in r and not r.get("hold") and not r.get("summary"):
                rows[r["seed"]] = r
    return rows


def sign_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def funnel(rows, seeds):
    rs = [rows[s] for s in seeds if s in rows]
    return dict(n=len(rs), success=sum(r["success"] for r in rs), cut=sum(r["cut"] for r in rs),
                # lost at the cut = not held 0.5 s after it AND never in the crate (a later closing can still
                # deliver one the log calls "not held": counting those twice made the first Day 1 table add to 103)
                lost_at_cut=sum(r["cut"] and not r.get("held_05s") and not r["in_crate"] for r in rs),
                held_not_delivered=sum(r["cut"] and r.get("held_05s") and not r["in_crate"] for r in rs),
                in_crate_fruit_off=sum(r["in_crate"] and not r["success"] for r in rs),
                in_crate=sum(r["in_crate"] for r in rs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help='label="glob of logs"; the first is the baseline')
    ap.add_argument("--subset", default=None, help="a jsonl of rows with seed: only these scenes (a second table)")
    ap.add_argument("--subset-of", default=None, help="label of a run: its cut-but-not-delivered scenes")
    a = ap.parse_args()
    runs = []
    for spec in a.runs:
        label, pattern = spec.split("=", 1)
        runs.append((label, load(pattern)))
    common = sorted(set.intersection(*(set(r) for _, r in runs)))
    print(f"scenes in every run: {len(common)}  ({', '.join(f'{lab} {len(r)}' for lab, r in runs)})")
    tables = [("all scenes in every run", common)]
    if a.subset_of:
        base = dict(runs)[a.subset_of]
        tables.append((f"the scenes {a.subset_of} cut but did not deliver",
                       [s for s in common if base[s]["cut"] and not base[s]["in_crate"]]))
    if a.subset:
        want = {json.loads(x)["seed"] for x in open(a.subset) if x.strip()}
        tables.append((f"--subset {a.subset}", [s for s in common if s in want]))
    for title, seeds in tables:
        print(f"\n{title} ({len(seeds)}):")
        print("| Run | Success | Cut | Lost at the cut | Held, not delivered | In crate, fruit off | In crate |")
        print("|---|---|---|---|---|---|---|")
        for label, rows in runs:
            f = funnel(rows, seeds)
            print(f"| {label} | {f['success']}/{f['n']} | {f['cut']} | {f['lost_at_cut']} | {f['held_not_delivered']} "
                  f"| {f['in_crate_fruit_off']} | {f['in_crate']} |")
        b_label, b = runs[0]
        for label, rows in runs[1:]:
            ob = sum(b[s]["success"] and not rows[s]["success"] for s in seeds)
            orr = sum(rows[s]["success"] and not b[s]["success"] for s in seeds)
            both = sum(b[s]["success"] and rows[s]["success"] for s in seeds)
            print(f"  {label} vs {b_label}: only {b_label} {ob}, only {label} {orr}, both {both} "
                  f"(sign test p = {sign_p(ob, orr):.3f})")


if __name__ == "__main__":
    main()
