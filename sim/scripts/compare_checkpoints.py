#!/usr/bin/env python3
"""A run's 100-scene checkpoint tests, scene by scene (written for act_teacher_v6b64, K7 2026-11-29: "run the 100
scene test for the checkpoints from 15k onwards"; own_sim_measurements.md section 30). Plain python3, no env.
    python3 sim/scripts/compare_checkpoints.py act_teacher_v6b64 015000 020000 025000 030000
Reads outputs/eval/<run>_<step>_*.jsonl:
  - the newest 100-scene log of each step (test_all_checkpoints.sh: the policy on the GPU), and
  - the newest 25-scene log of each step (colab_tests.sh: the policy on the CPU), if there is one.
Prints: totals, the scenes the 25-scene test never saw, per-scene pairs against 20k (sign test on the scenes only
one of the two solved), and how often the same checkpoint gave the same answer on the shared seeds (CPU vs GPU)."""
import json
import math
import pathlib
import sys

EVAL = pathlib.Path(__file__).resolve().parents[2] / "outputs" / "eval"
if len(sys.argv) < 3:
    sys.exit("give the run and its steps, e.g. act_teacher_v6b64 015000 020000 025000 030000")
RUN, STEPS = sys.argv[1], sys.argv[2:]


def newest(step, scenes):
    best = None
    for f in sorted(EVAL.glob(f"{RUN}_{step}_*.jsonl"), key=lambda p: p.stat().st_mtime):
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        summ = [r for r in rows if r.get("summary")]
        if summ and summ[-1].get("scenes") == scenes and (summ[-1].get("jaw") or "v5") == "v5" \
                and not summ[-1].get("infer"):                 # the policy as trained, on the v5 jaw
            best = (f, {r["seed"]: r for r in rows if not r.get("summary") and not r.get("hold")}, summ[-1])
    return best


def sign_p(b, c):
    """Two-sided exact sign test on the discordant scenes (b only-A, c only-B): chance of a split this lopsided
    if both checkpoints were equally good."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


full = {s: newest(s, 100) for s in STEPS}
small = {s: newest(s, 25) for s in STEPS}
missing = [s for s in STEPS if full[s] is None]
if missing:
    print("no finished 100-scene log yet for", missing)
STEPS = [s for s in STEPS if full[s] is not None]
seen = set(next(iter(v[1] for v in small.values() if v), {}))       # the 25-scene test's seeds
print("100-scene logs:", {s: full[s][0].name for s in STEPS})
print(f"seeds the 25-scene test used: {len(seen)}; all inside each 100-scene list:",
      all(seen <= set(full[s][1]) for s in STEPS))

print("\n| Step | Success /100 | Success, the scenes the 25-scene test never saw | Cut | In crate "
      "| Cut but never in crate (share of the cut) | Scenes |")
print("|---|---|---|---|---|---|---|")
for s in STEPS:
    f, rows, summ = full[s]
    new = [r for seed, r in rows.items() if seed not in seen]
    cut = sum(r["cut"] for r in rows.values())
    crate = sum(r["in_crate"] for r in rows.values())
    cut_no_crate = sum(r["cut"] and not r["in_crate"] for r in rows.values())
    print(f"| {int(s) // 1000}k | {summ['success']} | {sum(r['success'] for r in new)}/{len(new)} | {cut} | {crate} "
          f"| {cut_no_crate} ({100 * cut_no_crate / max(cut, 1):.0f} %) | {len(rows)} |")

print("\nscene by scene against each other (same 100 scenes): only-A / only-B / both / neither, sign-test p")
for i, a in enumerate(STEPS):
    for b in STEPS[i + 1:]:
        ra, rb = full[a][1], full[b][1]
        common = sorted(set(ra) & set(rb))
        oa = sum(ra[k]["success"] and not rb[k]["success"] for k in common)
        ob = sum(rb[k]["success"] and not ra[k]["success"] for k in common)
        both = sum(ra[k]["success"] and rb[k]["success"] for k in common)
        none = len(common) - oa - ob - both
        print(f"  {int(a) // 1000}k vs {int(b) // 1000}k: only {int(a) // 1000}k {oa}, only {int(b) // 1000}k {ob}, "
              f"both {both}, neither {none}  (p = {sign_p(oa, ob):.3f}, {len(common)} scenes)")

print("\nsame checkpoint, same seeds, policy on the CPU (25-scene test) vs the GPU (100-scene test):")
for s in STEPS:
    if small[s] is None:
        continue
    rc, rg = small[s][1], full[s][1]
    common = sorted(set(rc) & set(rg))
    same = sum(rc[k]["success"] == rg[k]["success"] for k in common)
    down = sum(rc[k]["success"] and not rg[k]["success"] for k in common)
    print(f"  {int(s) // 1000}k: same outcome on {same}/{len(common)} seeds ({down} solved only on the CPU, "
          f"{len(common) - same - down} only on the GPU); success CPU "
          f"{sum(rc[k]['success'] for k in common)}, GPU {sum(rg[k]['success'] for k in common)}")
