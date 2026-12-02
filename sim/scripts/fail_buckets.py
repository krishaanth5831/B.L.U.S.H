#!/usr/bin/env python3
"""Where act_teacher_v7s5b64 20k fails (K7 2026-12-01: "run analysis on all the test episodes on the v7 20k
checkpoints and try to understand where it fails, what are usually common causes of failure and how to fix it").
Plain python3. Every scene of one or more eval_truss.py logs goes into ONE bucket, in the order the task runs:

  ok            success (new rule: part of the truss in the crate, nothing else cut, no fruit off)
  never cut     the target's stalk was never cut
      closed off    the jaw closed (aim_close) but the stalk wasn't between the blades
      never closed  the jaw never closed near it (hovering, stuck)
  lost at cut   cut, but the stalk was out of the jaw 0.5 s later and nothing reached the crate
  lost later    cut and held 0.5 s, but no part reached the crate (slipped in the carry, let go outside)
  spoiled       part in the crate, but a fruit came off or another truss was cut

A row's own fields only (a traced rerun is another sample: never mix a trace with another run's row).
    python3 sim/scripts/fail_buckets.py <log.jsonl>... [--quiet]
"""
import argparse
import collections
import glob
import json
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("logs", nargs="+")
ap.add_argument("--quiet", action="store_true", help="only the bucket counts")
a = ap.parse_args()

rows = []
for pat in a.logs:
    for f in sorted(glob.glob(pat)):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if not r.get("summary") and "seed" in r and r.get("target"):
                    rows.append(r)
seen = {}
for r in rows:      # a seed twice (holds have other seeds): keep the last
    seen[r["seed"]] = r
rows = list(seen.values())


def bucket(r):
    if r["success"]:
        return "ok"
    if not r["cut"]:
        return "never cut / closed off" if r.get("aim_close") else "never cut / never closed"
    if r.get("in_crate_part"):
        return "spoiled (in crate, fruit off or wrong cut)"
    if not r.get("held_05s"):
        return "lost at the cut"
    return "lost later (held 0.5 s, not in crate)"


def off(r, key):
    d = r.get(key) or {}
    return d.get("off_grip_mm")


b = collections.defaultdict(list)
for r in rows:
    b[bucket(r)].append(r)
n = len(rows)
print(f"{n} scenes")
for k in sorted(b, key=lambda k: (k != "ok", -len(b[k]))):
    print(f"  {k:45s} {len(b[k]):3d}")
if a.quiet:
    raise SystemExit

def far(r):
    """the half of the row next to the crate (notes 32-33: cut point x >= 300 mm)"""
    return (r.get("cut_xyz_mm") or [0])[0] >= 300.0


print("\nby half of the row (target cut point x < / >= 300 mm):")
for k in sorted(b, key=lambda k: (k != "ok", -len(b[k]))):
    print(f"  {k:45s} near {sum(not far(r) for r in b[k]):3d}   far {sum(far(r) for r in b[k]):3d}")
print(f"  {'(all)':45s} near {sum(not far(r) for r in rows):3d}   far {sum(far(r) for r in rows):3d}")

print("\nfruit off anywhere, by bucket (the rule fails a scene for any fruit off):")
for k in b:
    print(f"  {k:45s} {sum(bool(r.get('fruit_off')) for r in b[k]):3d} of {len(b[k])}")
print("cut_how, cut scenes:", collections.Counter(r.get("cut_how") for r in rows if r["cut"]))


def med(xs):
    xs = [x for x in xs if x is not None]
    return (round(st.median(xs), 1), len(xs)) if xs else (None, 0)


print("\nstalk in the jaw's frame at the close (off_grip_mm: x closing direction, y along the stalk, z along the "
      "fingers, + = deeper than the blade), medians (value, n):")
for k in b:
    o = [off(r, "aim_close") for r in b[k]]
    o = [v for v in o if v]
    print(f"  {k:45s} |x| {med([abs(v[0]) for v in o])}  z {med([v[2] for v in o])}  |y| {med([abs(v[1]) for v in o])}")
print("closest_mm medians:", {k: med([r.get('closest_mm') for r in b[k]]) for k in b})
print("close time aim_close.t medians:", {k: med([(r.get('aim_close') or {}).get('t') for r in b[k]]) for k in b})
print("n_fruit by bucket:", {k: collections.Counter(r.get("n_fruit") for r in b[k]) for k in b})
print("box_source by bucket:", {k: collections.Counter(r.get("box_source") for r in b[k]) for k in b})
print("gave_up:", sum(bool(r.get("gave_up")) for r in rows))
for k in sorted(b):
    if k == "ok":
        continue
    print(f"\n{k}: " + " ".join(f"{r['seed']}({r['target']},x{(r.get('cut_xyz_mm') or [0])[0]:.0f})" for r in
                                 sorted(b[k], key=lambda r: r["seed"])))
