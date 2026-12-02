#!/usr/bin/env python3
"""What the policy knew when it decided the close (v7 20k failure analysis, 2026-12-01). Plain python3.
    python3 sim/scripts/last_look.py --n-action-steps 100 <trace.jsonl>... --log <the same run's eval logs>...
Tests run --n-action-steps 100: the policy looks once per 100 frames (3.3 s) and plays the chunk blind in between.
Per scene, from eval_truss.py --trace rows (one per frame) and the run's own log rows (the bucket):
  close      first frame the jaw command falls below CLOSE_CMD after being above OPEN_CMD (before the cut)
  last look  the last frame the policy planned at before the close (a multiple of --n-action-steps)
  at the last look: how far the jaw's cut point was from the stalk, and the stalk in the jaw's frame
  in zone    the stalk inside the zone where 80 % of v7 20k's clean first-closing cuts closed (62/100 run:
             off_grip x p10-p90 -0.6..7.0 mm, z -2.7..4.9 mm; y, along the stalk, ignored)
"""
import argparse
import collections
import glob
import json
import statistics as st

CLOSE_CMD = 20.0       # eval_truss.PRE_CLOSE_CMD: below this the jaw is closing (Day 1 traces)
OPEN_CMD = 30.0        # eval_truss.PRE_CLOSE_OPEN
ZONE_X = (-0.6, 7.0)   # p10..p90 of off_grip x at the close, clean first-closing cuts of the 62/100 run (n 53)
ZONE_Z = (-2.7, 4.9)   # same, z (+ = deeper than the blade)
FPS = 30.0

ap = argparse.ArgumentParser()
ap.add_argument("traces", nargs="+")
ap.add_argument("--log", nargs="+", required=True)
ap.add_argument("--n-action-steps", type=int, default=100)
a = ap.parse_args()

rows = {}
for pat in a.log:
    for f in glob.glob(pat):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if not r.get("summary") and r.get("target"):
                    rows[r["seed"]] = r
frames = collections.defaultdict(list)
for pat in a.traces:
    for f in glob.glob(pat):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                frames[r["seed"]].append(r)


def bucket(r):
    if r["success"]:
        return "ok"
    if not r["cut"]:
        return "never cut"
    if r.get("in_crate_part"):
        return "spoiled"
    return "lost at the cut" if not r.get("held_05s") else "lost later"


def in_zone(o):
    return o is not None and ZONE_X[0] <= o[0] <= ZONE_X[1] and ZONE_Z[0] <= o[2] <= ZONE_Z[1]


out = collections.defaultdict(list)
for seed, fr in frames.items():
    if seed not in rows:
        continue
    fr.sort(key=lambda r: r["t"])
    close = None
    was_open = False
    for i, r in enumerate(fr):
        if r.get("cut"):
            break
        if r["cmd_gripper"] >= OPEN_CMD:
            was_open = True
        elif was_open and r["cmd_gripper"] < CLOSE_CMD:
            close = i
            break
    if close is None:
        out[bucket(rows[seed])].append(dict(seed=seed, close=None))
        continue
    look = (close // a.n_action_steps) * a.n_action_steps
    lr, cr = fr[min(look, len(fr) - 1)], fr[close]
    ever = any(in_zone(r.get("off_grip_mm")) for r in fr[:close + 1])
    out[bucket(rows[seed])].append(dict(
        seed=seed, close=close, look=look, gap_s=(close - look) / FPS, d_look=lr.get("stalk_to_jaw_mm"),
        d_close=cr.get("stalk_to_jaw_mm"), o_look=lr.get("off_grip_mm"), o_close=cr.get("off_grip_mm"),
        zone_close=in_zone(cr.get("off_grip_mm")), zone_ever=ever, x=rows[seed]["cut_xyz_mm"][0]))


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else None


print(f"{sum(len(v) for v in out.values())} scenes with a trace and a log row")
for k in ("ok", "never cut", "lost at the cut", "lost later", "spoiled"):
    v = [d for d in out.get(k, []) if d["close"] is not None]
    if not out.get(k):
        continue
    print(f"\n{k}: {len(out[k])} scenes, {len(v)} with a close before the cut")
    if not v:
        continue
    print(f"  close {med([d['gap_s'] for d in v])} s after the last look (median); jaw-stalk at that look "
          f"{med([d['d_look'] for d in v])} mm, at the close {med([d['d_close'] for d in v])} mm")
    print(f"  stalk in the clean-cut zone at the close {sum(d['zone_close'] for d in v)}/{len(v)}, "
          f"ever before it {sum(d['zone_ever'] for d in v)}/{len(v)}")
    for half, sel in (("near", lambda d: d["x"] < 300), ("far", lambda d: d["x"] >= 300)):
        h = [d for d in v if sel(d)]
        if h:
            print(f"    {half}: n{len(h)}, at the look {med([d['d_look'] for d in h])} mm, in zone at close "
                  f"{sum(d['zone_close'] for d in h)}/{len(h)}, ever {sum(d['zone_ever'] for d in h)}/{len(h)}")
    if k != "ok":
        for d in sorted(v, key=lambda d: d["x"]):
            zc, ze = "Y" if d["zone_close"] else ".", "Y" if d["zone_ever"] else "."
            print(f"    {d['seed']} x{d['x']:.0f} close {d['close'] / FPS:.2f}s ({d['gap_s']:.2f}s after look) "
                  f"look {d['d_look']} mm close {d['d_close']} mm o_close {d['o_close']} zone {zc}/{ze}")
