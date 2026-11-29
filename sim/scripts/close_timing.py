#!/usr/bin/env python3
"""Was the stalk still moving deeper into the jaw when the policy closed it? (Day 1, 2026-11-29, PREDICTIONS.md 5b:
"closes too early" vs "the arm stops short" vs "off to one side", for cuts whose truss is lost at the cut.)
Plain python3, no env. From eval_truss.py --trace files and the same run's logs:
    python3 sim/scripts/close_timing.py <trace.jsonl>... --log <eval log>...
Per cut scene: the frame where the jaw command last fell below CLOSE_CMD before the cut ("the close"), the stalk's
offset from the jaw's cut point in the gripper frame then (off_grip_mm: x = closing direction, y = along the stalk,
z = along the fingers, + = deeper than the blade), and how fast z was changing over the RATE_S before it.
Groups: held (in the jaw 0.5 s after the cut, or delivered) and lost (not held 0.5 s and never in the crate).
"""
import argparse
import collections
import json
import statistics as st

CLOSE_CMD = 10.0       # eval_truss's own "first closing" rule: gripper below 10 after it was above 20
RATE_S = 0.2           # the rate of z is taken over this long before the close (6 frames at 30 fps)
MOVING_MM_S = 5.0      # PREDICTIONS.md 5b: "still moving deeper" above this
LEVEL_MM_S = 2.0       # ... "levelled off" below this


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--log", nargs="+", required=True)
    a = ap.parse_args()
    res = {}
    for p in a.log:
        for line in open(p):
            r = json.loads(line) if line.strip() else {}
            if "seed" in r and not r.get("hold"):
                res[r["seed"]] = r
    frames = collections.defaultdict(list)
    for p in a.traces:
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                frames[r["seed"]].append(r)
    out = collections.defaultdict(list)
    for seed, rows in frames.items():
        r = res.get(seed)
        i_cut = next((i for i, f in enumerate(rows) if f["cut"]), None)
        if r is None or i_cut is None:
            continue
        i_close = None
        for i in range(i_cut, 0, -1):                     # the last fall of the command below CLOSE_CMD
            if rows[i]["cmd_gripper"] < CLOSE_CMD <= rows[i - 1]["cmd_gripper"]:
                i_close = i
                break
        if i_close is None or "off_grip_mm" not in rows[i_close]:
            continue
        t0 = rows[i_close]["t"]
        back = [f for f in rows[:i_close + 1] if f["t"] >= t0 - RATE_S and "off_grip_mm" in f]
        if len(back) < 2:
            continue
        x, y, z = rows[i_close]["off_grip_mm"]
        rate = (back[-1]["off_grip_mm"][2] - back[0]["off_grip_mm"][2]) / max(back[-1]["t"] - back[0]["t"], 1e-6)
        lost = not r.get("held_05s") and not r["in_crate"]
        kind = ("moving deeper" if rate > MOVING_MM_S else "levelled" if abs(rate) < LEVEL_MM_S
                else "backing out" if rate < -LEVEL_MM_S else "slow")
        row = dict(seed=seed, z=z, x=x, y=y, rate=round(rate, 1), kind=kind, t_close=t0,
                   t_cut=rows[i_cut]["t"], second=r.get("cut_how") != "first closing")
        out["lost" if lost else "held"].append(row)
    for g in ("held", "lost"):
        rs = out[g]
        if not rs:
            continue
        med = lambda k: round(st.median(v[k] for v in rs), 1)  # noqa: E731
        print(f"\n{g}: {len(rs)} cuts; at the close median z {med('z')} mm, |x| "
              f"{round(st.median(abs(v['x']) for v in rs), 1)} mm, y {med('y')} mm, z-rate {med('rate')} mm/s; "
              f"kinds {dict(collections.Counter(v['kind'] for v in rs))}; not the first closing "
              f"{sum(v['second'] for v in rs)}")
        if g == "lost":
            for v in sorted(rs, key=lambda v: v["z"]):
                print("  ", json.dumps(v))


if __name__ == "__main__":
    main()
