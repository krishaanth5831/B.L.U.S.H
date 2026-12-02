#!/usr/bin/env python3
"""Where a cut truss was lost, from eval_truss.py --trace files (K7 2026-11-29: "see some of the cut but dropped scenes
so i can tell from looking where it actually fails"). Plain python3, no env.
    python3 sim/scripts/drop_autopsy.py <trace.jsonl>... [--log <eval log .jsonl>...]
Per scene: when the target was cut, when its stalk left the jaw, what the jaw was doing then and where it was,
and where the truss ended. A row per trace frame holds (eval_truss.py --trace): cut, cmd_gripper / gripper (0 shut,
50 the start's open), pad_contacts (truss geoms touching the spring pads), stalk_to_jaw_mm (nearest stalk geom to the
jaw's cut point), lowest_fruit_z_mm (the floor and the crate's floor read ~11-13 mm), over_crate (the fruit's mean
x, y inside the crate's outline: NOT the same as truss_scene.in_crate, which judges every fruit).
Kinds (thresholds are my picks for this first look, unverified against video beyond the scenes watched):
  fell at the cut       stalk gone within LOST_AT_CUT_S of the cut, jaw shut
  slipped in the carry  stalk gone later, jaw shut, not over the crate
  let go outside        jaw opening when the stalk went, not over the crate
  let go over the crate jaw opening when the stalk went, over the crate (then: in the crate or not, from the log)
  still held at the end stalk never left the jaw
"""
import argparse
import collections
import json

GONE_MM = 30.0          # stalk this far from the jaw's cut point = out of the jaw (held stalks read 2-9 mm, 9970016)
GONE_FOR_S = 0.5        # ... for this long (a swinging truss can touch out briefly)
LOST_AT_CUT_S = 1.0     # lost this soon after the cut = never caught (9970000: pads 0 at +0.4 s)
OPEN_CMD = 10.0         # gripper command above this = opening (shut reads 1.0, the release ramps 15 -> 50)


def scenes(paths):
    out = collections.OrderedDict()
    for p in paths:
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["seed"], []).append(r)
    return out


def autopsy(rows):
    t_cut = next((r["t"] for r in rows if r["cut"]), None)
    if t_cut is None:
        return dict(kind="never cut")
    after = [r for r in rows if r["t"] >= t_cut]
    t_lost, at = None, None
    for i, r in enumerate(after):
        if r["stalk_to_jaw_mm"] > GONE_MM:
            run = [x for x in after[i:] if x["t"] <= r["t"] + GONE_FOR_S]
            if all(x["stalk_to_jaw_mm"] > GONE_MM for x in run):
                t_lost, at = r["t"], after[max(0, i - 1)]      # the last frame still in the jaw
                break
    last = rows[-1]
    out = dict(t_cut=t_cut, t_lost=t_lost, end_t=last["t"], end_fruit_z_mm=last["lowest_fruit_z_mm"],
               end_over_crate=last["over_crate"],
               first_open_after_cut=next((r["t"] for r in after if r["cmd_gripper"] > OPEN_CMD), None))
    if t_lost is None:
        out["kind"] = "still held at the end"
        return out
    opening = at["cmd_gripper"] > OPEN_CMD
    out.update(cmd_gripper_at_loss=at["cmd_gripper"], over_crate_at_loss=at["over_crate"],
               jaw_z_at_loss_mm=round(at["jaw_mm"][2]), fruit_z_at_loss_mm=at["lowest_fruit_z_mm"],
               pads_at_loss=at["pad_contacts"])
    if not opening and t_lost - t_cut <= LOST_AT_CUT_S:
        out["kind"] = "fell at the cut"
    elif not opening:
        out["kind"] = "slipped in the carry" + (" (over the crate)" if at["over_crate"] else "")
    else:
        out["kind"] = "let go over the crate" if at["over_crate"] else "let go outside the crate"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--log", nargs="*", default=[], help="the eval logs of the same run (in_crate, cut_how per seed)")
    a = ap.parse_args()
    res = {}
    for p in a.log:
        for line in open(p):
            r = json.loads(line) if line.strip() else {}
            if "seed" in r and not r.get("hold"):
                res[r["seed"]] = r
    kinds = collections.Counter()
    for seed, rows in scenes(a.traces).items():
        x = autopsy(rows)
        r = res.get(seed, {})
        if r:
            x.update(cut_how=r.get("cut_how"), in_crate=r.get("in_crate"), success=r.get("success"),
                     t_crate=r.get("t_crate"), fruit_off=len(r.get("fruit_off") or []))
        kinds[x["kind"]] += 1
        print(seed, json.dumps(x))
    print("\nkinds:", dict(kinds.most_common()))


if __name__ == "__main__":
    main()
