#!/usr/bin/env python3
"""Checks and read-outs for v9 step 6's reset episodes (generate_truss.py --reset-at-stalk, truss_teacher V9_*).

    python check_reset.py unit                 # no simulator: the stored window's bookkeeping, the seed plan's halves
    python check_reset.py legs                 # no simulator: the teacher's four reset legs, driven by a made-up arm
    python check_reset.py draw                 # no simulator: the offsets' kinds, signs and sizes (truss_teacher.v9_draw)
    python check_reset.py read LOG [LOG ...]   # an attempt log of a --reset-at-stalk run: tables per kind and sign
    python check_reset.py part krish5831/<name> --plan seed_plan_v9/p00.jsonl   # a STORED part, from its files only

unit plays generate_truss.play() on a made-up plan and a made-up robot (every simulator call replaced), so it tests
only WHICH frames are stored and what is noted, not the physics.
"""
import argparse
import collections
import json
import pathlib
import statistics as st
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def cmd_unit(_a):
    import numpy as np

    import expert
    import generate_truss as gt
    import rescue

    legs = [("to_standoff", 4), ("slide_in", 5), ("reset_out", 3), ("reset_rest", 2), ("recentre_at_stalk", 4),
            ("align_at_stalk", 2), ("close_cut", 3), ("squeeze", 2), ("retreat", 5), ("to_crate", 50), ("return", 6)]

    class Plan:
        def __init__(self):
            self.meta = {}
            self.order = [n for n, k in legs for _ in range(k)]
            self.i = 0

        def reset(self):
            self.i = 0

        done = property(lambda self: self.i >= len(self.order))
        leg = property(lambda self: self.order[min(self.i, len(self.order) - 1)])

        def act(self, state):
            self.i += 1
            return {f"{j}.pos": float(s) + 0.25 for j, s in zip(expert.arm_map.JOINTS, list(state) + [0.0])}

    class Cut:
        cut_t = None

    class Robot:
        _tgt_k, cut_u = 0, 0.5
        info = {"trusses": [{"r": 0.002}]}

        def __init__(self):
            self.cutters = [Cut()]
            self.d = type("D", (), {"time": 0.0})()
            self.sent, self.q = [], np.zeros(6)

        def _present_norm(self):
            return self.q.copy()

        def send_action(self, a):
            self.sent.append(a)
            self.q = np.array([a[f"{j}.pos"] for j in expert.arm_map.JOINTS])
            self.d.time += 1 / expert.FPS
            if len(self.sent) == 22:                 # made-up: the cut lands in the squeeze
                self.cutters[0].cut_t = self.d.time
            return a

    class Watch:
        max = 0.004

        def __init__(self, robot):
            pass

        def step(self, cmd=None):
            pass

    real = gt.Watch, gt.stalk_offset_mm, gt.jaw_point, rescue.truss_where
    gt.Watch = Watch
    gt.stalk_offset_mm = lambda robot, u, digits=1: [round(0.1 * len(robot.sent), digits), 0.0, 0.0]
    gt.jaw_point = lambda robot: np.zeros(3)
    rescue.truss_where = lambda robot, k, p: dict(arm_contacts=1, pad_contacts=1, stalk_to_jaw_mm=3.0)
    n_fail = 0

    def check(what, ok, detail=""):
        nonlocal n_fail
        n_fail += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {what}{' : ' + str(detail) if detail else ''}")

    try:
        # 1. without a window: every frame goes to on_frame, as before
        robot, plan, got = Robot(), Plan(), []
        gt.play(robot, plan, on_frame=lambda s: got.append(s) or None)
        check("no window: every frame stored", len(got) == len(plan.order), f"{len(got)} of {len(plan.order)}")
        check("no window: no v9 notes", "v9" not in plan.meta)
        # 2. with the window: only recentre .. 1 s after the pull-back
        robot, plan, got, opened = Robot(), Plan(), [], []
        first = sum(k for n, k in legs[:4])                       # frames before recentre_at_stalk
        last = sum(k for n, k in legs[:9]) + int(round(gt.RESET_WINDOW["after_s"] * expert.FPS))

        def on_window():
            opened.append(len(robot.sent))
            return {f"{j}.pos": float(v) for j, v in zip(expert.arm_map.JOINTS, robot._present_norm())}

        def on_frame(sent):
            got.append(len(robot.sent) - 1)                       # index of the frame just played
            return {f"{j}.pos": float(v) for j, v in zip(expert.arm_map.JOINTS, robot._present_norm())}

        gt.play(robot, plan, on_frame=on_frame, window=gt.RESET_WINDOW, on_window=on_window)
        v = plan.meta["v9"]
        check("window: opened once, right before recentre's first frame", opened == [first], opened)
        check("window: stored frames are recentre .. 1 s after the pull-back", got == list(range(first, last)),
              f"{got[:1]}..{got[-1:]} ({len(got)}), wanted {first}..{last - 1}")
        check("window: the plan played on to its end", len(robot.sent) == len(plan.order))
        check("window: notes say the same frame count", v.get("frames") == len(got), v.get("frames"))
        check("window: frames before the close = recentre + align", v.get("frames_to_close") == 4 + 2,
              v.get("frames_to_close"))
        check("window: first command noted (0.25 by construction)", v.get("first_cmd_norm") == 0.25,
              v.get("first_cmd_norm"))
        check("window: the stalk at the first stored frame and its speed", v.get("stalk0_mm") == [1.4, 0.0, 0.0]
              and v.get("stalk0_speed_mm_s") == 3.0, (v.get("stalk0_mm"), v.get("stalk0_speed_mm_s")))
        check("window: cut inside, held at its end, contacts and neighbours noted",
              v.get("cut_in_window") is True and v.get("held_end_mm") == 3.0 and v.get("pad_contacts0") == 1
              and v.get("neighbour0_mm") == 4.0, v)
        check("window: the stalk's speed in the jaw when the close began (0.1 mm a frame = 3 mm/s in x)",
              v.get("close_vel_mm_s") == [3.0, 0.0, 0.0], v.get("close_vel_mm_s"))
        check("window: the leg of the last stored frame", v.get("last_leg") == "to_crate", v.get("last_leg"))
        # 3. a dry run with the window (no on_frame): same notes, nothing stored
        robot, plan = Robot(), Plan()
        gt.play(robot, plan, window=gt.RESET_WINDOW)
        check("dry run: the same notes without storing", plan.meta["v9"] == v, plan.meta["v9"])
        # 4. the keep rule (judge() itself needs the simulator: replaced)
        real_judge = gt.judge
        gt.judge = lambda robot, plan, t0, watch: (True, "ok")
        try:
            plan.meta["v9"] = dict(v)
            check("keep rule: a good window is kept", gt.judge_reset(None, plan, 0, None) == (True, "ok"))
            for key, bad, word in (("cut_in_window", False, "no cut"), ("held_end_mm", 40.0, "not in the jaw"),
                                   ("first_cmd_norm", 2.5, "first stored command"), ("frames", 0, "never started")):
                plan.meta["v9"] = dict(v, **{key: bad})
                ok, why = gt.judge_reset(None, plan, 0, None)
                check(f"keep rule: refused when {key} = {bad}", not ok and word in why, why)
            gt.judge = lambda robot, plan, t0, watch: (False, "target truss not (all) in the crate")
            plan.meta["v9"] = dict(v)
            check("keep rule: refused when the play to the end fails", gt.judge_reset(None, plan, 0, None)[0] is False)
        finally:
            gt.judge = real_judge
        # 5. the seed plan's halves
        with tempfile.TemporaryDirectory() as tmp:
            f = pathlib.Path(tmp) / "p.jsonl"
            f.write_text('{"quota_half": {"crate": 16, "near": 9}}\n{"seed": 5, "half": "crate"}\n7\n')
            rows, quota, quota_half = gt.read_seed_plan(f)
            check("seed plan: halves read, cells left free", quota is None and quota_half == {"crate": 16, "near": 9}
                  and [r["seed"] for r in rows] == [5, 7] and rows[0]["half"] == "crate", (rows, quota, quota_half))
    finally:
        gt.Watch, gt.stalk_offset_mm, gt.jaw_point, rescue.truss_where = real
    print("unit: all passed" if not n_fail else f"unit: {n_fail} FAILED")
    sys.exit(1 if n_fail else 0)


def cmd_draw(_a):
    """truss_teacher.v9_draw over 20,000 (seed, draw) pairs: the shares of K7's yes of 2026-12-12 (half sideways, a
    quarter short, a quarter turned; two thirds of the sideways ones out in the mouth, the pad side 3-6 mm), the size
    ranges, the fixed sign of short, the same answer twice, and a refusal of an unknown kind. No simulator."""
    import truss_teacher as tt
    n_fail, n = 0, 20000

    def check(ok, what):
        nonlocal n_fail
        n_fail += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {what}")

    for kinds, want in ((("side", "turn", "short"), {"side": 0.50, "turn": 0.25, "short": 0.25}),
                        (("side", "turn"), {"side": 2 / 3, "turn": 1 / 3})):
        got = [tt.v9_draw(10_100_000 + i // 2, i % 2, kinds) for i in range(n)]
        share = collections.Counter(k for k, _, _ in got)
        for k, w in want.items():   # 0.015 = about 4.5 standard errors at n 20,000 (the widest, p 0.5: 0.0035)
            check(abs(share[k] / n - w) < 0.015, f"kinds {kinds}: {k} {share[k] / n:.3f} (want {w:.3f})")
        side = [(sg, sz) for k, sg, sz in got if k == "side"]
        out = [sz for sg, sz in side if sg < 0]
        pad = [sz for sg, sz in side if sg > 0]
        check(abs(len(out) / len(side) - 2 / 3) < 0.015, f"kinds {kinds}: sideways out in the mouth "
              f"{len(out) / len(side):.3f} of the sideways ones (want 0.667)")
        check(min(out) >= 3.0 and max(out) <= 10.0, f"out in the mouth {min(out):.2f}-{max(out):.2f} mm (3-10)")
        check(min(pad) >= 3.0 and max(pad) <= 6.0, f"pad side {min(pad):.2f}-{max(pad):.2f} mm (3-6)")
        turn = [(sg, sz) for k, sg, sz in got if k == "turn"]
        check(min(sz for _, sz in turn) >= 2.0 and max(sz for _, sz in turn) <= 5.0, "turn sizes within 2-5 deg")
        check(abs(sum(sg > 0 for sg, _ in turn) / len(turn) - 0.5) < 0.02, "turn signs half each")
        short = [(sg, sz) for k, sg, sz in got if k == "short"]
        if short:
            check(all(sg == 1.0 for sg, _ in short) and min(sz for _, sz in short) >= 3.0
                  and max(sz for _, sz in short) <= 10.0, "short: sign always +1, 3-10 mm")
    check(tt.v9_draw(10102774, 1, ("side", "turn", "short")) == tt.v9_draw(10102774, 1, ("side", "turn", "short")),
          "the same seed and draw give the same offset")
    try:
        tt.v9_draw(1, 0, ("side", "wiggle"))
        check(False, "an unknown kind is refused")
    except tt.PlanError:
        check(True, "an unknown kind is refused")
    print("draw: all passed" if not n_fail else f"draw: {n_fail} FAILED")
    sys.exit(1 if n_fail else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("unit")
    sub.add_parser("legs")
    sub.add_parser("draw")
    p = sub.add_parser("read")
    p.add_argument("logs", nargs="+", type=pathlib.Path)
    p = sub.add_parser("part")
    p.add_argument("repo_id")
    p.add_argument("--plan", type=pathlib.Path, default=None, help="the part's seed plan (its quota per half)")
    a = ap.parse_args()
    {"unit": cmd_unit, "legs": cmd_legs, "draw": cmd_draw, "read": cmd_read, "part": cmd_part}[a.cmd](a)


def cmd_legs(_a):
    """The teacher's reset legs without a scene: a TrussTeacher that was never planned (no model) gets a made-up
    plain plan, add_reset() with a made-up offset, and a made-up arm (it covers 70 % of the way to each command per
    frame and hangs a little low in two joints, so the sag correction has something to hold).
    Tests the list surgery, the pace, the frozen sag correction, the close on the first lined-up frame."""
    import numpy as np

    import truss_teacher as tt

    n_fail = 0

    def check(what, ok, detail=None):
        nonlocal n_fail
        n_fail += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {what}{'' if detail is None else ' : ' + str(detail)}")

    def teacher(dq, lead, lined_after=0):
        t = tt.TrussTeacher.__new__(tt.TrussTeacher)          # no __init__: no model, no scene
        home = np.zeros(5)
        cut = np.array([10.0, -30.0, 40.0, 20.0, 5.0])
        f = lambda sec: max(1, int(round(sec * tt.FPS)))      # noqa: E731
        t.g_open, t.v6, t.sag_cross_only, t.meta, t.info = 60.0, False, False, {}, {"seed": 1}
        t._plain, t.v9_reset, t._v9_in_box, t._parts = None, None, 0, {"leg": {"x_cut": np.zeros(5)}}
        t.legs = [tt.Leg("to_standoff", np.array([home, cut - 8]), jaw=60.0),
                  tt.Leg("slide_in", np.array([cut - 8, cut]), jaw=60.0, servo=True, lead=0.6),
                  tt.Leg("settle_at_stalk", hold=cut, jaw=60.0, servo=True, frames=f(tt.SETTLE_S)),
                  tt.Leg("close_cut", hold=cut, jaw_to=(60.0, 1.0), servo=True, frames=f(tt.CLOSE_S)),
                  tt.Leg("squeeze", hold=cut, jaw=1.0, servo=True, frames=f(tt.SQUEEZE_S)),
                  tt.Leg("retreat", np.array([cut, cut - 6]), jaw=1.0, lead=0.6),
                  tt.Leg("to_crate", np.array([cut - 6, home + 3]), jaw=1.0),
                  tt.Leg("hold_end", hold=home + 3, jaw=1.0, frames=3)]
        t._v9_reset = lambda x_cut, draw, kinds: dict(kind="side", draw=draw, sign=1.0, size_mm=6.0,
                                                      dq_norm=list(dq), lead_norm=lead)
        seen = {"n": 0}

        def lined():                                           # lined up from its (lined_after + 1)-th call on
            seen["n"] += 1
            ok = seen["n"] > lined_after
            t._v7_lined = t._v7_lined or ok
            return ok
        t._lined_up = lined
        t.reset()
        return t, cut

    SAG = np.array([0.0, 0.3, 0.2, 0.0, 0.0])     # made-up: the arm hangs this far below its command at rest

    def run(t):
        q, rows = np.zeros(5), []
        while not t.done:
            leg = t.leg
            a = t.act(np.r_[q, 0.0])
            cmd = np.array([a[f"{j}.pos"] for j in tt.arm_map.JOINTS])
            rows.append((leg, q.copy(), cmd[:5].copy(), float(cmd[5]), t.I.copy()))
            q = q + 0.7 * (cmd[:5] - SAG - q)
        return rows

    dq = np.array([3.0, -2.0, 1.5, 0.5, 0.0])
    t, cut = teacher(dq, lead=0.5)
    plain = [g.name for g in t.legs]
    note = t.add_reset(0)
    names = [g.name for g in t.legs]
    check("legs: slide_in, the four reset legs, close_cut; no settle_at_stalk",
          names == ["to_standoff", "slide_in", "reset_out", "reset_rest", "recentre_at_stalk", "align_at_stalk",
                    "close_cut", "squeeze", "retreat", "to_crate", "hold_end"], names)
    check("the plain plan is kept for the next draw", [g.name for g in t._plain] == plain)
    check("the reset's note is in the plan's meta", t.meta.get("v9_reset") == note and t.v9_reset == note)
    rows = run(t)
    legs = [r[0] for r in rows]
    order = [n for i, n in enumerate(legs) if i == 0 or legs[i - 1] != n]
    check("played in that order to the end", order == names and t.meta.get("timed_out") is False, order)
    of = lambda n: [r for r in rows if r[0] == n]             # noqa: E731
    out, rest, back, al = of("reset_out"), of("reset_rest"), of("recentre_at_stalk"), of("align_at_stalk")
    check("reset_out ends at the offset pose (the arm within 0.5 of cut + offset)",
          float(np.abs(rest[-1][1] - (cut + dq)).max()) < 0.5, (rest[-1][1] - cut).round(2))
    check("reset_rest lasts V9_REST_S", len(rest) == int(round(tt.V9_REST_S * tt.FPS)), len(rest))
    frozen = [r[4] for r in out + rest]
    check("sag correction frozen through reset_out and reset_rest", all((x == frozen[0]).all() for x in frozen)
          and float(np.abs(frozen[0]).max()) > 0.1, frozen[0].round(2))
    first = float(np.abs(back[0][2] - back[0][1]).max())
    check("first stored command: about one path step (0.5) from the arm", first < 1.0, round(first, 3))
    step = float(np.abs(back[0][2] - rest[-1][2]).max())
    check("... and one path step from the last command before it", step <= 0.5 + 1e-9, round(step, 3))
    n_back = np.linalg.norm(dq) / 0.5
    check("the way back takes about |offset| / lead frames", abs(len(back) - n_back) <= 4,
          (len(back), round(float(n_back), 1)))
    check("jaw open until close_cut, then closing", all(r[3] == 60.0 for r in out + rest + back + al)
          and of("close_cut")[0][3] < 60.0)
    check("close at the first lined-up frame (1 frame of align_at_stalk)", len(al) == 1, len(al))
    t2, _ = teacher(dq, lead=0.5, lined_after=4)
    t2.add_reset(0)
    al2 = [r for r in run(t2) if r[0] == "align_at_stalk"]
    check("... or as many frames as the line-up takes", len(al2) == 5 and "align_timed_out" not in t2.meta, len(al2))
    t3, _ = teacher(dq, lead=0.5, lined_after=10 ** 6)
    t3.add_reset(0)
    al3 = [r for r in run(t3) if r[0] == "align_at_stalk"]
    check("never lined up: align_at_stalk runs out and says so (the judge refuses it)",
          len(al3) == int(round(tt.V7_ALIGN_MAX_S * tt.FPS)) and t3.meta.get("align_timed_out") is True, len(al3))
    note2 = t.add_reset(1)
    check("a second draw on the same plan replaces the first", [g.name for g in t.legs] == names
          and note2["draw"] == 1 and t.meta["v9_reset"]["draw"] == 1)
    t4, _ = teacher(dq, lead=0.5)
    t4.legs = [g for g in t4.legs if g.name != "settle_at_stalk"]
    try:
        t4.add_reset(0)
        check("refuses a plan that is not the plain one", False)
    except tt.PlanError as e:
        check("refuses a plan that is not the plain one", True, e)
    print("legs: all passed" if not n_fail else f"legs: {n_fail} FAILED")
    sys.exit(1 if n_fail else 0)


def _q(xs, u):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(u * len(xs)))] if xs else float("nan")


def _r(off):
    """Across the stalk: x (closing direction) and z (along the fingers) together, mm; None if not measured."""
    return None if not off else (off[0] ** 2 + off[2] ** 2) ** 0.5


def _speeds(v9s):
    """How fast the stalk was moving across the jaw (x and z together, mm/s) when each close began."""
    return [_r(x["close_vel_mm_s"]) for x in v9s if x.get("close_vel_mm_s")]


def cmd_read(a):
    rows = [json.loads(line) for p in a.logs for line in open(p) if line.strip()]
    draws = [r for r in rows if "draw" in r]
    scenes = [r for r in rows if "draw" not in r and not r.get("summary")]
    print(f"{len(rows)} log lines: {len(draws)} resets tried on {len({r['seed'] for r in draws})} scenes; "
          f"{len(scenes)} scenes gave no reset at all")
    why = collections.Counter((r.get("reason") or "")[:60] for r in scenes)
    for k, v in why.most_common(6):
        print(f"    {v:>3} x {k}")
    plain = [r["plain_s"] for r in draws if r.get("draw") == 0 and "plain_s" in r]
    if plain:
        one = [r["dry_s"] / max(len(r.get("sweep") or [1]), 1) for r in draws if "dry_s" in r]
        print(f"time: scene build + plan + plain dry run {st.median(plain):.0f} s (median); one reset dry run "
              f"{st.median(one):.0f} s"
              + (f"; one stored pass {st.median([r['record_s'] for r in draws if 'record_s' in r]):.0f} s"
                 if any('record_s' in r for r in draws) else ""))
    stored = any("recorded" in r for r in draws)
    print("\nkept, by half of the row and by draw number (a second or third offset on the same scene):")
    for h in ("crate", "near"):
        d = [r for r in draws if r.get("half") == h]
        n_sc, n_any = len({r["seed"] for r in d}), len({r["seed"] for r in d if r.get("kept")})
        n_kept = sum(bool(r.get("kept")) for r in d)
        # the half's whole bill: its solved scenes' plain part once, every reset tried, and its scenes that gave none
        secs = (sum(r.get("plain_s", 0) for r in d if r["draw"] == 0) + sum(r.get("wall_s", 0) for r in d)
                + sum(r.get("wall_s", 0) for r in scenes if r.get("half") == h))
        print(f"    {h:<6} {n_kept:>3} of {len(d):>3} resets, {n_any} of {n_sc} solved scenes with at least one, "
              f"{sum(1 for r in scenes if r.get('half') == h)} more scenes gave none; "
              f"{secs / 60:.0f} min in all = {secs / 60 / max(n_kept, 1):.1f} min per kept"
              + (" (dry runs with a sweep: not a recording's time)" if any(r.get("sweep") for r in d) else ""))
    lost = sum(r.get("wall_s", 0) for r in scenes if r.get("half") not in ("crate", "near"))
    if lost:
        print(f"    scenes that failed before their half was known: {lost / 60:.0f} min")
    for k in sorted({r["draw"] for r in draws}):
        d = [r for r in draws if r["draw"] == k]
        print(f"    draw {k}: {sum(bool(r.get('kept')) for r in d):>3} of {len(d):>3}")

    def table(title, group):
        print(f"\n{title}")
        print(f"    {'':<14}{'n':>4}{'kept':>5}  {'start: stalk x / z mm':>24} {'speed':>6} {'pads':>5} {'nbr':>5} "
              f"{'1st cmd':>12} {'to close':>9} {'close r mm':>16} {'close mm/s':>14} {'frames':>7}")
        for key in sorted(group):
            d = group[key]
            v = [(r.get("recorded") or r.get("dry") or {}) for r in d]
            v9 = [x.get("v9") or {} for x in v]
            s0 = [x["stalk0_mm"] for x in v9 if x.get("stalk0_mm")]
            cr = [_r(x.get("close_off_grip_mm")) for x in v if x.get("close_off_grip_mm")]
            fc = [x["first_cmd_norm"] for x in v9 if "first_cmd_norm" in x]
            tc = [x["frames_to_close"] for x in v9 if "frames_to_close" in x]
            fr = [x["frames"] for x in v9 if x.get("frames")]
            sp = [x["stalk0_speed_mm_s"] for x in v9 if x.get("stalk0_speed_mm_s") is not None]
            nb = [x["neighbour0_mm"] for x in v9 if "neighbour0_mm" in x]
            pads = sum(1 for x in v9 if x.get("pad_contacts0"))
            cv = _speeds(v9)
            med = lambda xs: st.median(xs) if xs else float("nan")   # noqa: E731
            print(f"    {key:<14}{len(d):>4}{sum(bool(r.get('kept')) for r in d):>5}  "
                  f"{med([x[0] for x in s0]):>10.1f} /{med([x[2] for x in s0]):>6.1f} {'':>5} {med(sp):>6.0f} "
                  f"{pads:>5} {med(nb):>5.1f} {med(fc):>5.2f}/{max(fc, default=float('nan')):>5.2f} {med(tc):>9.0f} "
                  f"{med(cr):>5.2f}/{_q(cr, 0.95):>4.1f}/{max(cr, default=float('nan')):>4.1f} "
                  f"{med(cv):>5.1f}/{_q(cv, 0.95):>4.0f}/{max(cv, default=float('nan')):>3.0f} {med(fr):>7.0f}")
        print("    (start = first stored frame; speed mm/s; pads = resets starting with a spring pad on the truss; "
              "nbr = furthest a neighbour's fruit had moved by then, mm; 1st cmd = median/largest norm units from "
              "the arm; to close = stored frames before the close; close r = the stalk's offset across the jaw when "
              "the close began, median/95 %/largest; close mm/s = how fast it was moving across the jaw then, the "
              "same three; frames = stored per episode)")

    g = collections.defaultdict(list)
    for r in draws:
        n = r.get("reset") or {}
        if n:
            g[f"{n['kind']} {'+' if n['sign'] > 0 else '-'}"].append(r)
    table(f"per kind and sign ({'stored passes' if stored else 'dry runs'}, the code's own close box):", g)
    g = collections.defaultdict(list)
    for r in draws:
        n = r.get("reset") or {}
        if n.get("size_mm") is not None:
            g[f"{n['kind']} {'3-6' if n['size_mm'] < 6.5 else '6.5-10'} mm"].append(r)
    table("per size (side and short):", g)
    ends = collections.Counter(((r.get("recorded") or r.get("dry") or {}).get("v9") or {}).get("last_leg")
                               for r in draws if r.get("dry"))
    print(f"\nthe last stored frame's leg: {dict(ends)} (anything but to_crate = a carry shorter than 1 s)")
    bad = collections.Counter((r.get("reason") or "")[:75] for r in draws if not r.get("kept"))
    print("\nresets not kept, why:")
    for k, v in bad.most_common(10):
        print(f"    {v:>3} x {k}")
    sw = [r["sweep"] for r in draws if r.get("sweep")]
    if sw:
        print("\nthe close-box sweep (every reset played once per setting):")
        for i in range(len(sw[0])):
            x = [s_[i] for s_ in sw]
            cr = [_r(y.get("close_off_grip_mm")) for y in x if y.get("close_off_grip_mm")]
            tc = [(y.get("v9") or {}).get("frames_to_close") for y in x]
            tc = [t for t in tc if t is not None]
            cv = _speeds([y.get("v9") or {} for y in x])
            name = json.dumps(x[0]["setting"]) if x[0]["setting"] else "the code as it is"
            print(f"    {name:<52} ok {sum(y['ok'] for y in x):>3} of {len(x)}, "
                  f"line-up timed out {sum(y['align_timed_out'] for y in x):>2}, "
                  f"close r median {st.median(cr):.2f} / 95 % {_q(cr, 0.95):.1f} / largest {max(cr):.1f} mm, "
                  f"moving {st.median(cv):.1f} / {_q(cv, 0.95):.0f} / {max(cv):.0f} mm/s, "
                  f"frames to the close {st.median(tc):.0f} (largest {max(tc)})")
            why = collections.Counter((y.get("why") or "")[:60] for y in x if not y["ok"])
            if why:
                print(f"        not ok: {dict(why.most_common(4))}")



OPEN_CMD, SHUT_CMD = 20.0, 10.0     # eval_truss.CleanCut OPEN / SHUT: the jaw command's "open" and "closing" marks
STATES = pathlib.Path.home() / ".cache" / "blush_sim" / "states"      # config_so101_mujoco.state_log_dir


def cmd_part(a):
    """A stored part of reset episodes, from its files only (the dataset's numbers, its attempt log, the simulator's
    state logs): the storage and picture checks of every v6+ part (scripts/v6_check.storage), then per kept episode
    what the recorder promised. Exit 1 on a failed check."""
    import numpy as np

    sys.path.insert(0, str(HERE / "scripts"))
    import generate_truss as gt
    import v6_check as vc

    root, bad = vc.home() / a.repo_id, []

    def say(ok, text):
        print(f"   {'ok ' if ok else '⚠️ '} {text}")
        if not ok:
            bad.append(text)

    f, rows = vc.log_rows(a.repo_id)
    print(f"{a.repo_id}  (log {f.name if f else 'MISSING'})")
    eps, frames, mp4 = vc.storage(a.repo_id, root, say)
    kept = [r for r in rows if r.get("kept") and "episode_index" in r]
    df = vc.numbers(root)
    say(df["episode_index"].nunique() == len(kept) == eps,
        f"{len(kept)} kept by the log, {df['episode_index'].nunique()} episodes in the numbers, {eps} in the dataset")
    halves = collections.Counter(r["half"] for r in kept)
    if a.plan:
        quota = json.loads(open(a.plan).readline()).get("quota_half") or {}
        say(all(halves[h] <= n for h, n in quota.items()), f"per half of the row {dict(halves)}, the plan's {quota}")
        short = {h: n - halves[h] for h, n in quota.items() if halves[h] < n}
        if short:
            print(f"   short  {short} (the plan's scenes ran out: a top-up, not a redo)")
    marks = {}                                   # episode -> (state-log file, the reset's marker)
    for sj in sorted(STATES.glob("*/session.json")):
        for sc in json.loads(sj.read_text()).get("scenes", []):
            if sc.get("dataset") == a.repo_id and "reset" in sc:
                marks[sc["episode_index"]] = (sj.parent / f"scene{sc['gen']:03d}_seed{sc['seed']}.npz", sc)
    wrong = collections.defaultdict(list)
    gaps, moves, n_frames, ends = [], [], [], collections.Counter()
    for r in kept:
        g = df[df["episode_index"] == r["episode_index"]]
        act, st_ = vc.col(g, "action"), vc.col(g, "observation.state")
        env = vc.col(g, "observation.environment_state")
        v9 = r["recorded"]["v9"]
        n_frames.append(len(g))
        if len(g) != v9["frames"]:
            wrong["frames stored = the log's window"].append((r["seed"], len(g), v9["frames"]))
        if not (env == env[0]).all() or not np.allclose(env[0], r["env"], atol=1e-4) or not env[0][:4].any():
            wrong["cue numbers constant, the log's, with a box"].append(r["seed"])
        gap = float(np.abs(act[0, :5] - st_[0, :5]).max())
        gaps.append(gap)
        if gap >= gt.RESET_FIRST_CMD_MAX or abs(gap - v9["first_cmd_norm"]) > 0.01:
            wrong["first command near the arm, and as logged"].append((r["seed"], round(gap, 2), v9["first_cmd_norm"]))
        k = v9.get("frames_to_close")
        jaw = act[:, 5]
        if not (jaw[0] > OPEN_CMD and k and (jaw[:k] == jaw[0]).all() and jaw[k] < jaw[0] and (jaw < SHUT_CMD).any()):
            wrong["jaw open until the logged close frame, then closing"].append((r["seed"], k))
        last = np.abs(np.diff(act[-31:, :5], axis=0)).max(axis=1)      # the last second's commands, frame to frame
        moves.append(float(np.abs(act[-1, :5] - act[-31, :5]).max()))
        ends[v9.get("last_leg")] += 1
        # a carry shorter than 1 s runs on into the lowering or the release (holds): counted, not a failure
        if v9.get("last_leg") == "to_crate" and not (last > 0).all():
            wrong["last second is the carry (the command moves every frame)"].append(
                (r["seed"], int((last == 0).sum())))
        if r["episode_index"] not in marks:
            wrong["state log marked as a reset"].append(r["seed"])
        else:
            npz, sc = marks[r["episode_index"]]
            row0 = sc["reset"]["state_row_of_frame0"]
            S = np.load(npz)["state"]
            # normal episodes: frame i = row i, one more row after the last frame; a reset has the start frame first
            if len(S) != len(g) + row0 + 1 or not np.allclose(S[row0:row0 + len(g)], st_, atol=1e-4):
                wrong["state log: stored frame i = row i + 1"].append((r["seed"], len(S), len(g)))
    for what in ("frames stored = the log's window", "cue numbers constant, the log's, with a box",
                 "first command near the arm, and as logged", "jaw open until the logged close frame, then closing",
                 "last second is the carry (the command moves every frame)", "state log marked as a reset",
                 "state log: stored frame i = row i + 1"):
        say(not wrong[what], what + (f": NOT {wrong[what][:6]}" if wrong[what] else ""))
    if kept:
        kinds = collections.Counter((r["reset"]["kind"], "+" if r["reset"]["sign"] > 0 else "-") for r in kept)
        print(f"      kinds {dict(sorted(kinds.items()))}")
        print(f"      first command minus the arm: median {st.median(gaps):.2f}, largest {max(gaps):.2f} norm units "
              f"(bar {gt.RESET_FIRST_CMD_MAX}; v7_s5's episodes start at a median 1.57, cmd_gap_at_stalk.py)")
        print(f"      the command's travel over the last stored second: median {st.median(moves):.1f}, smallest "
              f"{min(moves):.1f} norm units; the last stored frame's leg: {dict(ends)}")
        print(f"      frames per episode: median {st.median(n_frames):.0f} ({min(n_frames)}-{max(n_frames)}); "
              f"{mp4 / 1e6 / max(eps, 1):.2f} MB of video per episode ({frames} frames, {mp4 / 1e6:.0f} MB)")
        secs = sum(r.get("wall_s", 0) for r in rows)
        print(f"      {secs / 60:.0f} min of work by the log = {secs / 60 / len(kept):.1f} min per kept episode; "
              f"{len(rows) - len(kept)} log lines not kept")
    print("part: all checks pass" if not bad else f"part: {len(bad)} check(s) FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
