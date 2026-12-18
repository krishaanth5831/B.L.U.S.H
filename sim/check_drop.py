#!/usr/bin/env python3
"""check_drop.py: the checks of drop_injector.py (v9 stage C, step 8). CPU physics only: the scripted teacher, no
policy, no dataset, nothing recorded. K7 2026-12-17: "and then start with stage c".

    python check_drop.py --scenes 3                               # 3 scenes, both kinds, both modes: PASS / FAIL
    python check_drop.py --scenes 40 --modes jaw --out <folder>   # a survey of where forced drops land
    python check_drop.py --watch --seed 9990000 --kind cut        # one drop in a MuJoCo window at real time
    python check_drop.py --watch --seed 9990000 --kind carry --mode pads

The teacher (truss_teacher.TrussTeacher, as check_teacher.run plays it) harvests a scene; the injector makes the cut
truss slip out of the jaw while the jaw stays shut. Per scene and per (kind, mode):
  1. did the injector fire, did the truss then leave the jaw with the jaw still commanded shut, and did the contact
     come back?
  2. where does the truss lie AFTER_S after the drop and when the teacher's plan has ended (stage A's classes)?
  3. the default-off proof: the commands of the run, up to and with the frame the drop fires, are those of a run
     without any injector, bit for bit; a run with an inert injector (spec None) is compared over the whole run.
PASS = 3 holds for every run, and in mode "jaw" every drop that fired lost the truss with the jaw shut and got its
contact back. Mode "pads" is reported, not judged (2026-12-18, 40 scenes: in 37 of 80 drops it left the truss in
the shut jaw for more than 1 s).

Scene: as the standard test and the stage C reach check build it (world crate23, rig trio, layout rig base, jaw v5,
no domain randomisation, settle 1 s, no start jitter). ⚠️ truss_scene.set_world before the robot is made. A scene
whose target is not the one its seed list names is not used.
One plan per scene, replayed after robot.new_scene(seed) for every run (generate_truss.play's pattern: plan.reset(),
d_live / m_live follow the new build), so every run of a scene plays the same plan.

Writes nothing unless --out is given (then <out>/runs.jsonl and <out>/summary.md). lerobot-mj4 env, outside the
Claude sandbox (EGL for the scene's first picture), under a memory cap:
  systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 python check_drop.py --scenes 3
"""
import argparse
import collections
import gc
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

WORLD = "crate23"          # the test lists' and the recordings' world (scripts/gpu_chain.sh FLAGS "--world crate23")
SEEDS = HERE / "heldout_v7.jsonl"   # teacher-solvable test scenes (seed + target), the default list
AFTER_S = 1.5              # the first landing reading: this long after the drop fired. My pick: the fall from the
#                            cut height takes about 0.3 s; stage A's survey read landings at the scene's end
STILL_S = 0.5              # "lies still" at the end: the stalk centres moved less than STILL_MM over this long
STILL_MM = 1.0             # my pick, unverified


def make_robot(watch=False):
    """The stage C reach check's robot (the standard test's scene), with the start jitter off as check_teacher's."""
    from lerobot.utils.import_utils import register_third_party_plugins
    register_third_party_plugins()
    from lerobot_robot_so101_mujoco import SO101Mujoco, SO101MujocoConfig
    import expert
    cfg = SO101MujocoConfig(id="sim", seed=0, viewer=watch, overlay="true_box", realtime=False, fps=expert.FPS,
                            domain_rand=False, settle_s=1.0, snap_to_first_action=False, yolo_weights=None,
                            state_log_dir=None, rig="trio", layout_rig="base", jaw="v5", layout_jaw=None,
                            start_jitter_deg=0.0)
    robot = SO101Mujoco(cfg)
    robot.connect()
    return robot


def _spans(phases):
    c = 0
    for n, cnt in phases:
        yield n, c, c + cnt
        c += cnt


def play(robot, T, k, spec, di, gt, expert, inert=False, realtime=False):
    """One run of plan T on the scene the robot holds now. spec None and inert False: no injector object at all."""
    T.reset()
    if hasattr(T, "d_live"):
        T.d_live, T.m_live = robot.d, robot.m
    inj = di.DropInjector(robot, spec, k) if (spec is not None or inert) else None
    watch = gt.Watch(robot)
    t0 = float(robot.d.time)
    m, d = robot.m, robot.d
    stalk = [m.geom(n).id for n in robot.info["trusses"][k]["geoms"]]
    acts, fire, land_after, grip_after = [], None, None, []
    trail = collections.deque(maxlen=int(round(STILL_S * expert.FPS)) + 1)
    while not T.done:
        t_f = time.time()
        a = T.act(robot._present_norm())
        robot.send_action(a)
        watch.step(a)
        acts.append([a[f"{j}.pos"] for j in expert.arm_map.JOINTS])
        if inj is not None and inj.step(a["gripper.pos"]) == "fired":
            fire = len(acts) - 1
            if realtime:
                print(f"  the drop fires at {d.time - t0:.2f} s", flush=True)
        trail.append(np.array([d.geom_xpos[g].copy() for g in stalk]))
        if fire is not None:
            if d.time - inj.t_fire <= 1.0:
                grip_after.append(float(robot._present_norm()[5]))
            if land_after is None and d.time - inj.t_fire >= AFTER_S - 1e-9:
                land_after = di.landing(robot, k)
        if realtime:
            time.sleep(max(0.0, 1 / expert.FPS - (time.time() - t_f)))
    ok, why = gt.judge(robot, T, t0, watch)
    cls, detail, facts = di.landing(robot, k)
    moved = float(np.linalg.norm(trail[-1] - trail[0], axis=1).max() * 1000) if len(trail) > 1 else None
    out = dict(frames=len(acts), seconds=round(float(d.time) - t0, 2), solved=bool(ok), judge=why,
               cut_t=None if robot.cutters[k].cut_t is None else round(float(robot.cutters[k].cut_t) - t0, 3),
               landing_end=[cls, detail], facts_end=facts, moved_last_mm=None if moved is None else round(moved, 2),
               still_at_end=None if moved is None else bool(moved < STILL_MM), fire_frame=fire,
               phases=[[n, int(c)] for n, c in T.phases])
    if inj is not None:
        out["report"] = inj.report()
        if fire is not None:
            out.update(landing_after=None if land_after is None else [land_after[0], land_after[1]],
                       facts_after=None if land_after is None else land_after[2],
                       grip_norm_1s_after_fire=[round(min(grip_after), 2), round(max(grip_after), 2)],
                       fire_leg=next((n for n, c0, c1 in _spans(T.phases) if c0 <= fire < c1), "after"))
        inj.close()
    return out, np.array(acts)


def jsonable(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def line(kd, md, res, same, upto):
    rep = res.get("report", {})
    af = rep.get("at_fire") or {}
    s = f"  {kd:5s} {md:4s}: {rep.get('injector')}" + (f" ({rep.get('why_not')})" if rep.get("why_not") else "")
    if res["fire_frame"] is None:
        return s + f"; end: {res['landing_end']}; judge: {res['judge']}; same as plain={same} ({upto} frames)"
    return s + (f"; fired {af.get('since_cut_s')} s after the cut in {res.get('fire_leg')}, stalk "
                f"{af.get('stalk_to_jaw_mm')} mm from the jaw, {af.get('pad_contacts')} pad contacts; lost="
                f"{rep.get('lost')} after {rep.get('lost_after_s')} s, jaw shut then={rep.get('jaw_shut_at_loss')}, "
                f"contact off {rep.get('off_s')} s (still off={rep.get('still_off')}); after {AFTER_S} s: "
                f"{res.get('landing_after')}; end: {res['landing_end']}, still={res['still_at_end']}; judge: "
                f"{res['judge']}; same before the drop={same} ({upto} frames)")


def summary(rows, kinds, modes, head):
    L = ["# check_drop summary", "", head, ""]
    plain = [r for r in rows if r.get("run") == "plain"]
    unused = [r for r in rows if r.get("run") == "scene"]
    L += [f"Scenes used: {len(plain)} of {len(plain) + len(unused)}; the teacher's first plan alone solved "
          f"{sum(r['solved'] for r in plain)} of them.", ""]
    inert = [r for r in rows if r.get("run") == "inert"]
    if inert:
        L += [f"Inert injector: {sum(r['same_before_fire'] for r in inert)} of {len(inert)} runs gave the plain run's "
              f"commands bit for bit, whole run.", ""]
    L += ["| Kind | Mode | Runs | Fired | Lost from the jaw | Jaw shut at the loss | Lost after, s (median; max) | "
          "Contact back | Same as plain up to the drop | Solved anyway |", "|---|---|---|---|---|---|---|---|---|---|"]
    for kd in kinds:
        for md in modes:
            rs = [r for r in rows if r.get("run") == "drop" and r["kind"] == kd and r["mode"] == md]
            fired = [r for r in rs if r["fire_frame"] is not None]
            lost = [r for r in fired if r["report"]["lost"]]
            la = sorted(r["report"]["lost_after_s"] for r in lost)
            L.append(f"| {kd} | {md} | {len(rs)} | {len(fired)} | {len(lost)} | "
                     f"{sum(bool(r['report']['jaw_shut_at_loss']) for r in lost)} | "
                     f"{f'{la[len(la) // 2]}; {la[-1]}' if la else '-'} | "
                     f"{sum(not r['report']['still_off'] for r in fired)} | "
                     f"{sum(r['same_before_fire'] for r in rs)} of {len(rs)} | {sum(r['solved'] for r in rs)} |")
    for when, key in ((f"{AFTER_S} s after the drop", "landing_after"), ("at the end of the plan", "landing_end")):
        L += ["", f"Where the truss lies {when} (runs that fired and lost the truss):", "",
              "| Kind | Mode | Landing | Runs |", "|---|---|---|---|"]
        for kd in kinds:
            for md in modes:
                rs = [r for r in rows if r.get("run") == "drop" and r["kind"] == kd and r["mode"] == md
                      and r["fire_frame"] is not None and r["report"]["lost"]]
                c = collections.Counter(" / ".join(x for x in (r.get(key) or ["not read", ""]) if x) for r in rs)
                L += [f"| {kd} | {md} | {name} | {cnt} |" for name, cnt in c.most_common()]
    notfired = [r for r in rows if r.get("run") == "drop" and r["fire_frame"] is None]
    if notfired:
        c = collections.Counter((r["kind"], r["mode"], r["report"].get("why_not")) for r in notfired)
        L += ["", "Did not fire:", ""] + [f"- {kd} / {md}: {why}: {cnt}" for (kd, md, why), cnt in c.most_common()]
    return L


def verdict(rows):
    """The PASS / FAIL lines (the docstring's rule)."""
    drops = [r for r in rows if r.get("run") == "drop"]
    inert = [r for r in rows if r.get("run") == "inert"]
    jaw = [r for r in drops if r["mode"] == "jaw" and r["fire_frame"] is not None]
    checks = [
        ("an inert injector changes nothing (whole run)", all(r["same_before_fire"] for r in inert), len(inert)),
        ("an armed injector changes nothing before it fires", all(r["same_before_fire"] for r in drops), len(drops)),
        ("mode jaw: every fired drop lost the truss with the jaw commanded shut",
         all(r["report"]["lost"] and r["report"]["jaw_shut_at_loss"] for r in jaw), len(jaw)),
        ("mode jaw: the contact came back in every fired drop", all(not r["report"]["still_off"] for r in jaw),
         len(jaw)),
    ]
    out, ok = [], True
    for name, good, n in checks:
        out.append(f"{'PASS' if good and n else 'FAIL' if n else 'NOT RUN'}: {name} ({n} runs)")
        ok = ok and (good or not n)
    return out, ok and bool(drops)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds-from", default=str(SEEDS), help="a seed list (jsonl rows with seed and target)")
    ap.add_argument("--scenes", type=int, default=3)
    ap.add_argument("--offset", type=int, default=0, help="skip this many scenes of the list first")
    ap.add_argument("--kinds", default="cut,carry")
    ap.add_argument("--modes", default="pads,jaw")
    ap.add_argument("--inert", type=int, default=1, help="scenes (from the first) that also get an inert-injector run")
    ap.add_argument("--out", default=None, help="a new folder for runs.jsonl and summary.md (default: print only)")
    ap.add_argument("--watch", action="store_true", help="one drop in a MuJoCo window at real time (needs --seed)")
    ap.add_argument("--seed", type=int, default=None, help="--watch: the scene")
    ap.add_argument("--kind", default="cut", choices=("cut", "carry"), help="--watch: the drop")
    ap.add_argument("--mode", default=None, help="--watch: pads or jaw (default: drop_injector.MODE)")
    a = ap.parse_args()

    import expert
    import generate_truss as gt
    import truss_scene as ts
    import truss_teacher as tt
    import drop_injector as di

    ts.set_world(WORLD)                          # ⚠️ before the robot is made
    if ts.world_name() != WORLD:
        sys.exit(f"⚠️ the world is {ts.world_name()}, not {WORLD}: nothing run")

    if a.watch:
        if a.seed is None:
            sys.exit("--watch needs --seed")
        robot = make_robot(watch=True)
        robot.new_scene(a.seed, log=False)
        robot.get_observation()
        k = robot._tgt_k
        if k is None:
            sys.exit(f"seed {a.seed}: no target")
        T = tt.TrussTeacher(robot.m, robot.d, robot.info, k).plan()
        spec = di.draw(a.seed, kind=a.kind, mode=a.mode)
        print(f"seed {a.seed}, target {robot.info['trusses'][k]['name']}: {spec}", flush=True)
        res, _ = play(robot, T, k, spec, di, gt, expert, realtime=True)
        print(line(spec.kind, spec.mode, res, "not compared", 0), flush=True)
        time.sleep(3.0)                          # leave the window up for a look at where the truss lies
        return

    out = None
    if a.out:
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        if (out / "runs.jsonl").exists():
            sys.exit(f"⚠️ {out / 'runs.jsonl'} exists: give a new --out")
    scenes = [json.loads(l) for l in open(a.seeds_from) if l.strip()][a.offset:a.offset + a.scenes]
    kinds, modes = a.kinds.split(","), a.modes.split(",")
    head = (f"World {ts.world_name()}; seed list `{pathlib.Path(a.seeds_from).name}`, offset {a.offset}, "
            f"{len(scenes)} scenes; kinds {kinds}; modes {modes}; contact off for {di.OFF_S} s; landings read "
            f"{AFTER_S} s after the drop and at the end of the teacher's plan.")
    print(head, flush=True)
    robot = make_robot()
    rows = []

    def keep(row):
        rows.append(row)
        if out is not None:
            with open(out / "runs.jsonl", "a") as f:
                f.write(json.dumps(row, default=jsonable) + "\n")

    for n, sc in enumerate(scenes):
        seed = int(sc["seed"])
        gc.collect()                             # the teacher's search generator cycle (check_teacher.run)
        robot.new_scene(seed, log=False)
        robot.get_observation()
        k = robot._tgt_k
        name = None if k is None else robot.info["trusses"][k]["name"]
        if k is None or (sc.get("target") and name != sc["target"]):
            keep(dict(seed=seed, run="scene", used=False, why=f"target {name}, the list says {sc.get('target')}"))
            print(f"seed {seed}: ⚠️ target {name}, the list says {sc.get('target')}: not used", flush=True)
            continue
        t_plan = time.time()
        try:
            T = tt.TrussTeacher(robot.m, robot.d, robot.info, k).plan()
        except tt.PlanError as e:
            keep(dict(seed=seed, run="scene", used=False, why=f"no plan: {e}"))
            print(f"seed {seed}: no plan ({e}): not used", flush=True)
            continue
        plan_s = round(time.time() - t_plan, 1)
        res, acts0 = play(robot, T, k, None, di, gt, expert)
        keep(dict(seed=seed, target=name, run="plain", plan_s=plan_s, **res))
        print(f"seed {seed} {name}: plain solved={res['solved']} ({res['judge']}), cut at {res['cut_t']} s, "
              f"{res['frames']} frames, plan {plan_s} s", flush=True)
        todo = [("inert", None, None)] if n < a.inert else []
        todo += [("drop", kd, md) for kd in kinds for md in modes]
        for run, kd, md in todo:
            robot.new_scene(seed, log=False)
            robot.get_observation()
            if robot._tgt_k != k:
                sys.exit(f"⚠️ seed {seed}: the rebuilt scene's target changed ({robot._tgt_k} != {k})")
            spec = None if run == "inert" else di.draw(seed, kind=kd, mode=md)
            res, acts = play(robot, T, k, spec, di, gt, expert, inert=run == "inert")
            upto = min(len(acts) if res["fire_frame"] is None else res["fire_frame"] + 1, len(acts0))
            same = bool(np.array_equal(acts[:upto], acts0[:upto])) and (res["fire_frame"] is not None
                                                                        or len(acts) == len(acts0))
            diff = float(np.abs(acts[:upto] - acts0[:upto]).max()) if upto else 0.0
            keep(dict(seed=seed, target=name, run=run, kind=kd, mode=md, same_before_fire=same,
                      frames_compared=int(upto), max_cmd_diff=diff, **res))
            if run == "inert":
                print(f"  inert: same commands as plain over {upto} frames: {same}; solved={res['solved']}", flush=True)
            else:
                print(line(kd, md, res, same, upto), flush=True)

    L = summary(rows, kinds, modes, head)
    v, ok = verdict(rows)
    L += [""] + v
    if out is not None:
        (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
