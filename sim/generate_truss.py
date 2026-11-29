#!/usr/bin/env python3
"""Scripted whole-truss harvesting episodes: truss_expert.py instead of a person on the leader (K7, 2026-11-03).

    python generate_truss.py --pilot --watch            # 5 episodes into ..._pilot, MuJoCo window at real time
    python generate_truss.py --dry --episodes 20        # plan + dry run + judge only: keep rate and time, no dataset
    python generate_truss.py --dry --watch --seed-start 200007 --episodes 1   # watch one in the MuJoCo window
    python generate_truss.py                            # 200 episodes, rig "base", into krish5831/blush_sim_truss_v3
    python generate_truss.py --episodes 200 --repo-id krish5831/blush_sim_truss_v2 --rig base --start-jitter-deg 3 \
        --hold-share 0.10 --balance --seed-start 7600000   # how blush_sim_truss_v2 was recorded (rig "base")
    python generate_truss.py --teacher --one-layout --seed-start 9100009 --episodes 50 --no-dr --no-yolo \
        --noise-share 1.0 --repo-id krish5831/blush_sim_teacher_onelayout_v1   # post-mortem step 1: one layout
    python generate_truss.py --teacher --no-dr --no-yolo --balance --hold-share 0.10 --noise-share 0.5 \
        --seed-start 9300000 --episodes 150 --part-size 25 --repo-id krish5831/blush_sim_teacher_v3_s0  # step 2, 1 of 4

Per scene seed: build the truss scene (domain randomisation on, settle 1 s), take
the first frame (the truss YOLO, or the true box, picks the ready truss and its cut point), plan, then
  1. dry run: play the plan with physics only, judge it;
  2. if it passed: rebuild the same seed, play the same plan again and record every frame like lerobot-record
     does, plus observation.environment_state = the target truss's box + cut point (truss_target.ENV_NAMES).
     Judged again; a mismatch is discarded.
Kept if, at the last frame (judge()): the target truss was cut and lies whole in the crate; no other truss was
cut; no fruit came off anywhere (the target's included); no other truss or its fruit moved more than
NEIGHBOUR_MOVE_M at any frame (K7: "doesn't affect other tomatoes"); no physics warnings; the arm is back at
the start pose. A scene that fails is planned again (PLAN_TRIES), with a fresh draw of cut point and routes.

Mix: MISS_SHARE of the kept episodes first close SHORT of the stalk, open, back off and go in again (recovery
from a missed close; act_box_v1 never saw one, 2026-11-03 analysis), steered while generating.

Writes: the dataset (~/.cache/huggingface/lerobot/<repo-id>), the sim state log (~/.cache/blush_sim/states/),
the attempt log (~/.cache/blush_sim/truss/<name>_<stamp>.jsonl). Never pushes to the Hub.
Run in the lerobot-mj4 env under the memory cap (README / CLAUDE.md):
  BLUSH_RIPENESS_PYTHON=$PWD/scripts/capped_ripeness_python.sh systemd-run --user --scope -q -p MemoryMax=9G \\
      -p MemorySwapMax=0 python generate_truss.py ...
"""
import argparse
import collections
import gc
import json
import os
import pathlib
import re
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cameras  # noqa: E402
import expert  # noqa: E402
import picture_store  # noqa: E402
import scene  # noqa: E402
import truss_expert as tx  # noqa: E402
import truss_scene as ts  # noqa: E402
import truss_target as ttg  # noqa: E402
import truss_ik  # noqa: E402
import truss_teacher as tt  # noqa: E402

# ⚠️ Not harvest/harvest.env's TASK: that string is the real rig's single-fruit placeholder. Truss harvesting
# is a different task; this string goes with it (K7 decides the real rig's wording when it records trusses).
TASK = "Cut the ready tomato truss in the green box at the cross and put it in the crate."
MISS_SHARE = 0.25                # K7 2026-11-03 (plan point 4: ~25 % recovery episodes)
PLAN_TRIES = 3                   # plans per seed before it's skipped (retry instead of discarding, plan point 2)
NEIGHBOUR_MOVE_M = 0.015         # any other truss's fruit may swing this far at most (plan point 2, guess)
# Rig "base" data mix (K7 2026-11-06, SockBot lessons): "nothing to pick" episodes, no truss ready, the arm holds its
# start pose for HOLD_S (his biggest lesson: the policy never saw what not reaching looks like). He capped them near
# 10 % of the set; the scripted episodes start with a 0.5-1.5 s hold of their own (design choice).
HOLD_SHARE = 0.10
HOLD_S = (4.0, 6.0)
# Targets spread along the row: blush_sim_truss_v1 had 98 of 200 targets on the left-most stem and 6 on the right-most
# (attempt log, 2026-11-06), as S.H.E.A.R's v0 had 180/34/0 cuts on its 3 plants. A seed whose target falls in a part
# of the row (BALANCE_BINS along truss_scene.STEM_X) already holding more than BALANCE_MAX_SHARE of the kept episodes
# is skipped before planning (cheap), once BALANCE_AFTER episodes are kept (design choice).
BALANCE_BINS, BALANCE_MAX_SHARE, BALANCE_AFTER = 4, 0.35, 8
# A seed plan (--seeds with a "quota" line; K7 2026-11-26 "more varied episodes", post-mortem step 6 "about 50
# episodes per position and height"): a cut episode's CELL is where its cut point hangs at the start frame, the row
# part (BALANCE_BINS along STEM_X: edges 0.27 / 0.34 / 0.41) x the height (CELL_Z_EDGES). Dataset v5's 734 scored
# cut scenes per cell, x0..x3 for z0 | z1 | z2: 87 56 67 45 | 61 48 51 68 | 82 70 35 64 (camera_score rank).
CELL_Z_EDGES = (0.20, 0.26)      # thirds of the cut points' heights in dataset v5 (0.13-0.31 m)
START_TOL_NORM = 3.0             # max norm units off the start pose at the end (as the single-fruit generator, guess)
LOG_DIR = pathlib.Path.home() / ".cache" / "blush_sim" / "truss"
# The next dataset: v2 (rig "base") is the current one, v1 (birdseye) was deleted 2026-11-08 at K7's request.
DEFAULT_REPO = "krish5831/blush_sim_truss_v3"
YOLO_TRUSS = HERE.parent / "runs" / "yolo_truss" / "truss_v1" / "weights" / "best.pt"
# --teacher (post-mortem step 1+, 2026-11-11): the closed-loop teacher (truss_teacher.py) instead of the v2 planner,
# with DART-style noise (Laskey et al. 2017): the arm EXECUTES the teacher's command plus noise, the dataset records
# the teacher's clean command (the label) for the state the arm is really in, so the policy sees off-path states and
# what to do there. The noise: per arm joint an AR(1) process, stationary std NOISE_NORM (norm units, ~1.5-1.8 deg
# each), NOISE_RHO per frame (~0.3 s correlation at 30 fps); its seed per episode is logged, so the executed
# commands can be rebuilt (a replay of the recorded CLEAN actions won't reproduce a noisy episode).
NOISE_NORM = 1.0                 # guess, unverified: aims at ~1 cm at the jaw; the push test recovered from 1 cm
NOISE_RHO = 0.9                  # guess, unverified
NOISE_SHARE = 0.5                # share of teacher episodes with noise (post-mortem 6.2: "on about half")
# No noise at the stalk, at the crate or going home (the judge wants the arm within START_TOL_NORM of the start pose
# 0.3 s after the return); half on the slide (2 cm pushes there failed 4 of 18 in check_teacher.py push).
NOISE_OFF = {"settle_at_stalk", "close_cut", "squeeze", "settle_above", "lower", "release", "drop", "lift", "return",
             "hold_end", "align_at_stalk"}
# settle_above, lift: the v6 teacher's (truss_teacher V6_*); align_at_stalk: v7's line-up, where the arm must come
# back onto the stalk undisturbed
NOISE_SCALE = {"slide_in": 0.5, "wobble_at_stalk": 0.5}   # wobble: half-strength AR on top of v7's held offset
# v7 (--stalk-wobble, K7 2026-11-29): in wobble_at_stalk the executed command = label + the teacher's held offset
# (truss_teacher.v7_offset["dq_norm"], short or aside) + the AR noise, all faded in and out over V7_FADE_S at the
# leg's ends, so the arm isn't kicked with the open jaw around the stalk and ends the leg back near the label.
# (First dry run with AR noise alone, 1.0, half a sine: the stalk moved only ~2-3 mm in the jaw; truss_teacher V7_*.)
NOISE_WINDOW = ("wobble_at_stalk",)
# Legs where the recorder notes the stalk's offset in the jaw (--stalk-trace; close_off_grip_mm always): the open jaw
# at the stalk, before the close
STALK_LEGS = ("slide_in", "wobble_at_stalk", "align_at_stalk", "settle_at_stalk", "close_cut")
# --retries (teacher v5, 2026-11-18): a scene whose dry run fails gets the teacher's next plan (TrussTeacher.next_plan),
# up to this many more dry runs. ⚠️ The teacher's model of where a dropped truss lands is off by 42-131 mm against the
# 5-33 mm of room it plans for (post-mortem §6.11, 2026-11-17), so the dry run is the judge of a release: a truss that
# lands outside, or loses a fruit while lowered or dropped, retries the same cut with the next release pose
# (RELEASE_PHASES); any other failure the next candidate. A retry is not available to a finisher mid-episode: the
# first plan's result is logged too (tries[0]).
RETRIES = 6                      # guess: the release fallback's kept plans used alternates 1-3, at most 6 (2026-11-17)
# Where a failure happened decides the retry: from the carry on (to_crate depends on the release pose too) the same cut
# with the next release pose; before it, the next candidate with another approach (TrussTeacher.next_plan
# avoid_approach: neighbour mode, approach angle and stalk tilt). ⚠️ Without that, 9900005 retried 5 candidates that
# differed only in the cut point (1-2 mm apart) and moved the same neighbour fruit 62-68 mm each time (2026-11-18).
RELEASE_PHASES = {"to_crate", "settle_above", "lower", "release", "drop", "lift", "return", "hold_end"}
STALL_RAD_S = 0.05               # Watch: a joint slower than this counts as standing still (guess)
# The post-mortem's data filter (§6.2: "drop episodes with collisions, forces over the limits, or jerky motion"),
# judged since 2026-11-18. Limits about twice the worst of 59 clean teacher v5 dry runs on the held-out seeds (arm on
# the greenhouse / crate / table: 0 N in all; a servo stalled at its force limit: at most 9 frames running; command
# step 3.03 and change of step 2.93 norm units per frame at most), so they catch a collision, a stall or a jump, not
# the teacher's normal motion.
STRAIN_HARD_N = 2.0
STRAIN_STALL_FRAMES = 15
STRAIN_CMD_STEP = 6.0
STRAIN_CMD_ACC = 6.0


def strain_failure(watch):
    """Why the run breaks the data filter (STRAIN_*), or None."""
    st = watch.strain()
    if st["hard_n"] > STRAIN_HARD_N:
        return f"the arm pressed {st['hard_pair']} with {st['hard_n']:.1f} N"
    if st["sat_run"] > STRAIN_STALL_FRAMES:
        return f"{st['sat_joint']} stalled at its force limit {st['sat_run']} frames"
    if st["cmd_step"] > STRAIN_CMD_STEP or st["cmd_acc"] > STRAIN_CMD_ACC:
        return f"jerky command (step {st['cmd_step']}, change {st['cmd_acc']} norm per frame)"
    return None


# ⚠️ The sim is deterministic: a plan with the same release pose and retreat as one that failed from the carry on fails
# the same way. Traced 2026-11-25 (base_grid.py attempts, v6 base 0.34/0.14): 9730016, 019 and 027 spent 20 of 21 dry
# runs on ONE release pose each (next candidates reuse it), all failing at the same point of the same leg. With
# RETRY_DEDUP the retry skips such plans (unjudged, not counted) for the next one with a new (release pose, retreat).
RETRY_DEDUP = False              # off until the A/B (base_grid --dedup)
DEDUP_SKIP_MAX = 60              # plans skipped looking for a new one before giving up (guess)


def retry_key(meta):
    """What a carry failure depends on: the release point (mm) and the retreat option."""
    return tuple(round(float(v), 3) for v in meta.get("release_point") or ()), str(meta.get("retreat_option"))


def next_plan_after(plan, why, failed, dedup=None):
    """The teacher's next plan after a failed dry run (why), as before: from the carry on the same cut with the next
    release pose, else the next candidate with another approach. dedup (default RETRY_DEDUP): also skip plans whose
    retry_key already failed from the carry on in this scene (failed: the scene's set, updated here). PlanError when
    none is left."""
    dedup = RETRY_DEDUP if dedup is None else dedup
    same = release_failure(why)
    if same:
        failed.add(retry_key(plan.meta))
    plan.next_plan(same_candidate=same, avoid_approach=not same)
    if dedup:
        for _ in range(DEDUP_SKIP_MAX):
            if retry_key(plan.meta) not in failed:
                return plan
            plan.next_plan(same_candidate=True)       # the same candidate's next release pose, then the next candidate
        raise tx.PlanError(f"only repeats of failed release poses left after {DEDUP_SKIP_MAX} skipped")
    return plan


def release_failure(why):
    """A dry run's failure that the carry or the release decided (generate_truss.judge's reasons)."""
    if "not (all) in the crate" in why or "off the start pose" in why:   # the way home depends on the release pose
        return True
    if why.startswith("fruit came off") or why.startswith("moved a neighbour"):
        phases = re.findall(r" in (\w+)[')]", why)
        return bool(phases) and all(ph in RELEASE_PHASES for ph in phases)
    return False


class Noise:
    """The executed command = the teacher's label + an AR(1) noise per arm joint (gripper untouched)."""

    def __init__(self, sigma, rho, seed, episode):
        self.sigma, self.rho = sigma, rho
        self.rng = np.random.default_rng([seed, episode, 0xDA27])
        self.n = np.zeros(5)
        self.max = 0.0
        self.leg, self.i_leg = None, 0         # NOISE_WINDOW: frames into the current leg
        self.v7 = None                         # play() sets the teacher's v7_offset (dict: dq_norm, frames)

    def __call__(self, leg, act):
        # the process steps every frame, also where it's switched off, so a leg's noise doesn't depend on the last
        self.n = self.rho * self.n + self.sigma * np.sqrt(1 - self.rho ** 2) * self.rng.normal(size=5)
        if leg != self.leg:
            self.leg, self.i_leg = leg, 0
        k = 0.0 if leg in NOISE_OFF else NOISE_SCALE.get(leg, 1.0)
        held = np.zeros(5)
        if leg in NOISE_WINDOW:                # v7: the held offset + AR, faded in and out (trapezoid)
            v7 = self.v7 or {}
            n_win = max(1, int(v7.get("frames") or 1))
            n_fade = max(1, int(round(tt.V7_FADE_S * expert.FPS)))
            w = float(np.clip(min((self.i_leg + 0.5) / n_fade, (n_win - self.i_leg - 0.5) / n_fade), 0.0, 1.0))
            k *= w
            held = w * np.asarray(v7.get("dq_norm") or np.zeros(5), float)
        self.i_leg += 1
        out = dict(act)
        for j, v in zip(expert.arm_map.JOINTS[:5], k * self.n + held):
            out[f"{j}.pos"] += float(v)
        self.max = max(self.max, float(np.abs(k * self.n + held).max()))
        return out


class Watch:
    """Per frame: how far every other truss's fruit has moved from where it hung at the first frame. And the strain
    the post-mortem's data filter names (§6.2: "drop episodes with collisions, forces over the limits, or jerky
    motion"; 2026-11-18, logged per run as strain(), not judged yet): the largest contact force between the arm and
    the greenhouse / crate / table; the frames an arm servo sat at its force limit while its joint stood still (a
    stall: pressing on something; at full speed a position servo sits at its limit too, 301 of 473 frames in a clean
    run), the longest such run and its joint; and the largest step and change of step of the commanded arm joints
    (norm units per frame; the label, what the dataset records)."""

    def __init__(self, robot):
        m, d, k = robot.m, robot.d, robot._tgt_k
        self.ids = np.array([m.body(f["tomato"]).id for j, t in enumerate(robot.info["trusses"]) if j != k
                             for f in t["fruit"]], int)
        self.names = [f["tomato"] for j, t in enumerate(robot.info["trusses"]) if j != k for f in t["fruit"]]
        self.p0 = robot.d.xpos[self.ids].copy() if len(self.ids) else np.zeros((0, 3))
        self.max = 0.0
        self.worst, self.worst_t = None, None
        self.over, self.over_t = None, None      # the first fruit past NEIGHBOUR_MOVE_M, and when
        self.d, self.m = d, m
        body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        truss = {n for t in robot.info["trusses"] for n in t["geoms"] + [f["geom"] for f in t["fruit"]]}
        self.arm = np.array([b.startswith("arm/") for b in body])
        self.hard = np.array([not self.arm[g] and (m.geom(g).name or "") not in truss
                              and bool(m.geom_contype[g] or m.geom_conaffinity[g]) for g in range(m.ngeom)])
        q_ids, u_ids = scene.arm_ids(m)
        self.u = u_ids[:5]
        self.dof = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in self.u])
        self.flim = np.abs(m.actuator_forcerange[self.u]).max(1)
        self.hard_n, self.hard_pair, self.sat, self.sat_run, self.sat_max_run = 0.0, None, 0, 0, 0
        self.sat_joint = np.zeros(5, int)
        self.cmd = []
        self._f6 = np.zeros(6)

    def step(self, cmd=None):
        d, m = self.d, self.m
        if len(self.ids):
            dist = np.linalg.norm(d.xpos[self.ids] - self.p0, axis=1)
            i = int(np.argmax(dist))
            if dist[i] > self.max:
                self.max, self.worst, self.worst_t = float(dist[i]), self.names[i], float(d.time)
            if self.over_t is None and dist[i] > NEIGHBOUR_MOVE_M:
                self.over, self.over_t = self.names[i], float(d.time)
        for i in range(d.ncon):
            c = d.contact[i]
            if (self.arm[c.geom1] and self.hard[c.geom2]) or (self.arm[c.geom2] and self.hard[c.geom1]):
                mujoco.mj_contactForce(m, d, i, self._f6)
                if self._f6[0] > self.hard_n:
                    self.hard_n = float(self._f6[0])
                    self.hard_pair = f"{m.geom(c.geom1).name or c.geom1} / {m.geom(c.geom2).name or c.geom2}"
        stall = (np.abs(d.actuator_force[self.u]) >= 0.98 * self.flim) & (np.abs(d.qvel[self.dof]) < STALL_RAD_S)
        self.sat_joint += stall
        at_lim = bool(stall.any())
        self.sat += at_lim
        self.sat_run = self.sat_run + 1 if at_lim else 0
        self.sat_max_run = max(self.sat_max_run, self.sat_run)
        if cmd is not None:
            self.cmd.append([cmd[f"{j}.pos"] for j in expert.arm_map.JOINTS[:5]])

    def strain(self):
        q = np.array(self.cmd) if len(self.cmd) > 2 else np.zeros((3, 5))
        return dict(hard_n=round(self.hard_n, 2), hard_pair=self.hard_pair, sat_frames=int(self.sat),
                    sat_run=int(self.sat_max_run),
                    sat_joint=expert.arm_map.JOINTS[int(np.argmax(self.sat_joint))] if self.sat else None,
                    cmd_step=round(float(np.abs(np.diff(q, axis=0)).max()), 3),
                    cmd_acc=round(float(np.abs(np.diff(q, 2, axis=0)).max()), 3))


def phase_at(plan, t):
    k = int(t * expert.FPS)
    for name, n in plan.phases:
        if k < n:
            return name
        k -= n
    return "after"


def judge(robot, plan, t0, watch):
    d, k, info = robot.d, robot._tgt_k, robot.info
    bad = sum(d.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADQPOS,
                                            mujoco.mjtWarning.mjWARN_BADQVEL))
    if bad:
        return False, f"{bad} physics warnings"
    if getattr(plan, "meta", {}).get("align_timed_out"):        # v7 (--stalk-wobble): never "close anyway"
        return False, (f"v7: the stalk never lined up in the jaw within {tt.V7_ALIGN_MAX_S} s "
                       f"(last offset {plan.meta.get('v7_off_grip_mm')} mm)")
    cut = robot.cutters[k]
    if cut.cut_t is None:
        return False, f"target never cut (blade squeeze peak {cut.peak['squeeze']:.1f} N of {cut.cut_force:.1f})"
    wrong = [info["trusses"][j]["name"] for j, c in enumerate(robot.cutters) if j != k and c.cut_t is not None]
    if wrong:
        return False, f"cut the wrong truss {wrong}"
    off = [f"{info['fruit'][j]['tomato']} in {phase_at(plan, robot.det.detached_at[j] - t0)}"
           for j in range(len(info["fruit"])) if not np.isnan(robot.det.detached_at[j])]
    if off:
        return False, f"fruit came off {off}"
    if watch.max > NEIGHBOUR_MOVE_M:
        # the leg that pushed it past the limit (the frame before Watch saw it), not the one of its peak swing: a bump
        # in the retreat peaked in to_crate and was retried as a release failure (review, 2026-11-18)
        where = phase_at(plan, (watch.over_t if watch.over_t is not None else watch.worst_t) - t0 - 0.5 / expert.FPS)
        return False, f"moved a neighbour {watch.max * 1000:.0f} mm ({watch.over or watch.worst} in {where})"
    if not ts.in_crate(info, d, robot.m, k):
        return False, "target truss not (all) in the crate"
    o = float(np.abs(robot._present_norm()[:5] - np.asarray(scene.START_NORM)[:5]).max())
    if o > START_TOL_NORM:
        return False, f"arm {o:.1f} off the start pose"
    bad = strain_failure(watch)
    if bad:
        return False, bad
    return True, "ok"


def judge_hold(robot, watch):
    """A stay-home episode: nothing cut, no fruit off, nothing moved past NEIGHBOUR_MOVE_M, no physics warnings."""
    d, info = robot.d, robot.info
    bad = sum(d.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADQPOS,
                                            mujoco.mjtWarning.mjWARN_BADQVEL))
    if bad:
        return False, f"{bad} physics warnings"
    cut = [info["trusses"][j]["name"] for j, c in enumerate(robot.cutters) if c.cut_t is not None]
    if cut:
        return False, f"cut {cut}"
    if not np.all(np.isnan(robot.det.detached_at)):
        return False, "a fruit came off"
    if watch.max > NEIGHBOUR_MOVE_M:
        return False, f"moved {watch.worst} {watch.max * 1000:.0f} mm"
    bad = strain_failure(watch)
    if bad:
        return False, bad
    return True, "ok"


def cell_of(p):
    """'x<row part>z<height>' of a cut point (world, m): see CELL_Z_EDGES."""
    x0, x1 = ts.STEM_X
    bx = int(np.clip((p[0] - x0) / (x1 - x0) * BALANCE_BINS, 0, BALANCE_BINS - 1))
    return f"x{bx}z{int(np.searchsorted(CELL_Z_EDGES, p[2], side='right'))}"


def read_seed_plan(path):
    """--seeds FILE -> (rows, quota). A row is {"seed": int} with optionally "cell" (what a census found for this
    seed, base_grid.py --build-only: lets a full cell be skipped without building the scene) and "hold" (true: a
    nothing-ripe episode; false: never one; absent: drawn per seed as without a plan). A line {"quota": {cell or
    "hold": most kept episodes of it in this run}} makes the file a seed plan: cells it does not name get none.
    Plain lines holding just a seed number work as before."""
    rows, quota = [], None
    for x in path.read_text().splitlines():
        x = x.strip()
        if not x:
            continue
        if not x.startswith("{"):
            rows.append(dict(seed=int(x)))
            continue
        r = json.loads(x)
        if "quota" in r:
            quota = {str(k): int(v) for k, v in r["quota"].items()}
        elif "seed" in r:
            rows.append(r)
    return rows, quota


def hold_plan(robot, rng):
    """Stay where the scene started (the start pose, jittered or not) for HOLD_S."""
    cur = np.asarray(robot._present_norm(), float)
    n = int(round(rng.uniform(*HOLD_S) * expert.FPS))
    return expert.Plan(np.tile(cur, (n, 1)), np.zeros(n, bool), [("hold_home", n)],
                       dict(hold=True, frames=n, seconds=round(n / expert.FPS, 2)))


def stalk_offset_mm(robot, u):
    """The target's cut point (live) seen from the jaw's cut point in the gripper frame, mm: x closing direction, y
    along the stalk, z along the fingers (+ deeper than the blade). The same as eval_truss's aim off_grip_mm and the
    v7 teacher's line-up (truss_teacher._lined_up)."""
    t = robot.info["trusses"][robot._tgt_k]
    gid = robot.m.body("arm/gripper").id
    R = robot.d.xmat[gid].reshape(3, 3)
    jaw = robot.d.xpos[gid] + R @ truss_ik.cut_point_in_gripper(t["r"])
    p, _ = ts.cut_target_now(t, robot.d, robot.m, u)
    return (R.T @ (np.asarray(p) - jaw) * 1000).round(1).tolist()


def play(robot, plan, on_frame=None, realtime=False, noise=None, stalk_trace=False):
    """Plays a plan from the scene's start frame; returns (t0, Watch). realtime: paced at FPS (a window to watch).
    noise (--teacher): the arm executes noise(leg, label); on_frame gets the clean label, which the dataset records.
    Notes in plan.meta (the attempt log's "plan"): close_off_grip_mm, the stalk's offset in the jaw at the first frame
    of close_cut; stalk_trace (stalk_trace=True): [leg number in STALK_LEGS, x, y, z] per frame at the open jaw."""
    plan.reset()
    if hasattr(plan, "d_live"):
        # ⚠️ robot.new_scene builds new MjModel/MjData objects (so101_mujoco._build); the teacher was planned on the
        # first build, and anything it reads live (v7's line-up, the v6 jaw's lowering) must follow the one played
        plan.d_live, plan.m_live = robot.d, robot.m
    if noise is not None:
        noise.v7 = getattr(plan, "v7_offset", None)      # v7's held offset at the stalk (truss_teacher._v7_offset)
    meta = getattr(plan, "meta", None)
    track = isinstance(meta, dict) and robot._tgt_k is not None
    if track:
        meta.pop("close_off_grip_mm", None)
        if stalk_trace:
            meta["stalk_trace"] = []
    watch = Watch(robot)
    t0 = robot.d.time
    obs = None
    while not plan.done:
        t_f = time.time()
        state = robot._present_norm() if obs is None else [obs[f"{j}.pos"] for j in expert.arm_map.JOINTS]
        leg = getattr(plan, "leg", None)
        if track and leg in STALK_LEGS and robot.cutters[robot._tgt_k].cut_t is None:
            off = stalk_offset_mm(robot, meta.get("cut_u", robot.cut_u))
            if leg == "close_cut":
                meta.setdefault("close_off_grip_mm", off)
            elif stalk_trace:
                meta["stalk_trace"].append([STALK_LEGS.index(leg)] + off)
        act = plan.act(state)
        sent = robot.send_action(act if noise is None else noise(leg, act))
        if noise is not None:
            sent = act                               # the label, not what was executed
        if on_frame is not None:
            obs = on_frame(sent)
        watch.step(act)
        if realtime:
            time.sleep(max(0.0, 1 / expert.FPS - (time.time() - t_f)))
    return t0, watch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--pilot", action="store_true", help="5 episodes into <repo-id>_pilot")
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--seed-start", type=int, default=200000)
    ap.add_argument("--seeds", type=pathlib.Path, default=None,
                    help="seeds from a file instead of --seed-start upward: one per line, or jsonl rows with 'seed'")
    ap.add_argument("--stalk-wobble", action="store_true",
                    help="--teacher, dataset v7 (K7 2026-11-29): the arm is pushed off the cut point at the stalk "
                         "(leg wobble_at_stalk, NOISE_SCALE x the episode's noise, faded in and out), then the jaw "
                         "closes only once the stalk is lined up in it again (truss_teacher.V7_*); needs noisy "
                         "episodes (--noise-share; v7: 1.0) for any wobble at all")
    ap.add_argument("--stalk-trace", action="store_true",
                    help="note the stalk's offset in the jaw every frame of the open jaw at the stalk "
                         "(the attempt log's plan.stalk_trace; for trials, not needed for a recording)")
    ap.add_argument("--retries", type=int, default=0,
                    help=f"--teacher: dry runs after a failed one, each with the teacher's next plan (v5: {RETRIES})")
    ap.add_argument("--watch", action="store_true",
                    help="MuJoCo window at real time: on the recording pass, or with --dry on the dry run itself")
    ap.add_argument("--dry", action="store_true", help="dry runs only: plan + judge, write no dataset")
    ap.add_argument("--max-attempts", type=int, default=None)
    ap.add_argument("--yolo-weights", type=pathlib.Path, default=YOLO_TRUSS if YOLO_TRUSS.exists() else None,
                    help="truss YOLO for the start frame + overlay (default: runs/yolo_truss/truss_v1 if trained, "
                         "else the true box, no YOLO)")
    ap.add_argument("--no-yolo", action="store_true", help="true box at the start frame even if the truss YOLO exists")
    ap.add_argument("--old-video", action="store_true",
                    help="store the pictures as every dataset up to v5 did (LeRobot's default AV1). ⚠️ Fails the "
                         "picture rule (picture_store.py): a stored frame then carries a trace of its neighbours "
                         "and no test can reproduce it. Only to rebuild an old dataset as it was.")
    ap.add_argument("--rig", default="base", choices=tuple(cameras.RIG_CAMERAS),
                    help="cameras recorded (SO101MujocoConfig.rig): birdseye + claw, base + claw (2026-11-06), or "
                         "trio = high + low + claw (2026-11-26)")
    ap.add_argument("--world", choices=tuple(ts.WORLDS), default=None,
                    help="the world (truss_scene.WORLDS: the crate, and with it every seed's plants). crate23 = "
                         "dataset v5's 23 x 28 cm crate: episodes added to that dataset must be recorded in it "
                         "(⚠️ so dataset v6 is recorded with --world crate23). Default: the code's own, crate30")
    ap.add_argument("--layout-rig", choices=tuple(cameras.RIG_CAMERAS), default=None,
                    help="decide every scene with THIS rig's camera brackets standing in it, record with --rig's "
                         "(SO101MujocoConfig.layout_rig). Dataset v6: --rig trio --layout-rig base, so its 600 new "
                         "episodes come from the same scene generator as v5's 800 and as heldout_v5*.jsonl")
    ap.add_argument("--start-jitter-deg", type=float, default=0.0, help="start pose jitter per arm joint (SockBot: 3)")
    ap.add_argument("--hold-share", type=float, default=0.0,
                    help=f"share of stay-home episodes, nothing ready (rig base data mix: {HOLD_SHARE})")
    ap.add_argument("--balance", action="store_true", help="spread targets along the row (BALANCE_*)")
    ap.add_argument("--teacher", action="store_true",
                    help="teacher v5 (truss_teacher.py; v4 until 2026-11-18) + DART noise instead of the v2 planner; "
                         "no misses")
    ap.add_argument("--noise", type=float, default=NOISE_NORM, help="--teacher: noise std per arm joint, norm units")
    ap.add_argument("--noise-share", type=float, default=NOISE_SHARE,
                    help="--teacher: share of episodes with noise, drawn per seed (step 1 used 1.0)")
    ap.add_argument("--one-layout", action="store_true",
                    help="every episode the scene of --seed-start (the step-1 pipeline check); the noise differs")
    ap.add_argument("--no-dr", action="store_true", help="no domain randomisation (post-mortem: off until 50 %%)")
    ap.add_argument("--part-size", type=int, default=0,
                    help="finalize a dataset every N kept episodes, into <repo-id>_p00, _p01, ... (merge them after "
                         "with lerobot's aggregate); a killed run then keeps its finished parts. 0 = one dataset")
    a = ap.parse_args()
    if a.stalk_wobble:
        if not a.teacher:
            sys.exit("--stalk-wobble is the v7 teacher's: add --teacher")
        tt.V7_STALK_WOBBLE = True
    if a.world:
        ts.set_world(a.world)
    if a.no_yolo:
        a.yolo_weights = None
    seed_list, seed_rows, quota = None, None, None
    if a.seeds is not None:
        seed_rows, quota = read_seed_plan(a.seeds)
        seed_list = [int(r["seed"]) for r in seed_rows]
        a.max_attempts = len(seed_list) if a.max_attempts is None else min(a.max_attempts, len(seed_list))
    n_eps = 5 if a.pilot else a.episodes
    repo_id = a.repo_id + ("_pilot" if a.pilot else "")

    from lerobot.utils.import_utils import register_third_party_plugins
    register_third_party_plugins()
    from lerobot_robot_so101_mujoco import SO101Mujoco, SO101MujocoConfig

    overlay = "yolo" if a.yolo_weights else "true_box"
    cfg = SO101MujocoConfig(id="sim", seed=a.seed_start, viewer=False, overlay=overlay, realtime=False,
                            fps=expert.FPS, domain_rand=not a.no_dr, settle_s=1.0, snap_to_first_action=False,
                            rig=a.rig, layout_rig=a.layout_rig, start_jitter_deg=a.start_jitter_deg,
                            yolo_weights=str(a.yolo_weights) if a.yolo_weights else None)
    robot = SO101Mujoco(cfg)

    ds = None
    if not a.dry:
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets import LeRobotDataset, aggregate_pipeline_dataset_features, create_initial_features
        from lerobot.processor import make_default_processors
        from lerobot.utils.constants import ACTION, HF_LEROBOT_HOME, OBS_ENV_STATE, OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts
        n_parts = -(-n_eps // a.part_size) if a.part_size > 0 else 1
        part_ids = [f"{repo_id}_p{k:02d}" for k in range(n_parts)] if a.part_size > 0 else [repo_id]
        for pid in part_ids:
            if (HF_LEROBOT_HOME / pid).exists():
                sys.exit(f"⚠️ {HF_LEROBOT_HOME / pid} exists already: pick another --repo-id or move it "
                         "(nothing was written).")
        tap, _, rop = make_default_processors()
        features = combine_feature_dicts(
            aggregate_pipeline_dataset_features(pipeline=tap, initial_features=create_initial_features(
                action=robot.action_features), use_videos=True),
            aggregate_pipeline_dataset_features(pipeline=rop, initial_features=create_initial_features(
                observation=robot.observation_features), use_videos=True))
        features[OBS_ENV_STATE] = {"dtype": "float32", "shape": [len(ttg.ENV_NAMES)], "names": ttg.ENV_NAMES}

        def new_part(k):
            # ⚠️ a dataset is only readable after finalize() (the parquet footer): 4 shards killed by low memory
            # on 2026-11-12 lost all 108 episodes, so long runs write parts (--part-size)
            return LeRobotDataset.create(part_ids[k], expert.FPS, root=HF_LEROBOT_HOME / part_ids[k],
                                         robot_type=robot.name, features=features, use_videos=True,
                                         rgb_encoder=RGBEncoderConfig(vcodec="libsvtav1") if a.old_video
                                         else picture_store.encoder(), image_writer_threads=4)
        part = 0
        ds = new_part(part)
        # the picture gate (picture_store.py): fingerprints of what the encoder stores for frames 0 and 30 of every
        # episode and camera, checked against the finished dataset before any training
        pg = None if a.old_video else picture_store.Gate(cameras.RIG_CAMERAS[a.rig])

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{repo_id.split('/')[-1]}{'_dry' if a.dry else ''}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    log = log_path.open("w")
    parts = f" in parts of {a.part_size}" if a.part_size > 0 else ""
    print(f"dataset {repo_id + parts if ds is not None else '(dry, none)'}  task {TASK!r}\n"
          f"start frame: {'truss YOLO ' + str(a.yolo_weights) if a.yolo_weights else 'true box (no truss YOLO yet)'}\n"
          f"attempt log {log_path}", flush=True)
    robot.connect()
    kept = dict(n=0, miss=0, hold=0)
    n_hold = max(1, round(a.hold_share * n_eps)) if a.hold_share > 0 else 0
    x0, x1 = ts.STEM_X
    bins = np.zeros(BALANCE_BINS, int)
    bin_of = lambda x: int(np.clip((x - x0) / (x1 - x0) * BALANCE_BINS, 0, BALANCE_BINS - 1))   # noqa: E731
    cells = collections.Counter()               # kept episodes per cell ("hold" for the nothing-ripe ones)
    full = lambda c: quota is not None and cells[c] >= quota.get(c, 0)   # noqa: E731
    if quota is not None:
        print(f"seed plan {a.seeds}: {len(seed_list)} seeds, most kept per cell {quota}", flush=True)
    seed, attempts, t_start = a.seed_start - 1, 0, time.time()
    try:
        while kept["n"] < n_eps and (a.max_attempts is None or attempts < a.max_attempts):
            # ⚠️ teacher v5 keeps its search generator, a reference cycle with the teacher (its checkers, 64 MB each,
            # and the frozen start frame): free the last seed's before the next (the 2026-11-16 leak's kind)
            gc.collect()
            seed = seed_list[attempts] if seed_list else a.seed_start if a.one_layout else seed + 1
            row = seed_rows[attempts] if seed_rows else {}
            attempts += 1
            rec = dict(seed=seed)
            hint = "hold" if row.get("hold") else row.get("cell")
            if hint is not None and full(hint):     # the plan's own note of this seed: no scene is built for it
                continue
            noise = None
            # per seed, not per attempt, so a scene's dry run and recording agree (0xA015: its own stream)
            noisy = a.teacher and bool(np.random.default_rng([seed, 0xA015]).random() < a.noise_share)
            if noisy:
                rec["noise"] = dict(std_norm=a.noise, rho=NOISE_RHO, seed=[seed, attempts, 0xDA27])
            t_try = time.time()

            def skip(why, rec=rec, t_try=t_try, seed=seed):   # bound now (B023); only called in this iteration anyway
                rec.update(kept=False, reason=why, wall_s=round(time.time() - t_try, 1))
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(f"  seed {seed}: skip, {why}", flush=True)

            robot.config.viewer = a.watch and a.dry
            rng = np.random.default_rng([seed, 0x7255])
            left = n_eps - kept["n"]
            # a seed plan says which seeds are nothing-ripe episodes; without one it is drawn per seed
            hold = bool(row.get("hold", False)) if "hold" in row or quota is not None else bool(
                np.random.default_rng([seed, 0x401D]).random() < max(0, n_hold - kept["hold"]) / left)
            robot.new_scene(seed, log=False, hold=hold)
            if "start_jitter_deg" in robot.info:      # --start-jitter-deg: what this scene drew (all 0 = the exact
                rec.update(start_drawn_deg=robot.info["start_jitter_deg"],     # start, no clear draw was found)
                           start_draws=robot.info["start_jitter_tries"])
            if not np.all(np.isnan(robot.det.detached_at)):
                skip("a fruit fell off while the vines settled"); continue
            robot.get_observation()
            if hold:
                rec.update(hold=True, target=None, env=robot.env_state().round(4).tolist())
                plan = hold_plan(robot, rng)
                t0, watch = play(robot, plan, realtime=a.watch and a.dry)
                ok, why = judge_hold(robot, watch)
                if not ok:
                    skip(f"hold dry run: {why}"); continue
                if a.dry:
                    kept["n"] += 1; kept["hold"] += 1
                    cells["hold"] += 1
                    rec.update(kept=True, reason="dry ok (hold)", wall_s=round(time.time() - t_try, 1))
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(f"  seed {seed}: dry ok ({kept['n']}/{n_eps}) hold {plan.meta['seconds']} s", flush=True)
                    continue
            elif robot._tgt_k is None:
                skip(f"no target ({robot._box_info['reason']})"); continue
            miss = False
            if not hold:
                if a.balance and kept["n"] >= BALANCE_AFTER:
                    b = bin_of(ts.cut_target_now(robot.info["trusses"][robot._tgt_k], robot.d, robot.m)[0][0])
                    if (bins[b] + 1) / (kept["n"] - kept["hold"] + 1) > BALANCE_MAX_SHARE:
                        skip(f"balance: row part {b + 1}/{BALANCE_BINS} has {bins[b]} of "
                             f"{kept['n'] - kept['hold']}"); continue
                rec["cell"] = cell_of(ts.cut_target_now(robot.info["trusses"][robot._tgt_k], robot.d, robot.m)[0])
                if full(rec["cell"]):
                    skip(f"quota: cell {rec['cell']} has its {cells[rec['cell']]}"
                         + (f" (the plan said {row['cell']})" if row.get("cell") not in (None, rec["cell"]) else ""))
                    continue
                miss = not a.teacher and bool(rng.random() < max(0, round(MISS_SHARE * n_eps) - kept["miss"]) / left)
                rec["cut_x"] = round(float(ts.cut_target_now(robot.info["trusses"][robot._tgt_k], robot.d,
                                                             robot.m)[0][0]), 4)
                rec.update(target=robot._box_info["target_name"], target_source=robot._box_info["source"],
                           cut_source=robot._box_info["cut_source"], miss=miss, env=robot.env_state().round(4).tolist())
                fails, ok, plan = [], False, None
                if a.teacher:
                    # teacher v5: deterministic, one plan search; a failed dry run takes its next plan (--retries).
                    # The cue marks the u the plan cuts at (the recording pass passes it to new_scene).
                    tries, k, failed_keys = [], 0, set()
                    try:
                        plan = tt.TrussTeacher(robot.m, robot.d, robot.info, robot._tgt_k).plan()
                    except tx.PlanError as e:
                        fails.append(f"no plan: {e}")
                    while plan is not None:
                        if k:
                            robot.new_scene(seed, log=False)
                            robot.get_observation()
                        # ⚠️ the plan is chosen on CLEAN dry runs: with the noise in this loop the noise draw would
                        # pick which plan gets recorded, a coin-flip the camera can't see (post-mortem R2; review
                        # 2026-11-18). The noise comes after, on the chosen plan only.
                        t0, watch = play(robot, plan, realtime=a.watch and a.dry, noise=None,
                                         stalk_trace=a.stalk_trace)
                        ok, why = judge(robot, plan, t0, watch)
                        m_ = plan.meta
                        tries.append(dict(ok=ok, why=why, phase=m_.get("phase"), neighbours=m_["neighbours"],
                                          cut_u=m_["cut_u"], beta=m_["approach_blend_deg"],
                                          tilt=m_.get("tilt_deg", 0.0),
                                          release=m_.get("release_fallback"), retreat=m_["retreat_option"],
                                          strain=watch.strain()))
                        if ok:
                            break
                        fails.append(f"dry run {k + 1}: {why}")
                        k += 1
                        if k > a.retries:
                            break
                        try:
                            next_plan_after(plan, why, failed_keys)
                        except tx.PlanError as e:
                            fails.append(f"no plan left ({str(e)[:60]})")
                            break
                    if ok and noisy:                   # the chosen plan once more, with the episode's noise
                        robot.new_scene(seed, log=False)
                        robot.get_observation()
                        noise = Noise(a.noise, NOISE_RHO, seed, attempts)
                        t0, watch = play(robot, plan, realtime=a.watch and a.dry, noise=noise,
                                         stalk_trace=a.stalk_trace)
                        ok, why = judge(robot, plan, t0, watch)
                        tries.append(dict(ok=ok, why=why, noisy=True, phase=plan.meta.get("phase"),
                                          strain=watch.strain()))
                        if not ok:
                            fails.append(f"noisy run of the chosen plan: {why}")
                    rec["tries"] = tries
                else:
                    for k in range(PLAN_TRIES):
                        if k:
                            robot.new_scene(seed, log=False)
                            robot.get_observation()
                        try:
                            plan = tx.TrussPlanner(robot.m, robot.d, robot.info, robot._tgt_k).plan(rng, miss=miss)
                        except tx.PlanError as e:
                            fails.append(f"no plan: {e}")
                            break
                        t0, watch = play(robot, plan, realtime=a.watch and a.dry, noise=noise)
                        ok, why = judge(robot, plan, t0, watch)
                        if ok:
                            break
                        fails.append(f"dry run: {why}")
                rec["plan_tries"] = len(tries) if a.teacher else k + 1
                if noise is not None:
                    rec["noise"]["max_norm"] = round(noise.max, 2)
                if not ok:
                    skip(" | ".join(fails)); continue
                rec["plan"] = plan.meta
                if a.dry:
                    kept["n"] += 1; kept["miss"] += miss
                    bins[bin_of(rec["cut_x"])] += 1
                    cells[rec["cell"]] += 1
                    rec.update(kept=True, reason="dry ok", wall_s=round(time.time() - t_try, 1))
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(f"  seed {seed}: dry ok ({kept['n']}/{n_eps}) {plan.meta['seconds']} s"
                          f"{', miss' if miss else ''}  [{time.time() - t_try:.0f} s wall]", flush=True)
                    continue

            # --- recording pass: same seed, same plan; the cue at the u the plan cuts at ---
            robot.config.viewer = a.watch
            robot.new_scene(seed, log=True, hold=hold, cut_u=0.5 if hold else plan.meta.get("cut_u", 0.5))
            t_ep = time.time()
            obs = robot.get_observation()
            if not hold and robot._box_info["target_name"] != rec["target"]:
                skip(f"recording picked another truss ({robot._box_info['target_name']})"); continue
            env = robot.env_state()
            rec["env"] = env.round(4).tolist()          # the cue recorded (the plan's u), not the dry pass's u 0.5
            cur = {"obs": obs}
            # ⚠️ the box + cut point aren't robot observations: building the frame from all of ds.features looked
            # them up in the robot's dict (KeyError 'box_cx', pilot 2026-11-03); they're added below instead
            obs_feats = {k: v for k, v in ds.features.items() if k != OBS_ENV_STATE}

            if pg is not None:
                pg.drop()

            def frame(sent, cur=cur, obs_feats=obs_feats, env=env, ds=ds):  # bound now (B023); play() calls it at once
                t_f = time.time()
                o = cur["obs"]
                if pg is not None:
                    pg.note(o)
                fr = {**build_dataset_frame(obs_feats, rop(o), prefix=OBS_STR),
                      **build_dataset_frame(ds.features, tap((sent, o)), prefix=ACTION), "task": TASK}
                fr[OBS_ENV_STATE] = env
                ds.add_frame(fr)
                cur["obs"] = robot.get_observation()
                if a.watch:
                    time.sleep(max(0.0, 1 / expert.FPS - (time.time() - t_f)))
                return cur["obs"]

            t0, watch = play(robot, plan, on_frame=frame, stalk_trace=a.stalk_trace,
                             noise=None if noise is None else Noise(a.noise, NOISE_RHO, seed, attempts))
            ok, why = judge_hold(robot, watch) if hold else judge(robot, plan, t0, watch)
            rec["strain"] = watch.strain()
            if not ok:
                ds.clear_episode_buffer()
                skip(f"recording differs from the dry run: {why}"); continue
            # one camera after the other, in this process: lerobot's parallel encoding forks a worker per camera,
            # which took a part from 3.9 to 5.2 GB (2026-11-12), and the 6 GB caps killed 4 shards
            ds.save_episode(parallel_encoding=False)
            if pg is not None:
                pg.keep(ds.root, ds.meta.total_episodes - 1)
            ep = kept["n"]
            kept["n"] += 1; kept["miss"] += miss; kept["hold"] += hold
            cells["hold" if hold else rec["cell"]] += 1
            if not hold:
                bins[bin_of(rec["cut_x"])] += 1
            robot.extra = dict(episode_index=ep, dataset=ds.repo_id, scripted=plan.meta, env_state=env.tolist())
            rec.update(kept=True, reason="ok", episode_index=ep, part=ds.repo_id, wall_s=round(time.time() - t_try, 1))
            if a.part_size > 0 and kept["n"] % a.part_size == 0 and kept["n"] < n_eps:
                ds.finalize()
                print(f"💾 part {ds.repo_id} finalized ({a.part_size} episodes)", flush=True)
                part += 1
                ds = new_part(part)
            log.write(json.dumps(rec) + "\n"); log.flush()
            m = plan.meta
            if hold:
                print(f"✅ episode {ep} ({kept['n']}/{n_eps}): seed {seed}, HOLD (nothing ready) {m['seconds']} s, "
                      f"neighbours moved {watch.max * 1000:.0f} mm  [{time.time() - t_ep:.0f} s wall]", flush=True)
                continue
            print(f"✅ episode {ep} ({kept['n']}/{n_eps}): seed {seed}, {m['target']} ({m['n_fruit']} fruit, "
                  f"stalk {m['stalk_mm']} mm), {m['seconds']} s{', miss + recovery' if m['miss'] else ''}, "
                  f"neighbours moved {watch.max * 1000:.0f} mm  [{time.time() - t_ep:.0f} s wall]", flush=True)
    finally:
        robot.disconnect()
        if ds is not None:
            ds.finalize()
        n = max(kept["n"], 1)
        mins = round((time.time() - t_start) / 60, 1)
        log.write(json.dumps(dict(summary=True, kept=kept["n"], attempts=attempts, miss=kept["miss"], hold=kept["hold"],
                                  row_parts=bins.tolist(), minutes=mins)) + "\n")
        log.close()
        print(f"\nkept {kept['n']} of {attempts} attempts in {mins} min ({mins / n:.1f} min per kept episode), "
              f"miss + recovery {kept['miss'] / n:.0%}, hold {kept['hold']}, targets per row part {bins.tolist()}\n"
              f"log {log_path}", flush=True)


if __name__ == "__main__":
    main()
