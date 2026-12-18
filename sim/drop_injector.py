"""A forced drop of the cut truss, for v9 stage C (step 8, the re-pick). K7 2026-12-17: "start with stage c".

DEFAULT OFF. Nothing in sim/ imports this file: the standard test, the recorder and the teacher run as before unless
a caller builds a DropInjector with a spec. DropInjector(robot, None) is inert (step() returns at once).

The plan's form (reports/Policy generalisation and recovery.md, "If re-pick is viable, the recipe follows ..."):
"Make the injected drop physical: let the pads lose the stalk while the jaw stays shut, by disabling the pad-stalk
contact for about 0.2 s. Do not open the jaw, because a commanded opening would teach 'jaw opened means re-pick',
which never happens at test." About 80 % of the drops at the cut and 20 % in the carry.

    spec = drop_injector.draw(seed)                 # the scene's drop: kind and numbers from the seed alone, so
    inj = drop_injector.DropInjector(robot, spec)   # every policy gets the same drop on the same scene. Build it
    ...                                             # after the scene's first observation (robot._tgt_k is set).
    inj.step(action["gripper.pos"])                 # every frame, AFTER robot.send_action(action)
    inj.report()                                    # what was asked and what happened, for the log
    drop_injector.landing(robot, k)                 # where the truss lies now (stage A's landing classes)

What it does and does not do:
- It never changes a command, the jaw, a position, a velocity or the weld. It only switches collision bits on the
  live model (as truss.TrussCutter does for the blades at the cut) and puts them back. ⚠️ Like the cutter it edits
  the model: an injector belongs to ONE scene (robot.new_scene builds a new model, which also puts every bit back).
- Armed but not yet fired, step() only reads (the cutter's cut time, positions, the contact list). check_drop.py
  checks on real scenes that a run with an inert injector, and an armed run up to the frame it fires, give the same
  commands bit for bit as a run without one (its PASS / FAIL lines).
- The moment is tied to an EVENT of the run, not to the clock, because policies cut at different times:
  "cut"   = delay_s after the target's weld goes off (truss.TrussCutter.cut_t), at the next frame;
  "carry" = at least CARRY_MIN_S after the cut, when the jaw has covered `progress` of the way (seen from above) from
            where it cut to the crate's outline.
  It fires only if the stalk is still in the jaw and the jaw is still commanded shut; otherwise report() says why not
  (never cut, the jaw opened first, the truss was lost before the drop was due, the scene ended first).
- Two modes (MODES). "pads" is the plan's wording taken literally: the two spring pads and their lips stop colliding
  with everything. "jaw": the target's stalk stops colliding with every part of the jaw (pads, lips, finger plates,
  blades), by setting the two stalk capsules' contype to 0, so that only geoms whose own contype reaches the stalk
  (the floor, the rail, the crate, plants, fruit, the arm's links) still touch it. report()["loses"] names the geoms
  that stop touching the stalk, so the log shows exactly what was switched.
- The contact comes back after off_s, but never while a switched geom could still overlap the stalk (bounding
  spheres, CLEAR_M): a contact switched on inside a penetration would throw the truss. If the stalk never leaves the
  jaw's neighbourhood the bits stay off until close() or the scene's end, and report() says so.

Written 2026-12-17, first run 2026-12-18 (check_drop.py). What has been run, with the numbers: the stage C notes,
outputs/notes/2026-12-12_v9_stageC/README.md (not in the repo).
"""
import dataclasses

import mujoco
import numpy as np

import scene
import truss_ik
import truss_scene as ts

MODES = ("pads", "jaw")
MODE = "jaw"                     # the default mode. check_drop.py, 2026-12-18, 40 scenes x 2 kinds: with "pads" the
#                                  truss stayed in the shut jaw for more than 1 s in 37 of 80 drops (blade and finger
#                                  plates still held it; the longest 7.3 s) and 12 of the 80 were still delivered; with
#                                  "jaw" it left within 0.1 s in 80 of 80
OFF_S = 0.2                      # the plan: "disabling the pad-stalk contact for about 0.2 s"
CUT_SHARE = 0.8                  # the plan: "about 80 % of drops at the cut and 20 % during the carry, matching the
#                                  23:5 split" (v7 laptop 20k: 23 lost at the cut, 5 later). The v9 policies' 32
#                                  tests, read 2026-12-18 (stage C notes, bucket_split.py): of 560 cut trusses that
#                                  ended with no part in the crate, 460 (82 %) left the jaw within 0.5 s of the cut
CUT_DELAY_S = (0.03, 0.07)       # the report: "the truss leaves a shut jaw a median 0.03-0.07 s after the blade
#                                  closes" (traces of the natural drops). A frame is 0.033 s: 1 to 3 frames
CARRY_MIN_S = 1.0                # later than this after the cut = "in the carry" (scripts/drop_autopsy.py
#                                  LOST_AT_CUT_S: lost within 1 s of the cut = lost at the cut)
CARRY_PROGRESS = (0.2, 0.8)      # share of the way from the cut to the crate's outline at which a carry drop falls.
#                                  My pick, unverified: clear of the cut (stage A: carry drops happen "away from the
#                                  crate") and before the jaw is over the crate, where a drop is a delivery
GONE_MM = 30.0                   # the stalk this far from the jaw's cut point = out of the jaw, and ...
GONE_FOR_S = 0.5                 # ... for this long = lost (both scripts/drop_autopsy.py: held stalks read 2-9 mm)
OPEN_CMD = 10.0                  # a gripper command above this = the jaw is opening (scripts/drop_autopsy.py: shut
#                                  reads 1.0, the release ramps 15 -> 50)
CLEAR_M = 0.002                  # the contact comes back only with every switched geom's bounding sphere at least
#                                  this far from the stalk. My pick (a stalk is 3-5 mm thick), unverified
SALT = 0x8D20                    # this file's own random stream per seed (as the plugin's start jitter uses 0x517)
PAD_BODY = "arm/pad_"            # the spring pads' bodies (arm/pad_fixed_slide, arm/pad_moving_slide: scene.py
#                                  add_cut_hold / add_jaw_v6; rescue.truss_where counts pad contacts the same way)
HAND_PARTS = ("arm/gripper", "arm/moving_jaw", "arm/finray", "arm/pad_", "arm/finger", "arm/blade")   # bodies and
#                                  geoms of the jaw: "jaw" mode refuses to run if anything else would lose the stalk

# ---- where a dropped truss lies: stage A's classes and numbers (outputs/notes/2026-12-08_v9_stageA/step0_drops/
# drop_tables.py landing(), drop_survey.py). There the stalk centres were FITTED from traces; here they are read. ----
FLOOR_Z_MAX_MM = 20.0            # lowest fruit centre at most this high = lying on the table (drop_survey.py)
RAIL_FLANGE_Y_MM = (375.0, 425.0)    # the plant row's anchor rail along y = 400 mm (drop_tables.py, from scene.py)
RAIL_NEAR_MM = 10.0              # "at the rail": a stalk centre within this of the flange's aisle edge or past it
BESIDE_CRATE_MM = 40.0           # "beside the crate": a stalk centre within this of the crate's outline
OFF_FLOOR_HIGH_MM = 80.0         # off the floor with a stalk centre above this = hanging in the plants


@dataclasses.dataclass(frozen=True)
class DropSpec:
    seed: int
    kind: str                    # "cut" or "carry"
    delay_s: float               # "cut": this long after the weld goes off
    progress: float              # "carry": this share of the way from the cut to the crate's outline
    off_s: float = OFF_S
    mode: str = MODE


def draw(seed, kind=None, mode=None, off_s=OFF_S):
    """The drop of a scene, from its seed alone. kind / mode: force them (a test that wants every scene dropped at
    the cut); the numbers stay the seed's (always three draws, in one order)."""
    rng = np.random.default_rng([int(seed), SALT])
    u_kind, u_delay, u_prog = rng.uniform(size=3)
    if kind is None:
        kind = "cut" if u_kind < CUT_SHARE else "carry"
    if kind not in ("cut", "carry"):
        raise ValueError(f"kind={kind!r}: cut or carry")
    mode = MODE if mode is None else mode
    if mode not in MODES:
        raise ValueError(f"mode={mode!r}: one of {MODES}")
    return DropSpec(seed=int(seed), kind=kind, mode=mode, off_s=float(off_s),
                    delay_s=round(float(CUT_DELAY_S[0] + (CUT_DELAY_S[1] - CUT_DELAY_S[0]) * u_delay), 4),
                    progress=round(float(CARRY_PROGRESS[0] + (CARRY_PROGRESS[1] - CARRY_PROGRESS[0]) * u_prog), 4))


def crate_margin_m(x, y):
    """How far inside the crate's outline a point is (+ inside, - outside), m; the world in force (ts.set_world)."""
    (cx, cy), (sx, sy, _) = ts.CRATE_CENTRE, ts.CRATE_SIZE
    return min(sx / 2 - abs(x - cx), sy / 2 - abs(y - cy))


def _seg_dist(p, a, b):
    ab = b - a
    u = 0.0 if not ab @ ab else float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab)))


class DropInjector:
    def __init__(self, robot, spec, k=None):
        self.spec = spec
        self.state = "off" if spec is None else "armed"      # off | armed | dropping | restored | skipped
        self.why = None                                       # skipped: why no drop was made
        if spec is None:
            return
        m, d = robot.m, robot.d
        self.robot, self.m, self.d = robot, m, d
        self.k = robot._tgt_k if k is None else k
        if self.k is None:
            raise ValueError("no target truss yet: build the injector after the scene's first observation")
        if truss_ik.JAW != scene.jaw_of(m):
            raise ValueError(f"truss_ik aims jaw {truss_ik.JAW}, the scene carries {scene.jaw_of(m)}: build a planner "
                             f"first (truss_expert.TrussPlanner sets it) or call truss_ik.set_jaw")
        t = robot.info["trusses"][self.k]
        self.cutter = robot.cutters[self.k]
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)   # noqa: E731
        self.stalk = [gid(n) for n in t["geoms"]]             # the peduncle and rachis capsules
        self.own = set(self.stalk) | {gid(f["geom"]) for f in t["fruit"]}
        self.grip_body = m.body("arm/gripper").id
        self.grip_pt = truss_ik.cut_point_in_gripper(t["r"])
        self.body_name = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        pads = [g for g in range(m.ngeom) if self.body_name[g].startswith(PAD_BODY)]
        if not pads:
            raise ValueError(f"no geom on a body named {PAD_BODY}*: not a cut-and-hold jaw")
        touches = lambda g, s, ct: bool((ct & m.geom_conaffinity[g]) or (m.geom_contype[g] & m.geom_conaffinity[s]))  # noqa: E731
        if spec.mode == "pads":
            self.switch = pads                                # their contype and conaffinity go to 0
            self.loses = [g for g in pads if any(touches(g, s, m.geom_contype[s]) for s in self.stalk)]
        else:
            self.switch = list(self.stalk)                    # their contype goes to 0
            self.loses = [g for g in range(m.ngeom) if g not in self.own
                          and any(touches(g, s, m.geom_contype[s]) and not touches(g, s, 0) for s in self.stalk)]
            other = [m.geom(g).name or f"geom{g} on {self.body_name[g]}" for g in self.loses
                     if not self.body_name[g].startswith(HAND_PARTS)]
            if other:
                raise ValueError(f"'jaw' mode would also stop the stalk touching {other[:8]}: not parts of the jaw")
        self.saved = None
        self.t_cut = self.p_cut = self.t_fire = self.t_back = self.t_lost = None
        self.at_fire = self.at_loss = None
        self._gone_since, self._gone_at, self._last_cmd = None, None, None
        self.frames_off = 0

    # ---- readings (nothing here writes) ----
    def jaw_point(self):
        d = self.d
        return d.xpos[self.grip_body] + d.xmat[self.grip_body].reshape(3, 3) @ self.grip_pt

    def stalk_mm(self):
        """The nearer stalk capsule centre's distance from the jaw's cut point, mm (rescue.truss_where's measure)."""
        j = self.jaw_point()
        return float(min(np.linalg.norm(self.d.geom_xpos[g] - j) for g in self.stalk) * 1000)

    def pad_contacts(self):
        """Contacts between the target truss and the spring pads' bodies (rescue.truss_where's pad_contacts)."""
        n = 0
        for c in self.d.contact[:self.d.ncon]:
            o = c.geom2 if c.geom1 in self.own else c.geom1 if c.geom2 in self.own else None
            n += o is not None and self.body_name[o].startswith(PAD_BODY)
        return int(n)

    def _clear(self):
        """No geom that lost the stalk could overlap it now (bounding spheres, CLEAR_M)."""
        m, d = self.m, self.d
        for s in self.stalk:
            half = d.geom_xmat[s].reshape(3, 3)[:, 2] * m.geom_size[s][1]       # a capsule's axis is its z
            a, b = d.geom_xpos[s] - half, d.geom_xpos[s] + half
            for g in self.loses:
                if _seg_dist(d.geom_xpos[g], a, b) < m.geom_rbound[g] + m.geom_size[s][0] + CLEAR_M:
                    return False
        return True

    def _progress(self):
        """Share of the way, seen from above, from where the jaw cut to the crate's outline (1 = over the crate)."""
        j = self.jaw_point()
        d0, d1 = -crate_margin_m(*self.p_cut[:2]), -crate_margin_m(*j[:2])
        return 1.0 if d0 <= 0 else float(1.0 - max(d1, 0.0) / d0)

    def _snap(self, cmd):
        j = self.jaw_point()
        return dict(t=round(float(self.d.time), 3), jaw_mm=(j * 1000).round(1).tolist(),
                    stalk_to_jaw_mm=round(self.stalk_mm(), 1), pad_contacts=self.pad_contacts(),
                    cmd_gripper=None if cmd is None else round(float(cmd), 2))

    # ---- the two writes ----
    def _set(self, on):
        m = self.m
        if not on:
            self.saved = [(g, int(m.geom_contype[g]), int(m.geom_conaffinity[g])) for g in self.switch]
            for g in self.switch:
                m.geom_contype[g] = 0
                if self.spec.mode == "pads":
                    m.geom_conaffinity[g] = 0
        elif self.saved is not None:
            for g, ct, ca in self.saved:
                m.geom_contype[g], m.geom_conaffinity[g] = ct, ca
            self.saved = None

    def step(self, cmd_gripper=None):
        """Once per frame, after the frame's physics. cmd_gripper: the gripper command just sent (norm units), so a
        drop is not made into an opening jaw; None = not checked. Returns "fired" / "restored" on the frame it
        switches something, else None."""
        if self.state in ("off", "skipped", "restored"):
            if self.state == "restored" and self.t_lost is None:
                self._watch_loss(cmd_gripper)
            return None
        d, sp = self.d, self.spec
        if self.state == "armed":
            if self.cutter.cut_t is None:
                return None
            if self.t_cut is None:
                self.t_cut, self.p_cut = float(self.cutter.cut_t), self.jaw_point().copy()
            if cmd_gripper is not None and cmd_gripper > OPEN_CMD:
                self.state, self.why = "skipped", "the jaw was opened before the drop was due"
                return None
            gone = self.stalk_mm() > GONE_MM
            self._gone_since = (self._gone_since if self._gone_since is not None else d.time) if gone else None
            if gone and d.time - self._gone_since >= GONE_FOR_S - 1e-9:
                self.state, self.why = "skipped", "the truss was lost before the drop was due"
                return None
            due = (d.time >= self.t_cut + sp.delay_s - 1e-9 if sp.kind == "cut" else
                   d.time >= self.t_cut + CARRY_MIN_S - 1e-9 and self._progress() >= sp.progress)
            if not due or gone:
                return None
            self.at_fire = dict(self._snap(cmd_gripper), progress=round(self._progress(), 3),
                                since_cut_s=round(float(d.time - self.t_cut), 3))
            self._set(on=False)
            self.t_fire, self.state, self._gone_since = float(d.time), "dropping", None
            return "fired"
        # dropping: the contact is off
        self.frames_off += 1
        self._watch_loss(cmd_gripper)
        if d.time >= self.t_fire + sp.off_s - 1e-9 and self._clear():
            self._set(on=True)
            self.t_back, self.state = float(d.time), "restored"
            return "restored"
        return None

    def _watch_loss(self, cmd):
        """After the drop: the first frame of the first GONE_FOR_S the stalk spends out of the jaw."""
        d = self.d
        if self.stalk_mm() > GONE_MM:
            if self._gone_since is None:
                self._gone_since = float(d.time)
                self._gone_at = dict(self._snap(self._last_cmd if self._last_cmd is not None else cmd))
            if d.time - self._gone_since >= GONE_FOR_S - 1e-9:
                self.t_lost, self.at_loss = self._gone_since, self._gone_at
        else:
            self._gone_since = None
        self._last_cmd = cmd

    def close(self):
        """Put the bits back whatever the state (a scene that ends with the contact still off)."""
        if self.spec is not None and self.saved is not None:
            self._set(on=True)

    def report(self):
        if self.spec is None:
            return dict(injector="off")
        m = self.m
        out = dict(injector=self.state, spec=dataclasses.asdict(self.spec), why_not=self.why,
                   switched=[m.geom(g).name for g in self.switch],
                   loses=sorted(m.geom(g).name or f"geom{g} on {self.body_name[g]}" for g in self.loses),
                   t_cut=None if self.t_cut is None else round(self.t_cut, 3))
        if self.state == "armed":
            out["why_not"] = ("the target was never cut" if self.t_cut is None else "the scene ended before the drop "
                              f"was due (progress {self._progress():.2f} of {self.spec.progress})")
        if self.t_fire is not None:
            lost = self.t_lost is not None
            out.update(at_fire=self.at_fire, off_s=None if self.t_back is None else round(self.t_back - self.t_fire, 3),
                       still_off=self.saved is not None, lost=lost,
                       lost_after_s=round(self.t_lost - self.t_fire, 3) if lost else None,
                       jaw_shut_at_loss=(None if not lost or self.at_loss["cmd_gripper"] is None
                                         else bool(self.at_loss["cmd_gripper"] <= OPEN_CMD)),
                       at_loss=self.at_loss)
        return out


def landing(robot, k, arm_contacts=None):
    """Where truss k lies now: (class, detail, facts). Stage A's classes (drop_tables.py landing()), with the true
    positions in place of its fitted ones. The crate classes are the test's own rules (ts.in_crate: every fruit
    inside; ts.in_crate_part: some part inside). arm_contacts: contacts between the arm and the truss now, if the
    caller counted them (None = counted here from the contact list)."""
    m, d, t = robot.m, robot.d, robot.info["trusses"][k]
    cs = [d.geom_xpos[m.geom(n).id] * 1000 for n in t["geoms"]]
    low = min(float(d.xpos[m.body(f["tomato"]).id][2]) for f in t["fruit"]) * 1000
    if arm_contacts is None:
        own = {m.geom(n).id for n in t["geoms"] + [f["geom"] for f in t["fruit"]]}
        arm_contacts = 0
        for c in d.contact[:d.ncon]:
            o = c.geom2 if c.geom1 in own else c.geom1 if c.geom2 in own else None
            arm_contacts += o is not None and m.body(m.geom_bodyid[o]).name.startswith("arm/")
    facts = dict(lowest_fruit_z_mm=round(low, 1), arm_contacts=int(arm_contacts),
                 centres_mm=[np.round(c, 1).tolist() for c in cs], attached=bool(robot.cutters[k].attached))
    if robot.cutters[k].attached:
        return "still on the plant", "never cut", facts
    if ts.in_crate(robot.info, d, m, k):
        return "in the crate", "", facts
    if ts.in_crate_part(robot.info, d, m, k):
        return "on the crate's rim or wall", "", facts
    at_rail = any(c[1] >= RAIL_FLANGE_Y_MM[0] - RAIL_NEAR_MM for c in cs)
    if low <= FLOOR_Z_MAX_MM:
        if any(c[1] > RAIL_FLANGE_Y_MM[1] + RAIL_NEAR_MM for c in cs):
            return "on the floor", "beyond the row", facts
        if at_rail:
            return "on the floor", "under the row, at its anchor rail", facts
        if any(crate_margin_m(c[0] / 1000, c[1] / 1000) * 1000 > -BESIDE_CRATE_MM for c in cs):
            return "on the floor", "aisle floor, beside the crate", facts
        return "on the floor", "aisle floor", facts
    if arm_contacts > 0:
        return "on the arm", "the arm touches it, fruit off the floor", facts
    if max(c[2] for c in cs) >= OFF_FLOOR_HIGH_MM:
        return "off the floor", "hanging in the plants", facts
    if at_rail:
        return "off the floor", "lying on the row's anchor rail", facts
    return "off the floor", "low, elsewhere", facts
