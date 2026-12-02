"""How a chunked policy (ACT) is PLAYED: when it plans, and which of its planned actions go to the arm.
v8 step 0 (K7 2026-12-02: "try playing around with things like chunk size, refiner, blend and inference delay to see
how it affects the policy"); eval_truss.py --inference-delay / --refine-aim use it. Without those two options
eval_truss.py calls ACT's own select_action, as before.

ACT plans a chunk of C actions (chunk_size, 100) from one observation; its select_action plays the first N
(n_action_steps) blind and then plans again. Executor keeps its own queue instead (ACT's _action_queue stays empty:
⚠️ it is a deque(maxlen=n_action_steps), which silently drops actions from the left when overfilled):

inference delay D (the real arm acts on a picture that is already old):
    the next plan is asked for when D actions of the current plan are left; the arm plays those D while the policy
    thinks, and the new plan starts at its own D-th action, because its first D were meant for frames that have
    already passed. Every plan plays its actions D .. D+N-1, so N + D <= C and N >= D. At the start of a scene there
    is no plan yet: select_action returns None for D frames, and the caller keeps the arm's goals (holds still).
    D = 0 is ACT's own select_action exactly (scripts/check_plan_exec.py checks it against lerobot's code).

refine aim every K frames (D = 0 only; the v7 failure analysis: the close is decided 1.35 s ahead, from 2-4 cm,
and never looked at again):
    armed when a new plan's queued actions hold the close: the jaw command falls below CLOSE_CMD after the scene's
    jaw was at or above OPEN_CMD (scripts/last_look.py's rule, in robot command units; "was open" carries over from
    the actions already played, so an approach at a command of 27 after an earlier 30+ still counts). From then on
    the policy plans again every K frames from the current observation, and only the ARM joints of the queued
    actions are swapped for the new plan's, aligned to now. The jaw:
      keep      plays the plan that scheduled the close (its close time and its whole jaw channel)
      no-later  before the scheduled close: whichever of the newest plan and the scheduling plan is more closed at
                that frame, so the close can come earlier, never later; from the scheduled close on: the
                scheduling plan's jaw (so a re-open later in that chunk is not suppressed)
    Refining stops once the close is PLAYED (a played jaw command below CLOSE_CMD after the jaw was open). The rest
    of the queue then plays as it stands (arm from the last new plan, jaw as above), and the policy plans again
    when it is used up, as usual. It arms again only for a later close, after the jaw has been open again.
    ⚠️ It arms only before the cut: the caller passes the simulator's cut flag. A real arm would need its own signal
    (for example: only the first close of a pick). Everything else uses only the policy's own outputs.
"""
import collections

import torch

CLOSE_CMD = 20.0    # scripts/last_look.py CLOSE_CMD = eval_truss.PRE_CLOSE_CMD: below this the jaw is closing (Day 1
#                     traces of 20k: at a command of 20 the real jaw is still ~19 of 50 open, the blade bites 9-17
#                     frames later)
OPEN_CMD = 30.0     # scripts/last_look.py OPEN_CMD = eval_truss.PRE_CLOSE_OPEN
ARM, JAW = slice(0, 5), 5   # an action's channels in arm_map.JOINTS order: 5 arm joints, then the gripper


class Executor:
    """predict(batch) -> the policy's chunk (1, C, A) in its normalised units (ACT's predict_action_chunk).
    jaw_cmd(x) -> the robot command (gripper.pos) of a normalised jaw value: an increasing map (the postprocessor's
    affine un-normalisation), so "more closed" is the smaller value in either unit."""

    def __init__(self, predict, n, chunk, delay=0, refine_k=None, refine_mode="keep", jaw_cmd=float):
        if not (1 <= n and 0 <= delay <= n and n + delay <= chunk):
            raise ValueError(f"need 0 <= delay <= n and n + delay <= chunk (n {n}, delay {delay}, chunk {chunk})")
        if refine_k is not None and (refine_k < 1 or delay):
            raise ValueError("--refine-aim needs K >= 1 and no inference delay")
        if refine_mode not in ("keep", "no-later"):
            raise ValueError(refine_mode)
        self.predict, self.n, self.chunk, self.delay = predict, n, chunk, delay
        self.refine_k, self.refine_mode, self.jaw_cmd = refine_k, refine_mode, jaw_cmd
        self.reset()

    def reset(self):
        """Once per scene, with the policy's own reset."""
        self.q = collections.deque([None] * self.delay)   # None = no plan yet: the arm keeps its goals
        self.held = None          # the next plan, asked for early (--inference-delay), not yet playing
        self.frame = 0            # select_action calls so far in this scene = the frame of the next action
        self.was_open = False     # the played jaw command reached OPEN_CMD since the last played close
        self.sched = None         # while refining: the scheduling plan's jaw by frame, the close's frame, the event
        self.next_refresh = None
        self.last = None          # what this frame's call did: "plan", "refresh" or None (for the trace)
        self.plans = self.refreshes = 0
        self.events = []          # one per arming: armed frame, planned close frame, played close frame, refreshes

    # -- what the caller asks before select_action (to prepare the pictures a plan is made from) --
    def plans_now(self, cut=False):
        """True when this frame's select_action asks the policy for a plan (a new one or a refresh)."""
        if not self.q:
            if self.held is None:
                return True
            left, held_after = self.n, None           # the held plan fills the queue this frame
        else:
            left, held_after = len(self.q), self.held
        if self.delay and held_after is None and left == self.delay:
            return True
        return bool(self.q) and self._refresh_due(cut)

    def _refresh_due(self, cut):
        return self.sched is not None and not cut and self.frame >= self.next_refresh

    def _plan(self, batch, kind):
        self.last = kind
        if kind == "plan":
            self.plans += 1
        else:
            self.refreshes += 1
        return self.predict(batch)

    # -- the policy's select_action, with the queue kept here --
    def select_action(self, batch, cut=False):
        """The normalised action (1, A) to play this frame, or None (no plan yet: hold the arm's goals)."""
        self.last = None
        if self.sched is not None and cut:            # not expected: the close is played before the blade bites
            self._disarm("cut")
        if not self.q:
            if self.held is None:                     # D = 0: plan now and play it from its first action
                self.held = self._plan(batch, "plan")
            if self.sched is not None:                # not expected: a scheduled close is always inside the queue
                self._disarm("queue used up")
            self.q.extend(self.held[:, self.delay:self.delay + self.n].transpose(0, 1))   # each (1, A)
            self.held = None
            if self.refine_k and not cut:
                self._arm()
        if self.delay and self.held is None and len(self.q) == self.delay:
            self.held = self._plan(batch, "plan")     # D actions left: the next plan, from this observation
        elif self.q and self._refresh_due(cut):
            self._refresh(self._plan(batch, "refresh"))
        act = self.q.popleft()
        if act is not None:
            self._played(act)
        self.frame += 1
        return act

    def _arm(self):
        """A new plan just filled the queue: does it hold the close? q[i] is the action for frame self.frame + i."""
        jaw = torch.stack([a[0, JAW] for a in self.q])          # normalised, one per queued frame (D = 0: no None)
        was_open = self.was_open
        for i, x in enumerate(jaw.tolist()):
            c = self.jaw_cmd(x)
            if c >= OPEN_CMD:
                was_open = True
            elif was_open and c < CLOSE_CMD:
                ev = dict(armed=self.frame, close_planned=self.frame + i, close_played=None, refreshes=0, ended=None)
                self.sched = dict(t0=self.frame, jaw=jaw.clone(), t_close=self.frame + i, event=ev)
                self.next_refresh = self.frame + self.refine_k
                self.events.append(ev)
                return

    def _refresh(self, new):
        """new[:, j] is the new plan's action for frame self.frame + j; q[i] is the queue's for frame self.frame + i."""
        s = self.sched
        for i, a in enumerate(self.q):
            f = self.frame + i
            if self.refine_mode == "keep" or f >= s["t_close"]:
                jaw = s["jaw"][f - s["t0"]].reshape(1, 1).to(a)
            else:                                     # no-later, before the scheduled close: the more closed one
                jaw = torch.minimum(new[:, i, JAW], s["jaw"][f - s["t0"]].to(new)).reshape(1, 1).to(a)
            self.q[i] = torch.cat([new[:, i, ARM].to(a), jaw], dim=-1)
        s["event"]["refreshes"] += 1
        self.next_refresh = self.frame + self.refine_k

    def _played(self, act):
        c = self.jaw_cmd(float(act[0, JAW]))
        if c >= OPEN_CMD:
            self.was_open = True
        elif self.was_open and c < CLOSE_CMD:         # a close is played
            self.was_open = False
            if self.sched is not None:
                self.sched["event"]["close_played"] = self.frame
                self._disarm("close played")

    def _disarm(self, why):
        self.sched["event"]["ended"] = why
        self.sched = self.next_refresh = None

    def scene_summary(self):
        """For the scene's log row."""
        return dict(plans=self.plans, refreshes=self.refreshes, events=[dict(e) for e in self.events])
