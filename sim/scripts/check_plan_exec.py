#!/usr/bin/env python3
"""Offline check of sim/plan_exec.py (eval_truss.py --inference-delay / --refine-aim), no simulator, no network:
a stub policy whose plans carry their own serial number and action index, so every played action says which plan
and which index it came from. Run in the lerobot-mj4 env (it compares against lerobot's own ACT select_action):
    python sim/scripts/check_plan_exec.py
Checks:
  1. no delay, no refiner = lerobot's ACTPolicy.select_action exactly (N 100, 90, 75, 50, 25, 1)
  2. delay D: D frames of None at the start, plans asked for at frames 0, N, 2N, ..., frame f plays plan
     (f - D) // N at index f - plan * N (so every plan plays its actions D .. D+N-1)
  3. refiner keep: armed by the plan that holds the close, arm joints swapped every K frames aligned to now, the
     jaw the scheduling plan's, the close played when scheduled although every new plan postpones it
  4. refiner no-later: postponing plans do not postpone it; a plan that closes earlier closes it earlier; after
     the scheduled close the scheduling plan's jaw plays (a re-open later in that chunk is not suppressed)
  5. not armed after the cut; armed again for a second close once the jaw was open again
  6. plans_now() says True exactly in the frames where the policy is asked for a plan (every test)
"""
import collections
import pathlib
import sys
import types

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import plan_exec  # noqa: E402

C, A = 100, 6


class Stub:
    """predict(batch): a (1, C, A) chunk; arm channels = serial * 1000 + index (+ 0.1 per channel), jaw = jaw(o, i, s)
    in command units (the check's jaw_cmd is the identity), o = the frame of the observation (batch["frame"])."""

    def __init__(self, jaw=lambda o, i, s: 25.0):
        self.jaw, self.calls = jaw, []

    def __call__(self, batch):
        o, s = batch["frame"], len(self.calls)
        self.calls.append(o)
        out = torch.zeros(1, C, A)
        for i in range(C):
            out[0, i, :5] = torch.tensor([s * 1000 + i + 0.1 * c for c in range(5)])
            out[0, i, 5] = self.jaw(o, i, s)
        return out


def run(ex, stub, frames, cut=lambda f: False):
    """Play frames; returns (played actions, frames where plans_now said True), and checks item 6."""
    played, said = [], []
    for f in range(frames):
        n0 = len(stub.calls)
        pn = ex.plans_now(cut(f))
        a = ex.select_action({"frame": f}, cut=cut(f))
        asked = len(stub.calls) > n0
        assert pn == asked, f"frame {f}: plans_now {pn}, but the policy was asked: {asked}"
        if pn:
            said.append(f)
        played.append(a)
    return played, said


def who(a):
    """(serial, index) of a played action, from its first arm channel."""
    v = int(round(float(a[0, 0])))
    return v // 1000, v % 1000


def check_stock():
    from lerobot.policies.act.modeling_act import ACTPolicy
    for n in (100, 90, 75, 50, 25, 1):
        s1, s2 = Stub(), Stub()
        stock = types.SimpleNamespace(config=types.SimpleNamespace(temporal_ensemble_coeff=None, n_action_steps=n),
                                      _action_queue=collections.deque([], maxlen=n), predict_action_chunk=s1,
                                      eval=lambda: None)
        ex = plan_exec.Executor(s2, n, C)
        for f in range(1000):
            a = ACTPolicy.select_action(stock, {"frame": f})
            assert ex.plans_now() == (f % n == 0)
            b = ex.select_action({"frame": f})
            assert torch.equal(a, b), (n, f)
        assert s1.calls == s2.calls, n
    print("1. no delay, no refiner = lerobot's ACT select_action (N 100, 90, 75, 50, 25, 1): ok")


def check_delay():
    for n, d in ((90, 3), (90, 10), (90, 0), (50, 50)):
        st = Stub()
        ex = plan_exec.Executor(st, n, C, delay=d)
        played, said = run(ex, st, 1000)
        assert said == list(range(0, 1000, n)), (n, d, said[:5])
        assert st.calls == said
        for f, a in enumerate(played):
            if f < d:
                assert a is None, (n, d, f)
                continue
            p = (f - d) // n
            assert who(a) == (p, f - p * n), (n, d, f, who(a))
            assert d <= f - p * n < d + n
    print("2. delay D (N 90: D 3, 10, 0; N 50: D 50): None for D frames, plan p plays its actions D .. D+N-1: ok")


def scene_jaw(close_at=140, open_from=5, wide_until=20):
    """The jaw of a scene in command units by absolute frame: shut at home, wide open, open for the approach (27,
    below OPEN_CMD: 'was open' must carry over), then shut from close_at."""
    return lambda t: 1.0 if t < open_from else 35.0 if t < wide_until else 27.0 if t < close_at else 1.0


def check_refine_keep():
    base = scene_jaw()
    # plans made before the close: the scene's close at 140; every plan made from 101 on postpones it (40 ahead)
    st = Stub(jaw=lambda o, i, s: base(o + i) if o <= 100 else (27.0 if i < 40 else 1.0))
    ex = plan_exec.Executor(st, 100, C, refine_k=10, refine_mode="keep")
    played, said = run(ex, st, 400)
    assert said[:6] == [0, 100, 110, 120, 130, 140] and 200 in said, said[:8]
    for f in range(100, 200):
        a = played[f]
        r = max(x for x in (100, 110, 120, 130, 140) if x <= f)
        assert who(a) == ([0, 100, 110, 120, 130, 140].index(r), f - r), (f, who(a))   # arm: newest plan, aligned
        assert float(a[0, 5]) == base(f), (f, float(a[0, 5]))                            # jaw: the scheduling plan's
    ev = ex.events[0]
    assert (ev["armed"], ev["close_planned"], ev["close_played"], ev["refreshes"]) == (100, 140, 140, 4), ev
    print("3. refiner keep: armed at 100, arm swapped at 110/120/130/140 aligned to now, close played at 140 as "
          "scheduled (every new plan postponed it): ok")


def check_refine_nolater():
    base = scene_jaw()
    # (a) postponing plans: the close stays at 140; the scheduling plan re-opens at 170 (a retry): that plays
    sched = lambda t: base(t) if t < 170 else 35.0   # noqa: E731
    st = Stub(jaw=lambda o, i, s: sched(o + i) if o <= 100 else (27.0 if i < 40 else 1.0))
    ex = plan_exec.Executor(st, 100, C, refine_k=10, refine_mode="no-later")
    played, _ = run(ex, st, 300)
    jaw = [float(a[0, 5]) for a in played]
    first = next(f for f in range(100, 300) if jaw[f] < plan_exec.CLOSE_CMD)
    assert first == 140, first
    assert all(jaw[f] == 35.0 for f in range(170, 200)), jaw[165:175]          # not suppressed after the close
    # (b) one plan (made at 120) closes earlier, at 125: the close comes at 125
    st = Stub(jaw=lambda o, i, s: base(o + i) if o <= 100 else (1.0 if o == 120 and o + i >= 125 else 27.0))
    ex = plan_exec.Executor(st, 100, C, refine_k=10, refine_mode="no-later")
    played, said = run(ex, st, 300)
    jaw = [float(a[0, 5]) for a in played]
    first = next(f for f in range(100, 300) if jaw[f] < plan_exec.CLOSE_CMD)
    assert first == 125, first
    ev = ex.events[0]
    assert (ev["close_planned"], ev["close_played"], ev["refreshes"]) == (140, 125, 2), ev
    assert 130 not in said, said                                               # refining stopped at the close
    print("4. refiner no-later: postponing plans keep the close at 140, an earlier plan closes at 125, the "
          "scheduling plan's re-open after its close plays: ok")


def check_refine_cut_rearm():
    base = scene_jaw()
    # the first close (140) misses; the jaw opens again (35 from 200) and closes at 260; the cut at 275; after the
    # cut a release (open at 330) and a close at 360 must NOT arm
    jaw = lambda t: base(t) if t < 200 else 35.0 if t < 260 else 1.0 if t < 330 else 35.0 if t < 360 else 1.0  # noqa: E731
    st = Stub(jaw=lambda o, i, s: jaw(o + i))
    ex = plan_exec.Executor(st, 100, C, refine_k=10, refine_mode="keep")
    played, said = run(ex, st, 500, cut=lambda f: f >= 275)
    got = [(e["armed"], e["close_planned"], e["close_played"]) for e in ex.events]
    assert got == [(100, 140, 140), (200, 260, 260)], got
    assert not any(300 <= f < 400 and f % 100 for f in said), said             # no refresh after the cut
    print("5. a missed close then a second close: armed twice; after the cut nothing arms: ok")


if __name__ == "__main__":
    check_stock()
    check_delay()
    check_refine_keep()
    check_refine_nolater()
    check_refine_cut_rearm()
    print("6. plans_now() matched every frame where the policy was asked, in every check above: ok")
