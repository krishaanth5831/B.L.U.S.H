#!/usr/bin/env python3
"""rollouts.py: v9 step 9, phase 1 (plan rank 9 of reports/Policy generalisation and recovery.md; K7 2026-12-14:
"start step 9"): the policy's OWN runs stored as training data, every scene kept, each with its outcome, for an ACT
told "good" or "bad" (sim/v9_inputs.py token outcome=D). The form is Claude's proposal, not K7's:
outputs/notes/2026-12-14_v9_step9/README.md.

    eval_truss.py ... --rollouts REPO_ID [--rollouts-like REPO_ID] [--rollouts-window BEFORE_S AFTER_S]
                                                    the recorder below, driven by the test's own scene loop
    python sim/rollouts.py check REPO_ID            a recorded part: one outcome row per episode, in order, lengths,
                                                    the window, the commands files, no frame changed in the buffer
    python sim/rollouts.py readout REPO_ID... [--dry-log GLOB]
                                                    the trial's numbers: MB and seconds per run, memory, success and
                                                    the marks, by "the teacher could / could not" (a dry run's log)
    python sim/rollouts.py labels OUT_REPO_ID SRC_REPO_ID... [--label success|close] [--work DIR]
                                                    the training's mark file for a merged dataset (the sources in merge
                                                    order; one without an outcome file is teacher data: all "good")
    python sim/rollouts.py unit                     pure checks: the window rule, the buckets, the mark files

What a part holds beside lerobot's own files (all under meta/, so scripts/downsample_dataset.py copies them):
  meta/blush_outcome.jsonl      one row per episode: seed, success, bucket, both marks, the window, frames, time, memory
  meta/blush_commands/epNNNNNN.npz   every command and joint reading of the WHOLE scene (also outside the window), for
                                phase 2's rebuild + replay (sim/dagger_truss.py's way of reaching a mid-scene state)
  meta/picture_gate.jsonl       picture_store's gate, as every recording since 2026-11-26
Nothing here is pushed anywhere. Snippets not run in the simulator yet (2026-12-14): see the README's "not checked".
"""
import argparse
import collections
import datetime
import glob
import hashlib
import json
import os
import pathlib
import resource
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v9_inputs as v9  # noqa: E402

OUTCOME_FILE = "meta/blush_outcome.jsonl"
COMMANDS_DIR = "meta/blush_commands"
JAW_NAME = "gripper.pos"              # the action's jaw column (every dataset since v6, info.json names; v9_inputs.JAW)
LABELS_SUBDIR = "outputs/v9_outcome"  # the training's mark files, under the work folder a training runs in (its cwd),
#                                       as train_v9.py's offset statistics (outputs/v9_offset_stats)
LABELS = ("good", "bad")
RULES = ("success", "close")          # which mark trains: label_success (the plan's literal reading) or label_close
# the frame checksum (Window, Recorder): every 4th row of each picture through zlib.adler32. It catches a buffer the
# renderer reuses (the whole picture changes), not a few changed pixels; cheap enough for every frame (Claude's choice,
# 2026-12-14: a full hash of 3 x 640x480x3 bytes a frame would cost about a second per 45 s scene)
SUM_ROWS = 4


def labels_name(repo_id):
    """The mark file's name for a dataset (train_v9.py reads LABELS_SUBDIR / this)."""
    return repo_id.replace("/", "__") + ".jsonl"


# ------------------------------------------------------------------------------------------------------- the outcome
def bucket(rec):
    """The failure bucket of a scene, read_f1.py's rule (outputs/notes/2026-12-09_v9_rates/read_f1.py, line 93),
    the one the step 9 gate was read with: never cut / cut and lost (cut, but not both held 0.5 s and a clean cut) /
    held, not delivered (everything else that failed)."""
    if rec["success"]:
        return "success"
    if not rec["cut"]:
        return "never cut"
    if not (rec.get("held_05s") and rec.get("clean_cut")):
        return "cut and lost"
    return "held not delivered"


def marks(rec):
    """The two marks a run gets (the README's (b)): label_success = the harness's success (K7's rule of 2026-11-29);
    label_close = success, or held but not delivered (the close itself worked; the failure came in the carry)."""
    b = bucket(rec)
    return dict(label_success="good" if b == "success" else "bad",
                label_close="good" if b in ("success", "held not delivered") else "bad")


def checksum(pictures):
    """SUM_ROWS's checksum of a frame's pictures (a dict camera -> HxWx3 array), in camera order."""
    s = 1
    for cam in sorted(pictures):
        s = zlib.adler32(np.ascontiguousarray(np.asarray(pictures[cam])[::SUM_ROWS]).tobytes(), s)
    return s


# -------------------------------------------------------------------------------------------------------- the window
class Window:
    """--rollouts-window: which frames of a scene are stored, chosen as the scene runs (a whole 45 s scene at 640x480
    would hold 3.7 GB of pictures in memory). The anchor is the FIRST close of the jaw: the frame after the command was
    last above v9.OPEN_CMD, once it falls below v9.CLOSE_CMD (v9_inputs.close_starts' rule, eval_truss.py's "first
    closing"); a scene without one uses the frame of its closest approach to the stalk (eval_truss.py's closest_live,
    a running minimum, before the cut); a scene with neither its last frames. The stored frames are the anchor's
    `before` frames before it to `after` frames after it, clipped to the scene. Memory: a ring of before + after + 1
    frames, plus one finished window (references into the same frames).
    push(item, jaw, near): once per frame; jaw = the stored command's jaw, near = the running minimum distance (or
    None). finish() -> dict(kind, anchor, start, end, items): kind "close" / "closest" / "end"."""

    def __init__(self, before, after):
        self.before, self.after = int(before), int(after)
        self.ring = collections.deque(maxlen=self.before + self.after + 1)
        self.i, self.last_open, self.close = -1, None, None
        self.near, self.best, self.snap, self.done = np.inf, None, None, False

    def _take(self, kind, a):
        got = [(j, it) for j, it in self.ring if a - self.before <= j <= a + self.after]
        return dict(kind=kind, anchor=int(a), start=int(got[0][0]), end=int(got[-1][0]), items=[it for _, it in got])

    def push(self, item, jaw, near):
        self.i += 1
        i = self.i
        if self.done:                                   # the close's window is complete: nothing later is stored
            return
        self.ring.append((i, item))
        if self.close is None:
            if jaw > v9.OPEN_CMD:
                self.last_open = i
            elif jaw < v9.CLOSE_CMD and self.last_open is not None:
                self.close = self.last_open + 1
        if self.close is None and near is not None and near < self.near:
            self.near, self.best = float(near), i
        if self.close is not None:
            if i >= self.close + self.after:
                # ⚠️ a slow close (more than `after` frames between its start and the command below 10) has lost its
                # first frames from the ring: the window then starts later (its start says where)
                self.snap, self.done = self._take("close", self.close), True
                self.ring.clear()
        elif self.best is not None and i == self.best + self.after:
            self.snap = self._take("closest", self.best)

    def finish(self):
        if self.i < 0:
            return None
        if self.done:
            return self.snap
        if self.close is not None:                      # the scene ended before close + after
            return self._take("close", self.close)
        if self.best is not None:
            if self.snap is not None and self.snap["anchor"] == self.best:
                return self.snap
            return self._take("closest", self.best)     # the scene ended before best + after: up to its last frame
        return self._take("end", max(0, self.i - self.after))


# ------------------------------------------------------------------------------------------------------ the recorder
class Recorder:
    """eval_truss.py --rollouts: every scene of the test, as the policy played it, into one new local dataset, stored
    exactly as the dataset given by --rollouts-like (or the checkpoint's own): the same features, the same picture
    storage and its gate. begin() at a scene's first frame, frame() after each command is sent (the observation the
    command was made from + the command as sent, as --record stores the teacher's), end() once the scene is judged,
    close() in the test's finally (lerobot's finalize: ⚠️ a part without it is unreadable)."""

    def __init__(self, ds, gate, tap, rop, task, window_frames, info):
        from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE, OBS_STR
        self.ds, self.gate, self.tap, self.rop, self.task, self.info = ds, gate, tap, rop, task, info
        self.K = dict(action=ACTION, env=OBS_ENV_STATE, state=OBS_STATE, obs=OBS_STR)
        self.window_frames = window_frames               # None = whole scenes, else (before, after) in frames
        self.jaw = list(ds.features[ACTION]["names"]).index(JAW_NAME)
        self.obs_feats = {k: v for k, v in ds.features.items() if k != OBS_ENV_STATE}
        self.cams = [k.rsplit(".", 1)[-1] for k, v in ds.features.items() if v["dtype"] == "video"]
        self.out = pathlib.Path(ds.root) / OUTCOME_FILE
        self.cmd_dir = pathlib.Path(ds.root) / COMMANDS_DIR
        self.cmd_dir.mkdir(parents=True, exist_ok=True)
        self.kept = 0
        self.seed = None

    @classmethod
    def create(cls, repo_id, like, robot, tap, rop, task, env_names, fps, own, window_s, info):
        """The new dataset, as eval_truss.py's --record builds its own (generate_truss.py's features, checked against
        the dataset it must match). own = (features, gated, encoder setting, name) of the checkpoint's dataset, used
        when like is None. Exits (robot disconnected, nothing written) when the features differ or when the reference
        dataset is not stored with picture_store (the rollouts must merge with picture_store data)."""
        from lerobot.datasets import (LeRobotDataset, LeRobotDatasetMetadata, aggregate_pipeline_dataset_features,
                                      create_initial_features)
        from lerobot.utils.constants import HF_LEROBOT_HOME, OBS_ENV_STATE
        from lerobot.utils.feature_utils import combine_feature_dicts
        import picture_store
        root = HF_LEROBOT_HOME / repo_id
        if root.exists():
            robot.disconnect()
            sys.exit(f"⚠️ {root} exists already: pick another --rollouts (nothing was written)")
        rfeat = combine_feature_dicts(
            aggregate_pipeline_dataset_features(pipeline=tap, initial_features=create_initial_features(
                action=robot.action_features), use_videos=True),
            aggregate_pipeline_dataset_features(pipeline=rop, initial_features=create_initial_features(
                observation=robot.observation_features), use_videos=True))
        rfeat[OBS_ENV_STATE] = {"dtype": "float32", "shape": [len(env_names)], "names": list(env_names)}
        if like is not None:
            r_meta = LeRobotDatasetMetadata(like, root=HF_LEROBOT_HOME / like)
            feats, name = r_meta.features, like
            gated = picture_store.stored_with_gate(r_meta.root, feats)
            store = picture_store.encoder_of(feats) if gated else None
        else:
            feats, gated, store, name = own
        same = lambda k, v: (v["dtype"], list(v["shape"])) == (feats[k]["dtype"], list(feats[k]["shape"]))  # noqa: E731
        diff = [k for k, v in rfeat.items() if k not in feats or not same(k, v)]
        if diff or not gated:
            robot.disconnect()
            sys.exit(f"⚠️ --rollouts: " + (f"features {diff} differ from {name}'s" if diff else
                                           f"{name} is not stored with picture_store (no picture gate)")
                     + " (nothing was written; a policy trained at 320x240 records like a full-size part, "
                       "--rollouts-like krish5831/blush_sim_teacher_v9_reset_p00, then scripts/downsample_dataset.py)")
        ds = LeRobotDataset.create(repo_id, fps, root=root, robot_type=robot.name, features=rfeat, use_videos=True,
                                   image_writer_threads=4, rgb_encoder=store)
        cams = [k.rsplit(".", 1)[-1] for k, v in rfeat.items() if v["dtype"] == "video"]
        gate = picture_store.Gate(cams, cfg=store)
        win = None if window_s is None else tuple(int(round(s * fps)) for s in window_s)
        print(f"rollouts: every scene into {root}, stored like {name} ({store.vcodec}, g {store.g}); "
              + ("whole scenes" if win is None else
                 f"a window of {window_s[0]:g} s before / {window_s[1]:g} s after the first close ({win[0]} / {win[1]} "
                 f"frames; no close: the closest approach)"), flush=True)
        return cls(ds, gate, tap, rop, task, win, dict(info, like=name, window_s=window_s))

    def begin(self, seed, env):
        self.seed, self.env, self.n, self.t0 = int(seed), env, 0, time.time()
        self.cmds, self.reads = [], []
        self.win = None if self.window_frames is None else Window(*self.window_frames)

    def _store(self, fr, obs):
        self.ds.add_frame(fr)
        self.gate.note(obs)
        self.n += 1

    def frame(self, obs, sent, near):
        from lerobot.utils.feature_utils import build_dataset_frame
        K = self.K
        fr = {**build_dataset_frame(self.obs_feats, self.rop(obs), prefix=K["obs"]),
              **build_dataset_frame(self.ds.features, self.tap((sent, obs)), prefix=K["action"]), "task": self.task}
        fr[K["env"]] = self.env
        self.cmds.append(np.asarray(fr[K["action"]], np.float32).copy())
        self.reads.append(np.asarray(fr[K["state"]], np.float32).copy())
        if self.win is None:
            self._store(fr, obs)
        else:
            self.win.push((fr, obs, checksum({c: obs[c] for c in self.cams})), float(fr[K["action"]][self.jaw]),
                          None if near is None or not np.isfinite(near) else float(near))

    def end(self, rec):
        """Store the scene (its window) as the next episode with its outcome row. Returns fields for the test's log."""
        if not self.cmds:
            return dict(rollout_skipped="no frames")
        t_store = time.time()
        changed = 0
        if self.win is None:
            window = dict(kind="whole", start=0, end=len(self.cmds) - 1)
        else:
            w = self.win.finish()
            for fr, obs, s in w["items"]:
                changed += int(checksum({c: obs[c] for c in self.cams}) != s)
                self._store(fr, obs)
            window = dict(kind=w["kind"], anchor=w["anchor"], start=w["start"], end=w["end"],
                          before_frames=self.window_frames[0], after_frames=self.window_frames[1])
            self.win = None                               # the buffered pictures go with it
        self.ds.save_episode(parallel_encoding=False)    # one camera at a time, as --record (generate_truss: memory)
        ep = self.ds.meta.total_episodes - 1
        self.gate.keep(self.ds.root, ep)
        np.savez(self.cmd_dir / f"ep{ep:06d}.npz", commands=np.stack(self.cmds), readings=np.stack(self.reads),
                 seed=np.int64(self.seed))
        row = dict(episode=ep, seed=self.seed, success=bool(rec["success"]), bucket=bucket(rec), **marks(rec),
                   window=window, frames=self.n, scene_frames=len(self.cmds), frames_changed=changed,
                   cut=bool(rec["cut"]), held_05s=rec.get("held_05s"), clean_cut=rec.get("clean_cut"),
                   in_crate_part=rec.get("in_crate_part"), closest_live_mm=rec.get("closest_live_mm"),
                   gave_up=rec.get("gave_up"), wall_s=round(time.time() - self.t0, 2),
                   store_s=round(time.time() - t_store, 2),
                   peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
                   written=datetime.datetime.now().isoformat(timespec="seconds"), **self.info)
        with open(self.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        self.kept += 1
        print(f"  🎞 rollouts: episode {ep} ({row['label_success']}, {row['bucket']}), {self.n} of {len(self.cmds)} "
              f"frames ({window['kind']}), {row['store_s']} s to store, peak memory {row['peak_rss_mb']:.0f} MB"
              + (f", ⚠️ {changed} buffered frames CHANGED before storage" if changed else ""), flush=True)
        return dict(rollout_episode=ep, rollout_frames=self.n, rollout_window=window, rollout_label=row["label_success"],
                    rollout_frames_changed=changed)

    def close(self):
        """lerobot's finalize, then the part's own checks (printed; a failed check does not raise, so the test's
        summary row is still written)."""
        self.ds.finalize()
        root = pathlib.Path(self.ds.root)
        print(f"💾 rollouts: {self.kept} episodes in {root}, local only; nothing pushed", flush=True)
        if not self.kept:
            return
        try:
            rows = [json.loads(x) for x in open(root / OUTCOME_FILE) if x.strip()]
            changed = sum(r["frames_changed"] for r in rows)
            print(f"rollouts: frames unchanged between capture and storage: "
                  f"{'PASS' if changed == 0 else 'FAIL (' + str(changed) + ' changed)'}", flush=True)
            import picture_store
            checked, failed = picture_store.gate(self.ds.repo_id, root=root)
            problems = check(self.ds.repo_id, root)
            good = not problems and checked > 0 and not failed
            print(f"rollouts.py check {self.ds.repo_id}: " + ("ALL PASS" if good else
                                                               f"FAILED: {problems}; picture gate: {checked} frames "
                                                               f"checked, {len(failed)} differ"), flush=True)
        except Exception as e:                            # a diagnostic: the data is stored and finalized already
            print(f"⚠️ rollouts: the part's checks could not run: {type(e).__name__}: {e}", flush=True)


# ---------------------------------------------------------------------------------------------------- reading parts
def lerobot_home():
    from lerobot.utils.constants import HF_LEROBOT_HOME
    return pathlib.Path(HF_LEROBOT_HOME)


def outcome_rows(root):
    p = pathlib.Path(root) / OUTCOME_FILE
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else None


def episode_lengths(root):
    import pandas as pd
    files = sorted(glob.glob(str(pathlib.Path(root) / "meta/episodes/*/*.parquet")))
    ep = pd.concat([pd.read_parquet(f, columns=["episode_index", "length"]) for f in files]).sort_values("episode_index")
    return [int(x) for x in ep["length"]]


def check(repo_id, root=None):
    """A recorded part (or its _s5): the problems found, [] = all fine."""
    root = pathlib.Path(root) if root else lerobot_home() / repo_id
    out = []
    n = int(json.load(open(root / "meta/info.json"))["total_episodes"])
    rows = outcome_rows(root)
    if rows is None:
        return [f"no {OUTCOME_FILE}"]
    if [r["episode"] for r in rows] != list(range(n)):
        out.append(f"outcome rows {[r['episode'] for r in rows][:8]}... are not episodes 0..{n - 1} in order")
    lens = episode_lengths(root)
    bad = [r["episode"] for r, L in zip(rows, lens) if r["frames"] != L]
    if len(lens) != n or bad:
        out.append(f"stored lengths differ from the outcome rows' frames: episodes {bad[:8]}")
    for r in rows:
        w = r["window"]
        if w["end"] - w["start"] + 1 != r["frames"] or not 0 <= w["start"] <= w["end"] < r["scene_frames"]:
            out.append(f"episode {r['episode']}: window {w} does not hold its {r['frames']} frames")
        if r["frames_changed"]:
            out.append(f"episode {r['episode']}: {r['frames_changed']} frames changed in the buffer")
        if r["label_success"] not in LABELS or r["label_close"] not in LABELS:
            out.append(f"episode {r['episode']}: marks {r['label_success']!r} / {r['label_close']!r}")
        c = root / COMMANDS_DIR / f"ep{r['episode']:06d}.npz"
        if not c.exists():
            out.append(f"episode {r['episode']}: no {c.name}")
        else:
            z = np.load(c)
            if z["commands"].shape != (r["scene_frames"], 6) or z["readings"].shape != (r["scene_frames"], 6) \
                    or int(z["seed"]) != r["seed"]:
                out.append(f"episode {r['episode']}: {c.name} holds {z['commands'].shape} / seed {int(z['seed'])}")
    gate = root / "meta/picture_gate.jsonl"
    g = [json.loads(x)["episode"] for x in open(gate) if x.strip()] if gate.exists() else []
    if g != list(range(n)):
        out.append(f"picture gate rows {g[:8]}... are not episodes 0..{n - 1}")
    return out


def dir_bytes(root):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs) if root.exists() else 0


def readout(repos, dry_glob):
    """The trial's table (README (d) step 5)."""
    home = lerobot_home()
    kept_by_seed = {}
    for f in sorted(glob.glob(os.path.expanduser(dry_glob))) if dry_glob else []:
        for x in open(f):
            if x.strip():
                r = json.loads(x)
                if "seed" in r and not r.get("summary"):
                    kept_by_seed[int(r["seed"])] = bool(r.get("kept"))
    allrows, per_run = [], {}
    print("| part | runs | frames / run | MB / run full | MB / run 320x240 | wall s / run | store s / run | "
          "peak MB | success | good (success) | good (close) | never cut | cut and lost | held not delivered |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for repo in repos:
        root = home / repo
        rows = outcome_rows(root) or []
        problems = check(repo, root) if rows else ["no outcome rows"]
        n = len(rows)
        if not n:
            print(f"| {repo} | 0 | | | | | | | | | | | | |  {problems}")
            continue
        full, small = dir_bytes(root), dir_bytes(home / f"{repo}_s5")
        b = collections.Counter(r["bucket"] for r in rows)
        kind = "whole" if rows[0]["window"]["kind"] == "whole" else "window"
        per_run.setdefault(kind, []).append((full / n, small / n if small else None, np.mean([r["wall_s"] for r in rows])))
        print(f"| {repo.split('/')[-1]} | {n} | {np.mean([r['frames'] for r in rows]):.0f} | {full / n / 1e6:.1f} | "
              + (f"{small / n / 1e6:.1f}" if small else "-") + f" | {np.mean([r['wall_s'] for r in rows]):.1f} | "
              f"{np.mean([r['store_s'] for r in rows]):.1f} | {max(r['peak_rss_mb'] for r in rows):.0f} | "
              f"{sum(r['success'] for r in rows)} | {sum(r['label_success'] == 'good' for r in rows)} | "
              f"{sum(r['label_close'] == 'good' for r in rows)} | {b['never cut']} | {b['cut and lost']} | "
              f"{b['held not delivered']} |" + (f"  ⚠️ {problems}" if problems else ""))
        allrows += rows
    if kept_by_seed:
        print("\nby the teacher's dry run of the same seeds:")
        for k, name in ((True, "the teacher could"), (False, "the teacher could not")):
            rs = [r for r in allrows if kept_by_seed.get(r["seed"]) is k]
            if rs:
                print(f"  {name}: {len(rs)} runs, success {sum(r['success'] for r in rs)}, bad marks "
                      f"{sum(r['label_success'] == 'bad' for r in rs)}; buckets "
                      f"{dict(collections.Counter(r['bucket'] for r in rs))}")
        miss = [r["seed"] for r in allrows if r["seed"] not in kept_by_seed]
        if miss:
            print(f"  ⚠️ {len(miss)} runs' seeds are not in the dry log: {miss[:10]}")
    print("\nfor the full recording (the parts' own means; the merged set adds v9_s5's 32.5 GB):")
    for kind, xs in per_run.items():
        full, wall = np.mean([x[0] for x in xs]), np.mean([x[2] for x in xs])
        smalls = [x[1] for x in xs if x[1]]
        for N in (2000, 4000):
            print(f"  {kind}, {N} runs: {full * N / 1e9:.0f} GB full size, "
                  + (f"{np.mean(smalls) * N / 1e9:.1f} GB at 320x240" if smalls else "320x240 not shrunk yet")
                  + f"; {wall * N / 3600:.1f} h with one job, {wall * N / 3 / 3600:.1f} h with three")


# --------------------------------------------------------------------------------------------- the training's marks
def read_labels(path, n_episodes):
    """A mark file (LABELS_SUBDIR / labels_name(repo)): rows {"episode": e, "label": "good"|"bad", ...}, any number of
    {"about": ...} rows. Every episode 0 .. n_episodes - 1 exactly once, else ValueError. Returns (the marks' values per
    episode as float32 (v9.OUTCOME_VALUES), the file's sha256, a summary for the marker)."""
    raw = pathlib.Path(path).read_bytes()
    rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    about = [r["about"] for r in rows if "about" in r and "episode" not in r]
    seen, problems = {}, []
    for r in rows:
        if "episode" not in r:
            continue
        e, lab = int(r["episode"]), r.get("label")
        if lab not in LABELS:
            problems.append(f"episode {e}: label {lab!r}")
        if e in seen:
            problems.append(f"episode {e} twice")
        seen[e] = lab
    missing = sorted(set(range(n_episodes)) - set(seen))
    extra = sorted(set(seen) - set(range(n_episodes)))
    if missing or extra:
        problems.append(f"{len(missing)} episodes without a mark ({missing[:5]}), {len(extra)} beyond the dataset's "
                        f"{n_episodes} ({extra[:5]})")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems[:6]))
    values = np.array([v9.OUTCOME_VALUES[seen[e]] for e in range(n_episodes)], dtype=np.float32)
    good = int((values > 0).sum())
    src = collections.Counter(str(r.get("source", "?")) for r in rows if "episode" in r)
    return values, hashlib.sha256(raw).hexdigest(), dict(episodes=n_episodes, good=good, bad=n_episodes - good,
                                                         sources=dict(src), about=about)


def label_rows(roots, rule):
    """The mark rows of a merge of these datasets in this order (lerobot's aggregate_datasets numbers part k's episode
    e as the earlier parts' episodes + e, as picture_store.merge_gates): a dataset with an outcome file gives each
    episode its label_<rule>; one without is teacher data, every episode "good" (RECAP marks demonstrations positive,
    arXiv 2511.14759 Sec. V-D)."""
    if rule not in RULES:
        raise ValueError(f"label rule {rule!r}: one of {RULES}")
    out, off = [], 0
    for root in map(pathlib.Path, roots):
        n = int(json.load(open(root / "meta/info.json"))["total_episodes"])
        rows = outcome_rows(root)
        if rows is None:
            out += [dict(episode=off + e, label="good", source=root.name, teacher=True) for e in range(n)]
        else:
            if [r["episode"] for r in rows] != list(range(n)):
                raise ValueError(f"{root}: its outcome rows are not episodes 0..{n - 1}")
            out += [dict(episode=off + r["episode"], label=r["label_" + rule], source=root.name, seed=r["seed"],
                         success=r["success"], bucket=r["bucket"]) for r in rows]
        off += n
    return out


def write_labels(path, rows, about):
    path = pathlib.Path(path)
    if path.exists():
        sys.exit(f"⚠️ {path} exists already (nothing was written): a mark file is never changed under a training")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in [dict(about=about)] + rows))
    return path


# ------------------------------------------------------------------------------------------------------------- unit
def unit():
    fails = []

    def ok(cond, text):
        print(("PASS " if cond else "FAIL ") + text, flush=True)
        if not cond:
            fails.append(text)

    def run(jaw, near, before=90, after=45):
        w = Window(before, after)
        for i, (j, d) in enumerate(zip(jaw, near)):
            w.push(i, j, d)
        return w.finish()

    T = 300
    far = [None] * T
    jaw = [50.0] * 100 + [1.0] * 200                                   # the command falls at frame 100
    r = run(jaw, far)
    ok(r["kind"] == "close" and (r["anchor"], r["start"], r["end"]) == (100, 10, 145) and r["items"] == list(range(10, 146)),
       f"a close at frame 100: frames 10..145 stored (3.0 s before, 1.5 s after at 30 fps): {r['kind']} "
       f"{r['anchor']} {r['start']}..{r['end']}")
    r = run(jaw[:120], far[:120])
    ok((r["kind"], r["start"], r["end"]) == ("close", 10, 119), "the scene ends 20 frames after the close: up to its end")
    dist = [abs(i - 50) + 1.0 for i in range(T)]                       # closest at frame 50, never closed
    running = list(np.minimum.accumulate(dist))
    r = run([50.0] * T, running)
    ok((r["kind"], r["anchor"], r["start"], r["end"]) == ("closest", 50, 0, 95),
       f"no close: the closest approach (frame 50), clipped at the scene's start: {r['kind']} {r['anchor']} "
       f"{r['start']}..{r['end']}")
    r = run([50.0] * 200 + [1.0] * 100, running)
    ok((r["kind"], r["anchor"], r["start"], r["end"]) == ("close", 200, 110, 245),
       "a close after the closest approach wins")
    r = run([50.0] * 100 + [1.0] * 20 + [50.0] * 30 + [1.0] * 150, far)
    ok((r["kind"], r["anchor"]) == ("close", 100), "two closes: the first one")
    r = run([50.0] * 100 + [15.0] * 60 + [5.0] * 140, far)             # starts at 100, below 10 only at 160
    ok((r["kind"], r["anchor"], r["start"], r["end"]) == ("close", 100, 25, 145),
       f"a slow close (60 frames to fall below 10): its first frames are lost, the window starts at 25 "
       f"({r['start']}..{r['end']})")
    r = run([50.0] * 40, [None] * 40)
    ok((r["kind"], r["start"], r["end"]) == ("end", 0, 39), "neither a close nor a distance: the last frames")
    r = run([5.0] * 40 + [1.0] * 100, far)
    ok(r["kind"] == "end", "a jaw that was never above 20 has no close (v9_inputs.close_starts)")
    w = Window(90, 45)
    for i in range(1000):
        w.push(i, 50.0 if i < 500 else 1.0, None)
    ok(len(w.ring) == 0 and w.done and len(w.finish()["items"]) == 136, "once the close's window is complete the ring is "
       "emptied and later frames are not kept (memory)")
    # buckets and marks
    base = dict(success=False, cut=True, held_05s=True, clean_cut=True)
    for rec, want in ((dict(base, success=True), ("success", "good", "good")),
                      (dict(base, cut=False), ("never cut", "bad", "bad")),
                      (dict(base, held_05s=False), ("cut and lost", "bad", "bad")),
                      (dict(base, clean_cut=False), ("cut and lost", "bad", "bad")),
                      (base, ("held not delivered", "bad", "good"))):
        m = marks(rec)
        ok((bucket(rec), m["label_success"], m["label_close"]) == want, f"bucket and marks: {want}")
    a = np.zeros((480, 640, 3), np.uint8)
    s0 = checksum({"high": a})
    b = a.copy()
    b[::SUM_ROWS] = 1
    ok(checksum({"high": b}) != s0 and checksum({"high": a.copy()}) == s0, "the frame checksum sees a rewritten picture")
    # the mark files
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        p = td / "m.jsonl"
        p.write_text(json.dumps({"about": "made up"}) + "\n" + "".join(
            json.dumps({"episode": e, "label": "good" if e % 3 else "bad"}) + "\n" for e in (2, 0, 1, 3)))
        vals, sha, summ = read_labels(p, 4)
        ok(vals.tolist() == [-1.0, 1.0, 1.0, -1.0] and summ["good"] == 2 and summ["about"] == ["made up"]
           and len(sha) == 64, f"a mark file read in any row order: {vals.tolist()}, {summ}")
        for text, rows in (("a missing episode", [(0, "good"), (1, "bad")]),
                           ("an episode twice", [(0, "good"), (1, "bad"), (1, "good"), (2, "good")]),
                           ("an unknown label", [(0, "good"), (1, "maybe"), (2, "good")]),
                           ("an episode beyond the dataset", [(0, "good"), (1, "bad"), (2, "good"), (3, "bad")])):
            q = td / "bad.jsonl"
            q.write_text("".join(json.dumps({"episode": e, "label": lab}) + "\n" for e, lab in rows))
            try:
                read_labels(q, 3)
                ok(False, f"a mark file with {text} is refused")
            except ValueError as e:
                ok(True, f"a mark file with {text} is refused ({str(e)[len(str(q)) + 2:][:70]})")
        for name, n, rows in (("teacher", 3, None), ("partA", 2, ["bad", "good"]), ("partB", 1, ["good"])):
            d = td / name / "meta"
            d.mkdir(parents=True)
            (d / "info.json").write_text(json.dumps({"total_episodes": n}))
            if rows:
                (td / name / OUTCOME_FILE).write_text("".join(json.dumps(dict(
                    episode=e, seed=100 + e, success=lab == "good", bucket="x", label_success=lab,
                    label_close="good")) + "\n" for e, lab in enumerate(rows)))
        lr = label_rows([td / "teacher", td / "partA", td / "partB"], "success")
        ok([(r["episode"], r["label"]) for r in lr] == [(0, "good"), (1, "good"), (2, "good"), (3, "bad"), (4, "good"),
                                                         (5, "good")],
           "merge order: the teacher's 3 episodes good, then part A's 2 renumbered 3-4, part B's 1 as 5")
        ok([r["label"] for r in label_rows([td / "partA"], "close")] == ["good", "good"], "the close rule takes "
           "label_close")
        out = write_labels(td / "out.jsonl", lr, "unit")
        vals, _, summ = read_labels(out, 6)
        ok(summ["good"] == 5 and summ["sources"] == {"teacher": 3, "partA": 2, "partB": 1},
           f"written and read back: {summ['sources']}")
    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}: rollouts.py unit")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("repo")
    p = sub.add_parser("readout")
    p.add_argument("repos", nargs="+")
    p.add_argument("--dry-log", default=None, help="glob of the teacher's dry-run attempt log(s) of the same seeds")
    p = sub.add_parser("labels")
    p.add_argument("out", help="repo id of the merged dataset the marks are for")
    p.add_argument("sources", nargs="+", help="the merge's datasets, in merge order (teacher data first)")
    p.add_argument("--label", choices=RULES, default="success")
    p.add_argument("--work", type=pathlib.Path, default=HERE.parent,
                   help="the work folder trainings run in (train_laptop.sh's WORK; default this checkout)")
    sub.add_parser("unit")
    a = ap.parse_args()
    if a.cmd == "unit":
        sys.exit(0 if unit() else 1)
    if a.cmd == "check":
        problems = check(a.repo)
        print("\n".join(f"FAIL {x}" for x in problems) or f"PASS {a.repo}: one outcome row per episode, in order, "
              "lengths, windows, commands files, picture gate rows")
        print(f"\n{'ALL PASS' if not problems else str(len(problems)) + ' FAILED'}: rollouts.py check")
        sys.exit(1 if problems else 0)
    if a.cmd == "readout":
        return readout(a.repos, a.dry_log)
    home = lerobot_home()
    rows = label_rows([home / s for s in a.sources], a.label)
    path = write_labels(a.work / LABELS_SUBDIR / labels_name(a.out), rows,
                        f"marks of {a.out} = {' + '.join(a.sources)} in this order, rule label_{a.label}, written "
                        f"{datetime.datetime.now().isoformat(timespec='seconds')} by sim/rollouts.py labels")
    print(f"{len(rows)} marks ({sum(r['label'] == 'good' for r in rows)} good) -> {path}")


if __name__ == "__main__":
    main()
