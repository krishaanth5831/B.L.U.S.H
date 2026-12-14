#!/usr/bin/env python3
"""Run a trained truss-harvesting policy on the sim arm in scenes it never trained on, and watch it (K7, 2026-11-04).

    python eval_truss.py ../outputs/train/act_truss_v1/checkpoints/last/pretrained_model
    python eval_truss.py <policy> --scenes 5 --seed-start 1234567      # replay: the seeds are printed
    python eval_truss.py <policy> --headless --no-dr --no-yolo --same-seed --seed-start 9100009 --scenes 20 --noise 1.0
                                                                       # post-mortem step 1: the one-layout check
    python eval_truss.py <policy> --headless --no-dr --no-yolo --n-action-steps 100 --holds 5 \
        --seeds-from heldout_v3.jsonl                                  # step 3: the 20 held-out scenes
    python eval_truss.py <policy> --headless --no-dr --no-yolo --n-action-steps 100 --seeds-from heldout_v3.jsonl \
        --scenes 10 --video ../outputs/videos/<name>                   # one .mp4 per scene (no live window needed)

Windows: the MuJoCo viewer (third person, mouse to orbit) and one per camera showing exactly what the policy gets
(truss-YOLO overlay, green target box + cut-point cross, as in the recorded episodes). Keys in a camera window:
N = give up on this scene, Q = quit. Real time (30 fps): the sim steps 1/30 s per action, the loop sleeps the rest.

Scenes: truss_scene.build at a fresh random seed per run (>= 1,000,000; blush_sim_truss_v1 used 210000-210512, the
pilot 200000-200008, blush_sim_truss_v2 7600000-7600533: a random start can land there, ~1 in 4 million per
10-scene run), same settings as generate_truss.py's recording pass (domain randomisation, 1 s settle,
truss YOLO picks the ready truss on the first frame, true box when it's wrong). The policy gets
observation.environment_state (box + cut point) if it was trained with it; the box + cross are drawn on the image
either way. The rig (cameras) and the dataset whose features are used come from the checkpoint (trained_on).

--seeds-from (step 3, 2026-11-14): the scenes are the kept seeds of a generate_truss.py attempt log instead of
seed-start + 1, + 2, ... Teacher v3 solves about a third of the scenes with a ready truss (step 0: 73 of 200) and the
dataset holds only those, so the step-3 test set is 20 seeds from 9900000 (outside every recorded range) that a clean
teacher dry run solved:
    python generate_truss.py --teacher --no-dr --no-yolo --dry --noise-share 0 --seed-start 9900000 --episodes 20 \
        --max-attempts 400 --repo-id krish5831/blush_eval_heldout_v3
(2026-11-14: 20 of 53 scenes solved, seeds 9900006 to 9900052; its kept rows are sim/heldout_v3.jsonl. Unbalanced,
as scenes come: 13 of the 20 targets hang in the first quarter of the row.) A success rate on them is "of the
scenes the teacher solves", as S.H.E.A.R's "of teacher-feasible cuts".
⚠️ heldout_v3.jsonl and heldout_v3b.jsonl are the OLD crate's scenes (truss_scene.CRATE_*, 23 x 22 cm until
2026-11-17): with the bigger crate the same seeds draw other scenes. Rerun them from a checkout of dev 5c1cf28 (the
last commit with the old crate; PYTHONPATH=<checkout>/sim/plugin, as the plugin puts the main checkout's sim/ first).
heldout_v5.jsonl (2026-11-19) is the new crate's test set: 100 scenes from 9970000 / 9975000 that clean teacher-v5
dry runs (--retries 6) solved, 100 of 125 tried (sim/README.md, "Teacher pipeline").
--holds K adds K nothing-ready scenes (truss_scene.build hold, as the dataset's stay-home episodes) from
--hold-seed-start: the policy runs HOLD_EVAL_S; success = generate_truss.judge_hold (nothing cut, no fruit off,
nothing moved) and the arm stayed within HOLD_MOVE_NORM of where it started. Reported apart, not in the success count.

Graded like generate_truss.judge, at the end of each scene: success = the target truss was cut and lies whole in
the crate, no other truss was cut, no fruit came off anywhere. Also logged: cut at all, which fruit came off, how
far the neighbours moved, time to the crate. Results: ../outputs/eval/<run>_<checkpoint>_<stamp>.jsonl.
Nothing is pushed, and nothing is recorded without --record. Run in the lerobot-mj4 env, outside the Claude sandbox
(GPU + display), with BLUSH_RIPENESS_PYTHON set as for generate_truss.py (the YOLO worker).

--record REPO_ID (with --hybrid --rejoin; the last-stage finisher's data, K7 2026-11-16): every scene from the
hand-over on goes into a new local dataset, the teacher's commands as the actions, the start frame's box + cut point
as observation.environment_state (as in blush_sim_teacher_v3), the same features as the checkpoint's dataset (checked
before anything runs). Kept only if generate_truss.judge passes over the WHOLE scene from frame 0 (so nothing the
policy did before the hand-over broke the rules either) and the teacher got the arm home; else discarded. Only scenes
the teacher cuts at u 0.5 (the cue's mark), as generate_truss. Two --handoff-mm values: a radius drawn per scene
between them; --handoff-from cue measures to the start frame's cut point (what a real arm knows) instead of the live
one. Seeds: use a range no dataset or test uses (step 2 recorded 9300000-9722070, the tests 9900000-9900999, holds
9950000+): the finisher's is 9800000-9899999.
    python eval_truss.py <policy> --headless --no-dr --no-yolo --n-action-steps 100 --hybrid --rejoin \
        --handoff-mm 20 50 --handoff-from cue --seed-start 9800000 --scenes 400 --episodes 10 \
        --record krish5831/blush_sim_teacher_v3_finisher_pilot

--trigger failing (with --hybrid --rejoin; K7 2026-11-19: "the teacher should only jump in if the robot is failing,
if it is actually on track to getting the truss then the teacher should not jump in, basically like dagger"): the
policy drives every scene and rescue.Gate decides each frame whether it is failing (harm to the plant or the rig,
no progress toward the cut point for 4 s, or well behind the teacher's own timing); only then the teacher takes over
and finishes. The summary splits the scenes: done by the policy on its own, rescued by the teacher, and how many
rescues succeeded. With --record only the rescues are recorded (HG-DAgger data). --teacher-drives is the gate's
false-alarm check: the teacher plays every scene and the gate only logs when it would have fired.
    python eval_truss.py <policy> --headless --no-dr --no-yolo --n-action-steps 100 --hybrid --rejoin \
        --trigger failing --seeds-from heldout_v5.jsonl --scenes 25

--finisher PATH (with --hybrid; K7 2026-11-17: "make the finisher policy take over at the end"): at the hand-over a
second trained policy, the last-stage finisher (trained on --record's data), takes over instead of the teacher. Same
trigger as its recordings (--handoff-mm 20 50 --handoff-from cue), the start frame's box + cut point as
observation.environment_state as there; the finisher starts with an empty action queue at the hand-over. The teacher
still plans each scene first, only so the scenes are the ones its recordings and the teacher-hybrid were measured on
(a scene it can't plan is skipped); it never moves the arm. The summary row names the finisher and the crate.
    python eval_truss.py <approach policy> --headless --no-dr --no-yolo --n-action-steps 100 --hybrid \
        --handoff-mm 20 50 --handoff-from cue --finisher <finisher pretrained_model> --seeds-from heldout_v3b.jsonl

--inference-delay D / --refine-aim K (v8 step 0, K7 2026-12-02: "try playing around with things like chunk size,
refiner, blend and inference delay"): the same policy PLAYED differently, nothing trained (plan_exec.py has the
rules). D: the next plan is asked for when D actions of the current one are left and starts at its own D-th action,
as on a real arm that keeps moving while the policy thinks; the arm holds still for the first D frames of a scene.
K: once a plan holds the close, the policy plans again every K frames and only the arm joints follow the new plans;
--refine-mode keep (the jaw keeps the scheduled close) or no-later (the close may come earlier, never later).
Without them the policy runs exactly as before (ACT's own select_action).
    python eval_truss.py <policy> --headless --no-dr --no-yolo --n-action-steps 90 --inference-delay 3 ...
    python eval_truss.py <policy> --headless --no-dr --no-yolo --n-action-steps 100 --refine-aim 10 ...
"""
import argparse
import copy
import gc
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")      # cv2's Qt windows under Wayland, via XWayland

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expert  # noqa: E402
import generate_truss as gt  # noqa: E402
from cameras import CAM_IN_MODEL, RIG_FIXED  # noqa: E402
import picture_store  # noqa: E402
import plan_exec  # noqa: E402
import v9_inputs  # noqa: E402
import rollouts  # noqa: E402  (v9 step 9: --rollouts)
import rescue  # noqa: E402
import rrt  # noqa: E402
import truss_ik  # noqa: E402
import truss_expert as tx  # noqa: E402
import truss_scene as ts  # noqa: E402
import scene  # noqa: E402
import truss_target as ttg  # noqa: E402
import truss_teacher as tt  # noqa: E402

TRAIN_DATASET = "krish5831/blush_sim_scripted_v2"   # fallback for a checkpoint without train_config.json (act-truss's)
EPISODE_S = 45.0          # scripted truss episodes run 19-31 s (run_v1.log); 45 s gives the policy slack
AFTER_CRATE_S = 3.0       # keep going this long after the truss lands, so a late knock-off still counts
NOISE_NEAR_M = 0.03       # --noise is off within this of the cut point (generate_truss.NOISE_OFF at the stalk)
# --pre-close-mm (v7 DAgger, K7 2026-11-29): the policy is closing once its gripper command falls below PRE_CLOSE_CMD
# after it was at least PRE_CLOSE_OPEN. Day 1 traces of 20k: at a command of 20 the real jaw is still ~19 of 50 open
# and the blade bites 9-17 frames later (at 15 it was already at 14); in 20k data (traces, n25 log) a stalk more
# than 6 mm short then caught ~half the trusses lost at the cut and 3-14 % of the closes that held.
PRE_CLOSE_CMD = 20.0
PRE_CLOSE_OPEN = 30.0
GONE_MM = 30.0            # --abandon-unkeepable: the stalk this far from the jaw's cut point = out of the jaw (as
#                          scripts/drop_autopsy.GONE_MM and --trigger crate)
HOLD_EVAL_S = 6.0         # --holds: the dataset's stay-home episodes last 4-6 s (generate_truss.HOLD_S)
HOLD_MOVE_NORM = 3.0      # --holds: the arm "stayed home" within this on every joint, norm units (guess, unverified)
HOLD_SEED_START = 9_950_000   # --holds: outside every recorded range (step 2 ended at 9722070)


ALL_CAMS = tuple(CAM_IN_MODEL)     # every camera a rig can hand the policy, in a fixed order (for the videos)


def cameras(path):
    """The camera features a checkpoint takes, from its config.json input_features (e.g. observation.images.base)."""
    cfg = path / "config.json"
    feats = (json.loads(cfg.read_text()).get("input_features") or {}) if cfg.exists() else {}
    return {k for k in feats if k.startswith("observation.images.")}


def trained_on(path):
    """(dataset repo id, rig) a checkpoint was trained on: the rig whose fixed cameras (cameras.RIG_FIXED) are all
    among its inputs ("trio": high + low, "base": base), else "birdseye"; the dataset from its train_config.json."""
    have = {c.split(".")[-1] for c in cameras(path)}
    rig = next((r for r in ("trio", "base") if set(RIG_FIXED[r]) <= have), "birdseye")
    cfg = path / "train_config.json"
    return (json.loads(cfg.read_text())["dataset"]["repo_id"] if cfg.exists() else TRAIN_DATASET), rig


def load_policy(path, device, ds_meta, overrides=None):
    """A checkpoint via lerobot's make_policy, as trained (the policy type is config.json's "type": ACT now).
    overrides: config fields to change for this run (the execution sweep: temporal_ensemble_coeff, n_action_steps)."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import make_policy
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = str(path)
    cfg.device = str(device)
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    policy = make_policy(cfg, ds_meta=ds_meta).eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(path),
                                         preprocessor_overrides={"device_processor": {"device": str(device)}})
    return policy, pre, post, cfg


def fix_inference(policy, unstretch=None, mc_dropout=0, first_chunk=0):
    """Post-mortem 2026-11-20 (scripts/postmortem_v5/offline_train_vs_inference.py): this ACT answers about 4 % further
    from its output layer's own offset when it RUNS (dropout off) than on average while it TRAINS (dropout on); on
    training frames that stretch is about half of the 11 mm miss at the cut. Two ways to take it out, no training:
      unstretch S   the arm joints' commands are pulled back toward that offset: offset + (command - offset) / S
                    (the gripper is left alone: its stretch near the close measured 1.01, and a weaker close would
                    be a second change)
      mc_dropout K  the answer is the mean of K answers with dropout switched on (the latent stays zero; ⚠️ random,
                    so a scene does not replay exactly)
    first_chunk N: only from the scene's N-th plan on (0 = every plan; 1 = not the plan made at the start frame,
                    whose inference answer measured un-stretched against the teacher: 0.995).
    Wraps policy.predict_action_chunk (select_action calls it once per chunk) and policy.reset (once per scene, it
    restarts the plan count); returns a label for the log."""
    from lerobot.utils.constants import OBS_IMAGES
    orig, orig_reset = policy.predict_action_chunk, policy.reset
    bias = policy.model.action_head.bias.detach()                  # the offset, in the network's normalised units
    count = [0]

    def reset():
        count[0] = 0
        orig_reset()

    def chunk(batch):
        count[0] += 1
        if count[0] <= first_chunk:
            return orig(batch)
        if mc_dropout:
            b = {k: (v.repeat(mc_dropout, *([1] * (v.dim() - 1))) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
            if policy.config.image_features:
                b[OBS_IMAGES] = [b[k] for k in policy.config.image_features]
            policy.eval()
            for m in policy.model.modules():                       # only the dropout switches: the model itself
                if isinstance(m, (torch.nn.Dropout, torch.nn.MultiheadAttention)):   # stays in inference mode
                    m.train()
            out = policy.model(b)[0].mean(0, keepdim=True)
            policy.eval()
        else:
            out = orig(batch)
        if unstretch:
            out = out.clone()
            out[..., :5] = bias[:5] + (out[..., :5] - bias[:5]) / unstretch
        return out

    policy.predict_action_chunk, policy.reset = chunk, reset
    return ", ".join(x for x in (f"stretch /{unstretch:g}" if unstretch else "",
                                 f"mean of {mc_dropout} dropout answers" if mc_dropout else "",
                                 f"from plan {first_chunk + 1} on" if first_chunk else "") if x)


def recorded_start_frames(repo_id, cams):
    """--start-frame recorded: a function seed -> {camera: the dataset's frame 0 of that seed's episode, HWC uint8}.
    ⚠️ Reads local files that are only there while a post-mortem runs: the dataset's hub snapshot with its videos
    (~/.cache/huggingface/lerobot/hub/datasets--<org>--<name>/snapshots/) and generate_truss.py's attempt logs
    (~/.cache/blush_sim/truss/<name>_p*.jsonl). Episode i of the merged dataset is the i-th kept row of those logs,
    parts in order (checked 2026-11-20: the teacher's recorded commands replay within 0.04 joint units)."""
    import glob

    import pandas as pd
    from lerobot.datasets.video_utils import decode_video_frames
    org, name = repo_id.split("/")
    hub = pathlib.Path.home() / ".cache/huggingface/lerobot/hub"
    snaps = sorted(glob.glob(str(hub / f"datasets--{org}--{name}/snapshots/*")))
    logs = sorted(glob.glob(str(pathlib.Path.home() / f".cache/blush_sim/truss/{name}_p*.jsonl")))
    if not snaps or not logs:
        sys.exit(f"⚠️ --start-frame recorded: no hub snapshot of {repo_id} or no attempt logs {name}_p*.jsonl "
                 "on this machine")
    kept = [r for f in logs for r in (json.loads(ln) for ln in open(f) if ln.strip()) if r.get("kept") is True]
    by_seed = {r["seed"]: i for i, r in enumerate(kept)}
    em = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{snaps[-1]}/meta/episodes/*/*.parquet"))])
    em = em.set_index("episode_index")

    def frames(seed):
        if seed not in by_seed:
            sys.exit(f"⚠️ --start-frame recorded: seed {seed} is not an episode of {repo_id} (training scenes only)")
        ep, out = by_seed[seed], {}
        for c in cams:
            key = f"videos/observation.images.{c}"
            path = (f"{snaps[-1]}/videos/observation.images.{c}/chunk-{int(em.loc[ep, key + '/chunk_index']):03d}/"
                    f"file-{int(em.loc[ep, key + '/file_index']):03d}.mp4")
            out[c] = decode_video_frames(path, [float(em.loc[ep, key + "/from_timestamp"])], 1e-3, backend="pyav",
                                         return_uint8=True)[0].permute(1, 2, 0).numpy()
        return out
    return frames


def clip_cmd(cmd, lim):
    """(the command with every joint inside lim = (lowest, highest) command per joint, how many joints were changed).
    lim None = off. --clip-actions: lim is the range of the commands in the policy's own training dataset
    (meta/stats.json), so the policy can never command a joint further than a demonstration did.
    Why not "a few units inside each joint's range" (post-mortem 5.9's wording): the teacher itself commands right
    up to the ends. Dataset v5's commands span pan -92.6..99.6, lift -101.7..36.9, elbow -98.8..91.0, wrist flex
    -98.5..102.6, wrist roll -99.5..99.5 (its stats.json, read 2026-11-26), so a fixed margin of 2 would have cut
    into moves the policy is trained on. The data range still stops what 5.9 is about: the start pose holds the
    elbow at 90 and the data never commands past 91.0, so a stretched answer cannot press the arm into itself."""
    if lim is None:
        return cmd, 0
    out, n = dict(cmd), 0
    for k, j in enumerate(expert.arm_map.JOINTS):
        v = float(out[f"{j}.pos"])
        c = min(max(v, float(lim[0][k])), float(lim[1][k]))
        n += c != v
        out[f"{j}.pos"] = c
    return out, n


class CleanCut:
    """The measure that decided success in v5 (post-mortem fix 6; scripts/postmortem_v5/funnel.py's rule, here
    without a trace): was the target cut by the FIRST closing of the jaw, and is its stalk still in the jaw 0.5 s
    later. Teacher 100 %, v5 as tested 17 % of runs on new scenes.
    Checked against funnel.fate on every traced run of the post-mortem: scripts/check_clean_cut.py."""
    OPEN, SHUT, HELD_MM = 20.0, 10.0, 25.0     # analyse_after_cut.py's values (HELD_MM a guess, unverified)

    def __init__(self):
        self.cmds, self.grip, self.how, self.t_cut, self.held = [], [], None, None, None

    def step(self, t, cmd_gripper, gripper, cut, stalk_mm):
        """Once per frame, after the step: t (s, rounded to 0.01 as the trace's), the gripper command sent and the
        reading after it, whether the target is cut, and stalk_mm() = rescue.truss_where(...)['stalk_to_jaw_mm']
        (only called in the half second after the cut)."""
        if self.how is None:
            self.cmds.append(cmd_gripper)
            self.grip.append(gripper)
            if cut:
                closings = sum(1 for u, v in zip(self.cmds, self.cmds[1:]) if u >= self.OPEN and v < self.OPEN)
                shut_before = self.grip[max(0, len(self.grip) - 31)] < self.SHUT
                self.how = "jaw already shut" if shut_before else "first closing" if closings <= 1 else "later closing"
                self.t_cut, self.held = t, True
        if self.how is not None and t - self.t_cut <= 0.5:
            d = stalk_mm()
            self.held = self.held and d is not None and d <= self.HELD_MM

    @property
    def clean(self):
        return self.how == "first closing" and bool(self.held)


class SceneVideo:
    """--video: one .mp4 per scene, the viewer's third-person view next to the policy's cameras, at sim speed.
    For when a live window can't keep up (K7 2026-11-15: the CPU held at 1 GHz froze the viewer)."""

    def __init__(self, path, robot):
        import av
        self.av, self.robot, self.fps = av, robot, int(round(expert.FPS))
        self.r = mujoco.Renderer(robot.m, 480, 640)           # ⚠️ bound to this scene's model: one per scene
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0.42, 0.30, 0.18)               # the viewer's start view (so101_mujoco._launch_viewer)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.75, 90, -35
        self.out, self.stream = av.open(str(path), "w"), None

    def add(self, obs, label, n=1):
        self.r.update_scene(self.robot.d, self.cam)
        imgs = [self.r.render()] + [obs[c] for c in ALL_CAMS if c in obs]
        h = min(i.shape[0] for i in imgs) // 2 * 2
        img = np.hstack([i[:h] for i in imgs])
        img = np.ascontiguousarray(img[:, :img.shape[1] // 2 * 2])
        cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if self.stream is None:
            self.stream = self.out.add_stream("libx264", rate=self.fps)
            self.stream.width, self.stream.height, self.stream.pix_fmt = img.shape[1], img.shape[0], "yuv420p"
            self.stream.options = {"preset": "ultrafast", "crf": "23"}
        for _ in range(n):
            for pkt in self.stream.encode(self.av.VideoFrame.from_ndarray(img, format="rgb24")):
                self.out.mux(pkt)

    def close(self):
        if self.stream is not None:
            for pkt in self.stream.encode():
                self.out.mux(pkt)
        self.out.close()
        self.r.close()


def show(obs, label):
    for c in [c for c in ALL_CAMS if c in obs]:   # whichever rig the policy uses
        img = cv2.cvtColor(obs[c], cv2.COLOR_RGB2BGR)
        cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(f"{c} camera (what the policy sees)", img)
    return cv2.waitKey(1) & 0xFF


def recut_leg(g, q, how):
    """--join-from-here: start path leg g at the arm's pose q (norm units, 5 joints), in place.
    "leg" = Leg.trim_to: q, then the leg's way-points AFTER its point nearest q. ⚠️ Nearest in JOINT space: that point
    can lie well back along the fingers, so the jaw first draws away from the stalk (replays 2026-12-03: 12 of 38
    rescues by 10 mm or more; the old takeover 20).
    "straight" = q, then the leg's LAST way-point only: a straight line in joint space to the leg's end, without
    going back onto the planned approach line (the same 38 scenes: 4 by 10 mm or more; the policy's own last 0.8 s
    before the hand-over shows 0 to 1). In about 11 of the 38 the arm already stood past the leg's last inner
    way-point and both modes drive the same line. ⚠️ Nothing on that line is planned around. slide_clear checks it,
    but only with --slide-unless-blocked and not for a pre-close takeover."""
    g.trim_to(q)
    if how == "straight" and len(g.W) > 2:
        g.W = np.vstack([g.W[0], g.W[-1]])
        seg = np.linalg.norm(np.diff(g.W, axis=0), axis=1)
        g.cum = np.r_[0.0, np.cumsum(seg)]
        g.L = float(g.cum[-1])


def resync_leg(T, state_norm, name, from_here=None):
    """TrussTeacher.resync onto ONE named leg (its nearest point to the arm) instead of the nearest of several: the
    pre-close takeover must slide on from where the policy stopped short (DAgger trial 2026-11-29: resync picked
    to_standoff once and backed the arm all the way out). Kept here so truss_teacher.py stays as the v7 recording runs
    it. Returns the leg's name.
    from_here (--join-from-here, 2026-12-02, default off): the leg is first re-cut to begin at the arm's own pose
    (Leg.trim_to: the arm's pose, then the leg's way-points after its nearest point), so the teacher's first command
    is one look-ahead from the arm. ⚠️ Without it the first command sits on the leg, a median 7.4 norm units from the
    arm in the v8 trial's 25 kept rescues and 7.8 in v7's 80 slide-ins (1.6 in a plain teacher episode;
    outputs/notes/2026-12-02_v8_dagger/first_frame_jump.py), and the sag integrator starts on that whole offset.
    Replayed 2026-12-03 on 38 scenes of the v8 trial, off / "leg" / "straight" (same notes, three_ways.py):
    takeovers that never reach the close 8 / 1 / 0, first command 5.5 / 0.1 / 0.1 norm units (median), the jaw's
    largest move in one frame 19 / 2 / 1 mm, the jaw drawn 10 mm or more away from the stalk before it comes in
    20 / 12 / 4. ⚠️ The 38 scenes were picked by the trial's outcome.
    The recorder's keep verdict on replays (--dry-keep, 2026-12-03, nothing stored; outputs/notes/
    2026-12-02_v8_dagger/keep_check.py), off / "leg" / "straight": 21 / 35 / 35 would be kept on the trial's 80 scenes
    (⚠️ they hold the 38 above), 21 / 30 / 32 on 74 fresh ones (the round's part p00); there, scene by scene against
    off, "straight" keeps 11 more and loses none. First recorded with: the round's second take (2026-12-03,
    krish5831/blush_sim_teacher_v8_straight_pNN, "straight").
    ⚠️ Not cured by this alone: with the pads on the truss at the hand-over the arm can end past the leg's end; the
    sag correction then builds up ALONG the path until it cancels the look-ahead, and the arm walks back to the
    leg's start and stays (TrussTeacher.sag_cross_only has the mechanism; 3 of 90 "leg"/"straight" slide-in
    takeovers on the trial's 80 scenes, 0 of 75 on the 74 fresh ones). --cross-sag is the fix for that, off by
    default. The other 6 of the 9 freezes in those 165 takeovers are an arm jammed against the truss (in 5 an arm
    part other than the pads touches it at the hand-over): it does not move at all, and nothing here cures that."""
    q = np.asarray(state_norm, float)[:5]
    k = [g.name for g in T.legs].index(name)
    g = T.legs[k]
    T.i, T.n_in_leg, T.stall, T.q_prev = k, 0, 0, None
    if from_here and g.W is not None:
        recut_leg(g, q, from_here)           # this scene's teacher only: a new one is planned per scene
        T.s = 0.0
    else:
        T.s = 0.0 if g.W is None else g.project(q, 0.0, g.L)
    T.I = np.zeros(5)
    return g.name


SLIDE_CHECK_POINTS = 8    # --slide-unless-blocked: way-points along the rest of the slide_in leg (guess, unverified;
#                           each segment is still checked in rrt.Checker's own small steps)


def slide_clear(T, state_norm, target, from_here=None):
    """--slide-unless-blocked (v8 DAgger round, K7 2026-12-02): can the teacher slide in from where the policy left the
    arm? Every pose on the way, from the arm's pose onto the slide_in leg (its nearest point, where resync_leg puts
    the teacher) and along the rest of the leg, in rrt.STEP steps, is checked with the teacher's own planning check
    (T.chk with its clearances T.kw: the rig and the plant, the neighbours' and the target's own fruit, the arm
    itself). Blocked = something NEW: what the arm already touches where it stands is allowed (it is there; the
    planner's model also flagged a pose the physics holds, "self: upper_arm / wrist_camera_mount"), and so is the
    target's own peduncle, which the jaw must reach to cut. ⚠️ Without those two the smoke test of 2026-12-02 blocked
    8 of 9 rescues (7 on the target's own peduncle). Returns (True, None) or (False, what blocked).
    from_here (--join-from-here leg / straight): the way checked is the one resync_leg will drive, the leg re-cut to
    begin at the arm's pose by recut_leg, way-point by way-point (on a copy: the teacher's own leg is left alone here).
    Its two answers on replays (2026-12-03): "free" 38 of 38 in both modes on the trial's scenes; on the 4 scenes the
    v8 round dropped as blocked, "leg" blocked 2 of 4 and "straight" 2 of 3 (the same blockers as the old check),
    and where it said "free" the truss ended in the crate (notes: "The four blocked scenes"). n = 4."""
    g = T.legs[[x.name for x in T.legs].index("slide_in")]
    q = np.asarray(state_norm, float)[:5]
    rad = lambda qn: T.fm.norm_to_rad(np.r_[np.asarray(qn, float)[:5], 0.0])[:5]   # noqa: E731
    allowed = set(T.chk.hits(rad(q), **T.kw)) | {f"{target}_peduncle"}
    if from_here and g.W is not None:
        g = copy.deepcopy(g)
        recut_leg(g, q, from_here)
        pts = [rad(w) for w in g.W]
    else:
        s0 = 0.0 if g.W is None else g.project(q, 0.0, g.L)
        pts = [rad(q)] + [rad(g.point(s)) for s in np.linspace(s0, g.L, SLIDE_CHECK_POINTS)]
    for qa, qb in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.ceil(np.abs(qb - qa).max() / rrt.STEP)) + 1)
        for u in np.linspace(0.0, 1.0, n)[1:]:
            new = set(T.chk.hits(qa + (qb - qa) * u, **T.kw)) - allowed
            if new:
                return False, "the slide: " + ", ".join(sorted(new))[:100]
    return True, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=pathlib.Path, help="a checkpoint's pretrained_model folder")
    ap.add_argument("--scenes", type=int, default=10, help="scenes to run")
    ap.add_argument("--seed-start", type=int, default=None,
                    help="first scene seed; default: a random one per run (replay a scene with its printed seed)")
    ap.add_argument("--fast", action="store_true", help="don't sleep to real time")
    ap.add_argument("--no-yolo", action="store_true", help="true box at the start frame, no YOLO overlay")
    ap.add_argument("--headless", action="store_true", help="no windows (implies --fast): just the graded results")
    # post-mortem step 1 (2026-11-11): the one-layout pipeline check and the execution sweep
    ap.add_argument("--no-dr", action="store_true", help="no domain randomisation (the teacher datasets have none)")
    ap.add_argument("--same-seed", action="store_true", help="every scene the layout of --seed-start")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="generate_truss.Noise on the executed action (norm units), on the approach only: before the "
                         "cut and while the jaw is more than NOISE_NEAR_M from the cut point; a fresh seed per scene")
    ap.add_argument("--ensemble", type=float, default=None, help="override temporal_ensemble_coeff (ACT)")
    ap.add_argument("--n-action-steps", type=int, default=None, help="override n_action_steps (ACT, no ensembling)")
    # v8 step 0 (K7 2026-12-02): the same policy played differently (plan_exec.py; off = ACT's own select_action)
    ap.add_argument("--inference-delay", type=int, default=None, metavar="D",
                    help="ask for the next plan when D actions of the current one are left; it starts at its own "
                         "D-th action (its first D were meant for frames already gone); the arm holds still for "
                         "the first D frames of a scene. Needs N + D <= chunk_size and D <= N (N = "
                         "--n-action-steps). D 3 = 100 ms at 30 fps. D 0 plays exactly as without the option")
    ap.add_argument("--refine-aim", type=int, default=None, metavar="K",
                    help="once a new plan holds the close (the jaw command falls below plan_exec.CLOSE_CMD after "
                         "the jaw was at OPEN_CMD or more, scripts/last_look.py's rule), plan again every K frames "
                         "and swap only the arm joints of the queued actions for the new plan's; stops once the "
                         "close is played (the rest of the queue then plays as it stands); arms only before the "
                         "cut (⚠️ the simulator's cut flag: a real arm needs its own signal). Not with "
                         "--inference-delay or --ensemble")
    ap.add_argument("--refine-mode", choices=("keep", "no-later"), default=None,
                    help="--refine-aim's jaw: keep = the jaw of the plan that scheduled the close (default); "
                         "no-later = before the scheduled close the more closed of that plan and the newest one, "
                         "from it on the scheduling plan's (the close may come earlier, never later)")
    # post-mortem 2026-11-20: take the inference-mode stretch out of the answers (fix_inference), no training
    ap.add_argument("--unstretch", type=float, default=None,
                    help="pull the arm joints' commands toward the output layer's offset by this factor (1.04 "
                         "measured on act_teacher_v5 at 100k)")
    ap.add_argument("--mc-dropout", type=int, default=0,
                    help="answer with the mean of this many dropout-on answers instead of one dropout-off answer")
    ap.add_argument("--fix-from", type=int, default=0,
                    help="--unstretch / --mc-dropout only from this plan of the scene on (0-based; 1 = leave the plan "
                         "made at the start frame as it is)")
    # post-mortem 2026-11-20 (scripts/postmortem_v5: first_frame_check, claw_frame_leak, replay_raw_vs_recorded):
    # the policy was trained on frames decoded from the dataset's video, and a recorded frame carries a trace of the
    # frame AFTER it (the encoder codes a key frame together with the frame that follows; a 2-frame clip of raw frames
    # reproduces the recorded frame exactly, a 1-frame clip does not). A test gives the raw render. At the start pose
    # the claw camera sees the same wall in every scene, so that trace is all that differs between episodes there, and
    # the plan made at the start frame follows it (about 110 mm after 1 s). These options change the pictures the
    # policy PLANS from (ACT only looks at the observation when it makes a new plan); nothing else changes.
    ap.add_argument("--start-frame", choices=("live", "recorded"), default="live",
                    help="the pictures for the plan made at the start frame: live = the raw render (every test before "
                         "2026-11-20), recorded = the training dataset's own frame 0 of that scene (a diagnostic for "
                         "TRAINING scenes: needs the dataset's videos in the hub cache and its attempt logs)")
    ap.add_argument("--start-claw", type=pathlib.Path, default=None,
                    help="a picture file that replaces the claw camera's picture for the plan made at the start frame "
                         "(at the start pose the claw camera sees the same wall in every scene)")
    ap.add_argument("--start-guard", action="store_true",
                    help="post-mortem 5.9: a check OUTSIDE the policy that never starts it when nothing is ripe. In a "
                         "--holds scene whose cue has no target box (what the policy itself is given) the policy is "
                         "not run and the arm keeps its start pose; those scenes are counted as 'guard fired', not "
                         "as the policy's holds. Off by default so that a re-run of an old checkpoint still "
                         "compares with the earlier tables; the test scripts (scripts/colab_tests.sh, "
                         "test_all_checkpoints.sh, train_and_test.sh) pass it and --clip-actions since 2026-11-27 "
                         "(K7: the standard for policy tests; GUARDS=\"\" there switches both off).")
    ap.add_argument("--clip-actions", action="store_true",
                    help="post-mortem 5.9: clip every command of the policy, per joint, to the range of the commands "
                         "in its own training dataset (see clip_cmd). Off by default, for the same reason.")
    ap.add_argument("--raw-pictures", action="store_true",
                    help="a diagnostic: feed raw renders even when the training dataset was recorded with "
                         "picture_store.py (its meta/picture_gate.jsonl exists). Without this, every picture the "
                         "policy plans from then goes through picture_store.through_encoder, the dataset's own "
                         "encoding: that is the standing test condition, not a patch.")
    ap.add_argument("--codec-still", type=int, default=0, metavar="N",
                    help="every live picture the policy plans from first goes through the dataset's video encoder, "
                         "as a clip of N copies of itself (0 = off)")
    # post-mortem step 3 (2026-11-14): a fixed held-out set the teacher solves, and stay-home scenes
    ap.add_argument("--seeds-from", type=pathlib.Path, default=None,
                    help="a generate_truss.py attempt log (.jsonl): run its kept, non-hold seeds, at most --scenes")
    ap.add_argument("--video", type=pathlib.Path, default=None,
                    help="save every scene as <dir>/scene_NN_seed_<seed>.mp4 (third person + the policy's cameras); "
                         "works with --headless, plays at sim speed however slow the rollout ran")
    ap.add_argument("--hybrid", action="store_true",
                    help="the policy brings the jaw near the stalk, then the scripted teacher (truss_teacher) "
                         "finishes: "
                         "slide in, cut and hold, carry, release, home. The bar for any learned last stage "
                         "(S.H.E.A.R's eval_onecut --hybrid, 2026-11-16)")
    ap.add_argument("--handoff-mm", type=float, nargs="+", default=[50.0],
                    help="--hybrid: hand over when the jaw point is this close to where the cut point hangs now "
                         "(the teacher's slide is 45 mm long); two values: a radius per scene drawn between them")
    ap.add_argument("--trigger", choices=("distance", "failing", "cut", "crate"), default="distance",
                    help="--hybrid: when the teacher takes over: at --handoff-mm from the cut point (every scene), or "
                         "only once the policy is failing (rescue.Gate; DAgger-style, K7 2026-11-19), so a scene the "
                         "policy does on its own is never touched. Diagnostics (Day 2, 2026-11-29; teacher in the "
                         "loop, so never a policy score): cut = the moment the target is cut (the teacher carries "
                         "and releases: grip vs everything after it); crate = once the cut truss, still in the jaw, "
                         "is over the crate (the teacher lowers and releases: the release spot vs the carry)")
    ap.add_argument("--img-scale", type=float, default=None,
                    help="downsampling (K7 2026-11-30: 'lets test the downsampling ... on the laptop first'): every "
                         "picture the policy plans from, after the dataset's encoding, is shrunk by this factor (cv2 "
                         "INTER_AREA) and encoded again at that size with the same STORE settings, which is what a "
                         "downsampled dataset stores (scripts/downsample_dataset.py does the same to recorded "
                         "videos). A policy trained at full size gets it scaled back up (INTER_LINEAR): how much it "
                         "uses detail finer than that; a policy trained small gets the small picture itself")
    ap.add_argument("--pre-close-mm", type=float, default=None,
                    help="--trigger failing (v7 DAgger, K7 2026-11-29: 'first the policy fails ... then the teacher "
                         "steps in'): also take over when the policy starts to close (PRE_CLOSE_CMD) with the stalk "
                         "more than this many mm short in the jaw (off_grip z), before the truss is lost at the cut: "
                         "the teacher's nearest leg (resync), jaw open; with --teacher-lineup it lines up, then closes")
    ap.add_argument("--slide-on-mm", type=float, default=None,
                    help="--trigger failing, before the cut: when the gate fires with the stalk within this many mm "
                         "of the jaw's cut point and the arm clear (no contact with the target, free in the planning "
                         "copy), the teacher slides on from there (jaw open, lines up, closes) instead of "
                         "TrussTeacher.rejoin's back-out to the standoff. DAgger trial 2026-11-29: half the stuck "
                         "hand-overs were an open jaw hovering 2-3 cm short, a normal approach picture whose label "
                         "elsewhere is 'go in'")
    # v8 DAgger round (K7 2026-12-02: "record the dagger round"; report "Where v7 fails and the v8 plan", item 2)
    ap.add_argument("--wait-mm", type=float, default=None,
                    help="--trigger failing: also take over when the jaw's cut point stays within this many mm of the "
                         "cut point for --wait-s seconds without a close started (rescue.Gate's 'waited' rule)")
    ap.add_argument("--wait-s", type=float, default=2.0,
                    help="--wait-mm's time (guess 2.0, to be checked with --teacher-drives: rescue rows log the "
                         "longest wait as wait_near_max_s)")
    ap.add_argument("--slide-unless-blocked", action="store_true",
                    help="with --slide-on-mm: within that many mm of the stalk (before the cut) the teacher ALWAYS "
                         "slides in when slide_clear() finds the way free (contact with the target is allowed); when "
                         "it is blocked the scene is abandoned (not recorded) instead of the back-off rejoin, so no "
                         "rescue begins by backing off near the stalk (v7's round: 211 of 300 did)")
    ap.add_argument("--join-from-here", nargs="?", const="leg", default=None, choices=("leg", "straight"),
                    help="with --slide-on-mm: a slide takeover starts at the arm's own pose (the slide_in leg is "
                         "re-cut to begin where the arm stands, resync_leg from_here) instead of jumping onto the "
                         "leg's nearest point. Off = v7's round, the v8 trial and the v8 round's first take. "
                         "Replays 2026-12-03, off / leg / straight: on 38 picked scenes frozen slides 8 / 1 / 0, first "
                         "command 5.5 / 0.1 / 0.1, the jaw drawn 10 mm+ away first 20 / 12 / 4; on 74 fresh scenes "
                         "21 / 30 / 32 would be kept (resync_leg). 'leg' (the default with the flag): onto the leg's "
                         "way-points after its nearest point; 'straight': a straight joint-space line to the leg's "
                         "end (recut_leg), the v8 round's second take")
    ap.add_argument("--cross-sag", action="store_true",
                    help="--hybrid: the teacher's sag correction counts only the error sideways to its path "
                         "(TrussTeacher.sag_cross_only, where the reason and the numbers are). Off = as every "
                         "recording so far. Meant for takeovers with --join-from-here: there the correction's part "
                         "along the path could cancel the look-ahead and walk the arm back to the leg's start "
                         "(3 of 90 replayed slide-in takeovers, 2026-12-03). ⚠️ With --teacher-drives it holds for "
                         "the whole teacher episode")
    ap.add_argument("--record-like", default=None, metavar="REPO_ID",
                    help="--record: check and store the recording like this local dataset (its features and picture "
                         "storage) instead of the checkpoint's own: a policy trained on a shrunk dataset (v7_s5, "
                         "320x240) records full size like dataset v6 (krish5831/blush_sim_teacher_v6, 640x480); shrink "
                         "the parts afterwards with scripts/downsample_dataset.py")
    ap.add_argument("--teacher-lineup", action="store_true",
                    help="the teacher closes only once the stalk is lined up in the jaw (truss_teacher.V7_ALIGN), as "
                         "dataset v7's teacher does")
    ap.add_argument("--abandon-unkeepable", action="store_true",
                    help="--record: end the scene, no rescue, when the gate fires on harm before the cut (the judge "
                         "rejects a neighbour moved 15 mm anyway), with a fruit already off, or after the cut with the "
                         "stalk out of the jaw")
    ap.add_argument("--dry-keep", action="store_true",
                    help="a replay with the recorder's verdict: without --record, a scene with a hand-over runs on "
                         "to the teacher's end as a recording does (not just until the truss is in the crate) and "
                         "generate_truss.judge's keep verdict is logged per scene (would_keep, would_keep_why). "
                         "Nothing is stored. For comparing takeovers without recording (2026-12-03)")
    ap.add_argument("--teacher-drives", action="store_true",
                    help="--trigger failing's false-alarm check: the teacher plays every scene from the start and the "
                         "gate only logs when it would have fired (it must not, on the teacher)")
    ap.add_argument("--handoff-from", choices=("live", "cue"), default="live",
                    help="--hybrid: measure the hand-over distance to where the cut point hangs now (live, "
                         "privileged) or to where it hung at the start frame (cue: what a real arm knows)")
    ap.add_argument("--record", default=None, metavar="REPO_ID",
                    help="--hybrid --rejoin: record each scene from the hand-over on into this new local dataset "
                         "(the finisher's data); kept only if judged clean, see the top of the file")
    ap.add_argument("--episodes", type=int, default=None, help="--record: stop once this many are kept")
    ap.add_argument("--rejoin", action="store_true",
                    help="--hybrid: at the hand-over TrussTeacher.rejoin (back out if needed, back to its standoff, "
                         "its "
                         "start-frame cut), else its nearest leg (resync)")
    ap.add_argument("--replan", action="store_true",
                    help="--hybrid: at the hand-over the teacher plans afresh from where the arm and the truss are NOW "
                         "(its start-frame plan aims where the stalk hung before the policy moved things), else it "
                         "re-enters its start-frame plan (resync)")
    ap.add_argument("--finisher", type=pathlib.Path, default=None,
                    help="--hybrid: at the hand-over this policy (a checkpoint's pretrained_model folder, the "
                         "last-stage finisher) takes over instead of the teacher")
    # ⚠️ --n-action-steps / --ensemble set BOTH policies; these two set the finisher's alone, so the approach (and so
    # the hand-over states) stays the same between finisher variants. 100 steps = 3.3 s played blind from the
    # hand-over: the first finisher test (2026-11-17, 32 validation scenes) never cut in 17-22 of them.
    ap.add_argument("--finisher-n-action-steps", type=int, default=None,
                    help="--finisher: play this many actions of each chunk (default: as the approach policy)")
    ap.add_argument("--finisher-ensemble", type=float, default=None,
                    help="--finisher: temporal ensembling with this coefficient, a new chunk every frame")
    ap.add_argument("--log-dir", type=pathlib.Path, default=None,
                    help="where the result .jsonl goes (default ../outputs/eval; diagnostics belong elsewhere, "
                         "scripts/checkpoint_table.py reads every log in ../outputs/eval)")
    ap.add_argument("--first-plan-steps", type=int, default=None, metavar="K",
                    help="diagnostic (v9 stage A, 2026-12-08): a scene's FIRST plan plays only K of its actions, then "
                         "the policy plans again every n_action_steps as usual, so every later plan boundary falls "
                         "n_action_steps - K frames earlier along the approach. 0 = a draw per scene from 10, 20, ... "
                         "90 (seeded by the scene's seed; the row's first_plan_steps). Does success depend on where "
                         "the plan boundaries fall? Only with ACT's own select_action (no plan_exec, no ensembling)")
    ap.add_argument("--cue-shift", type=float, nargs=2, default=None, metavar=("DU", "DV"),
                    help="diagnostic: move the target cue this many base-camera pixels (what the policy is told, "
                         "not the truss): does the arm follow the cue?")
    ap.add_argument("--cue-shift-what", choices=("both", "numbers", "overlay"), default="both",
                    help="--cue-shift moves the numbers (observation.environment_state), the drawn box + cross, "
                         "or both")
    ap.add_argument("--img-shift", nargs=3, action="append", default=[], metavar=("CAM", "DX", "DY"),
                    help="diagnostic: the policy sees this camera's frame moved DX, DY pixels (black where empty); "
                         "repeatable. Does the arm follow what it sees?")
    ap.add_argument("--trace", type=pathlib.Path, default=None,
                    help="one jsonl row per frame: the gripper's command and position, and where the "
                         "target truss is (rescue.truss_where). For finding when and why a carried truss drops")
    ap.add_argument("--holds", type=int, default=0, help="also this many nothing-ready scenes (the arm must stay home)")
    ap.add_argument("--world", choices=tuple(ts.WORLDS), default=None,
                    help="the world of the policy's dataset (truss_scene.WORLDS: the crate, and with it every seed's "
                         "plants). ⚠️ A policy trained on dataset v5, or on v6 = v5's 800 + 600 more (K7 "
                         "2026-11-26), is tested with --world crate23. Default: the code's own, crate30, which "
                         "matches no dataset yet (the default crate grew to 30 x 28 on 2026-11-24).")
    ap.add_argument("--layout-rig", choices=tuple(RIG_FIXED), default=None,
                    help="decide every scene with THIS rig's camera brackets standing in it, show the policy's own "
                         "(SO101MujocoConfig.layout_rig). For seeds recorded with another rig: dataset v5's 800 "
                         "training scenes were decided with rig base, so a trio policy's test on them needs "
                         "--layout-rig base, or a seed can ripen another truss than the recorded one.")
    ap.add_argument("--hold-seed-start", type=int, default=HOLD_SEED_START)
    ap.add_argument("--jaw", choices=scene.JAWS, default="v5",
                    help="the arm's cut-and-hold jaw (scene.JAWS): v5 = the fin-ray-ladder jaw of every dataset and "
                         "policy so far; v6 = the rigid jaw with clamp pads along a 36 mm zone (K7 2026-11-24, not "
                         "printed). ⚠️ A policy trained on v5 data has never seen v6 in its claw camera and aims for "
                         "v5's blade, so a v6 score mixes the jaw's hold with that (K7 2026-11-29: try the 20k policy "
                         "with it). ⚠️ The builder picks the ripe truss with the jaw in the model "
                         "(whatif/jaw_scene_check.py says per seed whether v6 changes the scene): add --layout-jaw v5")
    ap.add_argument("--layout-jaw", choices=scene.JAWS, default=None,
                    help="decide every scene with THIS jaw in the model, run it with --jaw (SO101MujocoConfig."
                         "layout_jaw), so a v5 test list keeps its scenes on another jaw")
    # v9 step 9 (K7 2026-12-14: "start step 9"; outputs/notes/2026-12-14_v9_step9/README.md): the policy's own runs as
    # training data, and the test-time outcome mark of a checkpoint trained with V9 token outcome=D
    ap.add_argument("--rollouts", default=None, metavar="REPO_ID",
                    help="record EVERY scene as the policy plays it (success or failure) into this new local dataset, "
                         "each episode with its outcome row (sim/rollouts.py); the test itself runs as without it")
    ap.add_argument("--rollouts-like", default=None, metavar="REPO_ID",
                    help="--rollouts: store like this local dataset (features + picture storage) instead of the "
                         "checkpoint's own: a policy trained at 320x240 records full size like "
                         "krish5831/blush_sim_teacher_v9_reset_p00, shrunk afterwards with scripts/downsample_dataset.py")
    ap.add_argument("--rollouts-window", type=float, nargs=2, default=None, metavar=("BEFORE_S", "AFTER_S"),
                    help="--rollouts: store only this many seconds before and after the first close of the jaw (no "
                         "close: the closest approach to the stalk); default the whole scene")
    ap.add_argument("--outcome-label", choices=tuple(v9_inputs.OUTCOME_VALUES), default=None,
                    help="a checkpoint trained with the outcome mark (V9 token outcome=D): the mark this test gives it "
                         f"(default {v9_inputs.TEST_LABEL!r}; 'bad' / 'none' are the sanity runs)")
    a = ap.parse_args()
    if a.world:
        ts.set_world(a.world)
    if a.record and not (a.hybrid and a.rejoin):
        sys.exit("--record needs --hybrid --rejoin (it records the teacher's finish)")
    if a.trigger == "failing" and not (a.hybrid and a.rejoin) or a.teacher_drives and a.trigger != "failing":
        sys.exit("--trigger failing needs --hybrid --rejoin; --teacher-drives needs --trigger failing")
    if a.join_from_here and a.slide_on_mm is None:
        sys.exit("--join-from-here belongs to --slide-on-mm (the slide takeover)")
    if a.cross_sag and not a.hybrid:
        sys.exit("--cross-sag changes the teacher that takes over: it needs --hybrid")
    if a.dry_keep and (a.record or not (a.hybrid and a.rejoin)):
        sys.exit("--dry-keep is the recorder's verdict WITHOUT a recording: --hybrid --rejoin, no --record")
    if a.pre_close_mm is not None and a.trigger != "failing":
        sys.exit("--pre-close-mm belongs to --trigger failing (--hybrid --rejoin)")
    if (a.wait_mm is not None or a.slide_unless_blocked) and a.trigger != "failing":
        sys.exit("--wait-mm / --slide-unless-blocked belong to --trigger failing (--hybrid --rejoin)")
    if a.slide_unless_blocked and a.slide_on_mm is None:
        sys.exit("--slide-unless-blocked needs --slide-on-mm (how near the stalk it slides in)")
    if a.record_like is not None and not a.record:
        sys.exit("--record-like belongs to --record")
    if a.rollouts is None and (a.rollouts_like is not None or a.rollouts_window is not None):
        sys.exit("--rollouts-like / --rollouts-window belong to --rollouts")
    if a.rollouts is not None:
        # the stored runs must be the policy's own, as it is tested: no teacher, no injected noise, no picture
        # diagnostics (the policy would see something other than what is stored)
        bad = [n for n, on in (("--hybrid", a.hybrid), ("--record", a.record is not None), ("--dry-keep", a.dry_keep),
                               ("--finisher", a.finisher is not None), ("--noise", a.noise > 0),
                               ("--img-shift", bool(a.img_shift)), ("--cue-shift", a.cue_shift is not None),
                               ("--start-frame recorded", a.start_frame == "recorded"),
                               ("--start-claw", a.start_claw is not None), ("--codec-still", bool(a.codec_still)))
               if on]
        if bad:
            sys.exit(f"--rollouts stores the policy's own runs as it is tested: not with {bad}")
        if a.rollouts_window is not None and min(a.rollouts_window) < 0:
            sys.exit("--rollouts-window: two lengths in seconds, 0 or more")
    if a.teacher_lineup:
        tt.V7_ALIGN = True
    if a.trigger in ("cut", "crate") and not a.hybrid:
        sys.exit("--trigger cut / crate hand over to the teacher: they need --hybrid")
    if a.finisher is not None and a.trigger == "failing":
        sys.exit("--trigger failing hands over to the teacher, not to --finisher")
    if len(a.handoff_mm) not in (1, 2):
        sys.exit("--handoff-mm takes one radius or two (a range)")
    if a.finisher is not None and (not a.hybrid or a.rejoin or a.replan or a.record):
        sys.exit("--finisher needs --hybrid and takes the teacher's place: no --rejoin, --replan or --record")
    if a.refine_mode is not None and a.refine_aim is None:
        sys.exit("--refine-mode belongs to --refine-aim")
    if (a.inference_delay is not None or a.refine_aim is not None) and a.ensemble is not None:
        sys.exit("--inference-delay / --refine-aim play ACT's chunks; --ensemble plans every frame instead")
    if a.refine_aim is not None and a.inference_delay:
        sys.exit("--refine-aim with --inference-delay is not defined (plan_exec.py)")
    if a.first_plan_steps is not None and (a.inference_delay is not None or a.refine_aim is not None
                                           or a.ensemble is not None or a.hybrid or a.finisher is not None):
        sys.exit("--first-plan-steps cuts ACT's own queue: not with --inference-delay / --refine-aim / --ensemble / "
                 "--hybrid / --finisher")
    seeds = None
    if a.seeds_from is not None:
        rows = [json.loads(ln) for ln in a.seeds_from.expanduser().read_text().splitlines() if ln.strip()]
        seeds = [r["seed"] for r in rows if r.get("kept") is True and not r.get("hold")]
        a.seed_start = seeds[0]
    a.fast = a.fast or a.headless
    policy_path = a.policy.resolve()
    if a.seed_start is None:
        a.seed_start = int(np.random.default_rng().integers(1_000_000, 2**31 - 100_000))
    print(f"seeds from {a.seed_start} (replay one: --seed-start <its seed> --scenes 1)", flush=True)

    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.policies.utils import make_robot_action, prepare_observation_for_inference
    from lerobot.processor import make_default_processors
    from lerobot.utils.constants import HF_LEROBOT_HOME, OBS_ENV_STATE, OBS_STR
    from lerobot.utils.feature_utils import build_dataset_frame
    from lerobot.utils.import_utils import register_third_party_plugins
    register_third_party_plugins()
    from lerobot_robot_so101_mujoco import SO101Mujoco, SO101MujocoConfig

    train_ds, rig = trained_on(policy_path)
    meta = LeRobotDatasetMetadata(train_ds, root=HF_LEROBOT_HOME / train_ds)
    features = meta.features
    obs_feats = {k: v for k, v in features.items() if k != OBS_ENV_STATE}
    tap, _, rop = make_default_processors()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    over = {}
    if a.ensemble is not None:
        over.update(temporal_ensemble_coeff=a.ensemble if a.ensemble > 0 else None,
                    n_action_steps=1 if a.ensemble > 0 else (a.n_action_steps or 100))
    elif a.n_action_steps is not None:
        over.update(temporal_ensemble_coeff=None, n_action_steps=a.n_action_steps)
    policy, pre, post, pcfg = load_policy(policy_path, device, meta, over)
    # v9 (2026-12-09): a checkpoint trained through sim/scripts/train_v9.py carries a marker (blush_v9.json) that
    # changes what the test gives the policy (a centre crop) and how its actions are played (offsets from the
    # planning frame's joint reading). None = a checkpoint from before v9: nothing below changes for it.
    # ⚠️ for_test exits when the checkpoint's own files say "v9 run" and the marker is missing or disagrees.
    v9 = v9_inputs.for_test(policy_path, getattr(pcfg, "input_features", {}), features, meta.stats["action"])
    if v9 is not None and v9["settings"].get("outcome"):   # step 9: the mark this test gives (select_action appends it)
        v9[v9_inputs.TEST_KEY] = a.outcome_label or v9_inputs.TEST_LABEL
    v9_memo = {}                          # the joint reading of the frame the current plan was made from
    print(v9_inputs.describe(v9), flush=True)
    if v9 is not None and v9["settings"]["offsets"]:
        # offsets are played by ACT's own queue only: one plan, then its actions in order, each plus the plan's reading
        bad = [n for n, on in (("--ensemble", bool(a.ensemble)), ("--inference-delay", a.inference_delay is not None),
                               ("--refine-aim", a.refine_aim is not None), ("--finisher", a.finisher is not None),
                               ("--first-plan-steps", a.first_plan_steps is not None), ("--hybrid", a.hybrid),
                               ("--unstretch", bool(a.unstretch)), ("--mc-dropout", bool(a.mc_dropout))) if on]
        if bad or getattr(pcfg, "temporal_ensemble_coeff", None) is not None:
            sys.exit(f"⚠️ this checkpoint plays offsets (its v9 marker): not built with {bad or 'temporal ensembling'}")
    if v9 is not None and v9["settings"].get("outcome"):
        # ⚠️ plan_exec plays the chunks through its own call (act_of's ex_ branch), which would drop the mark
        bad = [n for n, on in (("--inference-delay", a.inference_delay is not None),
                               ("--refine-aim", a.refine_aim is not None)) if on]
        if bad:
            sys.exit(f"⚠️ this checkpoint takes the outcome mark (its v9 marker): not built with {bad}")
    elif a.outcome_label is not None:
        sys.exit("⚠️ --outcome-label: this checkpoint was not trained with the outcome mark (no outcome in its v9 "
                 "marker): the flag would change nothing")
    infer = fix_inference(policy, a.unstretch, a.mc_dropout, a.fix_from) if (a.unstretch or a.mc_dropout) else None
    ex, ex_label = None, None             # --inference-delay / --refine-aim: plan_exec.Executor plays the chunks
    if a.inference_delay is not None or a.refine_aim is not None:
        if features["action"]["names"][plan_exec.JAW] != "gripper.pos":
            sys.exit(f"⚠️ the action's channel {plan_exec.JAW} is {features['action']['names'][plan_exec.JAW]}, "
                     "not gripper.pos: plan_exec.py's channel layout does not fit this dataset")
        # the jaw's robot command of a normalised value: the postprocessor's un-normalisation is affine per channel
        # (MEAN_STD), so read it off two points rather than assume the formula
        with torch.inference_mode():
            dim = int(features["action"]["shape"][0])
            j0 = float(post(torch.zeros(1, dim, device=device))[0, plan_exec.JAW])
            j1 = float(post(torch.ones(1, dim, device=device))[0, plan_exec.JAW])
        if j1 <= j0:
            sys.exit("⚠️ the jaw's un-normalisation is not increasing: plan_exec's 'more closed' would flip")
        if getattr(pcfg, "temporal_ensemble_coeff", None) is not None:
            sys.exit("⚠️ this checkpoint ensembles (temporal_ensemble_coeff): plan_exec plays chunks; pass "
                     "--n-action-steps to switch ensembling off")
        try:
            ex = plan_exec.Executor(lambda b: policy.predict_action_chunk(b), int(pcfg.n_action_steps),
                                    int(pcfg.chunk_size), a.inference_delay or 0, a.refine_aim,
                                    a.refine_mode or "keep", lambda x, j0=j0, s=j1 - j0: j0 + s * x)
        except ValueError as e:
            sys.exit(f"⚠️ {e}")
        ex_label = ", ".join(x for x in (
            f"inference delay {a.inference_delay} frames" if a.inference_delay is not None else "",
            f"aim refined every {a.refine_aim} frames near the close ({a.refine_mode or 'keep'})"
            if a.refine_aim is not None else "") if x)
        print(f"plays {pcfg.n_action_steps} of {pcfg.chunk_size} planned actions per plan; {ex_label}; jaw command "
              f"= {j0:.3f} + {j1 - j0:.3f} x the normalised value", flush=True)
    pics_label = ", ".join(x for x in (
        "first plan from the recorded frame" if a.start_frame == "recorded" else "",
        f"first plan with claw picture {a.start_claw.stem}" if a.start_claw is not None else "",
        f"planning pictures through the video encoder (x{a.codec_still})" if a.codec_still else "") if x)
    # a dataset recorded with picture_store.py: live pictures take the same path as its stored frames (fix 1)
    # ⚠️ stored_with_gate raises for an H.264 dataset whose gate file is missing: never a silent fall back to raw
    gated = picture_store.stored_with_gate(meta.root, meta.features)
    store_cfg = picture_store.encoder_of(meta.features) if gated else None    # the DATASET's setting, not STORE
    store_same = gated and not a.raw_pictures
    print("pictures: " + (f"every planning picture goes through the dataset's own encoding ({store_cfg.vcodec}, "
                          f"g {store_cfg.g}, {store_cfg.extra_options})" if store_same else "raw renders"
                          + (" (--raw-pictures)" if a.raw_pictures else
                             " (the dataset has no picture gate file: stored before picture_store.py)")), flush=True)
    clip_lim = None
    if a.clip_actions:
        clip_lim = (np.asarray(meta.stats["action"]["min"], float), np.asarray(meta.stats["action"]["max"], float))
        print(f"commands clipped to the training data's range: {np.round(clip_lim[0], 1).tolist()} .. "
              f"{np.round(clip_lim[1], 1).tolist()}", flush=True)
    # one label: the tables give each its own row
    infer = ", ".join(x for x in (infer, pics_label, ex_label) if x) or None
    if infer:
        print(f"⚠️ inference changed: {infer}", flush=True)
    wants_env = OBS_ENV_STATE in getattr(pcfg, "input_features", {})
    ens = getattr(pcfg, "temporal_ensemble_coeff", None)   # ACT: None = plays n_action_steps per chunk instead
    print(f"policy {policy_path} ({pcfg.type}) on {device}; task {gt.TASK!r}; box + cut point as numbers: {wants_env}; "
          f"temporal ensembling {ens}; rig {rig} (trained on {train_ds})", flush=True)
    finisher = fin_path = None
    if a.finisher is not None:
        fin_path = a.finisher.resolve()
        fin_ds, fin_rig = trained_on(fin_path)
        fmeta = LeRobotDatasetMetadata(fin_ds, root=HF_LEROBOT_HOME / fin_ds)
        same = lambda k: (k in fmeta.features and (features[k]["dtype"], list(features[k]["shape"]))   # noqa: E731
                          == (fmeta.features[k]["dtype"], list(fmeta.features[k]["shape"])))
        bad = [k for k in features if k.startswith(("observation.", "action")) and not same(k)]
        if fin_rig != rig or bad:
            sys.exit(f"⚠️ --finisher: trained on {fin_ds} (rig {fin_rig}); features {bad} differ from {train_ds}'s")
        fover = dict(over)
        if a.finisher_ensemble is not None:
            fover.update(temporal_ensemble_coeff=a.finisher_ensemble if a.finisher_ensemble > 0 else None,
                         n_action_steps=1 if a.finisher_ensemble > 0 else (a.finisher_n_action_steps or 100))
        elif a.finisher_n_action_steps is not None:
            fover.update(temporal_ensemble_coeff=None, n_action_steps=a.finisher_n_action_steps)
        finisher, fpre, fpost, fcfg = load_policy(fin_path, device, fmeta, fover)
        if v9_inputs.for_test(fin_path, getattr(fcfg, "input_features", {}), fmeta.features,
                              fmeta.stats["action"]) is not None:
            sys.exit("⚠️ --finisher: a v9 checkpoint as the finisher is not built (its marker would be ignored)")
        fin_env = OBS_ENV_STATE in getattr(fcfg, "input_features", {})
        print(f"finisher {fin_path} ({fcfg.type}, trained on {fin_ds}) takes over at the hand-over; box + cut point as "
              f"numbers: {fin_env}; n_action_steps {getattr(fcfg, 'n_action_steps', None)}, temporal ensembling "
              f"{getattr(fcfg, 'temporal_ensemble_coeff', None)}", flush=True)

    first_plan = {"k": None}              # --first-plan-steps: actions the scene's first plan still has to be cut to

    def act_of(pol, pre_, post_, wants, obs, env, ex_=None, cut=False):
        """One action of a trained policy (the approach policy, or the finisher) for this observation. ex_: the
        approach policy's plan_exec.Executor (--inference-delay / --refine-aim) plays the chunks instead of ACT's own
        select_action; cut: the target is cut (the refiner arms only before the cut)."""
        frame = build_dataset_frame(obs_feats, rop(obs), prefix=OBS_STR)
        if wants:
            frame[OBS_ENV_STATE] = env
        with torch.inference_mode():
            x = prepare_observation_for_inference(frame, device, gt.TASK, robot.name)
            v9_ = v9 if pol is policy else None      # the finisher is never a v9 checkpoint (refused above)
            if ex_ is None:
                # = post_(pol.select_action(pre_(x))); for a v9 checkpoint also its centre crop before, and the
                # planning frame's joint reading added back after (v9_inputs.py). No marker: nothing else.
                act = v9_inputs.select_action(pol, pre_, post_, x, v9_, v9_memo)
                if first_plan["k"] is not None and pol is policy:
                    # --first-plan-steps: select_action has just planned (the queue was empty at the scene's start)
                    # and taken action 1; keep K - 1 more, drop the plan's later actions (deque.pop = newest end)
                    q = pol._action_queue
                    while len(q) > first_plan["k"] - 1:
                        q.pop()
                    first_plan["k"] = None
                return make_robot_action(act, features)
            act = ex_.select_action(pre_(v9_inputs.centre(x, v9_)), cut=cut)
            if act is not None:
                return make_robot_action(post_(act), features)
        # --inference-delay, a scene's first D frames: no plan has arrived yet, so the arm keeps the goals it holds
        # (as the start guard's "not started" in the holds below)
        return dict(zip((f"{j}.pos" for j in expert.arm_map.JOINTS),
                        (float(v) for v in robot.fm.rad_to_norm(robot.d.ctrl[robot.uidx])), strict=True))

    def shifted(obs):
        """--img-shift: the observation with those cameras' frames moved (black where empty), else obs itself."""
        if not a.img_shift:
            return obs
        o = dict(obs)
        for cam, dx, dy in a.img_shift:
            dx, dy = int(dx), int(dy)
            img = np.zeros_like(o[cam])
            h, w = img.shape[:2]
            xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
            ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
            img[yd, xd] = o[cam][ys, xs]
            o[cam] = img
        return o

    # ⚠️ not cameras(policy_path): main() imports a module named cameras further down, which shadows that helper here
    plan_cams = sorted(k.split(".")[-1] for k in getattr(pcfg, "input_features", {})
                       if k.startswith("observation.images."))
    rec0 = recorded_start_frames(train_ds, plan_cams) if a.start_frame == "recorded" else None
    claw0 = None
    if a.start_claw is not None:
        claw0 = cv2.imread(str(a.start_claw))
        if claw0 is None:
            sys.exit(f"⚠️ --start-claw: cannot read {a.start_claw}")
        claw0 = cv2.cvtColor(claw0, cv2.COLOR_BGR2RGB)

    def through_codec(img, n):
        """A picture after the dataset's video encoding and decoding, as a clip of n copies of itself (first frame)."""
        import tempfile

        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.video_utils import decode_video_frames, encode_video_frames
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            d = pathlib.Path(td) / "imgs"
            d.mkdir()
            for i in range(n):
                cv2.imwrite(str(d / f"frame-{i:06d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            v = pathlib.Path(td) / "clip.mp4"
            # the encoder settings generate_truss.py records with (RGBEncoderConfig(vcodec="libsvtav1"))
            encode_video_frames(d, v, expert.FPS, video_encoder=RGBEncoderConfig(vcodec="libsvtav1"), overwrite=True,
                                log_level=None)
            dec = decode_video_frames(str(v), [0.0], 1e-3, backend="pyav", return_uint8=True)
            return dec[0].permute(1, 2, 0).numpy()

    def plan_shapes_ok(o):
        """--inference-delay / --refine-aim plan in frames where ACT's own queue would not: every plan's pictures
        must be what the policy was trained on (through the dataset's encoding, shrunk by --img-scale), never a raw
        render by mistake. Raises otherwise; returns o."""
        for c in plan_cams:
            want = tuple(pcfg.input_features[f"observation.images.{c}"].shape[1:])
            got = tuple(np.asarray(o[c]).shape[:2])
            if got != want:
                raise RuntimeError(f"⚠️ the plan's {c} picture is {got}, the policy was trained on {want}")
        return o

    def plan_pictures(pol, obs, seed, first, cut=False):
        """--start-frame / --start-claw / --codec-still: the observation the policy plans from. Only when this call
        makes a new plan (ACT's queue of commands is empty; with --inference-delay / --refine-aim, plan_exec's
        plans_now); otherwise, and without those options, obs itself. cut: the target is cut (for plans_now)."""
        plans = (ex.plans_now(cut) if ex is not None and pol is policy
                 else len(getattr(pol, "_action_queue", ())) == 0)
        if not (pics_label or store_same) or not plans:
            return plan_shapes_ok(obs) if ex is not None and pol is policy and plans else obs
        o, given = dict(obs), set()
        if first and rec0 is not None:
            o.update(rec0(seed))
            given |= set(plan_cams)
        if first and claw0 is not None:
            o["claw"] = claw0
            given.add("claw")
        if a.codec_still:
            for c in plan_cams:
                if c not in given:                     # a recorded picture has been through the encoder already
                    o[c] = through_codec(np.asarray(o[c]), a.codec_still)
        elif store_same:
            for c in plan_cams:
                if c not in given:
                    o[c] = picture_store.through_encoder(np.asarray(o[c]), cfg=store_cfg)
                    if a.img_scale:
                        o[c] = scaled_picture(o[c], c)
        return plan_shapes_ok(o) if ex is not None and pol is policy else o

    def scaled_picture(img, cam):
        """--img-scale: img (already through the dataset's encoder) as a downsampled dataset stores it."""
        h, w = img.shape[:2]
        size = (int(round(w * a.img_scale / 2)) * 2, int(round(h * a.img_scale / 2)) * 2)   # even: H.264 4:2:0
        small = picture_store.through_encoder(cv2.resize(img, size, interpolation=cv2.INTER_AREA), cfg=store_cfg)
        want = tuple(pcfg.input_features[f"observation.images.{cam}"].shape[1:])     # (H, W) the policy was trained at
        return small if want == small.shape[:2] else cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    yolo = None if a.no_yolo or not gt.YOLO_TRUSS.exists() else str(gt.YOLO_TRUSS)
    trace = None if a.trace is None else open(a.trace, "w", buffering=1)
    robot = SO101Mujoco(SO101MujocoConfig(
        id="sim", seed=a.seed_start, viewer=not a.headless, overlay="yolo" if yolo else "true_box", realtime=False,
        fps=expert.FPS, domain_rand=not a.no_dr, settle_s=1.0, snap_to_first_action=False,
        yolo_weights=yolo, state_log_dir=None, rig=rig, layout_rig=a.layout_rig, jaw=a.jaw, layout_jaw=a.layout_jaw))
    robot.connect()
    ds, kept, rec_gate = None, 0, None
    if a.record:
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets import LeRobotDataset, aggregate_pipeline_dataset_features, create_initial_features
        from lerobot.utils.constants import ACTION
        from lerobot.utils.feature_utils import combine_feature_dicts
        if (HF_LEROBOT_HOME / a.record).exists():
            robot.disconnect()
            sys.exit(f"⚠️ {HF_LEROBOT_HOME / a.record} exists already: pick another --record (nothing was written)")
        # the same features generate_truss.py records, which must be the checkpoint's dataset's (a finisher trained
        # on them reads the same cameras, state and environment_state)
        rfeat = combine_feature_dicts(
            aggregate_pipeline_dataset_features(pipeline=tap, initial_features=create_initial_features(
                action=robot.action_features), use_videos=True),
            aggregate_pipeline_dataset_features(pipeline=rop, initial_features=create_initial_features(
                observation=robot.observation_features), use_videos=True))
        rfeat[OBS_ENV_STATE] = {"dtype": "float32", "shape": [len(ttg.ENV_NAMES)], "names": ttg.ENV_NAMES}
        # --record-like: check and store like another local dataset (a shrunk policy recording full size)
        r_feats, r_gated, r_store, r_name = features, gated, store_cfg, train_ds
        if a.record_like is not None:
            r_meta = LeRobotDatasetMetadata(a.record_like, root=HF_LEROBOT_HOME / a.record_like)
            r_feats, r_name = r_meta.features, a.record_like
            r_gated = picture_store.stored_with_gate(r_meta.root, r_feats)
            r_store = picture_store.encoder_of(r_feats) if r_gated else None
        same = lambda k, v: (v["dtype"], list(v["shape"])) == (r_feats[k]["dtype"], list(r_feats[k]["shape"]))  # noqa: E731
        diff = [k for k, v in rfeat.items() if k not in r_feats or not same(k, v)]
        if diff:
            robot.disconnect()
            sys.exit(f"⚠️ --record: features {diff} differ from {r_name}'s (nothing was written)")
        # stored as the checkpoint's dataset is (the two get merged): its frame-independent setting with a picture
        # gate, or AV1 as before for a dataset from before picture_store.py
        ds = LeRobotDataset.create(a.record, expert.FPS, root=HF_LEROBOT_HOME / a.record, robot_type=robot.name,
                                   features=rfeat, use_videos=True, image_writer_threads=4,
                                   rgb_encoder=r_store if r_gated else RGBEncoderConfig(vcodec="libsvtav1"))
        rec_gate = picture_store.Gate(plan_cams, cfg=r_store) if r_gated else None
        rec_obs_feats = {k: v for k, v in ds.features.items() if k != OBS_ENV_STATE}
        print(f"recording the teacher's finish into {HF_LEROBOT_HOME / a.record}", flush=True)
    roll = None                               # --rollouts (v9 step 9): the policy's own runs, sim/rollouts.py
    if a.rollouts:
        roll = rollouts.Recorder.create(
            a.rollouts, a.rollouts_like, robot, tap, rop, gt.TASK, ttg.ENV_NAMES, expert.FPS,
            (features, gated, store_cfg, train_ds), a.rollouts_window,
            dict(policy=str(policy_path), n_action_steps=getattr(pcfg, "n_action_steps", None),
                 v9=None if v9 is None else v9["spec"]))
    out_dir = a.log_dir if a.log_dir is not None else HERE.parent / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = policy_path.parent.name if policy_path.name == "pretrained_model" else policy_path.name
    run = policy_path.parents[2].name if policy_path.name == "pretrained_model" else ""
    log_path = out_dir / f"{run}_{name}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.jsonl"   # pid: two tests
    # started in the same second wrote one file (S.H.E.A.R, 2026-11-15)
    log = log_path.open("w")
    results, holds, guards, seed, quit_, n_tried = [], [], [], a.seed_start - 1, False, 0
    try:
        while len(results) < a.scenes and not quit_ and (a.episodes is None or ds is None or kept < a.episodes):
            if seeds is not None:
                if n_tried >= len(seeds):
                    break
                seed = seeds[n_tried]
                n_tried += 1
            else:
                seed = a.seed_start if a.same_seed else seed + 1
            gc.collect()                               # teacher v5's search generator cycle (truss_teacher.close)
            robot.new_scene(seed, log=False)
            obs = robot.get_observation()              # the start frame: picks the target, like the episodes
            if robot._tgt_k is None:
                print(f"  seed {seed}: skip, no ready truss ({robot._box_info['reason']})", flush=True)
                continue
            k = robot._tgt_k
            t_info = robot.info["trusses"][k]
            n = len(results) + 1
            print(f"\n▶ scene {n}/{a.scenes}: seed {seed}, target {t_info['name']} ({t_info['n']} fruit, "
                  f"stalk {t_info['r'] * 2000:.1f} mm), box from {robot._box_info['source']}", flush=True)
            env = robot.env_state()
            policy.reset()
            v9_memo.clear()
            if ex is not None:
                ex.reset()
            fp_k = None                               # --first-plan-steps: this scene's K (0 = drawn from its seed)
            if a.first_plan_steps is not None:
                fp_k = a.first_plan_steps or int(np.random.default_rng([seed, 0xF1A5]).choice(np.arange(10, 100, 10)))
                first_plan["k"] = fp_k
            T, handed, t_hand, mm_hand, leg_hand, replan_why = None, None, None, None, None, None
            if a.hybrid:                               # the teacher's plan, from the start frame as in the recordings
                try:
                    T = tt.TrussTeacher(robot.m, robot.d, robot.info, k).plan()
                    T.reset()
                    T.sag_cross_only = a.cross_sag
                except tx.PlanError as e:
                    print(f"  seed {seed}: skip, --hybrid and the teacher has no plan ({e})", flush=True)
                    continue
                if T.meta.get("cut_u", 0.5) != 0.5:      # as generate_truss (v5): the cue marks the teacher's u
                    robot.set_cut_u(T.meta["cut_u"])
                    obs = robot.get_observation()      # the start frame again (no physics step since), cue moved
                    env = robot.env_state()
            if a.cue_shift is not None and robot._view[0] is not None:   # diagnostic: tell the policy a moved target
                (bx0, by0, bx1, by1), cut0 = robot._view
                du, dv = a.cue_shift
                box1 = [bx0 + du, by0 + dv, bx1 + du, by1 + dv]
                cut1 = None if cut0 is None else (cut0[0] + du, cut0[1] + dv)
                if a.cue_shift_what in ("both", "overlay"):
                    robot._view = ([int(round(v)) for v in box1], cut1)
                    robot._views[robot.cam_names[0]] = robot._view     # what the plugin draws (its first camera)
                    obs = robot.get_observation()      # the start frame again (no physics step since), cue redrawn
                if a.cue_shift_what in ("both", "numbers"):
                    env = ttg.env_vector(box1, cut1)
            r_hand = (a.handoff_mm[0] if len(a.handoff_mm) == 1 else
                      float(np.random.default_rng([seed, 0x4A0F]).uniform(*a.handoff_mm))) / 1000
            nb_hand, n_rec = None, 0
            noise =gt.Noise(a.noise, gt.NOISE_RHO, seed, 1000 + len(results)) if a.noise > 0 else None
            p_cut, _ = ts.cut_target_now(t_info, robot.d, robot.m, robot.cut_u)
            # ⚠️ the jaw point the aim measures use: the planner sets truss_ik's jaw from the model it plans on, which
            # with --layout-jaw is the DECIDING jaw, not the one the arm carries
            truss_ik.set_jaw(scene.jaw_of(robot.m))
            grip = truss_ik.cut_point_in_gripper(t_info["r"])
            gid = robot.m.body("arm/gripper").id
            closest = closest_live = np.inf
            # where the jaw is aimed (2026-11-19 post-mortem): the stalk's cut point as it hangs now, seen from the
            # jaw's cut point, in the world and in the gripper's frame; kept at the closest frame, at the first
            # closing of the jaw (gripper below 10 after it was above 20) and at the last frame before the cut
            aim_prev = aim_close = aim_cut = aim_closest = None
            aim_best_d, grip_open = np.inf, False
            frames, cc, n_clip = 0, CleanCut(), 0
            watch = gt.Watch(robot)
            gate = (rescue.Gate(robot, k, T, watch, wait=None if a.wait_mm is None else (a.wait_mm, a.wait_s))
                    if a.trigger == "failing" else None)
            why_fail, t_fail, false_alarm, where_hand = None, None, None, None
            pc_open, pre_close, abandoned = False, None, None        # --pre-close-mm / --abandon-unkeepable
            t0, t_crate, gave_up = robot.d.time, None, False
            if scene.jaw_of(robot.m) != a.jaw:                # --jaw: the built model must carry the asked jaw
                sys.exit(f"⚠️ seed {seed}: the scene carries jaw {scene.jaw_of(robot.m)}, not --jaw {a.jaw}")
            vid = None
            if a.video is not None:
                a.video.mkdir(parents=True, exist_ok=True)
                vid = SceneVideo(a.video / f"scene_{n:02d}_seed_{seed}.mp4", robot)
            if roll is not None:
                roll.begin(seed, env)
            while robot.d.time - t0 < EPISODE_S:
                t_f = time.time()
                jaw_pt = robot.d.xpos[gid] + robot.d.xmat[gid].reshape(3, 3) @ grip
                if robot.cutters[k].cut_t is None:
                    p_live, u_live = ts.cut_target_now(t_info, robot.d, robot.m, robot.cut_u)
                    Rg, g_now = robot.d.xmat[gid].reshape(3, 3), float(obs["gripper.pos"])
                    aim = dict(t=round(robot.d.time - t0, 2), gripper=round(g_now, 1),
                               teacher=handed is not None or a.teacher_drives,
                               jaw_mm=(jaw_pt * 1000).round(1).tolist(),
                               off_world_mm=((p_live - jaw_pt) * 1000).round(1).tolist(),
                               off_grip_mm=(Rg.T @ (p_live - jaw_pt) * 1000).round(1).tolist(),
                               stalk_dir_grip=(Rg.T @ u_live).round(3).tolist())
                    if float(np.linalg.norm(p_live - jaw_pt)) < aim_best_d:
                        aim_best_d, aim_closest = float(np.linalg.norm(p_live - jaw_pt)), aim
                    grip_open = grip_open or g_now > 20
                    if aim_close is None and grip_open and g_now < 10:
                        aim_close = aim
                    aim_prev = aim
                elif aim_cut is None:
                    aim_cut = aim_prev
                if gate is not None:
                    pass                               # --trigger failing: the gate, after watch.step()
                elif T is not None and handed is None and a.trigger in ("cut", "crate"):
                    # Day 2 diagnostics: after the cut, the teacher's nearest carry leg (as --trigger failing does)
                    if robot.cutters[k].cut_t is not None:
                        where = rescue.truss_where(robot, k, jaw_pt)
                        if a.trigger == "cut" or (where["over_crate"] and where["stalk_to_jaw_mm"] < 30):
                            st_norm = [obs[f"{j}.pos"] for j in expert.arm_map.JOINTS]
                            nb_hand, where_hand = round(watch.max * 1000, 1), where
                            T.reset()
                            leg_hand = "resync:" + T.resync(st_norm, cut=True, released=False)
                            handed, t_hand = frames, round(robot.d.time - t0, 2)
                            mm_hand = round(float(np.linalg.norm(jaw_pt - p_cut)) * 1000, 1)
                            print(f"  🛟 the teacher takes over at {t_hand} s ({a.trigger}; {leg_hand}; "
                                  f"stalk {where['stalk_to_jaw_mm']} mm from the jaw)", flush=True)
                elif T is not None and handed is None and robot.cutters[k].cut_t is None:
                    p_ref = p_cut if a.handoff_from == "cue" else ts.cut_target_now(t_info, robot.d, robot.m,
                                                                                    robot.cut_u)[0]
                    d_now = float(np.linalg.norm(jaw_pt - p_ref))
                    if d_now < r_hand:                 # --hybrid: the teacher takes over on its leg nearest the arm
                        nb_hand = round(watch.max * 1000, 1)
                        st_norm = [obs[f"{j}.pos"] for j in expert.arm_map.JOINTS]
                        T2 = None
                        if finisher is not None:         # --finisher: the trained finisher instead, empty queue
                            finisher.reset()
                            leg_hand = "finisher"
                        elif a.rejoin:
                            try:
                                leg_hand = "rejoin:" + T.rejoin(st_norm)
                            except tx.PlanError as e:
                                replan_why = str(e)[:120]
                                leg_hand = f"resync(rejoin failed: {replan_why}):" + T.resync(st_norm, cut=False,
                                                                                            released=False)
                        elif a.replan:                   # plan afresh from here, on the live truss (cut_target_now)
                            try:
                                T2 = tt.TrussTeacher(robot.m, robot.d, robot.info, k).plan()
                                T2.reset()
                                T2.sag_cross_only = a.cross_sag
                            except tx.PlanError as e:
                                replan_why = str(e)[:120]
                        if finisher is not None or a.rejoin:
                            pass
                        elif T2 is not None:
                            T, leg_hand = T2, "replan:" + T2.legs[0].name
                        else:
                            leg_hand = ("resync(replan failed: " + replan_why + "):" if a.replan else "") + \
                                T.resync(st_norm, cut=False, released=False)
                        handed, t_hand, mm_hand = frames, round(robot.d.time - t0, 2), round(d_now * 1000, 1)
                if handed is not None and finisher is not None:
                    cmd = act_of(finisher, fpre, fpost, fin_env, obs, env)
                elif handed is not None or a.teacher_drives:
                    if T.done:
                        break
                    cmd = T.act([obs[f"{j}.pos"] for j in expert.arm_map.JOINTS])
                else:
                    cut_now = robot.cutters[k].cut_t is not None
                    cmd = act_of(policy, pre, post, wants_env,
                                 plan_pictures(policy, shifted(obs), seed, frames == 0, cut=cut_now), env,
                                 ex_=ex, cut=cut_now)
                    cmd, n_c = clip_cmd(cmd, clip_lim)
                    n_clip += n_c
                dist = float(np.linalg.norm(jaw_pt - p_cut))
                closest = min(closest, dist) if robot.cutters[k].cut_t is None else closest
                # ⚠️ p_cut above is where the stalk hung BEFORE the rollout; the truss sways once the arm touches it,
                # so successes showed 16 and 35 mm (2026-11-15). closest_live measures to where it hangs NOW.
                if robot.cutters[k].cut_t is None:
                    p_now, _ = ts.cut_target_now(t_info, robot.d, robot.m, robot.cut_u)
                    closest_live = min(closest_live, float(np.linalg.norm(jaw_pt - p_now)))
                if noise is not None and handed is None:
                    near = dist < NOISE_NEAR_M or robot.cutters[k].cut_t is not None
                    cmd = noise("approach" if not near else "settle_at_stalk", cmd)   # NOISE_OFF has settle_at_stalk
                sent = robot.send_action(cmd)
                if ds is not None and handed is not None:   # --record: this frame's observation + the teacher's command
                    fr = {**build_dataset_frame(rec_obs_feats, rop(obs), prefix=OBS_STR),
                          **build_dataset_frame(ds.features, tap((sent, obs)), prefix=ACTION), "task": gt.TASK}
                    fr[OBS_ENV_STATE] = env
                    ds.add_frame(fr)
                    if rec_gate is not None:
                        rec_gate.note(obs)
                    n_rec += 1
                if roll is not None:                     # --rollouts: this frame's observation + the policy's command
                    roll.frame(obs, sent, closest_live)
                frames += 1
                obs = robot.get_observation()
                watch.step()
                cc.step(round(robot.d.time - t0, 2), round(float(cmd["gripper.pos"]), 1),
                        round(float(obs["gripper.pos"]), 1), robot.cutters[k].cut_t is not None,
                        lambda k=k, gid=gid, grip=grip: rescue.truss_where(     # bound now (B023); called at once
                            robot, k, robot.d.xpos[gid] + robot.d.xmat[gid].reshape(3, 3) @ grip)["stalk_to_jaw_mm"])
                if trace is not None:
                    j_now = robot.d.xpos[gid] + robot.d.xmat[gid].reshape(3, 3) @ grip
                    w_now = rescue.truss_where(robot, k, j_now)
                    w_now["jaw_mm"] = (j_now * 1000).round(1).tolist()
                    # what the clamp does to the stalk in this frame (TrussCutter): the weaker pad's force and the
                    # moving blade's, 0 = that side isn't touching. Tells a truss cut outside the pads from one
                    # the pads held too weakly (post-mortem 2026-11-20; traces before that date don't have it).
                    w_now["pad_force_n"] = round(float(robot.cutters[k].pad_force), 2)
                    w_now["squeeze_n"] = round(float(robot.cutters[k].squeeze), 2)
                    # the command sent in this frame and the reading after it, per joint in arm_map.JOINTS order
                    # (norm units). Tells a command that stops short from a motor that does not follow its command
                    # (post-mortem 2026-11-20: the policy's arm ends its turn about 3 deg short of the stalk).
                    w_now["cmd"] = [round(float(cmd[f"{j}.pos"]), 2) for j in expert.arm_map.JOINTS]
                    w_now["q"] = [round(float(obs[f"{j}.pos"]), 2) for j in expert.arm_map.JOINTS]
                    if (handed is not None or a.teacher_drives) and finisher is None:
                        # the teacher's leg in this frame and how far along its path (0-1; None on a held pose).
                        # Added 2026-12-02: 7 of the v8 DAgger trial's 48 rescues sat with the jaw open until the
                        # 45 s limit and the log could not say in which leg (traces before that date don't have it)
                        g_t = T.legs[min(T.i, len(T.legs) - 1)]
                        w_now["leg"] = g_t.name
                        w_now["leg_s"] = None if g_t.W is None else round(float(T.s / max(g_t.L, 1e-9)), 3)
                        w_now["sag_I"] = [round(float(v), 2) for v in T.I]     # the sag integrator, norm units
                        if g_t.W is not None:                                  # the leg's length and look-ahead
                            w_now["leg_L"], w_now["leg_lead"] = round(float(g_t.L), 2), round(float(g_t.lead), 3)
                    if ex is not None:     # --inference-delay / --refine-aim: "plan" / "refresh" in this frame
                        w_now["plan"] = ex.last if handed is None else None
                    if robot.cutters[k].cut_t is None:
                        p_s = ts.cut_target_now(t_info, robot.d, robot.m, robot.cut_u)[0]
                        w_now["stalk_mm"] = (p_s * 1000).round(1).tolist()
                        # the same offset as aim_close's off_grip_mm, every frame: stalk's cut point seen from the
                        # jaw's, in the gripper frame (x closing direction, y along the stalk, z along the fingers
                        # with the fingertips at MINUS z, so + z = deeper in the jaw than the blade)
                        w_now["off_grip_mm"] = (robot.d.xmat[gid].reshape(3, 3).T @ (p_s - j_now)
                                                * 1000).round(1).tolist()
                    trace.write(json.dumps(dict(seed=seed, t=round(robot.d.time - t0, 2),
                                                teacher=handed is not None or a.teacher_drives,
                                                cut=robot.cutters[k].cut_t is not None,
                                                cmd_gripper=round(float(cmd["gripper.pos"]), 1),
                                                gripper=round(float(obs["gripper.pos"]), 1), **w_now)) + "\n")
                if gate is not None and handed is None and false_alarm is None:
                    why = None
                    if a.pre_close_mm is not None and robot.cutters[k].cut_t is None and not a.teacher_drives:
                        g_cmd = float(cmd["gripper.pos"])
                        if g_cmd >= PRE_CLOSE_OPEN:
                            pc_open = True
                        elif pc_open and g_cmd < PRE_CLOSE_CMD:
                            pc_open = False                  # one look per closing
                            j_now = robot.d.xpos[gid] + robot.d.xmat[gid].reshape(3, 3) @ grip
                            p_s = ts.cut_target_now(t_info, robot.d, robot.m, robot.cut_u)[0]
                            og = robot.d.xmat[gid].reshape(3, 3).T @ (p_s - j_now) * 1000
                            if og[2] < -a.pre_close_mm:
                                pre_close = [round(float(v), 1) for v in og]
                                why = f"pre-close: closing with the stalk {-og[2]:.1f} mm short in the jaw"
                    if why is None:
                        why = gate.step(robot.d.time - t0,
                                        robot.d.xpos[gid] + robot.d.xmat[gid].reshape(3, 3) @ grip,
                                        jaw_cmd=float(cmd["gripper.pos"]))
                    if why is not None and a.teacher_drives:
                        false_alarm = dict(why=why, t=round(robot.d.time - t0, 2))   # logged, nothing switches
                        print(f"  ⚠️ the gate would have fired on the teacher at {false_alarm['t']} s: {why}",
                              flush=True)
                    elif why is not None:              # failing: the teacher takes over from here and finishes
                        why_fail, t_fail = why, round(robot.d.time - t0, 2)
                        where_hand = rescue.truss_where(robot, k, robot.d.xpos[gid]
                                                        + robot.d.xmat[gid].reshape(3, 3) @ grip)
                        st_norm = [obs[f"{j}.pos"] for j in expert.arm_map.JOINTS]
                        nb_hand = round(watch.max * 1000, 1)
                        fruit_gone = bool(np.any(~np.isnan(robot.det.detached_at)))   # judge: no fruit may come off
                        # judge's limits only: a neighbour moved past NEIGHBOUR_MOVE_M (the gate's "swung" harm), a
                        # fruit off, a stalk out of the jaw. Not a servo stall or a hard press: logged, not judged (the
                        # DAgger trial abandoned 2 of 5 harm scenes for a stall, 2026-11-29)
                        if a.abandon_unkeepable and ("swung" in why or fruit_gone or (
                                robot.cutters[k].cut_t is not None and where_hand["stalk_to_jaw_mm"] > GONE_MM)):
                            why = why + (" (a fruit is already off)" if fruit_gone else "")
                            abandoned = why                  # no rescue: the judge would reject it
                            print(f"  ✋ no rescue at {t_fail} s ({why})", flush=True)
                            break
                        # --slide-unless-blocked: near the stalk the rescue slides in or there is none (no back-off)
                        near_slide = (a.slide_unless_blocked and pre_close is None and robot.cutters[k].cut_t is None
                                      and where_hand["stalk_to_jaw_mm"] <= a.slide_on_mm)
                        if near_slide:
                            clear_, blocked_ = slide_clear(T, st_norm, t_info["name"],
                                                           from_here=a.join_from_here)
                            if not clear_:
                                abandoned = f"blocked: {blocked_} ({why})"
                                print(f"  ✋ no rescue at {t_fail} s ({abandoned})", flush=True)
                                break
                        if pre_close is not None or near_slide:   # closing short / near and clear: slide on, jaw open
                            T.reset()
                            leg_hand = "slide:" + resync_leg(T, st_norm, "slide_in", from_here=a.join_from_here)
                        elif (robot.cutters[k].cut_t is None and a.slide_on_mm is not None
                              and where_hand["stalk_to_jaw_mm"] <= a.slide_on_mm and where_hand["arm_contacts"] == 0
                              and T.chk.free(T.fm.norm_to_rad(np.r_[np.asarray(st_norm, float)[:5], 0.0])[:5],
                                             **T.kw)):
                            T.reset()                        # near and clear: slide on, as the v7 wobble's teacher
                            leg_hand = "slide:" + resync_leg(T, st_norm, "slide_in", from_here=a.join_from_here)
                        elif robot.cutters[k].cut_t is None:
                            try:
                                leg_hand = "rejoin:" + T.rejoin(st_norm)
                            except tx.PlanError as e:
                                replan_why = str(e)[:120]
                                leg_hand = f"resync(rejoin failed: {replan_why}):" + T.resync(st_norm, cut=False,
                                                                                            released=False)
                        else:                          # after the cut: the teacher's nearest carry leg
                            T.reset()
                            leg_hand = "resync:" + T.resync(st_norm, cut=True, released=False)
                        handed, t_hand = frames, t_fail
                        mm_hand = round(float(np.linalg.norm(robot.d.xpos[gid] + robot.d.xmat[gid].reshape(3, 3)
                                                             @ grip - p_cut)) * 1000, 1)
                        print(f"  🛟 the teacher steps in at {t_fail} s ({leg_hand}): {why}", flush=True)
                t = robot.d.time - t0
                if t_crate is None and ts.in_crate(robot.info, robot.d, robot.m, k):
                    t_crate = t
                    print(f"  🍅 truss in the crate at {t:.1f} s", flush=True)
                # --record (and --dry-keep): the teacher's return home stays in the episode (it ends with T.done above)
                if t_crate is not None and t - t_crate > AFTER_CRATE_S and (
                        (ds is None and not a.dry_keep) or handed is None):
                    break
                if vid is not None:
                    vid.add(obs, f"scene {n}/{a.scenes}  seed {seed}  t {t:4.1f} s  closest {closest * 1000:.0f} mm")
                key = 0 if a.headless else show(obs, f"scene {n}/{a.scenes}  seed {seed}  t {t:4.1f} s")
                if key == ord("q"):
                    quit_ = gave_up = True
                    break
                if key == ord("n"):
                    gave_up = True
                    break
                if not a.fast:
                    time.sleep(max(0.0, 1 / expert.FPS - (time.time() - t_f)))
            cut = robot.cutters[k].cut_t is not None
            wrong = [robot.info["trusses"][j]["name"] for j, c in enumerate(robot.cutters)
                     if j != k and c.cut_t is not None]
            off = [robot.info["fruit"][j]["tomato"] for j in range(len(robot.info["fruit"]))
                   if not np.isnan(robot.det.detached_at[j])]
            in_crate = bool(ts.in_crate(robot.info, robot.d, robot.m, k))
            # K7 2026-11-29: success = some part of the truss inside the crate (on a wall counts); the old rule
            # (every fruit inside) stays in the log as success_all_in_crate
            in_crate_part = bool(ts.in_crate_part(robot.info, robot.d, robot.m, k))
            ok_all = cut and in_crate and not wrong and not off
            ok = cut and in_crate_part and not wrong and not off
            ok_strict = ok and watch.max <= gt.NEIGHBOUR_MOVE_M          # generate_truss.judge's neighbour rule too
            rec = dict(seed=seed, target=t_info["name"], box_source=robot._box_info["source"], success=ok,
                       success_strict=ok_strict, success_all_in_crate=ok_all, in_crate_part=in_crate_part,
                       closest_mm=round(closest * 1000, 1),
                       closest_live_mm=round(closest_live * 1000, 1), noise=a.noise, cut=cut,
                       in_crate=in_crate, wrong_cut=wrong, fruit_off=off,
                       neighbours_moved_mm=round(watch.max * 1000, 1),
                       t_crate=None if t_crate is None else round(t_crate, 2), seconds=round(robot.d.time - t0, 2),
                       gave_up=gave_up, frames=frames, rig=rig, hybrid=a.hybrid, handoff_t=t_hand,
                       handoff_mm=mm_hand, handoff_leg=leg_hand, policy_frames=frames if handed is None else handed,
                       aim_closest=aim_closest, aim_close=aim_close, aim_cut=aim_cut,
                       env=[round(float(v), 4) for v in env], cut_xyz_mm=(p_cut * 1000).round(1).tolist(),
                       n_fruit=t_info["n"], cut_how=cc.how, held_05s=cc.held, clean_cut=cc.clean,
                       cmd_clipped=n_clip)
            if fp_k is not None:
                rec["first_plan_steps"] = fp_k
            if a.cue_shift is not None or a.img_shift:
                rec.update(cue_shift=a.cue_shift, cue_shift_what=a.cue_shift_what, img_shift=a.img_shift)
            if a.img_scale:
                rec["img_scale"] = a.img_scale
            if ex is not None:     # proof the option was live: plans, refreshes, each arming's planned/played close
                rec["plays"] = ex.scene_summary()
            if a.hybrid:
                rec.update(handoff_radius_mm=round(r_hand * 1000, 1), handoff_from=a.handoff_from,
                           neighbours_at_handoff_mm=nb_hand, trigger=a.trigger,
                           truss_at_handoff=where_hand if a.trigger in ("cut", "crate") else None)
            if gate is not None:
                rec.update(rescued=handed is not None and not a.teacher_drives, rescue_why=why_fail,
                           rescue_t=t_fail, teacher_drives=a.teacher_drives, false_alarm=false_alarm,
                           truss_at_rescue=where_hand,
                           plan_cut_s=None if gate.plan_cut_s is None else round(gate.plan_cut_s, 2),
                           plan_drop_s=None if gate.plan_drop_s is None else round(gate.plan_drop_s, 2),
                           cut_t=None if gate.t_cut is None else round(gate.t_cut, 2),
                           rescue_kind=None if why_fail is None else why_fail.split(":")[0],
                           pre_close_off_grip_mm=pre_close, abandoned=abandoned,
                           wait_near_max_s=None if gate.wait is None else round(gate.near_max_s, 2))
            if ds is not None:
                # ⚠️ judge's fruit-off message names legs by T.phases, which restart at the hand-over: the leg named
                # can be wrong there; the verdict isn't
                kept_ok, why_rec = (False, "no hand-over") if handed is None else gt.judge(robot, T, t0, watch)
                if kept_ok and not T.done:
                    kept_ok, why_rec = False, "the teacher didn't finish in the episode"
                if kept_ok:
                    ds.save_episode(parallel_encoding=False)   # one camera at a time (generate_truss: memory)
                    if rec_gate is not None:
                        rec_gate.keep(ds.root, ds.meta.total_episodes - 1)
                    rec.update(episode_index=kept)
                    kept += 1
                else:
                    ds.clear_episode_buffer()
                    if rec_gate is not None:
                        rec_gate.drop()
                rec.update(recorded=kept_ok, record_why=why_rec, record_frames=n_rec)
                print(f"  {'💾 kept as episode ' + str(kept - 1) if kept_ok else '🗑 not kept: ' + why_rec}"
                      f" ({n_rec} frames from the hand-over; {kept} kept)", flush=True)
            elif a.dry_keep:   # the same verdict as above, nothing stored
                would, why_w = (False, "no hand-over") if handed is None else gt.judge(robot, T, t0, watch)
                if would and not T.done:
                    would, why_w = False, "the teacher didn't finish in the episode"
                rec.update(would_keep=would, would_keep_why=why_w)
                print(f"  {'🧪 would be kept' if would else '🧪 would not be kept: ' + why_w} (--dry-keep: nothing "
                      f"stored)", flush=True)
            if roll is not None:                       # --rollouts: the scene stored with its outcome, kept either way
                rec.update(roll.end(rec))
            results.append(rec)
            log.write(json.dumps(rec) + "\n"); log.flush()
            verdict = ("✅ success" if ok else
                       "❌ cut the wrong truss " + ", ".join(wrong) if wrong else
                       "❌ never cut the target" if not cut else
                       "❌ cut, but not (all) in the crate" if not in_crate else
                       f"❌ in the crate, but {len(off)} fruit came off")
            if vid is not None:                          # two seconds of the last frame with the verdict on it
                vid.add(obs, f"scene {n}/{a.scenes}  seed {seed}  " + ("SUCCESS" if ok else "FAIL: " + verdict[2:])
                        + f"  (closest {closest * 1000:.0f} mm)", n=2 * vid.fps)
                vid.close()
            print(f"  {verdict}  (neighbours moved {watch.max * 1000:.0f} mm, {frames} frames)   "
                  f"[{sum(r['success'] for r in results)}/{len(results)} so far]", flush=True)
            if ex is not None:
                fs = lambda f: "-" if f is None else f"{f / expert.FPS:.2f} s"   # noqa: E731
                print(f"  plays: {ex.plans} plans, {ex.refreshes} refreshes" + "".join(
                    f"; armed {fs(e['armed'])}, close planned {fs(e['close_planned'])}, played "
                    f"{fs(e['close_played'])} ({e['refreshes']} refreshes, ended: {e['ended']})"
                    for e in ex.events), flush=True)
        for i in range(0 if quit_ else a.holds):
            seed = a.hold_seed_start + i
            robot.new_scene(seed, log=False, hold=True)
            obs = robot.get_observation()
            env = robot.env_state()
            policy.reset()
            v9_memo.clear()
            if ex is not None:
                ex.reset()
            start = np.asarray(robot._present_norm(), float)
            watch, t0, moved, first = gt.Watch(robot), robot.d.time, 0.0, True
            # the start guard (post-mortem 5.9): the cue the policy would be given has no target box, so the policy
            # is never started. ⚠️ Keyed on the cue, not on this being a nothing-ripe scene: with YOLO boxes a false
            # "ripe" detection leaves the guard off and the policy runs, as it would on the real arm.
            guarded = a.start_guard and not np.any(np.asarray(env, float)[:4])
            # what "not started" means for the arm: it keeps the goals it already holds
            home = dict(zip((f"{j}.pos" for j in expert.arm_map.JOINTS),
                            (float(v) for v in robot.fm.rad_to_norm(robot.d.ctrl[robot.uidx]))))
            while robot.d.time - t0 < HOLD_EVAL_S:
                # ⚠️ --start-frame recorded has no recorded frame for these seeds: holds are run with --start-claw
                # or --codec-still only (rec0 is skipped here)
                if guarded:
                    robot.send_action(home)
                else:
                    o_plan = obs if rec0 is not None else plan_pictures(policy, obs, seed, first)
                    robot.send_action(clip_cmd(act_of(policy, pre, post, wants_env, o_plan, env, ex_=ex),
                                               clip_lim)[0])
                first = False
                obs = robot.get_observation()
                watch.step()
                moved = max(moved, float(np.abs(np.asarray(robot._present_norm(), float) - start).max()))
            ok, why = gt.judge_hold(robot, watch)
            if ok and moved > HOLD_MOVE_NORM:
                ok, why = False, f"the arm moved {moved:.1f} norm units"
            rec = dict(seed=seed, hold=True, success=bool(ok), why=why, moved_norm=round(moved, 1), rig=rig,
                       guarded=guarded)
            (guards if guarded else holds).append(rec)     # a guarded scene is the guard's result, not the policy's
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"  {'✅' if ok else '❌'} hold scene {i + 1}/{a.holds}: seed {seed}, "
                  f"{'stayed home' if ok else why} (moved {moved:.1f})"
                  + (" [start guard fired: the policy was not run]" if guarded else ""), flush=True)
    finally:
        robot.disconnect()
        cv2.destroyAllWindows()
        if ds is not None:
            ds.finalize()                              # ⚠️ the parquet is unreadable without it
            print(f"💾 {a.record}: {kept} episodes, local only ({HF_LEROBOT_HOME / a.record}); nothing pushed",
                  flush=True)
        if roll is not None:
            roll.close()                               # lerobot's finalize, then the part's own checks
        if results:
            s = sum(r["success"] for r in results)
            ens = getattr(pcfg, "temporal_ensemble_coeff", None)
            try:
                import cameras
                cam0 = (robot.d.cam_xpos[mujoco.mj_name2id(robot.m, mujoco.mjtObj.mjOBJ_CAMERA,
                                                             cameras.CAM_IN_MODEL[robot.cam_names[0]])] * 1000
                        ).round(1).tolist()
            except Exception:                           # a diagnostic only
                cam0 = None
            summary = dict(summary=True, cam0_mm=cam0, policy=str(policy_path), policy_type=pcfg.type,
                           temporal_ensemble_coeff=ens,
                           n_action_steps=getattr(pcfg, "n_action_steps", None), noise=a.noise, no_dr=a.no_dr,
                           same_seed=a.same_seed, success_strict=sum(r["success_strict"] for r in results),
                           closest_mm_median=float(np.median([r["closest_mm"] for r in results])),
                           rig=rig, scenes=len(results), success=s, cut=sum(r["cut"] for r in results),
                           success_rule="part of the truss in the crate (K7 2026-11-29)",
                           success_all_in_crate=sum(bool(r.get("success_all_in_crate")) for r in results),
                           in_crate_part=sum(bool(r.get("in_crate_part")) for r in results),
                           in_crate=sum(r["in_crate"] for r in results), seed_start=a.seed_start,
                           seeds_from=None if a.seeds_from is None else str(a.seeds_from),
                           holds=len(holds), holds_ok=sum(r["success"] for r in holds), hybrid=a.hybrid,
                           finisher=None if fin_path is None else str(fin_path),
                           finisher_n_action_steps=None if fin_path is None else getattr(fcfg, "n_action_steps", None),
                           finisher_ensemble=None if fin_path is None else fcfg.temporal_ensemble_coeff,
                           crate=[list(ts.CRATE_CENTRE), list(ts.CRATE_SIZE)],   # which world: the crate changes
                           world=ts.world_name(), layout_rig=a.layout_rig, jaw=a.jaw, layout_jaw=a.layout_jaw,
                           trigger=a.trigger if a.hybrid else None, teacher_drives=a.teacher_drives,
                           infer=infer, clean_cut=sum(bool(r.get("clean_cut")) for r in results),
                           cmd_clipped=sum(r.get("cmd_clipped", 0) for r in results), clip_actions=a.clip_actions,
                           start_guard=a.start_guard, guard_fired=len(guards),
                           guard_fired_ok=sum(r["success"] for r in guards), pictures_through_encoder=store_same,
                           img_scale=a.img_scale,   # the policy's pictures shrunk (--img-scale), None = full size
                           v9=None if v9 is None else v9["spec"])   # the checkpoint's v9 marker, None = before v9
            if ex is not None:                         # v8 step 0: how the chunks were played
                summary.update(inference_delay=a.inference_delay, refine_aim=a.refine_aim,
                               refine_mode=(a.refine_mode or "keep") if a.refine_aim is not None else None,
                               chunk_size=pcfg.chunk_size, plans=sum(r["plays"]["plans"] for r in results),
                               refreshes=sum(r["plays"]["refreshes"] for r in results),
                               scenes_armed=sum(bool(r["plays"]["events"]) for r in results))
            if a.hybrid and a.trigger == "failing":    # DAgger-style: who did the work
                alone_ok = [r for r in results if not r.get("rescued")]
                resc = [r for r in results if r.get("rescued")]
                summary.update(rescued=len(resc), rescued_ok=sum(r["success"] for r in resc),
                               on_its_own=len(alone_ok), on_its_own_ok=sum(r["success"] for r in alone_ok),
                               false_alarms=sum(r.get("false_alarm") is not None for r in results),
                               abandoned=sum(bool(r.get("abandoned")) for r in results),
                               blocked=sum(str(r.get("abandoned") or "").startswith("blocked") for r in results))
            if a.dry_keep:
                summary.update(would_keep=sum(bool(r.get("would_keep")) for r in results))
            if roll is not None:                       # v9 step 9: keys only when used, every other summary as before
                summary.update(rollouts=a.rollouts, rollouts_like=a.rollouts_like, rollouts_window=a.rollouts_window,
                               rollouts_kept=roll.kept)
            if v9 is not None and v9_inputs.TEST_KEY in v9:
                summary.update(outcome_label=v9[v9_inputs.TEST_KEY])
            log.write(json.dumps(summary) + "\n")
            held = f"; holds {summary['holds_ok']}/{len(holds)}" if holds else ""
            if "rescued" in summary:
                held += (f"; the teacher stepped in {summary['rescued']} times ({summary['rescued_ok']} then "
                         f"succeeded), the policy alone {summary['on_its_own_ok']}/{summary['on_its_own']}"
                         + (f", gate false alarms on the teacher {summary['false_alarms']}" if a.teacher_drives
                            else ""))
            print(f"\n{s}/{len(results)} successes, {summary['success_strict']} with neighbours within "
                  f"{gt.NEIGHBOUR_MOVE_M * 1000:.0f} mm (target cut in {summary['cut']}, in the crate in "
                  f"{summary['in_crate']}; closest approach median {summary['closest_mm_median']:.1f} mm{held}).  "
                  f"log {log_path}", flush=True)
            print(f"cut with the first closing and still held 0.5 s later: {summary['clean_cut']}/{len(results)} "
                  f"(the measure that decided success in v5)"
                  + (f"; joint commands clipped to the data's range: {summary['cmd_clipped']}" if a.clip_actions
                     else "")
                  + (f"; start guard fired in {len(guards)} of {len(guards) + len(holds)} nothing-ripe scenes "
                     f"({summary['guard_fired_ok']} stayed home; the policy was not run there)" if a.start_guard
                     else ""), flush=True)
        log.close()


if __name__ == "__main__":
    main()
