"""v9_inputs.py: the v9 changes to what a policy is GIVEN and what it is TAUGHT (plan ranks 5 and 7 of
reports/Policy generalisation and recovery.md; K7 2026-12-09: "yea do step 5, 6, 7"), in ONE module for the training
(sim/scripts/train_v9.py) and the test (eval_truss.py), so the two halves of a change cannot drift apart. Nothing here
imports the simulator, and lerobot itself is not edited.

A v9 run is described by a short spec, comma separated (the V9 variable of train_laptop.sh / cooldown_laptop.sh):
  noenv          the six target numbers (observation.environment_state) are not an input. v9 stage A, 2026-12-08:
                 moving the numbers alone moved the jaw 0.0 to 0.1 mm, so the policies never read them
  crop=0.9       the fixed cameras (CROP_CAMS): a random crop of that share of each side, resized back to the stored
                 size, BEFORE lerobot's own augmentation; at test the centre crop, through the same function
  clawaug=0      the claw camera gets no augmentation at all
  jointnoise=1   Gaussian noise of that many degrees (sd) on every joint READING the policy is given, training only
  offsets        the labels of the five arm joints = action minus the joint reading at the planning frame (the jaw's
                 command stays absolute); at test the planning frame's reading is added back to each played action
  nearstalk=3    training only: windows that start near a close of the jaw (near_frames below) are drawn that many
                 times as often as the others (plan rank 6: "Windows near the stalk drawn 3x as often"): every pass
                 over the data holds each window once and each near window 3 times, shuffled; the test changes
                 nothing for it
Step 5 = "noenv,crop=0.9,clawaug=0,jointnoise=1"; step 7 = "offsets"; step 6 = "nearstalk=3" (on v7_s5 + the resets,
K7 2026-12-13: "go ahead with step 6 training").

Every policy folder such a run saves carries MARKER (blush_v9.json: the settings, the noise in the dataset's units,
the offset statistics' digest). eval_truss.py reads it through for_test(), which REFUSES a checkpoint whose own files
say "v9 run" while the marker is missing or says otherwise: without that, a step 5 save without its marker would be
tested without the centre crop and give a plausible, wrong score.

⚠️ The form of these two steps (which cameras, 90 %, 1 degree, the jaw left absolute, the plan's "cue blanked in
10-30 % of samples" NOT built because the box is drawn into the stored pictures) is Claude's, not K7's:
outputs/notes/2026-12-09_v9_rates/README.md.
"""
import json
import pathlib
import sys

import numpy as np
import torch

MARKER = "blush_v9.json"
VERSION = 1                       # of the marker's layout
CROP_CAMS = ("high", "low")       # the fixed cameras of the datasets since v6 (cameras.RIG_FIXED["trio"])
CLAW = "claw"                     # the camera on the hand (cameras.py)
ARM_DIMS = (0, 1, 2, 3, 4)        # shoulder_pan .. wrist_roll (arm_map.JOINTS); 5 = the jaw, left absolute as in
#                                   lerobot's / OpenPI's relative actions (exclude_joints=["gripper"])
OBS_STATE, OBS_ENV, ACTION, IMG = "observation.state", "observation.environment_state", "action", "observation.images."
# for_test(): how far the saved action statistics of an ARM joint may sit from the dataset's own before the
# checkpoint counts as trained on offsets: |mean difference| / the dataset's spread, and |ratio of spreads - 1|.
# Measured 2026-12-09: all 13 runs in outputs/train (three of them trained on a subset of the episodes) read 0.00,
# their saved statistics ARE the dataset's; offset statistics read 2.86 on v7_s5 and 3.29 on a 13-episode set
# (shoulder_lift, whose absolute mean is 2.9 spreads from zero). 0.2 is far from both.
OFFSET_SIGN = 0.2
# near_frames(): the plan's "windows near the stalk" (reports/Policy generalisation and recovery.md, row "Weight on the
# close": "Frames within ±0.5 s of the close starting: 5.7 % of clean frames"), from the jaw command alone
JAW = 5                           # the action's gripper.pos column (every dataset since v6, info.json names)
CLOSE_CMD = 10.0                  # eval_truss.py's own "first closing": the jaw command below 10 after it was above 20
OPEN_CMD = 20.0                   # (sim/scripts/close_timing.py, CLOSE_CMD and its docstring)
NEAR_S = 0.5                      # the report's row: "within ±0.5 s of the close starting"
FPS = 30                          # every B.L.U.S.H dataset (info.json "fps": 30)


# ---------------------------------------------------------------------------------------------- the spec, the marker
def parse_spec(spec):
    """The settings of a spec string (see the module docstring). Raises ValueError on an unknown or empty spec."""
    s = {"drop_env_state": False, "crop": None, "no_aug_cams": [], "state_noise_deg": 0.0, "offsets": None}
    for tok in (t.strip() for t in (spec or "").split(",")):
        if not tok:
            continue
        k, _, v = tok.partition("=")
        if k == "noenv" and not v:
            s["drop_env_state"] = True
        elif k == "crop" and v:
            frac = float(v)
            if not 0.5 <= frac < 1.0:
                raise ValueError(f"crop={v}: a share of each side between 0.5 and 1")
            s["crop"] = {"frac": frac, "cams": list(CROP_CAMS)}
        elif k == "clawaug" and v == "0":
            s["no_aug_cams"] = [CLAW]
        elif k == "jointnoise" and v:
            s["state_noise_deg"] = float(v)
        elif k == "offsets" and not v:
            s["offsets"] = {"dims": list(ARM_DIMS)}
        elif k == "nearstalk" and v:
            if not v.isdigit() or int(v) < 2:
                raise ValueError(f"nearstalk={v}: a whole number of 2 or more (each near window is in a pass that "
                                 f"many times)")
            w = int(v)
            # ⚠️ only set when asked: the markers of the step 5 and 7 runs have no such key, and a cool-down compares
            # its settings with its start's marker as whole dicts (train_v9.py)
            s["near_close"] = {"weight": w, "window_s": NEAR_S, "close_cmd": CLOSE_CMD, "open_cmd": OPEN_CMD}
        else:
            raise ValueError(f"V9 spec: {tok!r} not understood (noenv, crop=F, clawaug=0, jointnoise=DEG, offsets, "
                             f"nearstalk=W)")
    if not (s["drop_env_state"] or s["crop"] or s["no_aug_cams"] or s["state_noise_deg"] or s["offsets"]
            or s.get("near_close")):
        raise ValueError("V9 spec is empty")
    return s


def close_starts(jaw):
    """The frames (0-based, within one episode) where a close of the jaw STARTS: a close = the command falls below
    CLOSE_CMD after it was above OPEN_CMD; its start = the frame after the command was last above OPEN_CMD. Every close
    counts (a second one needs the command above OPEN_CMD again in between); an episode without one gives []."""
    out, last_open = [], None
    for t, x in enumerate(np.asarray(jaw, dtype=np.float64)):
        if x > OPEN_CMD:
            last_open = t
        elif x < CLOSE_CMD and last_open is not None:
            out.append(last_open + 1)
            last_open = None
    return out


def near_frames(jaw, episode, window_s=NEAR_S, fps=FPS):
    """Which frames are "near the stalk": within window_s seconds of a close's start (close_starts), inside its own
    episode. jaw, episode: one value per frame, in frame order with each episode's frames together (a dataset sorted by
    its index column). Returns (bool array per frame, a summary dict for the logs and the marker)."""
    jaw, episode = np.asarray(jaw, dtype=np.float64), np.asarray(episode)
    if jaw.shape != episode.shape or jaw.ndim != 1:
        raise ValueError("near_frames: one jaw command and one episode number per frame")
    half = int(round(window_s * fps))
    near = np.zeros(len(jaw), dtype=bool)
    cuts = np.flatnonzero(np.diff(episode)) + 1
    lo, hi = np.r_[0, cuts], np.r_[cuts, len(jaw)]
    if len(set(episode[lo].tolist())) != len(lo):
        raise ValueError("near_frames: an episode's frames are not together (sort by the index column first)")
    counts = {0: 0, 1: 0, 2: 0}
    for a, b in zip(lo, hi):
        st = close_starts(jaw[a:b])
        counts[min(len(st), 2)] += 1
        for k in st:
            near[a + max(0, k - half): a + min(b - a, k + half + 1)] = True
    summary = dict(frames=int(len(jaw)), near=int(near.sum()), share=round(float(near.mean()), 5) if len(jaw) else 0.0,
                   episodes=int(len(lo)), episodes_without_close=counts[0], episodes_with_one=counts[1],
                   episodes_with_two_or_more=counts[2], window_frames=half)
    return near, summary


def drawn_share(p, weight):
    """The share of draws that land on near frames when a share p of the frames is drawn `weight` times as often."""
    return weight * p / (weight * p + (1.0 - p))


def load_marker(folder):
    """The marker of a policy folder (dict), or None when it has none (every checkpoint from before v9)."""
    p = pathlib.Path(folder) / MARKER
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    if m.get("version") != VERSION or "settings" not in m:
        raise ValueError(f"{p}: marker version {m.get('version')}, this code reads version {VERSION}")
    return m


def write_marker(folder, marker):
    (pathlib.Path(folder) / MARKER).write_text(json.dumps(marker, indent=1) + "\n")


# --------------------------------------------------------------------------------------------------- the pictures
def crop_box(h, w, frac, u=0.5, v=0.5):
    """(top, left, height, width) of a crop holding `frac` of each side of an h x w picture; u, v in [0, 1] place it
    across and down (0.5, 0.5 = centred: what the test uses)."""
    ch, cw = int(round(h * frac)), int(round(w * frac))
    return int(round((h - ch) * v)), int(round((w - cw) * u)), ch, cw


def crop_resize(img, box):
    """A picture (..., C, H, W) cut to box and resized back to H x W, in the dtype it came in. The ONE function both
    the training and the test call, so the policy sees the same scale and the same interpolation in both."""
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as tvf
    top, left, ch, cw = box
    return tvf.resized_crop(img, top, left, ch, cw, list(img.shape[-2:]),
                            interpolation=InterpolationMode.BILINEAR, antialias=True)


def random_crop(img, frac):
    """Training: the crop placed uniformly at random, on the picture as the dataset hands it over: BYTES (uint8),
    on the CPU, in a data worker (lerobot's factory builds the training dataset with return_uint8=True and turns
    the batch into floats afterwards; found 2026-12-09 by the probe check, which read 0..255 where it expected 0..1).
    ⚠️ Draws from torch's GLOBAL generator, which every data worker seeds differently; a generator object made in
    the parent would be copied into all workers."""
    u, v = torch.rand(2).tolist()
    return crop_resize(img, crop_box(img.shape[-2], img.shape[-1], frac, u, v))


def centre_crop(img, frac):
    """Test: the centred crop, on the same numbers the training cropped: the test's pictures arrive as floats
    (bytes / 255, lerobot's prepare_observation_for_inference), so they go back to bytes on the CPU (exact), through
    the same function, and return as floats on their device. A picture that is bytes already is cropped as it is."""
    box = crop_box(img.shape[-2], img.shape[-1], frac)
    if img.dtype == torch.uint8:
        return crop_resize(img, box)
    as_bytes = (img * 255.0).round().clamp(0, 255).to(torch.uint8).cpu()
    return crop_resize(as_bytes, box).to(device=img.device, dtype=img.dtype) / 255.0


# ------------------------------------------------------------------------------------------------ the joint readings
def noise_units(deg):
    """`deg` degrees on each of the six joints, in the dataset's units (arm joints -100..100 over the calibrated
    range, the jaw 0..100): from the follower's calibration, the chain arm_map.FollowerMap documents
    (ticks = mid + deg * 4095 / 360, units = 200 or 100 * (ticks - lo) / (hi - lo))."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import arm_map
    fm = arm_map.FollowerMap()
    full = np.array([200.0, 200.0, 200.0, 200.0, 200.0, 100.0])          # the units of one whole calibrated range
    return (deg * full * (arm_map.MAX_RES / 360.0) / (fm.hi - fm.lo)).tolist()


# ----------------------------------------------------------------------------------------------------- the labels
def to_offsets(action, state, dims=ARM_DIMS):
    """Training labels: action (..., T, A) minus the reading state (..., A) on dims. Returns a copy."""
    d = list(dims)
    out = action.clone()
    out[..., d] = action[..., d] - state[..., None, :][..., d]
    return out


def to_absolute(action, state, dims=ARM_DIMS):
    """A played action (..., A) back into a command: plus the PLANNING frame's reading (..., A) on dims. A copy."""
    d = list(dims)
    out = action.clone()
    out[..., d] = out[..., d] + state.to(device=out.device, dtype=out.dtype)[..., d]
    return out


# ----------------------------------------------------------------------------------------------------- the test side
def saved_action_stats(folder):
    """(mean, std) of the action as a policy folder's own un-normaliser holds them (numpy, per joint)."""
    from safetensors.torch import load_file
    f = sorted(pathlib.Path(folder).glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors"))
    if len(f) != 1:
        raise FileNotFoundError(f"{folder}: {len(f)} un-normaliser files, expected 1")
    d = load_file(str(f[0]))
    return d["action.mean"].double().numpy(), d["action.std"].double().numpy()


def offset_sign(saved_mean, saved_std, ds_mean, ds_std):
    """How far a checkpoint's saved action statistics sit from the dataset's own on the arm joints: the largest of
    |mean difference| / spread and |ratio of spreads - 1|. Above OFFSET_SIGN = trained on offsets."""
    d = list(ARM_DIMS)
    ds_mean, ds_std = np.asarray(ds_mean, float), np.asarray(ds_std, float)
    return float(max(np.max(np.abs(saved_mean[d] - ds_mean[d]) / ds_std[d]),
                     np.max(np.abs(saved_std[d] / ds_std[d] - 1))))


def for_test(policy_path, input_features, ds_features, ds_action_stats):
    """The marker of the checkpoint a test is about to run, or None for a checkpoint from before v9 (then nothing in
    the test changes). Exits when the checkpoint's own files and its marker disagree.
    input_features: the checkpoint's (config.json); ds_features / ds_action_stats: of the dataset it trained on."""
    no_env = OBS_ENV in ds_features and OBS_ENV not in input_features
    try:
        mean, std = saved_action_stats(policy_path)
        sign = offset_sign(mean, std, ds_action_stats["mean"], ds_action_stats["std"])
    except FileNotFoundError:      # no mean/std un-normaliser file: not a checkpoint train_v9.py can have written
        sign = 0.0                 # with offsets (every ACT save has the file: all 13 runs in outputs/train, 12-09)
    offs = sign > OFFSET_SIGN
    m = load_marker(policy_path)
    if m is None:
        if no_env or offs:
            sys.exit(f"⚠️ {policy_path} has no {MARKER}, but its own files say it is a v9 run ("
                     + ", ".join(x for x in ("the target numbers are not among its inputs" if no_env else "",
                                             f"its action statistics sit {sign:.2f} from the dataset's" if offs else "")
                                 if x) + "): refusing to test it with the wrong inputs")
        return None
    s = m["settings"]
    if bool(s["drop_env_state"]) != no_env:
        sys.exit(f"⚠️ {policy_path}: the marker says target numbers dropped = {bool(s['drop_env_state'])}, the "
                 f"checkpoint's inputs say {no_env}")
    if bool(s["offsets"]) != offs:
        sys.exit(f"⚠️ {policy_path}: the marker says offsets = {bool(s['offsets'])}, but the saved action statistics "
                 f"sit {sign:.2f} from the dataset's (the line between the two is {OFFSET_SIGN})")
    if s["crop"]:
        missing = [c for c in s["crop"]["cams"] if IMG + c not in input_features]
        if missing:
            sys.exit(f"⚠️ {policy_path}: the marker crops cameras {missing} that the checkpoint does not take")
    return m


def describe(m):
    """One line for a log: what a marker makes the test do, and what only the training did."""
    if m is None:
        return "no v9 marker: inputs and actions as before v9"
    s = m["settings"]
    nc = s.get("near_close")
    train_only = [x for x in (
        f"joint-reading noise {s['state_noise_deg']:g} deg" if s["state_noise_deg"] else "",
        f"no augmentation on {', '.join(s['no_aug_cams'])}" if s["no_aug_cams"] else "",
        f"windows within {nc['window_s']:g} s of a close's start drawn {nc['weight']:g}x as often" if nc else "") if x]
    return "v9 marker (" + m.get("spec", "?") + "): " + "; ".join(x for x in (
        "the target numbers are not an input" if s["drop_env_state"] else "",
        f"centre crop {s['crop']['frac']:g} on {', '.join(s['crop']['cams'])}" if s["crop"] else "",
        f"arm joints {s['offsets']['dims']} played as offsets from the planning frame's reading" if s["offsets"]
        else "",
        f"(training only: {'; '.join(train_only)})" if train_only else "") if x)


def centre(x, m):
    """The batch x with the marker's cameras centre-cropped (centre_crop: on the pictures' bytes, through the
    function the training used). m None, or a marker without a crop: x itself, untouched."""
    if m is not None and m["settings"]["crop"]:
        c = m["settings"]["crop"]
        for cam in c["cams"]:
            x[IMG + cam] = centre_crop(x[IMG + cam], c["frac"])
    return x


def select_action(pol, pre, post, x, m, memo):
    """One un-normalised action of a policy for the batch x (as lerobot's prepare_observation_for_inference built it),
    through the policy's OWN select_action, with the marker's test-time halves around it:
      before: the centre crop on the marker's cameras (centre_crop, the function the training used);
      after:  the joint reading of the frame the current plan was made from, added back on the offset joints.
    memo: a dict the caller keeps per policy and clears at every scene's start (it holds that reading).
    m None: exactly post(pol.select_action(pre(x))), nothing else touched.
    ⚠️ Offsets need ACT's own queue (one plan, then its actions in order): the caller refuses temporal ensembling,
    plan_exec and --first-plan-steps for such a checkpoint."""
    if m is None:
        return post(pol.select_action(pre(x)))
    s = m["settings"]
    x = centre(x, m)
    if s["offsets"] and len(pol._action_queue) == 0:        # this call plans: its reading is the plan's reference
        memo["plan_state"] = x[OBS_STATE].detach().clone()
    act = post(pol.select_action(pre(x)))
    if s["offsets"]:
        act = to_absolute(act, memo["plan_state"], s["offsets"]["dims"])
    return act
