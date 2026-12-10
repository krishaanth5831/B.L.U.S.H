#!/usr/bin/env python3
"""check_v9.py: checks of the v9 changes (sim/v9_inputs.py, sim/scripts/train_v9.py) that need no GPU and no
simulator. Each prints PASS / FAIL lines and exits non-zero on a failure.
    python sim/check_v9.py unit                      the pure functions (crop, offsets and back, noise units, spec)
    python sim/check_v9.py probe PROBE.pt FOLDER [--png DIR]
                                                     the first batch of the data loader train() built (V9_PROBE of
                                                     train_v9.py) against the dataset as stored: the claw picture
                                                     untouched, the fixed cameras changed, the joint readings off by
                                                     about the noise, the labels = stored action minus the STORED
                                                     reading on the arm joints and the stored jaw command
    python sim/check_v9.py replay FOLDER [--episode N] [--plays 50 100]
                                                     the test side played against a recorded episode (see replay())
    python sim/check_v9.py folders RUN_DIR [START_FOLDER]
                                                     every saved policy folder of a run carries the marker; with a
                                                     start folder (a cool-down): its normaliser files are the start's
    python sim/check_v9.py same OLD_FOLDER           a checkpoint from before v9, the real model on CPU: 250 calls
                                                     of the new action call give the very numbers of lerobot's own
                                                     post(policy.select_action(pre(x))), so its tests stay comparable
    python sim/check_v9.py refuse STEP5_FOLDER STEP7_FOLDER OLD_FOLDER
                                                     the test's gate (v9_inputs.for_test): a v9 save without its
                                                     marker, or with another run's marker, is refused; a checkpoint
                                                     from before v9 passes with no marker
FOLDER = a checkpoint's pretrained_model folder. Written 2026-12-09 for plan ranks 5 and 7.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v9_inputs as v9  # noqa: E402

FAILS = []


def ok(cond, text):
    print(("PASS " if cond else "FAIL ") + text, flush=True)
    if not cond:
        FAILS.append(text)
    return cond


# ------------------------------------------------------------------------------------------------------------ unit
def unit():
    s5, s7 = v9.parse_spec("noenv,crop=0.9,clawaug=0,jointnoise=1"), v9.parse_spec("offsets")
    ok(s5 == dict(drop_env_state=True, crop=dict(frac=0.9, cams=["high", "low"]), no_aug_cams=["claw"],
                  state_noise_deg=1.0, offsets=None), "spec of step 5 parses to its four settings")
    ok(s7 == dict(drop_env_state=False, crop=None, no_aug_cams=[], state_noise_deg=0.0,
                  offsets=dict(dims=[0, 1, 2, 3, 4])), "spec of step 7 parses to offsets on the five arm joints")
    for bad in ("", "crop=1.2", "offsets=1", "banana"):
        try:
            v9.parse_spec(bad)
            ok(False, f"spec {bad!r} is refused")
        except ValueError:
            ok(True, f"spec {bad!r} is refused")
    # the crop
    ok(v9.crop_box(240, 320, 0.9) == (12, 16, 216, 288), "centre crop of 240 x 320 at 0.9 = rows 12.., columns 16..")
    ok(v9.crop_box(240, 320, 0.9, 0, 0)[:2] == (0, 0) and v9.crop_box(240, 320, 0.9, 1, 1)[:2] == (24, 32),
       "the random crop's two extreme positions stay inside the picture")
    g = torch.Generator().manual_seed(0)
    img = torch.randint(0, 256, (3, 240, 320), generator=g, dtype=torch.uint8)       # a stored frame: bytes
    c3 = v9.crop_resize(img, v9.crop_box(240, 320, 0.9))                              # the training's call, centred
    c4 = v9.centre_crop((img.float() / 255)[None], 0.9)[0]                            # the test's: a float batch of one
    gap = float((c3.float() / 255 - c4).abs().max())
    ok(c3.dtype == torch.uint8 and c4.dtype == torch.float32 and c3.shape == img.shape and gap < 1e-7,
       f"the training's crop of a byte picture and the test's crop of the same picture as floats agree "
       f"(largest difference {gap:.1e})")
    ramp = torch.linspace(0, 255, 320).round().to(torch.uint8).repeat(3, 240, 1)      # brightness = the column
    cr = v9.centre_crop((ramp.float() / 255)[None], 0.9)[0] * 255
    want = lambda col: col / 319 * 255                                                # noqa: E731
    ok(abs(float(cr[0, 120, 0]) - want(16)) < 1.5 and abs(float(cr[0, 120, 319]) - want(303)) < 1.5
       and abs(float(cr[0, 120, 160]) - want(160)) < 1.5,
       f"the centre crop shows columns 16..303 across the full width (left edge level {float(cr[0, 120, 0]):.0f}, "
       f"expected {want(16):.1f}; right edge {float(cr[0, 120, 319]):.0f}, expected {want(303):.1f})")
    torch.manual_seed(1)
    edges = {int(v9.random_crop(ramp, 0.9)[0, 0, 0]) for _ in range(40)}
    ok(len(edges) > 10, f"the random crop moves ({len(edges)} different left edges in 40 draws)")
    g = torch.Generator().manual_seed(0)
    # offsets and back
    act = torch.rand(100, 6, generator=g) * 50
    st, st2 = torch.rand(6, generator=g) * 50, torch.rand(6, generator=g) * 50
    lab = v9.to_offsets(act, st)
    ok(torch.equal(lab[:, 5], act[:, 5]) and torch.allclose(lab[:, :5], act[:, :5] - st[:5]),
       "labels: arm joints minus the reading, the jaw's command untouched")
    ok(torch.allclose(v9.to_absolute(lab[7][None], st[None])[0], act[7], atol=1e-5),
       "an offset plus the SAME reading is the stored command")
    ok(float((v9.to_absolute(lab[7][None], st2[None])[0] - act[7]).abs().max()) > 1.0,
       "an offset plus ANOTHER reading is not (the check can fail)")
    # the noise's units, against arm_map's own chain at mid-range
    import arm_map
    fm = arm_map.FollowerMap()
    q0 = fm.norm_to_rad(np.array([0, 0, 0, 0, 0, 50.0]))
    per_deg = fm.rad_to_norm(q0 + np.radians(1.0)) - fm.rad_to_norm(q0)
    u = np.array(v9.noise_units(1.0))
    ok(np.allclose(u, per_deg, atol=1e-6), f"1 degree in the dataset's units per joint = {np.round(u, 4).tolist()} "
       "(arm_map's own conversion gives the same)")


# ----------------------------------------------------------------------------------------------------------- probe
def raw_dataset(repo_id, chunk):
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.utils.constants import HF_LEROBOT_HOME
    meta = LeRobotDatasetMetadata(repo_id, root=HF_LEROBOT_HOME / repo_id)
    # return_uint8: byte pictures, as lerobot's factory builds the training's dataset
    return LeRobotDataset(repo_id, root=HF_LEROBOT_HOME / repo_id, video_backend="torchcodec", return_uint8=True,
                          delta_timestamps={"action": [i / meta.fps for i in range(chunk)]})


def probe(pt, folder, png):
    m = v9.load_marker(folder)
    if not ok(m is not None, f"{folder} carries {v9.MARKER}"):
        return
    s = m["settings"]
    print("     " + v9.describe(m))
    batch = torch.load(pt, map_location="cpu")
    n = int(batch["index"].shape[0])
    chunk = int(batch["action"].shape[1])
    ds = raw_dataset(m["dataset"], chunk)
    raw = [ds[int(i)] for i in batch["index"].reshape(-1).tolist()]
    ok(all(int(r["index"]) == int(i) for r, i in zip(raw, batch["index"].reshape(-1).tolist(), strict=True)),
       f"the {n} samples of the batch found in the stored dataset by their frame index")
    cams = [k for k in batch if k.startswith(v9.IMG)]
    ok(all(batch[k].dtype == torch.uint8 and raw[0][k].dtype == torch.uint8 for k in cams),
       "the pictures reach the training as bytes (uint8), and the stored frames are read the same way")
    for k in cams:
        name = k.rsplit(".", 1)[-1]
        gaps = [float((batch[k][b].float() - raw[b][k].float()).abs().max()) for b in range(n)]
        d, same = max(gaps), sum(x == 0 for x in gaps)
        if name in s["no_aug_cams"]:
            ok(same == n, f"{name}: all {n} pictures are the stored frames, byte for byte")
        elif s["crop"] and name in s["crop"]["cams"]:
            ok(same == 0,
               f"{name}: all {n} pictures differ from the stored frames (cropped; largest difference {d:.0f} levels)")
        else:
            print(f"     {name}: {n - same} of {n} pictures differ from the stored frames (lerobot's own "
                  f"augmentation {m['lerobot_augmentation']}: it changes a share of them)")
    st = torch.stack([r[v9.OBS_STATE] for r in raw])
    diff = (batch[v9.OBS_STATE] - st).numpy()
    if s["state_noise_deg"]:
        units = np.array(m["state_noise_units"])
        ratio = np.sqrt((diff ** 2).mean(0)) / units
        # n draws per joint: the measured spread sits within about 1 / sqrt(2 n) of the set one (0.125 at n = 32),
        # so a factor of 2 either way is four of those: it fails on wrong units, not on luck
        ok(n >= 24 and bool((np.abs(diff) > 0).all()) and bool(((ratio > 0.5) & (ratio < 2)).all()),
           "joint readings: off by noise of about the set spread (measured / set per joint: "
           f"{np.round(ratio, 2).tolist()}, {n} samples)")
    else:
        ok(float(np.abs(diff).max()) < 1e-6, "joint readings: the stored ones, untouched")
    act = torch.stack([r[v9.ACTION] for r in raw])
    if s["offsets"]:
        want = v9.to_offsets(act, st, s["offsets"]["dims"])              # from the STORED reading, never the noised one
        ok(float((batch[v9.ACTION] - want).abs().max()) < 1e-4,
           f"labels: stored action minus the stored reading on joints {s['offsets']['dims']} "
           f"(largest difference {float((batch[v9.ACTION] - want).abs().max()):.1e})")
        ok(torch.equal(batch[v9.ACTION][..., 5], act[..., 5]), "labels: the jaw's command is the stored one")
        ok(float((batch[v9.ACTION] - act).abs().max()) > 1.0, "labels: they are NOT the stored absolute actions")
    else:
        ok(torch.equal(batch[v9.ACTION], act), "labels: the stored actions, untouched")
    if png:
        import cv2
        png.mkdir(parents=True, exist_ok=True)
        for b in range(n):
            rows = [np.concatenate([x[k].permute(1, 2, 0).numpy() for k in cams], 1)
                    for x in ({k: batch[k][b] for k in cams}, raw[b])]
            pic = np.concatenate(rows, 0).astype(np.uint8)                   # bytes already
            name = f"sample{b}_frame{int(batch['index'].reshape(-1)[b])}.png"
            cv2.imwrite(str(png / name), cv2.cvtColor(pic, cv2.COLOR_RGB2BGR))
        print(f"     pictures: {png} (top row = what the training got, bottom row = as stored; "
              f"{', '.join(k.rsplit('.', 1)[-1] for k in cams)})")


# ---------------------------------------------------------------------------------------------------------- replay
def replay(folder, episode, plays):
    """The test side against a recorded episode, without the simulator and without trusting the model: the policy's
    plan is replaced by the episode's own labels (built here in numpy from the stored actions and readings, and
    normalised with the statistics saved in the checkpoint), and v9_inputs.select_action, the very call
    eval_truss.py's act_of makes, is driven over the episode's frames. Every emitted command must then be the stored
    action of its frame, across plan boundaries. A wrong reading in the add-back, a wrong joint list or statistics
    that are not the checkpoint's would all show."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import make_policy
    from lerobot.policies.utils import prepare_observation_for_inference
    from lerobot.utils.constants import HF_LEROBOT_HOME
    folder = pathlib.Path(folder).resolve()
    repo = json.loads((folder / "train_config.json").read_text())["dataset"]["repo_id"]
    meta = LeRobotDatasetMetadata(repo, root=HF_LEROBOT_HOME / repo)
    cfg0 = PreTrainedConfig.from_pretrained(folder)
    m = v9.for_test(folder, cfg0.input_features, meta.features, meta.stats["action"])
    print("     " + v9.describe(m))
    dims = m["settings"]["offsets"]["dims"] if m is not None and m["settings"]["offsets"] else []
    ds = raw_dataset(repo, 1)
    lo, hi = int(meta.episodes["dataset_from_index"][episode]), int(meta.episodes["dataset_to_index"][episode])
    tbl = ds.hf_dataset.select(range(lo, hi)).with_format("numpy")
    A, S = np.stack(tbl["action"]).astype(np.float32), np.stack(tbl["observation.state"]).astype(np.float32)
    T = len(A)
    mean, std = v9.saved_action_stats(folder)
    eps = 1e-8                                                   # lerobot's normaliser (policy_postprocessor.json)

    def labels(t):                                               # the chunk a perfect policy would plan at frame t
        idx = np.minimum(np.arange(t, t + cfg0.chunk_size), T - 1)   # past the end: the last action (lerobot pads so)
        lab = A[idx].astype(np.float64)
        lab[:, dims] -= S[t][dims]
        return torch.tensor(((lab - mean) / (std + eps))[None], dtype=torch.float32)

    for n_play in plays:
        cfg = PreTrainedConfig.from_pretrained(folder)
        cfg.pretrained_path, cfg.device = str(folder), "cpu"
        cfg.n_action_steps, cfg.temporal_ensemble_coeff = n_play, None
        pol = make_policy(cfg, ds_meta=meta).eval()
        pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(folder),
                                             preprocessor_overrides={"device_processor": {"device": "cpu"}})
        now = {"t": 0}
        pol.predict_action_chunk = lambda batch: labels(now["t"])         # noqa: B023  (the stub: the stored labels)
        pol.reset()
        memo, worst, bug, plans = {}, 0.0, 0.0, 0
        for t in range(T):
            now["t"] = t
            plans += len(pol._action_queue) == 0
            frame = {v9.OBS_STATE: S[t].copy()}
            for k, f in cfg.input_features.items():
                if k.startswith(v9.IMG):
                    frame[k] = np.zeros((f.shape[1], f.shape[2], 3), np.uint8)
                elif k == v9.OBS_ENV:
                    frame[k] = np.zeros(f.shape, np.float32)
            with torch.inference_mode():
                x = prepare_observation_for_inference(frame, torch.device("cpu"), "replay", "so101")
                act = v9.select_action(pol, pre, post, x, m, memo)
            got = act.reshape(-1).double().numpy()
            worst = max(worst, float(np.abs(got - A[t]).max()))
            if dims:                                             # what adding the CURRENT reading back would emit
                wrong = got.copy()
                wrong[dims] += S[t][dims] - memo["plan_state"].reshape(-1).numpy()[dims]
                bug = max(bug, float(np.abs(wrong - A[t]).max()))
        ok(worst < 1e-3, f"{n_play} actions per plan: all {T} emitted commands of episode {episode} are the stored "
           f"actions ({plans} plans; largest difference {worst:.1e} units)")
        if dims:
            ok(bug > 1.0, f"{n_play} actions per plan: adding the CURRENT reading back instead would be up to "
               f"{bug:.1f} units off (the check can fail)")


# --------------------------------------------------------------------------------------------------------- folders
def folders(run, start):
    run = pathlib.Path(run)
    fs = sorted(p for p in run.glob("checkpoints/[0-9]*/pretrained_model*") if (p / "model.safetensors").exists())
    ok(bool(fs), f"{run}: {len(fs)} saved policy folders")
    ms = [v9.load_marker(f) for f in fs]
    n_ema = sum(f.name.endswith("_ema") for f in fs)
    ok(all(x is not None for x in ms), f"every one carries {v9.MARKER} "
       f"({sum(x is not None for x in ms)} of {len(fs)}; {n_ema} are running averages)")
    if all(x is not None for x in ms):
        ok(all(x["settings"] == ms[0]["settings"] for x in ms), f"all with the same settings: {ms[0]['spec']}")
    if start:
        for f in fs:
            for n in ("policy_preprocessor_step_3_normalizer_processor.safetensors",
                      "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
                same = (pathlib.Path(start) / n).read_bytes() == (f / n).read_bytes()
                ok(same, f"{f.parent.name}/{f.name}/{n.split('_step')[0]}: the statistics are the start folder's, "
                   "byte for byte")


# ------------------------------------------------------------------------------------------------------------ same
def same(folder, frames=250):
    """The switch-off check: for a checkpoint WITHOUT a marker, the call eval_truss.py now makes
    (v9_inputs.select_action) must return, bit for bit, what the line it replaced returned
    (post(policy.select_action(pre(x)))), over a run of frames long enough to cross plan boundaries."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import make_policy
    from lerobot.policies.utils import prepare_observation_for_inference
    from lerobot.utils.constants import HF_LEROBOT_HOME
    folder = pathlib.Path(folder).resolve()
    repo = json.loads((folder / "train_config.json").read_text())["dataset"]["repo_id"]
    meta = LeRobotDatasetMetadata(repo, root=HF_LEROBOT_HOME / repo)
    cfg = PreTrainedConfig.from_pretrained(folder)
    m = v9.for_test(folder, cfg.input_features, meta.features, meta.stats["action"])
    if not ok(m is None, f"{folder.parent.parent.parent.name} has no v9 marker and its files say 'before v9'"):
        return
    cfg.pretrained_path, cfg.device = str(folder), "cpu"
    pol = make_policy(cfg, ds_meta=meta).eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(folder),
                                         preprocessor_overrides={"device_processor": {"device": "cpu"}})
    rng = np.random.default_rng(0)
    seq = []
    for _ in range(frames):                                      # made-up observations: only sameness is asked
        frame = {}
        for k, f in cfg.input_features.items():
            if k.startswith(v9.IMG):
                frame[k] = rng.integers(0, 256, (f.shape[1], f.shape[2], 3), dtype=np.uint8)
            else:
                frame[k] = rng.normal(0, 30, f.shape).astype(np.float32)
        seq.append(frame)
    outs = []
    for new_call in (False, True):
        pol.reset()
        memo, got = {}, []
        with torch.inference_mode():
            for frame in seq:
                x = prepare_observation_for_inference(dict(frame), torch.device("cpu"), "same", "so101")
                got.append(v9.select_action(pol, pre, post, x, None, memo) if new_call
                           else post(pol.select_action(pre(x))))
        outs.append(torch.stack([g.reshape(-1) for g in got]))
    plans = -(-frames // int(cfg.n_action_steps))
    ok(torch.equal(outs[0], outs[1]) and float(outs[0].std()) > 0,
       f"{frames} frames ({plans} plans of the real model): the new call returns lerobot's own numbers, bit for bit "
       f"(largest difference {float((outs[0] - outs[1]).abs().max()):.1e})")


# ---------------------------------------------------------------------------------------------------------- refuse
def refuse(step5, step7, old):
    import shutil
    import tempfile
    import lerobot.policies  # noqa: F401  (registers the policy types PreTrainedConfig looks up: "act")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.utils.constants import HF_LEROBOT_HOME

    def gate(folder):
        """for_test's answer for a folder: ('marker', spec) / ('none', None) / ('refused', message)."""
        repo = json.loads((pathlib.Path(folder) / "train_config.json").read_text())["dataset"]["repo_id"]
        meta = LeRobotDatasetMetadata(repo, root=HF_LEROBOT_HOME / repo)
        cfg = PreTrainedConfig.from_pretrained(folder)
        try:
            m = v9.for_test(folder, cfg.input_features, meta.features, meta.stats["action"])
        except SystemExit as e:
            return "refused", str(e.code)
        return ("none", None) if m is None else ("marker", m["spec"])

    def copy(folder, marker_from=None, drop=False):
        """A copy of a policy folder's small files (no weights), its marker dropped or replaced."""
        d = pathlib.Path(tempfile.mkdtemp(prefix="v9refuse_"))
        for f in pathlib.Path(folder).iterdir():
            if f.name != "model.safetensors":
                shutil.copy(f, d / f.name)
        if drop:
            (d / v9.MARKER).unlink()
        if marker_from is not None:
            shutil.copy(pathlib.Path(marker_from) / v9.MARKER, d / v9.MARKER)
        return d

    s5, s7 = v9.load_marker(step5)["spec"], v9.load_marker(step7)["spec"]
    cases = [("step 5's save, as saved", step5, ("marker", s5)),
             ("step 7's save, as saved", step7, ("marker", s7)),
             ("a checkpoint from before v9", old, ("none", None)),
             ("step 5's save with its marker deleted", copy(step5, drop=True), ("refused", None)),
             ("step 7's save with its marker deleted", copy(step7, drop=True), ("refused", None)),
             ("step 5's save carrying step 7's marker", copy(step5, marker_from=step7), ("refused", None)),
             ("step 7's save carrying step 5's marker", copy(step7, marker_from=step5), ("refused", None)),
             ("a checkpoint from before v9 carrying step 7's marker", copy(old, marker_from=step7), ("refused", None)),
             ("a checkpoint from before v9 carrying step 5's marker", copy(old, marker_from=step5), ("refused", None))]
    for text, folder, want in cases:
        got = gate(folder)
        good = got[0] == want[0] and (want[1] is None or got[1] == want[1])
        ok(good, f"{text}: {got[0]}" + (f" ({got[1][:110]})" if got[1] else ""))
        if "v9refuse_" in str(folder):
            shutil.rmtree(folder)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("unit")
    p = sub.add_parser("probe")
    p.add_argument("pt", type=pathlib.Path)
    p.add_argument("folder", type=pathlib.Path)
    p.add_argument("--png", type=pathlib.Path, default=None)
    p = sub.add_parser("replay")
    p.add_argument("folder", type=pathlib.Path)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--plays", type=int, nargs="+", default=[50, 100])
    p = sub.add_parser("folders")
    p.add_argument("run", type=pathlib.Path)
    p.add_argument("start", type=pathlib.Path, nargs="?", default=None)
    p = sub.add_parser("same")
    p.add_argument("folder", type=pathlib.Path)
    p = sub.add_parser("refuse")
    p.add_argument("step5", type=pathlib.Path)
    p.add_argument("step7", type=pathlib.Path)
    p.add_argument("old", type=pathlib.Path)
    a = ap.parse_args()
    if a.cmd == "unit":
        unit()
    elif a.cmd == "probe":
        probe(a.pt, a.folder, a.png)
    elif a.cmd == "replay":
        replay(a.folder, a.episode, a.plays)
    elif a.cmd == "same":
        same(a.folder)
    elif a.cmd == "refuse":
        refuse(a.step5, a.step7, a.old)
    else:
        folders(a.run, a.start)
    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED'}: check_v9.py {a.cmd}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
