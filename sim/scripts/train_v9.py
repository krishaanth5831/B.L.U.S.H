#!/usr/bin/env python3
"""train_v9.py: lerobot-train with the v9 changes of sim/v9_inputs.py (plan ranks 5 and 7; K7 2026-12-09: "yea do
step 5, 6, 7"), WITHOUT editing lerobot: it runs lerobot's own train() and hooks four places from outside.
    V9=<spec> python sim/scripts/train_v9.py <the arguments lerobot-train takes>     a training or a cool-down
    python sim/scripts/train_v9.py --resume=true --config_path=<save>/pretrained_model/train_config.json
    python sim/scripts/train_v9.py --offset-stats <dataset repo id>      once per dataset (CPU, about a minute)
train_laptop.sh and cooldown_laptop.sh call it when their V9 variable is set; sim/scripts/gpu_chain.sh resumes a
v9 run through it. The spec is described in sim/v9_inputs.py ("noenv,crop=0.9,clawaug=0,jointnoise=1" = step 5,
"offsets" = step 7, "nearstalk=3" = step 6).

The hooks:
  1. the dataset, as train() gets it (lerobot_train.make_train_eval_datasets): lerobot's own augmentation is taken
     off the reader and applied per camera (crop first, none on the claw camera); the joint readings get their
     noise; the labels become offsets. The class of the dataset object is replaced by sim/v9_dataset.V9Dataset,
     because dataset[i] and the data loader's batched __getitems__ are both looked up on the class, and because
     the loader's workers (started with "spawn") must be able to import that class by name.
  2. the policy's inputs: without the six target numbers, set before lerobot builds the policy.
  3. the action statistics the normaliser is built from: the offset statistics of the arm joints (made once by
     --offset-stats with lerobot's own compute_relative_action_stats, kept in outputs/v9_offset_stats/), the jaw's
     column left as the dataset has it. ⚠️ lerobot overwrites a starting checkpoint's statistics with the
     dataset's on every start that is not a resume (lerobot_train.py, "if not cfg.resume"), so a COOL-DOWN needs
     this hook as much as the training does; the hook refuses to start if the starting folder's saved statistics
     are not the ones it is about to put in.
  4. the order the windows are drawn in (spec nearstalk=W, step 6; K7 2026-12-13: "go ahead with step 6 training"):
     the frames within 0.5 s of a close's start (v9_inputs.near_frames, from the stored jaw command) are in every
     pass W times, the others once, through a subclass of lerobot's EpisodeAwareSampler put in its place
     (near_close_sampler)
  5. the outcome mark (spec outcome=D, step 9; K7 2026-12-14: "start step 9"): one more number after the joint
     readings, the mark of the sample's episode from the dataset's mark file (outputs/v9_outcome/<user>__<name>.jsonl
     under the work folder, as the offset statistics; sim/rollouts.py writes it), D of the samples get 0 instead
     (sim/v9_dataset.py). The policy's state input becomes 7 numbers and the normaliser's statistics for the 7th are
     mean 0 / spread 1, so the mark arrives as +1 / -1 / 0. ⚠️ lerobot rebuilds the normaliser from the dataset's
     statistics on every start that is not a resume (hook 3's note), so a cool-down needs this hook too, and the hook
     refuses a start folder whose saved state statistics or mark file differ.
  + every policy folder lerobot saves gets the marker (PreTrainedPolicy._save_pretrained is what both the
     checkpoint and its running-average copy go through).
On a resume the settings come from the marker of the save being resumed, never from the environment.
A start from another policy folder (--policy.path: a cool-down) must carry the same settings as that folder's marker.
V9_PROBE=<file.pt>: also save the first V9_PROBE_N batches (default 8) of the data loader train() builds, as one
batch (smoke tests only: it starts the loader's workers once more). sim/check_v9.py reads it.
"""
import datetime
import hashlib
import json
import os
import pathlib
import sys

import numpy as np
import torch

SIM = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
import rollouts  # noqa: E402  (step 9's mark files)
import v9_dataset  # noqa: E402  (imports lerobot's dataset class: about 5 s)
import v9_inputs as v9  # noqa: E402

STATS_DIR = pathlib.Path("outputs/v9_offset_stats")      # under the work folder the training runs in (cwd)
LABELS_DIR = pathlib.Path(rollouts.LABELS_SUBDIR)        # the same: outputs/v9_outcome
CHUNK = 100                                              # ACT's chunk_size in every B.L.U.S.H recipe (the default)
# hook 5: the 7th number's entries in the normaliser's statistics. Only mean and std are read (ACT normalises STATE
# with MEAN_STD, lerobot configuration_act.py normalization_mapping); the others are set so every key holds 7 numbers.
# Fixed, not measured (Claude's choice, 2026-12-14): measured ones would move "good" with the share of good episodes.
OUTCOME_STATS = {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0, "q01": -1.0, "q10": -1.0, "q50": 0.0, "q90": 1.0,
                 "q99": 1.0}


def stats_file(repo_id, chunk=CHUNK):
    return STATS_DIR / f"{repo_id.replace('/', '__')}__chunk{chunk}.json"


def labels_file(repo_id):
    return LABELS_DIR / rollouts.labels_name(repo_id)


def outcome_state_stats(state_stats, extra):
    """The dataset's statistics of the joint readings with `extra` entries appended per key (OUTCOME_STATS); 'count'
    stays as it is. Exits on a key it does not know (a new lerobot statistic would otherwise be left 6 long)."""
    out = {}
    for k, val in state_stats.items():
        arr = np.asarray(val)
        if k == "count":
            out[k] = val
            continue
        if k not in OUTCOME_STATS or arr.ndim != 1:
            sys.exit(f"⚠️ outcome: the dataset's state statistics hold {k!r} {arr.shape}: not built for it")
        out[k] = np.concatenate([arr.astype(np.float64), np.full(extra, OUTCOME_STATS[k])]).astype(arr.dtype)
    return out


def make_offset_stats(repo_id):
    """Offset statistics of one local dataset, once: mean, spread and quantiles per joint over every full plan of
    CHUNK actions (lerobot's compute_relative_action_stats, the jaw excluded), written to stats_file()."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import compute_relative_action_stats
    from lerobot.utils.constants import HF_LEROBOT_HOME
    root = HF_LEROBOT_HOME / repo_id
    feats = json.loads((root / "meta/info.json").read_text())["features"]
    files = sorted((root / "data").glob("**/*.parquet"))
    tbl = pa.concat_tables([pq.read_table(f, columns=["action", "observation.state", "episode_index", "index"])
                            for f in files]).combine_chunks()
    order = np.argsort(tbl["index"].to_numpy(), kind="stable")
    dim = feats["action"]["shape"][0]
    col = lambda k: tbl[k].chunk(0).flatten().to_numpy(zero_copy_only=False).reshape(-1, dim)[order]  # noqa: E731
    act, state = col("action").astype(np.float32), col("observation.state").astype(np.float32)
    ep = tbl["episode_index"].to_numpy()[order]
    assert (np.diff(tbl["index"].to_numpy()[order]) == 1).all(), "the frames' index column has gaps"
    # a plain dict stands in for the HF dataset: the function only reads these three columns
    st = compute_relative_action_stats({"action": act, "observation.state": state, "episode_index": ep}, feats,
                                       chunk_size=CHUNK, exclude_joints=["gripper"])
    # the mask lerobot built must be the one sim/v9_inputs.py plays back with
    jaw_same = np.allclose(st["max"][5], act[:, 5].max()) and np.allclose(st["min"][5], act[:, 5].min())
    assert jaw_same, "the jaw's column changed: lerobot's exclude_joints did not leave it absolute"
    out = dict(dataset=repo_id, chunk=CHUNK, dims=list(v9.ARM_DIMS), frames=int(len(act)), episodes=int(ep.max()) + 1,
               made=datetime.datetime.now().isoformat(timespec="seconds"),
               how="lerobot.datasets.compute_stats.compute_relative_action_stats, exclude_joints=['gripper']",
               stats={k: np.asarray(x, dtype=np.float64).reshape(-1).tolist() for k, x in st.items()})
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    stats_file(repo_id).write_text(json.dumps(out, indent=1) + "\n")
    absolute = dict(mean=act.mean(0), std=act.std(0))
    print(f"offset statistics of {repo_id}: {len(act)} frames, {out['episodes']} episodes -> {stats_file(repo_id)}")
    print("  joint          absolute mean / spread     offset mean / spread")
    for i, name in enumerate(feats["action"]["names"]):
        print(f"  {name:16s} {absolute['mean'][i]:8.2f} / {absolute['std'][i]:6.2f}      "
              f"{st['mean'][i]:8.2f} / {st['std'][i]:6.2f}" + ("   (absolute: the jaw)" if i == 5 else ""))


def offset_stats_for(repo_id, ds_action_stats):
    """The action statistics a v9 offsets run normalises with: the dataset's own, the arm joints' entries replaced
    by the offset statistics. Returns (statistics dict, the file's sha256)."""
    f = stats_file(repo_id)
    if not f.exists():
        sys.exit(f"⚠️ no offset statistics for {repo_id} ({f}): make them once with\n"
                 f"    python sim/scripts/train_v9.py --offset-stats {repo_id}")
    raw = f.read_bytes()
    rec = json.loads(raw)
    if rec["chunk"] != CHUNK or rec["dims"] != list(v9.ARM_DIMS):
        sys.exit(f"⚠️ {f}: made for chunk {rec['chunk']} / joints {rec['dims']}, this code uses {CHUNK} / "
                 f"{list(v9.ARM_DIMS)}")
    d, out = list(v9.ARM_DIMS), {}
    for k, val in ds_action_stats.items():
        arr = np.array(val, dtype=np.float64, copy=True)
        if k in rec["stats"] and arr.shape == (len(rec["stats"][k]),) and arr.size > max(d):
            arr[d] = np.asarray(rec["stats"][k], dtype=np.float64)[d]      # the jaw's entry stays the dataset's
        out[k] = arr.astype(np.asarray(val).dtype)
    return out, hashlib.sha256(raw).hexdigest()


def near_close_flags(ds):
    """Hook 4's frames: which frames of the dataset train() uses are near a close of the jaw (v9_inputs.near_frames),
    as a bool array over the dataset's frame index (its `index` column, 0 .. total_frames - 1), read from the stored
    parquet files (the action column as stored: the labels hook 3 may change are not what the rule reads)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    files = sorted((pathlib.Path(ds.root) / "data").glob("**/*.parquet"))
    tbl = pa.concat_tables([pq.read_table(f, columns=["action", "episode_index", "index"]) for f in files]).combine_chunks()
    idx = tbl["index"].to_numpy()
    order = np.argsort(idx, kind="stable")
    dim = ds.meta.features["action"]["shape"][0]
    jaw = tbl["action"].chunk(0).flatten().to_numpy(zero_copy_only=False).reshape(-1, dim)[order, v9.JAW]
    ep = tbl["episode_index"].to_numpy()[order]
    if not (idx[order] == np.arange(len(idx))).all() or len(idx) != ds.meta.total_frames:
        sys.exit(f"⚠️ nearstalk: the frames' index column of {ds.root} is not 0 .. {ds.meta.total_frames - 1}")
    return v9.near_frames(jaw, ep)


def hook_dataset(ds, cfg, settings, spec, start, resume_dir, box=None):
    """Hooks 1-4 on the dataset train() is about to use. Returns the marker every saved folder will carry; hook 4's
    frames go into box["near"] for the sampler main() puts in."""
    from lerobot.configs.types import FeatureType
    from lerobot.utils.feature_utils import dataset_to_policy_features
    feats = ds.meta.features
    pol = cfg.policy
    # ---- 2. the policy's inputs
    if settings["drop_env_state"]:
        if v9.OBS_ENV not in feats:
            sys.exit(f"⚠️ noenv: {cfg.dataset.repo_id} has no {v9.OBS_ENV}")
        if not pol.input_features:                 # a fresh training: lerobot would take every dataset feature
            pf = dataset_to_policy_features(feats)
            outs = {k: f for k, f in pf.items() if f.type is FeatureType.ACTION}
            pol.input_features = {k: f for k, f in pf.items() if k not in outs and k != v9.OBS_ENV}
        elif v9.OBS_ENV in pol.input_features:     # a cool-down or a resume: the starting policy's own inputs
            sys.exit("⚠️ noenv: the policy this run starts from takes the target numbers")
    elif pol.input_features and v9.OBS_ENV in feats and v9.OBS_ENV not in pol.input_features:
        sys.exit("⚠️ the policy this run starts from does not take the target numbers, but the spec has no 'noenv'")
    # ---- 1a. the pictures: lerobot's augmentation comes off the reader and is applied per camera (v9_dataset.py)
    if getattr(ds, "_return_uint8", None) is not True:
        sys.exit("⚠️ v9: the training dataset does not hand out byte pictures (return_uint8): the crop at test "
                 "(v9_inputs.centre_crop) is written for bytes, check lerobot's datasets/factory.py")
    aug = ds.image_transforms
    ds.clear_image_transforms()
    cams = {c: c.rsplit(".", 1)[-1] for c in ds.meta.camera_keys}
    crop, no_aug = settings["crop"], set(settings["no_aug_cams"])
    for need in (crop["cams"] if crop else []) + sorted(no_aug):
        if need not in cams.values():
            sys.exit(f"⚠️ the spec names camera {need!r}; {cfg.dataset.repo_id} has {sorted(cams.values())}")
    # ---- 1b. the joint readings
    units = None
    if settings["state_noise_deg"]:
        units = torch.tensor(v9.noise_units(settings["state_noise_deg"]), dtype=torch.float32)
    # ---- 3. the labels and their statistics
    off, digest = settings["offsets"], None
    if off:
        if getattr(pol, "chunk_size", None) != CHUNK:
            sys.exit(f"⚠️ offsets: the policy's chunk is {getattr(pol, 'chunk_size', None)}, the statistics are for "
                     f"{CHUNK}")
        if ds.episodes is not None:
            sys.exit("⚠️ offsets with a subset of the episodes is not built (the statistics cover the whole dataset)")
        new, digest = offset_stats_for(cfg.dataset.repo_id, ds.meta.stats[v9.ACTION])
        ds.meta.stats[v9.ACTION] = new
        src = start or resume_dir
        if src is not None:                        # a cool-down or a resume: its saved statistics must be these
            mean, std = v9.saved_action_stats(src)
            same = lambda x, y: np.allclose(x, y, rtol=1e-5, atol=1e-6)  # noqa: E731  (float32 saved, float64 here)
            if not (same(mean, new["mean"]) and same(std, new["std"])):
                sys.exit(f"⚠️ offsets: the action statistics saved in {src} are not those of "
                         f"{stats_file(cfg.dataset.repo_id)}")
    # ---- 4. the windows near the stalk (training only): which frames; the sampler that draws them is put in by main()
    nc, near_summary = settings.get("near_close"), None
    if nc:
        near, near_summary = near_close_flags(ds)
        near_summary["drawn_share_expected"] = round(v9.drawn_share(near_summary["share"], nc["weight"]), 5)
        if box is None:
            raise RuntimeError("v9: nearstalk needs the box main() passes")
        box["near"] = near
        print(f"v9: near the stalk: {near_summary}", flush=True)
    # ---- 5. the outcome mark (step 9): the marks, the policy's state input one number longer, its statistics
    oc, oc_labels, oc_values = settings.get("outcome"), None, None
    if oc:
        from lerobot.configs.types import PolicyFeature
        src = start or resume_dir
        lab = labels_file(cfg.dataset.repo_id)
        if not lab.exists():
            sys.exit(f"⚠️ outcome: no marks for {cfg.dataset.repo_id} ({lab}, under the work folder): write them with "
                     f"python sim/rollouts.py labels {cfg.dataset.repo_id} <the merged datasets in order>")
        if ds.episodes is not None:
            sys.exit("⚠️ outcome with a subset of the episodes is not built (the marks cover the whole dataset)")
        try:
            oc_values, digest_l, oc_labels = rollouts.read_labels(lab, ds.meta.total_episodes)
        except ValueError as e:
            sys.exit(f"⚠️ outcome: {e}")
        oc_labels = dict(file=str(lab), sha256=digest_l, **oc_labels)
        if src is not None:                        # a cool-down or a resume: the very marks its start trained on
            had = (v9.load_marker(src) or {}).get("outcome_labels") or {}
            if had.get("sha256") != digest_l:
                sys.exit(f"⚠️ outcome: {lab} is not the mark file {src} trained on (sha256 {had.get('sha256')})")
        extra, n_read = int(oc["state_extra"]), int(feats[v9.OBS_STATE]["shape"][0])
        if not pol.input_features:                 # a fresh training without noenv: what lerobot would take
            pf = dataset_to_policy_features(feats)
            pol.input_features = {k: f for k, f in pf.items() if f.type is not FeatureType.ACTION}
        st = pol.input_features[v9.OBS_STATE]
        if src is None:
            if tuple(st.shape) != (n_read,):
                sys.exit(f"⚠️ outcome: a fresh training whose state input is {tuple(st.shape)}, not the dataset's "
                         f"({n_read},)")
            pol.input_features[v9.OBS_STATE] = PolicyFeature(type=st.type, shape=(n_read + extra,))
        elif tuple(st.shape) != (n_read + extra,):
            sys.exit(f"⚠️ outcome: the policy this run starts from takes a state of {tuple(st.shape)}, not "
                     f"({n_read + extra},)")
        new_st = outcome_state_stats(ds.meta.stats[v9.OBS_STATE], extra)
        ds.meta.stats[v9.OBS_STATE] = new_st
        if src is not None:                        # its saved statistics must be the ones lerobot is about to put in
            mean, std = v9.saved_state_stats(src)
            same = lambda x, y: np.allclose(x, y, rtol=1e-5, atol=1e-6)  # noqa: E731  (float32 saved, float64 here)
            if not (same(mean, new_st["mean"]) and same(std, new_st["std"])):
                sys.exit(f"⚠️ outcome: the state statistics saved in {src} are not this dataset's plus the mark's")
        print(f"v9: outcome marks {lab}: {oc_labels['good']} good / {oc_labels['bad']} bad episodes "
              f"({oc_labels['sources']}), {oc['drop']:.0%} dropped to 0 in training; state input "
              f"{tuple(pol.input_features[v9.OBS_STATE].shape)}", flush=True)
    if type(ds) is not v9_dataset.LeRobotDataset:
        sys.exit(f"⚠️ v9: train() built a {type(ds).__name__}, the hooks are written for a plain LeRobotDataset")
    ds._v9 = dict(cams=cams, crop=crop, aug=aug, no_aug=sorted(no_aug), dims=off["dims"] if off else None, units=units)
    if oc:                                         # only when asked: the dict of every other run stays as it was
        ds._v9["outcome"] = dict(values=oc_values, drop=float(oc["drop"]), none=float(oc["values"]["none"]))
    ds.__class__ = v9_dataset.V9Dataset
    marker = dict(version=v9.VERSION, spec=spec, settings=settings, dataset=cfg.dataset.repo_id,
                  near_close_frames=near_summary,
                  state_noise_units=None if units is None else [round(float(u), 5) for u in units],
                  offset_stats=None if not off else dict(
                      file=str(stats_file(cfg.dataset.repo_id)), sha256=digest,
                      mean=[float(x) for x in ds.meta.stats[v9.ACTION]["mean"]],
                      std=[float(x) for x in ds.meta.stats[v9.ACTION]["std"]]),
                  lerobot_augmentation="on" if aug is not None else "off", pictures="uint8 (cropped as bytes)",
                  written_by="sim/scripts/train_v9.py")
    if oc:                                         # only when asked: every other marker keeps its bytes
        marker["outcome_labels"] = oc_labels
    print(f"v9: {v9.describe(marker)}", flush=True)
    ins = sorted(pol.input_features) if pol.input_features else "(lerobot takes every dataset feature)"
    print(f"v9: inputs {ins}; "
          f"joint-reading noise in the dataset's units {marker['state_noise_units']}; lerobot's augmentation "
          f"{marker['lerobot_augmentation']} on {[n for n in cams.values() if n not in no_aug]}", flush=True)
    return marker


def near_close_sampler(base, weight, box):
    """Hook 4: a subclass of lerobot's EpisodeAwareSampler (base) whose every pass holds each window once and each
    window that starts near a close (box["near"], over the dataset's frame index, filled by the dataset hook)
    `weight` times, in an order shuffled by a generator seeded from (seed, pass), as lerobot's own permutation is
    (its _epoch_generator). So, as with lerobot's: every window is seen in a pass, and state_dict / load_state_dict
    (a resume, which lerobot positions from len(sampler)) continue the very same order. A pass is longer than the
    dataset by (weight - 1) x the near windows. ⚠️ Not drawn with replacement (torch's WeightedRandomSampler):
    that would also leave about 29 % of the other windows unseen in a 22,000-update training (1.41 million draws
    over a total weight of about 1.14 million: e^-1.24), a second change beside the weight (worked out 2026-12-13).
    Without shuffle it is lerobot's sampler unchanged.
    sim/check_v9.py near tests it."""
    w = int(weight)
    if w != weight or w < 2:
        raise ValueError(f"v9: nearstalk={weight}: a whole number of 2 or more")

    class NearCloseSampler(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            near = box.get("near")
            if near is None:
                raise RuntimeError("v9: the sampler is built before the dataset hook ran")
            lengths = np.diff(np.r_[0, self._cum_lengths])
            absolute = np.concatenate([np.arange(s, s + n) for s, n in zip(self._starts.tolist(), lengths.tolist())])
            if len(absolute) != self._num_frames or absolute.max() >= len(near):
                raise RuntimeError("v9: the sampler's windows and the near-stalk frames do not line up")
            flags = near[absolute]
            # the positions of one pass: every window once, then each near window w - 1 more times
            self._pass = np.concatenate([np.arange(self._num_frames), np.repeat(np.flatnonzero(flags), w - 1)])
            print(f"v9: sampler: {self._num_frames} windows, {int(flags.sum())} start near a close, each in a pass "
                  f"{w} times: {len(self._pass)} draws a pass, share near {w * flags.sum() / len(self._pass):.4f} "
                  f"(= {v9.drawn_share(float(flags.mean()), w):.4f})", flush=True)

        def _iter_epoch(self, epoch, start_index):
            if not self.shuffle:
                yield from super()._iter_epoch(epoch, start_index)
                return
            order = torch.randperm(len(self._pass), generator=self._epoch_generator(epoch)).numpy()
            for k in range(start_index, len(self._pass)):
                yield self._frame_index(int(self._pass[order[k]]))

        def __len__(self):
            return len(self._pass) if self.shuffle else self._num_frames

    return NearCloseSampler


def main():
    args = sys.argv[1:]
    if args and args[0] == "--offset-stats":
        return make_offset_stats(args[1])
    val = lambda flag: next((a.split("=", 1)[1] for a in args if a.startswith(flag + "=")), None)  # noqa: E731
    resume = (val("--resume") or "").lower() == "true"
    start, env_spec = val("--policy.path"), os.environ.get("V9", "")
    resume_dir = None
    if resume:
        resume_dir = pathlib.Path(val("--config_path") or "").parent
        m = v9.load_marker(resume_dir)
        if m is None:
            sys.exit(f"⚠️ resume: {resume_dir} has no {v9.MARKER}: not a v9 save (resume it with lerobot-train), or "
                     "its marker is lost (then stop: the hooks cannot be rebuilt by guessing)")
        settings, spec = m["settings"], m["spec"]
        if env_spec and v9.parse_spec(env_spec) != settings:
            sys.exit(f"⚠️ resume: V9={env_spec!r} differs from the save's marker ({spec!r})")
    else:
        if not env_spec:
            sys.exit("V9 is empty: nothing for train_v9.py to change, use lerobot-train")
        settings, spec = v9.parse_spec(env_spec), env_spec
        if start is not None:
            m = v9.load_marker(start)
            if m is None or m["settings"] != settings:
                sys.exit("⚠️ a run that starts from a policy folder (a cool-down) must carry that folder's v9 settings: "
                         f"{start} has {'no marker' if m is None else repr(m['spec'])}, this run has {spec!r}")

    import lerobot.scripts.lerobot_train as lt
    from lerobot.policies.pretrained import PreTrainedPolicy
    box = {"marker": None, "near": None}
    orig_make = lt.make_train_eval_datasets

    def make(cfg):
        ds, ev = orig_make(cfg)
        if ev is not None:
            sys.exit("⚠️ v9: a held-out split of the dataset (eval_split) is not built")
        box["marker"] = hook_dataset(ds, cfg, settings, spec, start, resume_dir, box)
        return ds, ev

    if settings.get("near_close"):
        # ---- 4. lerobot_train.make_dataloaders builds its sampler from the name EpisodeAwareSampler in its own module
        # (lerobot_train.py: "All non-streaming (map-style) datasets use EpisodeAwareSampler"), looked up when it runs
        lt.EpisodeAwareSampler = near_close_sampler(lt.EpisodeAwareSampler, settings["near_close"]["weight"], box)

    orig_save = PreTrainedPolicy._save_pretrained

    def save(self, save_directory):
        orig_save(self, save_directory)
        if box["marker"] is None:
            raise RuntimeError("v9: a policy is being saved before the dataset hook ran")
        if (pathlib.Path(save_directory) / "config.json").exists():       # the main process wrote the folder
            v9.write_marker(save_directory, box["marker"])

    lt.make_train_eval_datasets = make
    PreTrainedPolicy._save_pretrained = save
    probe = os.environ.get("V9_PROBE")
    if probe:
        orig_dl = lt.make_dataloaders

        def loaders(*a, **k):
            dl, ev = orig_dl(*a, **k)
            it, got = iter(dl), []
            for _ in range(int(os.environ.get("V9_PROBE_N", "8"))):
                # .clone(): a batch from a worker lives in shared memory held open by one file handle per tensor;
                # 200 batches kept as they came hit "Too many open files" (smoke of 2026-12-13, step 6's probe)
                got.append({key: x.clone() for key, x in next(it).items() if torch.is_tensor(x)})
            del it
            torch.save({key: torch.cat([g[key] for g in got]) for key in got[0]}, probe)
            print(f"v9: the first {len(got)} batches of the data loader saved to {probe} (smoke tests)", flush=True)
            return dl, ev

        lt.make_dataloaders = loaders
    lt.main()


if __name__ == "__main__":
    main()
