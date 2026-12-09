#!/usr/bin/env python3
"""train_v9.py: lerobot-train with the v9 changes of sim/v9_inputs.py (plan ranks 5 and 7; K7 2026-12-09: "yea do
step 5, 6, 7"), WITHOUT editing lerobot: it runs lerobot's own train() and hooks three places from outside.
    V9=<spec> python sim/scripts/train_v9.py <the arguments lerobot-train takes>     a training or a cool-down
    python sim/scripts/train_v9.py --resume=true --config_path=<save>/pretrained_model/train_config.json
    python sim/scripts/train_v9.py --offset-stats <dataset repo id>      once per dataset (CPU, about a minute)
train_laptop.sh and cooldown_laptop.sh call it when their V9 variable is set; sim/scripts/gpu_chain.sh resumes a
v9 run through it. The spec is described in sim/v9_inputs.py ("noenv,crop=0.9,clawaug=0,jointnoise=1" = step 5,
"offsets" = step 7).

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
import v9_dataset  # noqa: E402  (imports lerobot's dataset class: about 5 s)
import v9_inputs as v9  # noqa: E402

STATS_DIR = pathlib.Path("outputs/v9_offset_stats")      # under the work folder the training runs in (cwd)
CHUNK = 100                                              # ACT's chunk_size in every B.L.U.S.H recipe (the default)


def stats_file(repo_id, chunk=CHUNK):
    return STATS_DIR / f"{repo_id.replace('/', '__')}__chunk{chunk}.json"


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


def hook_dataset(ds, cfg, settings, spec, start, resume_dir):
    """Hooks 1-3 on the dataset train() is about to use. Returns the marker every saved folder will carry."""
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
    if type(ds) is not v9_dataset.LeRobotDataset:
        sys.exit(f"⚠️ v9: train() built a {type(ds).__name__}, the hooks are written for a plain LeRobotDataset")
    ds._v9 = dict(cams=cams, crop=crop, aug=aug, no_aug=sorted(no_aug), dims=off["dims"] if off else None, units=units)
    ds.__class__ = v9_dataset.V9Dataset
    marker = dict(version=v9.VERSION, spec=spec, settings=settings, dataset=cfg.dataset.repo_id,
                  state_noise_units=None if units is None else [round(float(u), 5) for u in units],
                  offset_stats=None if not off else dict(
                      file=str(stats_file(cfg.dataset.repo_id)), sha256=digest,
                      mean=[float(x) for x in ds.meta.stats[v9.ACTION]["mean"]],
                      std=[float(x) for x in ds.meta.stats[v9.ACTION]["std"]]),
                  lerobot_augmentation="on" if aug is not None else "off", pictures="uint8 (cropped as bytes)",
                  written_by="sim/scripts/train_v9.py")
    print(f"v9: {v9.describe(marker)}", flush=True)
    ins = sorted(pol.input_features) if pol.input_features else "(lerobot takes every dataset feature)"
    print(f"v9: inputs {ins}; "
          f"joint-reading noise in the dataset's units {marker['state_noise_units']}; lerobot's augmentation "
          f"{marker['lerobot_augmentation']} on {[n for n in cams.values() if n not in no_aug]}", flush=True)
    return marker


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
    box = {"marker": None}
    orig_make = lt.make_train_eval_datasets

    def make(cfg):
        ds, ev = orig_make(cfg)
        if ev is not None:
            sys.exit("⚠️ v9: a held-out split of the dataset (eval_split) is not built")
        box["marker"] = hook_dataset(ds, cfg, settings, spec, start, resume_dir)
        return ds, ev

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
                got.append({key: x for key, x in next(it).items() if torch.is_tensor(x)})
            del it
            torch.save({key: torch.cat([g[key] for g in got]) for key in got[0]}, probe)
            print(f"v9: the first {len(got)} batches of the data loader saved to {probe} (smoke tests)", flush=True)
            return dl, ev

        lt.make_dataloaders = loaders
    lt.main()


if __name__ == "__main__":
    main()
