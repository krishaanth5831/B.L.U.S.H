# B.L.U.S.H (Berry Localization Using Selective Harvesting)

Vinea's harvest module, built on an SO-101 leader/follower arm pair. The arm looks at a cherry tomato vine,
decides what is ready, harvests it into a crate and leaves everything else on the vine.

What it harvests changed on 2026-11-03 (K7): from **single ripe fruits** to **whole trusses**. One close of the
jaw cuts the truss's stalk with blades at the fingertips, spring pads hold it, and the arm carries the whole truss
to the crate. The truss work runs in the MuJoCo sim ([`sim/`](sim/)) so far. The ripeness gate, the real-rig scripts
in `harvest/` and the real-rig diagram below still describe single-fruit picking.

Everything for that lives here: the ripeness model and its data, the picking policy and its recording plan, the
sim, the eval logs, and the test-rig CAD.

Source-available, not open source: see [License](#license).

## Status (2026-11-22; the policy row 2026-12-14; paused since 2026-12-20)

**Paused since 2026-12-20.** K7: "we are done with doing blush on the so101 for now and i will pick back up when it
feels like its needed". Nothing runs until then. Where to start again: [Resuming B.L.U.S.H](#resuming-blush).

| Part | State |
|---|---|
| Sim: truss scenes, cut-and-hold fingers, scripted teacher | ✅ working; the teacher alone solves 86 of 100 held-out scenes on MuJoCo 3.8.1, 87 on 4.0.1 |
| Sim datasets | ✅ teacher datasets v3 to v9 and step 9's recording, on Google Drive (the Hub holds none); where each one is: [`harvest/datasets.md`](harvest/datasets.md) |
| Picking policy (ACT, trained in the sim) | Best so far (K7, 2026-12-14): v9 step 6's cool-down, final weights, re-planning every 25 actions (`--n-action-steps 25`; its saved config says 100): 157 of 200 on heldout_v5 + heldout_v7 and 145 of 200 on 200 new scenes (`sim/heldout_v9.jsonl`), policy alone, success = part of the truss in the crate. One training; on Google Drive and in `outputs/keep/`. A harvest takes a median 13 s of simulator time, start to truss in the crate. The story from v1 to v9: [`paper/`](paper/index.html) |
| Simulator | MuJoCo 4.0.1 since 2026-11-21 (env `lerobot-mj4`); everything before that ran on 3.8.1 |
| Ripeness gate (YOLO, real camera) | pretrained on public data only; no own claw-camera frames captured yet ([`ripeness/`](ripeness/README.md)) |
| Real-rig recording / rollout scripts | written, **not yet run on the real arm** ([`harvest/`](harvest/README.md)) |
| Cut-and-hold fingers | sim only; no printable CAD yet. The printable fin-ray gripper is for single fruit |
| Test rig | wooden pipe-rail rig for two arms, designed ([`hardware/greenhouse/pipe_rail_rig/`](hardware/greenhouse/pipe_rail_rig/README.md)) |

## Resuming B.L.U.S.H

Where things stood on 2026-12-20, when K7 paused the work:

- **The best policy** is v9 step 6's cool-down, final weights (one training, seed 2000), played at 25 actions per plan:
  157 of 200 on heldout_v5 + heldout_v7 and 145 of 200 on the 200 new scenes of `sim/heldout_v9.jsonl`. Watch it
  harvest one scene (a MuJoCo window; from `sim/` in `lerobot-mj4`):

  ```bash
  python eval_truss.py ../outputs/keep/act_teacher_v9s5b64_step6_seed2000_cool20k_010000_final/pretrained_model \
      --no-dr --no-yolo --world crate23 --layout-rig base --start-guard --clip-actions --img-scale 0.5 \
      --n-action-steps 25 --seeds-from heldout_v9.jsonl --scenes 1
  ```

  With `--headless --scenes 200 --log-dir <folder>` the same line is the 200-scene test.
- **The story and the numbers:** the paper ([`paper/`](paper/index.html), v1 to v9) and the report
  ([`reports/Policy generalisation and recovery.md`](reports/Policy%20generalisation%20and%20recovery.md)). The
  report's table "What we still don't know, and the cheapest test for each" lists the open questions.
- **Stage D stopped before anything was built.** Two questions of 2026-12-19 lapsed with the pause: a short GPU probe
  of how large a Diffusion Policy trains on the laptop, and whether to build rank 9's small RL correction at the
  close (at most 8 of 200 scenes to win on the old lists and 21 on the new list). No re-pick is built (K7,
  2026-12-19).
- **The data is on Google Drive**, not on the laptop: [`harvest/datasets.md`](harvest/datasets.md) has the table and
  the command that rebuilds a dataset from Drive. Since 2026-12-20 the laptop keeps only the best policy
  (`outputs/keep/`), each dataset's `meta/`, the notes' write-ups (and the scripts of 10 of the 33 notes folders),
  `runs/` and the files git holds; the
  rest was deleted after Colab read every Drive copy back and checked it. The one-scene command above, run with
  `--headless` on the processor, gave the same result before and after the deletions (success, truss in the crate at
  12.3 s).
- Nothing trains, records or runs on Colab or Kaggle without K7's go.

## Setup

Linux laptop, conda (miniforge). Three envs, because they pin different torch / opencv / MuJoCo versions:

| Env | For |
|---|---|
| `lerobot-mj4` | the sim, recording, training, rollout. lerobot (editable checkout) + MuJoCo **4.0.1** (never 4.0.0, it has a solver bug) |
| `lerobot` | MuJoCo 3.8.1. Only for the v5 post-mortem scripts in `sim/scripts/postmortem_v5/`. Don't upgrade it in place |
| `ripeness` | YOLO (ultralytics) for the ripeness gate and the sim's YOLO worker |

How `lerobot-mj4` was made on the laptop (a clone of the `lerobot` env, which has lerobot installed editable from
`~/Desktop/personal_projects/github/lerobot`):

```bash
conda create -n lerobot-mj4 --clone lerobot
conda activate lerobot-mj4
pip uninstall -y mujoco && pip install mujoco==4.0.1    # the 4.0 release notes ask for the uninstall first
pip install -e sim/plugin                               # registers --robot.type=so101_mujoco for every lerobot command
sim/fetch_so101.sh                                      # SO-101 MJCF + meshes into sim/assets/so101 (gitignored)
conda env create -f envs/ripeness.yml                   # the ripeness env
```

The real arms are addressed by `/dev/serial/by-id/...` and calibration ids `follower_white` / `leader_black`, all in
[`config/hardware.env`](config/hardware.env). Several sim checks read `follower_white.json` from lerobot's
calibration folder (`~/.cache/huggingface/lerobot/calibration/robots/so_follower/`).

## Watch it

Every line opens a MuJoCo window. Run from `sim/` in `lerobot-mj4`:

```bash
conda activate lerobot-mj4 && cd sim
python view_scene.py --cams              # a truss scene + the two policy cameras; move the arm with the Control sliders
python check_truss_cut.py --windowed     # one stalk across the fingertips: close, cut, then shake it
python generate_truss.py --dry --watch --seed-start 200007 --episodes 1   # the scripted arm harvests one truss
python check_teacher.py solve --scenes 1 --seed-start 9100003 --watch     # the teacher does one scene
```

With the real leader arm plugged in, it drives the sim arm (nothing is recorded):

```bash
python view_scene.py --leader --cams     # from sim/
sim/scripts/teleop_sim.sh                # from the repo root: lerobot-teleoperate, MuJoCo window + rerun viewer
```

A trained policy in the sim, and everything else: [`sim/README.md`](sim/README.md#watch-it).

## Checks

```bash
~/miniforge3/envs/lerobot-mj4/bin/ruff check .   # lint, whole repo (ruff.toml); 0 findings expected
cd sim
python check_tomato_release.py   # fruit tethers hang, release above threshold, fall free
python check_scene.py            # unit mapping, truss layouts, full scene, cameras (needs follower_white.json)
python check_truss_cut.py        # the blades cut 3-5 mm stalks and the pads hold the truss while shaking
python check_plugin.py           # the plugin through lerobot: features, timing, an AV1 episode, rerun (--no-yolo skips the YOLO pass)
DRYRUN=1 scripts/train_sim.sh act-smoke   # any sim/scripts wrapper: print the lerobot command instead of running it
```

Each check prints PASS/FAIL per line and writes nothing to the repo. Known failures on MuJoCo 4.0.1 (2026-11-22):
`check_scene.py`'s gripper line (the calibration's open stop is 116.8°, the MJCF's 117.6°) and `check_truss_cut.py`'s
5 mm stalk under the violent shake (it pulls about 5 % harder on 4.0.1); `check_plugin.py`'s timing lines depend on
machine load and often fail on the truss scene. Details in [`sim/README.md`](sim/README.md#checks).
There is no pytest suite.

## The real-rig pipeline (planned, single-fruit era)

```
birdseye cam ──► ripeness gate SELECTS (YOLO, recall-tuned) ──► target box
                 unripe / turning / ripe / not_tomato              │  none → skip, log it
                                                                   ▼
             target box drawn onto the birdseye frames (overlay, fixed for the episode)
                                                                   │
claw + birdseye (with overlay) + joint state ──► picking policy (ACT; π0.5 planned)
                                                                   │
claw cam ──► ripeness gate CONFIRMS just before the close ─────────┤
             (precision-tuned)   not ripe → abort, log claw_veto   ▼
                                                             fruit in crate
                                                                   │
                                                                   ▼
                                                        logs/harvest_log.csv
```

The gate decides **whether** to pick and the policy decides **how**. They are trained, tested and debugged
separately, so a policy mistake can never turn into picking a green fruit. In the sim the same split holds for
trusses: a truss YOLO (`sim/yolo_truss/`) picks the ready truss and its cut point on the first frame, and the
policy gets that box and cut point as numbers.

## Layout

| Folder | What's in it |
|---|---|
| [`config/`](config/) | Shared hardware facts: arm ports, calibration ids, camera indices, codec. Every script reads these. |
| [`ripeness/`](ripeness/) | **Ripeness gate.** Capture, labelling guide, own claw-camera data, split-by-session build, YOLO training, threshold eval, `pick_target()`. |
| [`harvest/`](harvest/) | **Real-rig picking pipeline.** Episode plan, record / train / rollout scripts, the Hub dataset manifest, gated harvest loop, eval logs. |
| [`sim/`](sim/) | **MuJoCo sim.** The SO-101 as a lerobot robot plugin, truss scenes, scripted expert and teacher, episode generator, DAgger, policy eval, training recipes, post-mortem diagnostics. |
| [`hardware/`](hardware/) | The pipe-rail test rig (current), the earlier printed and laser-cut greenhouses, the fin-ray end effector, camera mounts. |
| [`envs/`](envs/) | Conda env file for the ripeness model. |

## Where the data lives

| Data | Where | Why |
|---|---|---|
| Own claw-camera frames + YOLO labels + 6-stage sidecar (none captured yet) | **this repo**, `ripeness/data/` | A few hundred JPGs, so plain git copes |
| Frozen test split | **this repo**, `ripeness/data/splits.yaml` | Must never change once made |
| Released ripeness weights (a few MB) + results | **this repo**, `ripeness/models/` | Small, and they need to be versioned with the data they came from |
| Public pretraining sets (Laboro, Mendeley, tomatOD) | local only, gitignored, `ripeness/data/public/` | Two are non-commercial. The repo holds the download notes, not the images. |
| LeRobot episode datasets (video), sim and real | **Google Drive**, `MyDrive/01 Robotics data (Vinea)/Datasets/`, listed in [`harvest/datasets.md`](harvest/datasets.md) (the Hub only as a pass-through for one run or one transfer); lerobot's cache `~/.cache/huggingface/lerobot/krish5831/` keeps each dataset's `meta/`, which the tests read | Gigabytes of video. GitHub rejects files over 100 MB. |
| Policy checkpoints | Drive, `Policies/<run>/` (each run as a tar); new runs train into `outputs/train/` (local, gitignored); the best policy is also in `outputs/keep/` | Same reason |
| Training runs, eval logs, notes (`runs/`, `outputs/`), sim attempt and state logs (`~/.cache/blush_sim/`) | local, gitignored; copied to Drive `Logs and outputs/` at each clean-up (the last on 2026-12-20) | Scratch |

⚠️ Git LFS is not installed on the laptop. If the claw-camera data outgrows plain git, install `git-lfs` and move
`ripeness/data/raw/**` to LFS then. Don't do it half-way.

## Branches

- **`dev`**: work in progress. Push here.
- **`main`**: final, working code only. It's protected: no direct pushes, even for admins. Changes land by PR from
  `dev`, and only the owner merges.

## Order of work

From the vault's BLUSH roadmap (`03 Projects/Vinea/08 Modules/BLUSH/`). Each step's "done when" gates the next one.

1. Picking end effector + test rig: [`hardware/end_effector/`](hardware/end_effector/), [`hardware/greenhouse/`](hardware/greenhouse/)
2. Ripeness gate: [`ripeness/`](ripeness/)
3. Record picking episodes: [`harvest/`](harvest/) on the real rig; teacher episodes in [`sim/`](sim/) (dataset v5 done)
4. ACT, trained on the laptop. In the sim: `act_teacher_v5` trained, post-mortem in progress before the next
   dataset; SmolVLA was tried and removed on 2026-11-08
5. The original plan's π0.5 fine-tune from `lerobot/pi05_base` (rented GPU or the hosted π API, since the
   laptop's 6 GB GPU can't run it). Not started
6. Gated end-to-end runs, success and false-pick rate measured

## License

Copyright (c) 2026 Krishaanth Ramaraj. Source-available under the [PolyForm Strict License 1.0.0](LICENSE): you may
read and run it for noncommercial purposes, but not change or redistribute it. Commercial use, modification or
redistribution needs a separate written license. Third-party files keep their own licenses (see
[`sim/NOTICE.md`](sim/NOTICE.md) and `hardware/end_effector/finray/stock/NOTICE.md`).
