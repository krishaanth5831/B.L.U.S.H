# Dataset + checkpoint manifest

> **Since 2026-11-30 everything below lives on K7's Google Drive, not the Hub** (K7: "keep v7 on drive, and also put
> all the datasets and training policy checkpoins on the drive and free up the hub"). All 17 `krish5831` repos (14
> datasets, 3 model repos, ~90 GB) were copied to `MyDrive/01 Robotics data (Vinea)/hf_backup_2026-11-30/datasets/<name>` and
> `.../models/<name>` by `sim/colab_hub_to_drive.ipynb`, every file checked read back from Drive against the Hub's own
> size + sha256 / git sha1 (`hf_backup_2026-11-30/REPORT.json`: all 17 pass), then deleted from the Hub. Dataset v7
> and new checkpoints go to Drive. The names and the tables below stay as the record; "on the Hub" now means that
> Drive folder. Evals still work offline: they read `~/.cache/huggingface/lerobot/krish5831/<name>/meta` first.

> **Drive folders since 2026-11-30 ~22:00** (K7: "organize my google drive properly ... easy to navigate"): the
> robotics data sits in `MyDrive/01 Robotics data (Vinea)/`: `hf_backup_2026-11-30` (datasets + models),
> `blush_training` (Colab checkpoints), `blush_sim_states`, `laptop_backup_2026-11-29`. The notebooks use these paths.

LeRobot datasets (AV1 video) and policy checkpoints are too big for git, so they lived on
the Hugging Face Hub under `krish5831` until 2026-11-30. This file is the record of what exists and
what each one is for. Add a row the day something is made.

No local copies are kept (K7, 2026-11-16): everything is on the Hub, private; lerobot fetches what a script needs
into `~/.cache/huggingface/lerobot/krish5831/<name>/`.

## Naming (K7, 2026-11-16: "a strict and good naming convention which makes sense for all these data sets")

`krish5831/<module>_<world>_<source>_v<N>[_<subset>][_<YYYYMMDDhhmm>]`

| Field | Values |
|---|---|
| module | `blush`, `shear`, `arm` (an SO-101 test that belongs to no module) |
| world | `sim`, `real` |
| source | `teacher` (closed-loop scripted teacher), `scripted` (open-loop scripted expert), `teleop` (a human on the leader arm) |
| vN | the version of that source: teacher v3, the v2 truss planner, camera rig v1 / v2 |
| subset | only for a partial or special set: `pilot`, `onelayout`, `onerow`, `markercup`, ... |
| time | only for one-off real recordings: when the recording started |

All repos are private and carry a short card naming what they are and their former name.

## All datasets (2026-11-28)

| Repo | Former name | Episodes | Cameras | What |
|---|---|---|---|---|
| `blush_sim_teacher_v3` | | 610 (525 cuts, 85 holds) | base + claw | Step 2 of the post-mortem ladder: teacher v3, half with DART noise, seeds 9300000 to 9722070 |
| `blush_sim_teacher_v3_pilot` | | 5 | base + claw | Teacher v3 pilot |
| `blush_sim_teacher_v3_onelayout` | `blush_sim_teacher_onelayout_v1` | 50 | base + claw | Step 1: one layout (seed 9100009), all noisy |
| `blush_sim_teacher_v3_finisher_pilot` | | 10 (3951 frames) | base + claw | Last-stage finisher pilot (2026-11-16): the step-3 ACT policy approaches, teacher v3 takes over 20-50 mm from the cue's cut point (`rejoin`, its normal plan unchanged) and finishes; recorded from the hand-over on, kept only if the whole scene judged clean (`eval_truss.py --record`). Seeds 9890000 to 9890027; the finisher's range is 9800000 to 9899999 |
| `blush_sim_teacher_v3_finisher` | | 201 (78357 frames) | base + claw | The last-stage finisher's dataset (2026-11-17), same recipe as its pilot (ACT 100k approaches, teacher v3 takes over at 20-50 mm, recorded from the hand-over, whole scene judged clean). Recorded at dev 0fba9b1, before the `add_self_check` leak fix (160bbbd, no plan changes); merged from 33 parts with `merge_parts.py`. Seeds from 9800000, 9830000, 9860000 and 9870000 + 500 j, all inside 9800000 to 9899999 |
| `blush_sim_teacher_v5` | | 800 (736 cuts, 64 holds; 383877 frames) | base + claw | Teacher v5 in the 23 x 28 crate world (2026-11-19): 355 episodes with DART noise, `--retries 6`, the post-mortem's strain filter; recorded at dev 2efd61b in 32 parts of 25 and merged with `merge_parts.py`. Teacher v5 solves 163 of 200 untouched gate scenes; only passing episodes are kept. Seeds 10000000 + 1000 P + k, P = 0 to 31 |
| `blush_sim_teacher_v6` | | 1398 (1274 cuts, 124 holds; 664809 frames) | high + low + claw (rig `trio`) | Dataset v6 (`sim/README.md`, "Dataset v6"): v5's 800 episodes with their pictures re-made for the new cameras (799: v5 episode 353 does not rebuild on MuJoCo 4.0.1) + 599 new, more varied ones (600 recorded 2026-11-27, one taken out on K7's word 2026-11-28); teacher v5, world `crate23`. H.264, every frame stored by itself (qp 23), with a picture gate file (`meta/picture_gate.jsonl`); 51.3 GB. Merged from 57 parts with `merge_parts.py`; every episode's scene, part and zone in `sim/seed_plan_v6/episodes.jsonl`. On the Hub only (2026-11-28) |
| `blush_sim_scripted_v2` | `blush_sim_truss_v2` | 200 | base + claw | The v2 scripted truss planner (random RRT routes, 25 % misses), seeds from 7600000; SmolVLA era |
| `shear_sim_teacher_v3` | | 600 (540 cuts, 60 holds) | base + claw | S.H.E.A.R step 2 |
| `shear_sim_teacher_v3_onerow` | `shear_sim_teacher_onerow_v1` | 50 | base + claw | S.H.E.A.R step 1, row 910057 |
| `shear_sim_scripted_v1` | | 200 | base + claw | S.H.E.A.R's v1 scripted expert; SmolVLA era |
| `arm_real_teleop_v1_markercup_202609202013` | `marker_test_20260920_201308` | | | Real SO-101, leader-arm teleop: the marker into the cup, camera rig v1 |
| `arm_real_teleop_v1_markercup_202609202136` | `marker_test_20260920_213650` | | | The same |
| `arm_real_teleop_v2_markercup_202609202219` | `marker_test_new_camera_setup_20260920_221944` | 5 | claw | The same, new camera rig (v2) |

⚠️ Renamed on the Hub (`blush_sim_scripted_v2`, the three `arm_*`) redirect from their old names. Uploaded fresh under
the new name (`*_onelayout`, `*_onerow`) do not: checkpoints trained on the old names (`act_teacher_onelayout_v1`)
find their dataset only under the new one.

Watch an episode (a window per camera): `lerobot-dataset-viz --repo-id krish5831/blush_sim_teacher_v3 --episode-index 0`

Deleted:
- 2026-11-08: `blush_sim_truss_v1` (birdseye + claw, 200 scripted + 100 DAgger, local + Hub), its backup,
  `blush_sim_truss_v1_pilot`, `blush_sim_truss_v2_pilot`.
- Single-fruit picking, replaced by trusses: `blush_sim_scripted_v0` (2026-10-28), `blush_sim_scripted_v1`
  (200 episodes, local + Hub, 2026-11-03) and its local copy `blush_sim_scripted_v1_box`.

## Real demonstration datasets

| Hub repo | Date | Episodes | Cells | Recorded with | Notes |
|---|---|---|---|---|---|
| | | | | | |

⚠️ Don't mix in `krish5831/tissues_into_box_20260928_195253`. It was recorded with
`use_degrees=true` on raw ttyACM ports.

## Policies

Sim policies train into `outputs/train/<run>/` (local, gitignored; `sim/scripts/train_sim.sh`
names the run). Add a row here when one is pushed or evaluated with `sim/eval_truss.py`.

None on the Hub. Local only, in `outputs/train/`: `act_teacher_onelayout_v1` (post-mortem step 1),
`act_teacher_v3` (step 3) and `act_teacher_v5` (ACT on `blush_sim_teacher_v5`, under a post-mortem since
2026-11-20); their results are in `sim/README.md` ("Teacher pipeline"). Every earlier B.L.U.S.H policy
(single-fruit ACT runs, SmolVLA LoRA / expert v1 / v2, and `act_truss_v1`, stopped before its first checkpoint) was
deleted locally and on the Hub on 2026-11-08.

| Hub repo | Type | Trained on | Steps | Where trained | Eval result (`plan/eval_trials.csv`) |
|---|---|---|---|---|---|
| | | | | | |

## Rollout / eval datasets

| Hub repo | Policy + checkpoint | Trials | Notes |
|---|---|---|---|
| | | | |
