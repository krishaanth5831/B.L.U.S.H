# Dataset + checkpoint manifest

> **2026-12-20: B.L.U.S.H on the SO-101 is paused, and this table says where everything is.** K7 (verbatim): "ok then
> just do the final housekeeping delete all redundant files, and upload whatever needs to be uploaded to the drive then
> make sure to document everything and organize the drive and then we are done with doing blush on the so101 for now
> and i will pick back up when it feels like its needed". The Hub holds nothing of B.L.U.S.H. Everything is under
> `MyDrive/01 Robotics data (Vinea)/`: its `README - start here (2026-12-20).txt` says what is where (the older
> `README.txt` lists the paths of the 2026-12-03 reorganisation). The laptop copies were deleted on 2026-12-20, each
> only after Colab had checked its Drive copy: the report `Checksums/drive_transfer_2026-12-20_round4/REPORT.json`
> passed all 165 files of the last upload by sha256 and all 563 older Drive copies the deletions relied on (236 read
> back by sha256 again, 327 found at their exact size; each had been read back by sha256 by the round that sent it),
> none failed. The record of the close-out is `outputs/notes/2026-12-20_closeout/README.md`. The dated sections
> further down are the record of earlier days; where they say what the laptop holds, this table replaces them.
>
> | What | On Drive | On the laptop |
> |---|---|---|
> | **The best policy**: v9 step 6, seed 2000, the cool-down's final weights. Play it with `--n-action-steps 25` (its config says 100): 157 of 200 on heldout_v5 + heldout_v7, 145 of 200 on `sim/heldout_v9.jsonl`; a harvest takes a median 13 s of simulator time (start to truss in the crate) | `Policies/blush_act_teacher_v9s5b64_step6_seed2000_cool20k/BEST POLICY - final weights at 10000 updates (play at 25 actions per plan)/` (the plain files, 2026-12-20), and the whole run as a tar in the same folder (2026-12-15) | kept: `outputs/keep/act_teacher_v9s5b64_step6_seed2000_cool20k_010000_final/` |
> | Every other training run, v3 to v9 step 9 | `Policies/blush_act_teacher_<run>/`, one tar per run (2026-12-03 to 2026-12-19) | deleted (step 9's two runs on 2026-12-20, with the best policy's run folder; its final weights stay in `outputs/keep/`) |
> | `blush_sim_teacher_v7_s5` (1,998 episodes, 320x240) | `Datasets/blush_sim_teacher_v7_s5/`, whole (from the Hub, 2026-12-12; equal to the laptop's copy file by file) | `meta/` only (the tests read it) |
> | `blush_sim_teacher_v8_s5` (2,334 episodes, the merged v8 set) | `Datasets/blush_sim_teacher_v8_s5/`, whole (2026-12-06; equal file by file) | `meta/` only |
> | `blush_sim_teacher_v9_s5`, the best policy's training set (v7_s5 + the 400 reset clips, 2,398 episodes) | `Datasets/blush_sim_teacher_v9_s5/`: the 15 files no other folder holds, and `RESTORE.json` | `meta/` only |
> | `blush_sim_teacher_v9_policy_v1_s5`, step 9's training set (v9_s5 + 2,000 of the best policy's runs, 4,398 episodes) | `Datasets/blush_sim_teacher_v9_policy_v1_s5/`: 58 files and `RESTORE.json` | `meta/` only |
> | The 400 reset clips of step 6, in 16 parts | `Datasets/blush_sim_teacher_v9_reset (640x480, ...)` (2026-12-20) and `..._reset_s5 (320x240, ...)` (2026-12-19), tars | deleted 2026-12-20 |
> | Step 9's recording, 2,000 runs of the best policy, in 40 parts | `Datasets/blush_sim_policy_v1 (640x480, ...)` and `..._s5 (320x240, ...)`, tars (2026-12-19) | deleted 2026-12-20 |
> | The two v8 DAgger rounds at 320x240 (640x480 on Drive since 2026-12-03) | `Datasets/blush_sim_teacher_v8s5_straight (...)` and `..._v8s5_dagger (...)`, tars (2026-12-20) | deleted 2026-12-20 |
> | Notes and logs, `outputs/notes/` | `Logs and outputs/blush_notes_2026-12-14/`, `..._2026-12-17_step9/` and `..._2026-12-20_final/`, a tar per notes folder | the write-ups (`.md`) of 32 of the 33 folders (`2026-11-29_drop_autopsy` keeps none); the scripts and tables (`.py`, `.sh`, `.txt`, `.json`, `.csv`) of `2026-12-01_v7_failures`, `2026-12-08_v9_stageA` and every folder from 9 December on (10 folders); 8 small logs of the rates folder (written minutes before their older Drive copy was made, so that copy could not be shown equal). Deleted: everything but the `.md` of the other 23 folders on 2026-12-15, the data and log files of the 10 on 2026-12-20 |
> | The rest of `outputs/`, `~/.cache/blush_sim/` | `Logs and outputs/blush_outputs_2026-12-20/`, tars | deleted 2026-12-20 |
> | `runs/`, the YOLO training data and the other files of this repo that git does not hold | `Logs and outputs/blush_outputs_2026-12-20/repo_files_not_in_git.tar.gz` | kept (Drive has a copy) |
>
> **Rebuilding v9_s5 or step 9's set.** Where Drive is mounted (Colab):
> `python sim/scripts/restore_dataset_from_drive.py --drive /content/drive/MyDrive --dataset blush_sim_teacher_v9_s5 --out /content/blush_sim_teacher_v9_s5`.
> It copies every file named in `RESTORE.json` from the Drive folder that holds its bytes (mostly v8_s5) and checks
> each by sha256. For the laptop, push the result to a private Hub repo from Colab and let lerobot fetch it, or use
> `--map` with downloaded folders. Tested on the laptop on 2026-12-20: both were rebuilt from the round 4 files and
> v8_s5, every file equal. v7_s5 and v8_s5 are plain folders and need no rebuilding.

> **Since 2026-11-30 everything below lives on K7's Google Drive, not the Hub** (K7: "keep v7 on drive, and also put
> all the datasets and training policy checkpoins on the drive and free up the hub"). All 17 `krish5831` repos (14
> datasets, 3 model repos, ~90 GB) were copied to `MyDrive/01 Robotics data (Vinea)/hf_backup_2026-11-30/datasets/<name>` and
> `.../models/<name>` by `sim/colab_hub_to_drive.ipynb`, every file checked read back from Drive against the Hub's own
> size + sha256 / git sha1 (`hf_backup_2026-11-30/REPORT.json`: all 17 pass), then deleted from the Hub. Dataset v7
> and new checkpoints go to Drive. The names and the tables below stay as the record; "on the Hub" now means that
> Drive copy (⚠️ moved on 2026-12-03, see the table just below: `.../Datasets/<name>` and `.../Policies/<run>/`). Evals still work offline: they read `~/.cache/huggingface/lerobot/krish5831/<name>/meta` first.

> **Drive folders since 2026-12-03 18:32** (K7: "unpack those folders and put the files in actual proper folders
> where it is easy to navigate"): `MyDrive/01 Robotics data (Vinea)/` is sorted by what things are, no longer by
> backup day. The notebooks use these paths.
>
> | Folder | What is in it |
> |---|---|
> | `Datasets/<name>` | one folder per dataset. Plain names are the unpacked datasets of the Hub copy above, each with its `<name>.record.json` beside it. Names with `(... tars)` hold tar archives: `blush_sim_teacher_v7_new_episodes (640x480 tars)` (the 600 full-size v7 episodes, ⚠️ their only copy), `blush_sim_teacher_v7_s5 (320x240 tar pieces)` (v7 as trained on, 15 pieces + sha256), `blush_sim_teacher_v7_dagger_trials (tar)`, and since 2026-12-03 evening the two v8 DAgger rounds, 640x480, each with its `MANIFEST.txt` (bytes + sha256, and which episodes to leave out): `blush_sim_teacher_v8_dagger (take 1, not used, tars)` (300 rescues in 12 parts + the two trials, 16 files; the teacher took over the old way, in no training) and `blush_sim_teacher_v8_straight (take 2, in v8, tars)` (336 rescues in 12 parts, 14 files; the 313 plain slide-ins are in `act_teacher_v8s5b64`'s data). ⚠️ The 320x240 copies and the merged v8 training set are not on Drive: they are made again from these parts and `v7_s5` (the take-2 MANIFEST says how) |
> | `Policies/<module>_<run>/` | one folder per training run: the laptop's run folder as a tar, and for `blush_act_teacher_v5b64` / `_v6b64` also the Hub model copy (`blush_sim_act_*`) and, for v5b64, the Colab checkpoints and logs in `colab_run/` |
> | `Sim states/` | the simulator states of the recorded episodes, as tars (2026-11-28 and 2026-12-01) |
> | `Logs and outputs/` | the laptop's `outputs/` and log folders of 2026-12-01, as tars |
> | `Code and notebooks/` | a snapshot of this repo (dev dc04783) and the Colab notebooks of that day |
> | `Checksums/<old backup folder>/` | the file lists of the old backup folders (`REPORT.json`, `MANIFEST.txt`: bytes + sha256; the file names in them did not change), and `drive_reorg_2026-12-03/` with the full list before and after the move |
>
> `README.txt` in that folder holds the old path of everything. Moves only (`sim/colab_drive_reorg.ipynb`): nothing was
> unpacked, copied or deleted, every file kept its Drive id (2,701 files checked by id and size; the 45 moved items
> checked a second time on the Drive page). Old names, for older notes: `hf_backup_2026-11-30/datasets` → `Datasets`,
> `hf_backup_2026-11-30/models` + `blush_training` + the run tars of `laptop_backup_2026-11-29` / `_2026-12-01` →
> `Policies`, `blush_sim_states` → `Sim states`, `My Drive/v7_new_episodes_2026-11-30` →
> `Datasets/blush_sim_teacher_v7_new_episodes (640x480 tars)`.

> **2026-12-04: the Hub is in use again, for the length of one run** (K7's answer that morning: "Hugging Face
> pass-through"). The v8 training on Colab's free T4 (`act_teacher_v8s5b64_t4`, `sim/colab_train_act_v8.ipynb`) reads
> its data from the Hub and saves its checkpoints there, so a stopped session can be restarted without a Drive
> pop-up. Four private repos, all to be copied to Drive and deleted again when the run is over (K7 is asked first):
>
> | Repo | What |
> |---|---|
> | dataset `krish5831/blush_sim_teacher_v8_s5` | the merged v8 training set at 320x240: 2,334 episodes, 1,085,902 frames, 228 files, 35.1 GB. Uploaded from the laptop 09:13-11:26, checked file by file (`hub_datasets.py upload`: "ALL VERIFIED"). ⚠️ Until the copy to Drive, the laptop and the Hub hold its only two copies (copied and checked 2026-12-06, below) |
> | dataset `krish5831/blush_sim_teacher_v8s5_straight_p00` | one small part (28 rescues, 0.3 GB), only for the T4 speed check (`sim/scripts/colab_speedtest.py`) |
> | model `krish5831/blush_sim_act_v8s5b64_t4` | the run's checkpoints (one every 2,500 updates at first, every 1,000 from 3,000 on, each with its training state) |
> | model `krish5831/blush_sim_act_v8s5b64_t4_aux` | the smoke test's two checkpoints and the training logs (pushed every 5 min while they change) |
>
> **2026-12-06: run over, the Hub is empty again.** The run reached 50,000 updates (Colab to 4,000, then Kaggle's free
> GPU). `sim/colab_v8t4_hub_to_drive.ipynb` copied the four repos to Drive and checked every file read back from
> Drive against the Hub's record: **ALL 4 REPOS PASS** (230 + 12 + 548 + 35 files, 67.5 GB; report
> `Checksums/REPORT_v8t4_2026-12-06.json`). Then, on K7's "Yes, delete all 4", the four repos were deleted from the Hub
> (15:20); the account holds no repo. Where the copies are now (under `MyDrive/01 Robotics data (Vinea)/`):
>
> | Was on the Hub | Drive folder (each with `<name>.record.json` beside it) |
> |---|---|
> | dataset `blush_sim_teacher_v8_s5` | `Datasets/blush_sim_teacher_v8_s5` (and still on the laptop, 33 GB) |
> | dataset `blush_sim_teacher_v8s5_straight_p00` | `Datasets/blush_sim_teacher_v8s5_straight_p00` (and on the laptop) |
> | model `blush_sim_act_v8s5b64_t4` | `Policies/blush_act_teacher_v8s5b64_t4/blush_sim_act_v8s5b64_t4` (the laptop keeps the weights of every 5k checkpoint in `outputs/train/act_teacher_v8s5b64_t4/`) |
> | model `blush_sim_act_v8s5b64_t4_aux` | `Policies/blush_act_teacher_v8s5b64_t4/blush_sim_act_v8s5b64_t4_aux` |
>
> **Laptop clean-up the same day** (K7: "free up space on my laptop for things which are already backed up to
> drive"; each group confirmed by K7 before deleting; 66 GB freed). Deleted from the laptop:
> - `~/Desktop/v8_dagger_round_2026-12-03` and `~/Desktop/v8_dagger_straight_2026-12-03` (the 30 tar/manifest files
>   K7 dragged to Drive on 12-03; names and sizes compared with the Drive page,
>   `outputs/notes/2026-12-04_v8_colab/cleanup_drive_check.txt`).
> - The 26 unpacked 640x480 recordings those tars were made from (`blush_sim_teacher_v8_dagger_p00-p11`, `_trial`,
>   `_trial_nobackoff`, `blush_sim_teacher_v8_straight_p00-p11` in the lerobot cache; every file was in its tar with
>   the same size). ⚠️ Drive now holds the only 640x480 copy of both v8 rounds.
> - `blush_sim_teacher_v7_s5`'s `videos/` and `data/` (28.8 GB; on Drive as 15 tar pieces, and the same 1,998
>   episodes are inside `blush_sim_teacher_v8_s5`). Its `meta/` stays on the laptop: the tests of v7 policies read it.
>
> Still on the laptop: `blush_sim_teacher_v8_s5` (33 GB) and the 320x240 parts `blush_sim_teacher_v8s5_*` (7.8 GB,
> not on Drive).

> **2026-12-14: on the laptop only, no other copy yet** (not on the Hub, not on Drive; nothing uploaded without K7's
> yes). Since 2026-12-14 the first row is the best policy so far (K7: "this will be our best policy now").
>
> | What | Where on the laptop | Size |
> |---|---|---|
> | policy: v9 step 6's cool-down, final weights. Play it with `--n-action-steps 25` (its config says 100): 157 of 200 on heldout_v5 + heldout_v7, 145 of 200 on `sim/heldout_v9.jsonl` | `outputs/keep/act_teacher_v9s5b64_step6_seed2000_cool20k_010000_final/` (read-only copy, sha256 in `SHA256SUMS`; the run itself in `outputs/train/act_teacher_v9s5b64_step6_seed2000{,_cool20k}/`) | 198 MB (runs 13 + 4.9 GB) |
> | dataset `blush_sim_teacher_v9_s5`: v7_s5's 1,998 episodes + the 400 reset clips, 2,398 episodes, 1,001,868 frames, 320x240 | lerobot cache, `krish5831/blush_sim_teacher_v9_s5` | 31 GB |
> | the 400 reset clips at the stalk (step 6), 16 parts of 25: `blush_sim_teacher_v9_reset_p00`-`p15` (640x480) and `_s5` (320x240) | lerobot cache, `krish5831/blush_sim_teacher_v9_reset_p*` | 3.5 + 1.5 GB |
>
> The 1,998 v7 episodes inside `blush_sim_teacher_v9_s5` are also on Drive (as `blush_sim_teacher_v7_s5`); the 400 reset
> clips are not, so the laptop holds their only copy.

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
