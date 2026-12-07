# Local post-mortem of the B.L.U.S.H ACT runs on the v6, v7 and v8 data (project's own files only)

Written 2026-12-07 from the repo's notes, reports, configs, logs, eval jsonl, traces and simulator code. No web
sources. Paths are relative to the repo root `vinea-so101/B.L.U.S.H/` unless they start with `~` or `memory/`
(= `~/.claude/projects/-home-krishaanth/memory/`). "Computed here" marks counts I made myself from the cited logs
(read-only Python); everything else is copied from the cited file. "Inferred" marks my reading, not a measurement.
The Kaggle v7 36k/34k/37k/33k results were still running when this was written and are NOT included.

## A) Timeline: what each run changed, what it scored, and what each change bought

### Takeaway
Across seven runs on the v6, v7 and v8 data, nothing beat the first v7 laptop run's 20k checkpoint (122 of 200). The changes were: 600 extra episodes at 320x240, dropping 211 back-off rescues, a cool-down with EMA, adding 313 slide-in rescues, a real batch of 64 with fp16, and training to 50k. Each moved the 200-scene total by about 0 to −23. The only scores above 122 (Kaggle v7 35k: 128) were picked on 25 of the 200 scenes and fall back to level on the other 175. Every change mostly swapped one failure bucket for another.

### Cited Findings

**Sources and method.**
- Recipes come from each run's `outputs/train/<run>/checkpoints/last/pretrained_model/train_config.json`.
- 25-, 100- and 200-scene numbers come from the summary rows of `outputs/eval/*.jsonl` and the notes' `logs*/` folders.
- Buckets were computed here with the rule of `sim/scripts/fail_buckets.py`:
  - **ok:** success.
  - **closed off:** not cut, `aim_close` set.
  - **never closed:** not cut, no `aim_close`.
  - **spoiled:** cut, part in the crate, but a fruit came off or another truss was cut.
  - **lost at cut:** `held_05s` false.
  - **lost later:** everything else.
- `held_05s` means the stalk was within 25 mm of the jaw throughout the 0.5 s after the cut (`CleanCut.HELD_MM` in `sim/eval_truss.py` L282-310).
- Half-row split: cut point x ≥ 300 mm counts as "by the crate" (far).
- Epochs = updates × 64 / training frames. This matches the logs' `epch` field; e.g. v7 T4 "step 30,552, epoch 2.04" in `outputs/notes/2026-12-06_v7_kaggle/README.md`.
- ⚠️ Laptop checkpoint folders are LOOP steps. 2×32 is accumulated per update, so `040000` = 20k updates (`sim/scripts/train_laptop.sh` L17-28, `ACCUM=2`). The configs show `batch_size 32, steps 40000`.

**A1. Recipes**

All runs share these settings (computed here from the configs):
- ACT with ResNet-18 (ImageNet weights).
- `chunk_size` 100 and `n_action_steps` 100.
- `n_obs_steps` 1 (no history).
- KL 10, dim 512, 4 encoder layers and 1 decoder layer.
- AdamW with weight decay 1e-4 and grad clip 10.
- lr 3e-5, backbone lr 3e-5.
- dropout 0.0, seed 1000.
- `eval_split` 0.0 and `eval_steps` 0.
- Inputs: `observation.state`, the high, low and claw images, and `observation.environment_state`.
- Image augmentation on: 6 transforms, 3 per sample (details in D).
- MEAN_STD normalisation.

| Run | Data (episodes / frames) | Pictures | Batch per update | LR schedule | Precision | Updates trained | EMA | Resumes | Source |
|---|---|---|---|---|---|---|---|---|---|
| `act_teacher_v6b64` | `blush_sim_teacher_v6`: 1,398 / 664,809 (799 re-made v5 + 600 new; 124 nothing-ripe holds) | 640x480 | 64 real (Colab A100, 12 workers) | constant 3e-5 (`scheduler: null`) | fp32 (`mixed_precision: "no"`) | planned 50k; ended at ~33.0k when Colab units ran out; checkpoints 5k-30k | off | none before 30k | config; `memory/project_blush_v6.md` L26-48 |
| `act_teacher_v7s5b64` (laptop) | `blush_sim_teacher_v7_s5`: 1,998 / 957,095 = v6 + 300 wobble + 300 DAgger, shrunk to 320x240 | 320x240 | 2×32 accumulated | constant 3e-5 | fp32 | 20k (40k loop) | off | OOM at loop 28,456; resumed from loop 20000 with a decoder cache of 50 ("the resumed run's loss matched the first run's exactly") | config; `memory/project_blush_v7.md` L439-446 |
| `act_teacher_v7nobackoff_s5b64` (step 1) | v7_s5 minus 211 back-off rescues (`exclude_episodes` 211): 1,787 / 867,389; normaliser = v7_s5's | 320x240 | 2×32 | constant 3e-5 | fp32 | 20k | off | resumed at loop 20000 (12G cap kill) and at 30000 (decoder leak) | config; `outputs/notes/2026-12-02_v8_step1/README.md` |
| `act_teacher_v7s5b64_cool` (step 3) | v7_s5, all 1,998, starting from v7 20k weights | 320x240 | 2×32 (batch 32, 10k loop) | cosine 3e-5 → 0 over 5k updates, no warm-up | fp32 | +5k from v7 20k | on (`pretrained_model_ema` tested) | none | config; `outputs/notes/2026-12-02_v8_step3/README.md` |
| `act_teacher_v8s5b64` (laptop) | `blush_sim_teacher_v8_s5` 2,334 / 1,085,902 minus 234 excluded = 2,100 / 986,609 (step 1's 1,787 + 313 straight slide-in rescues). Normaliser from the merged set, **including** the excluded episodes | 320x240 | 2×32 | constant 3e-5 | fp32 | 20k | off | none (17:04-22:57 straight) | config; `outputs/notes/2026-12-03_v8_train/README.md` |
| `act_teacher_v8s5b64_t4` | the same 2,100 / 986,609 | 320x240 | 64 real (one T4) | constant 3e-5 | **fp16** | 50k | off | Colab sessions ended by the usage limit at ~3,436 and 4,952 (resumed from 002500, then 004000). Kaggle session from 4,000 to 45,461, resumed from 045000 | config; `outputs/notes/2026-12-04_v8_colab/README.md` |
| `act_teacher_v7s5b64_t4` | v7_s5, all 1,998 / 957,095 | 320x240 | 64 real (one T4) | constant 3e-5 | **fp16** | 50k | off | Kaggle session 1 to step 41,355, resumed from 041000 | config; `outputs/notes/2026-12-06_v7_kaggle/README.md` |

**A2. Results per checkpoint**

- Policy only, world crate23, layout rig base, start guard + clip, 100 actions per plan, `--no-dr`.
- Success = part of the truss in the crate.
- 25 = the first 25 scenes of `heldout_v5`. 100 = all of `heldout_v5`. 200 = `heldout_v5` + `heldout_v7`.
- Laptop v7 and v8 are tested with `--img-scale 0.5`.

| Run | Checkpoint (updates) | Epochs | 25 | 100 | 200 | Source |
|---|---|---|---|---|---|---|
| v6b64 | 5k | 0.48 | 7 | 25 | | `outputs/eval/act_teacher_v6b64_005000_20261201_141921_*` (25); `..._20261129_172106_*` (100) |
| v6b64 | 10k | 0.96 | 7 | 36 | | `..._010000_20261201_142935_*`; `..._20261129_171836_*` |
| v6b64 | 15k | 1.44 | 9 | 48 | | `..._015000_20261201_143024_*`; `..._20261129_171336_*` |
| v6b64 | **20k** | **1.93** | 16 | **57** | **116** (57 + 59) | `..._020000_20261129_162636_*`; `outputs/notes/2026-12-01_v7_failures/logs/new100_v6b64/` |
| v6b64 | 25k | 2.41 | 9 | 40 | | `..._025000_20261129_162734_*` |
| v6b64 | 30k | 2.89 | 4 | 30 | | `..._030000_20261129_162704_*` |
| v7 laptop | 5k | 0.33 | 13 | | | `outputs/notes/2026-12-01_all_evals/RESULTS.md` |
| v7 laptop | 10k | 0.67 | 15 | 52 | | `outputs/eval/act_teacher_v7s5b64_020000_20261201_071601_*` |
| v7 laptop | 15k | 1.00 | 8 | 22 | | `..._030000_20261201_111044_*` |
| v7 laptop | **20k** | **1.34** | 23 (22 within the 100-scene run) | **62** (traced rerun 60) | **122** (62 + 60) | `..._040000_20261201_124142_*`; `reports/Where v7 fails and the v8 plan.md` |
| step 1 (no back-off) | 10k / 15k / 20k | 0.74 / 1.11 / 1.48 | 13 / 11 / 18 | 49 / 42 / **61** | **116** (61 + 55); 113 at 25 per plan | `outputs/eval/act_teacher_v7nobackoff_s5b64_0[234]0000_*`; `outputs/notes/2026-12-02_v8_step1/README.md` |
| cool-down (EMA) | v7 20k + 5k | 1.34 + 0.33 | | 55 | **116** (55 + 61) | `outputs/notes/2026-12-02_v8_step3/README.md`, `ema_table.md` |
| v8 laptop | 10k / 15k / 20k | 0.65 / 0.97 / 1.30 | 15 / 5 / 17 | 47 / 26 / **52** | **99** (52 + 47); 61 at 25 per plan | `outputs/eval/act_teacher_v8s5b64_0[234]0000_*`; `outputs/notes/2026-12-03_v8_train/README.md` |
| v8 T4 | 5k / 10k / 15k / 20k | 0.32 / 0.65 / 0.97 / 1.30 | 9 / 12 / 17 / 16 | | | `outputs/eval/act_teacher_v8s5b64_t4_0*` |
| v8 T4 | 25k | 1.62 | 18 | 51 | | same; `outputs/notes/2026-12-04_v8_colab/README.md` |
| v8 T4 | 30k | 1.95 | **21** | 53 | 113 (53 + 60) | same |
| v8 T4 | 35k | 2.27 | 17 | **55** | **118** (55 + 63) | same |
| v8 T4 | 40k / 45k / 50k | 2.59 / 2.92 / 3.24 | 12 / 16 / 15 | | | same |
| v7 T4 | 5k / 10k / 15k / 20k / 25k | 0.33 / 0.67 / 1.00 / 1.34 / 1.67 | 6 / 12 / 13 / 17 / 12 | | | `outputs/eval/act_teacher_v7s5b64_t4_0*`; `outputs/notes/2026-12-06_v7_kaggle/README.md` |
| v7 T4 | 30k | 2.01 | 17 | 38 | 82 (38 + 44) | same |
| v7 T4 | **35k** | **2.34** | **20** | **69** | **128** (69 + 59) | same |
| v7 T4 | 40k | 2.67 | 10 | 36 | 76 (36 + 40) | same |
| v7 T4 | 45k | 3.01 | 12 | | | same |
| v7 T4 | 50k | 3.34 | 9 | 29 | 67 (29 + 38) | same |

**A3. What each change bought or cost.** All comparisons are on 200 scenes with an exact sign test on the discordant scenes, unless a row says otherwise.

| Change | Comparison | Result | Where the failures moved | Source |
|---|---|---|---|---|
| v6 → v7 data (+300 wobble, +300 DAgger) and 640 → 320x240 | v7 20k vs v6b64 20k | 122 vs 116; only v7 43, only v6b64 37; p 0.58 | v7 misses the stalk less (never cut 20 vs 29 on `heldout_v7`) and loses more at the cut (11 vs 5). Over 200 scenes, computed here: closed off 37 vs 55, lost at cut 23 vs 10 | `reports/Where v7 fails and the v8 plan.md` "100 new scenes"; computed here from the logs in the A2 table |
| Remove the 211 back-off rescues (step 1) | step 1 20k vs v7 20k | 116 vs 122 at 100 per plan (p 0.55). At 25 per plan: 113 vs 94 (p 0.05); scenes that never close: 6 vs 45 | Hesitation gone. At 100 per plan, closed beside the stalk 59 vs 37 (28 with the stalk >6 mm short vs 2); lost at the cut 9 vs 23 | `outputs/notes/2026-12-02_v8_step1/README.md` |
| Cool-down: +5k updates, cosine to 0, EMA, final EMA tested | cool vs v7 20k | 116 vs 122; 32 vs 38; p 0.55 | Closer aim (closest median 5.0 / 4.3 mm vs 9.1); lost at the cut 30 vs 23 | `outputs/notes/2026-12-02_v8_step3/README.md` |
| + 313 straight slide-in rescues (v8 laptop) | v8 20k vs v7 20k / vs step 1 | 99 vs 122 (24 vs 47, p 0.01); vs step 1 116 (30 vs 47, p 0.07) | Far half 19/90 (v7 37, step 1 34). Lost at the cut 27, 25 of them in the far half | `outputs/notes/2026-12-03_v8_train/README.md` |
| Real batch 64 + fp16 + up to 50k on v8 data | v8 T4 35k vs v8 laptop 20k / vs v7 20k | 118 vs 99 (48 vs 29, p 0.04), all of the gain on `heldout_v7` (63 vs 47, p 0.017). vs v7: 118 vs 122 (35 vs 39, p 0.73) | At 20k updates the T4 run scored 16/25 vs the laptop's 17/25, so whether batch or length helped is "NOT shown" | `outputs/notes/2026-12-04_v8_colab/README.md` (12-06 15:35 corrections) |
| v7 data to 50k, real 64, fp16 (Kaggle) | v7 T4 35k vs v7 20k | 128 vs 122 (33 vs 27, p 0.52). On the 175 scenes not used to pick 35k: 107 vs 100 (30 vs 23, p 0.41) | 35k cut 167, held after the first closing 127 (v7 20k: 163, 111). 40k = 76 and 50k = 67, both clearly worse | `outputs/notes/2026-12-06_v7_kaggle/README.md` |

- **Noise floor.** A re-run of v7 20k on `heldout_v5` gave the same answer in 94 of 100 scenes. On a v6b64 20k rerun, 13 scenes differed. Source: `reports/Where v7 fails and the v8 plan.md` "Same policy, same scene"; `memory/project_blush_v6.md` L54.
- **Teacher baseline.** The held-out lists only contain scenes the teacher's dry run solved. On fresh seeds the teacher (the old setup) solves 143/180 = 79 %. Sources: `memory/project_blush_v6.md` L230 (the 143/180) and `reports/Where v7 fails and the v8 plan.md` (the lists' recipe).

### Inferences
- Within these runs, the recipe knobs that were changed one at a time made no difference that 200 scenes can detect. The knobs were data mix, cool-down/EMA, batch, precision and length. The one exception is v8 laptop vs v7, which is worse. The checkpoint picked carries more variance (82 → 128 → 76 between checkpoints 5k apart) than any single change carried.
- 320x240 cost nothing measurable against 640x480 (v7 vs v6b64). But a 640-trained policy fed 320-quality pictures fell from 57 to 38 (`memory/project_blush_v7.md` L60-61). So the encoder does use fine detail when it is trained on it.

### Gaps
- One training seed per recipe. Seed-to-seed spread is not measured for any run, so "v8 laptop worse than v7" cannot be separated from run variance (the readout itself flags this in `outputs/notes/2026-12-03_v8_train/README.md`).
- v6b64 has no 200-scene test at checkpoints other than 20k, and no 35k+ checkpoint exists.
- Laptop runs stop at 20k, so their peaks are censored.

## B) "More steps never helps": success vs checkpoint, loss at the same steps, and what grows late

### Takeaway
The runs behave differently past their best checkpoint:
- **v6b64** slides steadily after 20k (1.93 epochs): 57 → 40 → 30 of 100.
- **v7 T4** shows a narrow spike, not a peak followed by a collapse. 30k (2.01 epochs) = 82, 35k = 128, 40k = 76, 50k = 67 of 200. At 30k the failure mix is already the same as at 40k.
- **v8 T4** has 100- and 200-scene tests only up to 35k, so its 40k "dip" rests on 25 scenes.
- The **laptop runs** stop at their 20k best.

Throughout, the training loss falls smoothly, and no validation loss was ever logged.

The buckets that are large at the bad checkpoints are "cut, then lost within 0.5 s" and "closed beside the stalk, short of or within 6 mm of the blade". Both are consistent with the jaw stopping a few mm short, toward the fingertips, and closing there. 50k adds fewer holds after the first closing (55 vs 127 at 35k) and more cuts on a later closing (34 vs 17).

Resume is ruled out for the 35k → 40k drop. fp16 is not needed for a slide (v6b64 slid in fp32), but it was never isolated. Constant LR is not shown to be the cause.

### Cited Findings

**B1. Success vs training loss (raw logs).**
- Loss column = the mean of the logged `loss:` values with update number in (c − 1000, c], update = `epch` × frames / 64 (computed here).
- Logs: `outputs/train_act_teacher_v7s5b64.log`, `..._v7nobackoff_s5b64.log`, `..._v8s5b64.log`, `..._v7s5b64_cool.log`.
- T4 logs: `~/.cache/huggingface/hub/models--krish5831--blush_sim_act_{v7,v8}s5b64_t4_aux/snapshots/*/logs/train_*.log`.
- v6b64: `research_notes/Truss grip and carry research/act_teacher_v6b64_train_log.tsv`.
- Every logged lr in every non-cool run is `3.0e-05`.

| Run | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k |
|---|---|---|---|---|---|---|---|---|---|---|
| v6b64: loss / success on 100 | 0.135 / 25 | 0.099 / 36 | 0.079 / 48 | 0.067 / **57** | 0.060 / 40 | 0.055 / 30 | (ended at ~33k, loss 0.052) | | | |
| v7 laptop: loss / 100 | 0.142 / – | 0.110 / 52 | 0.092 / 22 | 0.079 / **62** | | | | | | |
| step 1: loss / 100 | 0.142 / – | 0.107 / 49 | 0.089 / 42 | 0.078 / **61** | | | | | | |
| v8 laptop: loss / 100 | 0.142 / – | 0.110 / 47 | 0.092 / 26 | 0.081 / **52** | | | | | | |
| v8 T4: loss / 25 (100) | 0.144 / 9 | 0.112 / 12 | 0.095 / 17 | 0.083 / 16 | 0.074 / 18 (51) | 0.069 / **21** (53) | 0.064 / 17 (**55**) | 0.060 / 12 | 0.056 / 16 | 0.053 / 15 |
| v7 T4: loss / 25 (100; 200) | 0.143 / 6 | 0.111 / 12 | 0.093 / 13 | 0.081 / 17 | 0.073 / 12 | 0.068 / 17 (38; 82) | 0.062 / **20** (**69; 128**) | 0.059 / 10 (36; 76) | 0.055 / 12 | 0.052 / 9 (29; 67) |

- **Cool-down.** First logged loss 0.103 (loop 200, lr 3.0e-5), last 0.056 (lr 9.8e-09), against v7 20k's last line of 0.079. Success: 116 vs 122. Source: `outputs/train_act_teacher_v7s5b64_cool.log`, raw lines.
- The v7 and v8 laptop window means coincide at 5k-15k. The raw lines differ (e.g. v7 loop 10K: 0.136 / 0.142 / 0.136 / 0.148; v8: 0.142 / 0.138 / 0.135 / 0.135), so the match is a rounding coincidence (computed here).
- **No validation loss was ever logged.**
  - Every config has `"eval_split": 0.0, "eval_steps": 0`.
  - `grep eval_loss` over the four laptop training logs gives 0 matches; no T4 log matches either.
  - LeRobot supports it: `~/Desktop/personal_projects/github/lerobot/src/lerobot/configs/train.py` L146 "Compute eval loss on held-out episodes every N steps … Requires eval_split > 0".
  - Kaggle notes: "the training loss shows none of it" (`outputs/notes/2026-12-06_v7_kaggle/README.md` 11:40).

**B2. Peaks in updates vs epochs.**
- v6b64: peaks at 20k = 1.93 epochs, then 25k (2.41) 40 and 30k (2.89) 30. 20k vs 30k: 35 vs 12, p 0.001 (`memory/project_blush_v6.md` L47).
- v7 T4: peaks at 35k = 2.34 epochs. 30k (2.01) = 82/200, 40k (2.67) = 76/200, 50k (3.34) = 67/200. vs 35k: 30k p 7e-7, 40k p 9e-8, 50k p 3.5e-9 (`outputs/notes/2026-12-06_v7_kaggle/README.md`).
- v8 T4: best on 100 scenes at 35k = 2.27 (55); best on 25 scenes at 30k = 1.95 (21). The 25-scene score falls to 12 at 40k (2.59), then 16 and 15 at 45k and 50k.
- The laptop runs (v7, step 1, v8) end at 20k (1.30-1.48 epochs), each at its best tested checkpoint. Their peak is censored.
- All three laptop runs dip at 15k (≈ 1.0-1.1 epochs) on 100 scenes: 22, 42, 26. On the same 25 scenes, the T4 runs at 15k do not dip (v7 T4 13 vs v7 laptop 8; v8 T4 17 vs v8 laptop 5). Tables above.
- Older run for contrast: `act_teacher_v5b64` (v5 data) peaked at 45k (47/100) on a recipe with "warmup 2k, floor 3e-6", i.e. a decaying LR. RESULTS.md: "every long run peaks mid-way (v3/v5b64 45k, v6b64 20k) then slides". Sources: `memory/project_colab_training.md` L86-87; `outputs/notes/2026-12-01_all_evals/RESULTS.md`; `memory/project_blush_v7.md` L83.
  - The report puts v5b64 at "17 passes by 100k" (`reports/Harvest policy failures and fixes.md`). That makes 45k about 7.7 passes; inferred from those two numbers.

**B3. Which failure buckets grow late (computed here, `fail_buckets.py` rule).**

| Run / checkpoint (scenes) | ok | cut | first closing + held 0.5 s | closed beside the stalk | lost at the cut | lost later | spoiled | closed beside: short z < −6 / within ±6 / past z > 6 mm | lost at cut: median `aim_cut` z (mm) | cut on a LATER closing | near half ok / 110 | far half ok / 90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v7 laptop 20k (200) | 122 | 163 | 111 | 37 | 23 | 5 | 13 | 2 / 13 / 22 | −5.1 | 25 | 85 | 37 |
| v7 T4 30k (200) | 82 | 144 | 81 | 56 | 42 | 8 | 12 | 23 / 18 / 15 | −8.0 | 21 | 56 | 26 |
| v7 T4 35k (200) | 128 | 167 | 127 | 33 | 15 | 8 | 16 | 14 / 5 / 14 | −6.6 | 17 | 81 | 47 |
| v7 T4 40k (200) | 76 | 144 | 82 | 56 | 48 | 9 | 11 | 27 / 27 / 2 | −5.3 | 19 | 50 | 26 |
| v7 T4 50k (200) | 67 | 133 | 55 | 67 | 54 | 6 | 6 | 27 / 35 / 5 | −8.7 | 34 | 32 | 35 |
| v8 T4 30k (200) | 113 | 160 | 110 | 40 | 29 | 5 | 13 | 13 / 15 / 12 | −5.3 | 17 | 79 | 34 |
| v8 T4 35k (200) | 118 | 164 | 110 | 36 | 26 | 7 | 13 | 8 / 13 / 15 | −6.0 | 26 | 86 | 32 |

- The Kaggle numbers above reproduce the notes: 50k "cuts 133/200 … first closing + held 55 (35k 127, v7 111)"; 40k "cut 144, held after the first closing 82" (`outputs/notes/2026-12-06_v7_kaggle/README.md`).
- **40k shows the same pattern as 50k:** lost at the cut 48 and closed beside the stalk 56, against 15 and 33 at 35k.
- The closes beside the stalk move from "past" to "short / within", and the losses gather in the near half (lost at the cut near / far: 35k 6/9, 40k 33/15, 50k 38/16; computed here).

| v6b64 on `heldout_v5` (100, new rule) | ok | closed beside | lost at the cut | lost later | spoiled |
|---|---|---|---|---|---|
| 5k | 25 | 57 | 5 | 3 | 10 |
| 10k | 36 | 33 | 17 | 6 | 8 |
| 15k | 48 | 36 | 8 | 3 | 5 |
| 20k | 57 | 26 | 5 | 2 | 10 |
| 25k | 40 | 25 | 24 | 2 | 9 |
| 30k | 30 | 25 | 37 | 3 | 5 |

- Computed here from the 11-29 16:26-17:21 logs, the only v6b64 100-scene runs scored with the part-in-crate rule. The 11-29 11:51 runs predate the rule; their summaries have no `success_rule`.
- The report on the same run: "The decline after 20k is almost entirely 'lost at the cut', 7 → 24 → 37", "cuts on a second closing … 6, 4, 8 and 15". Traced 30k rerun: "the stalk sat a median 8.2 mm short of the blade … in 27 of the 35 it had already stopped moving". Source: `reports/Harvest policy failures and fixes.md` header and "Longer training adds shallow closings".

**B4. What happens at and after the cut when the truss is lost.**
- The Kaggle 40k and 50k runs are **untraced**: `run_200.sh` passes no `--trace`. For them only the row fields above exist:
  - `held_05s` false;
  - `aim_cut` z −5.3 / −8.7 mm (the stalk toward the fingertips);
  - more cuts on a later closing (34 at 50k vs 17 at 35k).
- Traced analogues, computed here with `drop_autopsy.py`'s thresholds: stalk > 30 mm from the jaw for 0.5 s = gone; gone within 1 s of the cut = lost at the cut.
  - Files: `outputs/notes/2026-12-01_v7_failures/traces/{trace_v5,new100}_w*.jsonl` (v7 laptop 20k), `2026-12-02_v8_step3/traces/ema_*` (cool), `2026-12-03_v8_train/traces/v7_w*` (v8 laptop, `heldout_v7`), `2026-12-02_v8_step1/traces/v7_w*` (step 1, `heldout_v7`), `2026-11-29_day1/traces/trace{20k,30k}_w*` (v6b64).

| Traced run | lost at the cut (n) | jaw command already shut (< 10) when the stalk left | median time cut → gone | pad contacts at the cut frame (median), lost vs held | 0.5-2 s after the cut: lost vs held |
|---|---|---|---|---|---|
| v7 laptop 20k (both lists) | 23 | 23 / 23 | 0.06-0.07 s | 0-2 vs 2 | gripper 1.0 vs 1.0; pad contacts 0 vs 5; pad force 0.00 vs 4.66 N |
| cool | 31 | 28 / 31 | 0.06-0.07 s | 0-1 vs 2 | gripper 1.0 vs 1.0; pads 0 vs 5; 0.00 vs 4.69 N |
| v8 laptop (`heldout_v7`) | 15 | 15 / 15 | 0.03 s | 0 vs 2 | 1.0 vs 1.0; 0 vs 5; 0.00 vs 4.51 N |
| v6b64 30k | 38 | 38 / 38 | 0.04 s | 0 vs 2 | 1.0 vs 1.0; 0 vs 4; 0.00 vs 4.99 N |

- So in every traced loss at the cut **the jaw does not re-open.** The truss falls out of a shut jaw within 1 s of the cut; the median gap is 0.03-0.07 s.
  - Definition: the loss time is the first frame of a run of at least 0.5 s with the stalk more than 30 mm from the jaw.
  - In most trace sets the pads have 0 contacts at the cut frame (median). The exception is v7 laptop 20k on `heldout_v7`, with a median of 2.
  - The report's video replays of v6b64 20k put such falls at "0.1-1.0 s after the cut with the jaw still shut".
  - It is not a slip during the carry: losses more than 1 s after the cut are almost all the normal release over the crate. For v7 20k, the fruit was over the crate when the stalk left in 65/67 and 65/68.
  - Earlier evidence agrees: in the v5 post-mortem, "only 5 of the 51 trusses lost at the cut had both pads pressing the stalk before the blade went through" (`reports/Harvest policy failures and fixes.md`).
- Whether the truss was "knocked" was not measured in these traces.

**B5. Recipe items vs the local evidence.**

| Recipe item | Evidence | Verdict |
|---|---|---|
| Resume | "40k was trained wholly in session 1, so the collapse happened between 35k and 40k, before the 41k restart: not the resume" (`outputs/notes/2026-12-06_v7_kaggle/README.md` 10:44). The v8 T4 dip at 40k (21 → 12 on 25 scenes) also falls inside Kaggle session 1 (4,000 → 45,461; `outputs/notes/2026-12-04_v8_colab/README.md`) | Tested: not the cause |
| fp16 | v6b64 was fp32 (`mixed_precision: "no"`) and slid after 20k (57 → 40 → 30). The first fp16 log line shows `grdn:inf` (scaler warm-up), then normal values | Not the cause of the slide in general. fp16 vs fp32 at equal settings is never compared: at 20k updates v7 T4 scored 17/25 vs v7 laptop 22/25, but batch accumulation differs too |
| Constant LR 3e-5, no EMA | v5b64 had a decaying LR (warm-up 2k, floor 3e-6) and still peaked mid-way and slid. The cool-down (decay + EMA) from v7 20k lowered the loss 0.079 → 0.056 with no success gain (116 vs 122). Blends of 15k + 20k (49 vs 62, p 0.02) and of v6b64 15-25k (53 vs 57) did worse | Partly tested. The cool-down started from 20k, BEFORE any collapse, with a fresh optimiser state (first loss 0.103 vs 0.079), and only its final EMA was tested. No run decays the LR through the 35k → 40k window |
| Dropout 0 | Every v6-v8 config has `dropout 0.0`. v5b64's dropout is described as 0.1 by the report (`reports/Harvest policy failures and fixes.md`, "dropout 0.1 and cosine decay … also slid"); not verified here | Untested |
| Training length / overfitting | Best checkpoints at 1.93-2.34 epochs; v6b64 slides monotonically after it. But v7 T4 30k (2.01 epochs) is as bad as 40k, so the v7 T4 curve is a spike. Training loss falls smoothly through all of it; no validation loss | Consistent with overfitting and equally with checkpoint wandering; untested (no held-out loss, no pass@k repeats, one seed) |

### Inferences
- **v6b64 25-30k and v7 T4 30k / 40k / 50k fail in the same way in the row fields:** many losses at the cut with the stalk −5 to −9 mm toward the fingertips, and closes beside the stalk short or within 6 mm. The traced v6b64 30k shows the physical mechanism: the approach settles short, the blade cuts before the pads hold, and the truss drops from a shut jaw. For the T4 checkpoints that mechanism is inferred, because they are untraced.
- **For v7 T4, 35k is the exception rather than the end of a rise.** 30k looks like 40k, so "it gets worse after ~2.3 epochs" is not cleanly separable from "the weights wander and 35k was a lucky one". The peaks line up better in epochs (1.93-2.34) than in updates (20k vs 35k), but n is small and the laptop runs are censored.
- **What is distinct at 50k:**
  - near-half success falls to 32/110 (35k 81; 40k 50; v7 laptop 20k 85), while the far half stays 26-47 across 30k-50k;
  - holds after the first closing fall to 55;
  - cuts on a later closing double to 34.

  So the late damage sits mostly in the near half, where v7 20k was strong. That argues against camera geometry as the cause of this particular failure (inferred).
- Training loss is uninformative for checkpoint choice here: every run's loss falls monotonically while success swings by 40-60 scenes out of 200.

### Gaps
- No traces for any Kaggle checkpoint, so the post-cut mechanism at T4 40k/50k is inferred from the v6b64 30k and laptop 20k traces.
- No held-out (validation) loss and no loss restricted to near-close frames, for any run.
- No repeated runs per scene (pass@k) at 35k vs 40k.
- No second seed of any recipe.
- 33k/34k/36k/37k results for the v7 T4 run were pending at writing.

## C) Recovery: drops, re-grasps, what the teacher and the data show, and what the policy can perceive

### Takeaway
No B.L.U.S.H policy ever goes back for a dropped truss. In traced runs, after a loss at the cut the policy carries an empty jaw to the crate and opens it there: 110 of 119 traced losses open first over the crate. In 60 of the 119 the jaw closes again later. In 37 of those 60 it does so within 60 mm of the original cut pose, where the truss used to hang, with the fallen stalk 92-313 mm away. It never closes with the fallen stalk within 40 mm. This is expected: no demonstration contains a drop, let alone a recovery. Nothing the policy is given changes when the truss falls:
- the jaw reading is the same 1.0 whether or not the stalk is in the jaw;
- `environment_state` and the drawn box are frozen at the start frame;
- the policy sees one frame and then plays 100 actions blind.

### Cited Findings

**C1. Drops in the eval logs (computed here).**
- Lost at the cut, per 200 scenes: v6b64 20k 10, v7 20k 23, step 1 9, cool 30, v8 laptop 27, v8 T4 30k/35k 29/26, v7 T4 30/35/40/50k 42/15/48/54.
- Lost later (held 0.5 s, not delivered): 3-9 in every run (B3 table).
- So the carry is rarely where trusses are lost. The report: "After a clean cut, carrying and releasing rarely fail: 4 trusses lost later" (`reports/Where v7 fails and the v8 plan.md` "In short").

**C2. Does the policy try to re-grasp? (traced runs, computed here)**

| Traced run | lost at the cut | first jaw opening afterwards happens over the crate (±30 mm of its outline) | jaw back within 40 mm of the fallen stalk > 1 s after the loss | a later closing with the stalk < 40 mm | later closing near the ORIGINAL cut pose (< 60 mm), t ≈ 21-42 s; stalk then 92-313 mm away |
|---|---|---|---|---|---|
| v7 laptop 20k (`heldout_v5` + `heldout_v7`) | 23 | 22 (1 never opens) | 0 | 0 | 9 of 13 second closings |
| cool (both lists) | 31 | 27 | 0 | 0 | 13 of 14 |
| v8 laptop (`heldout_v7`) | 15 | 15 | 0 | 0 | 4 of 5 |
| step 1 (`heldout_v7`) | 5 | 5 | 0 | 0 | 1 of 2 |
| v6b64 30k (`heldout_v5`) | 38 | 34 (3 never open) | 2 | 0 | 8 of 24 |
| v6b64 20k (`heldout_v5`) | 7 | 7 | 0 | 0 | 2 of 2 |

- The first opening comes a median of about 7-8 s after the cut (e.g. v7 20k: 4.2-8.4 s, v8 laptop: 6.1-8.8 s). That is the teacher's usual cut-to-release time: the release over the crate, played on an empty jaw.
- No second closing happened within 150 mm (xy) of the crate centre, or within 60 mm of the start pose.
- "Re-grasp" in the sense of closing again exists only BEFORE the cut: cuts made on a later closing number 13-34 per 200 (B3).
- Teacher-side rescue after a cut was tried and failed: "Takeovers after the cut never worked (0 of 55 over act_teacher_v5's 17 checkpoints) … the truss had left the jaw within 0.5 s … and lay on the table" (`sim/rescue.py` docstring).

**C3. Does the scripted teacher ever demonstrate re-picking a dropped truss? No.**
- `sim/truss_teacher.py` header: "No random speed, holds … and no deliberate misses". It has no re-grasp, re-pick or abort-and-retry leg.
  - Its legs are fixed: to_standoff, approach, slide_in, (wobble/align), settle_at_stalk, close_cut, squeeze, retreat, to_crate, …, return (`_build_legs` L1446-1490).
  - `rejoin()` / `resync()` re-enter the planned path from a state the teacher did not drive to (DAgger), "keeping the start-frame plan's cut". The cut is planned on the start frame, "where the stalk hangs again once the arm has let go of it" (L1732-1740). So a fallen truss is not modelled.
  - One comment notes "the way home ignores the dropped truss" (L250).
- Retries exist only at the plan level, in unrecorded dry runs: `generate_truss.py --retries` gives "a scene whose dry run fails … the teacher's next plan" (L112-123). The recording is a second pass of a plan that passed. If the recording pass fails, it is discarded ("recording differs from the dry run", L766-768).
- The keep rule (`judge`) requires: "the target truss was cut and lies whole in the crate; … no fruit came off … the arm is back at the start pose" (`generate_truss.py` L20-24). A recorded drop is therefore impossible.
- The "miss + recovery" mix (`MISS_SHARE = 0.25`, "first close SHORT of the stalk, open, back off and go in again") is assigned by `miss = not a.teacher and …` (L644). It never applies to teacher datasets, only to the old v2 planner sets (`blush_sim_truss_v1/v2`).
- DAgger gate (`sim/rescue.py`): "Not rescued: a wrong truss cut or fruit off …, a truss dropped outside the crate."
  - Kept rescues by trigger, computed here from the part logs' `rescue_why` and `recorded`:
    - v7 (`outputs/notes/2026-11-29_v7/logs/dagger/`): stuck 184, harm 82, pre-close 36. Of the 302 rows, 300 are in the dataset.
    - v8 straight (`outputs/notes/2026-12-03_v8_dagger_straight/logs/`): waited 219, stuck 110, harm 6, pre-close 1.
  - Rescues handed over after the cut: **0 of 302 and 0 of 336** (`cut_t` < `handoff_t` in none).

**C4. Does any dataset episode contain a drop followed by recovery? No (computed here).**
- From `~/.cache/huggingface/lerobot/krish5831/blush_sim_teacher_v8_s5/data/chunk-000/file-000.parquet` (all 2,334 episodes = v6 1,398 + wobble 300 + v7 DAgger 300 + v8 straight 336), counting closings as the action's jaw label crossing from ≥ 20 to < 20:
  - episodes with more than one closing: **0** in every group;
  - episodes with no closing: 124 (all in the v6 part, = its 124 nothing-ripe holds).
- Re-open-then-close pattern: 78 v7 DAgger rescues and 1 v8 rescue begin with the jaw label below 20 and re-open before their single close. In 50 v7 and 46 v8 rescues the first label is more than 5 units above the measured jaw.
  - These are pre-cut re-closes from a half-closed jaw, not post-drop recoveries.
- Wobble episodes: held offset at the stalk, then line up, then one close ("the label is CONSTANT through each hold, the arm 3-4 norm units off", `memory/project_blush_v7.md` L48). Pre-cut only.

**C5. What `observation.environment_state` holds.**
- `ENV_NAMES = ["box_cx", "box_cy", "box_w", "box_h", "cut_u", "cut_v"]` (`sim/truss_target.py` L33): the target truss's box and cut point in image coordinates of the rig's first fixed camera ("high"), from the sim's segmentation.
- In the plugin, `_set_views` runs once on the start frame, and `env_state()` returns that `_view` (`sim/plugin/lerobot_robot_so101_mujoco/so101_mujoco.py` L486-510).
- The generator computes `env = robot.env_state()` once per recording pass and writes it into every frame (`generate_truss.py` L739, L756). The eval does the same (`env = robot.env_state()` at scene start, L1005).
- In the meta of `blush_sim_teacher_v7_s5` and `v8_s5`, per-episode max − min of all 6 dims is **0.0 in every episode** (v6, wobble, DAgger and v8 rescue ranges; computed here). Episode std reaches 0.004 only as a stats artefact.
- So it is a privileged start-frame cue: true-box geometry, not live truss state. It cannot reveal a drop.
- The cue test on v6b64 20k found the numbers ignored. Shifting only the numbers by 30 px moved the jaw a median −0.1 mm, while shifting the drawn box moved it 14 % of the cue's move (`outputs/notes/2026-11-29_day2/cue_follow.txt`; `memory/project_blush_v6.md` L66-67). Not re-tested on v7 or v8 policies.

**C6. `observation.state` and the jaw.**
- `observation.state` is 6-D: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.pos` (`meta/info.json` of v7_s5). The jaw is included.
- In the traces, 0.5-2 s after the cut, `gripper` reads a median 1.0 whether the truss is held or lost (C2, B4). So the jaw reading carries no drop signal.
- The signals that do separate held from lost are `pad_contacts` (5 vs 0) and `pad_force_n` (≈ 4.5-5.0 N vs 0.00). Neither is a policy input.
- `n_obs_steps` is 1, so the policy has no memory of having held anything. It re-reads the cameras once every 100 frames (3.3 s) and plays the chunk open-loop (`reports/Where v7 fails and the v8 plan.md`).

**C7. What the cameras see after a drop.**
- In the trio rig, the two fixed cameras ("high", "low") get the start-frame box and cross drawn on every frame; "The claw frame stays clean" (`so101_mujoco.py` `_observation_base` docstring, L444-447). After a drop, both fixed views still show the green box where the truss hung.
- The claw camera is wrist-mounted (`sim/cameras.py`, `"claw": "arm/claw"`). It looks along the open fingers at the stalk: frame `outputs/notes/2026-12-01_v7_failures/frames/s07_9970000_close.jpg`, left panel.
- No frame after a drop was kept. The `video8` set had one lost-at-cut scene (9970014), but its frames were not saved and the videos were deleted (`outputs/notes/2026-12-01_v7_failures/README.md`).
- So what the claw view shows after a drop is not documented (inferred: shut, empty fingers with no stalk between them).

### Inferences
- What the policy does after a drop is the demonstrated phase sequence: carry, open over the crate, come back toward the frozen target region and close again. It is driven by the frozen cue and the arm pose, not by the truss.
- To perceive the drop, the policy needs at least one input that changes when the truss leaves. Candidates (inferred):
  - pad contact or force (measured here to separate the classes perfectly in the traced 0.5-2 s window);
  - a claw-camera view the policy has learned to read for "stalk between the fingers";
  - a live rather than frozen target cue.
- It also needs to look again soon after the cut: today the next look comes up to 3.3 s later.
- Even if the policy saw the drop, there is no teacher label for what to do next. The teacher cannot plan a pick of a truss lying on the floor or table (C3), so the first gap is in the teacher, not the policy.

### Gaps
- Kaggle T4 checkpoints have no traces, so C2 numbers come from the laptop and v6b64 runs only.
- No saved claw-camera frame after a drop.
- No test of whether a policy could detect a drop from the claw image (e.g. a probe on encoder features of held vs empty frames).

## D) Data: randomisation, augmentation, phase balance and label consistency

### Takeaway
Domain randomisation is off both when recording and when testing (`--no-dr` on both sides), so DR creates no mismatch between training and test. The mismatches that do exist are:
- the training-only image augmentation, including a ±5 % random shift of every camera's picture while the `environment_state` numbers stay fixed;
- v8's rescues being rolled out at 25 actions per plan and tested at 100;
- v8's normaliser statistics including excluded episodes.

The close is a small slice of the data, about 6-8 % of frames within ±0.5 s of the close starting. Near the stalk the labels are inconsistent: in v7's DAgger rescues, "back off" outnumbers "go in" about 2.5 to 1 from similar states, and the clean teacher closes on a clock while the wobble and DAgger teacher closes once lined up.

### Cited Findings

**D1. Domain randomisation.**
- Recording:
  - `record_parts.sh` default `GEN_ARGS="--teacher --no-dr --no-yolo …"` (L30), the v6 recipe.
  - v7 wobble jobs: `generate_truss.py --teacher --no-dr … --start-jitter-deg 3 --noise-share 1.0 --retries 6 --stalk-wobble` (`outputs/notes/2026-11-29_v7/jobs_full.txt`).
  - v7 DAgger and v8 straight rescues: `eval_truss.py … --no-dr …` (same file; `outputs/notes/2026-12-03_v8_dagger_straight/jobs.txt`).
- Eval: every summary row reads `"no_dr": true`, and `run_200.sh` FLAGS include `--no-dr`.
- What DR would randomise (unused): lights, surface and fruit colours, ±1-5 mm / ±1.5-2° camera poses, finger friction and stiffness, truss stiffness, fruit mass (`sim/randomize.py` docstring).
- The plan behind it: "visual randomisation off until the sim reaches 50 %" (`memory/project_blush_shear_policy_postmortem.md` L21).
- Variety that IS in the data:
  - scene seeds, balanced per cell: "old + new level at 106-107 per cell" over 4 row parts × 3 heights (`memory/project_blush_v6.md`, FULL RUN bullet);
  - a 3° start jitter on new episodes;
  - DART AR(1) joint noise (std 1.0 norm, ρ 0.9) on 50 % of v6-recipe episodes and 100 % of wobble episodes, with `NOISE_OFF` at `settle_at_stalk, close_cut, squeeze, settle_above, lower, release, drop, lift, return` (`generate_truss.py` L89-108).

**D2. Image augmentation (training only).**
- Identical in all seven configs:
  - ColorJitter: brightness [0.8, 1.2], contrast [0.8, 1.2], saturation [0.5, 1.5], hue [−0.05, 0.05];
  - SharpnessJitter [0.5, 1.5];
  - RandomAffine: degrees [−5, 5], translate [0.05, 0.05].
- All weights are 1.0, `max_num_transforms` 3, `random_order` false.
- LeRobot draws 3 of the 6 per call (`RandomSubsetApply`, `torch.multinomial(p, n_subset)`; `~/Desktop/personal_projects/github/lerobot/src/lerobot/transforms/transforms.py` L31-82) and calls the transform separately for each camera key (`~/Desktop/personal_projects/github/lerobot/src/lerobot/datasets/dataset_reader.py` L446-450). So the claw image is also shifted and rotated, independently of the fixed views.
- With equal weights, each transform is applied to about half the samples (inferred from 3-of-6 sampling).
- The drawn box moves with a shifted image; the `environment_state` numbers do not (inferred from the code paths above).

**D3. Other train/test differences.**
- v8's rescues were rolled out with v7 20k at 25 actions per plan; v8 is tested at 100. The normaliser statistics are "the merged set's (v7_s5 + the 336 rescues, the left-out episodes included)" (`outputs/notes/2026-12-03_v8_train/README.md`; `TRAINING_READOUT.md`).
- The tests run with a start guard and action clipping that training never sees. Thousands of commands are clipped per test, e.g. v7 T4 5k: 7,745 on 25 scenes; v8 T4 30k: 37,217 on 100 (`outputs/notes/2026-12-06_v7_kaggle/README.md`; `2026-12-04_v8_colab/README.md`).
- Pictures pass through the same H.264 store at test time (`"pictures_through_encoder": true` in the summaries; picture gates "0 differ"). The v5 lesson about AV1 look-ahead is fixed for v6+ (`memory/project_blush_shear_policy_postmortem.md` L3).

**D4. Phase balance (computed here from the `v8_s5` data parquet, jaw action label).**

| Episodes | Count / frames | Frames within ±1 s of the first close start | Within ±0.5 s | From close start to label < 10 |
|---|---|---|---|---|
| v6 clean teacher (0-1397) | 1,398 / 664,809 | 11.5 % | 5.7 % | 1.7 % (≈ 9 frames per close) |
| v7 wobble (1398-1697) | 300 / 168,247 | 10.7 % | 5.3 % | 1.6 % |
| v7 DAgger (1698-1997) | 300 / 124,039 | 14.2 % | 7.3 % | 2.2 % |
| v8 straight rescues (1998-2333) | 336 / 128,807 | 14.5 % | 7.8 % | 2.3 % |
| all of `v8_s5` | 2,334 / 1,085,902 | 12 % | | |

- Teacher constants behind this (`sim/truss_teacher.py` L135-140, L177-180): settle 0.2 s, close 0.65 s, squeeze 0.75 s; slide speed `CART_PEAK_M_S / 1.875` ≈ 4.3 cm/s over a 4.5 cm slide (≈ 1 s).
- The median clean episode is 470 frames; the 124 hold episodes median 147.5 frames (computed here from the meta).
- Clean episodes carry no noise on the stalk legs (`NOISE_OFF`), so off-target states at the close come only from wobble (300) and DAgger (300 + 313 rescues).

**D5. Label consistency in similar states.**
- **Back-off vs go-in.** "In 211 of the 300 rescues the first thing the teacher does is move the jaw away from the stalk … The policy sees the same picture, jaw open just short of the stalk, labelled 'back off' about 2.5 times as often as 'go in and close'." Removing them took scenes that never close at 25 per plan from 45 to 6 (`reports/Where v7 fails and the v8 plan.md`, "What v7's DAgger round taught", item 1).
- Far-half share by rescue type, v7 (computed here from `handoff_leg` and `cut_xyz_mm`): back-off rejoins 99 of 211 by the crate, slide-ins 33 of 80, resyncs 7 of 9. v8 straight slide-ins: 94 of 313 by the crate (219 near).
- **Hand-over jump.** v7's 80 slide-in rescues and the first v8 take start with a jump: first command a median 7.8 and 6.54 joint units from the arm, against 1.6 in a normal teacher episode. The straight take: 0.62 (same report, item 2).
- **Two closing rules.**
  - "The v6 teacher closes on a clock (settle 0.2 s, close 0.65 s)" (`memory/project_blush_v7.md` L514).
  - The v7 wobble teacher closes "only once lined up … then the same 0.2 s". The DAgger runs add `--teacher-lineup` (jobs files).
  - The report: "consistent with a policy that learned 'close about 1.4 s after planning' more than 'close when the stalk is in the jaw'".
- **Wobble.** The label is constant through each hold, with the arm 3-4 norm units off (`memory/project_blush_v7.md` L48). Offsets: 4-12 mm short along the fingers (60 %) or aside, held 0.4-0.9 s (`truss_teacher.py` L161-168).

### Inferences
- The close decision rests on roughly 25-35 frames per clean episode. Nearly all of them were recorded with no perturbation, on a fixed clock. That is a thin and timing-confounded signal for the most failure-prone moment.
- RandomAffine on the claw camera shifts the absolute image position of the stalk relative to the jaw. That position is the cue for how deep the stalk sits. ±5 % = ±16 px horizontally at 320 px wide. This could blur mm-scale depth judgement at the close. Untested.

### Gaps
- No direct measure of teacher label variance in matched states, beyond the back-off/slide-in split and the wobble design.
- The near-close frame share was computed from the jaw label only (the slide-in is not separated).
- Whether the frozen numbers and the shifted overlay conflict in training was not measured.

## E) Ranked hypotheses and the cheapest local experiments

### Takeaway
The best-supported explanations:
- **Recovery:** missing teacher behaviour and missing perception. There are no drop demonstrations, no drop signal in the inputs, and a frozen cue.
- **Longer training:** two readings tie. Either the policy overfits past about 2 epochs, or the checkpoints wander at the constant LR. The training loss can reveal neither. Both show up as shallow stops and drops from a shut jaw.
- **v8:** rescue content and location do not match v8's failures.
- **The close and the crate side:** open-loop chunks deciding the close from 2-4 cm away, a teacher that closes on a clock, and weaker camera geometry by the crate.

Most of these are partly tested at best. Several free or laptop-only checks would separate them.

### Cited Findings

**E1. Why longer training does not help (ranked).**

These two are tied at the top:

1. **Overfitting beyond about 2 epochs at constant 3e-5, with dropout 0 (partly tested).**
   - For:
     - v6b64 slides steadily after 1.93 epochs (57 → 40 → 30);
     - v7 T4 40k and 50k (2.67 and 3.34 epochs) are clearly below 35k;
     - lost-at-cut and short closes grow late (B3);
     - the loss keeps falling (B1).
   - Against:
     - v7 T4 30k (2.01 epochs) already shows the late signature at 82/200: lost at the cut 42, closed beside 56, near half 56/110, against 40k's 48 / 56 / 50;
     - checkpoints at equal epochs disagree: at 1.34 epochs v7 laptop scores 22/25 and v7 T4 17/25;
     - v5b64 with LR decay peaked at about 7.7 passes (inferred) and still slid (B2);
     - the 25-scene v8 T4 recovers to 16 and 15 at 45k and 50k.
   - No held-out loss and no second seed exist.
1. **Checkpoint-to-checkpoint variance under a constant LR (partly tested).**
   - For:
     - 82 → 128 → 76 over 30k-40k, with 35k the outlier;
     - "10k and 20k succeed together in 38 scenes, only 20k in 24, only 10k in 14";
     - the 15k dip in all three laptop runs (`reports/Where v7 fails and the v8 plan.md`; A2).
   - Against:
     - weight blends made things worse (49 vs 62, p 0.02);
     - the cool-down/EMA from 20k gave 116 vs 122;
     - it does not explain v6b64's monotonic slide over three checkpoints.
3. **The loss is not aligned with the task (partly tested).**
   - For:
     - L1 over all joints with a continuous jaw;
     - the close window is 5-8 % of frames (D4);
     - the cool-down lowered the loss by 0.023 with no gain.
   - Against: nothing local isolates the close frames.
4. **Selection bias and eval noise (tested).**
   - 35k was picked on 25 scenes; on the 175 unseen scenes it scores 107 vs 100 (p 0.41).
   - Rerun noise is about 6 of 100.
   - This explains part of the "spike" but not the 40k/50k collapse (p < 1e-6).
5. **Resume or fp16 artefacts (tested: no).** See B5.

**E2. Why v8 never beat v7 (ranked).**

1. **Its rescues cover the wrong failures (partly tested).**
   - For:
     - 219 of 313 slide-ins are in the near half and 219 of 336 kept rescues came from the "waited" trigger, which only happens at 25 per plan;
     - v8 lost the far half (19/90 vs 37);
     - "If v8 at 100 per plan fails in other places than the rescues cover, they will help less" was written beforehand (`TRAINING_READOUT.md`).
   - Against: at 25 per plan v8 is even worse (61/200), so the planning interval alone is not it.
2. **The rescue content teaches going past the stalk (partly tested).**
   - For: at 25 per plan, "in 75 of those 94 the jaw had already gone more than 6 mm past the stalk"; 18 of 38 straight-takeover starts had the jaw already past the stalk (report item 2).
   - Against: at 100 per plan, the "past" count is 17 (v7 22).
   - "Why the jaw runs past the stalk is not looked into."
3. **Run variance and training length (partly tested).**
   - For: the same v8 data at real batch 64 reached 118/200 at 35k (p 0.04 vs v8 laptop), level with v7 (p 0.73).
   - Against: "v7's data was never trained this long, so data and training length can't be separated" until the v7 T4 run (128 picked; 107 vs 100 on unseen scenes).
4. **Normaliser shift from statistics that include the excluded episodes (untested).**
5. **Removing the 211 back-off rescues removed far-half coverage (weak).** 99 of 211 were by the crate, but step 1's far half held: 34 vs 37.

**E3. Why the policy never recovers (ranked).**

1. **No recovery demonstrations exist (tested by code and data):**
   - the keep rules forbid drops;
   - the DAgger gate excludes them and 0 rescues are handed over after a cut;
   - 0 of 2,334 episodes close twice;
   - `MISS_SHARE` never applies to teacher data (C3, C4).
2. **The policy cannot perceive a drop (partly tested):**
   - the jaw reading is the same (1.0) held or lost;
   - the env cue and overlay are frozen;
   - pad force and contact are not inputs;
   - `n_obs_steps` 1 and 100-step open-loop chunks (C5-C7).
   - Whether the claw image alone is enough is untested.
3. **The teacher cannot label a recovery (tested for the teacher's takeover):** "Takeovers after the cut never worked (0 of 55)". The plan assumes the truss hangs where it did at the start (C3).
4. **The policy's behaviour after a drop is a phase replay (observed):**
   - an empty release over the crate in 110 of 119 traced losses;
   - a later close near the original cut pose in 37 of 60 second closings (C2).

**E4. Why failures concentrate at the close and on the crate side (ranked).**

1. **Open-loop chunks decide the close from 2-4 cm away (partly tested).**
   - "The close falls 0.9 to 2.2 s after the last plan … at that last plan the jaw is still 2 to 4 cm"; success 73 % under 2 cm vs 29 % beyond 4.5 cm.
   - Planning every 25 frames cut shallow cuts 12 → 3 but caused hesitation.
   - A refiner helped the far half (p 0.11) but hurt the near half (p 0.005) (`reports/Where v7 fails and the v8 plan.md`).
2. **The teacher closes on a clock (partly tested).** Fixed settle 0.2 s; the 25-per-plan "sawtooth" and 21 never-closed scenes. The close window is about 5-6 % of clean frames, with no noise (D4, D5).
3. **Camera geometry by the crate (untested; on paper only).**
   - The far half is seen from 0.44 m vs 0.29 m at a 49° vs 77° crossing; spread at the close 5.0/7.0 vs 3.0/3.9 mm; closes > 1 cm off 14/49 vs 2/51.
   - Against: v6b64 at 640x480 misses there as often, and a third lens "does not see the cut better" (step 4).
4. **The jaw's catch window is narrow (partly tested).**
   - The v5 jaw holds only with the stalk within about −6 to +6 mm. Lost cuts sit at −5 to −9 mm (B3, B4).
   - Pads are 0 at the cut in losses.
   - The v6 jaw test was inconclusive (2/100, the policy was v5-trained).
5. **Augmentation blurs claw-camera depth (untested).** RandomAffine ±5 % on the claw view (D2).
6. **Too few training targets by the crate (evidence against).** v6 is cell-balanced (106-107 per cell). v7's DAgger rescues are 139 of 302 by the crate.

**E5. Cheapest local experiments to separate the leading hypotheses.** Ordered by cost; none was run for this note.

1. **Traced rerun of v7 T4 35k, 40k and 50k** on the 200 seeds, or only on the 54 + 48 lost-at-cut scenes. Same `run_200.sh` flags plus `--trace`; laptop, about 1 h per checkpoint. It confirms or refutes the "shut jaw, pads never on the stalk, empty release" mechanism (B4, C2) for the late checkpoints, and gives the stopping distance before the close at 35k vs 40k.
2. **Offline held-out loss, no simulator.**
   - Hold-out data: the 23 excluded straight rescues and the v8 first take's 277 slide-ins (`blush_sim_teacher_v8s5_dagger_pNN`), never in v7_s5.
   - Checked 2026-12-07 with `ls`/`du`: data and videos are still local (`blush_sim_teacher_v8_s5/videos` 33G; `..._v8s5_dagger_p00/videos` 288M; `..._v8s5_straight_p00/videos` 320M).
   - The `v7_s5` set is meta-only locally.
   - Evaluate the L1 loss of v7 T4 checkpoints 30k-50k on that data, overall and on frames within ±0.5 s of the close.
   - Cost: GPU minutes.
   - If close-frame held-out loss rises from 35k to 40k while training loss falls, overfitting at the close is confirmed (E1.1 vs E1.2).
3. **Per-scene repeats (pass@k).** 35k vs 40k on the scenes that flipped, with 5 repeats and small noise (`--noise`), so polarisation can be told from fragility. Laptop, a few hours.
4. **Clock test and cue test** on v7 20k and T4 35k: a random 0-3 s start delay, and zeroed or shifted `environment_state` numbers (`--cue-shift … numbers`). This shows whether the close follows time or the stalk, and whether v7+ policies use the numbers (C5). Laptop, about 1.5 h.
5. **Drop-perception probe.** From existing traces, label frames held vs lost. Render claw frames from the saved states (the `remake_pictures.py` route, no recording), then fit a linear probe on frozen ResNet features of 35k. Tests whether the claw image alone can show the drop (E3.2).
6. **A decay through the collapse window.** Resume v7 T4 from 030000 with cosine to 0 over 10k updates plus EMA, testing every 2k on the 200 scenes. Needs Kaggle GPU time and K7's go. It separates "constant LR" from "epochs/overfitting" (E1.1 vs E1.2) better than the cool-down from 20k did.
7. **Far-half-only refiner** on a fresh list (`eval_truss.py --refine-aim`, already written), to test E4.1 vs E4.3 on the crate side without training.

### Inferences
- The leading hypotheses differ in what they predict for experiment 2.
  - Overfitting predicts rising held-out loss near the close by about 2.3-2.7 epochs.
  - Variance or wandering predicts a flat held-out loss with only rollout differences.
  - Loss misalignment predicts held-out loss falling while success falls.
- That makes it the single most informative free check, with experiment 1 to confirm the physical mechanism.
- Recovery cannot come from more of the same data or longer training, because no episode demonstrates it. It needs:
  - a teacher behaviour for a fallen or slipping truss;
  - an input that changes on a drop;
  - an earlier re-look after the cut.

### Gaps
- Seed-to-seed variance, held-out loss and pass@k are unmeasured, which blocks a firm ranking of E1.1 vs E1.2.
- The pending Kaggle 33k-37k results may sharpen the width of the 35k peak.
- The cause of v8's overshoot past the stalk was never investigated.
