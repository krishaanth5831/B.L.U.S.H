# sim/: the SO-101 harvesting cherry-tomato trusses in MuJoCo

A simulated SO-101 in the mini greenhouse, harvesting **whole trusses** (since 2026-11-03). Crowded vines with
6-8 fruit per truss. The arm has rigid fingers with a blade pair and spring pads at the tips: one close cuts the
truss's stalk and holds it, then the arm carries the whole truss to the crate. Episodes come from a scripted
expert (`generate_truss.py`), not from a person on the leader.

The single-fruit scene (fin-ray fingers plucking one fruit, 2026-10) and its tools were removed on 2026-11-08;
its datasets were deleted on 2026-11-03.

Plan and reasoning: vault `08 Modules/BLUSH/(C) BLUSH Sim Teleop Plan.md`.

## Watch it

Run in the `lerobot-mj4` env (MuJoCo 4.0.1 since 2026-11-21; `conda activate lerobot-mj4`), from `sim/`. Every line opens a window.

```bash
python view_scene.py --cams              # a truss scene + birdseye | claw exactly as recorded (green box + cross = target)
python view_scene.py --cams --rig base   # the rig "base" cameras: base | claw, and the base camera's bracket
python view_scene.py --leader --cams     # the real leader arm drives the sim arm (read only, records nothing)
python check_truss_cut.py --windowed     # one truss stalk across the fingertips: close, cut, then shake it
python check_tomato_release.py --windowed   # one truss: double-click a tomato, Ctrl + right-drag to pluck it
python generate_truss.py --dry --watch --seed-start 200007 --episodes 1   # the scripted expert harvests one truss
```

Without `--leader`, move the arm with the actuator sliders in the viewer's right panel (Control).
Ctrl + right-drag pulls a tomato by hand; plucks and stalk cuts are printed in the terminal. Wayland prints
`libdecor` / `GLFWError: window position` warnings, which are harmless.

A trained policy (local checkpoints in `../outputs/train/<run>/`, e.g. `act_teacher_v5`; the flags those runs are
tested with are in "Teacher pipeline" below):

```bash
python rollout_truss.py ../outputs/train/<run>/checkpoints/last/pretrained_model   # scene after scene
python eval_truss.py ../outputs/train/<run>/checkpoints/last/pretrained_model      # the same, graded per scene
python dagger_truss.py --dry --watch --episodes 1   # the policy drives, the expert takes over when it veers off
```

`rollout_truss.py` and `eval_truss.py` show the MuJoCo viewer plus one window per camera (exactly what the
policy gets). Keys in a camera window: N = next scene, Q = quit. They load any lerobot checkpoint (ACT now), take
the rig from the checkpoint's camera inputs and the dataset from its `train_config.json`. The YOLO worker runs in
the `ripeness` env; `BLUSH_RIPENESS_PYTHON` (below) puts it in its own memory scope.

## Truss harvesting (K7 2026-11-03)

**The scene** (`truss_scene.py`): the greenhouse, arm base, crate side and start pose from `scene.py`, with 4-5
stems of 2-3 trusses each (minus any touching the arm at its start pose, `truss_scene.START_CLEAR_M`), crossing
in front of each other. 1-2 trusses per scene are ready (tip fruit coloured) and cuttable; the rest are unripe
or "almost" decoys. The crate is big enough for a truss.

**The fingers** (`scene.add_cut_hold`, `truss.TrussCutter`): rigid PLA fingers with a blade pair on the
stem-side face of the tips and spring pads on the rest. When both blades press the stalk hard enough for long
enough, the stalk is cut and the pads keep holding it. `check_truss_cut.py` tests that per stalk size.

**The target** (`truss_target.py`): on the first frame the truss YOLO (`yolo_truss/`) picks the ready truss
and its cut point; if it's wrong or misses, the sim's true box is used. Box + cut point are held for the
episode, drawn into the overview camera (green box + cross) and recorded as numbers in
`observation.environment_state`.

**The cameras** (`--rig`, `cameras.RIG_CAMERAS`):
- `birdseye`: the mast behind row R0 + the claw camera. Used by `blush_sim_truss_v1` (deleted 2026-11-08).
- `base` (K7 2026-11-06): a camera low on a bracket left of the arm's base + the claw camera. The target is
  still picked on the birdseye's first frame (the truss YOLO learned birdseye views); its box and cut point
  go onto the base camera from the sim's truth. The claw camera stays clean. `generate_truss.py`'s default.

**The expert** (`truss_expert.py`): IK (`truss_ik.py`) finds the goal poses (cut pose, pre-cut, above the
crate, release), RRT-Connect (`rrt.py`, copied from S.H.E.A.R) finds every free move between them, steering
clear of the greenhouse, the other trusses and the target's own fruit. Both build on `expert.py`'s arm IK,
plan and min-jerk timing. A share of episodes first close short of the stalk and go in again (recovery), and
with `--hold-share` some scenes have nothing ready and the arm stays home.

**Recording** (`generate_truss.py`): each seed is planned, dry-run with physics and judged; only a pass is
rebuilt and recorded like `lerobot-record` (same features, units, AV1). Judged on the last frame: target truss
cut and whole in the crate, no other truss cut, no fruit off, neighbours barely moved, arm back home.
Defaults: rig `base`, 200 episodes into `krish5831/blush_sim_truss_v3` (an unused name; every dataset since was
recorded with an explicit `--repo-id`).

```bash
export BLUSH_RIPENESS_PYTHON=$PWD/scripts/capped_ripeness_python.sh   # the YOLO worker in its own 3 GB scope
python generate_truss.py --pilot --watch     # 5 episodes into <repo-id>_pilot, MuJoCo window at real time
python generate_truss.py --dry --episodes 20 # plan + dry run + judge only: keep rate, writes no dataset
# how blush_sim_truss_v2 was made (2026-11-06), under a memory cap:
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  python generate_truss.py --episodes 200 --repo-id krish5831/blush_sim_truss_v2 --rig base \
    --start-jitter-deg 3 --hold-share 0.10 --balance --seed-start 7600000
lerobot-dataset-viz --repo-id krish5831/blush_sim_scripted_v2 --episode-index 0   # what got recorded (renamed 2026-11-16)
```

Writes the dataset under `~/.cache/huggingface/lerobot/<repo-id>`, the state log and
`~/.cache/blush_sim/truss/<name>_<stamp>.jsonl` (every attempt and why). Never pushes.

**DAgger** (`dagger_truss.py`, 2026-11-05): the policy drives a fresh scene; when it starts to veer off, the
episode is rewound a little and the scripted expert finishes it. The recorded episode holds the policy's own
actions up to the takeover. The sim runs on the checkpoint's rig. Defaults: `--policy` =
`../outputs/train/act_truss_v1/checkpoints/last/pretrained_model` (never trained), appending to
`krish5831/blush_sim_scripted_v2` (formerly `blush_sim_truss_v2`); it refuses a dataset whose cameras don't match the
checkpoint's.

**The truss YOLO** (`yolo_truss/`, sim-only weights, classes `truss_ready` / `truss_not_ready` / `cut_point`):
`make_dataset.py` renders birdseye frames with labels from the sim's truth (lerobot-mj4 env), `train.sh v1` trains
YOLO11n into `../runs/yolo_truss/truss_v1/` and `train.sh eval v1` scores the frozen test split (ripeness env).
`generate_truss.py`, `view_scene.py` and the `scripts/` wrappers use those weights when they exist.

**Datasets** (manifest: `../harvest/datasets.md`):

| Dataset | Rig | Episodes |
|---|---|---|
| `krish5831/blush_sim_scripted_v2` (formerly `blush_sim_truss_v2`) | base | 200 scripted (seeds 7600000+), ~10 % stay-home, 3° start jitter, targets spread along the row |

The teacher datasets (v3, its finisher, v5) are under "Teacher pipeline" below; `../harvest/datasets.md` lists every
dataset. `blush_sim_truss_v1` (birdseye, 200 scripted + 100 DAgger) and the pilots were deleted on 2026-11-08.

**Training** (`scripts/train_sim.sh`, run from the repo root): ⚠️ **ACT is the path** (K7 2026-11-08). The recipe
in use is `act-teacher` on the teacher datasets, usually through `scripts/train_and_test.sh` (see "Teacher pipeline").
`act-truss` (ACT on the scripted `blush_sim_scripted_v2` with the box + cut point as numbers and temporal ensembling)
never got to its first checkpoint. The other recipes: `act-smoke [ds]` (500 steps: data loads, loss falls),
`act-full`, `merge <real_ds>`, `pi05-smoke`, `pi05-full`; the script header says what each does. SmolVLA was tried
on the truss episodes and removed with its recipes on 2026-11-08.

## Teacher pipeline (the post-mortem ladder, November 2026)

The scripted planner's episodes held coin-flips the camera can't see, so the policy data now comes from a
deterministic closed-loop teacher (`truss_teacher.py`), half of the episodes with noise on the executed action and
the teacher's clean action as the label. Plan and results: vault note "BLUSH + SHEAR Policy Post-Mortem".

Teacher v4 since 2026-11-17 (K7): v3 plus a release fallback (when no plan is found, a second pass retries with the
next-ranked release poses; every scene v3 plans keeps its plan). The crate grew to 23 x 28 cm the same day, so every
seed now draws a different scene: the `*_teacher_v3*` datasets and `heldout_v3*.jsonl` belong to the old crate
(rerun those scenes from dev 5c1cf28).

Teacher v5 since 2026-11-18 (K7: "a better teacher which has a success rate of at least 90 %" before re-recording;
v4 solved 80 of the 154 held-out scenes in the 23 x 28 crate world). v4's search runs unchanged first, so every scene
v4 solves keeps its first plan, action for action. When that finds nothing, phase C tries, in this order per cut
point: the stalk tilted in the jaw (the square cut pose is the only one a 5-joint arm has and can fold the wrist
camera into the shoulder), more cut points, position-only retreats, more and lower release poses, longer standoffs,
three more fixed via-poses (found from offline RRT routes on 60 separate scenes; the teacher still never drives an
RRT route), then pressing neighbours by up to 6 mm. A plan that fails its dry run is followed by the next one in the
same fixed order (`generate_truss.py --retries`): after a failure from the carry on, the same cut with the next
release pose, lowest first; else another approach. Plans are chosen on clean dry runs; the chosen one then gets one
noisy run. 8-fruit trusses are carried at 0.6 of the pace. The cue (cross + `observation.environment_state`) marks
the cut point the plan uses. Every episode is also judged by the post-mortem's data filter (the arm on the
greenhouse / crate / table, a servo stalled at its limit, a jerky command).

| Scenes | v4 | v5 |
|---|---|---|
| tuning set, 9900000-9900066 | | 59 of 67 (88 %) |
| gate, 9930000-9930199, never used while tuning | 113 of 200 (57 %) | 163 of 200 (82 %): 6 fruit 97/117, 7 fruit 44/53, 8 fruit 22/29 |

Short of the 90 % asked for; K7 chose to record with v5 as it is (2026-11-18). What's left is mostly scenes with no
plan at all (crowded routes, the slide into the stalk hits fruit). Picking another ready truss when the visible
one has no plan would add about 4 more of the 36 failed gate scenes (`other_ready.py` what-if, not built).

| Step | What | State |
|---|---|---|
| 0 | teacher + its three tests (`check_teacher.py`) | done: solves 73 of 200 scenes |
| 1 | one layout, 50 episodes, ACT: the pipeline check | passed at 40k steps (18 of 19 noisy rollouts) |
| 2 | dataset v3 | done: `krish5831/blush_sim_teacher_v3`, 610 episodes (525 cuts, 85 stay-home), private on the Hub |
| 3 | ACT on v3, a test at every 5k checkpoint | done (100k steps): alone 13-15 of the 63 held-out scenes the teacher solves; hybrid (`eval_truss.py --hybrid --rejoin`: the policy approaches, the teacher finishes from 20-50 mm) 52 of 63 |
| finisher | the last stage learned from the hybrid's teacher finishes (`eval_truss.py --record`) | data: `krish5831/blush_sim_teacher_v3_finisher`, 201 episodes. ACT on it (step 3's recipe, 50k steps; 30k picked on 32 validation scenes, 10 of 32): with the policy approaching (`--hybrid --finisher`), 17 of 63 (strict 11), against 12 (10) for the policy alone and 50 (48) for the teacher finishing (same session, old crate). After the hand-over it never cut in 33 of 56, and on 30 of its own training scenes it succeeds only 13 times: it hasn't learned to capture the stalk. Videos: after a miss it plays the rest of the teacher's routine anyway (over the crate, home); its data never shows a miss. Re-planning more often (`--finisher-n-action-steps 25`, `--finisher-ensemble`) made it worse (1 and 3 of 32). The teacher stays the finisher (2026-11-17) |
| v5 data | dataset v5, teacher v5 in the 23 x 28 crate world | done 2026-11-19: `krish5831/blush_sim_teacher_v5`, 800 episodes (736 cuts, 64 stay-home, 355 noisy), 32 parts of 25, merged; `replay_check.py` 5/5 clean reproduce, 5/5 noisy pass on their labels. ACT on it waits for K7's go |

```bash
python check_teacher.py solve --scenes 1 --seed-start 9100003 --watch     # watch the teacher do one scene
# step 2, how v3 was recorded: one process per 20-episode part (the recorder grows to ~6-7 GB while it records,
# and a dataset is only readable after its final write), then merged and replayed
python generate_truss.py --teacher --no-dr --no-yolo --balance --hold-share 0.10 --noise-share 0.5 \
    --seed-start 9700000 --episodes 20 --max-attempts 900 --repo-id krish5831/blush_sim_teacher_v3_w_p00
python merge_parts.py krish5831/blush_sim_teacher_v3 krish5831/blush_sim_teacher_v3_s krish5831/blush_sim_teacher_v3_w
python replay_check.py ~/.cache/blush_sim/truss/blush_sim_teacher_v3_w_p*.jsonl --n 10    # clean episodes must reproduce
# dataset v5 (2026-11-18): the same, teacher v5 with retries, 32 parts of 25, seeds 10000000 + 1000 * part
python generate_truss.py --teacher --no-dr --no-yolo --balance --hold-share 0.10 --noise-share 0.5 --retries 6 \
    --seed-start 10000000 --episodes 25 --max-attempts 900 --repo-id krish5831/blush_sim_teacher_v5_p00
# step 3 (from the repo root): cosine learning-rate decay, a checkpoint every 5k
RUN=act_teacher_v3 sim/scripts/train_sim.sh act-teacher krish5831/blush_sim_teacher_v3
# ... and in a second shell, a test of every checkpoint as it lands, on the CPU (the GPU stays with training)
python pick_checkpoint.py ../outputs/train/act_teacher_v3 --watch --until 100000 --cpu -- --headless --no-dr \
    --no-yolo --n-action-steps 100 --seeds-from heldout_v3.jsonl --scenes 20 --holds 5
python eval_truss.py ../outputs/train/act_teacher_v3/checkpoints/<step>/pretrained_model --no-dr --no-yolo \
    --n-action-steps 100 --seeds-from heldout_v3.jsonl --scenes 3            # watch a checkpoint in the windows
python eval_truss.py ../outputs/train/act_teacher_v3/checkpoints/<step>/pretrained_model --headless --no-dr --no-yolo \
    --n-action-steps 100 --seeds-from heldout_v3.jsonl --scenes 10 --video ../outputs/videos/<name>
                                                                             # or one video per scene (slow CPU, busy GPU)
```

`heldout_v3.jsonl`: the step-3 test set, 20 scenes from seed 9900000 on (outside every recorded range) that a
clean teacher dry run solved (20 of 53 tried). A success rate on it is "of the scenes the teacher solves". ⚠️ As
scenes come, not balanced like the dataset: 13 of the 20 targets hang in the first quarter of the row.
`heldout_v5.jsonl` (2026-11-19): the test set for policies trained on dataset v5, in the 23 x 28 crate world: 100
scenes from seeds 9970000-9970063 and 9975000-9975060 (never recorded, tuned on or gated on) that a clean teacher-v5
dry run with `--retries 6` solved (100 of 125 tried), as scenes come: `generate_truss.py --teacher --no-dr --no-yolo
--dry --noise-share 0 --retries 6 --seed-start 9970000 --episodes 50 --max-attempts 400` (and 9975000).
`heldout_v7.jsonl` (2026-12-01, K7: "also test on 100 new episodes"): 100 more scenes, from seeds 9990000-9990061
and 9995000-9995063. Nothing was recorded, tuned, gated or tested there before (`heldout_v5b.jsonl`, the earlier
fresh list, is 9980000/9985000). They were picked the same way, by a clean teacher dry run (100 of 126 tried), with
the world and rigs spelled out, since the code's default world has been crate30 since 2026-11-24:
`generate_truss.py --teacher --no-dr --no-yolo --dry --noise-share 0 --retries 6 --world crate23 --rig trio
--layout-rig base --seed-start 9990000 --episodes 50 --max-attempts 400` (and 9995000). The scenes are as they came:
59 targets sit in the near half of the row (x < 300 mm), against heldout_v5's 51, so compare scores per half.
`heldout_v9.jsonl` (2026-12-13, K7: "also run tests on 200 brand new scenes it has never seen before"): 200 more
scenes, from seeds 9935000-9935067, 9945000-9945064, 9955000-9955066 and 9965000-9965066 (50 kept of 68, 65, 67 and
67 tried). Nothing was recorded, tuned, gated or tested there before: checked against every seed in this repo's lists
and notes and in every attempt log on the laptop (15,546 seeds), and against the ranges found only in text, the
teacher's tuning set 9900000-9900153, its gate 9930000-9930199 and its via-pose tuning scenes 9940000-9940059 (so
not 9940000). Picked as heldout_v7 was, with its command and `--seed-start 9935000` (and 9945000, 9955000,
9965000), from commit 55fe9a0; the list = the kept rows of the four attempt logs in order. As scenes come: 126 of
the 200 targets sit in the near half of the row (heldout_v7: 59 of 100, heldout_v5: 51), so compare scores per half.
`--holds 5` adds nothing-ready scenes, where the arm must stay home; they're reported apart.

ACT on dataset v5 (2026-11-19, K7's go): `sim/scripts/train_and_test.sh act_teacher_v5 krish5831/blush_sim_teacher_v5`
trains 100k steps (step 3's recipe) and tests every 5k checkpoint from 20k on 25 scenes of `heldout_v5.jsonl`, twice:
the policy alone (+ 5 holds), and the hybrid in which the teacher steps in only when the policy is failing
(`eval_truss.py --hybrid --rejoin --trigger failing`, `rescue.py`; K7: "the teacher should only jump in if the robot
is failing ... basically like dagger"). Before the cut the gate fires on harm (a neighbour swung past 15 mm, the arm
pressing the rig, a stalled servo), no progress toward the cut point for 4 s, or 1.5 x the teacher's planned cut
time + 5 s; after it only on lateness. Checked on the teacher itself (`--teacher-drives`, 20 scenes): nothing
fired before the cut, and the teacher's real cut and crate times stay well inside the late limits.
⚠️ Play whole chunks (`--n-action-steps 100`): ensembling and re-planning every 25 steps both failed in step 1.
⚠️ Pick checkpoints by rollouts: step 1 went 74 % at 20k, 95 % at 40k and 5 % at 50k with the loss flat.

**MuJoCo 4.0.1** (K7, 2026-11-21: all sim work on it from now on; env `lerobot-mj4`, `sim/scripts/mujoco4/`). Against
3.8.1 on the same scenes: the teacher alone scores 87/100 against 86 (`compare_versions.py`), with the same cuts at the
same moments and the jaw within 0.1 mm through the cut; three outcomes changed, all borderline landings at the
release (2 gained, 1 lost). The check suite matches except `check_truss_cut.py`'s violent 5 mm shake, which pulls about
5 % harder and releases one fruit that was already past its threshold on 3.8.1. Everything before this paragraph
(datasets v3-v5, act_teacher_v5, the post-mortem) ran on 3.8.1.

Result (2026-11-19/20, 100 held-out scenes + 20 holds): 19/100 alone at 100k (13 at 20k, 12 at 70k), hybrid 60/100;
the teacher alone 86/100. Post-mortem: `scripts/postmortem_v5/README.md` and the vault note `(C) BLUSH v5 Policy
Post-Mortem and the Next Iteration (Nov 2026)`.

⚠️ **The policy trains on pictures read back from the dataset's video and is tested on raw renders** (found
2026-11-20). LeRobot's default encoder (SVT-AV1, crf 30, key frame every 2) puts a faint trace of the NEXT frame into
every key frame. At the start pose the claw camera sees a blank wall, so in training the compression texture (lost
detail plus that trace) was all there was in that picture; the raw test picture has none of it, and the first plan
stopped about 5 deg short of the turn. The raw picture sent through the encoder alone (no next frame, so no trace)
fixes the first plan: the texture did the damage, the trace is a readable leak on top. Test-time corrections in `eval_truss.py`, no
training: `--codec-still 1` (every picture the policy plans from goes through the dataset's encoder as a one-frame
clip), `--start-frame recorded` (training scenes only: the first plan from the dataset's own frame 0, a diagnostic),
`--unstretch 1.035` (divide out the 3.5 % stretch dropout leaves in the running answer), `--mc-dropout 16
[--fix-from 1]`. On 50 training scenes the recorded start frame + `--unstretch` took 13/50 to 24/50 (`--codec-still 1
--unstretch 1.035`: 27/50); on the 100
held-out scenes no correction raised success (16-21/100 against 19; hybrids 56-65 against 60), and `--codec-still 1`
makes the arm leave in nothing-ripe scenes (2/20 with `--unstretch`). None of them is the standing test condition. For the next
dataset store frames so that each depends on its own picture only (`scripts/postmortem_v5/encoder_leak_test.py`
lists the settings that do) and pass live pictures through the same step at test time.

### Dataset v6: three cameras, the old 800 re-made + 600 new (recorded 2026-11-27, on the Hub since 2026-11-28)

K7 2026-11-26: the teacher, the gripper and the base stay; "more varied episodes", "3 cameras instead of 2 but also
placed in a more calculated location", the post-mortem's fixes, "another 600 episodes on top of the previous 800".
Measurements and choices: `research_notes/Truss grip and carry research/own_sim_measurements.md` sections 21-28.
**State (2026-11-28):** `krish5831/blush_sim_teacher_v6` is private on the Hub, every file checked against the
local copy (size and checksum) before that copy was deleted: 1,398 episodes (799 re-made + 599 new, 124 of them
nothing-ripe), 664,809 frames, 51.3 GB of video, picture gate 8,388 of 8,388. Every episode with its scene, part and
zone: `seed_plan_v6/episodes.jsonl` (`scripts/v6_check.py table`). K7's go of 2026-11-28 ("upload the dataset to the
hub and get rid of the local version", "delete the 57 part folders, trial merge, review videos", "i want that
episode out"): episode 953 of the first merge (1,399 episodes, 665,314 frames, gate 8,394) was taken out (below),
the parts were merged again and checked, the merge uploaded; the local dataset, its 57 parts, the trial merge and
the review videos are deleted. The laptop's policy tests read only its `meta/` folder, fetched back from the Hub
(a few MB). Training on it: `colab_train_act_v6.ipynb` (run `act_teacher_v6b64`).

One rough episode, found the same evening: **episode 953** (new part 06, episode 4, seed 10100475). During the
carry, 4 s after the cut, the hanging truss is swept against the camera post: two fruit meet the rod at about
1 m/s, are held up on it for four frames and slip past. The post is a solid in the new recordings (below), so the
pictures show what happened; it is a rough carry, not an error in the data. Found by
`whatif/camera_sweep_logs.py touch --sessions v6new` over the 36 new episodes whose arm or plants came within 6 cm of
the line under the lenses; in the other 35 nothing touches the post or the housings. The 800 old episodes were
checked the same way before the re-make (notes section 26: nothing touches).
**Taken out, 2026-11-28** (K7: "i want that episode out") with `scripts/v6_drop_episode.py` (its header has the
command): the part is written again without the episode, every kept frame copied as stored (nothing re-compressed:
all 10,662 kept frames of each camera decode to the same pixels as before, the part's gate passes), then the parts
are merged again with `merge_parts.py` and checked with `v6_check.py merged` (commands below). ⚠️ Every episode
behind it moved up by one: episode numbers written before 2026-11-28 (notes sections 26-29, the state logs'
`session.json`) count the 1,399-episode merge. Its zone (x2z1) is one episode short of the plan; filling it is a new
recording, which needs K7's go.
(⚠️ This paragraph first said the post was not a solid in the new recordings and the fruit passed through it. Wrong,
corrected 2026-11-27 late; notes section 29.)

- **Rig `trio`** = cameras `high`, `low`, `claw` (`scene.CART_CAMS`): both fixed cameras on one upright 35 cm to the
  left of the arm base and 10 cm toward the row, lenses 42 cm and 5 cm above the deck. `high` gives the cue numbers.
- **World** `crate23` (v5's 23 x 28 crate), scenes decided with the old camera bracket standing in them and shown
  with the new ones: every v6 command takes `--world crate23 --rig trio --layout-rig base` (the recorder, the
  re-make, `base_grid.py`, `view_scene.py`); `eval_truss.py` takes the rig from the checkpoint and needs
  `--world crate23 --layout-rig base`.
  ⚠️ "Shown" does not mean drawn only. The old bracket decides which plants stand there and which truss is ripe;
  then the model is composed again with rig trio's post and housings as ordinary solids and without the old
  bracket (`truss_scene._build_once`). So in the 600 new episodes and in every policy test the new brackets are
  solid. Only the 799 re-made episodes were recorded with the old bracket and have the new ones drawn afterwards.
- **The old 800 get the new cameras** from the logged simulator states (`remake_pictures.py`; 799 of them: v5
  episode 353 does not rebuild on MuJoCo 4.0.1). ⚠️ The states live in `~/.cache/blush_sim/states`, a cache folder.
  A second copy is in `~/datasets/blush_sim_states` (K7 2026-11-27; every file checked against
  `MANIFEST.sha256` in that folder). ⚠️ It is on the same disk: it covers a wiped cache, not a dead drive.
  A third, off the laptop (K7 2026-11-28, "make a copy of the saved simulator states somewhere on my google
  drive"): `MyDrive/01 Robotics data (Vinea)/Sim states/blush_sim_states_2026-11-28.tar` on K7's own Google Drive, one tar of that
  second copy as it was on 2026-11-28 (3,835,074,560 bytes, sha256 6f7608514ccabf94...0d9efb8e6, a README.txt
  beside it), put there by `colab_states_to_drive.ipynb` and read back through the Drive mount with that sha256.
  ⚠️ **Since 2026-12-15 the Drive copies are the only ones** (K7 2026-12-14: "make sure that it's all on the drive and
  then delete it on the laptop"): both laptop folders are empty. The 97 sessions up to 2026-11-28 are in that tar (a
  tar of the laptop's second copy made on 12-15 had its very sha256); the 36 later sessions (2026-11-29 to 12-13)
  are in `Sim states/blush_sim_states_sessions_20261129_to_20261213.tar` (read back from Drive against the laptop's
  sha256). `remake_pictures.py` and the scripts under `whatif/` that read states need them unpacked into
  `~/.cache/blush_sim/states` again.
- **The 600 new** come from seed plans (`sim/seed_plan_v6`: one list of scenes per part of 25 episodes, made by
  `scripts/v6_seed_plan.py` from a census of the fresh seeds 10100000-10104499): old + new together level over
  where the truss hangs (4 row parts x 3 heights, 106-107 episodes each instead of 35-87), 60 of them nothing-ripe.
  Three scenes are listed per wanted episode; at the teacher's keep rates of v5's recording that gives about 536
  of the 540 cut episodes, and `v6_seed_plan.py --topup` (its header has the command) plans the missing ones as
  part 24 from scenes not yet listed. (The run: the lists gave 535, part 24 the other 5; the teacher kept 600 of
  the 849 scenes it built.)
  Each scene starts up to 3 deg off the start pose, drawn again until the arm is clear (`--start-jitter-deg 3`).
- Pictures are stored so that a frame depends on its own picture only (`picture_store.py`), and every dataset
  carries a gate file that `merge_parts.py` checks. At the chosen quality (qp 23, K7 2026-11-27) the whole dataset
  is 51.3 GB of video (103 GB while the parts and the merged copy both existed).
- **Is a part right?** `scripts/v6_check.py`: both worker scripts exit 0 whatever the part did, and a short part
  still finalizes. It checks the cameras and the storage setting, reads the gate's frames back, compares a re-made
  part's joint readings and commands with v5's bit for bit and a recorded part's episodes per zone with its plan,
  and cuts the five review videos (three cameras side by side) for K7's look before a training.

```bash
python view_scene.py --cams --rig trio --world crate23 --layout-rig base --seed 10023030   # look at it (window)
# read-only rehearsals (these HAVE run): the re-make's path on old episodes, the recorder's on the real lists
# p00 and p01 (2026-11-27: 25 of 25 kept in both, every cell at its quota, 20-25 minutes; notes section 27)
python remake_pictures.py dry --shots ../outputs/v6/remake_dry/shots
python generate_truss.py --teacher --no-dr --no-yolo --rig trio --layout-rig base --world crate23 \
    --start-jitter-deg 3 --noise-share 0.5 --retries 6 --seeds seed_plan_v6/p00.jsonl \
    --seed-start 10100000 --episodes 25 --dry --repo-id krish5831/v6_dry
# K7 2026-11-27: the dataset is krish5831/blush_sim_teacher_v6 (never ..._v5), a trial of one part of each first.
V6=krish5831/blush_sim_teacher_v6
G="--teacher --no-dr --no-yolo --rig trio --layout-rig base --world crate23 --start-jitter-deg 3 --noise-share 0.5 --retries 6"
# the trial (these HAVE run, from the repo root, 2026-11-27: 25 of 25 in both parts, 11 and 35 minutes, 3.3 and
# 3.6 GB at the peak, the merge's gate 300 of 300; notes section 28). The two p00 parts are part 0 of the real run.
sim/scripts/remake_parts.sh ${V6}_old 0 1 1
GEN_ARGS="$G" SEEDS_DIR=sim/seed_plan_v6 sim/scripts/record_parts.sh ${V6}_new 10100000 0 1 1
python sim/merge_parts.py ${V6}_trial ${V6}_old ${V6}_new          # merges + runs the gate
(cd sim && python scripts/v6_check.py parts ${V6}_old ${V6}_new && python scripts/v6_check.py merged ${V6}_trial ${V6}_old ${V6}_new)
# the rest (these HAVE run, K7's go 2026-11-27, 09:52-21:51: the same six workers as six jobs of
# scripts/sim_queue.sh, three at a time; notes section 28). Three workers of one kind, then the other kind (a part
# peaks at 2.8-3.9 GB; both kinds at once would break the memory rule). 2 h 23 min for the re-make, 9 h 19 min for
# the recording (a part took 23-111 min). ⚠️ Each worker has a fixed list of parts, so the last 4.5 hours ran on
# two workers, then one.
for w in 0 1 2; do nohup sim/scripts/remake_parts.sh ${V6}_old $w 3 32 & done
for w in 0 1 2; do GEN_ARGS="$G" SEEDS_DIR=sim/seed_plan_v6 nohup sim/scripts/record_parts.sh ${V6}_new 10100000 $w 3 24 & done
(cd sim && python scripts/v6_check.py parts ${V6}_old ${V6}_new)   # every part; a short recorded part shows here
# parts that ended short of 25 (five did, by one episode each): plan the missing episodes as part 24, record it
(cd sim && python scripts/v6_seed_plan.py --census seed_plan_v6/census.jsonl --plan seed_plan_v6/plan.json \
    --used "seed_plan_v6/p*.jsonl" --topup ~/.cache/blush_sim/truss/blush_sim_teacher_v6_new_p*.jsonl \
    --first-part 24 --oversupply 6 --out seed_plan_v6)
GEN_ARGS="$G" SEEDS_DIR=sim/seed_plan_v6 sim/scripts/record_parts.sh ${V6}_new 10100000 24 1 25
python sim/merge_parts.py $V6 ${V6}_old ${V6}_new                  # 3 min; run it under a memory cap (it fills 7 GB)
(cd sim && python scripts/v6_check.py merged $V6 ${V6}_old ${V6}_new \
    && python scripts/v6_check.py videos $V6 ${V6}_old ${V6}_new --out ../outputs/videos/review_blush_sim_teacher_v6)
# K7's go of 2026-11-28 (these HAVE run): episode 953 out of its part, the old merge deleted (the disk holds one),
# the merge again, the checks, the episode table, the Hub. ⚠️ The Hub upload needs IPv4 on this Wi-Fi (its IPv6
# route to huggingface.co is dead; the job then hangs without a word): that is what the systemd-run flag is for.
(cd sim && python scripts/v6_drop_episode.py ${V6}_new_p06 --seed 10100475 \
    --why "the carried truss knocks the camera post (was episode 953 of the merge); K7 2026-11-28" \
    && python scripts/v6_check.py parts ${V6}_new_p06)
python sim/merge_parts.py $V6 ${V6}_old ${V6}_new
(cd sim && python scripts/v6_check.py merged $V6 ${V6}_old ${V6}_new && python scripts/v6_check.py table $V6 ${V6}_old ${V6}_new)
# ⚠️ The first try (6G cap, no xet limits) was OOM-killed after 45 min; hub_datasets.py now caps hf_xet itself.
systemd-run --user -u blush-upload-v6 -p RestrictAddressFamilies="AF_INET AF_UNIX AF_NETLINK" -p MemoryMax=7G \
    -p MemorySwapMax=0 systemd-inhibit --what=idle:sleep bash -c "cd $PWD && python -u \
    harvest/scripts/hub_datasets.py upload blush_sim_teacher_v6 > outputs/v6/upload_v6_resume.log 2>&1"   # ALL VERIFIED
```

Training: `sim/colab_train_act_v6.ipynb` (batch 64, learning rate 3e-5 constant, dropout 0; its cell 4 runs the
gate). Tests: `EXTRA="--world crate23 --layout-rig base" sim/scripts/colab_tests.sh ...`. The two guards outside the
policy (`--start-guard`: the policy is not started when the cue has no target box; `--clip-actions`: its commands
stay inside the range of its training data) are the standard for policy tests since 2026-11-27 (K7): the three test
scripts (`colab_tests.sh`, `test_all_checkpoints.sh`, `train_and_test.sh`) pass both, `GUARDS=""` switches them
off, and `checkpoint_table.py` names the guards of every row. `eval_truss.py` by itself still runs without them, so
an old checkpoint re-run by hand compares with the earlier tables. ⚠️ Not run yet through the scripts.

## lerobot commands against the sim (`--robot.type=so101_mujoco`)

The sim is a lerobot robot plugin (`plugin/`), so the normal lerobot tools run on it. The wrappers in
`scripts/` mirror `harvest/scripts/` flag for flag (same timings, codec, camera names) and run a truss scene,
rig `birdseye` unless `RIG=base`. The task string is `generate_truss.TASK`. Extra flags pass through to lerobot.

⚠️ In real-time mode (teleop, record, rollout) the truss scene runs about 8x slower than real time
(`check_plugin.py`: p95 ~290 ms per step against a 33 ms budget, 2026-11-08), so teleop and recording on it lag.
⚠️ `record_sim.sh` can't record `observation.environment_state` (the box + cut point as numbers) the way
`generate_truss.py` does.

| Sim | Real equivalent | What |
|---|---|---|
| `scripts/teleop_sim.sh` | `~/teleop.sh` | leader → sim arm, MuJoCo window + rerun with both cameras |
| `scripts/record_sim.sh [--resume]` | `harvest/scripts/record.sh` | teleop demos into `$SIM_DATASET` (a placeholder, never recorded) |
| `scripts/replay_sim.sh <ep> [ds]` | `lerobot-replay` | play an episode back on the sim arm (real datasets too) |
| `scripts/train_sim.sh <recipe> [ds]` | `harvest/scripts/train_act.sh` | training recipes; the header lists them all. `act-truss` is the next run |
| `scripts/rollout_sim.sh eval\|run\|pi05 <policy>` | `harvest/scripts/rollout.sh` | run a policy on the sim arm; policies trained on the box numbers need `eval_truss.py` instead |

**What the cameras record** (`OVERLAY=`): `yolo` by default when the truss YOLO is trained
(`../runs/yolo_truss/truss_v1/weights/best.pt`, or `YOLO_WEIGHTS=...`), else `true_box`; `OVERLAY=yolo` without
weights is refused. `OVERLAY=none` records raw frames.
- `yolo`, rig `birdseye`: every truss YOLO detection as a red box + class + confidence on both cameras, plus
  the green target box and cut-point cross on the birdseye. The target is picked among the ready trusses on the
  scene's first frame and then held; the true box fills in when YOLO misses.
- `true_box`: only the green box + cross, from the sim's truth.
- rig `base`: the box + cross go onto the base camera from the sim's truth; the claw camera stays clean.

The terminal says which (`scene <n> target: <truss> of <k> ready, YOLO picked it (...)` or the true box and
why), plucks and cuts are printed, and `✅ target truss in the crate` counts only the target.
Sim frames can also be re-rendered without boxes from the state log.

`DRYRUN=1 scripts/<script>.sh ...` prints the lerobot command instead of running it. MuJoCo window:
**N** = new vine layout (press it in lerobot-record's reset period), Ctrl + right-drag = pull a tomato.
The sim reports `robot_type=so_follower` like the real arm, because `lerobot-edit-dataset merge`
refuses mixed robot types. Sim and real are told apart by the dataset name.
Full sim state per frame goes to `~/.cache/blush_sim/states/<session>/` for re-renders, with every
frame's raw YOLO output, the target, and the weights' sha256 (new weights change the training images).

## Setup (once)

```bash
./fetch_so101.sh                  # SO-101 MJCF + meshes into assets/so101 (gitignored, ~16 MB)
pip install -e plugin             # registers --robot.type=so101_mujoco in the env (lerobot-mj4)
python build_finray_meshes.py     # only after changing the finger design; needs numpy shapely trimesh manifold3d
```

`assets/finray/` is committed: the printed fin-ray parts as metre meshes in the MJCF body frames, plus
`chain.json`, the fingers' plate geometry, which the truss fingers are built from too.

## Checks

```bash
python check_tomato_release.py    # the tethers hang, release above threshold, fall free (one truss)
python check_scene.py             # unit mapping, truss layouts, the full scene at the start pose, cameras (both rigs)
python check_truss_cut.py         # the blades cut 3-5 mm stalks and the pads hold the truss while shaking
python check_plugin.py            # the plugin through lerobot on a truss scene: features, timing, AV1 episode, rerun, rig base, YOLO view
```

All print PASS/FAIL and write nothing (`check_plugin.py` uses a temp dir it deletes). ⚠️ `check_plugin.py`'s
timing checks fail on the truss scene (Known gaps) and swing with machine load: on 2026-11-22 (MuJoCo 4.0.1) the
send_action + get_observation p95 was 9.6 ms in one run and 158.5 ms in the next, with other jobs running.
Known failures on 4.0.1 (2026-11-22): `check_scene.py`'s gripper line (follower_white's open stop is 116.8°, the
MJCF's 117.6°) and `check_truss_cut.py`'s 5 mm stalk under the violent shake (see "MuJoCo 4.0.1" above).
`check_teacher.py` (the teacher's tests) is slow; run it under a memory cap as its docstring says.

## Files

| File | What |
|---|---|
| `scene.py` | Greenhouse (laser-cut dimensions), SO-101 facing the vine row with the finger model (rigid cut-and-hold tips in every truss scene; the soft fin-ray version only for `expert.ArmIK`'s kinematics) + palm, crate, `birdseye` + `arm/claw` cameras and always the `base` camera (its bracket only in rig "base" scenes). `compose()` puts them together |
| `tomato.py` | One fruit and its tether (pedicel lean 15–45° + swing, fruit hanging off-vertical, visual calyx). Each fruit hangs on a soft weld; `Detacher` switches it off once its force stays above the fruit's break force (OrchardBench fruit logic). `truss.py` builds its fruit from these |
| `truss.py` | A truss on a cuttable stalk (one free body on a sprung knuckle weld); `TrussCutter` cuts it when both blades press it |
| `truss_scene.py` | Crowded truss scenes, 1-2 ready trusses with a cut pose, the crate |
| `truss_target.py` | The start frame: target truss, its box and cut point (YOLO or true box), YOLO labels |
| `target.py` | IoU, YOLO-to-truth matching and the reach mask, used by `truss_target.py` |
| `arm_map.py` | lerobot units (`use_degrees=false`) ↔ sim joint angles through `follower_white.json`, the way the real follower converts them |
| `lens.py` | The InnoMaker 130° lens on MuJoCo's pinhole cameras: render wider, remap through a fisheye model (OpenCV `cv2.fisheye` K, D). ⚠️ Guessed from the spec; a calibration in `cameras.json` replaces it |
| `cameras.py` | Renders `birdseye`, `base` and `claw` through the lens (`RIG_CAMERAS`: which two the policy gets); true boxes from the segmentation render |
| `../harvest/yolo_overlay.py` | Draws the YOLO view; shared with the real recordings and rollout |
| `yolo_worker.py`, `yolo_client.py` | The YOLO in the `ripeness` env (no ultralytics in the lerobot-mj4 env); frames through `/dev/shm`. Needs weights |
| `expert.py` | Shared arm motion for the truss expert: `ArmIK`, `Plan`, min-jerk, timing constants |
| `truss_ik.py`, `rrt.py` | IK for the cut pose; RRT-Connect routes around what the arm mustn't touch (from S.H.E.A.R) |
| `truss_expert.py` | The scripted truss harvester (cut, carry, release, home; miss + recovery; takeovers for DAgger) |
| `randomize.py` | Domain randomisation per scene seed (own RNG stream, so the layout doesn't change) |
| `truss_teacher.py` | The deterministic closed-loop teacher (v5): the source of every dataset since v3 (`generate_truss.py --teacher`) |
| `generate_truss.py` | Truss episodes from the scripted expert or the teacher: dry run, judge, record |
| `dagger_truss.py` | DAgger: policy drives, expert takes over, recorded into the truss dataset |
| `eval_truss.py`, `rollout_truss.py` | A truss policy in the sim, graded / just watched (windows; `eval_truss.py --headless` for batches) |
| `rescue.py` | The "is the policy failing?" gate of `eval_truss.py --hybrid --trigger failing` |
| `pick_checkpoint.py` | Tests every checkpoint of a training run by rollouts (`--watch` while it trains) |
| `merge_parts.py`, `replay_check.py` | Merge a dataset recorded in parts; replay recorded episodes to check they reproduce |
| `heldout_v3.jsonl`, `heldout_v3b.jsonl`, `heldout_v5.jsonl` | Held-out test scenes (seeds the teacher solves); the v3 ones belong to the old crate |
| `view_scene.py` | The window on a truss scene; `--cams`, `--rig birdseye\|base`, `--overlay`, `--yolo-weights`, `--leader` reads the real leader |
| `check_*.py` | Checks (`check_teacher.py`: the teacher's own tests, slow, under a memory cap) |
| `build_finray_meshes.py`, `fetch_so101.sh` | Finger meshes in `assets/finray/`; the SO-101 model into `assets/so101/` |
| `yolo_truss/` | The truss YOLO: dataset from the sim's truth, training, frozen-test eval |
| `scripts/` | lerobot wrappers (below), `train_and_test.sh`, `record_parts.sh`, `checkpoint_table.py`, `review_videos.py` |
| `scripts/capped_ripeness_python.sh` | The ripeness env's python in its own 3 GB memory scope (the YOLO worker) |
| `scripts/postmortem_v5/` | The v5 post-mortem's diagnostics (own README; they stay on the `lerobot` env, MuJoCo 3.8.1) |
| `scripts/mujoco4/` | The 3.8.1 vs 4.0.1 comparison behind the port (2026-11-21) |
| `whatif/` | November what-if patches and offline searches behind the teacher's constants (own README) |

## The layout

K7's call (2026-10-20): the arm base faces the vine row R1 (turned 90° left from facing down the
aisle, which reached only a third of the tomatoes) and the crate stands on its right, down the
aisle. Only trusses with a cut pose (`truss_ik.py`) and a clear approach are made ready. Each scene
starts with the arm tucked to its left (`scene.START_NORM`), clear of fruit, posts and crate, until the
first leader command snaps it to your pose. The MuJoCo window opens behind the robot, so its left and
right are yours.

## The fingers

The finger model comes from the printed fin-ray geometry (`chain.json`, from `finray_gripper.py`) as plates:
front flank, back flank, ribs and tip cap, joined by sprung hinges where the ribs meet the flanks, with the
ribs pinned to the back flank. As soft TPU fingers (`scene.FINRAY_K_MID_N_PER_MM`, 2 N/mm, a guess) they
gripped single fruit; on trusses the tip blades didn't cut (the finger curled round the stalk, twisting the
blades off it). Truss scenes use the same shape near-rigid (`scene.RIGID_FINGER_K_N_PER_MM`, PLA, K7
2026-11-03) with the blade + pad inserts on the tip caps.

## Traps found so far

- ⚠️ **Friction cones.** Grasping needs `cone="elliptic"` + `impratio`. With MuJoCo's default pyramidal
  cones, a squeezed 10 g fruit crept out of the fingers at 0.1 N.
- ⚠️ **Contact softness scales with the fruit's mass.** With MuJoCo's default `solref` the 10 g fruit
  sank up to 13 mm into rigid fingers and slid out. The fingers now set the contact (`priority`) and
  are stiff; the softness lives in the finger hinges.
- ⚠️ **Palm collider.** The fin-ray stubs are visual only. A box stands in for the gripper body
  between the fingers; without it, a squeezed fruit slides back through the palm.
- ⚠️ **Fingers in group 2, not 3.** They're visual + collision in one geom, and group 3 is hidden,
  which left them out of the claw image.
- ⚠️ **One renderer per model.** A `mujoco.Renderer` is bound to the model it was made with.
- ⚠️ **The start pose.** With the base facing the row, the joint zero (arm straight out) starts inside
  the vines, the old folded pose leans into row 0's floor rail, and a fully folded elbow presses
  into the shoulder so the servo can't hold it. `START_NORM` avoids all three.
- ⚠️ **Camera renders go through EGL.** A GLFW camera renderer starting while the MuJoCo window's thread
  starts GLFW tripped a GLFW assertion and aborted the process (1 run in 2).
- ⚠️ **Segmentation renders blend ids at edges.** The offscreen buffer is multisampled, so two
  neighbouring fruits' ids average to a third geom's id. Stray "target" pixels gave a 23 px fruit a
  107 px true box. `cameras.true_box` keeps only the target's real blobs.
- ⚠️ **Join the viewer thread on close.** `viewer.close()` returns before the render loop has stopped.
  Opening the next scene's viewer, or exiting, while it still runs hung the process at exit.
- ⚠️ **Frames through a pipe cost 4 ms.** Two 640x480 frames per call pushed a frame past 20 ms;
  they go through a `/dev/shm` file instead.

## Known gaps

- ⚠️ **The truss scene is too slow for real time** (about 8x, see the lerobot section). Teleop, `record_sim.sh`
  and `rollout_sim.sh` lag on it; scripted episodes (`generate_truss.py`) don't, since they step the sim
  exactly 1/30 s per frame.
- ⚠️ **The finger design is a guess** until K7 prints and mounts the real cut-and-hold fingers: blade and pad
  sizes and the rigid stiffness (`scene.py`, cut-and-hold section).
- ⚠️ **The lens is a guess from the retail spec** (130° diagonal, 103° horizontal at 1080p), with
  640x480 assumed to be a 4:3 crop. That gives 72° x 52° at 640x480, and ripe fruit 19–36 px across in the
  birdseye (median 26, measured in the old single-fruit scenes). If the camera squashes 16:9 instead
  of cropping, horizontal FOV is wider (set `lens.ASPECT = "squash"`). Calibrate before trusting the images.
- **The label text doesn't reach the policy.** At the policy's input resolution the boxes survive, the ~3 px
  text doesn't. Per-class box colours would carry the class if that matters.

## Unverified (needs the real rig)

- **Camera intrinsics + lens distortion** (`lens.py`, guessed from the spec), the **birdseye mast pose** (the
  generator's design pose; the mast isn't printed yet) and the **base camera's bracket pose** (design guess,
  nothing printed). The claw camera is on the stock SO-101 wrist mount, which the sim already uses.
- **The crate's exact spot and size** (`truss_scene.CRATE_CENTRE`, `CRATE_SIZE`): "on the robot's right" is K7's, and so
  is "make the crate bigger" (23 x 28 cm since 2026-11-17, grown toward the row); the numbers are a guess.
- **Contact and plant constants**: break force, stalk size and stiffness, finger stiffness and friction.
- **Filament colours** (`PLA_RGBA`, `TPU_RGBA`).
- Checked by K7 with the leader (2026-10-20): joint directions and poses (`arm_map.SIGN`).
- Decided by K7 (2026-10-20): the base faces R1, the crate stands on its right.

## Status

- ✅ Tethers (`check_tomato_release.py`), truss scenes (`check_scene.py`), cut-and-hold fingers
  (`check_truss_cut.py`), truss YOLO (`truss_v1`, sim-only), scripted expert, DAgger.
- ✅ Leader → sim: K7 drove the sim with the leader (2026-10-20, on the old single-fruit scene): joints and
  poses match. Nobody has teleoperated a truss scene yet, and it lags in real time (Known gaps).
- ✅ `blush_sim_scripted_v2` (formerly `blush_sim_truss_v2`, rig base): 200 scripted, kept 200 of 534 attempts in
  397 min, 25 % miss + recovery, 20 stay-home (`run_v2_rig_base.log`, 2026-11-06).
- ✅ Teacher v5 and dataset `blush_sim_teacher_v5` (800 episodes, 2026-11-19), recorded on MuJoCo 3.8.1.
- ⚠️ Policy: `act_teacher_v5` (ACT on dataset v5) scores 19/100 alone and 60/100 with the teacher stepping in, against
  86/100 for the teacher. Post-mortem in progress (`scripts/postmortem_v5/README.md`); nothing trains or records
  until it is done.
- ✅ Simulator on MuJoCo 4.0.1 since 2026-11-21 (env `lerobot-mj4`).
- ⬜ Re-render tiers · ⬜ Real episodes + training
