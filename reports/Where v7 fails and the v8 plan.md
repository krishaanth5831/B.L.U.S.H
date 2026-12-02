# Where v7 fails, and what v8 needs to reach 70 %

> 2026-12-01/02, project sim. Policy `act_teacher_v7s5b64`, checkpoint 040000 (20k updates, trained at 320x240 on
> the laptop; notes 34). Policy-only tests: world crate23, layout rig base, both guards, 320x240 pictures. Unless a
> row says otherwise, the policy plans once every 100 frames, as in every score so far. Success = part of the truss
> in the crate, nothing else cut, no fruit off (K7 2026-11-29). Raw material: `outputs/notes/2026-12-01_v7_failures/`.
> A per-frame trace exists for every scene of the reruns (`eval_truss.py --trace`).

## In short

- **Almost every failure happens at one moment: when the jaw closes on the stalk.** Of v7's 38 failures on the 100
  test scenes, 17 close beside the stalk and never cut it, and 12 cut it with the stalk near the fingertips and drop
  it at once. After a clean cut, carrying and releasing rarely fail: 4 trusses lost later, and 5 delivered with a
  fruit knocked off.
- **The close is decided about 1.4 s before it happens, while the jaw is still 2 to 4 cm from the stalk.** The
  policy then plays that plan without looking again. The further away the jaw was at that last look, the worse the
  result: 73 % success under 2 cm, 29 % beyond 4.5 cm.
- **The half of the row next to the crate is where it misses.** Success is 41/51 in the near half and 21/49 in the
  half by the crate. There, both fixed cameras are 1.5 times further away and see the target from a narrower angle.
  The jaw closes more than 1 cm off in 14 of 49 scenes, against 2 of 51 in the near half. The arm does not hide
  the target from the cameras when the policy decides (4 of 29 failures).
- **Planning more often does not fix it on its own.** Planning every 25 frames stops the shallow cuts (12 → 3), but
  then the policy never closes at all in 21 scenes: 50/100. The close follows each plan's own clock, not the sight
  of the stalk in the jaw. ACT's averaging of overlapping plans: 63/100, no better: it never hesitates, but the
  plans made from further away still weigh in.
- **On 100 new scenes v7 scores 60/100** (57 weighted to heldout_v5's mix of the two halves), with the same failures
  in the same place. v6b64 scores 59 on the same scenes. Over both lists it is 122 vs 116 of 200 (p 0.58), so v7 is
  not measurably better than v6b64. The extra data traded one failure at the close for another.
- **v8:** teach the close from what the claw camera sees (a second DAgger round at the stalk, recorded with the
  policy planning every 25 frames, plus demonstrations whose close comes after a varying wait). Then let it plan often
  near the stalk, and add the cool-down with weight averaging that is already on the list. A camera nearer the crate
  end is a separate, rig-level decision, to be checked on paper first. Measure 70 % on 200 scenes (both lists),
  scene by scene against v7 20k.

## The tests behind this

| Run (all v7 20k unless named) | Scenes | Success | Notes |
|---|---|---|---|
| The standing test (1 Dec, 12:41) | heldout_v5, 100 | 62 | the score in the tables |
| Same again, with per-frame traces | heldout_v5, 100 | 60 | same answer in 94 of 100 scenes (58 both, 36 neither) |
| Planning every 25 frames | heldout_v5, 100 | 50 | traces |
| ACT's averaging of overlapping plans (`--ensemble 0.01`, a plan every frame) | heldout_v5, 100 | 63 | traces |
| **100 new scenes** | heldout_v7, 100 | **60** | traces; the list is new (below) |
| v6b64 20k on the new scenes | heldout_v7, 100 | 59 | for comparison |
| Videos of 8 scenes (6 failures, 2 successes) | heldout_v5, 8 | 2 | the same 8 answers as the standing test |

`sim/heldout_v7.jsonl` is new: 100 scenes from seeds 9990000+ and 9995000+, a range nothing recorded, tuned or
tested before. They were picked the way heldout_v5's were: the teacher's clean dry run had to solve the scene
(README recipe, now with `--world crate23 --rig trio --layout-rig base`).

## Where the failures are

| Bucket (heldout_v5) | v7 20k | v7 20k again | v6b64 20k |
|---|---|---|---|
| Success | **62** | **60** | **57** |
| Never cut: the jaw closed beside the stalk | 17 | 20 | 26 |
| Cut, then lost at once (stalk near the fingertips) | 12 | 11 | 5 |
| Held, then lost before the crate | 4 | 3 | 2 |
| In the crate, but a fruit came off (or another truss was cut) | 5 | 6 | 10 |

- **Every failed close is a close in the wrong place, not a missing close.** In all 17 never-cut scenes the jaw did
  close, about 1 cm from the stalk (median 11 mm). The lost cuts closed with the stalk a median 5.9 mm short of the
  blade, toward the fingertips. The arm had already stopped or was barely moving: 12 of 12 traced, none still
  pushing in (`close_timing.py`; v6b64 30k showed the same, notes 31).
- **v7 against v6b64, scene by scene:** v7 solved 13 of v6b64's 26 never-cut scenes and 5 of its 10 spoiled ones,
  but it failed 18 scenes that v6b64 solved. Failed closes in total (never cut + lost at the cut) went 31 → 29.
  The +5 came mostly from fewer fruit knocked off, not from better closes.
- **After a clean cut, little goes wrong** (the drop autopsy of the traced rerun). Trusses that were held let go over
  the crate (41) or slid out of the jaw over it (16); 3 were let go beside it.
- **The fruit that comes off** in the spoiled scenes belongs to the target truss in 3 scenes, one fruit each (shaken
  off). In 2 scenes a neighbouring truss was stripped. The teacher's own 4 failures here are all a fruit off.

## The close is decided too early, from too far away

The policy plans a 100-frame chunk (3.3 s) and plays it to the end. The close falls 0.9 to 2.2 s after the last
plan before it (median 1.35 s; almost always the plan made at frame 100). At that last plan the jaw is still 2 to
4 cm from the stalk.

| Jaw to stalk when the policy last planned before the close (traced rerun) | Scenes | Success |
|---|---|---|
| under 20 mm | 30 | 73 % |
| 20-30 mm | 33 | 67 % |
| 30-45 mm | 20 | 55 % |
| over 45 mm | 17 | 29 % |

In never-cut scenes the jaw was a median 40 mm away at that last plan; in successes, 23 mm. The obvious fix is to
plan again close to the stalk, and that test was run:

| How often the policy plans (heldout_v5) | Success | Closed beside the stalk | Never closed at all | Lost at the cut | Spoiled | Lost later |
|---|---|---|---|---|---|---|
| every 100 frames (the standing test) | 62 | 17 | 0 | 12 | 5 | 4 |
| every 25 frames | 50 | 20 | 21 | 3 | 4 | 2 |
| every frame, averaging the overlapping plans | 63 | 21 | 0 | 11 | 3 | 2 |

- **Planning every 25 frames ends the shallow cuts** (12 → 3): looking again near the stalk, the policy pushes in
  far enough.
- **But it stops closing.** In 21 scenes the jaw never closes:
  - In 12 of them it parks about 2 cm short and stays there.
  - In 5 it sits with the stalk inside the cutting zone for 3 to 34 s without closing.

  Each new plan again puts the close about 1.4 s into its own future, so the close keeps moving away. In scene
  9975041 the jaw command sits at 27 (open for the approach). It starts to fall only in the last frames of each
  25-frame plan (to 24-25), and jumps back to 27 when the next plan starts. This goes on for 40 s, with the stalk
  7-9 mm from the jaw's cut point. The near half of the row suffers most (41 → 27 of 51), and the half by the crate
  gains a little (21 → 23 of 49).
- **ACT's own averaging does not hesitate, and does not help** (63 vs 62; 11 scenes only it solves, 10 only the
  standing test solves; near half 42 vs 41, by the crate 21 vs 21). It plans every frame and plays the weighted mean
  of all the plans that cover the moment. With the usual setting (0.01) the older plans weigh slightly MORE than the
  newer ones, so the close is still mostly decided from 2 to 4 cm away. A setting that weights the newest plans more
  is possible in lerobot but untested here.
- **v6b64 behaved the same way** at 25 (58 vs 57, near half worse, far half better; notes 33). So the policy has
  learned "close about 1.4 s after planning", not "close when the stalk is in the jaw". That fits the v6 teacher: it
  closes on a fixed clock (0.2 s settle, 0.65 s close), so in most demonstrations the close comes a fixed time after
  arrival. Only v7's 600 new episodes break that pattern: the wobbles hold an offset and line up before closing, and
  the DAgger rescues line up from wherever the policy left the jaw. They are 600 of 1,998.

## The half of the row next to the crate

Both fixed cameras, "high" and "low", stand on one post at the house's left end (x = 20 mm). The arm stands at
x = 370 mm. Cut points run from 200 to 480 mm along the row, so targets at x ≥ 300 mm (the half next to the crate)
are the far ones for the cameras.

![Where the cameras, the arm, the row and the crate stand, and v7 20k's result on each of the 100 targets](Where%20v7%20fails%20-%20geometry.png)

| | Near half (x < 300 mm) | Half by the crate (x ≥ 300 mm) |
|---|---|---|
| Scenes | 51 | 49 |
| v7 20k success (both runs) | 41 / 40 | 21 / 20 |
| Spread of where the stalk sits in the jaw at the close (robust, x / z) | 3.0 / 3.9 mm | 5.0 / 7.0 mm |
| Closes more than 1 cm off | 2 | 14 (15 in the rerun) |
| Distance from the cameras to the cut point | 0.29 m | 0.44 m |
| Angle between the two cameras' lines of sight | 77° | 49° |
| Cut point visible to "high" when the policy last planned | 51 | 44 |
| ... the arm in the way at that moment | 0 | 6 (4 of the 29 failures) |
| "low" sees through the jaw at the close | 51 | 15 |

- **The aim has no bias.** Across all 100 scenes the jaw's position at the close follows the cut point one to one
  (slope 0.99 along the row, 1.00 in height). The trouble is the spread, which is larger next to the crate. There
  the targets are 1.5 times further from both lenses (fewer pixels per millimetre, even more so at 320x240), and the
  two lines of sight cross at a flatter angle, so position along them is less certain.
- **The arm is not hiding the target** when the policy decides (rays cast from both lenses with the arm in its
  traced pose, `sightlines.py`). At the close itself the jaw stands between the "low" lens and the stalk in 26 of the
  49 scenes by the crate, and never in the near half. That matters only once the policy plans near the stalk.
- **More pixels alone did not fix this half:** v6b64 at 640x480 misses there just as often (19 of 49 closes more
  than 1 cm off).

## Same policy, same scene, same answer; other checkpoints differ

The traced rerun gave the same answer as the standing test in 94 of 100 scenes. So a failure is not bad luck on the
day: 36 scenes fail every time. Between checkpoints it is different:

- 10k and 20k succeed together in 38 scenes, only 20k in 24, only 10k in 14.
- Of 20k's 38 failures, 14 are solved by another v7 run or checkpoint and 14 more only by a v6b64 checkpoint. 8 are solved
  by no policy (the teacher solves them), and 2 the teacher fails too.

Each checkpoint has its own set of hard scenes. Steadier training (a falling learning rate and weight averaging) is
the standard remedy. The one blend tried (v6b64 15k+20k+25k) did not help.

## 100 new scenes

| v7 20k | Scenes | Success | Old rule | First closing + held | Clean | Cut | Never cut | In crate | Closest |
|---|---|---|---|---|---|---|---|---|---|
| heldout_v5 (the standing test) | 100 | 62 | 51 | 57 | 52 | 83 | 17 | 53 | 9.1 mm |
| **heldout_v7, 100 new scenes** | 100 | **60** | 44 | 54 | 54 | 80 | 20 | 48 | 8.9 mm |

- **60/100 on scenes it has never seen.** Near half 44/59 (75 %), half by the crate 16/41 (39 %). The new list has
  more near-half targets (59 against heldout_v5's 51). Weighted to heldout_v5's mix of halves, it scores 57. The 62
  was picked as the best of three checkpoints on heldout_v5, so it was a little flattering. About 60 is the honest
  number.
- **The same failures, in the same place:** never cut 20 (13 by the crate), lost at the cut 11 (8 by the crate),
  spoiled 8, lost later 1. Every scene picked the same target as the list.
- **v6b64 20k on the same 100 scenes:** 59/100 (near half 38/59, by the crate 21/41). Scene by scene: both 40, only v7
  20, only v6b64 19 (sign test p 1.00). Over both lists v7 scores 122/200 and v6b64 116/200 (only v7 43, only v6b64
  37, p 0.58). **v7 is not measurably better than v6b64.** They fail differently: v6b64 misses the stalk more often
  (never cut 29 vs 20), and v7 cuts with the stalk short more often (lost at the cut 11 vs 5). The 600 extra v7
  episodes and the switch to 320x240 traded one failure for the other. That is why v8 has to change the close
  itself, not add more of the same data.

## What v8 should change

Ranked by what the evidence supports. Recording and training need K7's go.

1. **Teach the close from the claw camera, then plan often near the stalk.** The 29 failed closes are the bulk, and
   the 25-frame test shows both halves of the problem: planning near the stalk fixes the depth (12 → 3), but the
   policy will not close on what it sees. Two kinds of data for that:
   - **A second DAgger round at the stalk.** v7 20k runs planning every 25 frames, the way v8 should be deployed, so
     the states it records are the ones that matter. The teacher takes over when the jaw has waited near the stalk
     without closing, when it starts closing with the stalk outside the cutting zone, or when it is stuck short.
     From there it lines up and closes, and only that part is recorded. The machinery exists (`eval_truss --hybrid
     --rejoin --trigger failing --pre-close-mm --teacher-lineup --slide-on-mm --record`); a "waited near the stalk"
     trigger is new.
     v7's DAgger kept 300 of 1,252 scenes, in a 15 h night that also recorded the 300 wobble episodes; the size
     is K7's call.
   - **New teacher episodes whose close comes after a varying wait** at the stalk (the wobble recipe, extended), so
     "close 1.4 s after planning" stops being a shortcut.

   Then train v8 = v7 + the new episodes at 320x240 on the laptop (20k updates about 6.5 h) and test it planning
   every 25 frames and every 100. **Expected:** most of the 29 failed closes are in reach. The 25-frame test already
   shows 12 → 3 for the shallow ones, but the size of the whole gain is a guess. Roughly 66-75 if the hesitation
   goes; no gain if the policy still waits for its clock.
2. **Cool-down with weight averaging, from v7 20k** (already on K7's list). 5k updates with the learning rate
   falling to 0 and `--ema.enable=true`, now on the laptop: about 1.5 h, no Colab units. Test every 1k. It targets
   the checkpoint-to-checkpoint reshuffling (38 / 24 / 14 above). **Expected:** 0-5 points, and steadier checkpoints.
   Do it on v8 as well.
3. **A camera nearer the crate end** (a rig decision). The half next to the crate is seen from 0.44 m at a 49°
   crossing. A lens near the crate end would see those targets from about 0.3 m. Check it on paper first with
   `whatif/camera_score.py` (candidate posts on the crate side: pixels per mm, crossing angle, whether stalk and blade
   are seen before the cut, room for the arm and the carried truss). Only then re-render v7's pictures from the
   saved states (`remake_pictures.py`, no re-recording) and retrain. **Expected:** helps the 14-15 big misses by the
   crate if the policy uses the extra view; v6b64 at 640x480 shows more pixels alone do not.
4. **Fruit knocked off** (5-6 scenes, and the teacher's own 4 failures): lower priority. Most come with a misplaced
   close, so item 1 should shrink them too.

## How to know v8 reached 70 %

- One list of 100 carries about ±9 points (95 %), and heldout_v5 picked 20k as the best of three, so its 62 is
  flattering. On the new scenes v7 20k scores 60 (57 at heldout_v5's mix of halves), so the honest baseline is
  about 60, and both lists together give 122/200.
- Test v8 on both lists (200 scenes, 70 % = 140), with the same settings, and compare it with v7 20k scene by scene
  (an exact sign test on the scenes only one of them solves). At 200 scenes the interval is about ±6.5 points.
- Say beforehand which planning interval is v8's (25 or 100), so the number is not the best of several tries.

## Files

- **Scripts, tracked in the repo** (they work on any run's logs and traces):
  - `sim/scripts/fail_buckets.py`: sorts scenes into the buckets above.
  - `sim/scripts/last_look.py`: the jaw's distance at the last plan before the close.
  - `sim/scripts/sightlines.py`: rays from the fixed lenses at the traced arm poses.
  - Also run on the new traces: `close_timing.py` and `drop_autopsy.py`.
- **One-off scripts and data**, in `outputs/notes/2026-12-01_v7_failures/`:
  - `matrix.py` (scene by scene across runs), `table.py` (the tables above), `sketch.py` (the figure).
  - Logs (`logs/`), per-frame traces (`traces/`), video frames (`frames/`), job lists (`jobs_*.txt`, `launch_c.sh`).
- **The new test list:** `sim/heldout_v7.jsonl`. Its recipe is in `sim/README.md`.
