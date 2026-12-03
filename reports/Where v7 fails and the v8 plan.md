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
  then the policy never closes at all in 21 scenes: 50/100. That is consistent with a close timed by each plan's own
  clock rather than by the sight of the stalk in the jaw. v6b64 hesitates too at 25 (12 scenes), v7 more (21). ACT's averaging of overlapping plans: 63/100, no better: it never hesitates, but the
  plans made from further away still weigh in.
- **On 100 new scenes v7 scores 60/100** (57 weighted to heldout_v5's mix of the two halves), with the same failures
  in the same place. v6b64 scores 59 on the same scenes. Over both lists it is 122 vs 116 of 200 (p 0.58), so v7 is
  not measurably better than v6b64. The extra data traded one failure at the close for another.
- **v7's DAgger round taught the jaw to back off near the stalk.** In 211 of its 300 rescues the teacher first moves
  the jaw away from the stalk (to the standoff, or an escape move from a median 16 mm), and only 80 slide straight in.
  That fits v7 hesitating more than v6b64. It may also be why the 600 extra episodes moved the total by about 0.
- **v8 step 0 (run 2 Dec): the same policy played differently gains nothing.** Ten settings, no training: fewer
  planned actions per plan (75, 50), a refiner that re-aims the arm near the stalk, two checkpoint blends, and an
  inference delay like the real arm's. None gains on both test lists. Playing fewer actions per plan only swaps one
  failure at the close for the other. The refiner helps by the crate but costs more in the near half. Blends make it
  worse. A real-arm delay of 100 ms costs nothing; at 333 ms more fruit gets knocked off.
- **v8 step 1 (run 2 Dec): the 211 back-off rescues are what made planning every 25 frames worse.** Without them the
  jaw never closes in 6 of 200 scenes at 25 per plan (v7: 45), and the policy scores 113 of 200 there against v7's 94
  (p 0.05). At 100 per plan, where v7 does not hesitate, nothing changes: 116 against v7's 122 (p 0.55). So the
  policy without them scores the same at either interval, and no policy beats v7 at 100 per plan.
- **v8 step 2 (recorded 3 Dec, 00:18 to 07:58): 300 kept rescues from 874 scenes; 277 of them slide in.** The
  other 23 go back by the standoff first (the jaw was stuck just outside the 4 cm line) and can be left out. ⚠️ The
  round is recorded with a jump at the hand-over: the teacher starts its slide on the nearest point of its own
  path, not where the arm stands (first command a median 6.5 joint units from the arm, 71 % of the 277 at 5 or
  more). In a replay of the trial's 25 kept rescues, about 4 in 10 first draw the jaw 1 cm or more away from the stalk.
  Two changed takeovers are written and replayed on 38 scenes, nothing recorded with either: both take out the
  jump and the frozen rescues (8 → 1 → 0); the one that goes straight in also takes out the draw-back (the jaw
  moving 1 cm or more away from a still stalk: 18 → 10 → 0 of 38; counting scenes where the stalk itself moved,
  20 → 12 → 4) and cut all 38. **By the recorder's own keep rules, run on replays of the trial's 80 scenes, each
  changed takeover would keep 35 rescues where the takeover as recorded keeps 21 (replayed) or 25 (recorded).**
  ⚠️ Nearly all of that gain is on the 38 scenes the takeovers were built on. **On 74 fresh scenes (the round's
  first part, replayed 3 Dec) the old takeover would keep 21, the leg way 30 and the straight way 32; scene by
  scene the straight way keeps every rescue the old one keeps plus 11.** K7 left the choice to that table: the
  round is recorded again with the straight takeover, and the back-off rescues are left out of v8.
  Their kept rescues start without the jump; with the straight one none draws back from a still stalk. What is
  left: with a changed takeover a start with the arm or pads already on the truss can still freeze (leg 2,
  straight 3 of 80 scenes; the takeover as recorded freezes in 9, mostly without such a start). Any effect on a
  trained policy is not known.
- **v8's training (3 Dec, 17:04 to 22:57): 99 of 200, below v7's 122. v8 is not better than v7.** The policy
  trained on v7 without the back-off rescues plus the 313 new slide-in rescues (`act_teacher_v8s5b64`, v7's recipe)
  solves 52 of 100 on heldout_v5 and 47 of 100 on heldout_v7. Scene by scene against v7 20k: 24 scenes only v8
  solves, 47 only v7 solves (p 0.01), so it is shown to be worse. Against the same data without the new rescues
  (step 1, 116 of 200) it is 17 lower, which is not shown to be a difference (p 0.07). The near half of the row is
  as before (80 of 110; v7 85). The loss sits in the half by the crate: 19 of 90, against v7's 37. There the truss
  is lost at the cut far more often than in step 1 (25 scenes against 9). The rescues were meant to cut the closes
  beside the stalk. The kind they start from, a close with the stalk more than 6 mm short of the blade, did fall
  (28 to 20), but the closes beside the stalk as a whole did not (61 scenes, step 1 59). Looked at after the
  result: planning every 25 frames, as when the rescues were recorded, v8 scores 61 of 200 (v7 94, step 1 113). It
  no longer hesitates (3 scenes never close) but closes beside the stalk in 94, in 75 of them with the jaw
  already past the stalk. **v7 20k stays the policy to beat.**
- **v8:** first test v7 without the 211 back-off rescues (a laptop retrain, no recording). Then a DAgger round whose
  rescues slide in and close from near the stalk, recorded with the policy planning every 25 frames. Add the
  cool-down with weight averaging that is already on the list. A camera nearer the crate end is a separate, rig-level
  decision, to be checked on paper first. Measure 70 % on 200 scenes (both lists), scene by scene against v7 20k.
  How much any of this gains is unknown.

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
- **v6b64 hesitates at 25 as well, but less** (58 vs its 57 at 100; never closed in 12 scenes, 5 of them in the near
  half, against v7's 21 and 16; `fail_buckets.py` on notes 33's run). Both are consistent with a policy that learned
  "close about 1.4 s after planning" more than "close when the stalk is in the jaw". That fits the v6 teacher, which
  closes on a fixed clock (0.2 s settle, 0.65 s close): in most demonstrations the close comes a fixed time after
  arrival. The evidence is the 21 scenes and the sawtooth above, not a direct test. Only v7's 600 new episodes break that pattern: the wobbles hold an offset and line up before closing, and
  the DAgger rescues line up from wherever the policy left the jaw. They are 600 of 1,998.

## What v7's DAgger round taught

v7's 300 DAgger episodes were recorded with the policy planning every 25 frames. In each one the teacher took over
when the policy was failing, and only the teacher's part was recorded (notes 33). How the teacher began matters: the
first frames of a rescue show the jaw open near the stalk, which is exactly where v7 now hesitates.

| How the recorded rescue began (`handoff_leg` in the DAgger logs) | Rescues | Jaw to stalk at the hand-over (median) | Within 40 mm |
|---|---|---|---|
| Slide straight in, line up, close | 80 | 20 mm | 80 |
| Back off first ("escape"), then come in again | 100 | 16 mm | 88 |
| Back to the standoff, then come in again | 111 | 36 mm | 63 |
| Re-planned after a failed rejoin | 9 | | |

- **In 211 of the 300 rescues the first thing the teacher does is move the jaw away from the stalk**, most often from
  closer than 4 cm. The policy sees the same picture, jaw open just short of the stalk, labelled "back off" about
  2.5 times as often as "go in and close". Averaged into one answer, that reads as "wait here". It fits the 12 n25
  scenes parked about 2 cm short, and v7 hesitating more than v6b64.
- **This is a likely reason, not a proven one,** why the 600 extra episodes moved the total by about 0 (122 vs 116 of
  200). It can be tested without recording anything (item 1 below).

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
  two lines of sight cross at a flatter angle, so position along them is less certain. **This fits, but it is
  untested:** the arm's pose and the crate also change along the row, and v6b64 at 640x480 did no better.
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

Ranked by what the evidence supports and by cost. Recording and training need K7's go; item 0 needs neither.

**Status, 3 Dec 17:05** (K7 gave the go for items 1-4 on 2 Dec): item 0 done, no gain. Item 1 done: the hesitation
is gone and the loss at 25 per plan with it; at 100 per plan nothing changes (below). Item 2: the trial is recorded
and checked, and the full round is recorded as designed (3 Dec 00:18 to 07:58: 12 parts of 25 kept rescues = 300,
every part separately named and nothing merged; the stored videos of all 12 parts pass the check, at both sizes). ⚠️
A check on 3 Dec corrects an earlier claim of this report: about 4 in 10 kept rescues begin by moving the jaw 1 cm
or more AWAY from the stalk, in a jump (below; measured on a replay of the trial's 25, not on the round's 300). Two
changed takeovers are written and replayed (in `eval_truss.py` as `--join-from-here`, default off). By the
recorder's keep rules on replays (`--dry-keep`, nothing stored) each would keep 35 rescues on the trial's 80 scenes
against 21 for the takeover as recorded (⚠️ 38 of those 80 are the scenes the takeovers were built on), and on 74
fresh scenes the leg way 30 and the straight way 32 against 21. **K7's answers to the three open questions (3 Dec,
about 10:00): the back-off rescues are dropped (v7's 211 and the round's); planning every 50 frames is to be
tested first and adopted only if it gains, otherwise v8 plans every 100 as v7 (tested 3 Dec on item 1's policy:
58 against 61 on heldout_v5, 64 against 55 on heldout_v7, 122 against 116 of 200, p 0.47; not a gain on both
lists, so v8 plans every 100); and the takeover is decided by the fresh-scene table, which says straight. So
the round was recorded again with the straight takeover (same policy, roll-out and seeds; the first take stays
on disk and is packed for Drive), and v8 is trained on v7 without its 211 back-off rescues plus the new slide-in
rescues, at 320x240 as v7.** The second take is in (3 Dec, 10:35 to 16:46): 336 kept rescues, of them 313
slide-ins; their first command sits a median 0.62 norm units from the arm and never 2 or more, where the first
take's sat 6.54 away (item 2). **The v8 training ran 3 Dec 17:04 to 22:57** (`act_teacher_v8s5b64`: 2,100 episodes,
986,609 frames, v7's recipe). **Its 20k checkpoint scores 99 of 200 against v7's 122 (p 0.01) and step 1's 116
(p 0.07): not better than v7 (item 2, "Result, 3 Dec 23:38").** The teacher's freeze in a takeover is traced to its path follower and a fix is in
the code, switched off (item 2).
Item 3 is done: the cool-down from v7 20k shows no gain (116 of 200 against 122, below). Item 4 is done on paper
(below).

0. **The same policy played differently: done 2 Dec, no gain** (K7 2026-12-02: "try playing around with things
   like chunk size, refiner, blend and inference delay"). v7 20k, nothing trained, 100 scenes per setting on
   heldout_v5, then the best one on heldout_v7. New code: `eval_truss.py --inference-delay D` and `--refine-aim K
   --refine-mode keep|no-later` (`sim/plan_exec.py`; off = exactly the old play, checked against lerobot's own code).
   Logs and tools: `outputs/notes/2026-12-02_v8_step0/`.

   | Setting (v7 20k unless named) | heldout_v5 | Scene by scene against v7 20k: both / only it / only v7 / neither | p |
   |---|---|---|---|
   | as tested so far: 100 planned actions per plan | **62** (rerun 60) | | |
   | 75 per plan | 61 | 47 / 14 / 15 / 24 | 1.00 |
   | 50 per plan | 61 | 46 / 15 / 16 / 23 | 1.00 |
   | refiner, close kept as planned | 63 | 48 / 15 / 14 / 23 | 1.00 |
   | refiner, close never later | 64 | 47 / 17 / 15 / 21 | 0.86 |
   | ... the same on heldout_v7 (v7 20k there: 60) | **51** | 39 / 12 / 21 / 28 | 0.16 |
   | blend of 15k + 20k | 49 | 41 / 8 / 21 / 30 | **0.02** |
   | blend of 10k + 15k + 20k | 57 | 48 / 9 / 14 / 29 | 0.40 |
   | 90 per plan, no delay (the base for the two below) | 58 | 51 / 7 / 11 / 31 | 0.48 |
   | delay 3 frames (100 ms) | 58 | against no delay: 56 / 2 / 2 / 40 | 1.00 |
   | delay 10 frames (333 ms) | 57 | against no delay: 53 / 4 / 5 / 38 | 1.00 |

   - **Fewer actions per plan swap one failure for the other.** At 50: cut and lost at once 12 -> 7, closed beside the
     stalk 17 -> 22 (all 22 closed; none hesitates as at 25). The total stays, as at 25 (50/100). The close follows
     the plan's clock, whatever the clock.
   - **The refiner** (once a plan holds the close, plan again every 10 frames and let only the arm follow; the jaw
     keeps the close time or may close earlier) really ran: it switched on in all 100 scenes, a median 4 new plans
     before each close, and the close came when first planned in 135 of 139. Over both lists, the half by the crate
     gained (21 scenes only it solves against 11, p 0.11) and the near half lost (8 against 25, p 0.005); in all
     115/200 against v7's 122. In the near half the first aim was usually right and the new plans made more closes
     beside the stalk (never cut 29 against 20 on heldout_v7). **A refiner only for targets by the crate** is the
     obvious next idea; both lists helped find it, so it needs a fresh test list to be judged.
   - **Blends make it worse:** averaging in 15k (22/100 on its own) pulls 20k down. On v6b64 the 15k-25k blend lost too
     (53 against 57). Averaging weights belongs in a cool-down with a falling learning rate (item 3).
   - **A real-arm delay of 100 ms costs nothing** (the same answer in 96 of 100 scenes). At 333 ms the successes hold
     (57) but more fruit gets knocked off (12 scenes against 5): keep the real arm's delay near 100 ms.
   - ACT's averaging of overlapping plans at 0.1 (one more setting to close that question) has not run: there was
     no free slot beside the step 1 training. No combination was tested: no setting gained on both lists, so there was nothing to combine.
1. **Test whether the back-off rescues hurt: retrain on v7 without them.** Take the 211 rescues that begin by backing
   off out of v7: 1,998 → 1,787 episodes. Keep the 80 slide-ins and the 9 re-plans. Each part's eval log names
   every recorded rescue's start in recording order, and merge_parts.py's order maps them to episode numbers. Train at 320x240 on the laptop
   with v7's recipe (20k updates, about 6 h, no recording) and test at 100 and 25 on both lists. If never-closed at 25
   falls back toward v6b64's 12 and success rises, the data was the problem. If nothing changes, it was not, and item
   2 needs rethinking. Cheapest decisive step.

   **Result, 2 Dec** (`act_teacher_v7nobackoff_s5b64`, 20k updates; the readout was written down before the
   training; `outputs/notes/2026-12-02_v8_step1/`). Scene by scene against v7 20k:

   | Test | Without the 211 | v7 20k | Both / only it / only v7 / neither | p |
   |---|---|---|---|---|
   | heldout_v5, 100 per plan | 61 | 62 | 43 / 18 / 19 / 20 | 1.00 |
   | heldout_v7, 100 per plan | 55 | 60 | 41 / 14 / 19 / 26 | 0.49 |
   | **both lists, 100 per plan** | **116** | **122** | 84 / 32 / 38 / 46 | **0.55** |
   | heldout_v5, 25 per plan | 57 | 50 | 33 / 24 / 17 / 26 | 0.35 |
   | heldout_v7, 25 per plan | 56 | 44 | 29 / 27 / 15 / 29 | 0.09 |
   | **both lists, 25 per plan** | **113** | **94** | 62 / 51 / 32 / 55 | **0.05** |

   - **The hesitation is gone.** At 25 per plan the jaw never closes in 6 of 200 scenes (v7: 45; v6b64 on
     heldout_v5: 12 of 100); by the strict trace rule 4 (v7: 33). So the back-off rescues did cause it.
   - **At 25 per plan success rises with it:** 113 against 94 of 200 (p 0.05). The gain is all in the near half
     (77 of 110 against 55); by the crate it is 36 of 90 against 39.
   - **At 100 per plan success is not shown to change:** 116 against 122 of 200. v7 does not hesitate there (0 of
     200 never close), so there was nothing to remove.
   - Put together: without the 211 rescues the policy scores the same whether it plans every 25 or every 100 (113
     and 116), while v7 loses 28 scenes at 25 (122 to 94). The outcome written down beforehand ("never-closed falls
     and success rises: the data was the problem") holds at 25 per plan only.
   - Described after the fact, not tested: at 100 per plan it closes beside the stalk more often (59 scenes against
     37) and loses the truss at the cut less often (9 against 23). In 28 of its 59 closes beside the stalk, the
     stalk was more than 6 mm short of the blade (v7: 2 of 37).
   - Its own checkpoints on heldout_v5: 10k 49, 15k 42, 20k 61 (v7: 52 / 22 / 62).
   - Open, K7's call: whether v8's data keeps the 211 rescues, and whether v8 plans every 25 or every 100.
2. **A DAgger round that closes from near the stalk.** With v7 20k (or item 1's policy) planning every 25 frames,
   the teacher takes over when:
   - the jaw has waited near the stalk without closing (a new trigger),
   - it starts closing with the stalk outside the cutting zone, or
   - it is stuck short.

   From within about 4 cm it slides in, lines up and closes: it never backs off first. (As recorded, about 4 in 10
   kept rescues do draw the jaw back 1 cm or more before they come in: see the checks below.) Today `--slide-on-mm 40`
   only does that when the way in is clear, otherwise it rejoins via the standoff. Back off only when sliding in
   would hit something. v7's round shows the size is not the lever (300 rescues, about 0 net). The content is.

   **Trial, 2 Dec** (dev 639cb16: `--wait-mm 30 --wait-s 2 --slide-unless-blocked`; v7 20k planning every 25 frames;
   80 fresh scenes from seed 10600000; recorded at 640x480 as v6). The policy finished 20 scenes without help. In 12
   the gate fired after the damage was done (9 a neighbour already swung 15 mm or more), so those had no rescue. The
   teacher took over in 48 and 35 of those ended in the crate. **25 were kept (31 % of the scenes): all 25 begin with
   the slide-in** (none goes back by the standoff, no slide was blocked), 20 of them on the new trigger (the jaw within 30 mm of the
   stalk for 2 s without closing). Of the 23 rescues not kept, 7 never cut (the teacher froze, see the checks), 9
   moved a neighbour or knocked a fruit off, 4 stalled a joint, 2 never lined the stalk up, 1 missed the crate. A kept rescue is about 350 frames and 27 MB of video
   at 640x480. 300 kept means about 970 scenes.

   **Checks on the trial, 2 and 3 Dec** (replays with a per-frame trace, nothing recorded;
   `outputs/notes/2026-12-02_v8_dagger/`):
   - **The 7 that never cut: the teacher froze on its slide with the jaw open.** An earlier version of this report
     said the jaw closed beside the stalk; it never closed. In 6 of the 7 the policy had already pushed the jaw
     past the stalk when the teacher took over. The teacher then moved back along its slide path and stopped
     part-way, with the arm free, until the scene's 45 s ran out. **Cause, replayed on 3 Dec with the teacher's sag
     correction logged:** 5 of the 7 froze again. In 4 of them the sag correction had taken the hand-over offset
     for sag, and held the arm back by as much as the teacher's next step asked it forward. The fifth is thrown
     4 cm off the stalk by the first command and then rests against a contact.
   - ⚠️ **Correction, 3 Dec: about 4 in 10 kept rescues begin by moving AWAY from the stalk.** This report said they
     do not retreat (1 of 25). That measure looked along the line from the jaw to the stalk, which points sideways
     when the stalk stands beside the jaw, so a pull-back along the fingers did not show on it. Measured as the
     distance from jaw to stalk, in the replay of the 25 kept scenes: it grows by 1 cm or more in 10 of the 24 that
     cut, by 2 cm or more in 4 (most 5 cm), within the first two to four frames. The stalk itself stays still in 9
     of the 10. The reason is the teacher's path: it does not go straight to the stalk, it first goes back onto
     its planned approach line and comes in along that. In 5 of these 10 scenes the stalk was already within 5 mm
     of the middle of the open jaw (in its closing direction). The pull-back was not needed to cut on the 38
     replayed scenes: a takeover that goes straight in cut all 38 (below).
   - **A slide-in rescue starts with a jump, and the jump is that move away.** The teacher's first recorded command
     is a median 7.4 joint units from where the arm stands (19 of the 25 at 5 or more). In a normal teacher episode
     it is 1.6, in v7's 211 back-off rescues 1.2. In the replay the jaw moves a median 14 mm in one frame. v7's own
     80 slide-in rescues have the same jump (7.8; 66 of 80 at 5 or more), and both policies trained on them. No run
     exists without them, so whether it harms is unknown. The round's 277 slide-ins have it too (6.5; 196 of 277
     at 5 or more), its 22 back-offs do not (1.7). The round takes the jumping rescues from 80 to about 380.
   - **Two changed takeovers (`--join-from-here leg` and `straight`), written and replayed on 3 Dec; nothing is
     recorded with either.** "Leg": the teacher starts its slide at the arm's own position and joins the rest of
     its planned path. "Straight": from the arm straight to the end of the slide, without going back onto the
     planned approach line.

     **Would their rescues be kept? The trial's 80 scenes, three ways (3 Dec).** The recorder's keep rules run on
     a replay and nothing is stored (`--dry-keep`). These are all 80 scenes the trial played, so not picked by
     how they ended. ⚠️ But 38 of them are the scenes both takeovers were written and first tried on (the 38 of
     the table further down), and the gain sits there: 14 of the leg way's 16 extra rescues and 15 of the
     straight way's 17. The other 42 scenes hold only 10 takeovers, none of them a freeze of the old takeover:
     there the changed takeovers keep 2 each, the old one 0, and all 5 of their freezes fall there. So 44 % is a
     number from scenes the takeovers were built on (the fresh scenes follow below). A replay also does not
     repeat a run exactly: the takeover as recorded, replayed, would keep 21
     where the recording kept 25 (6 scenes flip, 5 one way and 1 the other; p 0.22). That is the size of the
     noise, so both columns are shown.

     | 80 scenes each | recorded trial | as recorded, replayed | leg | straight |
     |---|---|---|---|---|
     | policy alone | 20 | 20 | 21 | 23 |
     | dropped before a takeover (none for a blocked way in) | 12 | 13 | 14 | 10 |
     | takeovers | 48 | 47 | 45 | 47 |
     | **kept / would be kept** | **25** | **21** | **35** | **35** |
     | ... as a share of the scenes played (95 % range) | 31 % (22 to 42) | 26 % (18 to 37) | 44 % (33 to 55) | 44 % (33 to 55) |
     | not kept: never cut (frozen until the scene ended) | 7 | 9 | 2 | 3 |
     | not kept: a servo at its force limit | 4 | 4 | 1 | 2 |
     | not kept: the stalk never lined up in the jaw | 2 | 3 | 0 | 1 |
     | not kept: a neighbour moved over 15 mm | 5 | 5 | 2 | 1 |
     | not kept: a fruit came off | 4 | 4 | 4 | 3 |
     | not kept: truss not all in the crate | 1 | 1 | 1 | 2 |

     Scene by scene, the leg way keeps 16 the replayed old takeover does not and loses 2 (p 0.001); the straight
     way 17 and 3 (p 0.003). Against the recording itself: 12 and 2 (p 0.01), 13 and 3 (p 0.02). On the 40 or so
     scenes where both runs handed over at the same moment for the same reason, so that the takeover is the only
     difference: 14 and 0, 14 and 2. Leg against straight: 2 and 2, no difference. Every kept rescue is a
     slide-in. Of the extra ones, 13 of 16 and 14 of 17 are scenes where the old takeover froze, stalled a servo
     or never lined up. Of the few it loses, only two are a straight takeover failing where the old one worked.

     | the kept rescues, hand-over to the close | as recorded, replayed (21) | leg (35) | straight (35) |
     |---|---|---|---|
     | first command, joint units from the arm (median) | 5.1 | 0.1 | 0.1 |
     | ... 5 or more | 11 | 0 | 0 |
     | largest jaw move in one frame (median) | 15.8 mm | 2.2 mm | 1.5 mm |
     | jaw-to-stalk distance grows 1 cm or more | 9 | 9 | 2 |
     | ... of those, with the stalk itself moved under 3 mm (the jaw drew back) | 9 | 8 | 0 |
     | arm touches the target truss before the close | 21 | 27 | 9 |
     | a neighbour moved 5 mm or more after the hand-over (the rule is 15) | 0 | 3 | 4 |

     So a kept rescue from either changed takeover starts where the arm stands. With the straight one none draws
     back from a still stalk, and three in four reach the close without touching the truss. The neighbour row is
     the scenes, not the takeover: three of those rescues are scenes where the old takeover froze and never
     carried the truss past its neighbour, with the same 6, 12 and 12 mm in leg and straight; on the 18 scenes
     kept in all three the most is 5, 5 and 7 mm.

     ⚠️ What is left: a start with the arm or its pads already on the target truss. All 5 freezes of the changed
     takeovers began that way (leg 2 of 12 such starts, straight 3 of 13; none of the 32 and 33 starts without a
     touch froze). The command runs ahead of the held arm, the teacher's sag correction winds up, and the slide
     runs backwards. In one of the five the leg way got through where the straight way froze: its first
     way-points took the jaw 9 mm back out, which freed the pads. So a draw-back can do real work when the
     pads start on the truss; it did in that one scene. The old takeover's freezes are another thing: 8 of its
     9 began without a touch.

     ⚠️ Looked at again in the traces on 3 Dec (`sag_along.py` in the notes): the five freezes are two different
     things. Three are the teacher's own path follower. Its sag correction is meant to count only the error
     sideways to the path, but with the arm held just past the end of the slide it also piles up error along
     the path; once that pile is larger than the look-ahead the target sits behind the arm, and the arm walks
     back to where the slide began and stays. A switch that makes the correction count the sideways error only is
     in the code, off by default (`--cross-sag`, `TrussTeacher.sag_cross_only`); with it off a plain teacher
     episode comes out byte for byte as before. Replayed with it on (3 Dec, 13:02): the two walk-back scenes,
     three runs each way, walked back in 5 of 6 runs without it and in none of 6 with it, and on the 74 fresh
     scenes nothing else moves (31 would be kept against 32; the 31 takeovers that began at the same moment in
     both runs: 24 kept in each, the same time to the close). ⚠️ It is not a cure for a start with the pads on
     the truss: those rescues then go through, but with a jerk of 12 to 17 mm in one frame when the contacts let
     go. It stays off; the second take is recorded without it. The other two are an arm jammed against the truss (in one of
     them by a part other than the pads): that arm does not move at all, and no setting of the follower cures it.

     **The same on fresh scenes (3 Dec, 10:24).** The round's first part: 74 scenes none of the takeovers was
     built or picked on, replayed three ways with the same keep rules, nothing stored.

     | 74 scenes each | as recorded | as recorded, replayed | leg | straight |
     |---|---|---|---|---|
     | policy alone | 20 | 21 | 19 | 18 |
     | dropped before a takeover | 12 | 12 | 15 | 13 |
     | takeovers | 42 | 41 | 40 | 43 |
     | **kept / would be kept** | **25** | **21** | **30** | **32** |
     | ... as a share of the scenes played (95 % range) | 34 % (24 to 45) | 28 % (19 to 40) | 41 % (30 to 52) | 43 % (33 to 55) |
     | frozen until the scene ended | 7 | 8 | 2 | 2 |
     | kept slide-ins: largest jaw move in one frame (median) | | 13.2 mm | 2.4 mm | 2.2 mm |
     | kept slide-ins: jaw drawn 1 cm or more away from a still stalk | | 7 of 18 | 4 of 27 | 0 of 29 |
     | kept slide-ins: arm touches the target truss before the close | | 16 of 18 | 18 of 27 | 7 of 29 |

     Scene by scene against the replayed old takeover, the leg way keeps 9 more and loses none (p 0.004), the
     straight way 11 more and none (p 0.001); where both runs handed over at the same moment for the same
     reason, 7 and 8 more, none lost. Against the recording itself: 8 more and 3 lost (p 0.23), 9 and 2
     (p 0.07). ⚠️ The same takeover run twice flips 6 of the 74 scenes, and the recorded part stops at its 25th
     kept rescue, so the paired rows carry the result, not single counts. Leg against straight: 0 and 2. So the
     gain holds on scenes the takeovers were never tried on, at about the size the trial's scenes showed (43 %
     against 28 % here, 44 % against 26 % there). Both changed takeovers froze on the same 2 scenes, both with an
     arm part other than the pads on the truss at the hand-over; neither is the walk back.

     **K7's call (3 Dec, about 10:00): drop the back-off rescues, and the takeover is decided by this table.**
     Decided: the round is recorded again with the straight takeover. Its kept rescues start where the arm
     stands and none draws back from the stalk, where 7 of the old takeover's 18 do; a draw-back at the stalk is
     the behaviour the back-off rescues taught. Same policy, same roll-out and the same seeds per part as the
     round, new dataset names (`krish5831/blush_sim_teacher_v8_straight_pNN`), 28 kept per part so that about 25
     per part are left once the back-off rescues (about 1 in 11) are taken out. The new switch is not on in it:
     its own replays had not run when the recording began. Notes: `outputs/notes/2026-12-03_v8_dagger_straight`.

     **The second take (3 Dec, 10:35 to 16:46).** 12 parts of 28 kept rescues = 336 (128,807 frames), from 778
     played scenes and 446 takeovers (the first take: 300 from 874 scenes and 512 takeovers). All 24 stored sets (full size and 320x240) read back with 0
     frames differing. What was recorded, measured on the stored data (frame 0 pairs the policy's state with the
     teacher's first command; largest arm joint, norm units):

     | Kept slide-ins | Episodes | First command from the arm: median | 2 or more away | Largest one-frame arm move in the first second: median |
     |---|---|---|---|---|
     | first take (old takeover) | 277 | 6.54 | 273 (99 %) | 4.72 |
     | second take (straight) | 313 | 0.62 | 0 | 0.71 |

     23 of the 336 are not plain slide-ins and are left out of the training: 22 back-off rejoins and 1 that fell
     back to the old way in after a failed rejoin (first command 17 from the arm).

     **v8's training set** (`krish5831/blush_sim_teacher_v8_s5`, local): v7's 1,998 episodes + the 336 = 2,334
     episodes, 1,085,902 frames; the merged videos pass the picture check (14,004 frames, 0 differ). Left out: v7's
     211 back-off rescues and the 23 above. **The training sees 2,100 episodes, 986,609 frames: item 1's 1,787
     episodes plus 313 slide-in rescues (15 % of the episodes, 12 % of the frames).** Run `act_teacher_v8s5b64`,
     started 3 Dec 17:04, v7's recipe exactly (20k updates, 320x240); the training's log reports those two
     counts. How it will be read was written down before the recording was in
     (`outputs/notes/2026-12-03_v8_dagger_straight/TRAINING_READOUT.md`): its 20k against v7 20k at 100 per plan
     on 200 scenes, scene by scene, then against item 1's 20k, then the failure buckets. Notes:
     `outputs/notes/2026-12-03_v8_train`.

     **Result, 3 Dec 23:38** (`readout.sh` → `readout_040000.txt` in those notes; the training ran 17:04 to
     22:57, 5 h 53 min, loss 0.08 at the end). All three policies: 20k updates, 100 actions per plan, the same
     200 scenes with the same settings (checked: scene, cut point and fruit count equal for all 200).

     | 20k checkpoint, 100 per plan | heldout_v5 (100) | heldout_v7 (100) | both (200) |
     |---|---|---|---|
     | v7 (`act_teacher_v7s5b64`) | 62 | 60 | 122 |
     | item 1: v7 without the 211 back-off rescues | 61 | 55 | 116 |
     | **v8: item 1's data + 313 slide-in rescues** | **52** | **47** | **99** |

     | v8 against | both solve | only v8 | only the other | neither | sign test p |
     |---|---|---|---|---|---|
     | v7, 200 scenes | 75 | 24 | 47 | 54 | 0.01 |
     | item 1, 200 scenes | 69 | 30 | 47 | 54 | 0.07 |

     Per list against v7: heldout_v5 13 / 23 (p 0.13), heldout_v7 11 / 24 (p 0.04); against item 1: 18 / 27
     (p 0.23) and 12 / 20 (p 0.22).

     - **"Better than v7" (more than 122 of 200) is not met, and v8 is shown to be worse than v7** (p 0.01).
     - **Against item 1, the same data without the new rescues, no difference is shown** (17 scenes lower,
       p 0.07). So the rescues did not help; that they hurt is not shown.
     - What I wrote down beforehand ("total within about 10 scenes of v7 either way, more likely a little above
       than below") was wrong: it is 23 below.
     - Its own checkpoints on heldout_v5: 10k 47, 15k 26, 20k 52 (v7: 52 / 22 / 62; item 1: 49 / 42 / 61).

     Where the failures sit (`buckets.py`, 200 scenes each; a description after the fact, not a test):

     | | ok | never cut: closed beside the stalk | never cut: never closed | lost at the cut | lost later | spoiled |
     |---|---|---|---|---|---|---|
     | v7 | 122 | 37 | 0 | 23 | 5 | 13 |
     | item 1 | 116 | 59 | 1 | 9 | 4 | 11 |
     | v8 | 99 | 61 | 0 | 27 | 3 | 10 |

     | success by half of the row | near half (110) | half by the crate (90) |
     |---|---|---|
     | v7 | 85 | 37 |
     | item 1 | 82 | 34 |
     | v8 | 80 | 19 |

     | closed beside the stalk: where the stalk was (z along the fingers) | n | short of the blade (z < -6 mm) | within 6 mm | past (z > 6 mm) |
     |---|---|---|---|---|
     | v7 | 37 | 2 | 13 | 22 |
     | item 1 | 59 | 28 | 13 | 18 |
     | v8 | 61 | 20 | 24 | 17 |

     - The count the rescues were aimed at, closes beside the stalk with the stalk more than 6 mm short of the
       blade, went from 28 to 20. The closes beside the stalk as a whole did not fall (59 to 61): more of them now
       happen with the stalk within 6 mm of the blade line (13 to 24).
     - Trusses lost at the cut went from 9 to 27, and 25 of the 27 are in the half by the crate (item 1: 9 of 9
       there; v7: 16 of 23).
     - The near half is unchanged within a few scenes. The half by the crate fell to 19 of 90: closes beside the
       stalk 42, lost at the cut 25.
     - ⚠️ Not tested, so no cause is claimed: one training run per policy (how far two runs of the same recipe
       differ is not measured); the picture and joint statistics v8 is normalised with are the merged set's, a
       little different from v7's and item 1's; and the rescues were rolled out with v7 planning every 25 frames,
       while v8 is tested planning every 100 (the last one looked at just below).

     **After the fact, 4 Dec 00:21: v8 planning every 25 frames** (`readout_n25.txt` in the same notes; the same
     200 scenes and item 1's test command apart from the checkpoint; against item 1's own 25-per-plan runs).
     Not part of the verdict above: it was run after the result was known, to see whether the rescues help in the
     setting they were recorded with. They do not.

     | 20k checkpoint, 25 per plan | heldout_v5 (100) | heldout_v7 (100) | both (200) |
     |---|---|---|---|
     | v7 | 50 | 44 | 94 |
     | item 1 | 57 | 56 | 113 |
     | **v8** | **31** | **30** | **61** |

     Scene by scene over 200: against v7 at 25, only v8 18, only v7 51; against item 1 at 25, 20 / 72; against
     v8 itself at 100 per plan (99), 20 / 58. All three p under 0.001.

     | 25 per plan, 200 scenes | ok | never cut: never closed | never cut: closed beside the stalk | lost at the cut | lost later | spoiled |
     |---|---|---|---|---|---|---|
     | v7 | 94 | 45 | 35 | 7 | 5 | 14 |
     | item 1 | 113 | 6 | 51 | 12 | 3 | 15 |
     | v8 | 61 | 3 | 94 | 18 | 8 | 16 |

     - v8 does not hesitate (3 scenes never close; item 1: 6; v7: 45). It closes beside the stalk instead: 94
       scenes, 60 of them in the near half (item 1: 17; v7: 10) and 34 by the crate (34; 25).
     - In 75 of those 94 the jaw had already gone more than 6 mm past the stalk when it closed (short 4, within
       6 mm 15, past 75; item 1: 13 / 13 / 25 of 51; v7: 2 / 5 / 28 of 35), a median 11 mm off to the side.
     - So the planning interval is not what held v8 back: at 25 it is worse than at 100, and worse than both
       other policies at 25. Why the jaw runs past the stalk is not looked into.

     What was estimated before that, for the record: at 44 % kept (33 to 55) 300 rescues need
     about 680 played scenes instead of 874, about 4 to 6 hours at three jobs with nothing else running (the
     round's parts took 1.07 minutes per played scene), half an hour for the check, 12 GB of disk. With the same
     seeds per part, every part would be a paired comparison with the round on disk. ⚠️ Two things this rests
     on. The 44 % comes from scenes the takeovers were built on (above). And it is a like-for-like repeat: the
     same policy rolled out the same way (v7's 20k, planning every 25 frames). With item 1's policy the same 80
     scenes gave 13 kept rescues, not 25 (below), so which policy a second round rolls out, and how long it
     takes, follows from the two questions before this one.

     Leg or straight: the count of kept rescues does not choose (35 and 35). For the straight way: no draw-back
     from a still stalk (0 of 35 against 8) and far fewer touches of the truss on the way in (9 of 35 against
     27). For the leg way: starts with the pads already on the truss (9 of 12 kept against 7 of 13, a scene or
     two). Whether a jump or a draw-back in the rescues harms a trained policy is not measured: v7's own 80
     slide-in rescues have the jump, and no run exists without them.

     **What each takeover does, on 38 picked scenes** (the trial's 25 kept rescues and 13 of its failed ones;
     replayed before the keep check existed; picked by their outcome, so the cut counts say little):

     | 38 scenes each | takeover as recorded | leg | straight |
     |---|---|---|---|
     | frozen until the scene ended | 8 | 1 | 0 |
     | cut | 30 | 37 | 38 |
     | ended in the crate | 27 | 36 | 36 |
     | first command, joint units from the arm: median / most | 5.5 / 40.3 | 0.1 / 0.7 | 0.1 / 0.7 |
     | largest jaw move in one frame: median / most | 19 mm / 36 mm | 2 mm / 6 mm | 1 mm / 4 mm |
     | jaw-to-stalk distance grows 1 cm or more before the close | 20 | 12 | 4 |
     | ... of those, with the stalk itself moved under 3 mm (the jaw drew back) | 18 | 10 | 0 |
     | jaw travelled to the close, for a net 18 mm (median) | 55 mm | 34 mm | 19 mm |
     | arm touches the target truss before the close | 37 | 26 | 12 |
     | stalk pushed 5 mm or more before the close (most 9 mm in all three) | 12 | 3 | 5 |
     | start with the jaw already past the stalk | 13: 6 cut, 7 froze | 16: 15 cut, 1 froze | 18: all cut |

     Both take out the jump and the freezes. The leg way keeps a draw-back in a quarter of its rescues. With the
     straight way the distance still grows 1 cm or more in 4 scenes, but in none of them with a still stalk: in
     two the stalk itself was pushed 8 mm (the leg way does the same there), one is the scene that went wrong
     (below, stalk moved 3.6 mm), one comes 1.3 s in (stalk moved 3.4 mm). A jaw that only waits or is stuck
     shows a 1 cm growth in 0 to 1 of 38. So the pull-back was not needed to CUT on these 38, and by the keep
     check above such rescues are kept as often as the leg way's. The straight way also touches the target less
     on the way in.
     In about 11 of the 38 scenes the two changed takeovers drive the same line.

     ⚠️ Not cured by either: when contacts hold the arm at the hand-over, the teacher's sag correction still
     winds up and the slide runs backwards. One scene of 38 in each: the leg way froze once, the straight way
     once closed 8 mm short of the blade line and lost the truss. On the 80 scenes above: leg 2, straight 3.

     **The check of the way in.** With `--slide-unless-blocked` a scene is dropped when the way in would hit
     something. The round dropped 4 scenes for that (the first four ever). Replayed three ways: the takeover as
     recorded blocks all 4 again, the leg way 2, the straight way 2 of the 3 that reached the same moment. Where
     a changed takeover found its own way free, it went in and the truss ended in the crate. 4 scenes: this shows
     the check works both ways, not how often.

     Not measured: any effect on a trained policy. Nothing has been trained on either kind of rescue, and
     nothing is recorded with a changed takeover.
   - **The round as designed fits one of four combinations.** 20 of the 25 kept rescues come from the "waited"
     trigger, and the waiting only shows with v7's data played at 25 per plan (21 of 100 scenes never close; step
     1's policy 2; at 100 per plan 0 and 1 of 200).
   - **The same trial with item 1's policy** (the same 80 scenes, 3 Dec; a recording run, not a policy test): the
     teacher took over in 34 scenes against 48 and 13 rescues were kept against 25: 8 slide-ins and 5 that go back
     by the standoff. Takeovers because the jaw waited near the stalk fell from 36 to 15. A round recorded with that
     policy would need about three times the scenes for each kept slide-in (10 against 3.2).
   - **The round, 3 Dec (00:18 to 07:58; v7 20k, the trial's command, 12 parts of 25 kept rescues).** 1,033 seeds
     drawn; for 159 the teacher had no plan; 874 scenes played. The policy finished 235 alone (224 ended in the
     crate). 127 were dropped without a rescue, because a rescue could no longer pass the keep rules or reach the
     stalk: in 60 a neighbour's fruit had already swung, in 43 the truss was not in the crate in time (27 cut and
     lost from the jaw, 16 with a fruit already off), in 20 a fruit was already off when the jaw stuck or waited, and
     in 4 the way in was blocked (the first four times that answer came). The teacher took over in 512: **300 kept
     (34 % of the scenes played)**, 58 frozen until the scene ended (57 of the 480 slide-ins, 12 %), the rest not
     kept (never cut, never lined up, truss not all in the crate, a joint at its force limit, a fruit off, a
     neighbour moved). Kept by trigger: waited 205, stuck 84, closing short 6, harm 5. 63.7 minutes of data at
     640x480.

     | | scenes played | policy alone | dropped, no rescue | takeovers | frozen | kept |
     |---|---|---|---|---|---|---|
     | trial (2 Dec) | 80 | 20 | 12 | 48 | 7 | 25 |
     | round, 12 parts | 874 | 235 | 127 | 512 | 58 | 300 |

   - **Back-offs in the round: 22 of the 300, and one more that is not a clean slide-in.** When the jaw is stuck
     just outside the 4 cm line, the teacher goes back by the standoff, as the switches say. In one more the way
     back was blocked and the teacher joined its slide from where the arm stood. Of these 23, 21 stood 34 to 65 mm
     from the cut point and two far off (24 and 37 cm). None of this kind in the trial. Each part's log names them
     (`handoff_leg`), so they can be left out, as v7's 211 were: **277 slide-in rescues** without them.
   - The trial drew 104 seeds. For 24 the teacher had no plan, and those were skipped before the policy played:
     80 scenes were played.
3. **Cool-down with weight averaging** (already on K7's list): 5k updates with the learning rate falling to 0 and
   `--ema.enable=true`, on the laptop (about 1.5 h, no Colab units). It targets the checkpoint-to-checkpoint
   reshuffling (10k vs 20k: 38 / 24 / 14). Expected 0-5 points; worth doing at the end of any v8 run.

   **Result, 3 Dec** (`act_teacher_v7s5b64_cool`: v7 20k + 5k updates, rate 3e-5 to 0, 1 h 25 min;
   `outputs/notes/2026-12-02_v8_step3/`). The one candidate fixed beforehand, the final averaged weights, at 100 per
   plan against v7 20k: **116 of 200 against 122** (both 84, only it 32, only v7 38, neither 46; p 0.55).
   heldout_v5 55 against 62, heldout_v7 61 against 60. **No gain shown.** It gets the jaw closer (median 5.0 and
   4.3 mm from the cut point) and loses the truss at the cut more often (30 scenes against 23); that is a
   description after the fact. The live weights and the earlier checkpoints were not tested. The training's
   memory stayed flat (6.9 GB) with the decoder cache sized to the dataset.
4. **A camera nearer the crate end** (a rig decision). The half by the crate is seen from 0.44 m at a 49° crossing.
   Whether that causes its misses is untested. Check candidate posts on paper first with `whatif/camera_score.py`
   (pixels per mm, crossing angle, stalk and blade seen before the cut, room for the arm and the carried truss). Only
   if one scores well, re-render v7's pictures from the saved states (`remake_pictures.py`, no re-recording) and
   retrain.

   **On paper, 2 Dec** (`outputs/notes/2026-12-02_v8_step4/`; nothing re-rendered, nothing trained). The best spot
   for a third lens is 5 cm behind rail R0 beside the arm, 42 cm up. With today's two lenses it gives the half by
   the crate a 3D fix of the cut point at the start in 98 % of 90 scenes (today 72 %) and a 3D error of 4.8 mm
   (today 6.5). The arm stays 5.1 cm or more from its post. Plants or the carried truss come within 4 cm of the
   post in 4 of 120 recorded episodes, against 3 of 120 for today's upright. **It does not see the cut better:**
   stalk and blade seen before the cut 94 %, at the cut 89 %, as today. v7's misses by the crate are at the close,
   so the gain is unknown and could be small. Testing it means re-rendering v7's pictures with a fourth picture and
   a retrain (several hours; K7's go needed).
5. **Fruit knocked off** (5-8 scenes per list; the teacher's own 4 failures): lower priority. Most come with a
   misplaced close.

**How much this gains is unknown.** v7's data round moved the total by about 0, so no number is promised. 70 %
means +10 on each list, about a quarter of today's failures, almost all of them at the close.

## How to know v8 reached 70 %

- One list of 100 carries about ±9 points (95 %), and heldout_v5 picked 20k as the best of three, so its 62 is
  flattering. On the new scenes v7 20k scores 60 (57 at heldout_v5's mix of halves), so the honest baseline is
  about 60, and both lists together give 122/200.
- Test v8 on both lists (200 scenes, 70 % = 140), with the same settings, and compare it with v7 20k scene by scene
  (an exact sign test on the scenes only one of them solves). At 200 scenes the interval is about ±6.5 points.
- Say beforehand which planning interval is v8's (25 or 100), so the number is not the best of several tries.
- Step 0 tries about ten settings. Choose on heldout_v5 and confirm on heldout_v7, so the confirming number is not
  the best of ten tries. If heldout_v7 ends up being used to choose as well, make a fresh list for v8's final number
  the same way (teacher dry run, about 1 h).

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
