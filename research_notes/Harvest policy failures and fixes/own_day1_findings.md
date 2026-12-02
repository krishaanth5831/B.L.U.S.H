# Own measurements, 2026-11-29 (project sim; not research: the project's own test results, for mapping papers to failures)

Source: outputs/notes/2026-11-29_day1/PREDICTIONS.md (results sections), notes section 30 of research_notes/Truss grip and carry research/own_sim_measurements.md.

Policy act_teacher_v6b64 (ACT, LeRobot, batch 64, constant LR 3e-5, dropout 0, 3 cameras high/low/claw, env_state numbers + drawn target box as input, chunks of 100 executed open loop), 100 held-out scenes, policy only:
15k 39, 20k 49, 25k 36, 30k 26 /100. The policy ALREADY gets the target (cut point box + numbers) as input.

### 0. Tier 0, from the four 100-scene logs alone (2026-11-29 ~14:15; no new runs)
Funnel per checkpoint (100 scenes; "lost at the cut" = cut but the stalk not in the jaw 0.5 s later, CleanCut.held):

| Step | Never cut | Cut, lost within 0.5 s, never in the crate | Cut + held 0.5 s, not in the crate | In the crate, fruit off | Success |
|---|---|---|---|---|---|
| 15k | 36 | 13 | 10 | 2 | 39 |
| 20k | 25 | 7 | 13 | 6 | 49 |
| 25k | 29 | 24 | 10 | 1 | 36 |
| 30k | 28 | 37 | 9 | 0 | 26 |

(Corrected 2026-11-29 ~14:50: the first version counted 1/3/1/0 trusses twice, "not held 0.5 s" yet in the crate
after a later closing; rows now add up to 100.)

- **The slide after 20k is almost all "lost at the cut": 7 -> 24 -> 37.** Held-then-not-delivered (mostly the crate
  wall, section 2) stays 9-13; never-cut stays 25-36.
- Where the stalk sat in the jaw at the cut (`aim_cut.off_grip_mm`, z = along the fingers, + = deeper than the
  blade), median: held cuts -0.9 / -0.3 / +1.5 / 0.0 mm (15k/20k/25k/30k); lost cuts -6.8 / -1.6 / -4.3 / -8.3 mm.
  Lost cuts are mostly cut too near the fingertips, and more of them are a second closing ("later closing":
  6 / 4 / 8 / 15 of the lost). So the later checkpoints close before the stalk is deep in the jaw.
- The slide sits on the s0 targets: s0 success 17 / 27 / 11 / 8 of 41; the others move little.
- Truss size: 20k solves 28/54 six-fruit, 16/30 seven, 5/16 eight.

### 2. Drop autopsy (2026-11-29 13:57-14:05; `outputs/notes/2026-11-29_drop_autopsy/`, `sim/scripts/drop_autopsy.py`)
The 20 scenes 20k cut but didn't deliver in the 100-scene test, replayed with --video + --trace (policy on the GPU, as
in the 100-scene run). 14 of 20 replays gave the same outcome; 3 succeeded on the replay (9970010, 9970011, 9975001),
1 didn't cut (9975045), 2 differ only in how the cut happened. So these are near-misses that a rerun can flip.
Of the 16 that failed again (from the traces; the end state checked on the side view of all 9 that let go over the
crate):
- 7 carried to the crate, lowered and released over it, but the truss lies ACROSS A CRATE WALL with 1-2 fruit
  outside (`truss_scene.in_crate` needs every fruit inside the 23 x 28 cm outline): 5 over the wall on the right of
  the side view (9970016, 9970055, 9975010, 9975011, 9975032), 2 over the near-left one (9970046, 9970060). Not a
  drop: where it lets go. (The trace's over_crate is the fruit's MEAN position, so it read "over the crate".)
- 1 released inside the crate but lost 3 fruit (9975023).
- 6 fell out of the jaw at the cut (pads lose the stalk within 0.1-1.0 s of the cut, jaw still shut).
- 1 slipped out near the crate during the carry (9970058; lands in the crate, one fruit off).
- 1 opened the jaw before it was over the crate (9975031, jaw 35 cm up).
Prediction 2 held in part: most are not slips during the carry (1 of 16). I had not expected the crate wall.
Consequence for test 1: the v6 jaw can rescue at most the ~7 grip losses (at the cut + the one slip), not the 7 wall
landings, the fruit knocked off or the early release.


Also: LeRobot at the pinned commit 5aa74557 has --ema.enable=true (commit 266be2bd is an ancestor; checked in the local clone 2026-11-29).
