# Own measurements in the project's simulation (2026-11-25)

Source: the project's MuJoCo 4.0.1 simulation of the 5-joint arm with the "v6" cut-and-hold jaw (two flat
spring-loaded pads, 13 mm along the stalk x 36 mm along the finger, about 4 N each). Measured by the project itself,
not from the literature. Scripts: `sim/whatif/pad_hold_torque.py`, `sim/base_grid.py`, `sim/scripts/grid_ab.py`.
Label for the report: "measured in the project's simulation".

## 1. Scripted teacher success before any change (180 fixed test scenes, up to 6 retries per scene)

- Today's teacher: 120/180 = 66.7 %.
- Variant that refuses release poses where the truss would have turned more than 20 degrees in the pads' plane, and
  skips retries repeating a failed release: 126/180 = 70.0 % (won 12 scenes, lost 6; sign test p about 0.24, so not
  proven).
- Best of three planner variants per scene: 132/180 = 73 %; 48 scenes fail in all three. Tuning release poses is spent.
- The 54 failures of the best variant: no plan 24 (all at the carried-truss check, none at the approach), fruit knocked
  off or neighbour pushed on the way to the crate 14, truss not fully in the crate 6, neighbour bumped at the cut 5,
  damage on the way home 3, other 2. 95 % allows 9 failures.

## 2. Idealised-hold diagnostic (NOT a candidate fix; the owner ruled it out because it cannot be built)

- With the cut truss fixed rigidly to the gripper from the cut to the release (108 scenes finished): 77.8 %, against
  62 % for today's teacher on the same scenes. So turning in the grip explains about half of the gap; what still
  failed with a perfect hold: fruit off on the way to the crate 6, neighbour bumped at the cut 4 / on the way 3 /
  retreating 2, no plan 5.

## 3. What loads the pads and what they can resist (4 scenes where the truss turned 70-87 degrees)

- Contacts: 4 (2 per pad), at the two ends of the 13 mm stalk-pad overlap; total normal force 8.1 N.
- Truss in these scenes: 53 g, centre of mass 115 mm from the grip along the stalk; at the cut the stalk points almost
  straight down (gravity nearly along the stalk), so the truss already hangs.
- Gravity torque about the pads' normal (the pivot axis) during the carry: starts at 0.005-0.02 N.m, peaks at
  0.05-0.065 N.m when the planned path turns the gripper 90-120 degrees against gravity; the contacts carry up to
  0.07 N.m at the peaks (dynamic).
- Friction capacity about that axis computed from the contact forces and levers (mu 1.5, two end-point contacts per
  pad): 0.09-0.10 N.m. Spin capacity about the stalk's own axis: about 0.024 N.m.
- The stalk turned steadily (about 13 degrees/s) while the load was only 5-50 % of that capacity.

## 4. Creep versus real slip

- Same 4 scenes with MuJoCo's noslip pass on (5 iterations), nothing else changed: for most of the carry the stalk
  stayed within about 1-6 degrees in three scenes (it had drifted to 40-70 degrees), about 12 degrees in the fourth;
  but it still slipped 20-80 degrees later in every scene, when the carried torque reached about 0.07 N.m (roughly 70 %
  of the computed capacity).
- Reading: the slow drift is the solver's soft-friction creep (an artefact that exaggerates turning); the late jumps
  are a real friction release. With a realistic rubber-on-stalk friction of 0.8-1.0 instead of the model's 1.5, and
  an evenly loaded line contact instead of two end points, a real flat pad would hold about 0.02-0.04 N.m, so the real
  truss would also turn on these paths.

## 5. Gravity-aligned carry, first test (new opt-in switch `V6_ALIGN`, off by default)

- Idea: gravity as seen from the gripper depends only on the fingers' pitch and the jaw's tilt; the pan joint turns
  about the vertical. Release poses are built at the cut pose's own pitch and tilt (the existing IK holds both at any
  reachable point), and the lowering keeps them, so the truss keeps hanging as it hung at the cut. The carried-truss
  model "as at the cut" is then the correct one.
- Same 4 scenes, sim otherwise unchanged (creep still present):
  - 9730003: stalk angle stayed 10-14 degrees (was 87); success. Planned gripper-vs-gravity change 1.2 degrees.
  - 9730018: stayed 19-21 degrees (was 85); success. Planned change 0.1 degrees.
  - 9730005: the straight move to the crate was blocked, the detour used fixed via-poses that do not keep the tilt
    (planned change 116 degrees): the stalk swung to 55 degrees and back; success anyway.
  - 9730015: retreat variant with free orientation (planned change 16 degrees): fruit came off on the way; failure.
- Built after this: the retreat, the lowering and a "crane" move (pull straight back and up, turn, reach out over
  the crate) all on the cut pose's pitch and tilt. Scored in section 6.

## 6. Gravity-aligned carry scored (60 scenes, 9730000-059, up to 6 retries; the sim unchanged)

- Aligned carry, no fallback to the old detours: 27/60 = 45 %. Today's teacher on the same scenes: 39/60 = 65 %; the
  release-pose-cap variant: 41/60 = 68 %. Won 5 scenes today's teacher loses, lost 17.
- Why it lost, by count: no plan in 21 scenes against 4 (the crane move is the only route and the row blocks its
  pull-out or its turn); retries recovered 6 scenes against 14 (the failing piece, the pull-out, is the same in every
  retry); and of 74 failed aligned attempts 60 were damage on the way to the crate on paths the planner had called
  clear.
- Predicted from these runs (deterministic): aligned as the first try, then today's teacher: 40/60; then the cap
  variant: 42-43/60. One or two scenes, inside the noise. Not worth a 180-scene run as built.
- What the aligned carry did do: the stalk's angle to the pads' line stays put (section 5), i.e. the tilt-driven
  pivot about the pads' normal is gone. That was not what decided success.

## 7. Where the cut truss really is (traces: `sim/whatif/carry_bump_trace.py`)

- In the failed aligned carries it is the cut truss itself that touches the neighbour (never the arm), 2-6 cm from
  where the planner's model has it at that moment.
- The truss's fruit are 35-110 mm off BOTH planner models (as cut, and hanging under the stalk) already when the
  retreat starts, and 60-250 mm off later in the carry. Same with the solver's creep removed (noslip 5), so this is
  not the creep artefact.
- Control: today's teacher on the same four scenes is just as far off its own model (45-110 mm at the retreat,
  up to 180-430 mm near the crate) and passes three of the four on the first plan. So model accuracy is not what
  separates the two; today's routes take the truss away from the row at once, the crane route keeps it beside the
  row for its pull-out and turn.
- Split by axis (gripper frame): the main error is a turn about the stalk's OWN axis, 11-111 degrees, plus 10-30
  degrees about the pads' normal. (Already noted 2026-11-24 in `truss_expert.py`, CARRY_AXIS.)

## 8. When and why the truss rolls about its stalk

- When: nothing moves until the jaw closes. The roll happens in the last 0.2 s of the close, after the blade is
  through (jaw +1.7 degrees) while the jaw snaps on to its shut position (-9 degrees): 0.6 -> 58 -> 89 degrees in
  9730034, -> 60 in 9730005, -> 11 in 9730031 (the sim as it is). It then keeps turning in the retreat and wanders
  over 100 degrees and more during the carry.
- It does not follow the stalk's thickness (radius 1.64 / 1.91 / 1.56 mm for 89 / 60 / 11 degrees).
- Probe 1, ease the jaw back open after the cut (to -4.9, -2.4 or +0.1 degrees instead of -8.7): the stalk rolls back
  at a steady 5-8 degrees per degree of jaw in all three scenes. So moving the jaw while it grips does roll the round
  stalk between the two flat pads, like a pencil between two palms (the pads slide past each other because the jaw
  pivots). But what the snap-shut leaves behind varies (11-89 degrees), so a fixed ease-back over-corrects one scene
  and under-corrects another: 9730031 went from +11 to -64 degrees. Pad force drops from 7.6 N to 3.9-6 N in total.
  Not a fix. Code removed.
- Probe 2, a what-if sawtooth face on the fixed pad (ridges parallel to the stalk, 3 mm pitch, 1.5 mm high, 90 degree
  valleys; everything else unchanged): the roll still came after the cut (71 / 38 / -6 degrees at the end of the
  squeeze), and the cut needed 34-47 N instead of 16-17 N (the stalk sat on a ridge tip). Not a fix as drawn. Code
  removed. Jaw design stays the owner's decision.
- Both probes: three scenes each, one plan each; enough to drop them, not to tune them.

## 9. The neighbour-swing rule

- The judge fails a run when any fruit of another truss is more than 15 mm from where it hung, at any frame
  (`generate_truss.NEIGHBOUR_MOVE_M`, marked a guess on 2026-11-03).
- Of today's teacher's 60 failed scenes (180), 20 end on that rule with no fruit lost: swings of 15-42 mm, one of
  87 mm. Of the cap variant's 54 failures, 12 (16-55 mm).
- That label only names the last retry's fault; an earlier retry may have failed on something else (9730004: six
  retries ended "truss not in the crate" with 9-11 mm swings, the seventh "moved a neighbour 17 mm").
- `base_grid.py` now also logs, per attempt, the largest swing and the verdict with that one rule left out;
  `scripts/grid_ab.py --swing` prints what each limit would have scored. The verdict itself is unchanged.

## 10. Old jaw against new jaw, same teacher, same 180 scenes (2026-11-26)

The owner's direction since 2026-11-25: keep the old teacher and only adjust it for the new jaw. Three runs on the
180 tuning scenes (9730000-179), up to 6 retries, same base (0.34/0.14), same crate (30 x 28), same start pose:

| Run | Solved | On the first plan |
|---|---|---|
| Old jaw (v5), old teacher (`--jaw v5`) | 141/180 = 78.3 % | 106 |
| New jaw (v6), the old teacher's logic (`BLUSH_V6='{"V6_TEACHER": false, "V6_CARRY": ["rigid", 0]}'`) | 122/180 = 67.8 % | 75 |
| New jaw (v6), today's teacher (the `V6_*` changes on) | 120/180 = 66.7 % | 73 |

- The gap is the jaw: 10.5 points with the same logic (won 13 scenes, lost 32). The `V6_*` teacher changes (slower
  carry, settle above the crate, lift home, hanging fit) together are worth nothing measurable (120 against 122).
- Where the new jaw loses with the same logic (172 scenes all three had finished, scenes that end failed): at the cut
  11 against 2 (neighbour pushed or its fruit knocked off while the jaw closes, never cut), on the carry to the crate
  28 against 19, no plan 11 against 12, at the crate 3 against 4.
- First plans: the truss misses the crate or loses its own fruit while lowering in 30 against 20 scenes; retries
  recover most of them.
- With the neighbour-swing rule left out (second reading only): old jaw 84 %, new jaw with the old logic 79 %, new jaw
  today 73 %. The rule is worth 5-11 points to every run; it does not close the gap.
- ⚠️ The old jaw's 78 % is on today's layout. Its 87/100 and 163/200 were measured on the old base (0.37/0.20), the
  old start pose and the old crate. Old jaw on the old base and start pose, same 180 scenes: section 14 (86 %).
- ⚠️ "Same 180 scenes" is not "same truss" everywhere: in 31 of the 180 the two jaws get a different target truss
  (section 12). On the 149 scenes with the same target: 118 (79 %) / 104 (70 %) / 100 (67 %), old jaw against the new
  jaw with the old logic won 23, lost 9. The reading above stands.

## 11. What the closing jaw does to the stalk (`whatif/carry_bump_trace.py --legs slide_in,settle_at_stalk,close_cut,squeeze,retreat`)

Eight scenes where the new jaw damaged a neighbour at the cut (9730009/012/039/053/065/071/087/117), first plan,
both jaws (`--jaw v5` for the old one). Medians over the eight:

| | Stalk tilt in the pads' plane, peak during the close | Roll about the stalk, end of the close | Roll, end of the squeeze | Fruit off the planner's "as cut" model, end of the close |
|---|---|---|---|---|
| Old jaw (stalk aimed 1 mm off the fixed pad) | 6 deg | 2 deg | 9 deg | 22 mm |
| New jaw, stalk aimed 8 mm off the fixed pad (today) | 12 deg | 22 deg | 40 deg | 37 mm (peak 46) |
| New jaw, aimed 4 mm off | 9 deg | 14 deg | 28 deg | 32 mm |
| New jaw, aimed 2 mm off | 8 deg | 15 deg | 21 deg | 37 mm |
| New jaw, slide in 8 mm off, move sideways to 2 mm, close | 8 deg | 18 deg | 27 deg | 36 mm |

- With the stalk 8 mm from the fixed pad, the moving side reaches it half-way through the close (one pad contact) and
  pushes it across to the fixed pad and on into the pad's travel: about 11 mm sideways before the cut. The truss is
  still on the plant, so it swings like a pendulum: its fruit move 15-30 mm and touch the neighbours (0.1-0.3 N), and
  the neighbour swings past the judge's 15 mm. The old jaw's pads meet the stalk only in the last frame of the close.
- Old catch map (`outputs/v6/catch_map_jaw_v6_*.jsonl`, 9 scenes, 2026-11-24) says the same from another side: the
  truss stays put after the cut (drift under 15 mm) in 9 of 9 scenes with the stalk 2-5 mm from the fixed pad, in 4-5
  of 9 with it 8-11 mm away. The 8 mm aim was chosen as the middle of the zone, for room on the fixed finger's side.
- Aiming closer takes away about a third of the tilt and half of the roll. What is left (roll 15-27 deg against 2-9)
  is the jaw: flat pads, 3 mm proud of the blades, 5.5 mm of travel.
- `V6_MEET_FROM_M` (off by default): the slide runs with the stalk 8 mm from the fixed pad, the last way-points of
  `slide_in` move the jaw sideways until it is `V6_AIM_FROM_PAD_M` away. No new leg name.

## 12. The same seed is not the same truss across jaws, aim points and bases (found 2026-11-26)

`truss_scene.build` draws the vines and trusses from the seed, then makes ripe only trusses the arm can cut from where
it stands (`cut_ik` at three points of the cut zone and `truss_expert.approach_ok`). Both depend on the jaw, the aim
point in the jaw, the base and the start pose. So which truss is ripe, and so the target, differs between runs.
⚠️ The layout can differ too: `build` draws the whole layout again (up to 4 draws) while no truss is reachable, and
`_build_once` removes trusses that touch the arm at the start pose. So the same name ("s0t1") in two runs is not
proof of the same truss. Every "same target" count in sections 10, 13, 14 and 16 was matched by name and is being
checked against a build-only census (`base_grid.py --build-only`: every truss's position, which are reachable, the
target's position). Targets by name:

| Compared runs | Scenes of 180 with a different target truss |
|---|---|
| Old jaw against new jaw (same base, same start pose) | 31 |
| New jaw, aim 2 mm against aim 8 mm | 14 |
| Old base and start pose against today's (old jaw) | 132 |
| New jaw, old logic against today's logic | 0 |

- Every paired count across those settings is a count per scene, not per truss. Each comparison below also gives the
  scenes with the same target.
- The traces: release trace (section 15) same truss in 5 of 6 scenes (9730075 is another truss for the old jaw); cut
  trace (section 11) the 2 mm aim has another truss in 2 of 8 (9730012, 9730053), the old jaw in 2 of 8 (9730012,
  9730117).

## 13. The closer aim, scored (r19: `BLUSH_V6='{"V6_AIM_FROM_PAD_M": 0.002}'`, today's teacher otherwise)

| Scenes | Aim 8 mm (today) | Aim 2 mm | Won | Lost |
|---|---|---|---|---|
| 9730000-089, the half the aim was first scored on | 54/90 | 64/90 | 12 | 2 |
| 9730090-179, held out | 66/90 | 67/90 | 6 | 5 |
| All 180 | 120 (66.7 %) | 131 (72.8 %) | 18 | 7 |
| Same target only: first half / held out / all | 50/81, 63/85, 113/166 | 58/81, 62/85, 120/166 | 9, 4, 13 | 1, 5, 6 |

- The mechanism holds: scenes that end on a neighbour pushed while the jaw slides in, closes, squeezes or retreats go
  from 7 to 0. Six of those 7 sit in the first half, which is why the held-out half shows no gain. As a score gain the
  closer aim is not confirmed on the held-out half.
- What it costs: plans that end with the truss not (all) in the crate go from 104 to 123 (scenes ending on it 6 ->
  11); plans that lose own fruit go from 158 to 125. The 7 lost scenes end on own fruit off in the carry or the
  return (3), the crate missed (2), a neighbour pushed in the return (1) and no plan (1, slide hits). With the 8 mm
  aim all 7 passed on their first or second plan.
- No stale copy of the aim: every user reads it at call time through `truss_ik.cut_point_in_gripper` (IK, carry
  check, hanging model, release fit, the scene builder).
- **Default since 2026-11-26: 2 mm** (the owner: "turn on the closer aim"; commit edd5fdb,
  `truss_ik.V6_AIM_FROM_PAD_M`). ⚠️ "Today's teacher" in sections 10 to 16 means the 8 mm aim of that morning. The
  reference for the current default is r19: 131/180 = 72.8 %. `BLUSH_V6='{"V6_AIM_FROM_PAD_M": 0.008}'` brings
  the old aim back.
- "Slide in 8 mm off, move sideways to 2 mm, then close" (r20: `{"V6_AIM_FROM_PAD_M": 0.002, "V6_MEET_FROM_M":
  0.008}`, today's teacher otherwise): 129/180 = 71.7 %. Against the 8 mm aim: first half 54 -> 62, held-out half
  66 -> 67 (won 18, lost 9). Against the plain 2 mm aim: won 2, lost 4, and two scenes end on a joint stalled at its
  force limit, which no other run has. No gain over the plain closer aim; `V6_MEET_FROM_M` stays off.

## 14. Old jaw on the old base and the old start pose (r22: `--jaw v5 --base 0.37,0.20 --old-start`, crate 30 x 28)

| Old jaw, old teacher | Solved | On the first plan | No plan | Damage or miss |
|---|---|---|---|---|
| Old base 0.37/0.20 and old start pose | 155/180 = 86.1 % | 139 | 23 | 2 |
| Base 0.34/0.14 and its searched start pose (r17) | 141/180 = 78.3 % | 106 | 13 | 26 |

- This is where the remembered "high 80 %" comes from: old base and old start pose, even with the new crate. It
  solves 155 of the 157 scenes it finds a plan for.
- The kind of failure changes: at the old base almost nothing goes wrong once a plan exists (plans that lose own
  fruit: 25 against 131; plans that miss the crate: 9 against 38). What fails is planning: slide hits 10, no IK along
  the slide 8, retreat -> crate blocked 4, 1 other.
- ⚠️ Not truss for truss: 132 of the 180 scenes have a different target (section 12; the old base gets truss t0 in 81
  scenes and t1 in 88, base 0.34/0.14 gets t0 in 18 and t1 in 146). All 180: won 37, lost 23. The 48 scenes with the
  same target: 42 against 36 solved (won 12, lost 6), damage or miss 0 against 5.
- ⚠️ Base and start pose changed together; this run cannot say which of the two it is.
- Without the neighbour-swing rule (second reading only): 87 % against 84 %.
- Base 0.34/0.14 was picked on the plan rate (plan-only census 91 %) and the claw camera's angle to the row (11 deg),
  with scores that could not be told apart at 30 scenes (21-23 of 30). Going back is the owner's decision.
- New jaw on the old base and start pose: section 16.

## 15. Where the truss is when the jaw opens over the crate (`whatif/release_trace.py`)

Six scenes that keep missing the crate with the new jaw (9730047/051/054/058/075/080), three plans each, today's
teacher logic:

| | Plans ok | Own fruit's room to the crate's inner walls when the jaw opens |
|---|---|---|
| New jaw, aim 8 mm | 0 of 18 | outside in 16 of 18 plans (-4 to -214 mm); +48 and +86 mm in two plans of 9730051 |
| New jaw, aim 2 mm | 0 of 18 | outside in 18 of 18 plans (-3 to -210 mm) |
| Old jaw | 4 of 9 | +22 to +72 mm in the 4 plans that pass; -61 to -80 mm in 4 that fail, +32 mm in 1 |

- With the new jaw the fruit are already outside the walls when the jaw opens (34 of 36 plans), often with the truss
  hanging straight down and touching the table outside the wall, while the planner's fit expected it inside.
- ⚠️ This reads today's teacher logic (the `V6_*` changes), not the jaw alone: section 10's first plans miss the crate
  18 times with the old logic and 33 times with today's. The run that separates the two is r21 (new jaw, old logic,
  aim 2 mm).

## 16. New jaw with the old teacher's logic, both bases, both aims (r18, r21, r23, r24; 2026-11-26)

All on the 180 tuning scenes, up to 6 retries, crate 30 x 28. "Old logic" = `{"V6_TEACHER": false, "V6_CARRY":
["rigid", 0]}`; aim = `V6_AIM_FROM_PAD_M`; old base = `--base 0.37,0.20 --old-start`.

| Jaw | Teacher logic | Stalk aimed | Old base and old start pose | Base 0.34/0.14 and its start pose |
|---|---|---|---|---|
| Old | old | 1 mm off the fixed pad | 155 = 86.1 % (first plan 139) | 141 = 78.3 % (106) |
| New | old | 8 mm | 142 = 78.9 % (110) | 122 = 67.8 % (75) |
| New | old | 2 mm | 145 = 80.6 % (114) | 128 = 71.1 % (77) |
| New | today's (`V6_*` on) | 8 mm | not run | 120 = 66.7 % (73) |
| New | today's (`V6_*` on) | 2 mm | not run | 131 = 72.8 % (73) |

- **Where the arm stands is the largest effect, for either jaw:** old base against 0.34/0.14 is +14 scenes with the
  old jaw, +20 with the new jaw at 8 mm (won 48, lost 28) and +17 at 2 mm (won 44, lost 27). On the scenes with the
  same target truss (section 12): 37 against 33 of 49, and 43 against 36 of 50.
- **The jaw's gap on the old base:** 13 scenes at 8 mm (won 2, lost 15), 10 scenes at 2 mm (won 3, lost 13). Same
  target truss only: 132 against 141 of 160 (won 0, lost 9) and 138 against 143 of 163 (won 1, lost 6), so 85 %
  against 88 % with the closer aim.
- **What the new jaw still loses on the old base (2 mm):** own fruit knocked off with the truss in hand in 9 scenes
  (to the crate 6, lowering 2, 1 other) against 1 with the old jaw; plans that lose own fruit 82 against 25. No plan
  is the same for both jaws (24 against 23: slide hits 10, no IK along the slide 9, retreat -> crate blocked 4).
- **The closer aim, three paired readings:** old base +3 (won 9, lost 6; same target won 4, lost 3); base 0.34/0.14
  with the old logic +6 (won 17, lost 11; first half 54 -> 62, held-out half 68 -> 66; same target won 10, lost 10);
  with today's logic +11 (section 13). Never worse on all 180, never confirmed on a held-out half or on the same
  trusses. It does end the cut-stage failures in every run (old base: 1 -> 0; 0.34/0.14 old logic: 6 -> 0).
- **The `V6_*` teacher changes as a package:** nothing measurable at 0.34/0.14 (aim 8 mm: won 12, lost 14; aim 2 mm:
  won 13, lost 10). Not run on the old base.
- Without the neighbour-swing rule (second reading only), old base: old jaw 87 %, new jaw 83 % at either aim.

## 17. What each setup is given: the build-only census (`base_grid.py --build-only`, 2026-11-26)

`outputs/v6/base_grid_cen_*`: per seed every truss (name, knuckle position, fruit), which are reachable, the target.
⚠️ Load with `_[0-9]*.jsonl` (tag `cen_v6a8_nb` is a prefix of `cen_v6a8_nb_oldstart`).

| Setup | Trusses per scene | Fruit per scene | Reachable per scene |
|---|---|---|---|
| Base 0.34/0.14, searched start pose (either jaw) | 3.9 | 26 | 2.0 |
| Old base 0.37/0.20, old start pose (either jaw) | 2.2 | 14 | 1.3 |
| Old base, searched start pose (from the run's log, 76 scenes) | 3.3 | 23 | |
| Base 0.34/0.14, old start pose (from the run's log, 43 scenes) | 4.5 | 30 | |

- **The old setup's scenes are about half as full.** The builder removes every truss that touches the arm at its start
  pose, and at the old base the old start pose stands in the plants. Between the two setups only 9 to 11 of the 180
  layouts are identical (114 are the same draw with trusses removed, 55 a different draw). On those identical layouts
  both setups solve the same number (7 against 7 with the old jaw, n = 9; 7 against 7 with the new jaw, n = 11).
- **Base apart from start pose (new jaw, old logic, aim 8 mm; both runs stopped early when the owner changed
  direction):** old base with the searched start pose 44 of 75 against 45 for base 0.34/0.14 on the same seeds; base
  0.34/0.14 with the old start pose 21 of 41 against 27, with no plan in 10 against 3. So the old base is no better
  in itself; the old setup's higher score is its emptier scenes.
- **The jaw's gap on the identical layout and the same target truss** (replaces the name-matched "same target" counts
  of sections 10, 13, 14 and 16): base 0.34/0.14, 139 scenes: old jaw 113 (81 %), new jaw with the old logic and the
  8 mm aim 96 (69 %), won 6, lost 23. Old base, 157 scenes: 138 (88 %) against 130 (83 %), won 0, lost 8.
- Left unfinished at the direction change: r26 (75 of 180), r27 (41), r29 (`V6_FIT` rigid, 0), r30 (`V6_CARRY`
  rigid, plan-only, partial), the census of the 2 mm arms.

## 18. Back to the old setup (owner, 2026-11-26: "we will not be changing the gripper or the teacher")

Old jaw (v5), old teacher, old base 0.37/0.20, old start pose, crate 30 x 28: these are the code's defaults.

| Scenes | Solved | On the first plan | Has a plan | No plan | No ripe truss | Damage |
|---|---|---|---|---|---|---|
| Tuning, 9730000-179 (r22) | 155 = 86.1 % | 139 | 157 | 22 | 1 | 2 |
| Fresh, 9730180-359 (r31) | 143 = 79.4 % | 121 | 148 | 29 | 3 | 5 |
| Both | 298 of 360 = 82.8 % | 260 | 305 | 51 | 4 | 7 |

- Once it has a plan it hardly ever fails: 298 of 305. Getting above 90 % means finding plans.
- What blocks the 22 no-plan tuning scenes (`blocked_by`): the way in from the start pose 9 (in 4 the plants already
  touch the arm after they settle: "start pose not clear"), the way in and the slide-in 4, the slide-in 5 (neighbour
  fruit or stalks, the target's own fruit, the arm itself), the carry to the crate 4. In about 6 the blocker is the
  target's own fruit.
- By the target's knuckle height: 130-180 mm 43 of 49, 180-230 mm 35 of 37, 230-270 mm 24 of 28, 270-300 mm 22 of
  31 (9 with no plan), 300-330 mm 31 of 34.
- The teacher's margins at the start are 4 mm (neighbours) and 2 mm (own fruit), under the builder's 10 mm: the 4
  "start pose not clear" scenes come from the builder checking before the plants settle and the teacher after.

## 19. A bigger crate at the old setup (what-if, `base_grid.py --crate 0.40,0.34,0.6325,0.20`)

40 x 34 cm in place of 30 x 28 (10 cm past the end frame in +x, 6 cm toward the row in +y), the plants pinned to the
standard crate (`truss_scene.KEEP_OUT_CRATE`): the same 180 scenes, the same target in all 180. ⚠️ 30 x 28 is the
most that fits the greenhouse; this only asks whether size matters.

| Crate | Solved | On the first plan | No plan | Plans that miss the crate | Plans that lose own fruit |
|---|---|---|---|---|---|
| 30 x 28 | 155 | 139 | 22 | 9 | 25 |
| 40 x 34 | 156 | 120 | 22 | 3 | 62 |

Won 1 (9730176), lost 0. The crate is not what holds the old setup back. With more room the release fit takes poses
that lose fruit more often on the first plan (28 first plans lost, 25 of them on fruit off; 9 gained).

## 20. More fixed via-poses for the scenes with no plan (changes "3 and 4", search seeds 9740000-299)

Old setup, `outputs/v6/via_old/`. Teacher side: `truss_teacher.VIA_NORM_V5B`, used only in a last pass after phase C
found nothing more, so a scene that had a plan keeps it (30 tuning scenes reproduce record for record with the list
empty, r33). **Result: +4 of 180 tuning scenes, +2 of 180 fresh ones, none lost. Left OFF** (owner, 2026-11-26, before
the result: "if this test doesnt seem to give good results then we ... just stick with this teacher"); the three
poses stay in the code as `VIA_NORM_V5B_FOUND`.

- Pass 1 (`whatif/via_search_crate.py collect --base 0.37,0.20 --old-start --jaw v5`): 294 scenes with a target, 33
  with no plan (11 %). A blocked way in is among the reasons in 30 of them, a blocked carry in 3.
- **The way in (change 3,** `VIA_EXTRA=1 whatif/via_search.py collect`): 329 blocked candidates in 29 scenes, an RRT
  route (8000 iterations, 2 tries) for 116 of them in 18 scenes, none in 11 scenes. Most routes need 3 to 5
  way-points; the teacher allows one or two. 464 way-points, 247 candidate poses (12 norm units apart); one candidate,
  alone or chained with one existing via, clears the way in for 6 of the 29 scenes. Kept: 3 poses (+3, +2, +1).
  With them the teacher plans 5 of those 6 search scenes, each through a `v5b:` way in (`fires_planonly.jsonl`).

| Scenes (the unsolved ones re-run, r34 / r35) | Old teacher | With the 3 poses | Newly a plan | Lost |
|---|---|---|---|---|
| Tuning, 9730000-179 | 155 = 86.1 % | 159 = 88.3 % | 5 (9730006, 017, 091, 175 pass; 144 moves a neighbour 27 mm) | 0 |
| Fresh, 9730180-359 | 143 = 79.4 % | 145 = 80.6 % | 2 (9730284, 293 pass) | 0 |
| Both | 298 of 360 = 82.8 % | 304 = 84.4 % | 7 | 0 |

  Only the unsolved scenes were re-run: a solved scene stops at its successful plan, which comes before the last pass.
  Cost: a scene with no plan takes about twice as long to give up.
- **The carry (change 4): no pose found.** 18 blocked carries in the 3 scenes, no RRT route for any. Is that the
  search's own fault? ⚠️ `rrt.plan` gives up at once when the start touches something, while the teacher's moves
  never check a path's first way-point (`Checker.path_ok`); the tool now tries a first hop off such a start by the
  teacher's rule. Control (`--control 4`, scenes 9740000-029): the RRT finds a route for 28 of 28 carries the teacher
  can do (4 of them needed a via-pose). Re-check of the blocked ones (`crate_diag_blocked.jsonl`), first scene
  (9740086): in 4 of 6 the retreat ends with the carried truss within 1 cm of a neighbour's fruit and no first hop
  off it exists in 300 tries (no via-pose can help; it is the retreat's end, not the route), in 2 start and goal are
  free and the RRT finds nothing. The other two scenes (9740204, 9740281, finished 21:25): 12 of 12 the same first
  kind, the carried truss on a neighbour's fruit (`s2t2_t6_g`, `s2t1_t5_g`) with no first hop off it. All three
  scenes: 16 of 18 blocked at the retreat's end, 2 with free ends and no route, 0 with a route. A via-pose cannot
  help a carry that starts in contact: what would is the retreat ending further from the neighbour, a teacher
  change, and the teacher is closed (section 18).
- What is left of the no-plan scenes would need the two options not taken: the builder re-checking the start pose
  after the plants settle (4 of the 22 tuning no-plans), and only ripening trusses the teacher has a plan for.

## 21. The policy side of v6: what was decided, and the two worlds (owner, 2026-11-26 evening)

- Owner: the teacher, the gripper and the base stay as they are (section 18). What changes: "more varied episodes. 3
  cameras instead of 2 but also placed in a more calculated location and position", and the post-mortem's fixes.
  Then: the new episodes go "to the same dataset as before", "another 600 episodes on top of the previous 800",
  training again at batch 64 and learning rate 3e-5. Nothing is recorded, re-made or trained without the owner's go.
- **A seed is a scene only together with its world.** A seed draws its plants around the crate, and only trusses the
  arm can reach from where it stands become ripe, so the crate, the brackets standing in the scene, the jaw, the base
  and the start pose all decide which scene a seed gives (section 12). Dataset v5 and `heldout_v5*.jsonl` were made
  with the 23 x 28 cm crate; the code default has been 30 x 28 since 2026-11-24. `truss_scene.WORLDS` names both
  after their crate: `crate23` (dataset v5, and so dataset v6 and every test of a policy trained on it) and
  `crate30` (the code default, no dataset yet). ⚠️ The names are not dataset versions: `--world crate23` is right for
  v6. `rebuild_v5_check.py`: 14 of 14 logged v5 scenes rebuild to the logged model, target and cue in `crate23`.
- The same seed, both worlds (9730000): `crate23` gives 311 position values, `crate30` 135. In `crate23` the scenes
  are fuller (3.3 trusses, 22 fruit per scene on v5's own scenes; 2.2 and 14 on the tuning seeds in `crate30`) and
  the cut points reach x 0.47 m (0.40 in `crate30`).
- **The scene generator of dataset v6 = the one of v5**: world `crate23`, scenes decided with the old camera bracket
  standing in them (`layout_rig="base"`), shown and simulated with the new brackets (`rig="trio"`). So the 600 new
  episodes, the 800 old ones and the held-out sets come from one generator; only the cameras differ. Options, all
  off by default: `generate_truss.py --world --rig --layout-rig`, `eval_truss.py --world --layout-rig`,
  `base_grid.py --world --rig --layout-rig`.

## 22. Can the old 800 episodes get new pictures? Yes: the state logs hold every frame (`remake_pictures.py`)

- The recorder logged the simulator's full state at every recorded frame (`~/.cache/blush_sim/states`, 800 files).
  `remake_pictures.py align` (read-only, all 800 episodes, 383,877 frames): every episode has one logged state more
  than it has frames, the logged joint reading of frame k equals the dataset's `observation.state[k]` (largest
  difference 3.8e-6 norm units = float32 rounding), and the logged cue equals the dataset's in all 800.
- `remake_pictures.py check --episodes 1,2` (read-only; fetched 336 MB of the old videos, deleted after): the old rig
  re-rendered from the logs against the stored v5 frames, every 10th frame: mean difference 2.2-2.6 grey levels of
  255, worst frame 4.6, through the cut and the carry. v5's AV1 storage alone costs about 1.9 (picture_store.py), a
  truss or the arm in another place costs far more, so the logs give back the recorded pictures.
- So a re-make is a render job: per frame the logged state is set, the new rig's cameras rendered, the joint
  readings and commands copied from the dataset bit for bit. What differs from a recording: the pictures show the
  state at the end of the simulator step (the recorder rendered one 2 ms physics step earlier), MuJoCo 4.0.1 renders
  them (v5: 3.8.1), and the brackets in view are the new rig's.
- ⚠️ The state logs are the only source of the old episodes' pictures in any new form, and they sit in a cache
  folder (one copy). `remake_pictures.py part` (writes a dataset part) has NOT been run.

## 23. Rig "trio", picture storage, the guards and the notebook: what has run and what has not

| Piece | Check | Result |
|---|---|---|
| Rig `trio` (cameras high, low, claw since the pick of section 24; `layout_rig`) | rig `base` scenes before and after the change | identical (geoms, state, ripe truss); only the model's camera count 3 -> 5 |
| | `remake_pictures.py dry --start-only` on 2 old episodes, provisional cameras | both rebuilt as recorded, a box and a cut pixel on both fixed cameras (all 800 with the picked cameras: section 26) |
| Picture storage (`picture_store.py`) | `selfcheck`, `gatecheck` | H.264, every frame a key frame, constant qp: a stored frame equals its picture sent through alone; the gate passes that, refuses v5's storage, survives a merge |
| Notebook's own gate (cell 4 of `colab_train_act_v6.ipynb`) | `scripts/check_colab_gate.py` | passes a three-camera dataset stored by the rule, refuses one stored as v5 and one with a changed fingerprint |
| Start guard, command clip, "cut with the first closing and still held" | `eval_truss.py` on the old checkpoint (`act_teacher_v5b64` 70k), 2 held-out scenes + 2 nothing-ripe, `--world crate23 --start-guard --clip-actions` | ran; the two held-out seeds give the targets `heldout_v5.jsonl` lists; guard fired in 2 of 2 nothing-ripe scenes (policy not run); 538 commands clipped (444 of them in the scene the policy failed); first-closing measure 1 of 2 |
| Training recipe (`--policy.dropout=0.0`, both learning rates 3e-5, no scheduler) | LeRobot's config parsed with the notebook's flags | AdamW lr 3e-5, weight decay 1e-4, scheduler None |

Not run: the recorder with the gate (`generate_truss.py`, any rig; its `--dry`, which writes no dataset, has: section
26), `remake_pictures.py part`, `check_plugin.py`'s trio block (it writes a 3 s throwaway dataset), the notebook
itself, a rollout of a trio policy.

## 24. Where the two fixed cameras go (rig "trio"), 2026-11-26 night

Owner: "3 cameras instead of 2 but also placed in a more calculated location and position", and full autonomy for
the placement. Tools: `sim/whatif/camera_score.py` (collect, rank, render) and `sim/whatif/camera_sweep_logs.py`.

**How it was scored.** On dataset v5's own cut scenes (734 of them rebuilt, world `crate23`, old start), every
candidate lens position on a grid over the cart (deck 238 mm wide centred on the arm base, plus an outrigger past
its left end; the row side of the carry zone and the crate left out), each with a small grid of aims. Per scene and
camera, from the simulator's geometry with the real lens model (72 x 52 deg, 640 x 480):
- **start**: the cut point is seen at the start frame (not hidden, at least 1 px per mm);
- **before the cut / at the cut**: the stalk and a blade are both seen at those two arm poses;
- **in the picture**: the cut point falls inside the frame at the start (else the cue box is empty);
- for a pair: at least one sees stalk and blade; the angle their lines of sight cross at; how far the cut point's 3D
  position moves when each picture is 5 px off.
A position is dropped when the lens or its post comes within 4 cm of the arm or of a plant at those poses. The
claw camera for reference: it sees the cut point at the start in 0 % of the scenes and just before the cut in 99 %.

**Then the recorded motion.** The poses above miss the way in between and the carry, so each surviving position's
post was swept against the 800 recorded episodes' state logs (arm: all 800, every 4th frame; plants and the carried
truss: 75 episodes spread over every target slot, every 3rd frame):

| Spot | Arm: nearest | Arm: episodes under 4 cm | Plants / carried truss: nearest |
|---|---|---|---|
| Today's base camera bracket | 2.2 cm | 291 of 800 | 0.6 cm (under 4 cm in 8 of 75) |
| Best score before the sweep: on the deck by the crate (`g_0.47_0.10_0.34`) | through it (-2.0 cm) | 561 of 800 | |
| Outrigger, 30 cm left of the arm, row side, lens 34 cm up (`g_0.07_0.30_0.34`) | 0.1 cm | 174 of 800 | |
| Outrigger, 35 cm left, 0-10 cm toward the row, above 10 cm (`g_0.02_0.10..0.20`) | 4.6 cm | 0 | 1.8 cm (one carry, seed 10000046) |
| **Chosen upright: 35 cm left, 10 cm toward the row (`g_0.02_0.30`), lens at 5 cm** | 10.9 cm | 0 | 9.1 cm |
| **the same upright, lens at 34-50 cm** | 4.5 cm (seed 10005040) | 0 | 7.1 cm (seed 10009015) |

⚠️ These two sweeps were coarse (the arm every 4th frame, the plants in 75 episodes). The fine ones over every
episode are in section 26: the arm's nearest stays 4.4 cm, but a carried truss came as near as 1.7 cm to the chosen
upright's line, not 7.1 cm; with the real bracket in the model nothing touches it.

After both sweeps 19 grid positions are left with the lens at or below 34 cm (21 up to 50 cm); all but five of them
are on the outrigger 35 cm to the arm's left. Nothing between the arm and the row survives: the arm folds out to
its left on the way to a truss and the carried truss swings through the middle.

**What each camera sees** (share of the 734 scenes; aim = the best of the aim grid):

| Camera | Lens (x, y, z) m | Start | Before the cut | At the cut | In the picture | px per mm (median, least) |
|---|---|---|---|---|---|---|
| Today's base camera | 0.09, 0.26, 0.10 | 79 % | 57 % | 50 % | 94 % | 1.8, 1.2 |
| Birdseye (not recorded since rig `base`) | 0.37, -0.15, 0.34 | 27 % | 7 % | 7 % | 100 % | 1.0, 0.8 |
| **low** | 0.02, 0.30, 0.05 | 85 % | 56 % | 54 % | 100 % | 1.5, 1.1 |
| high at 0.34 | 0.02, 0.30, 0.34 | 97 % | 90 % | 74 % | 99.7 % | 1.6, 1.1 |
| **high (0.42)** | 0.02, 0.30, 0.42 | 98 % | 98 % | 76 % | 100 % | 1.4, 1.0 |
| high at 0.50 | 0.02, 0.30, 0.50 | 97 % | 99 % | 79 % | 100 % | 1.3, 1.0 |

| Pair on the one upright | Both see the cut point at the start | One sees stalk + blade before the cut | at the cut | Crossing angle | 3D point moves (median, 90 %) |
|---|---|---|---|---|---|
| low + high at 0.34 | 82 % | 95 % | 91 % | 49 deg | 5, 10 mm |
| **low + high at 0.42** | 83 % | 99 % | 95 % | 61 deg | 4, 8 mm |
| low + high at 0.50 | 83 % | 100 % | 95 % | 71 deg | 4, 7 mm |

**The pick** (`scene.CART_CAMS`, rig order high, low, claw): one upright 35 cm to the left of the arm base and
10 cm toward the row; **high** with its lens 42 cm above the deck top, aimed at (0.30, 0.37, 0.22); **low** at 5 cm,
aimed at (0.34, 0.37, 0.26). High is first in the rig, so the six cue numbers are its.
- Against today's base camera: the cut point is seen at the start in 98 % instead of 79 %, stalk and blade just
  before the cut in 98-99 % instead of 57 %, and the post is out of the arm's way (today's bracket had the arm
  within 4 cm in 291 of the 800 recorded episodes).
- 0.42 or 0.34 for the high lens: the owner, shown both (`outputs/v6/cams/cameras_today_vs_new.png`), 2026-11-26:
  "stick with 42". ⚠️ 0.42 is above the truss band (cut points 0.13-0.31 m), where a real crop has leaves; the
  plank rig has none. The gain over 0.34 is small (the pair's rows above). Both are the same post, so changing it
  later is a re-render from the state logs, not a re-recording: the new episodes must be recorded with state
  logging on.
- ⚠️ Real cart: an upright on an outrigger batten reaching 21 cm past the deck's left end. On the plank rig as
  designed the end frames stand about 225 mm from the arm, so this upright is 12.5 cm outside the end frame, and
  arm B needs the same post turned half a turn at the other end (first written here as "the mirror image", which
  is wrong: section 29). Nothing is built.
- ⚠️ In the simulated house the post and the housings' backs reach 3-6 mm into the end frame's ply (x <= 0), behind
  both lenses; and high's post runs through low's housing (one post).
- Files: `outputs/v6/cams/v5_*.npz` (the scores), `rank_v5_sweep.txt` / `rank_v5_sweep_z50.txt` (lens up to 0.34 /
  0.50 m), `sweep_arm_v5.*`, `sweep_plants_v5.*`, `sheet_candidates.png` (pictures).

## 25. Start position: old (folded) against the searched one, what the cameras see and what the teacher does

World `crate30` (these were collected before the two worlds were named), old base, v5 jaw, 356 / 357 scenes
(`outputs/v6/cams/rank_v6world_old.json`, `rank_v6world_new.json`); teacher runs r22 and r36 on tuning seeds
9730000-9730044.

| | Old start (-90, -40, 90, -40, 0, 50) | Searched start (-25, -75, -15, 75, 0, 50) |
|---|---|---|
| Claw camera sees the cut point at the start | 0 % | 34 % |
| Claw camera sees it just before the cut | 98 % | 89 % |
| Base camera sees the cut point at the start | 81 % | 63 % |
| Base camera: stalk and blade before the cut / at the cut | 71 % / 68 % | 46 % / 50 % |
| Base camera: cut point inside the picture | 92 % | 84 % |
| Teacher, 45 scenes | 38 of 44 (r22) | 39 of 45 (r36, the first 45 of 90) |

- The searched start points the claw camera at the row, so it sees the target from the start in a third of the
  scenes, but the unfolded arm then stands in the base camera's view, which loses more than the claw gains.
- ⚠️ The two teacher runs are not the same scenes: the start pose is part of what decides which truss is ripe
  (section 21), and only 14 of the 45 seeds give the same target. The two rates say "no difference seen", no more.
- With rig `trio` the high camera sees the cut point at the start in 98 % of the scenes from the old start
  (section 24), which was the searched start's one gain. The 800 old episodes all begin at the old start. So
  dataset v6 keeps the old start; the default is the owner's to switch.

## 26. Checks of the camera pick (2026-11-26 night; nothing recorded, no dataset written)

**The post against every frame of the old episodes** (`camera_sweep_logs.py arm --every 1`, all 800 episodes,
384,677 frames; distances to the post's centre line and the lens point, so the post's 8 mm radius and the housing
come off):

| Post | Arm: nearest | Episodes under 4 cm | under 6 cm |
|---|---|---|---|
| Chosen upright, lens at 34-50 cm | 4.4 cm (seed 10005040, frame 50) | 0 | 5 |
| Chosen upright, lens at 5 cm | 10.9 cm | 0 | 0 |
| Today's base camera bracket | 2.2 cm | 314 | 487 |

No old episode has to be left out of a re-make because of the arm.

**The same for the plants and the carried truss** (`camera_sweep_logs.py plants --n 0 --every 3`: the 735 cut
episodes that rebuild, every 3rd frame; from a fruit's or stalk's surface to the line under the lens):

| Post | Nearest plant part or carried truss | Episodes under 4 cm | under 2 cm |
|---|---|---|---|
| Chosen upright, lens at 34-50 cm | 1.7 cm (seed 10023057, frame 207: a fruit of the truss being carried) | 10 | 2 |
| Chosen upright, lens at 5 cm | 4.7 cm | 0 | 0 |
| Today's base camera bracket | through the line (-0.1 cm) | 85 | 23 |

⚠️ The coarse sweep of section 24 (75 episodes) had said 7.1 cm for the chosen upright: the full one finds a carried
truss passing 1.7 cm from the line under the lens. The post itself stands about 1.8 cm behind the lens.

**Does anything touch the real bracket?** `camera_sweep_logs.py touch`: the 32 old episodes that came within 6 cm
of either chosen post's line (arm or plants) replayed frame by frame with the rig's real post cylinders and camera
housings in the model, and the simulator's own collision check asked at every frame: **0 of 32 have the arm or a
plant part inside a bracket.** The check sees both kinds: with a post put where the arm is known to pass (the
deck spot of section 24, seed 10017026) it reports the arm inside it in 79 frames, 29 mm deep; with a post put
where the carried truss of seed 10023057 passed, it reports that truss's fruit inside it from frame 207. So no old
episode has to be left out because of the new upright. (`outputs/v6/cams/fine_arm_*`, `fine_plants_*`,
`touch_trio.*`.)
- ⚠️ The other way round (`touch --rig base --cams base`: the old bracket the episodes were recorded with, which
  the re-made pictures no longer show): the arm never touched it (0 of the 15 episodes that came within 2.5 cm),
  a fruit did in **3 of the 85** episodes that came within 4 cm: seed 10000046 (the carried truss, 3 frames,
  0.9 mm deep), 10021000 (the target truss, 6 frames, 0.7 mm) and 10020046 (a neighbour's fruit resting against
  the housing through 446 frames, 0.1 mm). In those 3 re-made episodes a fruit is held off by something the
  pictures do not show; they stay in (grazes of under 1 mm). (`outputs/v6/cams/touch_base_*`.)
- ⚠️ Queue trap met here: `sim_queue.sh` was edited while a queue ran it and bash read on from the changed file
  (`unexpected EOF`, exit 2). The jobs are their own units and finished; only the queue script stopped.

**The start frame of all 800 old episodes through the three-camera path** (`remake_pictures.py dry --start-only
--shard i/4`): 799 rebuild as recorded (the model's size, the target, the first frame's joint readings). In all 735
cut episodes among them both fixed cameras have the target's box and its cut point inside the picture (high 735 of
735, low 735 of 735) and none has an empty cue; the 64 nothing-ripe episodes have the empty cue they should. So
the rig's order (high first, its box gives the cue numbers) stands.
- ⚠️ **One old episode cannot be re-made: v5 episode 353 (seed 10014003, part 14).** MuJoCo 4.0.1 builds a scene of
  4 trusses from its seed (399 position values), the log holds one of 5 (498). MuJoCo 3.8.1 (env `lerobot`, which
  recorded v5) builds the recorded one from the same code, so the simulator version flips which draw of this
  seed's layout has a truss in reach: 1 seed in 800. `remake_pictures.py` leaves it out by name (`LEFT_OUT`) and
  stops on any other mismatch, so the re-made set is 799 episodes (735 with a cut, 64 without).
- ⚠️ The planner's count of the old episodes per cell (section 27) comes from the camera scorer's 734 scenes: it
  lacks two episodes the scorer found no cut pose for (seeds 10007069, 10029014; both re-make) and has 10014003 as
  the scene 4.0.1 builds. At most one episode off in three cells.

**The first three-camera pictures** (`remake_pictures.py dry --episodes 0,23,1,13,799,15,147,233 --shots`, rig trio,
scenes decided with the old bracket; the episodes are a nothing-ripe one, a far stem, near ones, a high truss, the
last one, and the three closest calls of the sweeps): 8 of 8 rebuilt as recorded (the logged joint readings equal
the dataset's on every frame), every 5th frame built as a dataset frame and passed the dataset's own frame check,
the target's box and cut point inside the picture on both fixed cameras in all 7 cut episodes, an all-zero cue only
in the nothing-ripe one. 4,063 frames in 186 s with three other jobs running = 0.046 s per frame, so the 383,877
frames of the old 800 are about 5 hours of rendering in one process (the video writing is not in that figure).
- Pictures: `outputs/v6/remake_dry/shots/remake_trio_e*.png` (columns high, low, claw; rows start, 15 frames
  before the cut, the cut, mid-carry).
- Neither bracket shows in the other fixed camera's picture. The claw camera sees the post when the arm swings past
  it (episode 147, frames 40-60), as it would on the real cart.
- ⚠️ For a truss on the nearest stem the high camera has the cut point well inside the picture but the fruit below
  it run out of the bottom edge, so the box is cut off there; and the low camera, looking along the row, can have
  a nearer truss in front of a far target, so its box then sits on that nearer truss (it marks where the target
  is, hidden or not, as on the base camera in dataset v5).
- ⚠️ The first run of this failed on the check itself: `validate_frame` against the raw feature dict refuses the cue
  feature's list shape `[6]`; a dataset turns shapes into tuples when it is created, which is what the dry mode now
  checks against.

**The recorder's seed-plan path** (`generate_truss.py --dry` on a 7-episode toy plan made from a 33-scene sample
census, `--rig trio --layout-rig base --world crate23 --start-jitter-deg 3 --seeds`; plans and judges, writes no
dataset): 7 of 7 kept after 9 scenes built (the teacher refused 2), one per cell as the quota says, the seeds of
full cells skipped without a scene, and the recorder's own cell equal to the census's in all 9 (the census is made
with rig `base` and no start change, the recording with rig trio and the start change). 4.3 min.
- ⚠️ One of the two refusals was "start pose not clear": with the 3 deg start change. r39 below counts how often.
- Run again on 2026-11-27 with the clear-aware start change (below) and the same plan: again 7 of 7 kept from 9
  scenes, the recorder's cell equal to the plan's in 8 of 8, 4.6 min. The refusal that names the start pose (seed
  10100005, strict mode only) is not the start change's: a neighbour's fruit hangs 0.9 mm from the wrist at the
  exact start pose in that scene, no draw in 20 clears it, so the scene starts at the exact pose, and the teacher's
  strict mode refuses that with or without a start change (dataset v5's recording, which had no start change,
  has the same line in 18 of its 1,736 scene records).
- The recorder's log now carries what each scene drew (`start_drawn_deg`, `start_draws`; all zeros = exact start).

**The teacher with the new post standing in the scene** (same 90 tuning scenes 9730000-9730089, world `crate23`,
old start, no start change):

| Run | Brackets in the scene | Teacher |
|---|---|---|
| r37 | today's base camera bracket | 65 of 89 scenes with a ripe truss = 73 % (16 no plan, 4 moved a neighbour, 2 fruit came off, 1 never cut, 1 not all in the crate) |
| r38 | the new upright with both cameras (scene decided with the old bracket) | 65 of 89 = 73 % |

- The same truss is the target in 90 of 90 scenes and every scene ends the same way (65 work in both, 24 fail in
  both). The attempt records are the same in 89 of 90; in the last one (9730013) a fruit an early failed attempt
  knocked off a neighbour rolled 392 mm instead of 249 mm. One no-plan scene (9730061) counts 81 blocked crate
  routes instead of 88. So the post costs the teacher nothing on these scenes.
- `sim/scripts/grid_ab.py "r37=outputs/v6/base_grid_r37_CRATE23_BASE_[0-9]*.jsonl"
  "r38=outputs/v6/base_grid_r38_TRIO_[0-9]*.jsonl"` pairs the runs by seed: won 0, lost 0, the same failure list.

**The start change (`--start-jitter-deg 3`): a plain draw does not work, a clear-aware one does.**
- r39 (new post + each arm joint drawn within 3 deg of the start pose, first 15 tuning scenes): 6 of 15 work, where
  11 of the same 15 work without the change. All 5 lost scenes are refused before any motion: "start pose not
  clear". Cause (seeds 9730004/5/7 rebuilt): the folded start has the lower arm 2-3 mm off the shoulder, and a
  draw that folds the elbow about 1.5 deg further brings them under the teacher's 2 mm self-clearance
  (`self: shoulder / lower_arm`). Nothing else is near: the table is 16 mm from the arm at the start.
- Fix (`so101_mujoco.py` `_start_clear`, 2026-11-27): a drawn start pose is kept only when the arm stays 3 mm from
  itself and 5 mm from everything else that collides in the physics (1 mm over what the teacher asks), else it is
  drawn again from the same stream, up to 20 times, then the exact pose. The first draw is the old one, so a seed
  whose first draw was clear starts where it did. 9 scenes rebuilt with it (the three above and six more): 1-4
  draws each, and the teacher's own start check has no hit in any.
- ⚠️ So the elbow's change is one-sided: about -3 to +1 deg. The other joints keep the full range.
- r40 (the fixed change) against r38 on the same 45 tuning scenes (9730000-9730044, world `crate23`, new post):

| Run | Start of each scene | Teacher |
|---|---|---|
| r38 | the exact start pose | 35 of 44 scenes with a ripe truss = 80 % (5 no plan, 2 moved a neighbour, 1 never cut, 1 fruit came off) |
| r39 (first 15 scenes, stopped) | each joint drawn within 3 deg, plain | 6 of 15, where r38 has 11: 5 refused at the start pose |
| r40 | each joint drawn within 3 deg until the arm is clear | 35 of 44 = 80 %, the same 9 failures |

- Won 0, lost 0, no refusal names the start pose, and every one of the 45 scenes ends the same way in both runs.
  The rule set before the run (no start-pose refusal, at most about 2 of 45 lost) is met, so the documented
  recording command keeps `--start-jitter-deg 3`.
- One scene (9730028) gets another target with the start change (s0t0 instead of s1t1): the target is the ripe
  truss with the most of it in view at the start frame, and the moved arm hides a little more or less of each.
  It works in both runs.
- Draws needed, last 15 scenes (logged since a logging-only commit made between the second and the third chunk
  of r40; the start change's code is the same in all three): one draw in 11 scenes, 2, 5, 7 and 8 draws in one
  each, none back at the exact pose. r40's 45 scenes took 72 minutes of job time against r38's 66.

## 27. The 600 new episodes: what the teacher keeps, time, disk, and the order after the go (2026-11-27 night)

Nothing here was recorded: the numbers come from dataset v5's own recording logs
(`~/.cache/blush_sim/truss/blush_sim_teacher_v5_p*.jsonl`, 32 parts) and from build-only scenes.

**What the teacher keeps, by where the truss hangs.** v5's recording built 1,736 scenes: 625 were turned away
by its row-part balance before the teacher ran, 64 were nothing-ripe episodes (all 64 kept), 3 had no target, and
of the 1,044 cut scenes the teacher tried it kept 736 = 70 %. Per cell (4 parts along the row x 3 heights,
`generate_truss.cell_of`; a kept scene's cell from its cut point, a refused scene's from its logged row position
and cue pixel against the kept ones, which gets 96 % of the kept ones right; 734 of the 736 kept scenes are in
the table, the camera scorer's files lack two):

| Height \ row part | x0 (0.20-0.27 m) | x1 (0.27-0.34) | x2 (0.34-0.41) | x3 (0.41-0.48) |
|---|---|---|---|---|
| z0, below 0.20 m | 83 % (87 kept, 18 refused) | 75 % (56, 19) | 66 % (67, 35) | 61 % (45, 29) |
| z1, 0.20-0.26 m | 80 % (61, 15) | 83 % (48, 10) | 65 % (51, 28) | 68 % (68, 32) |
| z2, above 0.26 m | 68 % (82, 38) | 70 % (70, 30) | 60 % (35, 23) | 67 % (64, 31) |

- So no cell is below 60 %. The seed planner's floor is 1.8 census seeds per planned episode (56 % kept;
  `MIN_SUPPLY`, was 1.6 = 63 %, too tight for x2z2 and x3z0), and it lists more than that where the census has them.
- ⚠️ A part's seeds are its own (the parts record side by side), so a cell with 1-3 episodes in a part can end one
  short by bad luck even at 3 seeds per episode. `v6_seed_plan.py` now prints how many episodes its lists should
  give at these keep rates, and `--topup` plans the missing ones as one more part from seeds not yet listed (it
  writes `plan_topup_pNN.json`, never over the plan; tried on the toy plan: 7 kept of 14 planned -> 7 more planned).

**The census.** Where a fresh scene's target hangs is known only once the scene is built, so 4,500 fresh seeds
(10100000-10104499, used by nothing else) were built without running the teacher, as 15 queue jobs of 300
(`sim/scripts/sim_queue.sh`, seven side by side, about 8 s a scene):

    python -u base_grid.py --base 0.37,0.20 --jaw v5 --old-start --world crate23 --rig base --build-only \
        --seed-start <S> --scenes 300 --out ../outputs/v6/census_v6/cen_<S>.jsonl

Every seed is there once (counted by the records, not by the jobs' done markers). 4,487 scenes have a ripe truss,
13 have none. Where the target's cut point hangs when nothing steers it:

| Height \ row part | x0 (0.20-0.27 m) | x1 (0.27-0.34) | x2 (0.34-0.41) | x3 (0.41-0.48) |
|---|---|---|---|---|
| z0, below 0.20 m | 718 = 16.0 % | 296 = 6.6 % | 265 = 5.9 % | 227 = 5.1 % |
| z1, 0.20-0.26 m | 523 = 11.7 % | 236 = 5.3 % | 237 = 5.3 % | 367 = 8.2 % |
| z2, above 0.26 m | 775 = 17.3 % | 360 = 8.0 % | 221 = 4.9 % | 262 = 5.8 % |

- 45 % of the fresh scenes have their target in row part x0 and 16 to 20 % in each of the other three; the three
  heights are even (34 / 30 / 36 %). Likely reason, not measured: the target is the ripe truss that shows most at
  the start picture of the old base camera, and x0 is the row part nearest that camera.
- v5's balance step evened the row parts only partly (31 / 24 / 21 / 24 % of its 734 cut episodes) and did
  nothing about height within a row part: its cells hold from 35 (x2z2) to 87 (x0z0) episodes.

**The plan** (`sim/seed_plan_v6`, in the repo together with the census records it was made from; from `sim/`:
`python scripts/v6_seed_plan.py --census "../outputs/v6/census_v6/cen_*.jsonl" --old "../outputs/v6/cams/v5_*.npz"
--out seed_plan_v6`). 600 new episodes = 540 cut + 60 nothing-ripe (v5's share), in 24 parts of 25. The cut
episodes go to the cells with the fewest old ones, so that old and new together are level:

| Cell | Old 800 | New | Together | Fresh scenes in the census | Listed | Left for a top-up | Expected short |
|---|---|---|---|---|---|---|---|
| x0z0 | 87 | 20 | 107 | 718 | 60 | 634 | 0.0 |
| x1z0 | 56 | 50 | 106 | 296 | 150 | 146 | 0.0 |
| x2z0 | 67 | 39 | 106 | 265 | 117 | 148 | 0.4 |
| x3z0 | 45 | 61 | 106 | 227 | 183 | 44 | 0.8 |
| x0z1 | 61 | 46 | 107 | 523 | 138 | 385 | 0.1 |
| x1z1 | 48 | 58 | 106 | 236 | 174 | 62 | 0.0 |
| x2z1 | 51 | 55 | 106 | 237 | 165 | 72 | 0.5 |
| x3z1 | 68 | 38 | 106 | 367 | 114 | 253 | 0.4 |
| x0z2 | 82 | 24 | 106 | 775 | 72 | 634 | 0.4 |
| x1z2 | 70 | 36 | 106 | 360 | 108 | 252 | 0.3 |
| x2z2 | 35 | 71 | 106 | 221 | 213 | 8 | 0.8 |
| x3z2 | 64 | 42 | 106 | 262 | 126 | 136 | 0.4 |
| all | 734 | 540 | 1,274 | 4,487 | 1,620 | | 4.1 |

- Three scenes are listed per wanted episode (`OVERSUPPLY`), a part's list being tried in order until each of its
  cells is full. At the keep rates above the lists should give about 536 of the 540 cut episodes. Why 3: at 2.5
  they give 529 and at 4 they give 538, but 4 lists every fresh scene of x3z0 and x2z2, so a part that ends short
  there could not be topped up; at 3 every cell keeps more scenes than twice its expected shortfall needs (the
  tightest is x2z2 with 8 left for 0.8 expected short).
- The 60 nothing-ripe episodes: each part lists two scenes more than it needs (106 in all): the census's 13
  scenes without a ripe truss first, then 93 from the two fullest cells (x0z2 69, x0z0 24), which the recorder
  builds with nothing ripe (`hold`), as v5 did (it kept 64 of 64 of them). The parts hold 0 to 5 of them (part 15
  none, part 0 four).
- A part's list has 67 to 75 scenes for its 25 episodes; no scene is in two lists (1,726 listed in all).

**Is the census's scene the scene the recorder builds?** The census (above) builds each fresh seed with rig
`base` and no start change; the recorder uses rig `trio` on the old layout and the start change. The first 300
recording seeds built the recorder's way (`base_grid.py --build-only --rig trio --layout-rig base
--start-jitter-deg 3`, `outputs/v6/census_v6_jit`): the same trusses at the same places in 300 of 300, the same
target and the same cell in 299. In the one that differs (10100228) two trusses are ripe and the moved arm
changes which of them shows more at the start frame; the recorder counts an episode in the cell it really has, so
this costs nothing but one seed's place in the plan.
- Draws the start change needs: the first is clear in 56 % of the scenes, three in 92 %, eight in 99 %; 2 of 300
  (10100005, 10100237) are never clear in 20 draws and start at the exact pose. The elbow's change runs from -3.0
  to +0.8 deg (mean -1.0), the other four joints use the full 3 deg both ways.

**The rehearsal on the real lists** (2026-11-27, 02:21-02:47). The recorder's own command with `--dry` (the
teacher plans and plays every scene, no dataset is written) on the first two lists, as two queue jobs side by
side with a third teacher job: `python generate_truss.py --teacher --no-dr --no-yolo --rig trio --layout-rig base
--world crate23 --start-jitter-deg 3 --noise-share 0.5 --retries 6 --seeds seed_plan_v6/p00.jsonl --seed-start
10100000 --episodes 25 --dry --repo-id krish5831/v6_dry` (and `p01.jsonl`; logs `outputs/v6/rehearsal_p0*.log`,
`~/.cache/blush_sim/truss/v6_dry*_dry_20261127_0221*.jsonl`):

| Part | Kept | Cells at their quota | Scenes built | Refused | Rows of the list reached | Time | Peak memory |
|---|---|---|---|---|---|---|---|
| p00 | 25 of 25 (4 nothing-ripe) | all 10 | 31 | 6: 4 no plan, 2 with every dry run failed | 49 of 69 | 25 min | 1.9 GB |
| p01 | 25 of 25 (3 nothing-ripe) | all 11 | 32 | 7: 5 no plan, 2 with the noisy run failed | 47 of 71 | 20 min | 2.1 GB |

- The teacher kept 43 of the 56 cut scenes it tried = 77 % (v5's recording: 70 %), so both parts filled every
  cell with a third of their lists unused. 18 and 15 rows were passed over without a scene being built (their
  cell was full by then), which is the step that replaces v5's balance.
- A kept episode's cell is the list's in 42 of 43; the one that differs (10100032: listed as x3z2, is x2z2) was
  counted where it really hangs.
- Start change: the first draw was clear in 39 of the 63 scenes, the others took up to 12; one scene started at
  the exact pose (10100005 again, refused: "start pose not clear", as without the change).
- About half of the kept cut episodes are noisy ones (10 of 21 and 10 of 22; `--noise-share 0.5`). ⚠️ The log
  record of a nothing-ripe episode can carry the `noise` key too (it is drawn per seed before the scene is built);
  such an episode is never played with noise, so count noisy episodes among the cut ones only.
- ⚠️ What this does not show: a dry part plans and plays only (0.8-1.0 minutes per kept episode here). The
  recording pass (the kept plan played once more with the three cameras rendered, the pictures stored and the
  gate's fingerprints taken) comes on top and has still never run; the trial part is its first run. Peak memory
  with a dataset open was 4.4 GB a part for v5.

**The policy-test scenes with the new post** (2026-11-27, 02:25-03:25; 8 queue jobs of 25 scenes,
`outputs/v6/heldout_trio/`): `python -u base_grid.py --base 0.37,0.20 --jaw v5 --old-start --world crate23 --rig
trio --layout-rig base --retries 6 --seeds <25 seeds of the list>`, no start change, as in a policy test.
- All 200 scenes of `heldout_v5.jsonl` and `heldout_v5b.jsonl` rebuild with the truss their list names (200 of
  200), and the teacher completes all 200 (its first plan in 83 and 79 of the 100, the others on a retry), the
  25 scenes a checkpoint test uses included.
- ⚠️ No teacher rate: the lists hold scenes a teacher dry run with `--retries 6` solved when they were made (on
  MuJoCo 3.8.1, old bracket). What it says: the test sets stand as listed on MuJoCo 4.0.1 with the new post in the
  scene, so a policy trained on dataset v6 can be tested on the same 100 scenes as the v5 policies.

**Time.** v5's 800 episodes took 1,548 worker-minutes by the parts' own logs = 1.93 minutes per kept episode
(parts of 25: median 45 minutes, 17 to 81; `record_parts.sh`'s header says 7.4 h by the clock). 600 episodes at
that rate are about 19 worker-hours, so 6 to 7 hours on three workers; the third camera adds rendering and
writing, the missing balance step saves scenes (v5 built 625 scenes only to turn them away; the seed plan skips a
full cell's seeds without building them). The re-make of the
old 799: 1.4 to 4.9 hours of rendering in one process (0.013 s a frame alone, 0.046 s with three other jobs
running: section 26), before the video writing, which has not been timed. One part of each, run first, gives the
real figures.

**Disk.** The picture rule (H.264, every frame a key frame, qp 23: `picture_store.py`) costs about 18 kB a frame
on start pictures, more with the arm in view. About 1,400 episodes x 3 cameras x 480 frames = 2.0 M frames, so
the merged dataset is about 36 GB (v5: 6.6 GB for two cameras), 29 GB at qp 26. The parts and the merged copy
exist side by side until the parts are deleted: 70 to 95 GB at the peak. Free on the laptop tonight: 136 GB.
⚠️ The qp must be chosen before the first part is written (one dataset, one setting).
⚠️ This estimate was low: the trial (section 28) measured 25.8 kB a picture on real frames, so about 52 GB at
qp 23 and 104 GB at the peak.

**Order after the go** (the commands are in `sim/README.md`, "Dataset v6"). Neither `remake_pictures.py part`, the
real recorder with three cameras, nor a merge of the two kinds has ever run, so:
1. one re-made part on one worker (`remake_parts.sh ... 0 1 1`): look at its peak memory, seconds per episode with
   the video writing, its size on disk, and at a few of its frames;
2. one recorded part (`record_parts.sh ... 0 1 1` with the seed plan): the same, and kept against quota;
3. merge the two into a trial dataset (`merge_parts.py`, which runs the picture gate on the result);
4. only then the other parts on three workers each, the top-up if parts ended short, the real merge, the gate, and
   the upload (the owner's step: nothing goes to the Hub by itself).

⚠️ Owed before the owner's five-video review of the new dataset: `scripts/review_videos.py` is built for v5 (two
cameras side by side, merged index = 25 x part + local index). Dataset v6 has three cameras, the re-made part 14
has 24 episodes and a new part can end short, so its episode numbers must come from the merged dataset, not from
25 x part. Not changed tonight. Done 2026-11-27: `scripts/v6_check.py videos` cuts the five videos with the three
cameras side by side and takes the episode numbers from the parts' logs and sizes (section 28).

**Decisions that are the owner's** (asked in the morning summary of 2026-11-27; nothing below is switched by me).
Owner, 2026-11-27 morning: "yea go for the trail and the data set name whatever you gave is good and go with the
36gb version". So of the list below: 1 is given for the trial only (the rest of the run waits for the trial's
report), 2 is `krish5831/blush_sim_teacher_v6`, 3 is qp 23 (which measures 52 GB, not 36: section 28). 4 to 10 are
open; 5 is in the trial's recorded part because it is in the documented command.
1. The go: first the trial of one part of each (steps 1-3), then the rest. The re-make and the recording run one
   after the other, not side by side (three workers each fill the memory rule).
2. The dataset's name. "The same dataset as before" cannot be the old repo itself: the pictures of the old 800
   are new files under other camera names (`high`, `low`, `claw` for `base`, `claw`), so pushing there would
   replace v5. Proposed: a new private repo (`krish5831/blush_sim_teacher_v6`); v5 stays as it is.
3. The stored pictures' quality before the first part is written: qp 23 (about 36 GB) or qp 26 (about 29 GB).
4. The start position: dataset v6 keeps the old folded start (section 25); the code default is the owner's.
5. The start change of up to 3 deg per joint for the new episodes (section 26): in the documented command, off by
   default in the code. Policy tests keep starting at the exact pose.
6. The cue's form on the pictures: the box is drawn over whatever hides the truss and is cut off at the picture's
   edge (section 26, low camera and near trusses), as in v5.
7. Whether the two guards (`--start-guard --clip-actions`) become the standard for policy tests.
8. A second copy of `~/.cache/blush_sim/states` (3.0 GB, the only source of the old episodes' pictures in any new
   form); an upload anywhere needs the owner's word.
9. `CLAUDE.md` says "video codec libsvtav1": true for the real rig's recordings, while the simulator's datasets now
   store H.264 by the picture rule. One line there would say so.
10. The real cart: the camera upright stands 12.5 cm outside the plank rig's end frame, and arm B needs the same
    post turned half a turn, not a mirror image (section 24). Nothing is built or drawn.

Owner, 2026-11-27 midday, shown 7 to 10 as "four smaller things": "finish the four smaller things also". What
was done for each: section 29. 4 to 6 stay as they are in the run (old start, 3 deg start change, the cue's form).

## 28. The trial (one re-made part, one recorded part, one merge), then the full run (2026-11-27, after the owner's go)

The go was for the trial only (section 27, decisions). Names: parts `krish5831/blush_sim_teacher_v6_old_p00` and
`..._new_p00`, merge `krish5831/blush_sim_teacher_v6_trial`, all local (`~/.cache/huggingface/lerobot`); nothing
went to the Hub. Commands as in `sim/README.md`, one after the other, one worker each:

| | Re-made part (v5 episodes 0-24) | Recorded part (seed plan `p00`) | Merge of the two |
|---|---|---|---|
| Ran | 08:26-08:38 | 08:39-09:13 | 09:14 |
| Episodes | 25 of 25 (2 nothing-ripe) | 25 of 25 (4 nothing-ripe) | 50 |
| Frames | 12,254 | 11,413 | 23,667 |
| By the clock | 11 min 17 s | 34 min 31 s | 9 s |
| Processor time | 22 min 4 s | 47 min 6 s | 15 s |
| Peak memory (the job's cgroup, from the journal) | 3.3 GB | 3.6 GB | 2.6 GB |
| Video on disk | 953 MB = 38.1 MB an episode | 881 MB = 35.3 MB an episode | 1.83 GB |
| Picture gate (stored frames read back) | 150 of 150 the same | 150 of 150 | 300 of 300 |

**Checked with `scripts/v6_check.py`** (new; "the worker ended with exit 0" says nothing, both worker scripts
exit 0 whatever the part did, and a short part still finalizes):
- Both parts and the merge: cameras `high`, `low`, `claw`; stored as H.264, every frame a key frame, qp 23, no crf
  (`picture_store.encoder_of(features) == encoder()`, what `eval_truss.py` will ask of the training dataset); the
  gate file is there and every fingerprinted frame reads back the same (2 frames x 3 cameras an episode).
- Re-made part: the joint readings and commands of all 12,254 frames equal v5's bit for bit; no cut episode has an
  all-zero box in its cue numbers.
- Recorded part: every zone at the plan's quota; the cue numbers in the dataset equal the log's. The recorder
  built the same 31 scenes in the same order as the rehearsal of the night (section 27) and kept the same 25. It
  refused 6: 4 with no plan (one is 10100005, whose start pose is never clear) and 2 whose seven dry runs all
  failed. ⚠️ The two refusals only a recording pass can make ("recording differs from the dry run", "recording
  picked another truss") did not occur: 0 of 25. Noisy: 10 of the 21 cut episodes. Start pose: first draw clear in
  25 of 31 scenes, second in 5, one at the exact pose.
- Merge: episodes and frames are the parts' sums, and every part's joint readings, commands and cue numbers stand
  at their place in the merge bit for bit.
- Pictures read back through `LeRobotDataset` (`v6_check.py sheet`, `outputs/v6/trial/`: a re-made cut, a
  recorded cut, a recorded noisy cut, a nothing-ripe scene of each kind; start frame and mid-episode, three
  cameras): the cue box and cross are on `high` and `low`, none on a nothing-ripe scene, the claw camera shows the
  stalk between the jaws mid-episode. Five review videos (`v6_check.py videos`,
  `outputs/videos/review_blush_sim_teacher_v6_trial/`, one look only); two videos and one sheet went to the owner.
  ⚠️ The two videos sent had one frame too many: the next episode's start frame as their last frame (cut by
  rounded timestamps). A slip of the cutting, not of the dataset; `videos` now stops by frame count, and the five
  were cut again.

**Size: the estimate of section 27 was low by a factor 1.43.** It came from six start pictures (18.1 kB a
picture at qp 23). Real frames, with the row in view of the two post cameras and the arm moving, take 25.8 kB:

| MB for a part's frames | high | low | claw | per picture, mean |
|---|---|---|---|---|
| Re-made part (12,254 frames) | 422 | 359 | 172 | 25.9 kB |
| Recorded part (11,413 frames) | 393 | 336 | 152 | 25.7 kB |

At these sizes the whole dataset is 30.4 GB (799 old) + 21.2 GB (600 new) = **51.6 GB of video at qp 23**, not
36. Other settings, measured by decoding the re-made part's own videos and encoding them again (the same method
at qp 23 gives 0.954 of the stored size, so the ratios are taken against that), and the loss on the six raw start
pictures (mean difference to the raw picture in grey levels of 255; about 1.6 of it is the colour format, which
every setting shares; `picture_store.py selfcheck`'s method):

| qp | Size against qp 23 | Whole dataset | Loss |
|---|---|---|---|
| 18 | not measured on real frames | | 1.61 |
| 23 (the owner's choice) | 1 | 52 GB | 1.70 |
| 26 | 0.83 | 43 GB | 1.78 |
| 28 | 0.68 | 35 GB | 1.87 |
| 30 | 0.58 | 30 GB | 1.96 |
| v5's storage (AV1, 2 cameras) | | 6.6 GB | 1.94 |

Every constant qp keeps the picture rule (a stored frame = its picture sent through alone). Peak on disk at
qp 23: the parts and the merged copy side by side, 104 GB, against 134 GB free. A free Hugging Face account has
100 GB of private storage (huggingface.co/docs/hub/storage-limits, read 2026-11-27).

**Time for the rest, from these two parts.** Re-make: 31 parts x 11.3 min = 5.8 hours of one worker, about 2 hours
on three. Recording: 23 parts x 34.5 min = 13.2 hours of one worker, about 4.5 hours on three (a part's time
varies with its scenes: the rehearsal's dry passes took 25 and 20 minutes), then the top-up part and the merge.
Together about 7 to 8 hours, against the 10 to 12 guessed in section 27. Memory: the peaks above are one part of
each kind. v5's recorded parts peaked at about 4.4 GB (`record_parts.sh`), and a part's peak depends on its
scenes. Three workers at 3.6 GB leave 10 GB of the 21 GB available free, three at 4.4 GB leave just under 8 (the
rule asks 8). So: three workers, one kind after the other as planned, and a look at `free -g` once the first
three parts are well under way. ⚠️ Not measured: three workers side by side (the trial ran one at a time; v5's
recording ran three without slowing down), the top-up, the 52 GB merge.

**What is now in the parts.** If nothing changes, the two `p00` parts are part 0 of the real run: qp 23 and the
start change of up to 3 deg (`--start-jitter-deg 3`) are then in the dataset. Changing either means deleting both
part folders and redoing them (46 minutes). The `_trial` merge is a throwaway and does not get in the way of the
real merge (`krish5831/blush_sim_teacher_v6`).

**The full run: done 2026-11-27, 09:52-21:51** (owner, after the trial's report: "go" and "lets do 52gb" = the
rest at qp 23, the start change kept, the trial's two parts as part 0). The dataset is
`krish5831/blush_sim_teacher_v6`, on this laptop only (`~/.cache/huggingface/lerobot/krish5831/blush_sim_teacher_v6`):
nothing went to the Hub.

| | Re-made (v5's episodes, new cameras) | Recorded (new) | Merged |
|---|---|---|---|
| Episodes | 799 (64 nothing-ripe) | 600 (60 nothing-ripe) | 1,399 |
| Frames | 383,289 | 282,025 | 665,314 |
| Video on disk | 29.61 GB | 21.75 GB | 51.36 GB |
| Parts | 32 | 25 (24 and the top-up) | 57 |
| Ran | 09:52-12:15 | 12:04-21:23, top-up 21:27-21:45 | 21:47-21:50 |
| One part by the clock | 11-15 min | 23-111 min, median 44 | 2 min 54 s |
| Peak memory of one part (journal) | 2.8-3.4 GB | 3.3-3.9 GB | 7 GB = the cap |

It ran as the queue unit `blush-queue-v6run` (`MAXJ=3 sim/scripts/sim_queue.sh v6run outputs/v6/jobs_v6run.txt`), three
workers at a time: the three re-make workers, then, as each ended, a recording worker. At the five looks during the
recording, 15 to 17 GB of memory were available with three workers running (the rule asks 8). The journal gives the
merge a peak of 7 GB, which is its cap; it ended with exit 0. Probably the files it copies count as its memory until
the cap makes the kernel drop them (a guess, not measured; the trial's merge of two parts peaked at 2.6 GB).

**Checked** (`scripts/v6_check.py parts` on all 57 parts, `merged` on the merge; `outputs/v6/check_parts_final.log`,
`check_merged.log`; every line "ok"):
- Every part and the merge: cameras `high`, `low`, `claw`; H.264, every frame a key frame, qp 23; the gate file is
  there and every fingerprinted frame reads back the same (8,394 of 8,394 on the merge = 1,399 episodes x 2 frames
  x 3 cameras).
- Re-made: the joint readings and commands of all 383,289 frames equal v5's bit for bit; no cut episode has an
  all-zero box in its cue numbers. Part 14 has 24 episodes (v5 episode 353 does not rebuild), the other 31 have 25.
- Recorded: 849 scenes built, 600 kept (71 %). Refused 249: no plan 144, every dry run failed 62, the noisy run of
  the chosen plan failed 35, the scene's cell was already full 8. The two refusals only a recording pass can make
  ("recording differs from the dry run", "recording picked another truss"): 0 in all 25 parts. Noisy: 244 of the 540
  cut episodes. Start pose: the first draw was clear in 502 of the 849 scenes; 10 scenes fell back to the exact
  pose. The cue numbers in the dataset equal the log's in every part.
- Five parts ended one episode short (06, 11, 13, 14, 16: a cell's listed scenes ran out before its quota).
  `v6_seed_plan.py --topup` planned exactly those five (cells x1z1, x2z1, x1z2, x2z2, x3z2; 30 scenes not listed
  before: `sim/seed_plan_v6/p24.jsonl`), and part 24 kept 5 of the 9 scenes it built, in 18 minutes. With it, every
  cell holds exactly the number of new episodes the plan asked for, and 60 are nothing-ripe. (The plan had
  expected 536 of the 540 cut episodes from its lists; they gave 535.)
- Where the cut point hangs, old + new together (4 parts along the row x 3 heights): 106 or 107 episodes in each
  of the 12 cells, against 35 to 87 in v5 alone. That is by the plan's count, which has 734 of v5's cut points; the
  re-made set has 735 cut episodes (799 less 64 nothing-ripe), so one cell holds one more than counted (which one
  was not looked up). The new 540 cut episodes: 20, 50, 39, 61 (low), 46, 58, 55, 38 (middle), 24, 36, 71, 42
  (high), each row from the arm's left to its right.
- Merge: 1,399 episodes and 665,314 frames, the parts' sums; every part's joint readings, commands and cue numbers
  stand at their place in the merge bit for bit.
- Five review videos (`v6_check.py videos`, `outputs/videos/review_blush_sim_teacher_v6/`, one look only: a re-made
  cut, a short and the longest new clean cut, a new noisy cut, a new nothing-ripe scene). Four frames of each
  looked at: the box and the cross are on `high` and `low`, the claw camera shows the stalk between the jaws, the
  cut truss ends in the crate, the nothing-ripe scene has no box and the arm stays home. In the noisy clip (seed
  10102775) three red fruit stay in the box after the cut: they are the neighbour s3t0, an "almost ready" truss
  (3 ripe, 2 turning, 1 green) that the harvest rule leaves; the target s2t1 (6 ripe) is the one in the crate.

**Time: the estimate was too low.** 7 to 8 hours were estimated; it took 12 (09:52-21:51).
- The re-make went as estimated (2 h 23 min). The recording took 20.0 hours of worker time against 13.2
  estimated from the trial's one part: a part took 23 to 111 minutes, with how many of its scenes the teacher
  refuses and how long the refused ones' dry runs last (part 19 built 33 scenes in 23 minutes, part 20 built 42 in
  111).
- ⚠️ The three workers each had a fixed list (every third part). One was done at 16:45, the second at 18:14, the
  third at 21:23: the last four and a half hours ran on two workers, then one. A helper could not take over a
  waiting part safely, because a worker deletes a part folder that has no parquet footer yet. A next recording
  should let a free worker take the next part nobody has started (not changed in `record_parts.sh` now).

**Left as it is, the owner's call:** nothing is uploaded and nothing trained. On disk: the merged dataset (51.4 GB),
its 57 parts (51.4 GB again), the trial merge (1.8 GB) and the two review-video folders; 34 GB are free. The
second copy of the simulator states was brought up to date after the run (3,169 files, 3.6 GB, every file's
SHA-256 the original's). Deleting the parts, the trial merge or the review videos needs the owner's word, as does
the upload (`sim/colab_train_act_v6.ipynb` reads the dataset from the Hub).


## 29. The four smaller decisions, done (owner, 2026-11-27 midday: "finish the four smaller things also")

Decisions 7 to 10 of section 27. Done while the full run was going, so nothing the run's workers load was touched
(`scene.py`, `cameras.py`, `lens.py`, `picture_store.py`, the `truss_*` modules, the worker scripts), and no fourth
simulator job was started.

**7. The two guards are the standard for policy tests.** `colab_tests.sh`, `test_all_checkpoints.sh` and
`train_and_test.sh` pass `--start-guard --clip-actions` unless `GUARDS=""` is set. `eval_truss.py`'s own defaults
stay off, so an old checkpoint re-run by hand still compares with the earlier tables. `checkpoint_table.py` has a
"Guards" column, and a step tested with and without them gets a row for each.
- Checked: the three scripts against a stand-in launcher that only prints (the flags appear, and vanish with
  `GUARDS=""`); the table script on `act_teacher_v5b64`'s existing logs (53 lines, the same apart from the new
  column, which reads "none") and on made-up logs with and without guards.
- ⚠️ Not run: a real checkpoint through the scripts with the guards. The one real run of the guards is section 23's
  by hand. With the start guard on, the "holds left alone" column is the guard's result in the scenes it fired in,
  not the policy's: the column says how many.

**8. A second copy of the saved states**: `~/datasets/blush_sim_states`, 3.0 GB, 2,570 files, made 2026-11-27 11:41
with `rsync -a` from `~/.cache/blush_sim/states`; every file's SHA-256 equals the original's (`MANIFEST.sha256` in
the folder: `cd ~/datasets/blush_sim_states && sha256sum -c --quiet MANIFEST.sha256`).
- ⚠️ Same disk: it covers a wiped cache folder, not a dead drive. Nothing was uploaded; a copy off the laptop needs
  the owner's word.
- Brought up to date after the run (2026-11-27 21:53, the same `rsync -a`): 3,169 files, 3.6 GB, with the states
  of all 600 new episodes; the manifest is made from the original and every file of the copy checks against it.

**9. `CLAUDE.md`**: one line under the codec rule: `libsvtav1` is for the real arm's recordings; simulator datasets
since v6 store H.264 through `sim/picture_store.py`.

**10. The camera post on the real cart**: worked out and drawn for the plank rig, not built
(`hardware/greenhouse/pipe_rail_rig/cart_camera_post.py`, its README section, `renders/cart_camera_post.png`).
- The lens points are the dataset's: 350 mm to the arm's left, 100 mm toward the row, 420 and 50 mm above the deck
  top (by ruler from the pan axis: 350 mm left, 61 mm toward the row). The rod stands at rig x -143, y 296 for arm 1.
- **Arm 2 is not a mirror image.** `armYaw = [90, -90]` in `pipe_rail_rig.fs`: arm 2 is arm 1 turned half a turn, so
  its post is arm 1's turned half a turn about the middle of the house (x 1043, y 104). A mirrored post would stand
  on arm 2's right and flip its pictures. Sections 24 and 27 said "mirror image"; corrected there. ⚠️ `scene.py`'s
  comment above `CART_CAMS` still says it: to be corrected once the run's workers have ended.
- Carried by a 350 mm boom of the 44 x 44 batten under the deck's end, turned 14 deg to pass between the wheel
  brackets, and a 500 mm M12 threaded rod through its outer end. M12 is thinner than the simulator's 16 mm post, so
  the sweeps of section 26 still hold. Everything else stays at or below the deck top. 15 clearances computed from
  the `.fs` dimensions; the tightest are 2 mm (boom end to the cleat under the arm), 9 mm (boom over the rail tubes)
  and 18 mm (rod past the printed fruit when the cart rolls).
- **⚠️ New finding: the rig's end frame is in the pictures.** In the simulator the end frame is 370 mm from the arm,
  behind the cameras. On the plank rig it is 225 mm away, so the post looks in through it: the end frame's row post
  covers 25 % of the high camera's picture and 24 % of the low one's (the left side; rig boxes projected through the
  simulator's lens model). The band where the trusses hang is clear of it (columns 260-369 and 241-354 of 640,
  against 0-235 and 0-221 for the frame).
- Three ways, the owner's call: build as drawn and see; a house 300 mm longer (end frames 375 mm from each arm,
  "Inside length" 1200: at least one more batten and a new cut plan); or put the rig's end frame into the simulated
  scene and re-make the pictures from the saved states.
- Sway of the cameras: a beam-formula estimate, not a measurement: about 22 Hz for the M12 rod on this boom, 25 Hz
  for M16 (the boom's twist sets the limit, so a thicker rod hardly helps).
- ⚠️ Weak point: only 75 mm of the boom lies under the deck, because the cleat under the arm is in the way. Its three
  screws sit close together and a knock on the rod levers on them. Notching the boom over the cleat gives more hold.
- **⚠️ Noticed on the way: the crates.** No crate is drawn on the cart. The dataset's crate (world `crate23`) lies
  133 to 363 mm to the arm's right, which on this cart is between the two arms. Placed like that, arm 1's crate is
  at rig x 358-588, y 30-310 and arm 2's at x 312-542, y 90-370: they overlap by 185 mm along the cart, and each
  reaches 51 mm past the deck's edge (deck y 81-319). Not solved here: it is a layout question for the rig.
- ⚠️ Not done: the Onshape model and the cut plan (no CAD was changed), the camera clamps, a sweep of the recorded
  episodes against the boom (it is below the deck top, where the simulator has its table).
- **⚠️ Run 2026-11-27 21:27-22:15, after the dataset run: the recorded motions do NOT stay clear of this rig's END
  POSTS**, which stand 145 mm nearer the arm than the simulator's end frame. `whatif/camera_sweep_logs.py arm
  --every 1` over the 800 old logged episodes (384,677 frames, 28 min) and, with the new `--sessions v6new`, over
  the 600 new ones (282,625 frames, 20 min; that is the dataset's 282,025 plus one per episode). 16 upright lines
  from the deck to 0.52 m: 2 for a control (the dataset's own camera post in both spellings), 9 on the row-B end
  post's two faces that look at the arm (x 0.101-0.145, y 0.378-0.422), 5 on the row-A post (x 0.101-0.145,
  y -0.022 to 0.022). The cart stands as drawn: centred, each arm 225 mm from its end frame.

  | | old 800 | new 600 |
  |---|---|---|
  | control: nearest to the dataset's camera post | 4.4 cm (seed 10005040, frame 50), as in section 26 | 4.7 cm (seed 10100680, frame 416) |
  | row B, nine lines together: a line through one of the arm's boxes | at least 50 episodes | at least 53 |
  | row B: within 1 / 2 / 4 / 6 cm | 123 / 169 / 380 / 492 | 115 / 155 / 264 / 332 |
  | row B, the corner line 0.145:0.378 alone: within 4 cm | 380 episodes, 8,259 frames | 264 episodes, 6,408 frames |
  | row A: nearest | 7.9 cm (seed 10007066, frame 18) | 8.2 cm (seed 10100680, frame 530) |

  - Where things are in simulator coordinates: the arm base at (0.37, 0.20), the row it faces at y 0.38-0.40, its
    left is -x. The simulator's end frame is three 6 mm plates at x -0.006 to 0 (`ef0_post0..2`, y 0.4, 0 and -0.4
    +/- 0.03, with collision), 370 mm left of the base; this rig's posts' inside faces are at x 0.145.
  - Cause, from four of the nearest old episodes frame by frame (seeds 10012041, 10024034, 10019045, 10002053): the
    start pose has the fixed finger's tip at (0.140, 0.196, 0.102): the hand points left, 230 mm from the base, and
    is already 5 mm past the plane of the rig's end frame, in the opening between the two row posts (per
    `pipe_rail_rig.fs` the end frame has only the posts between the floor tie and the string rails). The swing out
    to the row and the swing home from the crate both pass the corner (0.145, 0.378): the tip goes through e.g.
    (0.133, 0.337), (0.172, 0.398) on the way out and (0.151, 0.389), (0.154, 0.422) on the way home. The parts
    nearest the line are the finray plates and the fixed pad, all box geoms.
  - "At least": lines 11 mm apart, sampled every 10 mm of height, against plates a few mm thick; the -0.2 cm the
    sweep prints is half a plate's thickness (`box_dist` is negative inside a box), not a depth into the post.
  - So the longer house is needed for the motions, not only for the pictures: built as drawn the hand meets the row
    post, and re-made pictures keep the same motions. Arm 2 is the half-turn image, so the same holds at the open
    end. Written into the rig README ("Checked 2026-11-27"); the owner was told.
  - Over all 1,400 episodes (`whatif/end_post_sketch.py`, which also draws
    `hardware/greenhouse/pipe_rail_rig/renders/end_post_check.png`): the fixed finger's tip at the first frame is at
    x 0.133-0.146, y 0.183-0.209, z 0.081-0.133 (the start pose with its 3 degree change); it is past the frame's
    inside face at some frame in every episode, the 124 nothing-ripe ones included, and reaches x 0.066 at most
    (79 mm past the face, at y 0.248, z 0.262: through the opening). When, from six of the nearest episodes (old
    10012041, 10024034, 10019045, 10002053; new 10102678, 10100955; one-off, the corner line, every frame): within
    4 cm in frames 17-70 (the swing out) and 349-406 (the swing home), in 10012041 also 106-121 (at the cut: its
    target hangs on the leftmost stem). The finray box geoms are 1.2 to 4 mm thick.
  - **The plants and the cut truss** (`plants --n 0 --every 3`, 16 lines, old in two halves 21:27-22:25, new with
    `--sessions v6new` 22:06-22:43; no scene skipped). Control: 1.7 cm for the old (seed 10023057, frame 207), as in
    section 26. Row B, nine lines together: within 4 cm in 207 of 735 old and 158 of 540 new cut episodes, within
    2 cm in 67 / 58, a ball on a line in 34 / 37, nearest -1.3 / -1.4 cm (a fruit's ball has a 10-15 mm radius).
    Row A: within 4 cm in 8 / 11, on a line in 4 / 2.
  - ⚠️ What that is: NOT mostly trusses hanging there. One-off lookup of the nearest part at the named frame in
    eight episodes (row B: 10022070, 10004032, 10102048; row A: 10102852, 10021000, 10000046; the dataset's camera
    post: 10100475, 10100422): each time a fruit of the TARGET truss, which at the first frame was 19 to 41 cm from
    that line.
    Frame by frame in 10100475, 10102852, 10021000: after the cut the hand does not go right. It pulls the truss to
    the arm's left (tip to x 0.08, 29 cm left of the base, z 0.28-0.30), then lifts to z 0.45-0.49 and passes over
    the arm's own base to the crate. The truss dangles below and outward on the way (a fruit at x 0.02-0.07).
  - The string rails of the rig (underside 0.52 m above the arm base, along both row lines): one-off look over all
    1,400 episodes with the arm's parts as bounding boxes: the highest top under the row-B rail is z 0.478 (seed
    10023024, frame 447), under the row-A rail 0.451: at least 42 and 69 mm of air. The highest anywhere is 0.527,
    over the arm's own base (seed 10100172), where the rig has nothing.
  - **How much of that is a truss hanging there before anything moves:** `plants --n 0 --every 100000` (the first
    frame only, the same 16 lines; old 22:27-23:05, new 23:05-23:29). Within 4 cm of a row-B line at the first
    frame in 94 old / 65 new episodes (nearest 2.3 / 2.5 cm, no ball on a line); none at row A (nearest 12.0 /
    13.3 cm) and none at the dataset's camera post (8.9 / 8.2 cm). So a part gets within 4 cm only during the
    episode in 113 old / 93 new, and every ball on a line (34 / 37) comes from motion.
  - The old `plants` runs measure 735 scenes, not 736: seed 10014003 (v5 episode 353) does not rebuild as recorded
    and is skipped, the same episode v6 lacks (section 26). In the arm sweep it is 4.2 cm from the corner line, so
    the arm's 50 / 123 / 169 / 380 also hold for v6's 799 re-made episodes (492 within 6 cm becomes 491).
  - **The longer house** (way 2, inside face of the row post 375 mm from the arm): `arm --every 1
    --cams=g_0.02_0.30_0.42,-0.005:0.378:0.52,...` with nine lines at x -0.005 to -0.049, y 0.378-0.422 (old
    22:42-23:02, new 23:02-23:16). Nearest 10.0 cm old (seed 10005040, frame 59) and 9.4 cm new (seed 10100680,
    frame 407); no episode within 6 cm of any line; the control gives 4.4 / 4.7 cm again. That post's inside face
    lies 5 mm behind the front of the simulator's end-frame plate `ef0_post0` (`scene.greenhouse_xml`: x -0.006 to
    0, y 0.37-0.43, to z 0.59, a solid in every recording), which is 60 mm wide against the post's 44.
  - **The longer house, the rest** (queue `endpostw2p`, 2026-11-27 23:36 to 2026-11-28 00:27, job file
    `outputs/v6/jobs_endpostw2p.txt`): `plants --n 0 --every 3` on those nine row-B lines plus five on that
    house's row-A post (x -0.005 to -0.049, y -0.022 to 0.022), and `arm --every 1` on the five row-A lines.
    Controls as before: plants 10 episodes / 1.7 cm old and 15 / -0.9 cm new, arm 4.4 / 4.7 cm; seed 10014003
    skipped again. Arm to the row-A post: 16.8 cm old (seed 10003042, frame 21), 16.7 cm new (seed 10101695,
    frame 32). Plants at the sampled frames: row B 7.6 cm old / 5.4 cm new, row A 4.8 / 7.3 cm; no episode within
    4 cm of any line.
  - ⚠️ `--every 3` does not see the nearest frame: a carried truss moves up to 3.9 cm in a frame (seed 10100475,
    1.16 m/s). So the 36 episodes that came within 10 cm of a longer-house line at the sampled frames (19 old, 17
    new) were run again at every frame (one-off driver around `plants`, log
    `outputs/v6/endpost/w2_every_frame.log`): row B 7.3 cm old (seed 10019023, frame 281) / 4.6 cm new (seed
    10100475, frame 311: the swing that ends on the camera post), row A 4.8 cm old (seed 10021002, frame 296) /
    7.2 cm new (seed 10101033, frame 340). None within 4 cm. The largest change against a sampled value is
    1.0 cm. On both posts the lines along the side face (x -0.016 to -0.049) come out farther than the corner
    line, so no part went round behind the plate. The other 1,239 cut episodes are beyond 10 cm at the sampled
    frames.
  - ⚠️ For the same reason the as-drawn `plants` counts above (207 / 158 within 4 cm, 34 / 37 on a line) are
    floors: they are from every third frame.
- **⚠️ New, from the control line of the same runs: in the NEW episodes the cut truss comes nearer the dataset's own
  camera post than in the old ones.** Section 26 checked the 800 old episodes only. Arm: never nearer than 4.7 cm.
  Plants: within 4 cm of the line under the lenses in 15 of the 540 new cut episodes (old: 10 of 735), within 2 cm
  in 4, and in one a fruit's ball lies on that line (seed 10100475, frame 315: fruit s2t1_t4 at (0.025, 0.299,
  0.122), carried by the left).
  - `camera_sweep_logs.py touch --sessions v6new --from new_arm_eps.json new_plants_eps_0.json
    new_plants_eps_1.json --cams g_0.02_0.30_0.42` (23:00-23:06): the 36 new episodes within 6 cm of that line,
    replayed in the recorder's own model. 35 touch nothing. **One does: seed 10100475**: the fruit s2t1_t4 and
    s2t1_t5 are in contact with the high camera's post in 4 frames (313, 314, 315, 317), 6.0 mm deep at most.
  - ⚠️ **Corrected 2026-11-27 23:47: that is a real knock, not a pass through something that was not there.** This
    bullet (and both READMEs) first said the post was drawn in the new episodes but was not a solid when they
    were recorded. Wrong. With `--rig trio --layout-rig base` the scene is DECIDED with the old bracket (which
    plants, which truss is ripe); then `truss_scene._build_once` composes the model again with rig trio's
    brackets, as ordinary solids, and without the old one. Checked on that seed's model built as the recorder
    builds it (`ts.build(seed, mounts=RIG_FIXED["base"], show_mounts=RIG_FIXED["trio"], jaw="v5")`, the call in
    `so101_mujoco._build`): `high_cam_post`, `low_cam_post` and both housings have contype 1 and conaffinity 1,
    and no `base_cam_*` geom is in it. The logged motion says the same: the two fruit come at the post at
    1.1 m/s (frames 310-311), are down to 0.1-0.3 m/s at its surface in frame 313 (6.0 mm into it in that one
    frame, which is what a contact with solref 0.02 gives at that speed), stay against it to frame 317 and slip
    past. The cut was at frame 181; this is the carry, 4.4 s later. (One-off script, not in the repo.)
  - So: the 799 re-made episodes were recorded with the old bracket and have the new ones drawn afterwards
    (nothing touches the new ones in the 32 nearest, and 3 graze the old one that is no longer drawn: section
    26). The 600 new ones were recorded with the new ones, solid, and without the old one.
  - That is part `v6_new_p06` episode 4 = **episode 953 of the merged dataset** (found by its joint readings, equal
    bit for bit; 505 frames). Its pictures around frames 300-331, looked at once: the truss swings past the low
    camera at close range and leaves its view, and the claw camera sees the post beside the truss.
  - One rough carry in 1,399 episodes, and its pictures and physics agree. Left in the dataset; taking it out is
    the owner's call. Written into `sim/README.md` ("Dataset v6", state) and the rig README's camera-post section.

## 30. The owner's go of 2026-11-28: episode 953 out, the Hub, the states on Drive, the longer house, the training

The owner, 2026-11-28 ~17:30: "yea go ahead with the loger house. upload the dataset to the hub and get rid of the
local version. start training with batch 64 and learning rate 3e-5 using the a100 gpu on my google colab and then go
until 50k steps no need to do 70k steps until i ask you to. delete the 57 part folders, trial merge, review videos.
make a copy of the saved simulator states somewhere on my google drive. i want that episode out."

**Episode 953 out.** `sim/scripts/v6_drop_episode.py` (new) takes one episode out of a finalized part without
re-compressing a picture: lerobot's `dataset_tools.delete_episodes` with only its video function swapped for a copy
of the stored packets (every frame of these videos is a key frame by itself, checked on every packet). Part
`v6_new_p06`: 24 -> 23 episodes, 11,167 -> 10,662 frames. Checked: every kept frame of all three cameras decodes to
the same pixels as before (sha1 of the decoder's planes), the numbers are the same bit for bit, lerobot's reader
hands out the same first, middle and last frame of every episode, the part's gate passes (138 of 138). A new attempt
log stands beside the old one. `v6_check.py parts` passes (23 of 25 kept: x2z1 one short, the dropped scene's zone).
The parts merged again: **1,398 episodes, 664,809 frames, gate 8,388 of 8,388**, `v6_check.py merged` passes, and
`v6_check.py table` wrote `sim/seed_plan_v6/episodes.jsonl` (every episode: scene, part, zone, frames).
- ⚠️ Every episode behind 953 moved up by one. Episode numbers in sections 26-29 count the 1,399-episode merge.
- The first merge was deleted before the second (the disk held one); the parts were the source until the Hub copy
  was checked. The episode is not replaced: that is a new recording, which needs the owner's go.

**The Hub.** `harvest/scripts/hub_datasets.py upload blush_sim_teacher_v6`, private, tag v3.0, card; then every one of
the 308 local files compared with the Hub's by size and sha256: ALL VERIFIED (19:09). 51.37 GB on the Hub.
- ⚠️ This Wi-Fi's IPv6 route to huggingface.co is dead (curl -6 times out; -4 answers in 0.4 s): the first launch sat
  in SYN-SENT without a word. Unsandboxed Hub jobs now run with `RestrictAddressFamilies="AF_INET AF_UNIX AF_NETLINK"`
  (`colab_tests.sh` sets it for its puller and testers).
- ⚠️ The upload was OOM-killed at its 6 GB cap after 45 min (146 of 256 files, nothing committed): hf_xet's
  adaptive upload concurrency kept growing (5.4 GB of real memory within 90 s of a restart even with 4 workers).
  With `HF_XET_CLIENT_AC_MAX_UPLOAD_CONCURRENCY=8` and `HF_XET_MAX_CONCURRENT_FILE_INGESTION=4` (names read from the
  hf_xet 1.6.0 library's strings) it held at ~1.3-1.6 GB and ran at the uplink's 15-18 MB/s; the restart re-sent
  what the killed run had not registered. Both caps are now set inside the script.
- Then deleted (each target listed and counted first, 62 folders): the local dataset, its 32 + 25 parts, the part
  as recorded, the trial merge, the two review-video folders. 98 GB freed (29 -> 127 GB free). Kept: the attempt
  logs and the state logs (`~/.cache/blush_sim/`), the second copy of the states.
- The laptop's tests read only the dataset's `meta/`: `LeRobotDatasetMetadata` fetched it from the Hub into an
  empty home (3.1 MB: features, stats, `picture_gate.jsonl`; revision v3.0; 1,398 / 664,809), so
  `eval_truss.py` works with no local copy (its default `--start-frame live` reads no recorded video).

**The states on Drive.** One tar of the second copy (3,271 entries, 3,835,074,560 bytes, sha256
6f7608514ccabf945aeb6420c3544326308ed7dc9e02576d09117e10d9efb8e6) went to a temporary private Hub repo (Chrome's file
upload takes at most 10 MB) and `sim/colab_states_to_drive.ipynb` (new, on a CPU machine) copied it to the owner's
`MyDrive/blush_sim_states/`: the download's sha256 matched, the copy read back through the Drive mount matched, the
mount flushed (19:09). The owner granted the notebook HF_TOKEN access (asked in chat) and clicked Allow for Drive.
Then the relay repo and the laptop's tar were deleted.

**The longer house.** `pipe_rail_rig.fs` v4: inside length 1200 (was 900), so each end frame stands 375 mm from its
arm (the simulator: 370). The Onshape document got a version first ("rig v3 - house 900 (before the longer house)"),
then the new FeatureScript and "Inside length" 1200 on the feature; the cut list read back from the model equals the
one computed on paper, mark for mark. Rails 1288 mm (two per batten now), a fifth sleeper, five battens, conduit
1480 mm. `cart_camera_post.py`: the camera post now stands 7 mm inside the end frame (the simulator's: 2 mm), the
frame is in neither picture (v3: 25 % / 24 %), every clearance holds; set back to 900 it prints v3's numbers again.
Found on the way: v3's shopping list was 16 screws short for the printed wheel brackets (8 plates x 2); option A now
has a second pack. Total about EUR 127 with printed wheels (EUR 103 with the Voordeelpas, until 30-11-2026).

**The training.** `sim/colab_train_act_v6.ipynb`, run `act_teacher_v6b64` -> `krish5831/blush_sim_act_v6b64`.
- The A100 was out of capacity at first: three tries gave a T4, an L4, an L4 (each released at once, ~0.03 units in
  all); the owner chose to keep retrying; the fourth try (19:39) gave an A100-SXM4-40GB, 12 cores, 90 GB RAM,
  **8.16 compute units per hour** (88.71 units = ~10.9 h).
- Drive is now optional in the notebook (cells 5, 7, 9, 10 check for the mount), so an A100 that comes free while
  nobody can click Allow does not sit waiting at cell 5.
- Smoke (cell 6, 100 steps): loss 0.520, learning rate constant at 3e-5, **0.618 s per step on the GPU + 0.561 s
  waiting for pictures -> 50k = 16.4 h**, a checkpoint every 98 min; gate b PASS (dropout 0, no dropout layer on).
  As in v5b64, picture loading on the CPU (12 cores) sets the pace (lerobot's own log: step 1.12-1.20 s, 54-57
  samples/s). Peak GPU memory 34.9 GB of 40 (nvidia-smi; torch's own count 32.2 GB) at batch 64 with three cameras:
  more than the L4's 22.5 GB, so the L4 fallbacks could not have run this recipe.
- The run (cell 7, fresh) started 20:03, Hub-only, the machine given back by cell 10 at 50k. At 8.16 units/h the
  whole run costs ~135 units; 85.65 were left when it started = ~10.5 h, i.e. to about step 32k (~06:30 on
  2026-11-29) unless more units are bought. The last checkpoint before that is 30k (~05:50).
- ⚠️ lerobot-train fetched the whole dataset again in the smoke (310 files, 3.6 min, +48 GB of disk) although cell 4
  had just downloaded it into the same HF_LEROBOT_HOME path (`root=None`, same commit for main and v3.0); the run's
  own start then found it and fetched only meta. Not investigated: it costs ~4 min of A100 per notebook run.
- ⚠️ My slip: cell 3 was run before cell 2 (to bring the token prompt up early), so the session was restarted after
  cell 2's install; I re-ran cells 1 and 3 but not 2, and cell 6 stopped at `NameError: TRAIN` (Colab then dropped
  the queued cells). Re-running cell 2 fixed it; about 3 A100 minutes lost.
- Speed in the run itself (tqdm, 21:35): step 4,548 after 1 h 32 min = **1.22 s per step** (GPU 0.62 + pictures
  0.60) -> 50k at about 13:00 on 2026-11-29; ~128 more units needed from 21:35, 73.4 left then = out at ~06:35
  near step 31k, so the 30k checkpoint (~06:15) has only ~20 min of margin. 5k reached the Hub at ~21:45 and the
  laptop at 21:46 (32 s).
- **Resume path checked dry (21:50) against the Hub's 5k checkpoint**, with cell 7's exact resume arguments
  (`--resume=true --config_path=krish5831/blush_sim_act_v6b64 --steps=50000 --output_dir=<new dir>`) on the laptop's
  lerobot (same commit 5aa74557), through lerobot's own `parser.wrap` + `cfg.validate()` + `resume_before_prepare`;
  no model, dataset or training. It took the newest checkpoint's config from the Hub (the repo has no root
  train_config.json), downloaded `checkpoints/005000/` (weights 207 MB + optimizer state 413 MB) into the new dir
  with `last` on it, read step 5000, passed the topology check, and kept every setting of the fresh run: batch 64,
  learning rate 3e-5 (backbone too), dropout 0, weight decay 1e-4, save every 5k, steps 50k, Hub push on, private,
  same repo, seed 1000, 12 workers, torchcodec, augmentation on, `mixed_precision` "no" as a string (the CLI
  "no" -> False trap does not apply to the saved file). The device read "cpu" only because the sandbox hides the
  laptop's GPU. Not covered: the optimizer state actually loading on the GPU (resume phase 2) and a changed STEPS.
- **The tests** (laptop, `colab_tests.sh` with the v6 line above: policy only, 25 held-out scenes of
  heldout_v5.jsonl + 5 holds, both guards on, ~19 min per checkpoint). "First grip held" = the first closing of
  the jaw held the truss; "clean" = the neighbours moved 15 mm or less.

  | Step | Success | First grip held | Clean | Cut | In crate | Closest to cut point (median) | Holds left alone | Commands clipped |
  |---|---|---|---|---|---|---|---|---|
  | 5k | 9/25 | 5/25 | 7/25 | 12/25 | 9/25 | 8.7 mm | 5/5 | 8427 |
  | 10k | 8/25 | 9/25 | 6/25 | 18/25 | 8/25 | 13.6 mm | 5/5 | 7661 |
  | 15k | 12/25 | 7/25 | 9/25 | 18/25 | 12/25 | 6.0 mm | 5/5 | 6437 |
  | 20k | **14/25** | 14/25 | 9/25 | 21/25 | 15/25 | 5.9 mm | 5/5 | 7540 |
  | 25k | 9/25 | 9/25 | 6/25 | 16/25 | 10/25 | 6.7 mm | 5/5 | 6604 |
  | 30k | 5/25 | 3/25 | 4/25 | 20/25 | 6/25 | 7.3 mm | 5/5 | 8544 |

  Cut minus in-crate (trusses cut but never in the crate) per step: 3, 10, 6, 6, 6, 14. So 25k lost successes by
  cutting less (16 against 21), not by dropping more; only 30k clearly drops more after the cut (14 of its 20 cut
  trusses never reached the crate, and only 3 were cut by the first closing and still held). That is how
  act_teacher_v5b64 slid late in its run (2026-11-23, 100 held-out scenes: 44 at 45k, 32 at 70k, the loss in
  holding and carrying after the cut), but here it is one low checkpoint, not yet a trend. ⚠️ The best (20k) and
  the worst (30k) of six 25-scene tests, picked after the fact, always look further apart than chance suggests;
  v5b64's 25-scene scores swung between 8 and 14 while its 100-scene scores stayed between 32 and 44. Only the
  100-scene test of 15k-30k can say whether the policy really got worse after 20k.
  ⚠️ The start guard took all 5 holds at every step, so the policy's own behaviour in a nothing-ripe scene was not
  tested.
- **The training log** (`act_teacher_v6b64_train_log.tsv` next to these notes, copied from the Colab tab, the only
  copy left) **shows nothing special at 20k.** The loss kept falling smoothly (mean of the 10 lines up to each
  step: 5k 0.135, 10k 0.099, 15k 0.079, 20k 0.067, 25k 0.060, 30k 0.055, 33k 0.051; gradient norm 10.4 -> 4.3).
  The largest rise after 15k is one line at 20.2k, +0.004 over the 10 lines before it and back on the trend at the
  next line. The speed held at 1.17-1.25 s per step all night (per 1k steps: pictures 0.55-0.62 s, GPU 0.62 s)
  while the RAM gauge rose. So if 30k really is worse, it is not a training upset, and the training loss alone
  cannot show when to stop.
- **The run ended at 07:17 on 2026-11-29, between steps 33,000 and 33,100** (the last log line is step 33,000 at
  06:16:57 UTC; the next was due about 2 min later; Colab's status bar: 7:17 AM), with no 35k checkpoint. The units reached 0 at about 06:33; Colab then showed "free of
  charge ... runtimes will terminate soon", kept training for ~44 min, and closed the runtime with its generic
  "Runtime disconnected ... inactivity or reaching its maximum duration" dialog (not the out-of-RAM one). The
  ~3.0k steps after 30k (~1 h of A100) are lost. ⚠️ Colab's RAM gauge climbed all night (about 34 GB in the
  evening, 78.1 of 83.5 at 06:38; read off the screen, not logged); whether that is a leak in the run or the file
  cache was not found out. If it was a leak growing evenly (~4.9 GB/h), it would have hit the limit at about 07:45,
  before 35k (~07:58).
- Left behind: the Hub repo holds 5k-30k, and 30k is complete (weights, optimizer, RNG and step; listed 08:20), so
  rerunning the notebook resumes from 30k. The laptop keeps the 5k-30k weights in `outputs/train/act_teacher_v6b64/`;
  its two test units were stopped at 08:19. 30k -> 50k = 20k steps x 1.22 s = 6.8 h = ~55 units at 8.16/h; the
  start (from connecting to training took 24 min on 2026-11-28, ~3 units) and the last push bring it to ~59.
  ⚠️ 50k is the last checkpoint, so running short by even a little loses the whole 45k-50k stretch, as 30k-33k was
  lost here: have ~65 or more before starting. Whether to buy them is the owner's call; nothing was restarted.
- **The 100-scene test of 15k-30k (2026-11-29 11:51-13:19, owner: "run the 100 scene test for the checkpoints
  from 15k onwards")** settles it: **the policy got worse after 20k; 20k is the best of the four tested** (5k and 10k were not).
  Laptop, `EXTRA="--world crate23 --layout-rig base" KINDS=alone sim/scripts/test_all_checkpoints.sh
  act_teacher_v6b64 020000 025000 030000 015000` (3 workers; policy only; heldout_v5.jsonl 100 scenes + 20 holds;
  start guard + clip; the policy on the GPU, the overnight 25-scene tests had it on the CPU), ~30 s per scene,
  50 min for the first three, 42 min for 15k alone; logs `outputs/eval/act_teacher_v6b64_0X0000_20261129_1*.jsonl`.

  | Step | Success | First closing + held | Clean | Cut | In crate | Cut, never in crate | Closest (median) | Holds left alone | Commands clipped |
  |---|---|---|---|---|---|---|---|---|---|
  | 15k | 39/100 | 42 | 32 | 64 | 41 | 23 | 7.4 mm | 20/20 (all by the start guard) | 25540 |
  | 20k | **49/100** | 53 | 38 | 75 | 55 | 20 | 7.2 mm | 20/20 (all by the start guard) | 41989 |
  | 25k | 36/100 | 42 | 32 | 71 | 37 | 34 | 6.2 mm | 20/20 (all by the start guard) | 31544 |
  | 30k | 26/100 | 28 | 24 | 72 | 26 | 46 | 6.1 mm | 20/20 (all by the start guard) | 34574 |

  - After 20k the cutting holds (71-75 cut) but the truss is lost after the cut: cut and never in the crate 20 ->
    34 -> 46, first closing + held 53 -> 42 -> 28; as a share of the cut trusses, lost 36 % (15k, 23/64), 27 % (20k,
    20/75), 48 % (25k, 34/71), 64 % (30k, 46/72). The same late slide as act_teacher_v5b64 (holding and carrying
    after the cut), here from 25k on (on success alone 25k is level with 15k, 36 against 39). The loss kept falling all the while (the training-log bullet above), and
    the learning rate was constant (3e-5, ACT's preset, no decay: colab_train_act_v6.ipynb cell 3), so steps
    30k-50k would run under the same conditions that produced the slide.
  - Not a pick-after-the-fact effect: the first 25 scenes are the 25-scene test's (same seeds 9970000...); on the
    other 75, which played no part in naming 20k the best, the successes are 30, 38, 27, 22.
  - Scene by scene (`python3 sim/scripts/compare_checkpoints.py act_teacher_v6b64 015000 020000 025000 030000`;
    same 100 scenes; only A / only B; exact sign test on the scenes only one solved): 20k vs 30k
    35 / 12 (p = 0.001); 20k vs 25k 33 / 20 (p = 0.10); 25k vs 30k 24 / 14 (p = 0.14); 15k vs 20k 17 / 27
    (p = 0.17); 15k vs 30k 26 / 13 (p = 0.05). So 20k beats 30k clearly; that 20k beats 15k is likely, not shown.
  - Which scenes get solved changes a lot between checkpoints: of the 100 scenes, 23 were solved by none of the
    four, 24 by one, 35 by two, 16 by three and 2 by all four. The policy's success in a given scene is fragile.
  - The same checkpoint on the same 25 seeds, policy on the CPU (overnight) against the GPU (here), gave the same
    outcome on 20-23 of 25 (successes CPU 12/14/9/5, GPU 9/11/9/4 for 15k/20k/25k/30k). ⚠️ The 13 flips lean one
    way: 10 solved only on the CPU, 3 only on the GPU (40 against 33 in all), so this setup may score a little
    lower than the overnight one (not shown: 13 flips is few). The four-way comparison is not touched by it: all
    four ran here under the same conditions.
  - This turns round the "one low checkpoint, not yet a trend" reading above: with 100 scenes it is a trend.
  - ⚠️ Not like-for-like with act_teacher_v5b64's best (44/100 at 45k): that test ran before the guards were the
    standard (only --clip-actions changes the held-out scenes; the start guard acts on the holds only).
  - ⚠️ 20k was picked as the best of four on these same 100 scenes, so its 49 carries a little of the same
    after-the-fact lift; a fresh set (heldout_v5b.jsonl) would give an untouched number. Not run.
  - ⚠️ The start guard took all 20 holds at every step, so the policy's own behaviour in a nothing-ripe scene is
    still untested.

## 31. Day 1 of the experiment plan (2026-11-29 afternoon; owner: "start the day 1 stuff")

Plan, predictions (written before each result) and raw results: `outputs/notes/2026-11-29_day1/` (PLAN.md,
PREDICTIONS.md; git-ignored, so the results are repeated here). Papers: `reports/Harvest policy failures and
fixes.md` (four research tracks, ranked list of 16 experiments). Baseline: act_teacher_v6b64 20k, 49/100.

- **Funnel from the four 100-scene logs** (each truss counted once; "lost at the cut" = not in the jaw 0.5 s after
  the cut and never in the crate): lost at the cut 13 / 7 / 24 / 37 (15k/20k/25k/30k); cut + held but not delivered
  10 / 13 / 10 / 9; never cut 36 / 25 / 29 / 28. The slide after 20k is the truss lost at the cut. Lost cuts' stalk
  offset along the fingers at the cut (`aim_cut.off_grip_mm` z, + = deeper than the blade), median: -6.8 / -1.6 /
  -4.3 / -8.3 mm against about 0 for held cuts; more lost cuts come on a second closing (6/4/8/15 of the lost, the
  overlapping count). **Settled by traced reruns (`sim/scripts/close_timing.py`): the arm stops short, then
  closes.** At 30k (rerun 25/100, 35 lost at the cut) the stalk sat a median -8.2 mm along the fingers when the jaw
  command fell (held cuts -0.8 mm), and in 27 of 35 it had stopped moving (0.0 mm/s); only 3 were still coming in.
  At 20k the 7 lost cuts look the same (-6.2 mm, mostly levelled). My first reading ("closes too early") was wrong.
  8 mm short is the v5 jaw's edge in the catch map (depth -6: 8/9 delivered, -9: 0/9); v6 delivered 8/9 at -9. The slide sits on s0 targets (s0 success 17/27/11/8 of 41).
- **The 20 scenes 20k cut but didn't deliver, replayed with video + trace** (`sim/scripts/drop_autopsy.py`,
  videos `outputs/videos/eval_truss_v6b64_020000_dropped/`): 14 repeat, 3 succeed, 1 doesn't cut. Of the 16 that
  fail again: 7 lie across a crate wall with 1-2 fruit outside (released over the crate; 5 over the far-right wall
  of the side view), 6 fall out at the cut with the jaw still shut (the arm then carries an empty jaw to the crate
  and opens it there), 1 slips near the crate, 1 loses 3 fruit at the release, 1 opens 35 cm up.
- **The 20k policy on the v6 jaw** (K7's test; `eval_truss.py --jaw v6 --layout-jaw v5`: scenes decided with v5,
  because with v6 from the start 15 of the 100 seeds ripen another truss or other plants,
  `whatif/jaw_scene_check.py`): **2/100, cut 7.** v6's cutting point sits 21.5 mm further back along the fingers
  than v5's (`truss_ik.cut_point_in_gripper`), and the policy stops with the stalk a median 24 mm in front of it.
  Of the 20 v5 drops it cut 3 (2 fell at the cut, 1 cut at 43.5 s still held at the time-out). So this test does
  not say whether v6 holds better. Teacher-driven catch map (24-25 Nov, success out of 9): v6 more forgiving
  off-centre but patchy (table in PREDICTIONS.md section 1).
- **Blend of 15k + 20k + 25k weights** (`sim/scripts/blend_checkpoints.py`): **48/100**, level with 20k (19 vs 20
  scenes only one solved, p = 1.0). No free win; whether a falling LR / EMA stops the slide needs a training run.
  (lerobot at the pinned 5aa74557 has `--ema.enable=true`, commit 266be2bd.)
- `generate_truss.NOISE_OFF` switches the teacher's recovery noise off at the stalk, the cut, the squeeze and the
  release: the policy never saw an off-course state at the two moments that fail.
- **Rerun noise:** the same checkpoint twice on the same 100 seeds (policy on the GPU both times): 20k 49 and 52
  (13 scenes differ), 30k 26 and 25 (7 differ). The blend differs from 20k on 39 scenes: a real difference.
- **Release spot** (20k traced rerun): the jaw always opens off-centre toward +x +y (median 4 cm / 4 cm from the
  crate's centre, where the teacher's release poses are). Opened 55 mm or more off-centre along y: 7 of 18 releases
  went wrong; under 55 mm: 3 of 27 (Fisher p 0.064).

## 32. Day 2 (2026-11-29 evening; owner: "from now on even if it lands on crate wall count it as a success, as long as a part of the whole truss is within crate bounds ... then start on the free or laptop only work for day 2")

Predictions (written before each result) and raw results: `outputs/notes/2026-11-29_day2/` (PREDICTIONS.md,
jobs_day2.txt, logs; git-ignored, so the results are repeated here).

- **The success rule since 2026-11-29** (`truss_scene.in_crate_part`, `eval_truss.py`): cut + some part of the
  target (a fruit or a stalk piece) inside the crate walls at most 3 cm over the rim + no wrong cut + no fruit off.
  The old rule (every fruit inside) stays in each log as `success_all_in_crate`; `checkpoint_table.py` shows both.
  A truss still hanging in the jaw at the time-out can't pass by hanging low: of 100 traced 20k runs (Day 1) 2
  ended held, and the one over the crate had its lowest fruit at 125 mm (rim + 3 cm = 80 mm).
- **All six checkpoints again, 100 held-out scenes (heldout_v5), policy only, guards on:**

  | Step | Success, new rule | Old rule, same run | Old rule, first test (11-29 morning) | Cut |
  |---|---|---|---|---|
  | 5k | 25 | 20 | 9/25 (25 scenes) | 43 |
  | 10k | 36 | 22 | 8/25 (25 scenes) | 67 |
  | 15k | 48 | 46 | 39 | 64 |
  | 20k | 57 | 53 | 49 | 74 |
  | 25k | 40 | 38 | 36 | 75 |
  | 30k | 30 | 28 | 26 | 75 |

  20k stays the best and the slide after it stays (cut ~75 at 20k-30k, success falls). My prediction (+5 to +12
  per checkpoint) was too high: the rule added 2-5 (10k: 14, it lands many across a wall).
- **Why the rule added so little:** 62 trusses over the six runs ended partly in the crate (11 at 20k). 29 count;
  the other 33 also lost a tomato, which still fails. From the run logs' "plucked" lines (order against the cut
  line): 16 of the 33 lost a fruit of the target BEFORE the cut (torn off on the way in), 4 knocked fruit off a
  neighbouring truss, 13 lost one of the target's own fruit after the cut (carry or landing: the logs can't tell).
  So most of them are not wall landings at all: the loose fruit lies outside the crate, which is what makes the
  truss "partly in". Fully-in-crate trusses lost a fruit 14 times in 221. Not a test artifact of the longer episode
  (a partial landing runs to the 45 s time-out, a full one stops 3 s after landing): in 13 traced Day 1 releases
  over the crate (20k + 30k) the arm never touched the truss again and went home.
- **The rerun moved more than the rule did:** on identical scenes, settings and policy code path (checked: same
  targets, same cue numbers to the last digit, `git diff b54d399 d2eed1b` changes nothing on the policy-only path)
  the old-rule score rose on all four checkpoints tested twice: 15k +7, 20k +4, 25k +2, 30k +2 (22 scenes only the
  rerun solved against 7 only the first test solved). At 20k, 49 -> 57 is +4 rerun and +4 rule. Unexplained; a
  rerun can move a checkpoint by 7, so gaps under ~10 between checkpoints are not solid.
- **20k on a fresh list** (heldout_v5b, 100 scenes never used to pick a checkpoint): **58/100** new rule (old 52,
  cut 77, holds 20/20 by the start guard). Level with heldout_v5's 57: the 20k score isn't a product of picking it.
- **The teacher takes over** (hybrid diagnostics, teacher in the loop: not scores; `eval_truss.py --hybrid --trigger
  crate|cut`, new):
  - *Over the crate* (63 of 100 scenes reached it: cut truss over the crate, stalk < 30 mm from the jaw): the teacher
    lowers and releases: 53 fully inside with no fruit off, 3 partly inside (clean), 7 with a fruit off (6 of them
    its own fruit after it took over, i.e. shaken off by the teacher's lowering/release). The policy alone on the
    same 63 seeds (16:26 rerun): 51 / 4 / 6, 2 not in the crate; from the same condition in the Day 1 traced run 51
    of 66 fully in. **The landing spot costs almost nothing for either (3 vs 4 partial landings in 63), and under the
    new rule those count.** (First write-up of this bullet said "the release spot is the teacher's habit": wrong, the
    teacher's misses are mostly fruit coming off, corrected the same evening.)
  - *At the cut* (all 76 cut trusses handed over at the cut): 62/100 new rule (55 old); 6 still fall at the cut
    (not held 0.5 s, not in the crate at all) and in those 6 seeds the policy alone held none either, so the handover
    doesn't drop trusses. Policy alone 57 (74 cut). On the 69 scenes cut in both: 60 vs 55 (7 only with the teacher,
    2 only the policy, sign test p 0.18). The policy's carry + release cost at most ~5 per 100.
- **Does the policy follow the target cue?** (`sim/scripts/cue_follow.py`; first 50 scenes, cue moved 30 px right
  on the high camera = 19 mm at the cut point, median; jaw position at the close compared with the unshifted rerun):
  numbers only (observation.environment_state): the jaw closed at the identical spot in 34/50 scenes and within
  0.4 mm in the rest; success 29 vs 27. **The numbers are ignored.** The drawn box + cross moved (overlay; or both):
  cut 20-21 vs 37, success 15 / 12 vs 27; the jaw closed ~20 mm from its usual spot, mean move (+19, +4, -5) mm,
  and in 40-41 of 50 scenes it moved +x by more than 2 mm (0/50 between two unshifted runs, which closed at the
  identical spot in 45-50 of 50 scenes). Read in the plane the trusses hang in (world y fixed: every stem stands at
  one y), 30 px right means a target ~91 mm further along the row and lower (median; direction (0.85, 0, -0.53)):
  the jaw moved +14 mm along that line (median, mean +18.5), about 13-20 % of the way, mean move at cos 0.93 to it.
  **It follows the drawn box, but only a fifth of the way; the numbers not at all.** (The first write-up of this
  bullet measured against the smallest move, perpendicular to the camera ray, mostly out of the truss plane, and
  said "not followed": wrong, corrected the same evening; `cue_follow.py` prints both readings.)
- **Where 20k's failures are** (new rule; heldout_v5 / v5b): never cut 26 / 23, cut but never in the crate 7 / 12
  (5 / 9 fell at the cut), in the crate with a fruit off 10 / 7. **Never cut sits in the half of the row nearer the
  crate:** target cut point at x < 300 mm never cut 4/49 and 7/57, at x >= 300 mm 22/51 and 16/43, on both lists.
  In those scenes the jaw does close, but ~1 cm off the cut point (median 10-12 mm vs 6.7 mm in cut scenes). In the
  far-row never-cut scenes the miss is short of the target along the row and low (jaw minus cut point at the closest
  approach, median x -2.8 / -4.7 mm, z -4.3 / -6.1 mm; x < 0 in 15/22 and 11/16): the jaw doesn't travel far enough
  toward targets far along the row, which fits a policy that follows target position only part of the way (cue
  test above). Suggestive, not proven. The v6 recording already put 305 of its ~540 new episodes in the row's far
  cells (x2/x3, 34-48 cm), so "more far episodes" alone is not proven to fix it.

## 33. Dataset v7: wobble at the stalk + DAgger (2026-11-29 night; owner: "go ahead with the new recording wih the deliberate wobbles at the stalk ... part of v7", "i want about 200 dagger episodes where first the policy fails ... then the teacher steps in", "300 of the wobbly episodes, 300 dagger episodes")

Raw notes: `outputs/notes/2026-11-29_v7/` (PREDICTIONS.md, written before each result). v7 = v6's 1,398 + ~300 + ~300.

- **The teacher alone** on the same 200 held-out scenes (heldout_v5 / v5b, `--teacher-drives`): 96/100 and 92/100
  (new rule), never cut 0-1 in EITHER half of the row (20k never cuts ~40 % of far-half trusses). The far half is a
  learning problem, not missing or poor demonstrations. Its failures: 11 of 12 a fruit off.
- **When the policy looks:** every test ran `--n-action-steps 100` (one look per 3.3 s); the close falls 1.5-2 s after
  the look at frame 100 in nearly every scene, so the close is decided before the stalk. 20k at 25: 58/100 vs 57
  (41 scenes churn, no gain: far half better, near half worse). The DAgger runs use 25.
- **Both teacher recipes close lined up** (dry runs, 24 seeds): stalk within 1.5 mm of the jaw's cut point at the
  close, so v6's noisy half never recorded "close while off". The v6 teacher closes on the clock (SETTLE_S), so a
  wobble needs a line-up before the close: v7's teacher (`truss_teacher.V7_*`, `generate_truss --stalk-wobble`):
  wobble_at_stalk = a HELD offset of the executed command (60 % short 4-12 mm along the fingers, else aside 2-5 mm x
  / 4-10 mm along the stalk; hold 0.4-0.9 s, faded 0.15 s; half-strength AR noise on top; sag integrator frozen; the
  recorded label stays the cut pose) -> align_at_stalk (no noise, until the stalk is within 3 mm x / 2.5 mm z in the
  jaw, live; 2 s timeout REJECTS the episode) -> settle 0.2 s -> close. AR noise alone (first try) moved the stalk
  only 2-3 mm, short-and-still never. Fixed on the way: the offset IK wrote the planning copy (one seed planned
  another release) and steered the body origin (aside offsets 2-3x); `generate_truss.play` now rebinds the teacher's
  live MjData (new_scene builds new objects).
- **Wobble trial part p00:** 25 kept of 41 scenes in 53 min (2.1 min/episode, as v6), peak 3.9 GB, 1.1 GB;
  `v6_check.py parts` storage/gate/cue PASS (its quota check reads v6's plans: not for v7). In the stored data the arm
  sits ~|offset| off the cut pose during the hold (median ratio 1.05) while the label stays near it. Short offsets
  were kept less often (8 of 12 vs 17 of 20: shoulder stalls) -> 60 % short for the full run.
- **DAgger** (`eval_truss --hybrid --rejoin --trigger failing --pre-close-mm 6 --teacher-lineup --abandon-unkeepable
  --record`, 20k at 25): the teacher takes over when the gate fires (stuck 4 s / late / pre-close: the policy closing
  with the stalk > 6 mm short) and finishes; recorded from the hand-over on; kept only if the judge passes. Trial, 40
  fresh scenes: 10 kept (25 %), all from "stuck"; 14 scenes the policy did alone. Against the policy alone on the same
  scenes: 10 of 14 stuck takeovers never cut alone, 4 cut only after 15-30 s of hovering (normal: 6 s). Pre-close
  fired twice, neither kept (one resync went back to the standoff: now it always slides on).
- **Full run started 23:33** (commit cffb0ea): wobble p01-p11 (seed_plan_v7, 275 episodes, 11 cells level; x2z2 has no
  census seeds left) + DAgger p00-p11 (25 kept each, seeds 10310000 + 10000 N), 3 jobs at a time.
- **Recorded 2026-11-29 22:35 to 11-30 14:39: 600 new episodes.** Wobble 300 (13 parts p00-p12, 155 short / 145
  aside; per cell ~29, x2z1 25, x3z0 14, x2z2 none left in the census). DAgger 300 from 1,252 scenes (24 %; parts
  p00-p10, p12, p13: p11 was stopped at 1 episode and split in two to run 4 jobs, K7 "use like 5gb more"): taken over
  for stuck 183, harm (jammed servo / pressing) 82, pre-close 35; hand-over rejoin 211, slide on 80, resync 9. Checks:
  all 26 parts stored as v6 (h264 g1) with the picture gate passing (0 differ), the DAgger parts equal their eval logs
  (episodes, frames, cue numbers), and a test merge of the 600 (292,286 frames) passed the gate (3,600 frames). 22.5 GB.
- **Storage moved to Drive (K7 2026-11-30):** the 17 Hub repos (~90 GB) copied to MyDrive/hf_backup_2026-11-30 by
  `sim/colab_hub_to_drive.ipynb` (run through Chrome), every file checked read back from Drive (ALL 17 REPOS PASS),
  then deleted from the Hub. v7 is built on Colab from the Drive copy of v6 + the 600 new episodes (tars + MANIFEST).
- ⚠️ **Drive paths changed 2026-12-03** (K7: "put the files in actual proper folders"): in
  `MyDrive/01 Robotics data (Vinea)/`, `hf_backup_2026-11-30/datasets` is now `Datasets`, the models, Colab
  checkpoints and laptop run tars are in `Policies/<run>/`, `blush_sim_states` is `Sim states`, and
  `My Drive/v7_new_episodes_2026-11-30` is `Datasets/blush_sim_teacher_v7_new_episodes (640x480 tars)`. The
  table is in `harvest/datasets.md`; the old path of every item is in `README.txt` on Drive. Moves only
  (`sim/colab_drive_reorg.ipynb`): 2,701 files checked by Drive id and size, none copied, unpacked or deleted.

## 34. Dataset v7 at 320x240 on the laptop, then every policy on one test (2026-11-30 to 12-01; owner: "we will try training on downsampled video and if it doesn't work then we will switch back to full size videos", "no no downsample v7 video", "I want all Evals over every policy that we still have from v1")

Raw notes: `outputs/notes/2026-11-30_downsample/` (PREDICTIONS.md), `outputs/notes/2026-12-01_all_evals/` (RESULTS.md,
run_all_evals.sh, logs).

- **Why 320x240:** at 640x480 the laptop's GPU (RTX 1000 Ada, 6 GB) fits a batch of 8; at 320x240 a step is 3.6x
  faster at equal batch and 32 fits. 20k (trained at 640) given 320-quality pictures (`eval_truss --img-scale 0.5`)
  fell 57 -> 38/100 (never cut 26 -> 46): it uses fine detail when aiming, so only a policy TRAINED at 320 could answer.
- **Data:** v6 came back from Drive as 57 tar pieces (`sim/colab_v6_pieces.ipynb`, each file checked against the
  Hub's record), shrunk by `sim/scripts/downsample_dataset.py` and merged with the shrunk 600 new episodes
  (`merge_parts.py`): `blush_sim_teacher_v7_s5`, 1,998 episodes / 957,095 frames, picture gate PASS (11,988 frames),
  29 GB on the laptop.
- **Training:** `sim/scripts/train_laptop.sh act_teacher_v7s5b64 krish5831/blush_sim_teacher_v7_s5 20000 0.5 10000`,
  the v6b64 recipe (64 per update as 2 x 32 accumulated, learning rate 3e-5 constant, full precision), 0.50 s per loop
  step. ⚠️ The memory cap killed it at loop step 28,456 (lerobot's video decoder cache: now set in train_laptop.sh);
  resumed from loop 020000 with the same data order, and the resumed loss matched the first run's.
- **Result (heldout_v5, 100 scenes, policy only, `--img-scale 0.5`): 10k 52, 15k 22, 20k 62/100, the best policy so
  far** (v6b64 at 640: 36, 48, 57). Against v6b64 20k scene by scene: both 39, only v7 23, only v6b64 18, neither 20;
  exact sign test p = 0.53, so 320x240 loses nothing but is not proven better. v7 20k cuts more (83 vs 74, never cut
  17 vs 26) and more cleanly (52 vs 45); closest median 9.1 vs 7.2 mm. The 15k dip is a checkpoint-to-checkpoint swing
  at a constant learning rate, not the resume.
- **Every policy we still have, on today's test** (owner 12-01, "Every checkpoint, 25 scenes", then the best of each on
  all 100; 81 tests, every hold scene left alone by the start guard). Best checkpoint of each, 100 scenes:

  | Policy (checkpoint) | Success | Old rule | First closing + held | Clean | Cut | Never cut | In crate | Closest |
  |---|---|---|---|---|---|---|---|---|
  | onelayout_v1 (40k) | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 229.3 mm |
  | v3 (45k) | 28 | 27 | 10 | 23 | 57 | 43 | 29 | 13.6 mm |
  | v5 (70k) | 18 | 13 | 17 | 15 | 41 | 59 | 15 | 13.3 mm |
  | v5_mj4 (100k) | 21 | 14 | 19 | 17 | 48 | 52 | 21 | 12.4 mm |
  | v5b64 (45k) | 47 | 41 | 45 | 37 | 73 | 27 | 45 | 7.2 mm |
  | v6b64_blend (15k+20k+25k) | 53 | 48 | 51 | 44 | 80 | 20 | 49 | 5.6 mm |
  | v6b64 (20k) | 57 | 53 | 53 | 45 | 74 | 26 | 56 | 7.2 mm |
  | **v7 320x240 (20k)** | **62** | **51** | **57** | **52** | **83** | **17** | **53** | **9.1 mm** |

  25-scene curves (successes of 25): v3 peaks 9 at 45k and ends 3 at 100k; v5 peaks 7 at 70k; v5b64 18 at 45k, 8 at
  70k; v6b64 16 at 20k, 4 at 30k; v7 5k 13, 10k 15, 15k 8, 20k 23. Full curves in RESULTS.md.
- **Read:** the recipe was the biggest step (v5 -> v5b64, same data, batch 8 -> 64: 18 -> 47); data since then added
  +10 (v6b64) and +5 (v7). Every long run peaks mid-way and slides (v3 and v5b64 at 45k, v6b64 at 20k). v3 beats v5
  (28 vs 18), not explained. onelayout_v1 never cuts.

## 35. Where v7 fails, 100 new scenes, and the v8 plan (2026-12-01 night; owner: "run analysis on all the test episodes on the v7 20k checkpoints and try to understand where it fails, what are usually common causes of failure and how to fix it so we can make an even better v8 to reach 70% success rate and also test on 100 new episodes")

Report: `reports/Where v7 fails and the v8 plan.md`. Raw notes: `outputs/notes/2026-12-01_v7_failures/`. New tools:
`sim/scripts/fail_buckets.py`, `last_look.py`, `sightlines.py`. New test list: `sim/heldout_v7.jsonl`.

- **The failures are the close.**
  - heldout_v5, act_teacher_v7s5b64 20k, 62/100: never cut 17 (the jaw closed about 1 cm beside the stalk, all
    17), lost at the cut 12 (stalk a median 5.9 mm short of the blade, the arm stopped: 12 of 12 traced),
    spoiled 5, lost later 4.
  - After a clean cut the carry and release are fine (drop autopsy: 57 let go over the crate, 3 beside it).
  - A traced rerun gave 60, with the same answer in 94 of 100 scenes.
  - 10k and 20k: both solve 38 scenes, only 20k 24, only 10k 14.
- **The close is decided 0.9 to 2.2 s ahead (median 1.35 s)**, by the plan made at frame 100, when the jaw is still
  2-4 cm away. Success by that distance: under 20 mm 73 %, 20-30 mm 67 %, 30-45 mm 55 %, over 45 mm 29 %.
- **The half by the crate (x >= 300 mm).** Success 21/49 against 41/51 in the near half.
  - The stalk's spread in the jaw at the close is 5.0/7.0 mm (x/z, robust), against 3.0/3.9.
  - Closes more than 1 cm off: 14 against 2.
  - Both fixed lenses stand at x = 20 mm: 0.44 m from these targets against 0.29 m, and their lines of sight cross
    at 49° against 77°.
  - The aim has no bias (jaw position at the close against the cut point: slope 0.99 / 1.00).
  - The arm hides the cut point at the last plan in only 6 of 49 scenes (4 of 29 failures); rays were cast with the
    traced arm pose.
  - v6b64 at 640 misses there just as often, so more pixels alone do not fix it.
- **Planning more often fails in its own way.**
  - Every 25 frames: 50/100. The shallow cuts nearly vanish (12 -> 3), but 21 scenes never close. Each plan again
    puts the close about 1.4 s ahead; in 9975041 the jaw command falls to 24-25 at the end of each plan and jumps
    back to 27 at the next, for 40 s, 7-9 mm from the cut point.
  - ACT's averaging (0.01, older plans weigh more): 63/100, no gain (11 vs 10 scenes only one of the two solves).
  - Consistent with a close timed by the plan's clock rather than by the sight of the stalk in the jaw (the v6
    teacher closes on a clock). v6b64 at 25 never closes in 12 scenes (near half 5), v7 in 21 (16).
- **100 new scenes** (`heldout_v7.jsonl`: seeds 9990000-9990061 / 9995000-9995063, teacher dry run, 100 of 126,
  `--world crate23 --rig trio --layout-rig base`): v7 20k scores **60/100**.
  - Per half: near 44/59, by the crate 16/41. Weighted to heldout_v5's 51/49 mix of halves: 57.
  - The failures are the same: never cut 20, lost at the cut 11, spoiled 8, lost later 1.
  - Both lists together: 122/200.
  - v6b64 20k on the new scenes: 59/100 (near half 38/59, by the crate 21/41). Over both lists v7 122 against
    v6b64 116 (only v7 43, only v6b64 37, p 0.58): v7 is NOT measurably better. It traded never cut (29 -> 20)
    for lost at the cut (5 -> 11).
- **What v7's DAgger round taught** (the 300 recorded rescues' `handoff_leg`, logs/dagger/p*):
  - Only 80 slide straight in.
  - 211 first move the jaw away: 100 "escape" from a median 16 mm, 111 back to the standoff from a median 36 mm.
    151 of these began within 40 mm of the stalk.
  - The jaw open just short of the stalk is labelled "back off" about 2.5x as often as "go in". That fits v7
    hesitating more than v6b64 at 25 (never closed 21 vs 12; near half 16 vs 5), and may be why the 600 extra
    episodes moved the total by about 0. Likely, not proven.
- **v8 plan (recording and training need the owner's go):**
  0. Added 2026-12-02. Owner: "also try playing around with things like chunk size, refiner, blend and inference
     delay to see how it affects the policy. add this to the v8 plan". The same v7 20k run differently, no training.
     Screen on heldout_v5, confirm the best on heldout_v7. The settings:
     - chunk size: n_action_steps 75 and 50;
     - a refiner near the close, which re-plans the arm joints every 10 frames and keeps the close time (new
       `--refine-aim`);
     - checkpoint blends 15k+20k and 10k+15k+20k, plus ACT averaging at 0.1;
     - inference delay of 0 / 3 / 10 frames at 90 actions per plan (new `--inference-delay`).

     Details are in the report, item 0. Not run yet.
  1. Retrain on v7 minus the 211 back-off rescues (1,787 episodes, laptop about 6 h, no recording) and test at 100
     and 25 on both lists. This is the cheapest decisive check of the reading above.
  2. A DAgger round whose rescues slide in, line up and close from within about 4 cm (never back off unless the way
     in is blocked), with a new "waited near the stalk" trigger, recorded at 25.
  3. A cool-down with EMA (laptop, about 1.5 h).
  4. A lens nearer the crate end: a paper check with `whatif/camera_score.py` first. The camera reading fits but is
     untested.

  Gains are unknown. 70 % is measured on both lists: 140/200, scene by scene against v7 20k's 122.

## 36. v8 step 0: the same v7 20k policy played differently (2026-12-02; owner: "try playing around with things like chunk size, refiner, blend and inference delay to see how it affects the policy")

Raw notes: `outputs/notes/2026-12-02_v8_step0/` (README with every row, make_jobs.py, compare.py). Report: "Where v7 fails
and the v8 plan", item 0. No training, policy-only tests, the baselines' flags, 100 scenes per setting.

- **New code (dev 83e9bfa):** `sim/plan_exec.py` plays ACT's chunks for `eval_truss.py --inference-delay D` (the next
  plan is asked for D actions early and starts at its own D-th action; the arm holds still for the first D frames)
  and `--refine-aim K --refine-mode keep|no-later` (once a plan holds the close, plan again every K frames, only the
  arm follows the new plans). `sim/scripts/check_plan_exec.py`: delay 0 = lerobot's ACT select_action exactly.
  ⚠️ Replays are not bit-exact even with unchanged code: two runs of the same scene first differ at a plan (frame 200
  or 303, by 0.01 in a command).
- **Results, heldout_v5 against v7 20k's 62** (both / only it / only v7 / neither, sign test): 75 per plan 61
  (47/14/15/24, p 1.00); 50 per plan 61 (46/15/16/23; lost at the cut 12 -> 7, closed beside the stalk 17 -> 22);
  refiner keep 63 (48/15/14/23), no-later 64 (47/17/15/21, p 0.86); blend 15k+20k 49 (41/8/21/30, p 0.02);
  blend 10k+15k+20k 57 (48/9/14/29); 90 per plan with no delay 58; delay 3 frames 58 (against no delay 56/2/2/40),
  delay 10 frames 57 (53/4/5/38; fruit off 12 against 5).
- **Round 2, heldout_v7 against v7 20k's 60:** refiner no-later 51 (39/12/21/28, p 0.16; near half 33/59 against 44).
  Both lists: near half 8 against 25 scenes (p 0.005), half by the crate 21 against 11 (p 0.11), all 115 against
  122/200. The split was written down before round 2 (README 12:00).
- **Read:** nothing gains on both lists. Fewer actions per plan trade one failure at the close for the other. The
  refiner helps by the crate and hurts near: "refine only by the crate" needs a fresh list (both lists found it).
  Blends of a constant-rate run lose. 100 ms of delay is free; 333 ms knocks more fruit off.
- **Blend tool fix (dev 83e9bfa):** 020000 of v7s5b64 (saved before the 12-01 resume) stores 56 count entries as shape
  (1,), 030000/040000 as (); `blend_checkpoints.py` now compares the values.
- ACT averaging at 0.1 not run yet (moved beside the step 1 training); no combination tested (nothing helped).

## 37. v8 steps 1, 3 and 4, and the DAgger round (2026-12-02 to 12-03; owner: "retrain the v8 step 1. record the dagger round. do cool down with weight averaging. start v8 step 4 after step 0 is done.")

Report: "Where v7 fails and the v8 plan", items 1-4. Raw notes: `outputs/notes/2026-12-02_v8_step1/`, `_v8_step3/`,
`_v8_step4/`, `_v8_dagger/`. Policy-only tests with the baselines' flags unless a line says otherwise; pairs are scene
by scene against v7 20k (both / only it / only v7 / neither, exact sign test).

- **Step 1, v7 without the 211 back-off rescues** (`act_teacher_v7nobackoff_s5b64`: 1,787 episodes, v7s5b64's recipe,
  20k updates; `sim/v7_backoff_rescues.json`). Watcher on heldout_v5: 10k 49, 15k 42, 20k 61.
  - 100 actions per plan: heldout_v5 61 against 62 (43/18/19/20, p 1.00), heldout_v7 55 against 60 (41/14/19/26,
    p 0.49), both 116 against 122 of 200 (84/32/38/46, p 0.55). Closed beside the stalk 59 against 37, lost at the
    cut 9 against 23.
  - 25 per plan: heldout_v5 57 against 50 (p 0.35), heldout_v7 56 against 44 (p 0.09), both 113 against 94
    (62/51/32/55, p 0.05). Never closed 6 against 45 of 200. The gain is in the near half (77/110 against 55).
  - Read: the 211 rescues caused the hesitation and v7's loss at 25 per plan. Without them the policy scores the
    same at 25 and at 100 (113, 116). Nothing beats v7 at 100 per plan (122).
- **Training memory (dev 16816e7).** lerobot keeps one open video decoder per file per data worker; a cache smaller
  than the dataset's file count grew about 0.33 MB per loop step until the 12 GB cap. `train_laptop.sh` and
  `cooldown_laptop.sh` now size it to the files + 4 (200 per worker for v7_s5). The cool-down ran 1 h 25 min at
  6.86-6.91 GB.
- **Step 3, cool-down with weight averaging** (`sim/scripts/cooldown_laptop.sh`; `act_teacher_v7s5b64_cool`: v7 20k
  + 5k updates, rate 3e-5 to 0 on a cosine, lerobot's EMA). ⚠️ lerobot's scheduler steps once per loop step, not per
  update: the decay length is the loop steps. One candidate fixed before the run, the final averaged weights:
  heldout_v5 55 against 62 (38/17/24/21, p 0.35), heldout_v7 61 against 60 (46/15/14/25, p 1.00), both 116 against
  122 (84/32/38/46, p 0.55). No gain shown.
- **Step 4, a third lens, on paper only** (`whatif/camera_score.py`, nothing rendered or trained). Best spot
  g_0.32_-0.05_0.42 (5 cm behind rail R0 beside the arm, 42 cm up): a 3D fix at the start for 98 % of targets by the
  crate (72 % today), 3D error 4.8 mm (6.5); it does not see the cut better (stalk + blade in view at the cut 89 %,
  as today). Plants within 4 cm of it in 4 of 120 episodes (today's upright 3). The gain is unknown; a re-render
  and retrain is the owner's call.
- **Step 2, the DAgger trial** (dev 639cb16: `--wait-mm 30 --wait-s 2 --slide-unless-blocked`; v7 20k at 25 per
  plan; a recording run with the teacher standing by, not a policy test). 104 seeds drawn, 24 without a teacher
  plan, 80 played: the policy finished 20 alone, 12 had no rescue (9 of them: a neighbour had already swung), 48 takeovers
  (waited near the stalk 36, stuck 10, harm 2), 25 kept (all slide-ins), 7 frozen until the scene's 45 s.
- **⚠️ What a slide-in rescue does (replays with a per-frame trace; `pullback.py`, `at_handover.py`).** The teacher
  starts its slide on the nearest point of its own path, not at the arm. Its first command is a median 5.5 norm
  units from the arm (most 40.3) and the jaw moves a median 19 mm in one frame. In 10 of the 24 replayed kept
  rescues that cut, the jaw-to-stalk distance first GROWS by 10 mm or more (4 by 20 mm or more, most 51 mm; the stalk
  itself still in 9 of 10), furthest apart 0.07 s after the hand-over. ⚠️ A first check (`retreat.py`) measured
  along the jaw-to-stalk line, which is sideways when the stalk stands beside the jaw, and found "no retreat": wrong.
  In the recordings (`first_frame_jump.py`): first action against the state, median 7.4 for the trial's 25, 7.8
  for v7's 80 slide-ins, 1.2 for v7's 211 back-offs, 1.6 for every other v7 episode.
- **The frozen rescues.** 7 of the 9 old takeovers that start nearest the path's END froze, 1 of the other 29 (38
  replays). With the sag integrator logged (`sag_check.py`, 5 of 7 froze again): in 4 it had taken the hand-over
  offset for sag and holds 0.5-1.1 norm units against a look-ahead of 0.64-0.90 per frame, command = arm; its clamp
  (6) is not needed for this. The fifth is an arm held by a contact.
- **`--join-from-here leg | straight`** (`sim/eval_truss.py`, dev e2e76c7; default off; replays only, NOTHING
  recorded with it). Leg = the slide leg re-cut to begin at the arm's pose (`Leg.trim_to`); straight = the arm, then
  the leg's last way-point only. The same 38 scenes (13 failed + 25 kept of the trial; picked by outcome), old /
  leg / straight (`three_ways.py`): never reach the close 8 / 1 / 0; cut 30 / 37 / 38; in the crate 27 / 36 / 36;
  first command 5.5 / 0.1 / 0.1 norm units (most 40.3 / 0.7 / 0.7); largest one-frame jaw move 19 / 2 / 1 mm;
  jaw-to-stalk distance grows 10 mm or more before the close in 20 / 12 / 4, of which with the stalk itself moved
  under 3 mm (the jaw drew back) 18 / 10 / 0; the same measure over the policy's own last 0.8 s 1 / 0 / 1; jaw
  travelled 55 / 34 / 19 mm for a net 18; any arm contact with the target before the close 37 / 26 / 12; stalk
  moved 5 mm or more 12 / 3 / 5 (never over 9). So both remove the jump and the freezes; only straight removes the
  draw-back, and it cut all 38: the pull-back was not needed to CUT there (kept or not: below). In about 11 of the 38 the two re-cut legs are
  the same line (the arm already past the leg's last inner way-point).
  ⚠️ Not cured: an arm held by contacts at the hand-over winds the sag integrator up to its clamp and the leg runs
  backwards: 1 of 38 in each mode (leg 10600059 froze; straight 10600047 closed 8 mm short of the blade line, cut,
  truss lost).
  ⚠️ `arm_contacts` in the trace = the arm's contacts with the TARGET truss only (`rescue.truss_where`).
  **The way-in check on the round's 4 blocked scenes** (`join_from_here/blocked4/`): old blocked 4 of 4 again (the
  round's answers), leg 2 of 4, straight 2 of 3 (one run reached another moment); where a changed check said
  "free" the teacher went in and the truss ended in the crate, neighbours moved 0.1-6.3 mm in all. n = 4.
  **Kept or not: `--dry-keep`** (dev 85b6441: `generate_truss.judge`'s verdict on a replay run on to the teacher's
  end, nothing stored; 3 of 3 smoke scenes as the trial recorded them) on ALL 80 scenes the trial played, three
  ways, 2026-12-03 08:26-09:29 (`outputs/notes/2026-12-02_v8_dagger/keep_check/`, reader `keep_check.py`, output
  `keep_check/result.txt`). Recorded trial / old replayed / leg / straight:
  kept or would be kept **25 / 21 / 35 / 35** of 80 (31 / 26 / 44 / 44 %; Wilson 95 % 22-42, 18-37, 33-55, 33-55);
  takeovers 48 / 47 / 45 / 47; frozen to 45 s 7 / 9 / 2 / 3; dropped before a takeover 12 / 13 / 14 / 10 (none
  "blocked"); policy alone 20 / 20 / 21 / 23. Not kept after a takeover: never cut 7 / 9 / 2 / 3 (= the frozen), a
  servo at its force limit 4 / 4 / 1 / 2, never lined up 2 / 3 / 0 / 1, a neighbour over 15 mm 5 / 5 / 2 / 1, a
  fruit off 4 / 4 / 4 / 3, truss not all in the crate 1 / 1 / 1 / 2. Every kept rescue is a slide-in.
  - ⚠️ **In-sample.** 38 of the 80 are the scenes both modes were written and first replayed on (`three_ways.py`).
    Kept inside those 38 / in the other 42: recorded 25 / 0, old 21 / 0, leg 33 / 2, straight 33 / 2; of the extra
    rescues over old, 14 of 16 (leg) and 15 of 17 (straight) are inside. The other 42 hold 10 takeovers (none an old
    freeze); all 5 freezes of the changed modes are there.
  - **Fresh scenes (done 10:24, `keep_check_p00/result.txt`):** the round's part 00, 74 played seeds no takeover was
    built or picked on, the same three ways. Recorded / old replay / leg / straight: kept or would be kept
    **25 / 21 / 30 / 32** of 74 (34 / 28 / 41 / 43 %; Wilson 24-45, 19-40, 30-52, 33-55); takeovers 42 / 41 / 40 /
    43; frozen 7 / 8 / 2 / 2; dropped 12 / 12 / 15 / 13; alone 20 / 21 / 19 / 18. Paired (only the first / only the
    second): old vs leg 0 / 9 (p 0.0039), old vs straight 0 / 11 (p 0.0010), recorded vs leg 3 / 8 (p 0.23),
    recorded vs straight 2 / 9 (p 0.065), leg vs straight 0 / 2; same trigger within 0.1 s: old vs leg 0 / 7 of 34,
    old vs straight 0 / 8 of 36. Noise floor here: recorded vs old replay 5 / 1 (6 flips of 74). Kept slide-ins
    (old 18 / leg 27 / straight 29): first command 3.9 / 0.1 / 0.1, one-frame jaw move 13.2 / 2.4 / 2.2 mm, jaw
    drawn 10 mm+ from a still stalk 7 / 4 / 0, arm touches the target before the close 16 / 18 / 7. Kept rescues
    that are back-off rejoins: 3 in each column (K7 dropped those 2026-12-03). So the in-sample gain holds out of
    sample at about the same size. Both changed modes froze on the same 2 seeds (10610035, 10610071).
  - **What the freezes are (`sag_along.py`, from the traces, 2026-12-03):** the path's direction rebuilt from
    cmd - sag_I, then the sag correction's part along the path, in look-aheads. Of the 9 freezes in the 165
    leg/straight slide-in takeovers (80 trial scenes + 74 fresh), 3 are a walk back: with the arm held just past the
    leg's end the nearest path point is clipped to the end, ref - q gets a part along the path, the correction's
    along part falls below -1 look-ahead (-1.2 to -1.7) and cancels the look-ahead, leg_s runs from 1 back to 0 and
    stays (10600004 leg and straight, 10600021 straight; none on the fresh scenes). The other 6 are an arm that
    does not move at all (10600018, 10600089, 10610035 and 10610071 in both modes; in 5 of the 6 an arm part other
    than the pads touches the truss at the hand-over), with a FORWARD build-up of 2 to 7 look-aheads that gets
    nowhere. In the 126 takeovers that would be kept the along part never goes below -0.13 look-aheads. The old
    takeover shows the backward build-up in most of its freezes (below -1 in 8 of 46 and 6 of 38 slide-ins).
    Fix in the code, off by default: `--cross-sag` (`TrussTeacher.sag_cross_only`): only the error sideways to the
    path is counted. With it off, a plain teacher episode (4 scenes, 1,897 frames, every leg) gives the same trace
    bytes as before the edit (`outputs/notes/2026-12-03_teacher_fix/plain`).
    **Replays with the switch ON (2026-12-03 11:52-13:02, straight; README in that folder):** the two walk-back
    scenes, three runs each way: without it walked back and froze in 5 of 6 runs, with it in 0 of 6 (all 6 cut; 2
    would be kept, the rest fail later: a neighbour over 15 mm twice, a fruit off, the crate). 10600059 (backward
    build-up -1.3, slide ended by a stall, a servo at its force limit): kept in 2 of 2 with it, 0 of 2 without. The
    two blocked scenes freeze in 3 of 3 either way. The 74 fresh scenes with it against without: would be kept 31
    against 32 (scene by scene 31 both, 1 only without: a scene the policy sometimes finishes alone); the 31
    slide-in takeovers that began at the same moment in both: kept 24 and 24, reached the close 29 and 29, time
    to the close 0.63 s in both (median), identical to the frame in 21. ⚠️ The cured takeovers start with the
    pads on the truss and are not clean: the sideways correction still winds up (peaks 2.9 to 5.2 norm units; 0.04
    in a plain slide-in) and the jaw jerks 12 to 17 mm in one frame when the contacts let go. ⚠️ With the
    correction at its per-joint clamp (a blocked arm) a part along the path can still appear (-0.75 look-aheads
    once): a clamped vector is no longer sideways. The switch stays off by default; the second take was recorded
    without it.
  - **Decision 2026-12-03 (K7 left it to the fresh-scene table):** the round is recorded again with
    `--join-from-here straight`, same policy, roll-out and seeds per part, 28 kept per part, as
    `krish5831/blush_sim_teacher_v8_straight_pNN` (`outputs/notes/2026-12-03_v8_dagger_straight`). `--cross-sag`
    is not on in it.
  - **Planning every 50 frames (K7 2026-12-03: "test it out first"; `outputs/notes/2026-12-03_v8_plan50`, rule
    written before the test: a gain only if more on BOTH lists).** Step 1's policy (no 211 back-offs, 20k), 50 per
    plan against itself at 100: heldout_v5 58 against 61 (both 49, only 50 9, only 100 12, neither 30; p 0.66),
    heldout_v7 64 against 55 (46 / 18 / 9 / 27; p 0.12), 200 scenes 122 against 116 (95 / 27 / 21 / 57; p 0.47).
    Not a gain on both lists: v8 plans every 100, as v7. The same policy at 25 / 50 / 100 per plan: 113 / 122 / 116
    of 200; v7 20k: 94 at 25, 122 at 100, 61 against 62 at 50 on heldout_v5 alone (step 0).
  - **The second take's first part (2026-12-03 11:34):** p00 with `--join-from-here straight` kept 28 of 59 played
    scenes (first take: 25 of 74); 34 takeovers, 33 then succeeded; 3 of the 28 are back-off rejoins (left out).
    Stored and read back: 168 frames, 0 differ, at 640x480 and 320x240.
  - **The second take, whole (2026-12-03 10:35-16:46; `outputs/notes/2026-12-03_v8_dagger_straight`):** 12 parts x
    28 kept = 336 rescues, 128,807 frames, from 778 played scenes (per part 49 to 87) and 446 takeovers (first
    take: 300 from 874 scenes and 512 takeovers). `v6_check.py parts`: all 24
    sets (640x480 and 320x240) gate PASS, 0 differ. By kind: 313 slide-ins, 22 back-off rejoins (20 to_standoff, 2
    escape), 1 `resync(rejoin failed)`. From the parquet (`first_command.py`; frame 0 = the policy's state against
    the teacher's first command, largest arm joint, norm units): slide-ins' first command median 0.62, 90th 0.8,
    max 1.2, none at 2 or more (first take's 277: median 6.54, 90th 13.7, max 25.2, 99 % at 2 or more); largest
    one-frame arm move in the first second median 0.71 (first take 4.72). The resync episode: 17.0.
  - **v8's training set (2026-12-03 17:04, `merge_v8.py`):** `krish5831/blush_sim_teacher_v8_s5` = v7_s5 (1,998
    episodes, first) + the 12 shrunk parts: 2,334 episodes, 1,085,902 frames, 222 video files, 33 GB; the picture
    gate on the merged videos: 14,004 frames, 0 differ; every episode length equals v7_s5's and the parts' logs.
    Left out by `--dataset.exclude_episodes` (`exclude_v8.json`, 234): v7's 211 back-offs + the 23 non-slide-ins.
    Training `act_teacher_v8s5b64` started 17:04 with train_laptop.sh's recipe; its log: dataset.num_episodes=2100,
    dataset.num_frames=986609 (= the file's counts); decoder cache 226 per worker (not capped).
  - **v8's result (2026-12-03 23:38; `outputs/notes/2026-12-03_v8_train/readout_040000.txt`, rule written before
    the run in `../2026-12-03_v8_dagger_straight/TRAINING_READOUT.md`): 99 of 200, v7 20k 122, step 1 116. Not
    better than v7.** Training 17:04-22:57 (5 h 53 min, 40,000 loop steps = 20k updates, 1.89 steps/s, loss 0.174
    at 4k, 0.095 at 27k, 0.080 at the end; own memory at most 8.69 GB of the 12 GB cap, no alarm). 20k checkpoint
    (040000), policy only, 100 per plan, `--img-scale 0.5`, both guards; the three policies on the same 200 scenes
    (scene, cut point and fruit count equal for all 200):
    - heldout_v5 52 (v7 62, step 1 61); heldout_v7 47 (60, 55); both 99 (122, 116).
    - Against v7, 200: both 75, only v8 24, only v7 47, neither 54, exact sign test p 0.01 (heldout_v5 13 / 23,
      p 0.13; heldout_v7 11 / 24, p 0.04). Against step 1, 200: both 69, only v8 30, only step 1 47, neither 54,
      p 0.07 (18 / 27, p 0.23; 12 / 20, p 0.22).
    - Watcher's table on heldout_v5 (10k / 15k / 20k updates): 47 / 26 / 52 (v7 52 / 22 / 62; step 1 49 / 42 /
      61). Old rule (every fruit inside): 38 / 20 / 45. Cut: 61 / 60 / 70. Closest to the cut point, median:
      9.8 / 7.2 / 8.8 mm. Commands clipped: 10,917 / 12,709 / 30,712.
    - Buckets, 200 (v8 / v7 / step 1): ok 99 / 122 / 116; never cut, closed beside the stalk 61 / 37 / 59; never
      closed 0 / 0 / 1; lost at the cut 27 / 23 / 9; lost later 3 / 5 / 4; spoiled 10 / 13 / 11.
    - By half of the row (cut point x < 300 mm = near, 110 scenes; else by the crate, 90): ok near 80 / 85 / 82,
      by the crate 19 / 37 / 34. v8 by the crate: closed beside the stalk 42, lost at the cut 25 (near half 19
      and 2); step 1: 39 and 9 (near 20 and 0); v7: 27 and 16 (near 10 and 7).
    - Closed beside the stalk, `aim_close.off_grip_mm` z (short z < -6 / within 6 mm / past z > 6): v8 20 / 24 /
      17 of 61; step 1 28 / 13 / 18 of 59; v7 2 / 13 / 22 of 37. Lost at the cut, the same split: v8 10 / 16 / 1
      of 27; step 1 8 / 1 / 0 of 9; v7 9 / 13 / 1 of 23.
    - ⚠️ One training run per policy: the spread between two runs of one recipe is not measured, so 99 against
      116 (p 0.07) is not shown to be the rescues' doing. Untested too: the merged set's normaliser statistics,
      and that the rescues were rolled out with v7 planning every 25 frames while v8 is tested at 100.
  - **v8 at 25 per plan (2026-12-03 23:43 to 12-04 00:21; `outputs/notes/2026-12-03_v8_train/readout_n25.txt`,
    queue `jobs_n25.txt`; run AFTER the result above, outside its verdict): 61 of 200; v7 at 25: 94; step 1 at
    25: 113.** The same 200 scenes, step 1's command apart from the checkpoint (`--n-action-steps 25`).
    - heldout_v5 31 (v7 50, step 1 57); heldout_v7 30 (44, 56). By half: near 41 of 110 (55, 77), by the crate
      20 of 90 (39, 36).
    - Against v7 at 25, 200: both 43, only v8 18, only v7 51, neither 88, p 8.8e-05 (heldout_v5 8 / 27, p 0.002;
      heldout_v7 10 / 24, p 0.02). Against step 1 at 25: both 41, only v8 20, only step 1 72, neither 67,
      p 4.6e-08 (9 / 35 and 11 / 37). Against v8 at 100: both 41, only at 25 20, only at 100 58, neither 81,
      p 2e-05.
    - Buckets, 200 (v8 / v7 / step 1): ok 61 / 94 / 113; never closed 3 / 45 / 6; closed beside the stalk 94 /
      35 / 51 (near half 60 / 10 / 17, by the crate 34 / 25 / 34); lost at the cut 18 / 7 / 12; lost later 8 / 5 /
      3; spoiled 16 / 14 / 15.
    - Closed beside the stalk, z (short z < -6 / within 6 mm / past z > 6): v8 4 / 15 / 75 of 94; step 1 13 /
      13 / 25 of 51; v7 2 / 5 / 28 of 35. v8's median |x| (off the closing line) 11.0 mm (step 1 9.0, v7 3.6),
      median close time 6.5 s (6.1, 7.4).
    - Read: the plan interval is not what held v8 back. At 25 it does not hesitate but closes with the jaw past
      the stalk. Cause not looked into.
  - **Noise floor** (the same takeover twice: recorded trial against the old replay): 20 kept in both, 5 only
    recorded, 1 only replayed = 6 flips of 80 (sign test p 0.22); with the same trigger within 0.1 s in both runs
    (40 scenes) still 4 flips.
  - **Paired** (only the first / only the second; exact sign test): old vs leg 2 / 16 (p 0.0013), old vs straight
    3 / 17 (p 0.0026), recorded vs leg 2 / 12 (p 0.013), recorded vs straight 3 / 13 (p 0.021), leg vs straight
    2 / 2. Same trigger within 0.1 s: old vs leg 0 / 14 of 42, old vs straight 2 / 14 of 41.
  - **Source of the gain:** on the seeds only leg keeps (16) the old replay froze 7, stalled a servo 4, never lined
    up 2, other 3; only straight (17): 8, 4, 2, other 3.
  - **The kept rescues, hand-over to the close** (old 21 / leg 35 / straight 35): first command median 5.1 / 0.1 /
    0.1 norm units (5 or more: 11 / 0 / 0); largest one-frame jaw move 15.8 / 2.2 / 1.5 mm; jaw-to-stalk grows 10
    mm or more 9 / 9 / 2, with the stalk moved under 3 mm 9 / 8 / 0; arm touches the target before the close 21 /
    27 / 9; a neighbour moved 5 mm or more after the hand-over 0 / 3 / 4 (three of them scenes where old froze,
    with the same 6.4, 12.0, 12.5 mm in leg and straight; on the 18 seeds kept in all three most 4.7 / 4.9 / 7.3).
  - ⚠️ **Left over: a start in contact.** Slide-in takeovers whose first teacher frame has an arm or pad contact
    with the target: old 12 (1 frozen, 5 kept), leg 12 (2 frozen, 9 kept), straight 13 (3 frozen, 7 kept); without:
    old 34 (8 frozen, 16 kept), leg 32 (0, 26), straight 33 (0, 28). The five frozen (leg 10600004, 089; straight
    10600004, 018, 021): the command runs up to 4.4 norm units ahead of the held arm, `sag_I` to 4.2-4.4 (10600018:
    the clamp, 6.0), and where the arm comes free it passes the lined-up pose (under 1 mm) without the leg ending
    while `leg_s` runs back from 1.0 to 0. In 10600021 the leg mode is kept where straight froze: its first
    way-points take the jaw 9 mm back out and the pad contacts are gone after 2 frames.
  - **A second round, estimated from the round's timings** (935 job-minutes for 874 played scenes): at 44 % kept
    about 680 played scenes for 300 rescues, 730 job-minutes, 4 to 6 h at 3 jobs. Not run. ⚠️ Assumes the in-sample
    44 % and the round's own roll-out (v7 20k at 25 per plan; step 1's policy gave 13 kept on the same 80, not 25).
  ⚠️ Not measured: any effect on a trained policy. Replays: "would be kept", nothing recorded with either mode.
  **The jump in the round's own data** (`round_first_command.py`): first action against the state, median 6.5 norm
  units for the 277 slide-ins (196 at 5 or more, 67 at 10 or more), 1.7 for the 22 back-offs.
- **The trial with step 1's policy** (the same 80 scenes): 34 takeovers against 48 (waited 15 against 36), 13 kept
  against 25 (8 slide-ins, 5 back-offs by the standoff), 7 frozen in each. About three times the scenes for each
  kept slide-in.
- **The round** (v7 20k, the trial's command, parts p00-p11 of 25 kept, 640x480, each part its own dataset, nothing
  merged; 2026-12-03 00:18-07:58; per part in `outputs/notes/2026-12-02_v8_dagger/README.md`, `part_summary.py`).
  1,033 seeds drawn, 159 without a teacher plan, 874 played. Policy alone 235 (224 ended in the crate). Dropped
  without a rescue 127: harm 60 (a neighbour's fruit swung), late 43 (not in the crate by the plan's drop time: 27
  cut and out of the jaw, 16 a fruit already off), stuck 10 and waited 10 (all 20 with a fruit already off),
  "blocked: the slide" 4 (p06 10670036, p08 10690066, p10 10710008, p11 10720007: the first four). Takeovers 512 (waited 319, stuck 168, harm 15, pre-close 10): kept
  **300** = 34 % of the played (waited 205, stuck 84, pre-close 6, harm 5); frozen to 45 s 58 (57 of 480 slide-in
  takeovers, 12 %). 114,639 frames = 63.7 min at 30 fps (312-802 per episode, median 355). 2.9 played scenes and
  3.4 seeds per kept rescue (part 11 the worst: 105 played for its 25).
  ⚠️ By kind: 277 `slide:slide_in`, 20 `rejoin:to_standoff`, 2 `rejoin:escape`, 1 `resync` (p04 10650026: the
  rejoin found no clear pose backing out and the teacher joined the slide leg). The 23 that are not slide-ins are
  all "stuck" takeovers, 34-65 mm from the cut point (two at 236 and 365 mm): the slide is taken only within
  `--slide-on-mm 40` of the nearest stalk piece's centre (`stalk_to_jaw_mm`, by the code). Named in each part's
  log by `handoff_leg`; seeds listed in the README.
