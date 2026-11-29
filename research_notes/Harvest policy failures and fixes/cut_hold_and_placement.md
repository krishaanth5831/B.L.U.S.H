# Cut-instant hold and crate placement: what research and industry know (Nov 2026)

Scope: (1) keeping the stalk at the instant the jaw cuts it, (2) releasing a 6-8 fruit, up to ~20 cm cherry truss so it lands wholly inside a 23 x 28 cm crate. The earlier report `reports/Truss grip and carry research.md` already covers Kondo 2010, AHPPEBot, the Denso patent NL2026342B9, Kok 2024 hook, Ji/de Haan, van den Bent, Kondo 1995 grape pusher, drop-height bruising and a proposed lower-then-open release. None of those are repeated here.

**Evidence tiers used on every bullet.**
- **[full text]**: the relevant section of the paper or page was read.
- **[abstract]**: only the arXiv abstract was read.
- **[snippet]**: only a search-engine summary was seen. These claims are unverified; treat them as leads.

Each source is also tagged **real** (hardware), **sim** or **n/a** (method or code only).

Measured B.L.U.S.H failures these notes are aimed at, from 16 replayed post-cut failures:
- 6 trusses fell out of the closed jaw 0.1-1 s after the cut.
- 7 landed across the crate wall.
- 1 lost fruit on release.
- 1 slipped near the crate.
- 1 opened early.

---

## Q1. Cut-and-hold harvesting end effectors: how do they keep the cluster at the cut, and what failure rates do they report at that moment?

### Takeaway
No source read here reports a separate "lost at the cut instant" rate for a cut-and-hold tool. Published success rates combine cut, hold and placement. The one learned-policy harvester that reports drops after the cut is a diffusion-policy pepper robot. Its drops came from the policy reopening the gripper after the cut, a release-timing problem learned from the demonstrations, not from pads failing. That is a different mechanism from B.L.U.S.H's 6 "jaw shut, pads lost the stalk" cases, so B.L.U.S.H's 6/16 has no published benchmark.

### Cited Findings
- **Pepper shear-gripper with Diffusion Policy: real, [full text].**
  - Setup:
    - UR5e on a Husky, with a custom shear-gripper driven by a Dynamixel servo that cuts and grasps the peduncle in one mechanism.
    - Wrist fisheye camera.
    - 300 human demonstrations; 221 field trials.
  - Success (approach + cut + grasp):
    - 28.95 % overall (64/221).
    - Easy 42.57 % (43/101), medium 20.21 % (19/93), hard 7.31 % (2/27).
  - Failures:
    - Missed cuts were the most frequent.
    - Some peppers were **dropped after a successful cut because the policy reopened the gripper**. Many demonstrations had needed several shear triggers to get through tough peduncles, and the policy imitated that re-triggering.
    - Per-mode counts are not given.
  - [arXiv 2411.09929](https://arxiv.org/html/2411.09929v1)
  - **Use for B.L.U.S.H:** in the 6 "fell out" replays, log the policy's commanded jaw action from the cut to the drop. Check whether the policy commands even a partial reopen (for example a dip in the jaw target) before the pads lose the stalk. Also check whether the scripted teacher ever re-closes or wiggles the jaw after the cut. Either pattern would make "imitated re-trigger" a cause alongside pad mechanics.
- **Harvey-style sweet-pepper harvester: real, [snippet].**
  - Suction cup plus oscillating blade.
  - The field failure analysis is said to split detachment failures into partial cut, peduncle moved during cutting and peduncle not detected.
  - The authors are quoted as calling detachment hard because of "inaccuracies of the peduncle detection and dynamic movement of peduncles during cutting".
  - Per-category numbers were not seen.
  - [arXiv 1810.11920](https://arxiv.org/pdf/1810.11920)
  - **Use for B.L.U.S.H:** adopt the same failure labels for the cut phase:
    - partial cut;
    - stalk moved during the jaw closing;
    - one-pad contact at cut end.
    Log them per scene, so that "lost the stalk" can be split into "never captured by both pads" and "captured, then slipped".
- **SWEEPER (WUR): real, [snippet].**
  - It caught the fruit after the cut with a custom end-effector instead of holding the stalk.
  - The project FAQ is quoted as saying the fingers can push the stem forward so the knife misses it.
  - [WUR project page](https://wur.nl/en/project/SWEEPER-the-sweet-pepper-harvesting-robot.htm)
  - **Use for B.L.U.S.H:** check whether pad contact before the cut pushes the stalk sideways in the replays. A pre-cut push is the same mechanism and would explain one-pad holds.
- **Four-point flexible grape gripper (Agronomy 2025, 15(12):2813): real plus simulation, [snippet].**
  - Separate clamping and cutting devices; 60 harvesting trials.
  - Reported 3.2 % cluster damage and 2.8 % berry drop. This reads as **berries falling off**, not the cluster leaving the gripper, so do not compare it with B.L.U.S.H's 6/16.
  - Both fetches returned 403.
  - [MDPI DOI](https://doi.org/10.3390/agronomy15122813)
  - **Use for B.L.U.S.H:** none until the paper is read. If the full text gives the clamp-to-cut sequence and timing, compare it with B.L.U.S.H's single-motion cut-and-grip.
- **Guelph thesis, integrated gripper-cutter: plastic-grape test rig, [snippet].**
  - Three plates: blade on top, middle plate presses the peduncle, bottom plate holds it. Pressing clamps first, and further pressing drives the blade through. The hold therefore exists **before** the stalk is severed.
  - 50 % harvest success in the modified scenario.
  - [U. Guelph thesis](https://atrium.lib.uoguelph.ca/server/api/core/bitstreams/dba6b62f-9ec2-480b-ba94-ddf962b99c13/content)
  - **Use for B.L.U.S.H:** in sim, compare jaw positions to see whether both pads are compressed on the stalk *before* the blade first touches it. Measure the jaw angle at which both pads first make contact against the angle at which the blade first contacts.
- **Cherry-tomato Fin Ray grip-twist-pull gripper (2026): real greenhouse plus Isaac Sim, [abstract].**
  - Not a cutter.
  - Dynamixel XM430-W350 in current-based torque control; TPU 95A fingertips.
  - 50 autonomous trials.
  - Lateral pull alone was "insufficient for reliable detachment".
  - **The figures conflict between sources:**
    - The abstract gives 86.0 % success, 2.3 % damage and 8.4 s per fruit.
    - A search snippet of the same paper gave 85.0 % and 2.0 %.
  - [arXiv 2610.18160](https://arxiv.org/abs/2610.18160)
  - **Use for B.L.U.S.H:** none directly, since there is no cut. Its current-limited servo grip is a template for running the B.L.U.S.H jaw at a force ceiling instead of a position target (see Q2).

### Inferences
- In every tool read above where the order is visible, the hold is established before the cut (Guelph plates; the grape tool's separate clamp). Closing the jaw cuts and grips in one stroke, so the pad hold and the cut finish at the same moment. That matches the measured 11-111° roll in the last 0.2 s of closing. *Inference, not tested.*
- B.L.U.S.H's lost cuts "usually had only one pad pressing". This fits a capture problem better than a friction problem: the stalk was never between two loaded pads. The Harvey "peduncle moved during cutting" category and the SWEEPER "fingers push the stem" remark describe the same family.

### Gaps
- No source read gives a per-event "cluster lost within 1 s of the cut" rate for any crop.
- Litchi and longan clamp-cut tools (common in Chinese literature) were not found in the searches made.
- The grape four-point paper's clamp/cut timing and failure causes are unread (403).

---

## Q2. Sudden load transfer at the cut, closing speed, pad compliance: what does the grasping literature say?

### Takeaway
Little has been measured on robots for a constraint that releases suddenly (stalk cut means full weight lands on the pads within milliseconds). The human grasp literature has the clearest picture: reactive grip increases arrive tens of milliseconds after an unexpected load, and the grip then settles at a higher safety margin. But those numbers were only seen in search summaries. No robot study isolating jaw closing speed was found.

### Cited Findings
- **IPC-GraspSim (Berkeley): sim plus 125 real trials with ABB YuMi and compliant parallel jaw, [snippet].**
  - Models the squeeze as pads closing at constant velocity, and lifts when a deformation-energy threshold is reached.
  - Near-edge grasps "heavily dependent on gripper dynamics".
  - Whether the trials varied closing speed was not checked.
  - [arXiv 2111.01391](https://arxiv.org/pdf/2111.01391)
  - **Use for B.L.U.S.H:** borrow its success rule ("both jaws still touch the object at the end"). Log a per-step two-pad-contact flag for the 1 s after the cut; the moment it turns false is the loss event.
- **University of Washington compliant-gripper report: real, [snippet].** Jaw impact when closing produces a force spike that grows with drive current. [UW report](https://digital.lib.washington.edu/researchworks/bitstreams/feb6b7f5-3dba-4d8e-ae38-436e10e614a4/download)
  - **Use for B.L.U.S.H:** run a sim sweep of jaw closing speed (for example 100 %, 50 %, 25 % of today's) over the last 0.2 s only. Measure:
    - peak pad force;
    - truss roll angle;
    - fraction of scenes with two-pad contact 0.5 s after the cut.
- **Berkeley gripper-tip surface design (Guo et al., ICRA 2017): real, [snippet].** Compares jaw-tip shapes and compliance by probability of grasp success. Compliant tips deform around the object and resist tangential load. [ICRA 2017 PDF](https://goldberg.berkeley.edu/pubs/gripper-tip-surface-design-icra-2017-camera-ready.pdf)
  - **Use for B.L.U.S.H:** the earlier report's ridged-pad sim trial is the same idea. If pads are revisited, score them by two-pad-contact rate after the cut, not by holding force alone.

### Inferences
- In a simulator, a sudden constraint release can show up as solver impulses on the pads, and those depend on the contact parameters. B.L.U.S.H has already found tuned constants hiding bugs (PAD_SOLREF). Before redesigning anything, check whether the 0.1-1 s falls change with timestep or solref/solimp on the stalk-pad pair. *Inference.*
- A slower final closing gives the pads time to reach both sides before the blade frees the stalk. That makes it the cheapest test of the "one pad pressing" hypothesis. *Inference; no robot study found that measures it.*

### Gaps
- No robot study was found that varies jaw closing speed and reports grasp retention or object roll.
- No robot study of grasp stability when a held object's other support (here the stalk above) is suddenly cut away.
- Human reactive grip latencies (onset about 60-100 ms after an unexpected load, about 74 ms after a slip, then a raised safety margin) came only from a search summary of Johansson/Westling and related papers. The summary did not tie each number to a URL, so they are not cited. Primary sources to read: Johansson & Westling, Exp Brain Res; Cole & Johansson 1993.

---

## Q3. Detecting a dropped object without tactile sensors, and reacting (the policy carries an empty jaw to the crate)

### Takeaway
Two cheap detectors are documented:
- **servo current collapse**, for grippers that stall on the object;
- **a small image classifier for "held / not held"**, used to gate the carry.

Current collapse probably does **not** transfer to B.L.U.S.H: the jaw stays shut on its blade stop when the pads lose the stalk, so the servo load may not change. A held/not-held check before the carry is the documented pattern.

### Cited Findings
- **GripSense: real Dynamixel XM430-W210 gripper, code and README, [full text].**
  - Runs in current-based position control.
  - Slip = present current falls below baseline − max(min_drop_raw, drop_fraction x baseline). The README example uses 0.35 and 15 raw; with a baseline of 110 raw the threshold is 71.5.
  - Confirmation: 3 consecutive samples at about 200 Hz.
  - **No measured latency or detection rates are published** on that branch.
  - [GitHub GripSense](https://github.com/MrRox1337/GripSense)
  - **Use for B.L.U.S.H:** replay the 6 lost and the held cuts. Log jaw actuator force (and on hardware, STS3215 present load and position error) for the 1 s after the cut, and check whether any threshold separates them. Expect a weak signal, because the jaw stops on its hard stop either way. If it fails, pad spring compression (a sim-only signal, or a cheap hall sensor on hardware) is the alternative.
- **Pepper harvester grasp classifier: real, [full text].**
  - Two-convolution CNN on RGB that labels "pepper grasped or not" and gates an open-loop placement motion.
  - Accuracy 0.83, precision 0.71, recall 0.78, F1 0.74 (TP 54, FP 22, FN 15, TN 123).
  - [arXiv 2411.09929](https://arxiv.org/html/2411.09929v1)
  - **Use for B.L.U.S.H:** add a "truss in jaw" check about 0.5 s after the cut. In sim this can be ground truth from contacts; on hardware, from a wrist-camera crop. On failure, go back to re-approach instead of carrying.
    - Score the policy on "empty-jaw carries" as their own metric. Today that count is at least 6 of 16.
    - Note: the 1 "slipped near the crate" case would also need the check repeated just before release.
- **Strawberry RL harvester: sim 89.7 %, real 82/100, [full text].**
  - A binary "target-fruit grasp-status flag" is part of the observation.
  - "Lightweight heuristic logic handles task progression and gripper events"; how the flag is computed is not given.
  - No per-phase failure breakdown.
  - [arXiv 2607.14708](https://arxiv.org/html/2607.14708v1)
  - **Use for B.L.U.S.H:** test giving the ACT policy a held/not-held bit (from sim contacts) as an extra input. Recording would need K7's go. Compare against a scripted watchdog that overrides the policy, which needs no retraining.
- **VLA/IL benchmark on real ALOHA Mobile plus MuJoCo: [full text].** ACT's main failures were "trajectory drift and unstable regrasps". There is no separate category for drops during transport. [arXiv 2511.11298](https://arxiv.org/html/2511.11298)
  - **Use for B.L.U.S.H:** nothing new for detection; listed so the writer knows the benchmark has no transport-drop data.

### Inferences
- ACT trained on a teacher that never loses the truss has never seen "empty jaw" states, so carrying on regardless is expected behaviour, not a bug. Detection plus a scripted reaction (re-approach, or abort to home) is the low-cost fix and needs no new demonstrations. *Inference.*

### Gaps
- No source was found with measured detection latency or accuracy from servo current or position error alone on a hobby servo. GripSense publishes none.
- No source found on detecting the loss from the arm's joint torques (the truss weighs about 53 g in sim, likely below the noise of STS3215 load readings; not verified).

---

## Q4. Placing long or floppy objects into bins: strategies, measured accuracy, imitation-learning release timing

### Takeaway
The best-supported finding is about **who decides the release**, not about geometry. Three systems read in full take the release or place step away from the learned policy:
- a hard-coded release rule (dual-arm knot tying);
- heuristic gripper-event logic (strawberry RL);
- an open-loop placement behind a grasp classifier (peppers).

Release/placement errors were 18 % of 180 annotated IL/VLA failures in one benchmark. No paper measured long-axis alignment or lowering-before-open for an elongated object into a bin.

### Cited Findings
- **Transformer-based deep imitation learning, dual-arm knot tying: real, [full text].**
  - 12 trials: 1 failure at PickUp, 3 at Grasp, 3 at ReleaseAndPick.
  - Quote: "imitating a releasing behavior during ReleaseAndPick was not successful, probably because the exact release timing is not strongly related to current sensory input… the human operator can release the gripper anytime after the subtask PullOut is completed, causing the release signal to be diluted."
  - Fix used: a programmed rule that opens the hand once, when both hands are closed and the right hand is on the right side of the left hand, with a margin.
  - [arXiv 2108.00385](https://arxiv.org/pdf/2108.00385)
  - **Use for B.L.U.S.H:** run a scripted release gate on top of the ACT policy. Open only when:
    - the truss bounding box (from sim state) is fully within the crate footprint minus a margin;
    - the lowest fruit is within about 1-2 cm of the crate floor or the fruit already there.

    Re-score the 7 "across the wall" and the 1 "opened early" replays. The teacher is scripted, so its release timing should be consistent. Still check whether the teacher's release height and position vary from scene to scene; a spread would dilute the signal the same way.
- **VLA/IL benchmark: real ALOHA Mobile plus MuJoCo, 180 annotated failures, [full text].**
  - Release/placement errors were 18 % of failures, the second-largest group after pre-grasp/grasp at 32 %.
  - The failure is defined as the gripper opening before the object is stably supported, or misaligned with the receptacle, for example a sponge landing on the pot rim.
  - Cause given: latency and weak sync between perception and actuation.
  - "Put Sponge in Pot", ACT: 85 % in distribution, 32 % spatial OOD, 10 % instance+spatial OOD. π0: 83 / 80 / 73 %.
  - The suggested remedies (receptacle-frame contact checks on height and normal, and a short hold-for-stability before opening) were **proposed, not tested**.
  - [arXiv 2511.11298](https://arxiv.org/html/2511.11298)
  - **Use for B.L.U.S.H:** the "sponge on the rim" case is the same failure as the 7 trusses across the crate wall. Test the hold-before-open: pause 0.3-0.5 s at the release pose and open only if the truss's angular speed is below a threshold. Also check whether held-out scenes put the crate in poses the training set rarely saw; ACT dropped from 85 % to 32 % under spatial OOD in this benchmark.
- **Strawberry RL harvester: sim plus real, [full text].**
  - Success means release 5 cm above the drop box. "The release event was triggered after the placement condition was satisfied"; the condition is undefined.
  - Real placement phase: mean 5.91 s (5.64-6.32 s over 1-5 obstacles).
  - [arXiv 2607.14708](https://arxiv.org/html/2607.14708v1)
  - **Use for B.L.U.S.H:** their success rule is lenient for a single berry. A 20 cm truss released 5 cm up topples, so B.L.U.S.H's rule should use the truss's full extent inside the crate, as the benchmark already scores.
- **Pepper harvester: real, [full text].** Crate placement is open-loop after the classifier says "grasped"; placement success was not evaluated. [arXiv 2411.09929](https://arxiv.org/html/2411.09929v1)
  - **Use for B.L.U.S.H:** run a hybrid baseline: ACT up to the cut, then a scripted carry and release. It shows how much of the 7+1+1+1 post-cut crate failures a fixed release removes, before investing in policy changes.
- **Object-centric placement (pose-guided insertion; SPOT; Pick2Place): [snippet].**
  - All three express the place action as the **held object's** pose relative to the target, not the gripper's.
  - Pick2Place ties the grasp choice to the later placement.
  - No numbers were read.
  - [arXiv 2505.09424](https://arxiv.org/abs/2505.09424), [arXiv 2411.00965](https://arxiv.org/pdf/2411.00965), [arXiv 2304.04100](https://arxiv.org/pdf/2304.04100)
  - **Use for B.L.U.S.H:** in the scripted teacher, compute the release pose from the truss's own sim state (centre of the fruit and stalk axis) rather than a fixed gripper pose over the crate. Re-run the teacher on the 100 scenes. The truss is already 4-11 cm off the planner's assumption when the retreat starts, so a gripper-frame target misses by that much.
- **Dual-arm apple harvester: real, 2 commercial orchards, [abstract].**
  - 1,738 arm cycles, mean 7.53 s per arm cycle.
  - 80.0 % per-attempt success; bruise 2.4-4.9 %.
  - The deposition point, via-point and bin-filling module were mentioned only in a search summary, not seen.
  - [arXiv 2606.14089](https://arxiv.org/abs/2606.14089)
  - **Use for B.L.U.S.H:** none until the full text is read for its deposition rule.

### Inferences
- The 7 "across the wall" trusses were released over the crate. That points at *where the truss is* at release (swing, roll, gripper-frame target), not at the policy failing to reach the crate. An object-frame release target plus a hold-before-open would act on exactly that. *Inference.*
- Long-axis alignment: a truss up to ~20 cm hanging from one end lands with its long axis set by its roll and swing at release. Turning the wrist so the stalk axis lies along the crate's 28 cm side gives about 8 cm of margin, against about 3 cm along the 23 cm side. *Arithmetic estimate; not from a source.*

### Gaps
- No paper was found that measures placement of an elongated, partly floppy object (cluster, cable, hose) into a bin for long-axis alignment, lowering before release, or release height.
- No IL paper was found that measures release timing variance against placement success directly.

---

## Q5. Crate or bin size relative to object length in harvesting robots

### Takeaway
No source found states a crate-to-object size rule for harvesting robots.

### Cited Findings
- None found with numbers. The commercial truss robots (Artemy, Ridder) carry crates on board; that is in the earlier report.

### Inferences
- A 23 x 28 cm crate with trusses up to ~20 cm leaves 3-8 cm of total slack, depending on orientation. The truss's swing and roll at release (11-111° measured) take up most of it. So either the release orientation is controlled, or the crate (or the success zone) is larger than in commercial practice, or the benchmark should report what fraction of failures are within the crate footprint ± 2 cm. *Inference.*
- Suggested sim test: re-score the 7 wall landings with the crate 10 % and 20 % larger. If most pass, the problem is orientation/precision; if few pass, the truss is landing far off. *Inference; no source.*

### Gaps
- Standard tomato-truss crate inner dimensions and the truss lengths growers pack were not found in this round.
- No harvesting paper was found that reports placement failures (fruit landing outside the bin) as a separate metric.
