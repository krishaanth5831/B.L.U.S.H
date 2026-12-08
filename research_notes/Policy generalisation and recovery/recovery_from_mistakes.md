# Recovery from mistakes: making the B.L.U.S.H ACT policy notice a dropped truss, re-pick it and deliver it (research, 2026-12-07)

Grades used on every claim. A = peer-reviewed, measured. B = preprint, measured. C = measured, but small N (20 or fewer trials per cell) or not a clean ablation of the claim. D = qualitative: an observation, argument, blog post or demo video, with no recovery rate measured. P = the project's own measurement (repo notes). I = my inference.
Venue is given only where a page I read states it; otherwise "venue unverified". arXiv IDs are only those confirmed by title in a fetch or search.
Not repeated here (already in `research_notes/Harvest policy failures and fixes/`): Sentinel/STAC, pseudo-tactile gripper feedback (2503.23835), GELLO + force ACT (2507.13602), Past-Token Prediction (2505.09561), BID/RTC chunk execution, DART numbers, GripSense, the pepper held/not-held classifier. See `chunking_gripper_evaluation.md` Q3 and Q5, `cut_hold_and_placement.md` Q3, and `bc_training_failure_modes.md` section 4.

## Q1. Why does a BC policy carry on as if it still holds the truss?

### Takeaway
There are five separate causes, and B.L.U.S.H has all of them. The two that most likely decide the outcome:
- **No action has ever followed a drop.** v7 holds no frame that shows a drop followed by a re-pick. The later v8 DAgger round, rolled out from v7, even threw away the drop scenes: a rescue there "could no longer pass the keep rules or reach the stalk".
- **The target cue still points at the old stalk.** The 6 environment-state numbers and the box drawn on the image are fixed at the first frame and held for the whole episode. After a drop, nothing numeric points to where the truss now lies.

Open-loop 100-frame chunks and no history add delay and ambiguity. Even so, fixing only those does not create recovery behaviour, because the data contains none.

### Cited Findings
- **High-quality-only data gives brittle policies that cannot recover (π0, D).** Quote: "training only on high-quality data does not teach the model how to recover from mistakes". A model trained only on high-quality data "does not reliably recover from mistakes". The paper credits its recovery to diverse lower-quality pre-training data that contains "corrections, and recovery behaviors". This is argued, not measured: there is no dedicated recovery evaluation. — [π0, arXiv 2410.24164](https://arxiv.org/html/2410.24164)
- **Why expert-only data lacks retries (RaC, B).** Clean expert demos are biased toward successful trajectories, so failure states are under-covered and errors compound. Recovery segments are sub-optimal for finishing a sub-task, so experts rarely produce them. — [RaC, arXiv 2509.07953](https://arxiv.org/html/2509.07953)
- **Gripper-state ambiguity (B, already in our notes).** A policy facing an empty close went straight to the post-grasp action, because a closed jaw with an object and a closed jaw without one give the same observation. — [arXiv 2503.23835](https://arxiv.org/abs/2503.23835) (details in `chunking_gripper_evaluation.md` Q5)
- **Failure states are out of distribution for a success-only policy (A).** FAIL-Detect frames runtime failure detection as sequential out-of-distribution detection, because the training data consists of successful demonstrations (paraphrase). — [FAIL-Detect, RSS 2025](https://roboticsproceedings.org/rss21/p073.html); [arXiv 2503.08558](https://arxiv.org/abs/2503.08558v3)
- **Recovery comes only from data that contains it (ALOHA Unleashed, D).** The authors observed "many instances of recovery behaviors and retries in all tasks", including "the shirt falling off the hanger, and the policy recovering and replacing the shirt". The data was about 26k teleop demos, which contain operator mistakes. The policy "usually fails to recover" from states the data under-represents, such as shirts face-down, or shoes tipped over or flipped. Nothing was measured. — [ALOHA Unleashed, arXiv 2410.13126](https://arxiv.org/html/2410.13126)
- **Our data (P):**
  - **v7:** 1,398 clean teacher episodes, 300 "wobble at the stalk" and 300 HG-DAgger. These are the brief's numbers; I did not re-read v7's own DAgger round.
  - **The v8 DAgger round (3 Dec):**
    - Rolled out from v7 20k; its 300 kept episodes went into v8, not v7.
    - Its takeovers are almost all at the stalk: 277 of 300 kept are `slide:slide_in`.
    - 127 scenes were "dropped without a rescue, because a rescue could no longer pass the keep rules or reach the stalk". Of these, 43 had the truss not in the crate in time, and 27 of those 43 were "cut and lost from the jaw".
    - So exactly the post-drop states we want were filtered out. My inference: the teacher has no skill for picking a cut truss off a surface.
    - — `reports/Where v7 fails and the v8 plan.md` (the round, 3 Dec); `research_notes/Truss grip and carry research/own_sim_measurements.md`
  - **Environment state:**
    - `observation.environment_state` = [box_cx, box_cy, box_w, box_h, cut_u, cut_v].
    - The start-frame target and cut point are "held for the whole episode". The box and a cross are also drawn on the image.
    - — `sim/truss_target.py` docstring and `ENV_NAMES`; `sim/eval_truss.py` docstring
  - **Where v7 fails** (200 scenes, `buckets.py`, v7 20k = 122 ok):
    - lost at the cut 23
    - lost later 5
    - never cut 37
    - spoiled 13
    - On heldout_v5 100 scenes: lost at the cut 12, held then lost before the crate 4.
    - Drops are therefore about 14 % of scenes, or 28 of 78 failures, and roughly 4 in 5 of them happen at the cut.
    - — `reports/Where v7 fails and the v8 plan.md`
  - **Earlier drop autopsy (v6b64, 16 failures):** 6 fell out of the jaw at the cut with the jaw still shut, and 1 slipped during the carry. — `research_notes/Harvest policy failures and fixes/own_day1_findings.md`

### Inferences
- **(I) The failure is mainly a data gap, with an observation gap on top.**
  - Even if the policy "noticed" the drop, no training label tells it what to do next. Our only labels near an empty, closed jaw after the cut are carry-to-crate labels.
  - The fixed target cue then actively points the arm at the empty stalk position.
  - So "carrying on" is the maximum-likelihood action under our data, not a bug.
- **(I) Phase is read from arm pose plus the frozen cue, not from the truss.**
  - Every training frame with the arm past the cut and moving toward the crate has the truss in the jaw. Arm pose alone therefore predicts "carry".
  - The only places the truss's absence shows are the claw-camera image and the two scene views.
  - The policy has no incentive to attend to them, because in training they never change the action.
- **(I) Open-loop 100-frame chunks (3.33 s at 30 fps).**
  - After a drop, the first new look comes on average about 1.7 s later, and at most 3.3 s later.
  - The arm may already be over the crate by then.
  - This adds delay, but it is not the root cause.
- **(I) n_obs_steps = 1.**
  - The policy cannot see "the truss was here a moment ago".
  - A single frame still shows "jaw shut, no truss in the claw view". That is enough to act on, if the data had taught a response.

### Gaps
- I found no paper that isolates "frozen goal cue causes a policy to ignore an object that moved". The cue effect is my inference from our code.
- Where the 28 dropped trusses physically land in the v7 runs (crate, floor, plant, out of reach) is not logged in the notes I read.

---

## Q2. Which data methods produce recovery behaviour, how much recovery data did they need, and what did it gain?

### Takeaway
There are two classes, and only the second fits a drop.
- **Local-drift methods** (DART, CCIL, SPARTN, Diffusion-Meets-DAgger) cover small deviations near the demos. They cannot teach "the truss is on the floor, go and get it".
- **Discrete-event recovery data** can. It comes in four forms:
  - human or teacher interventions: HG-DAgger, ThriftyDAgger, Sirius, RaC, π*0.6 RECAP
  - synthetic interventions: IntervenGen
  - scripted fault injection with expert recovery: RACER, FailGen, FailSafe
  - phase-labelled recovery demos: phase-conditioned ACT, the closest analogue to us

The clearest data-amount evidence comes from two papers:
- **IntervenGen:** success climbs with the number of generated interventions (200 → 34 %, 1,000 → 70 %, 5,000 → 88 %, one task).
- **Phase-conditioned ACT:** 30 recovery episodes per failure phase on top of 100 nominal episodes gave a real mid-air re-grasp.

Treat as caveats:
- RACER's own ablation credits the recovery data with only about +2 points.
- Most headline gains are against different baselines, not "same data minus recovery".

### Cited Findings
**Discrete-event recovery data (relevant to drops)**
- **IntervenGen (B, venue unverified; Hoque, Mandlekar, Garrett, Goldberg, Fox 2024):**
  - Method:
    1. Run the base policy in a new scene until contact detection flags a mistake.
    2. Take a human *recovery segment* and transform it to the current object pose, MimicGen-style.
    3. Interpolate to its start and replay it open-loop.
    4. Keep the episode only if it succeeds.
    5. Per the fetched summary, a segment is dropped from storage so that the policy does not imitate mistakes. Which segment is dropped was ambiguous in what I read: the human source correction or the policy's mistake.
  - Data: 10 human demos → 1,000 MimicGen demos. 10 human interventions → 1,000 synthetic interventions.
  - Table I success (base / 1,000 MimicGen demos / I-Gen):
    - Nut Insertion 22 / 64 / 98 %
    - 2-Piece Assembly 6 / 16 / 70 %
    - Coffee 2 / 18 / 80 %
  - Scaling on 2-Piece Assembly: 200 synthetic interventions 34 %, 1,000 70 %, 5,000 88 %. By contrast, 100 *human* interventions gave 46 %.
  - Robustness up to 39x.
  - — [arXiv 2405.01472](https://arxiv.org/html/2405.01472)
- **RaC (B, preprint 2025):**
  - Method: humans take over when the policy is about to fail. Each takeover is a *recovery* segment back to a familiar, in-distribution state, then a *correction* that finishes the sub-task.
  - Rules: "recover then correct", and "terminate after intervention". Only intervention frames are added, plus fully autonomous successes.
  - Rounds: K = 6, 10 and 9 per task.
  - Shirt hanging: 78.3 % with about 5 h of data, against ALOHA Unleashed's 75.0 % with about 89 h.
  - Data efficiency: the abstract says 10x less data. The body says at least 2x better than the batched full-demonstration baseline on shirt hanging. Most baseline numbers are only in figures.
  - Success scales "linearly" with the number of recovery manoeuvres the policy shows at test time (correlation, Fig. 10).
  - Policy: a flow-matching MM-DiT with H = 60 action chunks, half executed, replanning every 0.5 s.
  - — [arXiv 2509.07953](https://arxiv.org/html/2509.07953)
- **Phase-conditioned ACT with autonomous failure recovery (B/C, preprint May 2026; the closest analogue to B.L.U.S.H):**
  - Architecture: ACT with ResNet18, CVAE and chunk 50.
  - Phase handling:
    - A phase label FiLM-modulates every encoder layer.
    - A phase predictor reads frozen image features, pose and wrench.
    - The ACT temporal ensembler is reset at each phase switch.
    - Recovery phases: 8 = snag (shake), 9 = misalignment (retreat and reset to phase 0), 10 = "mid-air sliding during takeoff: dynamic mid-air re-grasp".
  - Data: 100 nominal episodes per task, plus 30 recovery episodes per recovery phase, by haptic teleop. That is only 1.4 to 5.2 minutes of recovery data per phase.
  - Results (N = 100):
    - Hanging: 56 succeeded naturally. 40 of the 44 failures were detected and 31 of those 40 recovered, for 87 % final.
    - Taking off: 88 succeeded naturally. 8 of 12 failures were detected and 4 recovered, for 92 % final.
  - Ablation (hanging; 20 nominal, 10 misalignment, 10 snag trials):

    | Variant | Nominal | Misalignment | Snag |
    |---|---|---|---|
    | plain ACT | 8/20 | 0/10 | 1/10 |
    | ACT-R (recovery demos, "Dagger") | 16/20 | 1/10 | 5/10 |
    | ACT-MR (definition not extracted) | 9/20 | 0/10 | 6/10 |
    | phase as an input token | 12/20 | 0/10 | 2/10 |
    | phase FiLM | 18/20 | 8/10 | 10/10 |

  - The text says 40 of 44 "recovered", but the table says 40 detected and 31 recovered. Also, 5 of the 10 snag recoveries ran through the wrong phase.
  - — [arXiv 2605.29407](https://arxiv.org/html/2605.29407v1)
- **RACER (B, venue unverified, 2024):**
  - Generator:
    - Find keyframes (alignment, grasp, release) from gripper state and motion.
    - Perturb the expert action there with truncated Gaussian noise and step the sim to a failure.
    - Recover in one step (the expert's action), or in two steps for grasp and release, inserting an intermediate expert transition to avoid hitting the object.
    - Keep the episode only if it ends in success.
    - Five perturbations per episode give 10,159 episodes from 2,250 expert episodes.
  - RLBench, 18 tasks: RACER 70.2 % against RVT 62.9 %. With a human in the loop: 80.1 %.
  - Real robot: 72.5 % against 25 % (40 episodes).
  - Caveat: the paper says the recovery data itself adds only "around 2%". The rest comes from the language and VLM supervisor design.
  - — [arXiv 2409.14674](https://arxiv.org/html/2409.14674)
- **ThriftyDAgger vs HG-DAgger (A, CoRL 2021 per PMLR, older):**
  - Sim peg insertion, autonomous success out of 100: BC 24, SafeDAgger 24, LazyDAgger 48, HG-DAgger 57, ThriftyDAgger 73.
  - The interactive methods started from 30 demos (2,687 state-action pairs). BC got 45 demos (4,004 transitions). The fetched table was partly garbled for the BC row.
  - Real cable routing, out of 15: BC 0, HG-DAgger 10, ThriftyDAgger 12. Starting data was 25 demos.
  - — [ar5iv 2109.08273](https://ar5iv.labs.arxiv.org/html/2109.08273); [PMLR](https://proceedings.mlr.press/v164/hoque22a.html)
- **Sirius (A, RSS 2023):**
  - Gains over the state of the art: +8 % in sim and +27 % on real hardware. Baselines were IWR, BC-RNN and IQL.
  - Weighting:
    - Demos keep their ratio.
    - Intervention samples get P* = 0.5 (the ablation peaks at 0.5).
    - **Pre-intervention samples get weight 0**, using a 15-step window before each takeover.
    - Robot samples fill the rest.
  - Three rounds. Each round runs until intervention samples reach a third of the initial demo samples.
  - Initial demos: 30 to 80.
  - Policy: BC-RNN with 10-step history.
  - — [arXiv 2211.08416](https://arxiv.org/html/2211.08416v3)
- **π\*0.6 / RECAP (B, Physical Intelligence, preprint Nov 2025):**
  - Data per iteration: corrections from expert teleop interventions, plus autonomous data. For box assembly: "600 autonomous trials and 360 trials with interventions in each iteration".
  - Labels: corrections are forced positive, "if we assume that human experts always provide good corrective actions".
  - Results: "more than doubles task throughput and roughly halves the task failure rate".
  - There is no ablation of corrections against no corrections, and no specific missed-grasp or re-grasp evaluation.
  - — [arXiv 2511.14759](https://arxiv.org/html/2511.14759)
- **FailGen / AHA (B, venue unverified, 2024):**
  - Seven procedurally injected failure modes on RLBench, including "Slip introduces a timed release of the gripper shortly after activation" and "No_Grasp … omitting gripper open/close commands".
  - Data: about 49k image-question pairs over 79 tasks.
  - Use: AHA-13B is a *detector*. Binary success accuracy:
    - Aha test 0.702 against GPT-4o 0.500
    - ManiSkill-Fail 1.000 against 0.688
    - real RoboFail 0.643 against 0.554
  - It is not a recovery policy.
  - — [arXiv 2410.00371](https://arxiv.org/html/2410.00371)
- **FailSafe (B, preprint Oct 2025):**
  - Generated failure types: translation, rotation and no-op perturbations on ManiSkill, each paired with a verified recovery action.
  - The FailSafe-VLM adds up to +22.6 % on average to pi0-FAST, OpenVLA and OpenVLA-OFT.
  - Size per a secondary review, not checked against the paper: 131k failure-action pairs.
  - — [arXiv 2510.01642](https://arxiv.org/html/2510.01642v2)

**Local-drift methods (do not address a drop)**
- **Diffusion Meets DAgger (A, RSS 2024):** diffusion-synthesised off-trajectory eye-in-hand images with corrective labels. Pushing: 80 % against 20 % for BC with 8 demos. Cup stacking: 92 % against 40 %. — [arXiv 2402.17768](https://arxiv.org/abs/2402.17768)
- **SPARTN (B, venue unverified):** NeRF novel-view corrective augmentation for wrist cameras. 2.8x success in sim 6-DoF grasping, +22.5 % absolute real. — [arXiv 2301.08556](https://arxiv.org/abs/2301.08556)
- **CCIL (B, venue unverified):**
  - Method: corrective labels from a locally Lipschitz dynamics model. MetaWorld, 50 demos.
  - Results: beat BC on all four tasks, but lost to NoiseBC on 2 of 4 (CoffeePush 2,484 against 2,551; DrawerClose 4,145 against 4,227).
  - — [arXiv 2310.12972](https://arxiv.org/html/2310.12972v2)
- **DART:** see `bc_training_failure_modes.md` section 4. Real grasping BC 49 → 79 %. Older (2017).

### Inferences
- **(I) For a drop, only discrete-event data fits.** A dropped truss sits centimetres to decimetres from any demo state, in a different contact mode. Noise-injection or Lipschitz methods only label states near the nominal path.
- **(I) Three label rules recur, and we should copy all of them:**
  1. Never train on the action that caused the fault. Sirius zero-weights 15 steps before a takeover, and RaC keeps only intervention frames. IntervenGen also discards a segment, but the fetch was ambiguous about which one.
  2. Recover to a familiar state, then do the normal skill (RaC).
  3. Keep only recoveries that end in success (IntervenGen, RACER).
- **(I) On data amount:**
  - The direct evidence for "how many re-pick episodes" is thin. The phase-ACT result shows that 30 per failure phase was enough in a real-world setting, with small N.
  - IntervenGen shows clear returns from 200 to 5,000 synthetic interventions in sim.
  - Our teacher makes episodes nearly free, so the cost is sim time, not people. Aim for hundreds, not tens.
- **(I) Added rescue data can cost nominal success in our own setup.**
  - Phase-ACT's recovery-demo variant ACT-R *improved* nominal success (8/20 → 16/20, small N), so the literature does not show harm.
  - But our own v8 does: it added the 300 DAgger rescues and scored 99/200, against v7's 122 and item 1's 116. Lost-at-the-cut rose from 9 to 27, and the report marks the cause as untested (P, `reports/Where v7 fails and the v8 plan.md`).
  - So a no-drop regression run must be part of every recovery test.

### Gaps
- **Named in the brief but not read:** IWR (Mandlekar 2020), the original HG-DAgger paper (Kelly 2019; driving), RoboCopilot, REFLECT and GR00T. Their numbers are not included.
- I found no paper that scripts "drop the object, then re-pick it from where it landed" with a planner teacher and reports the re-pick rate of a learned policy.
  - Closest: FailGen's Slip mode, which is for detection only.
  - Phase-ACT's mid-air re-grasp is human teleop, not scripted.
- No paper gives an optimal recovery-to-nominal ratio for ACT.

---

## Q3. Which observation and architecture choices make a drop noticeable and actionable?

### Takeaway
- **Phase conditioning:** the strongest ACT-specific evidence is explicit phase conditioning by FiLM, with a predictor that reads force as well as vision (phase-ACT, small N).
- **Force/effort input:** already shown for ACT on missed grasps (GELLO + force; see the earlier notes).
- **Shorter chunks:** our own runs show that planning every 25 frames costs 12 points of success (62 → 50). Temporal ensembling is flat (63). So a shorter horizon alone is not the lever; it only cuts reaction delay once a response has been learned.
- **History:** n_obs_steps > 1 is not supported by LeRobot ACT at our commit, so any history has to go into the state vector by hand.

### Cited Findings
- **Phase-ACT (B/C):**
  - Phase via FiLM in every encoder layer beat phase as an input token, because a token is "diluted" among 1,200+ visual tokens. Hanging misalignment: 8/10 against 0/10. Snag: 10/10 against 2/10.
  - The phase predictor fuses pooled image features, pose and wrench. A 1 s low-pass filter suppresses spurious phase switches.
  - The ACT temporal ensembler is reset on each phase switch.
  - — [arXiv 2605.29407](https://arxiv.org/html/2605.29407v1)
- **LeRobot ACT limits at our pinned commit 5aa74557 (P, read from code):**
  - `n_obs_steps != 1` raises "Multiple observation steps not handled yet".
  - `temporal_ensemble_coeff` requires `n_action_steps == 1`.
  - `n_action_steps` can be any value up to chunk_size without retraining.
  - — `~/Desktop/personal_projects/github/lerobot/src/lerobot/policies/act/configuration_act.py` lines 138-150
- **Our planning-frequency test (P), v7 20k, heldout_v5:**

  | Planning | Success | Lost at the cut | Lost later | Never closed |
  |---|---|---|---|---|
  | every 100 frames | 62 | 12 | 4 | 0 |
  | every 25 frames | 50 | 3 | 2 | 21 |
  | every frame + averaging | 63 | 11 | 2 | 0 |

  - On 200 scenes at 25 per plan: v7 94, item 1 113, v8 61.
  - — `reports/Where v7 fails and the v8 plan.md`
- **Industry practice on execution horizon (D for recovery):**
  - π0: chunk 50, inference every 16 or 25 actions. Temporal ensembling "hurt performance".
  - ALOHA Unleashed: chunk 50, open loop; it "replans every 1 second, which may not be fast enough for very reactive tasks".
  - RaC: chunk 60, half executed.
  - — [π0](https://arxiv.org/html/2410.24164); [ALOHA Unleashed](https://arxiv.org/html/2410.13126); [RaC](https://arxiv.org/html/2509.07953)
- **Rewind-IL wraps ACT (B):** it clears the ensembler buffer and the action queue when it triggers recovery (paraphrase), which is the event-triggered chunk flush idea. — [arXiv 2604.16683](https://arxiv.org/html/2604.16683)
- **History with a recurrent policy:** Sirius uses BC-RNN with a 10-step history (A, see Q2). Naive history can add spurious correlations; Past-Token Prediction is the fix (see earlier notes).
- **Wrist camera:** our claw camera already exists. Diffusion-Meets-DAgger and SPARTN both show that wrist-view corrective data teaches recovery from wrist views (A/B, see Q2).

### Inferences
- **(I) Make the drop visible in the state vector, three cheap ways:**
  1. Jaw actuator force (`data.actuator_force`), as already proposed in the earlier notes.
  2. A "truss in jaw" contact bit. This is privileged sim truth, so it trains a policy that needs a matching sensor on hardware, for example pad-spring compression. Use it only as an upper-bound ablation.
  3. A manual short history, such as the jaw effort 0.3 s ago, placed in the state vector. This avoids touching LeRobot's n_obs_steps guard.
  - Caution: the jaw stays shut on its stop when the pads lose the stalk, so effort may not change. Run the observability check from `chunking_gripper_evaluation.md` Q5 first.
- **(I) Give the policy a phase it can read from the truss, not from the arm.** The cheapest form fits our current inputs: append 1-2 numbers to `environment_state`, such as `phase ∈ {approach, holding, re-pick}` or "target updated". Our 6 numbers are currently fixed for the whole episode.
  - At training time the phase comes from the teacher, so labels are consistent by construction.
  - At test time it must come either from the policy itself (an auxiliary head predicting phase) or from a detector. A detector makes it a hybrid, against the policy-only test rule.
  - The policy-only option is an **auxiliary phase/"holding" classification head** trained on the teacher's phase label, with its output not fed back as an input. That adds supervision without a runtime monitor. This is an inference; I found no ACT paper measuring an auxiliary holding head.
- **(I) Shorter plans only make sense once re-pick data exists, and even then only as a paired check.** Our 25-frame result shows more frequent planning hurts the *current* policy near the stalk, through hesitation. With re-pick data, though, a shorter horizon bounds the reaction delay (100 → 50 frames = 3.3 s → 1.7 s worst case).
  - But the project's own run at 50 per plan (v7, heldout_v5) "swap[s] one failure for the other": cut-and-lost at once 12 → 7, closed beside the stalk 17 → 22. Total success was 50/100 against 62 at 100 per plan (P, report lines ~292-294).
  - So 50 costs nominal success on the current policy. Test it only as a paired ablation after re-pick training, not as the default.

### Gaps
- I found no paper measuring the effect of temporal ensembling or RTC/BID specifically on drop recovery.
- I did not read the phase-ACT paper closely enough to find whether its phase predictor ever fires falsely during nominal runs. Their 1 s filter suggests it does.
- Tactile sensing (named in the brief) was not researched here beyond the force/pseudo-tactile results in the earlier notes. I found no tactile-input ACT result on drop recovery.

---

## Q4. How to detect the failure: monitors and hierarchical recovery, with cost and latency

### Takeaway
- **Cheap detectors without failure data exist.**
  - Rewind-IL's TIDE detector watches how much consecutive ACT chunks disagree.
  - FAIL-Detect learns a score of how unusual the current inputs are, and calibrates its alarm threshold on successful runs.
  - On real ACT tasks, Rewind-IL reports a balanced accuracy of 0.95 for TIDE against 0.78 for FAIL-Detect.
  - Rewind-IL claims its overhead is under 1 % of ACT inference, but its own latency table disagrees with that.
- **VLM monitors (AHA, Code-as-Monitor, FailSafe) run 7B-13B-class models**, so they presumably cost far more per check (I; no latency figure found). FailSafe and AHA come with failure datasets.
- **In our sim, the detector is free (I).** Contact between the pads and the stalk is ground truth. The question is not detection but what happens next.
- **Rewind-IL's recovery is wrong for a drop.** It drives the arm back to a remembered configuration. That suits "try the sub-task again" (the policy itself drifted), not "the object is now somewhere else".

### Cited Findings
- **Rewind-IL (B, preprint 2026):**
  - Detector (TIDE): the mean squared gap between the current ACT chunk and the previous aggregated plan. The threshold is split-conformal on successful rollouts, α = 0.001.
  - Recovery:
    - Offline, a VLM picks "recovery checkpoint" frames in the demos, such as after a grasp.
    - Online, the robot returns to that configuration, clears the action queue and re-infers.
  - Results:
    - Real ACT, 6 tasks × 20 rollouts: 66.7 → 80.0 % without perturbation, 18.3 → 76.7 % under perturbation.
    - RoboCasa sim: 56.7 → 73.3 %.
    - About 1.26 triggers per successful episode.
  - Latency: the text says "under 0.2 ms" in total, but Table IV says 22.0 ± 7.2 with no unit. These disagree.
  - The paper does not address dropped objects specifically.
  - — [arXiv 2604.16683](https://arxiv.org/html/2604.16683)
- **FAIL-Detect (A, RSS 2025):** learned OOD scores plus conformal thresholds, needing no failure data. Learned scores beat post-hoc ones. — [RSS proceedings](https://roboticsproceedings.org/rss21/p073.html)
- **Code-as-Monitor (A, CVPR 2025):**
  - Method: a VLM writes constraint-checking code over simplified geometric elements, and the code runs reactively and proactively.
  - Under severe disturbances: +28.7 % success and −31.8 % execution time against baselines.
  - Monitor latency is not given in the abstract.
  - — [arXiv 2412.04455](https://arxiv.org/abs/2412.04455)
- **AHA (B):** see Q2 for detection accuracy. FailGen's Slip mode is the only generated failure mode I found that matches a post-grasp drop. — [arXiv 2410.00371](https://arxiv.org/html/2410.00371)
- **Hierarchical with a phase reset (phase-ACT, B/C):** detection runs inside the phase predictor. Detection rates were 40/44 (hanging) and 8/12 (take-off). Detections that led to recovery: 31/40 and 4/8. — [arXiv 2605.29407](https://arxiv.org/html/2605.29407v1)
- **Sentinel / STAC and the pepper grasp classifier:** see `chunking_gripper_evaluation.md` Q5 and `cut_hold_and_placement.md` Q3.

### Inferences
- **(I) Where a detector helps us:**
  1. **As an evaluation instrument, now.** Log the time the truss leaves the pads, from contacts. This is ground truth for the recovery-rate test.
  2. **As a training-time label source** for a phase head.
  3. **As a hybrid upper bound:** sim-truth detection → flush the chunk → scripted re-pick. This tells us the best achievable gain before paying for a learned re-pick. It is outside the policy-only test rule (2026-11-23), so it is an ablation only.
- **(I) TIDE is cheap to try offline on existing v7 traces.** Compute the chunk-to-chunk gap at each replan and check whether it spikes after the 28 drops. With n_action_steps = 100 and no ensembling, there is only one comparison every 3.3 s, so its latency is bounded by our planning interval.

### Gaps
- I found no published latency figure for AHA or Code-as-Monitor monitoring per frame.
- REFLECT was not read (named in the brief).

---

## Q5. Which published learned policies re-grasp after a drop or failed grasp, and what data produced it?

### Takeaway
At most one source has a measured re-grasp, and it came from explicit recovery demos per phase: phase-ACT's mid-air re-grasp, from 30 teleop episodes (small N; not confirmed that its measured take-off recoveries are re-grasps). The big generalist models show recovery in demos or argue for it, but report no recovery rate:
- π0 credits its recovery to diverse pre-training data.
- ALOHA Unleashed observed it in 26k teleop demos that contain mistakes.
- Gemini Robotics shows it in a blog line.
- π0.5 filtered its post-training data to successful episodes.
- π*0.6 relies on correction data from expert interventions.

The common thread: the recovery was in the data.

### Cited Findings
- **Phase-ACT (C):** "Phase 10 (mid-air sliding during takeoff): dynamic mid-air re-grasp". The data was 30 teleop recovery episodes per phase. Detected take-off failures recovered in 4 of 8, but I could not confirm that those 4 were phase-10 re-grasps. — [arXiv 2605.29407](https://arxiv.org/html/2605.29407v1)
- **Gemini Robotics (D, blog):** "If an object slips from its grasp, or someone moves an item around, Gemini Robotics quickly replans and carries on". There are no numbers. — [DeepMind blog](https://deepmind.google/discover/blog/gemini-robotics-brings-ai-into-the-physical-world/); report [arXiv 2503.20020](https://arxiv.org/abs/2503.20020v1) (evaluation sections not read)
- **π0 (D):** recovery is credited to pre-training data with "corrections, and recovery behaviors". It has a box-folding retry example, but no recovery evaluation. — [arXiv 2410.24164](https://arxiv.org/html/2410.24164)
- **π0.5 (D, negative for us):** post-training data was "filtered down to successful episodes that are below a fixed length threshold". It has no recovery claim. — [arXiv 2504.16054](https://arxiv.org/html/2504.16054)
- **π\*0.6 (B):** expert corrections that teach the policy "how to recover from mistakes", plus RL from autonomous data. The espresso task counts dropping the portafilter as failure. There is no re-grasp metric. — [arXiv 2511.14759](https://arxiv.org/html/2511.14759)
- **ALOHA Unleashed (D):** shirt fell off the hanger and was re-hung, plus insertion retries. Observed, not measured. — [arXiv 2410.13126](https://arxiv.org/html/2410.13126)

### Inferences
- **(I) No generalist VLA would give us re-pick for free.** In every case with any evidence, the behaviour traces to recovery-bearing data. Our scripted teacher is the cheapest source of such data.

### Gaps
- I did not read the GR00T N1 report or the Gemini Robotics 1.5 / 2 reports for recovery measurements.
- I found no measured "re-grasp after drop" rate for any generalist model.

---

## Q6. A concrete, costed plan for B.L.U.S.H, and the recovery-rate test

### Takeaway
1. First, measure where dropped trusses land and whether the drop is visible in our inputs. This is one evening, with no training.
2. Then give the teacher a **re-pick skill**. This is the real cost and the main unknown: nothing in the teacher today picks a cut truss off a surface.
3. Then script about **400 drop-and-re-pick episodes**, about 17 % of a 2,400-episode set.
   - Make the drops *physical*: the pads lose the stalk and the jaw stays shut, as in our real failures. Do not use a commanded jaw opening.
   - Time about 80 % of drops at the cut and about 20 % during the carry.
   - Use the same detection-delay rule in every episode, and never train on the frames that caused the drop.
4. Retrain v7 + re-pick, with and without a phase input.
5. Test on paired injected-drop scenes, plus a no-drop regression run.

The ceiling: drops are about 28 of v7's 78 failures on 200 scenes, so a perfect re-pick could add at most about 14 points. It cannot fix the 37 never-cut scenes or the 13 spoiled scenes. Nothing trains or records without K7's go.

### Cited Findings
- Label rules from Q2: drop the fault segment (IntervenGen), zero-weight pre-intervention frames (Sirius), recover then correct and keep only intervention frames (RaC), keep only successful recoveries (RACER, IntervenGen). — sources in Q2
- Recovery amount anchors from Q2:
  - 30 recovery episodes per phase against 100 nominal (phase-ACT).
  - 200 → 1,000 → 5,000 synthetic interventions gave 34 → 70 → 88 % on one task (IntervenGen).
  - Sirius sets the intervention sampling weight to 0.5.
- Project costs (P):
  - The DAgger round played 874 scenes and kept 300 episodes in about 7 h 40 min (2026-12-03 00:18-07:58).
  - v8 training: 20k updates in 5 h 53 min at 1.89 loop steps/s locally.
  - Kaggle gives 30 GPU h/week.
  - — `own_sim_measurements.md`; `outputs/notes/2026-12-03_v8_train/README.md`; memory note on Colab/Kaggle
- Drop timing in our failures (P): v7, 200 scenes: lost at the cut 23, lost later 5. Drop autopsy (v6b64): pads lose the stalk 0.1-1.0 s after the cut, jaw still shut. — `reports/Where v7 fails and the v8 plan.md`; `own_day1_findings.md`

### Inferences (the plan; every step is I unless marked)

**Step 0: observability and landing survey** (about 2-3 h of sim, no training, no recording). Rerun v7 20k on the 200 heldout_v7 + v5 scenes with traces, or reuse the existing traces. For every drop, log:
- (a) where the truss comes to rest:
  - in the crate
  - on the crate rim
  - hanging in the canopy or on a neighbouring truss
  - on the floor or gutter within reach (SO-101 reach is roughly 0.35-0.4 m, unverified)
  - out of reach
- (b) whether the claw camera still shows fruit 0.5 s after the drop;
- (c) jaw angle and `actuator_force`, held against dropped.

Decision rule:
- If most drops land out of reach, the right behaviour is **"notice, stop, go home and flag"**, not re-pick. That still matters: an empty-jaw carry wastes about 5 s and opens over the crate for nothing. Train only that.
- If most land somewhere reachable, continue with re-pick.

**Step 1: teacher re-pick skill** (engineering, about 2-4 days, unverified).
- A planner that re-targets the fallen truss: a new box from the birdseye or base camera via `truss_target`, then a grasp on the peduncle stub or on the truss body with the spring pads, with the blade kept clear of fruit.
- Every arm motion planned with RRT around the crate and canopy.
- Gate: a teacher re-pick success of at least 80 % on 100 injected drops before any recording. This mirrors the teacher README gate (82 %).
- **This is the dominant cost and risk.** The 27 "cut and out of the jaw" DAgger scenes were discarded precisely because this skill does not exist.

**Step 2: the fault injector** (about 1 day).
- **Physical, not commanded.** At the injection time, make the pads lose the stalk while the jaw stays shut, for example by disabling the pad-stalk contact pair (or cutting pad friction) for about 0.2 s, then restoring it.
- Do *not* inject by opening the jaw (FailGen's Slip). Our natural drops happen with the jaw shut, and a commanded opening would teach "jaw opened means re-pick", which never occurs at test time.
- **A second, more natural injector:** a DART-style offset of the teacher's close toward the fingertips (stalk about 6 mm short of the blade, as the lost cuts measure 5.9 mm). This makes the drop happen by itself.
  - Here the close itself is a *bad* action. Its frames must be masked: loss weight 0 from the perturbed close to the detected drop, Sirius-style.
- **Timing mix**, matching the 23:5 split: about 80 % at the cut, uniformly 0.1-1.0 s after the blade closes; about 20 % at a uniform time during the carry.
- **Landing mix:** let physics decide. Keep only episodes whose teacher recovery succeeds (RACER/IntervenGen rule). Log the landing class so the test can report re-pick rate per class.

**Step 3: label consistency rules.**
- **Reaction rule:** the teacher starts recovering at a fixed rule tied to something observable, never at the privileged drop instant. For example: pads have had no contact for 0.15 s, *and* the truss centroid is more than 3 cm from the jaw.
  - Otherwise the label switches before any input changes, which teaches noise.
  - Same rule in every episode.
- **The recovery path:** the teacher's recovery is recover-then-correct (RaC):
  1. open the jaw;
  2. go to a standoff above the fallen truss (familiar-looking: pre-grasp pose, jaw open);
  3. grasp, lift, check it is held;
  4. join the normal carry-to-crate leg.
- **End rule:** finish with the normal release, so the post-re-pick frames look like normal carry frames.
- **Target cue:** decide one of two options and apply it identically in data and test:
  - (A) Keep `environment_state` and the drawn box frozen, as now. The policy must find the truss from images. Policy-only, but the cue now contradicts the images.
  - (B) Re-target at the reaction moment: new box from the camera, plus a 7th "re-target count" number. This needs a detector at test time, so it is hybrid.
  - Recommend A for the main run and B as an ablation. ⚠️ K7's call.
- **Episodes with no drop (most of the set)** are unchanged, so nominal labels stay identical to v7.

**Step 4: amounts and cost.**
- **Main run:** about 400 re-pick episodes, roughly 300 at the cut and 100 during the carry, added to v7's 1,998. That is about 17 % of episodes, and a smaller share of frames.
  - Up-weight recovery frames so they make up about 0.25-0.5 of sampled frames (Sirius's 0.5 is the anchor).
  - Recording cost: at the DAgger round's rate, about 400 kept episodes from about 600-1,200 injected rollouts is roughly 6-12 h of sim on the same workers. Unverified; the yield depends on the teacher gate.
- **Training:** one 20k-update run is about 6 h locally or one Kaggle session. Two arms: v7 + re-pick, and v7 + re-pick + phase number or auxiliary head. That is about 12 GPU h.
- **Optional second round (DAgger on real policy drops):**
  - Roll out the new policy on training seeds. In scenes where it drops and fails to re-pick, let the teacher take over from the policy's state.
  - Rate: drops are about 14 % of scenes, so 100 natural-drop takeovers need about 700+ rollouts, about 6-8 h.
  - Scripted injection is cheaper per episode. DAgger catches the policy's own post-drop states, such as a half-hearted re-approach, that the teacher's clean recoveries never visit. Do it second, as RaC/Sirius do in rounds.
- **Observation add-ons to test as ablations** (each is one training run):
  - jaw `actuator_force` in the state;
  - jaw effort 0.3 s ago, as manual history;
  - n_action_steps 50 against 100 at test (no retraining). Our v7 lost 12 points at 50 per plan, so this is a paired check, not a default.
- **Total, first pass:** about 3-5 days of engineering plus about 1 day of compute.

**Step 5: the recovery-rate test** (policy-only; about 3-4 h per checkpoint on 3 workers, unverified).
- **Sets:**
  - (a) 200 held-out scenes with an injected drop, same seed and same injection time for every policy, split at-cut 160 / carry 40;
  - (b) the standard 200 held-out scenes with no injection, as a regression check;
  - (c) natural drops: every drop that occurs in set (b).
- **Metrics per scene:**
  1. **Noticed:** within 2 s of the drop, the jaw opens or the arm leaves the carry path toward the truss. Use a fixed geometric rule, decided before looking at results.
  2. **Re-pick attempted:** jaw open within 3 cm of the fallen truss.
  3. **Re-picked:** truss held at least 0.5 s by pad contact.
  4. **Delivered:** the standard success rule (part-in-crate, and the old all-fruit rule as a second column).
  5. Time from drop to re-pick.
  6. **False recovery:** on set (b), episodes where the policy opens or abandons a truss it still holds, away from the crate.
- **Report:**
  - recovery rate = delivered / injected, broken down by landing class;
  - paired McNemar test against v7 on set (a), where v7 is expected near 0 %;
  - on set (b), paired against v7's 122/200 to check for a nominal drop. A recovery gain that costs more than about 5 points of nominal is a net loss, given the about 14-point ceiling.
- **Baselines:**
  - v7 20k (no recovery data);
  - the hybrid upper bound: sim-truth detector → flush the chunk → the teacher's scripted re-pick. This is an ablation, not the headline.
- 200 paired scenes give a standard error of about 3.5 points on a difference, enough to see a 10-point recovery gain.

### Gaps
- Where v7's dropped trusses land, and so whether re-pick is physically possible for most drops, is unknown until Step 0.
- The teacher re-pick success rate on a fallen truss, and whether the tip blade fouls a re-grasp on the truss body, are untested.
- Whether pad-stalk contact disabling in MuJoCo 4.0.1 reproduces the natural drop's dynamics, rather than a cleaner fall, is unverified. Compare the trajectories of injected drops with the 28 natural ones.
- The cost figures for Steps 1, 2 and 5 are my estimates from the DAgger round and training logs, not measured for this pipeline.
