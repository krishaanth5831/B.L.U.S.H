# Dataset properties that make a BC policy learn a robust skill (coverage, consistency, quality, composition, curation), applied to B.L.U.S.H v6 → v9

Written 2026-12-07. Data side only. Model, training length, recovery-policy design and RL fine-tuning are covered by other notes.

**Already covered on 2026-11-29, not repeated here:**
- Lin 2024 data-scaling headline numbers, robomimic MH vs PH, Codevilla 2019, DART's basic results, DAgger query counts: `Harvest policy failures and fixes/bc_training_failure_modes.md` §4 ("DART / DAgger-style recovery data") and §6.
- Statistical evaluation method: `chunking_gripper_evaluation.md` Q6.

**Evidence grades** (applied to every claim):
- **[A]** Peer-reviewed. Several tasks, including REAL. Numbers read on the fetched page.
- **[B]** Peer-reviewed, but SIM-only or a single study. Numbers read on the fetched page.
- **[C]** Preprint (arXiv) from a strong lab. Numbers read on the fetched page.
- **[D]** Search snippet only, UNVERIFIED (the paper itself was not opened).
- **"older"** marks pre-2024 classics.

**Project facts used below:** these come from the repo, not from research.
- `sim/generate_truss.py` header and constants.
- `reports/Where v7 fails and the v8 plan.md`.

The repo facts. ⚠️ The first four come from the **current** generator code and its example commands. The exact command that recorded v6 was not found, so they are not confirmed for v6.
- **Teacher datasets are recorded with `--no-dr`** (every teacher example command, and the post-mortem rule "off until 50 %"). Evaluation is confirmed DR-off (`eval_truss.py ... --no-dr` in the v7-failure job files).
- **DART-style noise is in 50 % of teacher episodes** (`NOISE_SHARE 0.5`): AR(1) per joint, about 1.5-1.8° per joint, aiming at about 1 cm at the jaw, with the clean label recorded. The teacher is closed-loop (`truss_teacher.py`), so the label is the teacher's command for the state the arm is really in.
- **That noise is OFF in every leg at the stalk.** `NOISE_OFF` contains `align_at_stalk`, `settle_at_stalk`, `close_cut`, `squeeze` and others. `slide_in` gets half-strength noise. The v7 `wobble_at_stalk` leg is the only noisy near-stalk leg (a held offset plus half-strength AR, faded in and out), and it appears only in v7's 300 wobble episodes. Its `align_at_stalk` leg then brings the arm back to nominal *without* noise, before the close.
- **`--balance` caps each of 4 bins along the row at 35 %** of kept episodes. The far (crate) half is therefore at most proportional, never over-sampled.
- **The v8 rescues had two defects.** They were recorded with the policy planning every 25 frames, while evaluation plans every 100. And the hand-over had a jump: the teacher's first command was a median 6.5 joint units from the arm.
- **v8's "99 to 118" is two training runs of the same 2,100-episode data, not noise in one run.**
  - Laptop run, 20k updates (2 × 32 batch, full precision): **99/200**.
  - Colab T4 run, 35k-update checkpoint (one batch of 64, fp16, 50k-update run): **118/200**. Scene by scene against v7 20k: 35 vs 39, p 0.73.
  - Source: `outputs/notes/2026-12-04_v8_colab/README.md`.
  - So **training-run variance alone is about 19 scenes**, on top of scene-sampling noise.
- **Count mismatch, not reconciled here:**
  - The brief says 234 back-off rescues were removed, and `sim/v8_exclude_episodes.json` excludes 234 episodes.
  - The v7 report's hand-over table counts 211 back-offs, 9 re-plans and 80 slide-ins (300).
  - For the new rescues, the brief says 336, the report says 313 slide-in rescues trained, and 300 were kept in the recording.
  - Check the exclude list before building v9.

---

## 1. Data scaling: diversity (scenes, objects, initial states) vs demos per condition, saturation, power laws

### Takeaway
Generalisation scales with the number of distinct conditions (environments, objects, placements), not with more demos of the same conditions. Demos per condition saturate early: about 50 per env-object pair (REAL), and about 300-500 demos for one precise sim assembly task. Spatial generalisation of visuomotor policies is local: a policy succeeds near demonstrated configurations, interpolates between them, and extrapolates poorly. At about 2,000 teacher episodes over one row geometry, B.L.U.S.H is very likely past the per-condition plateau. More episodes drawn from the same generator should not be expected to move the score.

### Cited Findings
- **Lin et al. 2024 (ICLR 2025) [A]:** success follows a power law in the number of environments and objects. Demo count plateaus at about 50 per env-object pair. Details in the 11-29 note §6. — [arXiv 2410.18647](https://arxiv.org/html/2410.18647)
- **JUICER (RSS 2024) [B, SIM]:** plain-demo saturation on a single precise assembly task. On FurnitureBench one_leg, success grows roughly exponentially with demo count but **plateaus at about 300-500 demos** (of up to 1,000 tested). 10 → 50 demos took success from 19 % to 59 %. — [arXiv 2404.03729](https://arxiv.org/html/2404.03729)
- **DemoGen (RSS 2025) [A], spatial study:**
  - A policy's "spatial effective range" is roughly the union of neighbourhoods around demonstrated object placements. Higher precision shrinks it: a 4x smaller button gave a more local range.
  - Adding demos near the workspace centre "barely extends the range to distant areas".
  - For DP3 on the full workspace, 100 → 150 demos gave +37 %, but 150 → 200 gave only +6 %. Once coverage passes a threshold, extra density at the same configurations adds little.
  - Encoders: pretrained (CLIP, DINOv2) and 3D encoders beat a from-scratch ResNet, but none removed the effect.
  - [arXiv 2502.16932](https://arxiv.org/html/2502.16932v1)
- **Xie et al., "Decomposing the Generalization Gap" (ICRA 2024) [A]:**
  - For camera and table position (SIM), widening the sampling radius 0.025 → 0.050 → 0.075 m **roughly doubles the generalisation gap at each step**.
  - Going from 5 to 100 training environments closed the gap for all factors, from at most about 0.4 to under 0.1.
  - [arXiv 2307.03659](https://arxiv.org/html/2307.03659v1)
- **MimicLabs, "What Matters in Learning from Large-Scale Datasets" (ICLR 2025) [B, SIM-heavy]:** about 1M generated trajectories with controlled diversity. **Camera poses and spatial arrangements matter most**, both for collecting diverse data and for choosing which data to retrieve. — [arXiv 2506.13536](https://arxiv.org/html/2506.13536v1); [project](https://robo-mimiclabs.github.io)
- **Precision tasks saturate with data:** the same group as JUICER argues that BC's "unreliable performance … saturates with increasing data for tasks requiring precision" [D, abstract snippet]. — [arXiv 2407.16677](https://arxiv.org/pdf/2407.16677v4)

### Inferences
- **Why v6 → v7 → v8 changed little:**
  - B.L.U.S.H varies stalk position along one row, cut height and truss layout, but over a single camera/arm/crate geometry.
  - The failure region (the crate half, x ≥ 300 mm) is at the edge of the camera geometry, not outside the data's coverage. It is a resolution and viewing-angle problem: cameras 1.5x further, lines of sight crossing at 49° vs 77°, close-position spread of 5-7 mm vs 3-4 mm.
  - DemoGen and Lin both say density at already-covered configurations stops paying off. v7 and v8 added density, which predicts about zero gain.
- **The diversity that is still missing is in the near-stalk state.** Coverage of where the stalk sits relative to the open jaw, at the moment the close is decided, is narrow. Scene-level coverage is not the gap. See §2 and §8.

### Gaps
- No data-scaling study was found for SIM scripted-teacher datasets of 1-3k episodes over a single fixed scene geometry.
- 2025-26 follow-ups to Lin 2024 were not searched separately in this session.

---

## 2. Coverage of off-nominal states: DART-style noise, randomised initial states, recovery segments, how much, scripted vs human

### Takeaway
Injecting perturbations into the teacher's execution (system noise) while recording the teacher's clean corrective label is the best-supported way to widen state coverage. On robomimic Square it is worth up to about +26 points, but only up to a moderate noise level, beyond which success falls. Noise injected into the demonstrator's labels (policy noise) hurts in small datasets. Corrective data concentrated at bottleneck states (JUICER), or at critical states (SCRIM), gives larger gains per sample than global noise. **In B.L.U.S.H the DART noise is switched off exactly in the legs where the failures happen** (align, settle and close at the stalk). The near-stalk state distribution is therefore almost purely nominal, except in v7's 300 wobble episodes. ⚠️ Those wobble episodes are already a test of this idea, and they gave no measurable gain:
- v7 minus the back-offs (v6 + 300 wobble + about 80 slide-in rescues) scored 116.
- v6 scored about 116.

More near-stalk noise is therefore a **plausible but already half-tested** lever. Its value depends on whether wobble reached the offsets that actually fail (see Inferences).

### Cited Findings
- **Belkhale, Cui, Sadigh, "Data Quality in Imitation Learning" (NeurIPS 2023, older) [B, SIM].** Robomimic Square, BC-MLP, success at matched train/test noise, by system noise σs:

  | σs | 200 eps | 50 eps |
  |---|---|---|
  | 0.05 | 55.7 % | 40.0 % |
  | 0.1 | 69.0 % | 39.7 % |
  | **0.2** | **82.0 %** | **69.7 %** |
  | 0.3 | 50.7 % | 60.7 % |
  | 0.4 | 44.0 % | 36.7 % |

  - Low-noise training data generalised worst when test noise rose.
  - Too much noise leaves coverage "too sparse", so success falls after the peak.
  - Demonstrator (policy) noise "increases action divergence, especially with small datasets". System noise added on top of policy noise made the learned policy much more robust to the policy noise.
  - [ar5iv 2306.02437](https://ar5iv.labs.arxiv.org/html/2306.02437)
- **JUICER (RSS 2024) [B, SIM]: bottleneck augmentation.**
  - Method: reset the sim to labelled bottleneck states, apply random perturbations, record the reverse (corrective) path back into the bottleneck.
  - Results (5 seeds × 100 rollouts, success averages):

    | Task | DP-BC, 50 demos | Trajectory augmentation (TA) | TA + collect-and-infer |
    |---|---|---|---|
    | round_table | 18 % | 28 % | 32 % |
    | one_leg | 59 % | 64 % | 74 % |
    | lamp | 6 % | 8 % | 28 % |

  - Augmented data was only **about 8-20 % of training timesteps**.
  - Plain "state noise" was mixed: one_leg 59 → 64, round_table 18 → 12, square_table 6 → 13.
  - The authors: "improvements saturate unless more full trajectory data is available".
  - [arXiv 2404.03729](https://arxiv.org/html/2404.03729)
- **DemoGen (RSS 2025) [A, REAL]:** with an adversarial-disturbance augmentation, disturbance-resistance score was 92.3 vs 40.4 for plain synthetic demos (human expert = 100). Perturbed-state data with corrective labels is what buys robustness. — [arXiv 2502.16932](https://arxiv.org/html/2502.16932v1)
- **DART (CoRL 2017, older) [A]:**
  - REAL grasping: BC 49 % → DART 79 % (α = 3) → 72 % (α = 6).
  - Isotropic noise not sized to the policy's error performed poorly.
  - Details in the 11-29 note. — [ar5iv 1703.09327](https://ar5iv.labs.arxiv.org/html/1703.09327)
- **Scripted vs human data (ACT, RSS 2023, older) [B, SIM]:**
  - Full ACT on scripted vs human data: Cube Transfer 97 % vs 82 %, Bimanual Insertion 90 % vs 60 %.
  - The authors attribute the drop to "the stochasticity and multi-modality of human demonstrations".
  - Scripted data is easier to fit. It is not shown to give better coverage.
  - [arXiv 2304.13705](https://arxiv.org/html/2304.13705)
### Inferences
- **The candidate lever is noise at the stalk, but the wobble null result limits confidence.**
  - The project already uses DART noise, sized to about 1 cm at the jaw, but `NOISE_OFF` excludes the near-stalk legs. Belkhale and JUICER both say coverage gains come from perturbations around the states that matter, with clean corrective labels.
  - Failures: 17 of 38 close beside the stalk, and 12 cut with the stalk at the fingertips.
  - Those states (jaw open, stalk 3-10 mm off the blade line *at the moment of closing*) are very likely almost absent from the clean 1,398 episodes. This is an inference from the generator's code, not a measurement.
- **v7's 300 wobble episodes (15 % of episodes, inside JUICER's 8-20 % band) already added near-stalk off-nominal states, with no measurable gain** (v6 ≈ 116, v7 minus back-offs = 116).
  - Wobble perturbs the arm *earlier* in the approach, and then a noise-free `align_at_stalk` returns it to nominal. So the "about to close while offset" state may still be missing.
  - The code also notes that AR noise alone moved the stalk only about 2-3 mm in the jaw, which is less than the 5-10 mm offsets seen at failed closes. Wobble's added held offset may or may not have reached them.
  - A wobble null result therefore does not rule out noise *at the close*, but it lowers the prior.
- **Decide with a measurement before generating anything:** a histogram of the stalk-in-jaw offset at the end of `align_at_stalk` and at the start of `close_cut`, per dataset (v6 clean, v7 wobble), split near/crate half.
  - **If the wobble data already covers 5-10 mm offsets at the close in the crate half, data coverage there is not the bottleneck.** Skip block F of the v9 plan and look at camera geometry and the model side.
- **How much noise:** Belkhale's peak was a moderate level, with a sharp fall beyond it. JUICER needed only 8-20 % of timesteps.
  - Start with stalk-leg noise of about 2-5 mm at the jaw, about a third of the carry-phase 1 cm.
  - Apply it in about 30-50 % of new episodes.
  - Sweep two levels rather than guessing one.
- **Labels must stay consistent under noise.** Belkhale's policy-noise result is the warning. Noise must perturb the executed command, not the label. The teacher's label from a perturbed near-stalk state must be one deterministic rule, e.g. "re-centre the stalk, then close", with no back-off below a clear threshold (§3).
- ⚠️ **Noise at the close can teach the failure itself.** If noise is still live when the teacher's plan reaches `close_cut`, the recorded label says "close" while the jaw is offset. That is exactly the failing behaviour, now with a teacher label on it.
  - The generator's own comment explains why the near-stalk legs are noise-free: "the arm must come back onto the stalk undisturbed".
  - So any near-stalk noise must **fade to zero before `close_cut`**.
  - The teacher must then **re-aim from the arm's real state** and not close until the stalk is within the cut tolerance.
  - Verify on replays: noisy episodes must have a close-time stalk offset no larger than clean ones.

### Gaps
- Search snippets attribute the claim that MimicGen-style generators "do not guarantee sufficient coverage of failure modes or recovery behaviors" to a paper called ExpertGen. That paper was not located: the URL found, 2512.16861, is ReinforceGen. Treat the claim as unsourced [D].
- No paper gives the optimal noise level for a cutting or pinching close with 1-cm tolerance. The 2-5 mm figure is a guess from Belkhale's "moderate" peak and the project's own 3-7 mm spread.
- JUICER does not report perturbation magnitudes numerically.

---

## 3. Consistency and multimodality: what conflicting labels for similar states do to ACT/CVAE, diffusion and regression policies

### Takeaway
More consistent actions for the same state raise success. State diversity bought with inconsistent labels lowers it. ACT's CVAE copes with multimodal human data during training, but at inference ACT uses the prior mean latent. Two label modes at one visual state (go in / back off) can therefore come out as a compromise, which here is hesitation. Expressive models (diffusion, flow) can represent both modes but still pick by sampling, so neither family is safe when the modes are not separated by a visible state difference. v7's back-off rescues are a textbook case: one visible state, conflicting labels at 2.5:1.

### Cited Findings
- **Belkhale et al. (NeurIPS 2023, older) [B, SIM], robomimic human subsets on Square:**

  | Subset | Success | Action variance | Horizon |
  |---|---|---|---|
  | PH (n = 200) | 58 % | 0.073 | 150 |
  | "Better" (n = 100) | 36 % | 0.062 | 190 |
  | "Okay" (n = 100) | 12 % | 0.099 | 250 |
  | "Worse" (n = 100) | 2 % | 0.061 | 350 |

  - Can: 96 / 56 / 40 / 22.
  - "Making actions more consistent tends to increase policy success". State diversity was **not** correlated with success.
  - The "Worse" set had *low* single-step variance yet failed. The authors attribute this to multimodal strategies (grasping different parts of the nut) that a per-step variance metric misses.
  - [ar5iv 2306.02437](https://ar5iv.labs.arxiv.org/html/2306.02437)
- **ACT (RSS 2023, older) [B, SIM]:**
  - Removing the CVAE objective left scripted-data success about unchanged, but dropped human-data success **from 35.3 % to 2 %**.
  - "Given the same observation, a human can use different trajectories."
  - The CVAE only matters when labels are multimodal. [arXiv 2304.13705](https://arxiv.org/html/2304.13705)
  - ACT sets z to the prior mean (zero) at test time. This is from the paper's method section, not re-read in this session [D-level for this session].
- **CUPID (CoRL 2025) [A]: conflicting strategies.**
  - TuckBox (REAL): the dataset had sliding and pick-and-place demos at 2:1. The base policy only slid, and failed under a mass shift.
  - Rebalancing toward pick-and-place took success from 0 % to 84-88 %.
  - Quality-score filters (DemInf, CUPID-Quality) went the wrong way: they judged the higher-variance minority strategy as low quality.
  - So **the majority label at a state wins, whatever it is**, and variance-based quality scores can't tell a useful minority from noise.
  - [arXiv 2506.19121](https://arxiv.org/html/2506.19121v2)
- **robomimic MH < PH (CoRL 2021, older) [B]:** mixed-operator data with fewer consistent strategies underperforms. See the 11-29 note §6. — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)

### Inferences
- **The back-off episodes match the conflicting-label mechanism.**
  - v7's 211 back-off rescues and the clean demos share one visual state: jaw open 1-4 cm short of the stalk.
  - They label it in opposite directions, at about 2.5:1 among rescues, but rescues are only 15 % of episodes. The *dataset-wide* conflict ratio therefore depends on how many clean-demo frames sit at the same state. It was never measured.
  - With z = 0 at inference, ACT outputs something between the modes. That fits "parks about 2 cm short" and v7 hesitating at n25 (45 never-closed scenes vs 6 without the back-offs; report, step 1).
  - This is strong circumstantial evidence for the mechanism. That the back-offs explain the net *success* change is still unproven: at 100 steps per plan, removing them changed nothing measurable (122 vs 116, p 0.55).
- **The v8 rescues probably injected a different inconsistency.**
  - The hand-over jump means the first labels of 71 % of rescues command a 5+ joint-unit step from where the arm stands: labels inconsistent with the state.
  - About 4 in 10 rescues in a replay draw the jaw ≥ 1 cm away first.
  - The laptop v8 run lost in the crate half, at the cut (25 vs 9 lost-at-cut scenes vs step 1). The T4 run of the same data, however, is level with v7 (118 vs 122). So this loss cannot be pinned on the data; it may be training-run variance.
  - Both effects add label noise at the bottleneck. Their measured cost is unknown.
- **The clean teacher may also be multimodal at the stalk.** It retries with different approach angles, neighbour modes and stalk tilts (`next_plan`), and it draws cut points and routes afresh.
  - Check: bin near-stalk states by jaw-stalk offset and compute the action variance and the sign of the approach-axis velocity per bin (the Belkhale metric).
  - If some bins hold both "advance" and "hold/retreat" labels, make the teacher deterministic there.

### Gaps
- No paper measures hesitation (time-to-commit) as a function of the conflict ratio for ACT specifically.
- How diffusion/flow policies behave on the same back-off-vs-go-in conflict was not found measured. RaC used flow matching with recover-then-correct data and saw gains (§5), but its recovery states are visually distinct failure states.

---

## 4. Data curation and attribution: DemInf, CUPID, DataMIL, Demo-SCORE, criticality scoring, with reported gains

### Takeaway
Curation by *effect on closed-loop success* (CUPID influence functions; DataMIL datamodels) beats curation by *demo quality* (DemInf mutual information, variance scores) whenever the harm comes from a strategy or a spurious correlate rather than sloppiness. Reported gains:
- About 5-10 % on robomimic (DemInf).
- Up to +40 points on REAL tasks with a strategy conflict (CUPID).
- +20-32 points from criticality weighting (SCRIM, REAL, preprint).

Cost is about one extra training run (CUPID) to several (DataMIL). For B.L.U.S.H, whose teacher is consistent by construction, the most relevant tools are CUPID-style attribution of the DAgger/wobble groups, and criticality weighting.

### Cited Findings
- **CUPID (CoRL 2025, PMLR 305) [A]:**
  - Method: influence of each demo on expected return, estimated from rollouts (m = 100 SIM, 25 REAL).
  - **SIM:** on robomimic Transport MH, it beat the official diffusion policy with **under 33 % of the 300 demos**. Lift MH needed only about 15 % of its data. On Square MH, removing almost any demo hurt.
  - **REAL (Franka, 25 rollouts):**
    - Figure-8: +38 % on average.
    - TuckBox: 0 → 84-88 % (strategy rebalancing).
    - Bookshelf: 44 → 84 % (removing a spurious "white background → pull horizontally" correlate). DemInf and quality filters gave "negligible gains" there.
  - It can curate from failure rollouts alone.
  - Cost: about one training run.
  - Limitations: choosing k is open; REINFORCE estimates are noisy with few rollouts; greedy top-k ignores interactions.
  - [arXiv 2506.19121](https://arxiv.org/html/2506.19121v2); [PMLR](https://proceedings.mlr.press/v305/agia25a.html)
- **DemInf, "Robot Data Curation with Mutual Information Estimators" (arXiv 2025; venue not verified) [D for numbers]:**
  - Scores each demo by its contribution to state-action mutual information, using VAE embeddings and a k-NN estimator, stable at 50-300 demos.
  - Reported 5-10 % improvement on robomimic plus REAL ALOHA (abstract snippet).
  - [arXiv 2502.08623](https://arxiv.org/html/2502.08623v3)
- **DataMIL (ICLR 2026) [D for numbers]:**
  - Datamodels with a surrogate loss on task data, to avoid rollouts. Tested on 60+ SIM/REAL tasks, including selection from Open X-Embodiment.
  - The authors: estimating datamodels costs "several times higher than training a policy on all data".
  - [arXiv 2505.09603](https://arxiv.org/abs/2505.09603); [project](https://robin-lab.cs.utexas.edu/datamodels4imitation/)
- **SCRIM, "Where Small Mistakes Matter: Quantifying State Criticality for IL" (arXiv 2026 preprint) [C]:**
  - Method: criticality = worst-case value drop under a bounded adversarial action perturbation (SAC adversary on a frozen BC policy). It is used as per-sample BC loss weights or as a sampler.
  - **SIM:** StackCube 68 → about 91 %, TurnFaucet 39 → about 47 %, about equal on PegInsertion.
  - **REAL (π0.5, Franka, 25 rollouts):**
    - StackCube 56 → 76 % (70 demos).
    - TapeHang 56 → 88 % (100 demos).
    - The adversary needed about 50-150 rollouts.
  - A 25 % criticality-selected subset matched or beat uniform BC on the full data.
  - Most critical phases: **alignment just before grasping and before placement**, and contact timing. Distance-to-object heuristics peaked elsewhere.
  - Limitations: it can only reweight existing behaviour, not add missing recoveries. Gains are small if the base policy is already accurate at critical states.
  - [arXiv 2610.17709](https://arxiv.org/html/2610.17709)
- **Demo-SCORE (2025) [D]:** learns a success classifier from rollouts to filter demos. CUPID reports it "relatively ineffective in mixed-quality regimes", and it blamed the wrong correlate on Bookshelf. — [CUPID](https://arxiv.org/html/2506.19121v2)
- **"Quality over Quantity" (QoQ, arXiv 2026) [D]:** influence-function curation; notes that naive influence functions give noisy signals on robot demos. — [arXiv 2603.09056](https://arxiv.org/pdf/2603.09056)

### Inferences
- **Most of these tools target human-data sloppiness.** B.L.U.S.H's clean teacher is unlikely to have it. The live questions are group-level: did the wobble, DAgger-backoff and DAgger-slide-in groups help or hurt, and in which half of the row?
- **Group ablation is the cheap, already-proven tool here.** Step 1 (v7 minus back-offs) is one; its cost is one training run per group. CUPID's per-demo influence costs about one training run plus 200 rollouts, and could flag which v8 rescues drive the crate-half cut losses.
- **SCRIM's finding fits B.L.U.S.H exactly:** alignment before the grasp is the most critical phase. Its weighting needs only a sim adversary, which the project has for free. This is a preprint, so treat the size of the gain as unconfirmed.

### Gaps
- No curation paper uses ACT. CUPID and SCRIM were tested on diffusion policies and π0.5.
- Exact CUPID SIM numbers per task are only in figures and were not extracted.
- DemInf and DataMIL numbers were not read on the page.

---

## 5. Mixing correction data into base data: ratios, weighting (IWR), how many intervention samples matter, dilution and confusion risk

### Takeaway
Intervention data helps when it is up-weighted, collected under the deployed policy's own state distribution, and structured so the label is unambiguous:
- IWR rebalances intervention and non-intervention samples to 1:1.
- RaC enforces recover-then-correct, ends the episode after the intervention, and keeps a recovery-to-correction ratio of about 1:1-1:2.

In IWR's ablation, unweighted pooling still beat the base policy clearly (74.7 vs 58.0), but only matched adding full demos (76.7); the 1:1 weighting added about 12 more points. B.L.U.S.H's v7 and v8 rescues were unweighted, recorded at a different execution interval (25) from the one evaluated (100), and in v8 began with a command jump. All three are known ways for intervention data to be wasted or harmful.

### Cited Findings
- **IWR, "Human-in-the-Loop Imitation Learning using Remote Teleoperation" (2020, older) [B, SIM]:**
  - Weighting: q(s,a) ∝ α·ρ_I + ρ_R with α = |D_R|/|D_I|, so intervention and non-intervention samples are **drawn 1:1** (equal-size batches).
  - Threading (30 initial demos, 3 rounds, each adding interventions up to about 33 % of the initial sample count):

    | Method | Success |
    |---|---|
    | **IWR** | **87.3 ± 5.0** |
    | Full demos | 76.7 |
    | HG-DAgger | 75.3 |
    | IWR without balancing | 74.7 |
    | Base | 58.0 |

  - Coffee Machine: IWR 87.5 vs HG-DAgger 69.6.
  - IWR trained on HG-DAgger's own final dataset scored 81.3 vs 75.3: same data, weighting alone gave +6.
  - [ar5iv 2012.06733](https://ar5iv.arxiv.org/html/2012.06733)
- **Sirius (RSS 2023, older) [D for numbers]:** weights human interventions high and the robot segments just before an intervention low. Reported +8 % SIM and +27 % REAL over prior SOTA. — [arXiv 2211.08416](https://arxiv.org/abs/2211.08416)
- **RaC (arXiv 2025, preprint) [C]:**
  - Rule 1: each takeover first *recovers* to a familiar in-distribution state, then *corrects* (finishes the sub-task).
  - Rule 2: end the episode after the intervention.
  - Results: success scales linearly with recovery maneuvers at test time. **About 10x less data than prior SOTA** on shirt hanging (78.3 % with about 5 h vs ALOHA Unleashed's 75 % with about 89 h). More steeply than HG-DAgger and than batched full demos.
  - Ratios: RaC keeps recovery:correction at about 1:1-1:2, against **1:3 to 1:10 for HG-DAgger-style data**, which is "heavily skewed toward correction frames, with recovery scarce".
  - Dropping Rule 2 hurt scaling more than dropping Rule 1.
  - Policy: flow-matching MM-DiT, chunk 60, **replanning every 0.5 s** (half of each chunk executed), ResNet-18 in sim; 60 REAL / 100 SIM trials.
  - [arXiv 2509.07953](https://arxiv.org/html/2509.07953v1)
- **DAgger (AISTATS 2011, older):** the theory requires labels on states visited by the *policy being deployed*. Data from a differently-executed policy does not carry the guarantee. — [arXiv 1011.0686](https://arxiv.org/abs/1011.0686)

### Inferences
- **Why 600 then 336 targeted episodes gave about zero net gain.** A ranked list of causes; the first is a certainty, the rest are likely:
  1. **The evaluation cannot see small gains.**
     - Scene sampling: at n = 200, p ≈ 0.6, the SE of a difference between two versions is about 10 scenes. 116 vs 122 is about 0.6 SE (report: paired p 0.58).
     - Training runs: on top of that, **two training runs of the same v8 data scored 99 and 118** (laptop 20k vs T4 35k).
     - The laptop v8's "shown worse than v7" (p 0.01) is a statement about *that run*, not about the v8 *data*: the T4 run of the same data is level with v7 (p 0.73).
     - So "about zero net gain" really means "no data change has yet been shown to matter in either direction". Any effect smaller than about 15-20 scenes is invisible with one seed per arm. See `chunking_gripper_evaluation.md` Q6.
  2. **Dilution (a likely partial cause).**
     - 300 rescues in 1,998 episodes is 15 % of episodes. Only the teacher's part of each rescue was recorded, so the frames at the decisive state (jaw open within 2 cm, last plan before the close) are a few percent of all training windows at most. This is an estimate; count them.
     - IWR's rounds added about 33 % of the initial sample count each, more than B.L.U.S.H's share. Unweighted pooling there still helped over base, but no more than adding full demos, and 1:1 weighting added about 12 points. So weighting is a plausible missing ingredient. IWR does not show that unweighted data is wasted.
  3. **Conflicting labels.** The v7 back-offs at 2.5:1 (§3). RaC's own recover-first rule works because its recovery starts from a visibly failed state and its flow policy replans every 0.5 s. B.L.U.S.H's back-offs started from a state that clean demos label "go in".
  4. **Off-policy collection.** Both rescue rounds ran the policy at 25 steps per plan, but it is scored at 100. The states where the rescues begin are those of a different closed-loop system from the one evaluated. That fits v8 helping at n25 on hesitation (3 never-close) while hurting at n100.
  5. **The v8 hand-over jump.** 71 % of rescues start with a 5+ joint-unit command step. That is a label inconsistent with the visible state, at the bottleneck. Its effect can't be separated from training-run variance (99 vs 118 on the same data).
  6. **Data can't fix a perception ceiling.** The crate-half spread (5-7 mm) may come from camera geometry (§7) as well as data. Rescues teach what to do once the error is visible, but at 0.44 m and a 49° baseline it may not be visible when the plan is made.
- **Recipe for any future correction round:**
  - Collect it at the evaluated execution setting.
  - Start the teacher label from the arm's actual state, with no jump.
  - Use one label rule per visible state.
  - Weight or sample it to about 1:1 against base frames in the decisive window.
  - End the episode a short time after the correction succeeds (RaC Rule 2): keep the cut, the lift and about 1 s of carry, so these episodes don't flood the carry phase.

### Gaps
- No paper studies intervention data for ACT with 100-step open-loop chunks.
- No paper reports an explicit "dose-response" (number of intervention frames → success) for single-task sim BC. RaC's linear scaling concerns recovery counts at test time, not dataset fraction.

---

## 6. Synthetic demonstration generation (MimicGen, SkillMimicGen, DexMimicGen, DemoGen): gains, failure modes, relevance with a scripted teacher

### Takeaway
These generators turn a few human demos into thousands by transforming object-centric segments to new scene configurations. Their gains are about spatial and configuration coverage, and their known weaknesses are failure/recovery coverage and precision segments. B.L.U.S.H already has a perfect generator: a scripted sim teacher that can be reset anywhere. The useful ideas to borrow are narrower:
- DemoGen's disturbance augmentation.
- JUICER's bottleneck resets.
- MimicGen's own finding that low generation keep-rates still give good policies.

### Cited Findings
- **MimicGen (CoRL 2023, older) [D for numbers here]:** keeps only successful generated attempts. Gear Assembly data-generation rates were 46.9 % / 8.2 % / 7.1 % (D0/D1/D2), while policy success was 92.7 % / 76.0 % / 64.0%. A low keep-rate did not prevent good policies. — numbers via [SkillMimicGen arXiv 2410.18907](https://arxiv.org/pdf/2410.18907); [MimicGen](https://ar5iv.labs.arxiv.org/html/2310.17596)
- **SkillMimicGen (CoRL 2024) [D]:**
  - Higher generation rates than MimicGen, "substantial in simulation".
  - **Initiation augmentation** (noise on motion-planner targets) sharply cut generation rates, i.e. aggressive start-state noise makes many generated attempts fail and be discarded.
  - [arXiv 2410.18907](https://arxiv.org/pdf/2410.18907); [PMLR](https://proceedings.mlr.press/v270/garrett25a.html)
- **DemoGen (RSS 2025) [A]:**
  - SIM, 1 source demo: 88 % mean success vs 13 % source-only; 10 human demos gave 68 %, 25 gave 91 %.
  - REAL, 8 tasks, 3 source demos: 74.6 % vs 11.0 %.
  - Gains were smaller on precision tasks: Dex-Drill 55.6 %, Dex-Coffee 40 %.
  - Contact-rich segments are moved rigidly with the object, not re-planned.
  - Main failure: viewpoint mismatch of synthesised observations, which grows with distance from the source.
  - [arXiv 2502.16932](https://arxiv.org/html/2502.16932v1)
- **Failure coverage:** ReinforceGen (arXiv preprint) addresses the open-loop, offline-only nature of these generators by adding RL. A search summary reports 80 % success on all Robosuite tasks at the highest reset range [D]. — [arXiv 2512.16861](https://arxiv.org/html/2512.16861v1). The related "no failure/recovery coverage" critique has no located source (§2 Gaps).

### Inferences
- **Generator choice:** for B.L.U.S.H, a MimicGen-style generator adds nothing over the teacher; the teacher re-plans for real. Its rendering is exact, so DemoGen's viewpoint-mismatch problem does not arise.
- **Real lessons to borrow:**
  1. Generate *from mid-episode reset states* at the bottleneck (JUICER/DemoGen disturbance style), not only from scene starts.
  2. Keep-rate is not quality. Discard filters that drop near-stalk-noisy episodes are fine, but log what is dropped so the filter doesn't silently remove the hard far-half cases (a selection-bias trap).

### Gaps
- No DexMimicGen numbers were gathered; it was judged low-relevance for a single 6-DoF arm.
- No direct SkillMimicGen vs MimicGen table was read.

---

## 7. Visual and physics domain randomisation: train/eval mismatch, photometric vs geometric

### Takeaway
Across SIM and REAL, geometric factors (camera pose, object/table position) cause the largest generalisation gaps, and photometric factors (lighting, background, distractors) the smallest. On REAL success: camera pose 45.8 %, table texture 52.8 %, lighting 83.3 %, background 88.9 %, against 91.7 % unshifted. Random crop helps spatial factors; photometric distortion helps texture factors. B.L.U.S.H evaluates with DR off (confirmed), and the current generator records teacher data with `--no-dr`. v6's own command was not found, so if that holds there is no train/eval mismatch now. DR is a sim-to-real investment, not a lever for the current 200-scene score.

### Cited Findings
- **Xie et al. (ICRA 2024) [A]:**
  - REAL generalisation under each single shift (91.7 % with no shift):

    | Shift | Success |
    |---|---|
    | Camera pose | 45.8 % |
    | Table texture | 52.8 % |
    | Distractors | 80.6 % |
    | Lighting | 83.3 % |
    | Background | 88.9 % |

  - SIM: table texture and camera position are hardest; lighting and distractors are easier.
  - Most factor pairs don't compound.
  - Crop augmentation helped camera pose and, unexpectedly, table texture (REAL). In SIM, photometric distortion helped texture factors.
  - The gap grows with the randomisation range (§1).
  - [arXiv 2307.03659](https://arxiv.org/html/2307.03659v1)
- **MimicLabs (ICLR 2025) [B]:** camera pose and spatial arrangement are the diversity axes that matter most. — [arXiv 2506.13536](https://arxiv.org/html/2506.13536v1)
- **robomimic (older) [B]:** removing crop/shift augmentation cost 35-47 % relative. See the 11-29 note §4. — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)

### Inferences
- **Keep DR off for v9.**
  - Evaluation is DR-off, so training with DR on would spend capacity on variation never tested. There is no published evidence that it improves same-distribution precision.
  - ColorJitter already covers mild photometric variation.
  - **Turn camera-pose jitter on before any real-arm work.** It is the largest real-world gap, and `sim/randomize.py` already has ±1 cm / ±2° for the mast.
- **Physics randomisation at the stalk is a different matter.** Per Belkhale, randomising stalk stiffness, truss mass and pedicel stiffness at moderate levels (already in `randomize.py`) is *system noise*. It widens the near-stalk state distribution with clean labels, which may help even under DR-off evaluation.
  - This is a cheap ablation: 300 episodes with physics-only DR, visual DR off. Weak evidence.
- **Geometric diversity is the axis the crate half lacks, and it is fixed by the rig.**
  - The data can add more distinct stalk positions and approach angles in x ≥ 300 mm.
  - It can't add camera resolution there. If the crate-half 3D estimate is ambiguous from 0.44 m at a 49° baseline, data alone may plateau.
  - The report already lists a crate-end camera as a rig decision. Lin, MimicLabs and Xie all say camera geometry dominates.

### Gaps
- No study was found that varies DR on vs off in *training* and evaluates on a DR-off set, for precision manipulation.
- Physics-only DR effects on BC precision tasks were not found measured.

---

## 8. Phase balance: should rare critical phases (the last mm before the close) be over-sampled or weighted?

### Takeaway
Probably yes, though the evidence is moderate: it is either a preprint or SIM-only.
- SCRIM (preprint) gets +8 to +32 points by weighting BC loss by state criticality, and finds pre-grasp alignment the most critical phase.
- JUICER's bottleneck trajectory augmentation alone (8-20 % of timesteps) gave **+2 to +10 points**: one_leg 59 → 64, round_table 18 → 28, lamp 6 → 8, square_table 6 → 9. The larger gains, up to +22, came only when it was combined with collect-and-infer, i.e. adding the policy's own successful rollouts.
- IWR's 1:1 up-weighting of intervention samples beat unweighted pooling by about 12 points (one SIM task).

In B.L.U.S.H the decisive window, the last plan before the close with the jaw 2-4 cm out, is a small fraction of each roughly 20-30 s episode. Uniform frame sampling under-trains it.

### Cited Findings
- **SCRIM [C]:** StackCube 68 → about 91 % (SIM); 56 → 76 % and 56 → 88 % (REAL). Most critical: "alignment just before grasping … and before placement". It "cannot discover missing strategies or recovery behaviors". — [arXiv 2610.17709](https://arxiv.org/html/2610.17709)
- **JUICER [B]:** bottleneck-focused augmentation of 8-20 % of timesteps.
  - Augmentation alone gained +2 to +10 (one_leg 59 → 64 %, lamp 6 → 8 %).
  - Combined with collect-and-infer: one_leg 74 %, lamp 28 %.
  - [arXiv 2404.03729](https://arxiv.org/html/2404.03729)
- **IWR [B]:** 1:1 rebalancing gave 87.3 vs 74.7 without balancing (Threading). — [ar5iv 2012.06733](https://ar5iv.arxiv.org/html/2012.06733)
- **Codevilla 2019 (older) [B]:** unbalanced data makes more data saturate or hurt. Balancing by condition is recommended. See the 11-29 note §6. — [ar5iv 1904.08980](https://ar5iv.labs.arxiv.org/html/1904.08980)

### Inferences
- **Project measurements that point at this window:** success is 73 % when the last look was under 2 cm away, against 29 % beyond 4.5 cm. The close is decided about 1.4 s, or about 40 frames, before it happens.
- **Two data-side levers (sampler weights are data-side, not model changes):**
  - **(a) More examples there:** near-stalk noise (§2) plus bottleneck resets.
  - **(b) Over-sample windows whose start frame is within, e.g., 4 cm of the stalk with the jaw open,** at about 3-4x. That brings them to about 25-35 % of sampled training windows, between JUICER's 8-20 % and IWR's 50 %.
- **Watch the cost.** Over-weighting narrows carry/release coverage. After the cut, B.L.U.S.H rarely fails (4 later losses in 100), so there is slack. Track carry/release failures as a guard metric.

### Gaps
- No paper tests phase weighting with ACT's 100-step chunks. A window that starts 4 cm out also supervises the following 100 actions, which include the close, so the right weighting unit (start frame vs chunk content) is untested.
- No evidence was found on the best over-sampling factor; 3-4x is a judgment call.

### v9 dataset plan (inference from all of the above; nothing is recorded or trained without K7's go)

**Principles:**
- **Fewer conflicting labels.** One label rule per visible state.
- **More coverage where the failures are.** Noise and resets near the stalk, weighted toward the crate half.
- **Collection under the evaluated regime.**
- **Up-weight the decisive window.**
- **Measure before and after.**

**Step 0: measure the existing datasets (no training, minutes of CPU).**
1. Per dataset (v6 clean, v7 wobble, v7 rescues, v8 rescues), a histogram of the stalk offset in the open jaw at the start of `close_cut`, and over `align_at_stalk`, split near/crate half.
   - Expected: the clean v6 distribution is narrow (about 1-3 mm).
   - **Gate for block F:** if the v7 wobble episodes already reach 5-10 mm offsets near the close in the crate half, block F is redundant. Wobble gave no gain, so in that case drop F and treat the crate half as a perception or model limit.
2. Belkhale action-consistency check: for frames with the jaw open within 4 cm of the stalk, bin by offset. Per bin, take the share of labels with positive approach-axis velocity. Any bin with a mixed sign is a conflict (clean data included, given retries and approach modes).
3. The fraction of all training windows whose start frame is in that near-stalk band.

**Composition:**

| Block | Episodes | Source | Why |
|---|---|---|---|
| A. Clean base | 1,398 (keep v6) | existing | consistent nominal behaviour; v6 ≈ v7 ≈ v7-minus-backoffs within noise |
| B. v7 wobble | 300 (keep) | existing | the only current near-stalk off-nominal states with clean labels |
| C. v7 rescues that slide in | whatever remains after the exclude list (80 by the hand-over table, 66 if 234 were excluded): keep, or drop | existing | consistent labels, but off-regime (n25); drop if step-0 check 2 shows they conflict |
| D. v7 back-off rescues | **drop** (the 234 in `sim/v8_exclude_episodes.json`; the report's table counts 211 back-offs + 9 re-plans) | — | conflicting labels (§3) |
| E. v8 rescues | **drop by default** (336 per the brief; 313 per the report) | — | **not because v8 scored worse** (same data: 99 one run, 118 another, p 0.73 vs v7). Dropped for known defects: the hand-over jump (inconsistent first labels) and collection at n25 while evaluating at n100. Re-include only if re-recorded without both defects |
| F. **New: near-stalk DART**, full episodes (**only if the step-0 gate passes**) | **600** | teacher; AR noise in `align_at_stalk` / `settle_at_stalk` at about 2-5 mm at the jaw (two arms: 300 at about 2.5 mm, 300 at about 5 mm), **faded to zero before `close_cut`**, with the closed-loop teacher re-aiming from the real state and closing only within the cut tolerance; `slide_in` raised from 0.5 to 1.0 | coverage of the decisive state with clean labels (§2). Differs from v7 wobble: the perturbation reaches the last leg before the close, not an earlier leg followed by a noise-free realignment |
| G. **New: bottleneck resets** (JUICER-style) | **400 short segments** | reset from saved teacher states at the end of `slide_in`; perturb the jaw ±3-10 mm lateral / ±5° about the stalk; teacher re-centres and closes; end about 1 s after the lift (RaC Rule 2) | dense, cheap coverage of the last cm; short episodes don't flood the carry phase |

- **Totals:** with F, about 2,700-2,800 episodes in all, of which **about 1,000 are new**. Without F (the gate fails), about 2,100-2,200, of which 400 are new. At tens of kept episodes per hour per CPU job, that is roughly 25-40 CPU-job-hours; block G's short segments are cheaper.
- **Row split for F and G:** **about 65 % of targets at x ≥ 300 mm** (the crate half), against about 50 % today. Set `BALANCE_MAX_SHARE` per bin rather than an equal cap, or bias the scene draw.
- **Teacher label rule, F and G:** a single deterministic rule from the arm's *actual* state: "if the stalk is inside the jaw mouth, re-centre along the shortest path and close; back off only if the stalk is outside the jaw mouth or touching a finger".
  - The boundary must be visible from the cameras, so the two labels never share a visual state.
  - The teacher's first command must start at the arm's position (no hand-over jump).
- **Sampling weights (LeRobot sampler, data-side):** windows whose start frame has the jaw open within 4 cm of the stalk drawn at 3x. Blocks F and G together drawn at about 1:1 against A+B within that band (the IWR analogue). Everything else uniform.
- **DR:** visual DR stays off (matches evaluation); ColorJitter stays. Optional sub-ablation: physics-only DR in half of block F.
- **If a further DAgger round is ever run:**
  - Record at **100 actions per plan**, the evaluated setting.
  - Use the straight takeover with no jump.
  - Keep only rescues that slide in.
  - End about 1 s after the lift.

**Ablation order.** Each arm is scored on both held-out lists (200 scenes), paired against v7 20k.
- **Train at least 2 seeds per arm, with the same recipe and hardware.** The same v8 data gave 99 and 118, so one run per arm cannot separate a data effect from run-to-run variance.
- Compare the mean of the seeds. Anything under about 15 scenes is not a result.

The arms:
1. v9-core = A + B + G, uniform sampling. G is the cheapest and the most different from anything already tried.
2. (1) with the near-stalk sampler weights.
3. (2) + F, only if the step-0 gate passed.
4. Only if (3) gains: the 2.5 mm vs 5 mm noise arms, split out.

**Stop rule:** if (1)-(3) all land within ±15 of v7 (seed means) and the crate half stays near 40 %, the data is not the limiting factor in the crate half. Move the budget to the camera geometry, a rig decision (§7), and to the model/execution side covered by the other notes.
