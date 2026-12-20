# Self-improvement loops: robot policies that learn from their own failures

Researched 2026-12-09; most recent first; "preprint" = arXiv only; numbers are the authors' own; quotation marks mark wording as returned by search/fetch tools from the paper or its page; only the quotes from arXiv 2610.05151 were checked against the full paper text; "fetch summary" = paraphrase by the fetch tool.

## 1. Interactive imitation learning from interventions and failures (HG-DAgger, Sirius, CR-DAgger, negative data, DAgger for chunked policies). Why does DAgger sometimes not help?

### Takeaway
Intervention data helps most when the correction stays close to what the policy was already doing (delta/residual corrections, short local recoveries, quality-weighted windows) and hurts or does nothing when it is a full takeover with a different strategy, when it is a small fraction of a large dataset, or when failures are mixed in as if they were demonstrations. Several 2025-2026 papers name exactly the B.L.U.S.H symptoms: takeover rescues shift the data distribution, retraining on a small correction set "changes little", and demonstrations that contain errors or inconsistent strategies teach the policy to repeat them.

### Cited Findings

**Recursive Self-Improvement through Local Recovery Supervision (Beihang University, arXiv 2610.05151, Oct 2026, preprint, "preliminary")**
- Loop per round: an offline auditor finds unresolved failures in the current policy's rollouts using coarse and dense temporal evidence; picks 0-3 "entry" states per failure event; a fixed tool-using multimodal agent acts as teacher and generates recovery actions; the frozen student is then run from the teacher's endpoint, and if it cannot continue the system restores the endpoint and extends the teacher demonstration; finally each executed teacher action is graded (q in {0, .25, .5, .75, 1}) and only maximal continuous high-quality intervals (at least 5 actions) become training windows, mixed with the original data — [arXiv 2610.05151](https://arxiv.org/pdf/2610.05151)
- Key design point for chunked policies: "For joint action-chunk prediction, validity also controls future action positions supplied as model input, in addition to the supervised loss"; "actions on student test branches never become imitation targets" — [arXiv 2610.05151](https://arxiv.org/pdf/2610.05151)
- On retreats: "a necessary retreat after a poor approach can be useful even when the approach should be excluded"; every teacher action is recorded "including retreats and realignment" but only graded-good intervals are imitated — [arXiv 2610.05151](https://arxiv.org/pdf/2610.05151)
- Results, one round only: the paper states "Each comparison covers one student update, rather than a complete multi-round evaluation" and that "multi-round improvement ... [is] not established by the present experiments" — [arXiv 2610.05151](https://arxiv.org/pdf/2610.05151)
- π0 on a custom LIBERO-Goal split: audit of the frozen policy on 300 training scenes gave 233 successes / 67 failures; the teacher produced 27 accepted paths (3,974 actions); after grading (threshold 0.75, min run 5) 2,095 teacher actions in 114 runs → 1,639 windows of 5-50 actions = 4.14% of training anchors and 1.49% of valid targets, no oversampling. Matched 2,000 extra updates: source 77/100, original-data continuation 78/100, recovery-augmented 88/100. Per task: 5 improved, 4 unchanged, 1 declined; 18 failures fixed but 8 successes lost; McNemar p = 0.0755 (not significant at 0.05), one seed, validation scenes also used to pick the source checkpoint. The student "predicts 50 actions, executes five, and then replans" — [arXiv 2610.05151](https://arxiv.org/pdf/2610.05151)
- BC-RNN on robomimic Can: 26 recovery segments (2,547 labels, from 9 failed rollouts) added to 5,650 original labels; source 91/130, original continuation 102/130, recovery continuation 112/130 (+7.69 points); 16 failures fixed, 6 successes lost. "Failed student actions and subsequent student-check actions are excluded from the targets" — [arXiv 2610.05151](https://arxiv.org/pdf/2610.05151)

**Policy-Calibrated DAgger (arXiv 2609.30462, Sept 2026, preprint)**
- Adds noise calibrated to the policy's own predicted action spread to data collected during DAgger iterations, and extends partial denoising to action chunking; reports beating BC and HG-DAgger on success rate and matching the best hindsight noise level without an expert-in-the-loop sweep. Exact numbers not retrieved — [arXiv 2609.30462](https://arxiv.org/pdf/2609.30462) (search-result summary only; full text not read)
- It builds on DART (2017), which injects noise into the supervisor's controls during collection so the demos cover the learner's likely errors — [DART arXiv 1703.09327](https://arxiv.org/pdf/1703.09327)

**CARF: failure-guided flow matching (UC Berkeley, [arXiv 2609.21982](https://arxiv.org/abs/2609.21982), Sept 2026, preprint; numbers below read via the alphaXiv page, which also carries third-party summary text)**
- Scores each action chunk of a failed trajectory by the change in predicted task progress (progress scorer trained on successes + gripper-state perturbations). High-score failure chunks are "attracted" (imitated), low-score chunks are "repelled" (bounded loss that pushes predictions away only while error is below a reference), intermediate chunks excluded — [alphaXiv 2609.21982](https://www.alphaxiv.org/abs/2609.21982)
- Real-world mug hanging, 20 rollouts, 100 successes + 26 failures: CARF 0.85, positive-only 0.70, negative-only 0.60, success-only IL 0.50 — [alphaXiv 2609.21982](https://www.alphaxiv.org/abs/2609.21982)
- Adding all failure trajectories as if they were demonstrations "lowers performance below success-only imitation learning on every task" (exact numbers only in a table not read) — [alphaXiv 2609.21982](https://www.alphaxiv.org/abs/2609.21982)
- Related: "Correct Robots Before They Make Mistakes" (PHIL, arXiv 2611.05667, preprint) notes that in HG-DAgger's BC objective "rejected base-policy predictions do not serve as negative targets" — [arXiv 2611.05667](https://arxiv.org/pdf/2611.05667) (search snippet)

**Compliant Residual DAgger, CR-DAgger (Stanford et al., NeurIPS 2025)**
- Human pushes on a compliant handle while the policy keeps running, so the correction is a delta on top of the policy's action, not a takeover; a small residual policy (50 Hz, 5-frame chunks, delta pose + target force) is trained on top of a frozen diffusion policy that predicts 32-frame (3.2 s) chunks — [arXiv 2506.16685v5](https://arxiv.org/html/2506.16685v5)
- Data: ~50-100 correction episodes per task — [arXiv 2506.16685v5](https://arxiv.org/html/2506.16685v5)
- Results: +64% base-policy success across 4 tasks (book flipping, belt assembly, cable routing, gear insertion) — [NeurIPS 2025 poster / arXiv](https://nips.cc/virtual/2025/poster/117065). Belt assembly 15.6% base (43.8% with force input) → 96.8%; book flipping base 40%, +60% — [arXiv 2506.16685v5](https://arxiv.org/html/2506.16685v5)
- Why the standard options underperform, per the paper (fetch summary, paraphrased): retraining from scratch on all data changes the policy little because the correction set is a small fraction of the total (-1.67% book, +18.8% belt); fine-tuning on corrections was least stable (-30% book, -15.6% belt, unstable and noisy motions); take-over correction (HG-DAgger-style) causes abrupt control switching, velocity spikes and more distribution shift, and the residual policy scored 45% higher on book flipping when trained on on-policy delta data instead of take-over data — [arXiv 2506.16685v5](https://arxiv.org/html/2506.16685v5)

**RaC: scaling Recovery and Correction (CMU, arXiv 2509.07953, Sept 2025, preprint; venue not checked)**
- After BC pre-training, operators intervene in rollouts, first bring the robot back to a familiar state (recovery), then supply a corrective segment; recovery treated as a learnable skill; imitation loss unchanged, gains come from data composition — [arXiv 2509.07953](https://arxiv.org/abs/2509.07953)
- Reports beating prior SOTA with ~10x less data-collection time and samples on 3 real bimanual tasks + 1 sim task; lid sealing 48/60 (80%); performance scales roughly linearly with the number of recovery manoeuvres at test time — [project page](https://rac-scaling-robot.github.io), [arXiv 2509.07953](https://arxiv.org/abs/2509.07953)

**Diff-DAgger (arXiv 2410.14868, preprint)**
- Robot-gated DAgger for diffusion policy: uses the diffusion loss of the generated action plan as the "ask for help" signal; argues ensemble-variance gating (Ensemble-DAgger) mistakes multimodality for uncertainty — [arXiv 2410.14868](https://arxiv.org/abs/2410.14868)
- Latest version: +39.0% F1 in predicting task failure, +20.6% policy performance from the collected data; an earlier version said +37% failure prediction, +14% completion — [arXiv 2410.14868](https://arxiv.org/pdf/2410.14868v4.pdf) (versions disagree)

**Sirius / "Robot Learning on the Job" (UT Austin, RSS 2023)**
- Weighted BC: rollout segments just before an intervention are treated as low quality (down-weighted), human demos and interventions as high quality (up-weighted) — [arXiv 2211.08416](https://arxiv.org/pdf/2211.08416)
- Reported +8% (sim) and +27% (real) success over state of the art, 2x faster convergence, 85% smaller memory — [RSS 2023](https://roboticsproceedings.org/rss19/p005.html)

**HG-DAgger (Kelly et al., 2019)**
- Expert takes full control only when the novice is in doubt; argued that shared control alters expert behaviour and degrades label quality; human overcorrection leads to "conflicting efforts" — [arXiv 1810.02890](https://arxiv.org/pdf/1810.02890)
- Multimodal labels (same state, several correct actions) are a separate known problem for plain BC in interactive IL (IIFL, Datta et al., CoRL 2023) — [PMLR v229](https://proceedings.mlr.press/v229/datta23a/datta23a.pdf)

**Sim-specific: reset to a pre-failure state + automated corrector**
- GSWorld runs closed-loop DAgger in simulation: for each failure, reset to a preceding state where the task is still solvable and collect corrective data with a motion planner; notes this is hard in the real world — [arXiv 2510.20813](https://arxiv.org/pdf/2510.20813)
- IntervenGen uses MimicGen-style replay to multiply a few human interventions into many synthetic corrections at the policy's struggle states — [Berkeley AUTOLab IROS 2024](https://autolab.berkeley.edu/assets/publications/media/IROS24_2512_FI.pdf) (numbers not retrieved)

### Inferences
- The B.L.U.S.H HG-DAgger null result matches three documented mechanisms: (a) takeover rescues with a different strategy (back away, re-approach) create a second mode at the same near-stalk states, which BC on chunks averages or ignores (CR-DAgger take-over vs delta: 45% gap; Agentic Data Curation, section 4, removed inconsistent strategies from its data); (b) 300 rescues among ~1,400 demos resembles the small-fraction regime where CR-DAgger saw retraining change little, though RSI shows a tiny share (1.49% of targets) can still help when the windows are clean and local, so share alone is not the explanation; (c) the pre-rescue policy segment was probably kept as a positive label, whereas Sirius down-weights it and RSI never imitates student-branch actions.
- Because the scripted teacher can take over in sim, the cheapest fixes that fit the literature are: label only the forward-moving part of each rescue (RSI-style quality windows; drop the back-off), or make the teacher's rescue a small delta from where the jaw is (CR-DAgger-style), or reset to the frame just before the bad close and let the teacher finish from there (GSWorld-style), and up-weight these windows (Sirius-style).
- Failure chunks at the close are natural "repel" examples (CARF): the chunk where the jaw closes beside the stalk has a clear negative progress change. This needs a progress or success signal, which the sim already has.
- For ACT specifically: RSI's point that chunk-validity masks must cover the future action positions matters, because a 100-action chunk that crosses the rescue boundary mixes student and teacher actions in one target.

### Gaps
- No paper found that runs DAgger specifically on ACT with 100-step chunks and reports per-round numbers; Diff-DAgger, CR-DAgger and Policy-Calibrated DAgger cover diffusion/flow chunk policies.
- No direct, quantified study of "rescue starts with a retreat" as a cause of DAgger failure; the evidence is indirect (take-over vs delta, inconsistent-strategy removal, quality windows).
- Policy-Calibrated DAgger and IntervenGen: exact numbers not retrieved.
- ThriftyDAgger and RoboCopilot: not researched in depth (time budget); no numbers here.

## 2. Autonomous self-improvement (success-filtered self-training, SOAR, Self-Improving EFMs, RoboCat, data flywheels, failure-state curricula)

### Takeaway
Self-improvement without a human worked when there was a reliable success/progress signal and a large pretrained prior: SEFM reported roughly 1.5x success for a few percent extra episodes, then a plateau, and over-pushing reduced success; PLD's data stays near the policy's own state distribution and adds recovery. Whether plain filtered BC on one's own successes helps a small policy like ACT was not directly measured in the sources read.

### Cited Findings

**PLD: Probe, Learn, Distill (UT Austin et al., ICLR 2026)**
- Three stages: (1) residual RL "specialists" trained on top of a frozen VLA where it fails; (2) hybrid rollouts: the base policy runs for a random number of steps (switch point sampled from [0, αT]) then base + residual takes over, so collected data stays near the base policy's own state distribution and contains recovery behaviour; (3) SFT distillation of the curated successes back into the VLA — [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1), [ICLR 2026](https://iclr.cc/virtual/2026/poster/10008318)
- Authors' explanation (fetch summary, paraphrased; stated by the paper as a hypothesis from observation): RL-expert-only data is narrow and unimodal, lacks recovery behaviour, and sits far from the base policy's distribution; performance plateaus at probing horizon α = 0.6 — [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1)
- Results: LIBERO π0 93.4 → 97.2, OpenVLA 91.8 → 99.2; SimplerEnv Octo 71.8 → 96.6 (the "over 50%" headline is a single task, +50.6); real cube pick-up 30/30 vs 16/30 (RLPD data) vs 10/30 (human data); LIBERO-90 full data: PLD 0.871 vs human 0.815 vs base-policy rollouts 0.488 — [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1)
- Data: 50 successful base-policy trajectories per task to start RL; real world 200 teleop demos then 200 autonomous successes. Single pass; no multi-round results — [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1)

**Self-Improving Embodied Foundation Models (Google DeepMind, NeurIPS 2025)** (details via fetch summary)
- Stage 1: fine-tune a pretrained multimodal model on BC + "steps-to-go" prediction. Stage 2: reward = drop in predicted steps-to-go between consecutive observations; success = predicted steps-to-go below a small threshold; REINFORCE-style updates on Monte-Carlo returns (γ = 0.9) — [arXiv 2509.15155](https://arxiv.org/html/2509.15155v1), [project](https://self-improving-efms.github.io)
- Results: real LanguageTable ~62-63% → ~87-88% with ~3% extra episodes in ~20 h, 3-4 stations, one operator; BananaTable (novel task) ~63% → ~85% in ~8 h on 2 stations; Real2Sim ~22% → ~59% with 3% extra episodes; sim LanguageTable ≥1.5x success with <2% extra episodes, and 10% data + 1% self-improvement beat BC on 80% data; Aloha sim insertion 5K demos + 2.5K self-improvement beat 10K BC and roughly matched 15K BC — [arXiv 2509.15155](https://arxiv.org/html/2509.15155v1)
- Per the fetch summary: Stage 2 was stopped when success rates plateaued, and pushing self-improvement past its peak can reduce success; without web-scale pretraining, gains were much smaller and reward models from scratch had high variance — [arXiv 2509.15155](https://arxiv.org/html/2509.15155v1)

**SOAR (UC Berkeley, CoRL 2024)**
- VLM proposes tasks, image-editing diffusion model makes goal images, goal-conditioned policy collects data autonomously, self-supervised objective on the autonomous data — [arXiv 2407.20635](https://arxiv.org/html/2407.20635v2)
- ~2x improvement in unseen environments; project page: +31% average success across nine scenes; 25K-30.5K autonomous trajectories over five environments (versions differ) — [PMLR 270](https://proceedings.mlr.press/v270/zhou25b.html), [project](https://auto-improvement.github.io)

**RoboCat (Google DeepMind, 2023)**
- Loop: 100-1,000 human demos → fine-tune specialist → ~10,000 practice episodes → fold back into generalist training — [DeepMind blog](https://deepmind.google/discover/blog/robocat-a-self-improving-robotic-agent/)
- Average success at 500 demos on the same set of tasks: 36% (initial RoboCat) → 74% (final RoboCat, after self-generated data folded in) — [DeepMind blog](https://deepmind.google/discover/blog/robocat-a-self-improving-robotic-agent/)

### Inferences
- The "success signal" is the hard part in the real world but free in the B.L.U.S.H sim; the papers that worked (SEFM, PLD) still needed the new data to come from near the policy's own state distribution. PLD's hybrid rollout is the automatic version of "let the policy drive, then the teacher/residual corrects", which is what a DAgger rescue should look like.
- PLD's LIBERO-90 comparison (fine-tuning on base-policy rollout data 0.488 vs PLD data 0.871 vs human data 0.815) hints that a policy's own rollouts are weak training data on their own, but that was a data-source comparison, not a test of adding own successes to an existing demo set, so treat it as a hint only. By construction, own-success data reinforces behaviour the policy already has rather than targeting the close failure.
- Expect one or two productive rounds, then a plateau; plan for a held-out checkpoint test each round and keep the best, since over-optimisation can lower success (SEFM).

### Gaps
- No paper found that reports multi-round (3+) self-improvement curves for a small non-pretrained policy like ACT; the strongest self-improvement results rely on large pretrained backbones (SEFM ablation).
- RoboCat per-round curves and plateau: not retrieved.

## 3. RL from deployment or sim on top of a BC policy (HIL-SERL, ConRFT, RLDG, π*0.6 Recap, residual RL)

### Takeaway
For millimetre-precision failures, residual RL on top of a frozen chunked BC policy is the most directly relevant fix found (ResiP, Policy Decorator, CR-DAgger's learned residual; ResiP read only via search snippets): a small single-step corrector learns the last few mm from a sparse success reward while the chunked policy does the gross motion. Real-robot RL (HIL-SERL, ConRFT) reaches ~96-100% in 1-2.5 hours on precise insertion tasks; Recap shows advantage-conditioning can remove a specific failure mode in two iterations without new demos.

### Cited Findings

**π*0.6 / Recap (Physical Intelligence, arXiv 2511.14759, Nov 2025; RSS 2026 proceedings listing)**
- Policy is conditioned on a binarised advantage indicator from a learned distributional value function (201 bins, 670M Gemma 3 backbone); threshold = 30th percentile of value predictions per task; human corrections forced to positive advantage; at run time the policy is told to act "high-advantage" — [arXiv 2511.14759](https://arxiv.org/html/2511.14759v2), [RSS XXII](https://www.roboticsproceedings.org/rss22/p087.html)
- Each iteration retrains from the pre-trained checkpoint, not from the previous iteration (to limit drift, per the fetch summary); experiments use two iterations — [arXiv 2511.14759](https://arxiv.org/html/2511.14759v2)
- Data per iteration: laundry 300 autonomous trajectories (4 robots, no interventions); box assembly 600 autonomous + 360 intervention trials; diverse-laundry failure-mode task 600 per iteration — [arXiv 2511.14759](https://arxiv.org/html/2511.14759v2)
- Results: more than doubles throughput and roughly halves failure rate on the hardest tasks; laundry ~50% throughput gain over iterations (success already >90% after iteration 1, iteration 2 mostly speed); box assembly ~2x throughput after iteration 2; a strict collar-up shirt task reached 97% success after two iterations with no interventions and no added demos, where the baseline often failed. AWR gave slower policies; PPO needed a tiny trust region (η = 0.01) and fell far short of Recap (fetch summary) — [arXiv 2511.14759](https://arxiv.org/html/2511.14759v2), [PI blog](https://pi.website/blog/pistar06)
- Independent small reproduction (Stanford CS224R student project): high- vs low-advantage conditioning 30.8% vs 21.5% on one task — [CS224R report](https://cs224r.stanford.edu/projects/pdfs/Aaditya%20Shah%20Karthik%20Pythireddi%20Jonathan%20Manfu%20Lu%20submission_416284827/CS_224R_Final_Report__2_.pdf)

**ResiP: residual RL for precise assembly (Ankile et al., arXiv 2407.16677; search snippets only, paper not read in full)**
- Small single-step residual policy, trained with on-policy RL and a sparse success reward, on top of a frozen chunked diffusion BC policy; argues chunked BC policies act like "trajectory planners" rather than reactive controllers, so they lack closed-loop precision — [arXiv 2407.16677](https://arxiv.org/html/2407.16677v4)
- One-leg assembly: 98% from 50 demos, +18 points over BC with 100K demos; insertion BC plateaus ~80% even at 100K demos; DAgger "plateaus at 71%" vs ResiP 94% (task for these two numbers not confirmed in the snippet) — [arXiv 2407.16677](https://arxiv.org/pdf/2407.16677v4)

**Policy Decorator (UCSD, ICLR 2025)**
- Model-agnostic residual RL on a frozen large policy (Behavior Transformer, Diffusion Policy); bounded residual actions are "essential", progressive exploration schedule improves sample efficiency; "nearly 100%" success on 8 ManiSkill/Adroit tasks (project-page claim). ACT not tested — [arXiv 2412.13630](https://arxiv.org/abs/2412.13630), [project](https://sites.google.com/view/policy-decorator/home)

**HIL-SERL (UC Berkeley, arXiv 2410.21845)**
- Near-perfect success on most tasks after ~1-2.5 h real-world training; average 2x success and 1.8x faster cycle vs baselines; RAM insertion 100% after 1.5 h vs 29% BC, cycle 8.3 s → 4.8 s; intervention rate falls to 0% — [arXiv 2410.21845](https://arxiv.org/abs/2410.21845)
- A 2026 follow-up reports HIL-SERL struggles when position and orientation must both be precise (place-upright, plug-in-hole) — [HiL-ResRL arXiv 2606.22860](https://arxiv.org/pdf/2606.22860)

**ConRFT (CAS, RSS 2025)**
- Offline Q + BC consistency-policy stage from few demos, then online human-in-the-loop RL with the same loss; only the action head is fine-tuned; 96.3% average success over 8 real tasks within 45-90 min, +144% success and 1.9x shorter episodes vs supervised methods — [arXiv 2502.05450](https://arxiv.org/abs/2502.05450v2), [RSS 2025](https://roboticsproceedings.org/rss21/p019.html)

**RLDG (UC Berkeley, RSS 2025)**
- Train task-specific RL experts, use their rollouts as fine-tuning data for generalist policies; up to 40% higher success than human-demo data on precise insertion/assembly (intro: 30% average, 50% on generalisation; abstract and intro differ); matching it would take 6-10x more human demos; precise insertion 100% vs human-demo policies plateauing at 90% — [arXiv 2412.09858](https://arxiv.org/abs/2412.09858v1), [RSS 2025](https://roboticsproceedings.org/rss21/p028.html)

### Inferences
- The B.L.U.S.H failure (jaw a few mm off, closes anyway) is the exact case ResiP describes: a 100-step chunk is effectively open-loop at the close. A bounded residual corrector on the last part of the approach + close, trained with RL in MuJoCo against the success check, is the method with the most direct evidence, and it does not disturb the ACT base. Its corrected rollouts can then be distilled back into ACT (PLD/RLDG pattern) if a single network is wanted.
- Recap's "retrain from the base checkpoint each iteration" and "forced-positive corrections + advantage token" is a cheap alternative to full RL that still uses failures: label each chunk good/bad by a learned value or by sim progress, condition ACT on that bit, and run with "good".

### Gaps
- No residual-RL result found with ACT as the base; evidence is on diffusion policy, BeT and VLAs.
- Recap per-task absolute numbers appear only in figures; not extracted.
- Sim-only residual RL compute cost for a vision-based residual: not reported in the sources read.

## 4. Automated research / agent loops that diagnose failures and change data, rewards, code or weights

### Takeaway
As of December 2026 this has moved from reward-writing (Eureka) to coding agents that run the whole imitation-learning loop. The most relevant result: an agent that edits a privileged scripted teacher, the demo mix and the training recipe raised 11 single-task sim policies (several of them ACT trained in LeRobot) from ~31-34% to ~98% average within a 10-agent-hour budget per task. Another preprint used an LLM agent to patch SmolVLA weights on an SO-101 grasping task (15/60 → 49/60). These are days-old preprints, mostly sim, one run per task.

### Cited Findings

**Agentic Data Curation (UC Berkeley + NVIDIA, arXiv 2612.06252, 3 Dec 2026, preprint)**
- A coding agent acts as the robot-learning engineer: writes privileged "teacher" code, generates demos, trains a student with a fixed algorithm, analyses failures, revises code/data/recipe. The agent may change demo count, noise injection and state disturbances, data mix, training length, checkpoint choice and actions executed per chunk; five "repair guides" grouped under observability, consistency and robustness — [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1)
- Policies: BC-RNN, BC-Transformer, Diffusion Policy, ACT, SmolVLA, π0.5; 25 tasks, 13 experiments, 9 benchmarks (robomimic, MimicGen, ALOHA sim, RoboTwin 2.0, LIBERO, ManiSkill3, ...) — [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1)
- Results: 11 single tasks mean success 34.5% (benchmark data) / 31.4% (agent's initial code data) → 98.0% (final code data) vs 99.1% for the privileged teacher itself; LIBERO-Long SmolVLA 71.4% → 93.6%; RoboTwin π0.5 47.6% → 96.8%; zero-shot sim-to-real Insert Plate 20/20, Tape in Drawer 19/20 — [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1)
- What the agent did to data: kept only successful episodes initially; later removed long pauses, ambiguous cues and inconsistent strategies; added recovery data via DART-style action noise (it notes DAgger needs an oracle) — [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1)
- ACT experiments (six; held-out 200 scenes; benchmark data / agent's initial code data / final code data / privileged teacher): ALOHA Insertion 22.5 / 37.0 / 99.5 / 100.0; MimicGen Coffee (LeRobot) 45.0 / 42.5 / 98.5 / 98.6; VABAR Scissor Hanging (LeRobot) 13.5 / 8.5 / 97.0 / 100.0; ManiSkill3 LiftPegUpright (LeRobot) 51.5 / 97.0 / 98.0 / 99.4; RoboSimStudio Insert Plate N/A / 16.0 / 95.0 / 99.4; Tape in Drawer N/A / 6.5 / 97.5 / 98.2 — [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1)
- ACT changes the agent made: actions executed per chunk changed in four experiments (Coffee 20 → 2, Insert Plate 20 → 40); more demos (5-10x; ALOHA Insertion 507 clean demos, 600 epochs) and different training length; teacher code change on ALOHA Insertion: "Larger stand-off from the socket while carrying and aligning"; it "chose checkpoints by evaluation rather than validation loss, which mattered". Temporal ensembling not mentioned. The five repair guides are only in a figure and were not named in the text — [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1)
- Harmful changes it tried: doubling noise on MimicGen Coffee dropped dev success 97 → 46/100; deliberate errors in demonstrations on robomimic Square taught the policy to repeat them (98 → 60) — [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1)
- Budget/guardrails: single-task cap 10,000 demos, 40 full trainings, 3 held-out submissions, 10 agent-hours; dev scenes disjoint from held-out scenes; the agent only sees a success rate from submissions. Limitations: one run per task, mostly sim. Per-round cost: not reported in text read — [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1)

**Patch, Don't Retrain (arXiv 2612.10458, 7 Dec 2026, exploratory preprint)**
- LLM agents (Claude Opus 5.5 in a coding harness) edit SmolVLA weights directly, no gradients; git-style patch tree; builder sub-agents propose and test edits, independent checker agents try to refute gains; edits to the action input projection (zeroing 26 padded noise channels cut jitter), attention value projections, a few feed-forward units — [arXiv 2612.10458](https://arxiv.org/html/2612.10458)
- Task: simulated SO-101 arm grasping a block. Held-out 15/60 → 49/60 (one seed); jitter 0.85 → ~0.21; 11 rounds over ~4 days, ~40 sub-agents, 66 candidate patches, 5 promoted checkpoints, final policy = 10 patches, ~22.7M tokens, ~1.1K sim evaluation episodes. Failed on motions outside the trained workspace and on a cup-handle grasp; later patches sometimes undid earlier gains. No comparison yet to fine-tuning or DAgger — [arXiv 2612.10458](https://arxiv.org/html/2612.10458)

**Agentic Hill Climbing / Agentic Test-Time Policy Optimization (arXiv 2612.05579, 3 Dec 2026, preprint)**
- An agent builds a simulator, searches for local corrections to a foundation policy's failures (earliest consequential error, contiguous action edits), evaluates with a shared rubric, and learning turns successful corrections into the policy's own behaviour; multiple models, benchmarks and a real robot. Numbers not available from the abstract page — [arXiv 2612.05579](https://arxiv.org/abs/2612.05579)

**Karpathy's autoresearch (open-source, 2026; LLM training, not robotics)**
- Agent edits training code, runs short fixed-budget experiments on one GPU, keeps improvements; reported ~700 experiments with ~20 genuine improvements on already-tuned nanochat; one run 126 experiments, loss 0.9979 → 0.9697; late in long sessions experiments degrade to seed changes and micro-tweaks; one user saw 26/35 experiments fail or crash — [The New Stack](https://thenewstack.io/karpathy-autonomous-experiment-loop/), [paddo.dev](https://paddo.dev/blog/autoresearch-overnight-lab/), [Data Science Dojo](https://datasciencedojo.com/blog/karpathy-autoresearch-explained/) (secondary sources; no robotics results found)

**Failure detection VLMs used as the "notice the mistake" step**
- AHA (NVIDIA et al., ICLR 2025): VLM trained on 49K+ image-query pairs of procedurally generated sim failures (FailGen) across 79 tasks; beats GPT-4o in-context by 10.3% and the average of six models by 35.3%; plugged into RL reward refinement, TAMP and trajectory generation it raised task success by 21.4% on average — [arXiv 2410.00371](https://arxiv.org/abs/2410.00371v1), [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/70a06501001e1820fd1eb9ee821302d2-Abstract-Conference.html)

**Reward-writing agents**
- Eureka (ICLR 2024): GPT-4 writes and evolves reward code; beats human-expert rewards on 83% of 29 environments (10 robot morphologies) — [arXiv 2310.12931](https://arxiv.org/pdf/2310.12931)
- DrEureka (arXiv 2406.01967): also writes domain-randomisation parameters; quadruped +34% forward velocity, +20% distance vs human settings; a safety instruction was critical for deployable rewards — [arXiv 2406.01967](https://arxiv.org/abs/2406.01967), [project](https://eureka-research.github.io/dr-eureka)

### Inferences
- Agentic Data Curation is among the closest published matches to the B.L.U.S.H setup (six LeRobot/official ACT experiments, a privileged scripted teacher in sim, a fixed training algorithm) and it reached near-teacher-level success by fixing the teacher and the data (consistency, removing pauses/ambiguous cues, DART noise) rather than by DAgger. Its "errors in demos get copied" result (98 → 60) is the same risk as back-off rescues.
- Practical template for an "autoresearch" loop on B.L.U.S.H, assembled from these papers: (1) roll out the policy in sim, (2) auto-classify each failure at the close from sim state (jaw-to-stalk offset at close time), (3) reset to a few frames before the close and generate a teacher correction that continues forward (no retreat), keep only good windows, (4) retrain from the base checkpoint, (5) evaluate on held-out seeds the agent never sees, (6) keep the change only if the held-out score rises; cap the budget per round. The agent's job is choosing what to change (data mix, noise, chunk execution length, residual on/off), not inventing new algorithms.
- How far from practical: sim-only loops with a fixed algorithm and held-out gating are working now (days-old preprints, single runs). Weight patching is exploratory. No paper shows these loops on a real farm robot over many rounds.

### Gaps
- "Code as DAgger" (agent writes programs that generate recovery demos for π0.5) was seen only on a secondary analysis site; the paper itself was not found, so no details.
- REFLECT (2023) and DrEureka manipulation numbers not retrieved.
- Agentic Hill Climbing: no numbers retrieved (PDF >10 MB).
- No independent replication of any of the December 2026 agent-loop papers.

## 5. Per-round gains, rounds needed, data per round, plateau

### Takeaway
Most papers report a single round, so there is little evidence on how gains evolve over many rounds. The plateau evidence that exists: SEFM stopped at a plateau and found over-pushing lowered success; Agentic Data Curation stops when no change helps; Recap's second iteration mainly added speed on laundry but delivered the main gain (~2x throughput) on box assembly. Data per round is small relative to the base set (about 1-3% extra episodes for SEFM; 1.49% of targets or 26 segments for RSI; 50-100 corrections for CR-DAgger; 300-960 episodes per iteration for Recap). Even one-round gains come with lost successes (RSI: 8 of 78 and 6 of 102).

### Cited Findings
| Method | Rounds reported | Data per round | Gain | Plateau / caveat | Source |
|---|---|---|---|---|---|
| RSI local recovery (π0 / BC-RNN) | 1 (paper says multi-round not established) | 1.49% of targets (π0); 26 segments (Can) | 78→88/100 (p=0.0755); 102→112/130 | 8 and 6 previous successes lost | [arXiv 2610.05151](https://arxiv.org/pdf/2610.05151) |
| CR-DAgger (diffusion, chunked) | 1 | ~50-100 correction episodes | +64% avg over 4 tasks; belt 15.6→96.8% | take-over data 45% worse on book | [arXiv 2506.16685](https://arxiv.org/html/2506.16685v5) |
| CARF (flow matching, chunks) | 1 | 26 failures + 100 successes | 0.50→0.85 (real mug) | naive failure mixing < success-only | [alphaXiv 2609.21982](https://www.alphaxiv.org/abs/2609.21982) |
| PLD (π0, OpenVLA, Octo) | 1 pass | 50 base successes to start RL; 200 real successes | Octo 71.8→96.6; π0 93.4→97.2 | probing horizon plateaus at α=0.6 | [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1) |
| Self-Improving EFMs | continuous until plateau | ~1-3% extra episodes | real ~62→~87%; ≥1.5x sim | over-optimisation lowers success | [arXiv 2509.15155](https://arxiv.org/html/2509.15155v1) |
| π*0.6 Recap | 2 iterations | 300-960 episodes/iteration | throughput >2x, failures ~½ | laundry: iteration 2 mostly speed | [arXiv 2511.14759](https://arxiv.org/html/2511.14759v2) |
| ResiP (residual RL) | RL training, not rounds | sparse reward, 50 demos base | 98% one-leg | DAgger plateaued 71% vs 94% (task not confirmed; snippet only) | [arXiv 2407.16677](https://arxiv.org/pdf/2407.16677v4) |
| HIL-SERL | online RL | 1-2.5 h real | RAM insertion 29%→100% | precise pose+orientation hard | [arXiv 2410.21845](https://arxiv.org/abs/2410.21845) |
| Agentic Data Curation | agent-chosen, budget-capped | ≤10K demos, ≤40 trainings | 31-34%→98% (11 tasks) | stops at 98% or no helpful change | [arXiv 2612.06252](https://arxiv.org/html/2612.06252v1) |
| Patch, Don't Retrain | 11 rounds, ~4 days | ~1.1K sim eval episodes total | 15→49/60 (SO-101 sim) | later patches traded off earlier gains | [arXiv 2612.10458](https://arxiv.org/html/2612.10458) |
| RoboCat | multiple cycles | ~10K practice episodes/task | 36%→74% avg | not reported | [DeepMind](https://deepmind.google/discover/blog/robocat-a-self-improving-robotic-agent/) |

### Inferences
- For B.L.U.S.H, a reasonable expectation for one well-designed round is a gain of the CR-DAgger/RSI/CARF kind on the close failure; whether further rounds keep paying is untested in the literature. If a round gives nothing, the evidence points at the label design (retreat vs forward correction, take-over vs delta, chunk boundary masking) before the amount of data.
- A held-out evaluation set that the loop never optimises on, and retraining from a fixed base checkpoint each round (Recap), are the two guardrails repeated across papers.

### Gaps
- Multi-round (3+) curves for small BC policies are almost absent; most papers report one or two rounds.
- No source gives variance across repeated loop runs (Agentic Data Curation explicitly notes one run per task).
