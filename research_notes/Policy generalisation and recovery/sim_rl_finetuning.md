# RL fine-tuning of an imitation-learned (BC) manipulation policy in simulation: methods, gains, cost, recovery, and fit for B.L.U.S.H (research 2026-12-07)

Scope: RL and RL-like self-improvement on top of a BC policy. It re-checks the 2026-11-15 verdict "RL for the last mm: not yet". It does not repeat the 2026-11-29 notes in `../Harvest policy failures and fixes/`, which cover chunking, gripper heads, EMA, peak-then-slide, DART/DAgger and evaluation statistics.

**Evidence grades used on every bullet.**
- **[A]**: peer-reviewed venue confirmed in this session AND full text (HTML) read.
- **[B]**: full text read, but the venue is NOT confirmed here, so treat it as a preprint. Also used for a confirmed venue where only the abstract was read.
- **[C]**: abstract, search snippet or secondary page only.
- **[D]**: own inference or a project-internal fact (B.L.U.S.H code and notes).

All numbers were read through a summarising web fetch, not by hand from the PDFs. Numbers that live only in figures were NOT extracted and are listed as gaps.

**B.L.U.S.H facts used below (internal, [D]).**
- Control runs at 30 Hz (`sim/expert.py: FPS = 30`).
- Scripted truss episodes run 19-31 s, and the eval cap is 45 s (`sim/eval_truss.py: EPISODE_S = 45.0`). That is about 570-930 control steps per teacher episode and up to 1,350 per policy episode.
- A 100-scene test takes about 25 min on 3 workers, so about 45 s of wall time per episode per worker. The sim therefore runs at roughly 1x real time per worker, about 20-30 control steps/s/worker.

---

## Q1. Methods and evidence: what each RL fine-tuning method reports (gains, steps, wall-clock, hardware)

### Takeaway
For a frozen BC base, the strongest, best-documented gains in simulation come from **bounded residual RL**:
- ResiP: PPO, up to 500M steps on 1,024 GPU envs.
- ResFiT: off-policy, about 75k-200k steps.
- Policy Decorator: off-policy SAC. Its total step budget was not extracted, and its exploration schedule alone runs 30k-8M steps.

**DSRL** (noise steering) also does well for diffusion and flow policies.
- Real-world numbers (HIL-SERL, ConRFT, PA-RL, DSRL, ResFiT, RL Token) come in minutes to hours of robot time, but on short single-stage tasks.
- VLA RL (SimpleVLA-RL, πRL, PLD, RECAP) shows large gains, but on 8x A800/H100-class compute or fleets of robots.
- RLPD, Cal-QL and IBRL used from scratch-with-demos tend to fail or plateau on the long-horizon sim benchmarks where they appear as baselines.

### Cited Findings

**Residual RL on a frozen BC base**
- **ResiP** (Ankile et al., MIT): [B]. Full text read. It is often cited as ICRA 2025, but that venue was not confirmed in this session. [arXiv 2407.16677v4](https://arxiv.org/html/2407.16677v4)
  - Setup:
    - Base is a Diffusion Policy trained on 50 teleop demos per task, with chunks T_a = 32 and 8 executed.
    - A small Gaussian MLP residual is trained with PPO and gives per-step corrections.
    - Reward is sparse binary.
    - Sims are IsaacGym (Factory) and MuJoCo, with 1,024 parallel envs and up to 500M env steps.
    - Wall-clock and GPU are not reported.
  - Success at low randomisation, base → ResiP:
    - one_leg 54 → 98 (medium randomisation: 26 → 76)
    - round_table 12 → 94 (medium: 4 → 77)
    - lamp 7 → 97 (medium: 2 → 70)
    - mug-rack 26 → 88
    - peg-in-hole 5 → 99
    - biman-insert 33 → 93
  - Baselines on one_leg / round_table: PPO-C (direct fine-tuning of a chunked MLP) reached 70 / 38, and IDQL reached 57 / 18.
  - Real-world transfer:
    - About 400 synthetic ResiP rollouts were distilled into a vision Diffusion Policy together with 40 real demos. This gave 50-60% real one_leg completion, against 20-30% real-only.
    - With 10 real demos, both variants got 0/10.
    - Scaling synthetic data from 10k to 100k only moved success from 78 to 80%. The authors attribute this to the distillation process.
- **ResFiT, "Residual Off-Policy RL for Finetuning BC Policies"** (Ankile et al. 2025): [B]. Full text read; venue not stated. [arXiv 2509.19301](https://arxiv.org/html/2509.19301v2)
  - Base and residual:
    - The base is a chunked BC policy; **the real-world base is ACT**.
    - The residual is a per-step correction that takes the observation plus the base action as input. The paper calls the method agnostic to chunk size.
  - RL algorithm and stabilisers:
    - DDPG/TD3-style actor-critic: delayed actor, target smoothing, τ = 0.005, REDQ ensemble.
    - n = 3 step returns, LayerNorm critic, and an update-to-data ratio (UTD) of 4.
    - Demos and online data are sampled 50/50.
    - Shallow ViT encoder with DrQ random-shift augmentation.
  - Sim (Robosuite / DexMimicGen, 20 Hz, images + joints, sparse reward):
    - Converges in about 75k steps on Can (baselines about 150k).
    - Square goes above 90% within 150k steps.
    - BoxCleanup takes about 200k steps, against **about 40M for the PPO residual (ResiP)**, a reported 200x saving.
  - Real 29-DoF humanoid:
    - WoollyBallPnP 14 → 64% after 134 rollouts (about 15 min).
    - PackageHandover 23 → 64% after 343 episodes (about 76 min).
  - Stated limitations:
    - Behaviour "stays near the base policy and cannot discover fundamentally different strategies".
    - Needs human resets and labels in the real world.
- **Policy Decorator** (Yuan et al., UCSD): **ICLR 2025**, [A] for the method and [C] for the numbers. [proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c361d4117d598d4bb6568b407e9ac9-Abstract-Conference.html), [arXiv HTML](https://arxiv.org/html/2412.13630)
  - Setup:
    - A SAC residual bounded to (−α, α); α runs from 0.03 to 0.8 depending on the task.
    - A "progressive exploration" schedule hands control from the base to base + residual over H steps (30k to 8M).
    - Tested on Behavior Transformer and Diffusion Policy bases across 8 ManiSkill and Adroit tasks.
  - Results: "near-perfect" success after refinement, from state observations. Per-task numbers are only in figures.
  - Baselines:
    - Cal-QL and RLPD fail on ManiSkill.
    - JSRL helps in about half the cases, and only by learning a new policy.
    - Plain residual RL helps on 3 of 6 Diffusion Policy tasks and does poorly with BeT.
    - RL-only policies are jerky.

**DPPO and DSRL**
- **DPPO** (Ren et al.): [B]. Full text partly read; the venue was not confirmed here (often cited as ICLR 2025). [arXiv 2409.00588v3](https://arxiv.org/html/2409.00588v3)
  - What it does: PPO through the denoising chain of a Diffusion Policy.
  - Robomimic:
    - First RL method to exceed 50% on Transport, from state or pixels.
    - Pixel Gaussian-ViT stays at its 0% start on Transport.
  - Furniture-Bench (50 demos for pre-training):
    - DPPO improves all 6 Low/Med settings.
    - A Gaussian-MLP PPO collapses to 0 in the Med settings.
  - Zero-shot sim-to-real on one_leg:
    - DPPO 16/20 = 80% on hardware.
    - The Gaussian policy is 88% in sim but 0% on hardware.
  - The paper reports "more corrective behavior, especially during insertion".
  - Env-step counts and GPU are in Appendix D, which was not extracted.
- **DSRL** (Wagenmaker et al. 2025): [B]. Full text read; venue not confirmed here. [arXiv 2506.15799v2](https://arxiv.org/html/2506.15799v2)
  - Method: RL picks the input noise w of a frozen diffusion or flow policy (black-box access only).
  - Sim: at least 5-10x more sample-efficient than DPPO, IDQL, DQL, DIPO and QSM on Robomimic and Gym. Exact numbers are only in figures.
  - π0 on LIBERO: about 20 → about 100% in about 10k online samples. ResiP and V-GPS gave no significant gain there.
  - Real Franka:
    - Pick-and-place 2/10 → 9/10 in about 3,500 steps (about 40 episodes); RLPD got 0/10.
    - π0 toaster 5/20 → 18/20 in 80 episodes (about 11k steps).
  - Hyperparameters: UTD ≥ 20, LayerNorm.
  - Limitation: exploration is bounded by the base's action distribution.
- **ZPRL, an RL residual on a bottleneck latent** (2026): [C]. Abstract only; the comments field says accepted to IEEE T-RL. [arXiv 2605.19919](https://arxiv.org/abs/2605.19919)
  - Method: a frozen flow-matching base with a variational information bottleneck, plus an RL residual on that latent.
  - Result: +33.7 pp average over 4 real tasks.

**Demo-bootstrapped RL (RLPD, Cal-QL, IBRL, PA-RL, Q-chunking)**
- **RLPD and Cal-QL as baselines:**
  - They "fail on Can/Square", and IBRL "saturates lower" ([DPPO](https://arxiv.org/html/2409.00588v3), [B]).
  - They fail on ManiSkill ([Policy Decorator](https://arxiv.org/html/2412.13630), [C]).
  - They "did not learn" offline-to-online ([DSRL](https://arxiv.org/html/2506.15799v2), [B]).
- **IBRL** (Hu et al.): [C]. Abstract only; the venue was not confirmed here.
  - Method: the IL policy proposes actions for both exploration and TD bootstrapping.
  - Tested on 6 sim and 3 real tasks; no numbers on the abstract page. [arXiv 2311.02198](https://arxiv.org/abs/2311.02198)
- **PA-RL** ("Policy-Agnostic RL"): [C]. Abstract only; preprint.
  - Method: samples actions from any base (diffusion, or autoregressive OpenVLA), improves them with the critic, then trains the policy on them by supervised learning.
  - Results: up to 2x over offline-RL and online fine-tuning baselines, and real OpenVLA 40 → 70% in 40 min. [arXiv 2412.06685](https://arxiv.org/abs/2412.06685)
- **Q-chunking** (Li, Zhou, Levine): **NeurIPS 2025**, [C].
  - Method: TD RL whose actions are whole action chunks, with unbiased n-step backups, offline-to-online.
  - Results: beats prior offline-to-online methods on long-horizon sparse manipulation; no numbers on the abstract page. [arXiv 2507.07969](https://arxiv.org/abs/2507.07969)

**Real-world, human-in-the-loop RL**
- **HIL-SERL** (Luo et al., Berkeley): [B]. Full text read. Widely cited as Science Robotics 2025, but that was NOT confirmed in this session. [arXiv 2410.21845](https://arxiv.org/html/2410.21845)
  - Setup: RLPD with 20-30 demos, an ImageNet ResNet-10 encoder, and a binary reward classifier (about 200 positive and 1,000 negative frames, >95% accurate).
  - Success, HG-DAgger with the same human data → HIL-SERL: average 49.7 → 100%. Examples: RAM 29 → 100, USB 26 → 100, timing belt 2 → 100.
  - Training time: 1-2.5 h per task (6 h for the timing belt).
  - Cycle time: 9.6 s → 5.4 s.
- **ConRFT**: [C]. Abstract only; often cited as RSS 2025, not confirmed here. [arXiv 2502.05450](https://arxiv.org/abs/2502.05450)
  - Method: an offline stage mixing BC and Q-learning, then online consistency-policy RL with human interventions.
  - Results: 8 real tasks, 96.3% average success, 45-90 min online, episodes 1.9x shorter.

**VLA RL fine-tuning, 2025-2026**
- **SimpleVLA-RL**: [B]. Full text read; preprint. [arXiv 2509.09674](https://arxiv.org/html/2509.09674)
  - Setup:
    - OpenVLA-OFT (7B), with chunks of 8 (LIBERO) or 25 (RoboTwin).
    - GRPO with a binary outcome reward and no KL term; rollout temperature 1.6.
    - Hardware: 8x A800 80 GB.
  - Results:
    - LIBERO 91.0 → 99.1.
    - With 1 demo per task: 48.9 → 96.9, and LIBERO-Long 17.3 → 91.7.
    - RoboTwin 2.0: 38.3 → 68.8.
    - Sim-to-real: 17.5 → 38.5.
  - **With a 0% base, RL gains nothing.** Pick Dual Bottles moved only 1.2 → 4.3 from a 100-trajectory SFT base, but 29.7 → 68.3 from a 1,000-trajectory base.
- **πRL** (flow VLAs π0 / π0.5, PPO): [B]. Partly read; preprint. [arXiv 2510.25889v3](https://arxiv.org/html/2510.25889v3)
  - Few-shot SFT → RL:
    - LIBERO: π0 57.6 → 97.6; π0.5 77.1 → 98.3.
    - ManiSkill: π0 38.4 → 78.8; π0.5 40.1 → 90.9.
  - Hardware: 8x H100 80 GB. The env count was not extracted.
- **"What can RL bring to VLA generalization"** (RL4VLA): **NeurIPS 2025**, [C].
  - PPO beats GRPO and DPO.
  - RL improves semantic and execution robustness over SFT, with comparable visual robustness. [arXiv 2505.19789](https://arxiv.org/abs/2505.19789)
- **PLD (Probe, Learn, Distill)**: **ICLR 2026**, [A]. [arXiv HTML](https://arxiv.org/html/2511.00091v1), [ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/163a875ab0c2631ed30b7435c4c9b8f1-Abstract-Conference.html)
  - Setup:
    - A frozen VLA (π0 or OpenVLA) plus an off-policy residual Gaussian actor in the SERL framework, with clipped double-Q and LayerNorm.
    - The critic is warm-started with Cal-QL on 50 successful base rollouts.
    - Residual scale 0.5 (LIBERO) or 0.1 (SimplerEnv); 250k online steps.
    - Successful hybrid rollouts are then distilled back into the VLA by SFT.
  - Sim results:
    - LIBERO: π0 93.4 → 97.2; OpenVLA 91.8 → 99.2.
    - SimplerEnv (Octo): 71.8 → 96.6.
  - Real Franka:
    - Residual reached 100% within 2 h of training.
    - Distilled: cube 30/30 (PLD data), against 16/30 (RLPD data) and 10/30 (human data).
- **π\*0.6 / RECAP** (Physical Intelligence): **RSS 2026**, [B]. Full text partly read. [arXiv 2511.14759v2](https://arxiv.org/html/2511.14759v2), [RSS](https://www.roboticsproceedings.org/rss22/p087.html)
  - Value function:
    - A distributional value function (201 bins, 670M params) trained on Monte Carlo returns.
    - Reward is −1 per step, a large negative on failure, and 0 on success.
  - Policy conditioning:
    - The policy is conditioned on the text "Advantage: positive/negative", where positive means A > the 30th percentile.
    - Human corrections are forced to positive.
    - The indicator is dropped at random in training, which allows classifier-free guidance.
  - Data per iteration: 300-600 autonomous episodes; 1-2 iterations.
  - Results:
    - Throughput more than doubled and failures roughly halved on laundry and espresso.
    - **PPO "struggled to improve"**, even with a small trust region; AWR was "reasonable but slower".
    - One failure mode (collar facing down) was removed by RL alone, reaching 97%.
- **RL Token** (PI, 2026): [C]. Abstract only; preprint, no code.
  - Method: a small actor-critic on a compact readout of a frozen VLA.
  - Results: 4 real insertion and fastening tasks, up to 3x faster on the hardest phase, after "minutes to a few hours". [arXiv 2604.23073](https://arxiv.org/abs/2604.23073)
  - The earlier figure "screw 20 → 65%" (from the 2026-11-15 report) was not re-checked here.
- **RL-100**: [C]. Snippets only; preprint. [arXiv 2510.14830](https://arxiv.org/abs/2510.14830)
  - Pipeline: a Diffusion Policy trained by IL, then **iterative offline RL on a growing buffer of its own rollouts (which "delivers most of the improvement")**, then online RL for rare failures.
  - Results: 900/900 successes on real tasks. The task counts differ between arXiv versions.

### Inferences
- [D] **Sample count separates the families by about 100-1,000x.**
  - On-policy (PPO): ResiP 40M-500M steps on 1,024 GPU envs; DPPO is in the same family.
  - Off-policy residual, noise steering, or a value-guided method: ResFiT 75k-200k; DSRL 3.5k-11k real or 10k in sim; PLD 250k.
  - Only the second family fits a CPU MuJoCo sim (see Q6).
- [D] The PPO-family evidence comes in one direction. Gaussian PPO collapses (DPPO), PPO on a VLA "struggled" (RECAP), and the PPO residual needs 200x more steps (ResFiT). This supports the 11-15 advice "not PPO".
- [D] "Gets better with more training" holds under RL because the training signal is closed-loop success itself. BC's peak-then-slide comes from fitting a fixed offline set (see the 11-29 notes).
  - RL has its own failure modes: collapse, jerky actions, drift from the base.
  - The papers that report stable monotone gains all bound or anchor the update: residual scale α / ξ, progressive hand-over, demos in the replay buffer, KL or behaviour-prior terms.

### Gaps
- Per-task curves for ResFiT sim, Policy Decorator and DPPO are only in figures and were not extracted.
- DPPO's env-step and GPU budgets (Appendix D) were not extracted.
- VLA-RL (arXiv 2505.18719) was not fetched.
- Venues for ResiP, DPPO, DSRL, HIL-SERL, ConRFT and IBRL were not confirmed in this session.
- Exact RLPD, Cal-QL and IBRL headline numbers from their own papers were not fetched. They appear here only as baselines in other papers.
- Wall-clock RL compute in sim is almost never reported. ResFiT says only that learner updates, not data collection, were the bottleneck.

---

## Q2. Which approaches suit a chunked, CVAE, transformer policy like ACT? Do any start from ACT?

### Takeaway
**Per-step residual RL is the only family with a published ACT-base result.** ResFiT's real-humanoid base is ACT, and its method is "agnostic to chunk size". ResiP was designed explicitly to make open-loop chunked BC closed-loop.

DSRL-style steering has no good ACT analogue. ACT sets z = 0 at test time, and a 2026 re-run found that the latent barely matters. Direct RL fine-tuning of the whole ACT (PAC-ACT) exists only as a thin preprint.

### Cited Findings
- **ResiP**: [B]. The paper argues that action chunking makes BC policies behave "more like trajectory planners than closed-loop controllers". A per-step residual on a frozen chunked base fixes that. Its base chunk was 32, with 8 executed. [arXiv 2407.16677v4](https://arxiv.org/html/2407.16677v4)
- **ResFiT**: [B]. The base is ACT on the real robot. The residual sees the observation plus the base action at every control step, and the critic scores the full action. [arXiv 2509.19301](https://arxiv.org/html/2509.19301v2)
- **ACT latent as a steering knob**:
  - A forensic re-run of ACT's CVAE ablation [C, single-author preprint] found that "the published drop does not reappear". The sampled latent gives little reconstruction benefit, and ACT sets z = 0 at inference. [arXiv 2609.16745](https://arxiv.org/abs/2609.16745)
  - No paper doing RL over ACT's z was found. The nearest analogues:
    - ZPRL, an RL residual on a VIB bottleneck latent of a flow policy [C]. [arXiv 2605.19919](https://arxiv.org/abs/2605.19919)
    - PLAS, RL over a CVAE latent with a fixed decoder for offline RL, 2020 [C]. [arXiv 2011.07213](https://arxiv.org/pdf/2011.07213)
- **PAC-ACT**: [C, preprint July 2026, revised Nov 2026].
  - Method: chunk-level actor-critic with an ACT-based actor and a hybrid behaviour-prior constraint.
  - Result: the only figure given is a 46x drop in the share of force readings above 60 N on an industrial "Contour" task.
  - The abstract reports no success rates, simulator or step counts. [arXiv 2607.09590](https://arxiv.org/abs/2607.09590)
- **Course projects**: [C]. Stanford CS224R projects that wrapped a frozen ACT in a Gaussian head with PPO, or ran chunked RL on sim ALOHA, report stability and exploration as the main difficulties. [CS224R project](https://cs224r.stanford.edu/projects/pdfs/rda-submission.pdf), [CS224R report](https://cs224r.stanford.edu/projects/pdfs/final_report.pdf)
- **Chunk-space RL**: Q-chunking runs TD learning over whole chunks (NeurIPS 2025) [C]. [arXiv 2507.07969](https://arxiv.org/abs/2507.07969)
  - RECAP conditions a chunked flow VLA on an advantage token, with no RL gradient through the actions [B]. [arXiv 2511.14759v2](https://arxiv.org/html/2511.14759v2)
  - RECAP's advantage token is architecture-agnostic: it is just one more conditioning input.
- **2026-11-15 report**: the "literal RL token on ACT" was judged to have no implementation, and a SmolVLA attempt got worse. This comes from the vault report `08 Modules/(C) RL for the Last Millimetres, Full Research Report (Nov 2026).md`, via its memory summary [D], and was not re-checked.

### Inferences
- [D] **Ranking for B.L.U.S.H's ACT (chunk 100, all 100 executed open loop = 3.3 s blind at 30 Hz):**
  1. **A per-step bounded residual**, off-policy (ResFiT / Policy Decorator / PLD style). It turns the 3.3 s open-loop chunk into closed-loop control exactly at the mm-level close, which is where B.L.U.S.H fails.
  2. **An advantage-conditioned ACT** (RECAP-style token). It needs no online RL loop, only a value function and rollouts.
  3. **Steering ACT's z.** It is weak in principle, since z is unused at test time and the latent appears near-collapsed. It would need retraining with an informative latent first.
  4. **Whole-ACT PPO or chunk-level actor-critic.** Too sample-hungry and unproven.
- [D] A residual added on top of a 100-step open-loop chunk must be able to act within the chunk, at every step. ResFiT and ResiP both do exactly that.
- [D] A residual cannot shorten or re-time a chunk. So "close too early / too near the fingertips" is fixable only if a bounded per-step correction can hold the jaw open or push deeper while the base says "close". That argues for including the gripper channel in the residual, with its own bound.

### Gaps
- No paper reports RL on an ACT base in simulation with numbers that could be read here: ResFiT's ACT result is real-world; the fetch did not state its sim base type, and its sim numbers are in figures.
- No paper reports a residual on a chunk as long as 100 steps.
- PAC-ACT's full text was not read.

---

## Q3. Reward design for cut-and-place: sparse versus shaped, sim-state rewards, reward hacking

### Takeaway
Nearly every method that worked used a **sparse binary success reward**:
- ResiP, ResFiT and SimpleVLA-RL used binary success.
- HIL-SERL used a learned binary classifier.
- RECAP used −1 per step plus a failure penalty.

Shaping was replaced by demo-anchoring: a bounded residual, demos in the buffer, and a critic warm-start.

The one directly documented exploit, SimpleVLA-RL's "pushcut", is the same kind of risk as B.L.U.S.H's lenient predicates (partly in the crate, a cut near the fingertips).

### Cited Findings
- **Sparse binary success**:
  - ResiP: 1 when the part pair is aligned, else 0 [B]. [arXiv 2407.16677v4](https://arxiv.org/html/2407.16677v4)
  - ResFiT: sparse binary reward [B]. [arXiv 2509.19301](https://arxiv.org/html/2509.19301v2)
  - SimpleVLA-RL: 1/0 outcome reward [B]. [arXiv 2509.09674](https://arxiv.org/html/2509.09674)
- **Learned success signals**:
  - HIL-SERL: a binary reward classifier from about 200 positive and 1,000 negative frames, >95% accurate [B]. [arXiv 2410.21845](https://arxiv.org/html/2410.21845)
  - RECAP: reward of 0 on success, −1 per step, a large negative on failure; Monte Carlo value targets [B]. [arXiv 2511.14759v2](https://arxiv.org/html/2511.14759v2)
  - Self-Improving Embodied FMs (NeurIPS 2025): a learned "steps-to-go" predictor. The reward is the drop in predicted steps-to-go between frames, plus a success detector [C]. [arXiv 2509.15155](https://arxiv.org/abs/2509.15155)
- **Exploits**:
  - **"Pushcut"** [B]: every demo grasps and places the can. After RL, the policy pushes it into place instead. Similar behaviour appeared on the place-A-to-B tasks. [arXiv 2509.09674](https://arxiv.org/html/2509.09674)
  - Classic specification-gaming cases include simulator-physics exploits. A walker hooked its legs together and slid, which was blamed on wrong assumptions about simulator physics [C, blog]. [DeepMind](https://deepmind.google/blog/specification-gaming-the-flip-side-of-ai-ingenuity/)
- **Bounded or anchored updates**:
  - The residual scale α, the "progressive exploration" schedule and the base kept frozen are what keep the residual policy smooth and close to the base. RL-only policies were jerky [A/C]. [Policy Decorator](https://arxiv.org/html/2412.13630)

### Inferences
- [D] **Candidate reward for a B.L.U.S.H close-and-cut residual.** The sim already has the predicates.
  - Terminal +1 if `CleanCut.held` (stalk still in the jaw 0.5 s after the cut); 0 otherwise, including a cut lost within 0.5 s.
  - For a later carry-and-place stage, use the strict all-fruit `in_crate` predicate, not the lenient "partly in the crate" rule. Otherwise RL will learn to drop trusses across the crate wall, which is already a frequent failure (the 11-29 drop autopsy).
- [D] **Optional shaping, risky.** A dense term on the stalk's depth in the jaw (`aim_cut.off_grip_mm`, which is already measured) directly targets the "cut too near the fingertips" failure.
  - Risk: the policy can learn to shove the jaw deep and press the stalk, as in S.H.E.A.R's "policy pressed the stem" rows.
  - Mitigation: use a capped potential-based term, and add penalties for contact force on stalk, peduncle and neighbouring fruit.
  - Always log the true task metric separately from the training reward.
- [D] **Sim-specific hacks to guard against.** Cutting via contact-solver artefacts (the blade "cuts" through creep), and catching the truss in the crate wall geometry. Penetration and contact-force limits belong in the termination check.

### Gaps
- No paper on reward design specifically for cut-and-hold harvesting with RL was found.
- No quantitative study of how often a shaped reward gets hacked in manipulation fine-tuning was found. The hits were anecdotes or course projects.

---

## Q4. Do RL-fine-tuned policies learn re-grasp or retry behaviours that the demos lacked?

### Takeaway
**Yes, partly.**
- Local corrections and precision fixes are well supported: ResiP removed "peg precision" failures and learned a side grasp; DPPO showed "more corrective behaviour"; PLD probing gave repositioning recoveries.
- Real-world re-grasping is reported qualitatively by HIL-SERL, which learns with RL from 20-30 demos rather than as a bounded residual.

But the bounded methods state plainly that behaviour stays near the base (ResFiT, DSRL), and RL cannot bootstrap from 0% success (SimpleVLA-RL).

For B.L.U.S.H: **RL is a plausible fix for the mm-level close. It is implausible for re-picking a dropped truss**, which the base never attempts and which needs a long new behaviour.

### Cited Findings
- **ResiP** [B]: on round_table (medium) the residual eliminated "Peg Precision" failures. It learned a side grasp absent from the demos and made "more decisive recoveries". [arXiv 2407.16677v4](https://arxiv.org/html/2407.16677v4)
- **DPPO** [B]: fine-tuned policies show "more corrective behavior, especially during insertion". They also tolerate injected action noise and perturbed initial states. [arXiv 2409.00588v3](https://arxiv.org/html/2409.00588v3)
- **PLD** [A]:
  - The base runs for a random T_base in [0, αT], then the residual takes over ("base policy probing"). This yields "diverse recovery behaviors, such as repositioning a cube before grasping".
  - Distilled PLD data beat human demos on LIBERO-90: 87.1 against 81.5%.
  - [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1)
- **HIL-SERL** [B]: re-grasps after a forced gripper opening, and releases and re-grasps a badly grasped USB plug. The paper attributes this to autonomous exploration and says imitation rarely achieves it. There is no quantitative recovery comparison. [arXiv 2410.21845](https://arxiv.org/html/2410.21845)
- **RECAP** [B]: removed a specific failure mode by RL alone, reaching 97%. [arXiv 2511.14759v2](https://arxiv.org/html/2511.14759v2)
- **Limits:**
  - ResFiT: "cannot discover fundamentally different strategies" [B]. [arXiv 2509.19301](https://arxiv.org/html/2509.19301v2)
  - DSRL: exploration is bounded by the base distribution [B]. [arXiv 2506.15799v2](https://arxiv.org/html/2506.15799v2)
  - SimpleVLA-RL: a 0% base gives no gain [B]. [arXiv 2509.09674](https://arxiv.org/html/2509.09674)
  - DemoStart's sim RL "can result in behaviors that don't follow the demonstrations closely" [C]. [arXiv 2409.06613](https://arxiv.org/abs/2409.06613)

### Inferences
- [D] **Split by B.L.U.S.H failure mode:**
  - **(a) Mm-level close / "cut too near the fingertips" (lost-at-the-cut).** This is the ResiP and HIL-SERL insertion pattern: a base that already arrives, plus a small closed-loop correction in the contact phase. A bounded residual is a good fit here.
  - **(b) A dropped truss is never re-picked.** The base has a 0% success rate on this sub-task (it never tries). A residual bounded near "carry an empty jaw to the crate" cannot invent "go back down, find the truss and re-grasp".
    - The fix is data: teacher demonstrations that start from drop states (DAgger from drop states), or a separate scripted or learned re-pick skill with a drop detector.
    - A read-only grep of `sim/truss_teacher.py` found no re-pick routine. That check is not conclusive.
- [D] PLD's "probe then take over" is structurally the same as B.L.U.S.H's existing HG-DAgger hybrid (`eval_truss --hybrid --rejoin`), but with an RL residual in place of the scripted teacher. That matters where the teacher can't finish from the policy's states.
  - Internal fact (`outputs/notes/2026-11-29_v7/PREDICTIONS.md` §6; `research_notes/Truss grip and carry research/own_sim_measurements.md` around line 1500), v7 DAgger trial on 40 scenes:
    - The teacher's takeovers were kept (finished and judged good) in about 10 of 17 cases.
    - The full run kept 300 episodes from 1,252 scenes.
    - So the scripted teacher does not finish every state the policy reaches. That only partly weakens the 11-15 premise that "the teacher already is the finisher".
    - ⚠️ The often-quoted "10 of 14 stuck takeovers never cut alone" is the POLICY left alone, not the teacher failing.

### Gaps
- No paper was found that measures recovery quantitatively, e.g. a recovery rate after an injected drop, before and after RL.
- No RL paper was found on deformable or hanging objects (truss, cut stalk) with recovery.

---

## Q5. Lighter non-RL self-improvement with the simulator: filtered BC, iterative BC, AWR/RWR, success-filtered DAgger

### Takeaway
**Filtered BC (retraining on the policy's own successes) gives small, inconsistent gains.**
- +5.5 and +11.8 pp in one 2026 comparison where value-based methods gave +55 to +67 pp.
- It is reported to saturate.

**Value-weighted or advantage-conditioned variants are much stronger:**
- RECAP's advantage token beat AWR and PPO.
- RL-100 credits iterative offline RL on its own rollouts with "most of the improvement".

Distilling RL residual rollouts beats both base-rollout BC and human demos (PLD). For B.L.U.S.H, teacher-labelled DAgger remains the cheapest correction source, as long as the teacher can finish from the policy's states.

### Cited Findings
- **Filtered BC against value-based methods** (MiDAS paper, CMU) [B, preprint 2608.11363; π0.5 base, 1 demo per task, 3 seeds]. Success, BC → DSRL → filtered BC → DICE-RL → MiDAS:

  | Benchmark | BC | DSRL | Filtered BC | DICE-RL | MiDAS |
  |---|---|---|---|---|---|
  | LIBERO-Long | 33.5 | 33.5 | 39.0 | 89.3 | 91.2 |
  | RoboCasa | 22.2 | 19.1 | 34.0 | 69.3 | 89.3 |

  - The authors: filtered BC and DSRL give "smaller and less consistent improvements".
  - Source: [arXiv 2608.11363](https://arxiv.org/html/2608.11363).
- **PLD, data source compared** [A], LIBERO-90 at full coverage:
  - Base-policy rollouts (= self-imitation): 48.8%
  - Human demos: 81.5%
  - PLD residual rollouts: 87.1%
  - On LIBERO-10 long-horizon tasks, PLD data beat base rollouts but trailed human demos. [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1)
- **RECAP** [B]: AWR is "reasonable but slower, lower throughput"; PPO "struggled". The advantage-conditioned policy with a Monte Carlo value function was best. One iteration often gives significant gains. [arXiv 2511.14759v2](https://arxiv.org/html/2511.14759v2)
- **RL-100** [C]: iterative offline RL on a growing buffer of its own rollouts "delivers most of the improvement", and online RL only mops up rare failures. [arXiv 2510.14830](https://arxiv.org/abs/2510.14830)
- **Search-snippet reports, not opened** [C]:
  - A robotic-chess VLA study found no variant beat BC beyond eval noise; filtered BC was only slightly ahead at intermediate budgets. [arXiv 2611.12676](https://arxiv.org/pdf/2611.12676)
  - An iterative collect-filter-retrain loop "saturates after the initial rise". [ReGuide, arXiv 2606.28939](https://arxiv.org/html/2606.28939v1)
- **Self-Improving Embodied FMs** (NeurIPS 2025) [C]: BC plus a steps-to-go head, then online self-improvement. Reported as more sample-efficient than collecting more imitation data. [arXiv 2509.15155](https://arxiv.org/abs/2509.15155)
- **Prior internal work** [D]: DAgger and DART recovery data were already covered in the 11-29 notes (`bc_training_failure_modes.md` §4), and v7 already contains about 300 HG-DAgger episodes. That is not repeated here.

### Inferences
- [D] For B.L.U.S.H, **filtered BC on its own successes is the weakest lever.** At about 62% success, its successes already resemble the teacher's data. Selecting them teaches little about the 38% of failures, consistent with base-rollout data at 48.8% in PLD.
- [D] **Cheapest strong non-RL option: advantage-conditioned ACT (RECAP-style).**
  - Steps:
    1. Record about 2-4k policy rollouts in sim. These come free with evaluations: about 1 laptop-day.
    2. Label Monte Carlo returns from the sim predicates.
    3. Fit a small value head.
    4. Add a binary "advantage" input to ACT, with random dropout.
    5. Retrain on teacher data (all positive) plus rollouts (thresholded).
    6. Deploy with advantage = positive.
  - Cost: one normal ACT training run on Kaggle/Colab, plus about a day of code.
  - Evidence base: one strong paper (RSS 2026) on a VLA, not on ACT.
- [D] AWR / RWR are a weaker version of the same thing (per RECAP). Use them only if the conditioning input is impractical.

### Gaps
- No sim study was found that runs success-filtered DAgger with a scripted teacher compared against RL on the same task.
- The ReGuide and chess papers were not opened, so their numbers are snippet-level.
- No paper was found applying advantage conditioning to ACT.

---

## Q6. Throughput needed against what B.L.U.S.H has (CPU MuJoCo, 3 cameras at 320x240)

### Takeaway
**Sim speed is binding only for PPO-family methods.** ResiP's 40M-500M steps would take months here. At about 200k control steps per hour, a 75k-250k-step off-policy residual (ResFiT, PLD) is hours of sim.

The binding limits for off-policy are instead replay memory and the learner on the 6 GB laptop GPU. A 200k-step buffer of three 320x240 RGB frames is about 138 GB.

That points to a **state-based residual (privileged sim state), later distilled into the image ACT**: the PLD / ResiP / DemoStart recipe. A GPU sim port (MJX / Warp, ManiSkill3, Isaac) is needed only for PPO-scale work.

### Cited Findings
- **ResiP**: 1,024 parallel envs (IsaacGym), up to 500M steps [B]. [arXiv 2407.16677v4](https://arxiv.org/html/2407.16677v4)
- **ResFiT**: 75k-200k steps in sim, against about 40M for the PPO residual. The learner, not data collection, was the bottleneck [B]. [arXiv 2509.19301](https://arxiv.org/html/2509.19301v2)
- **PLD**: 250k online steps per task [A]. [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1)
- **MuJoCo Playground** [B, preprint / tech report]. [arXiv 2502.08844](https://arxiv.org/html/2502.08844v1)
  - Pixel-based Franka pick-cube: 64x64 RGB at about 37,000 env steps/s, trained in about 10 min on one RTX 4090 (Madrona batch renderer).
  - State-based Franka PickCube: 140,386 steps/s on an A100.
- **ManiSkill3** (an ICLR 2025 listing turned up in search, but the main venue was not confirmed): [C], authors' own benchmark.
  - Simulation plus rendering up to 30,000+ FPS on a 4090 (one 128x128 camera).
  - GPU memory becomes the bottleneck. A 200k replay buffer of one 128x128 camera needs at least 9 GB. [arXiv 2410.00425](https://arxiv.org/abs/2410.00425)
- **DemoStart** [C]: a feature-based (privileged-state) RL teacher in sim, distilled into an RGB + proprioception student. Zero-shot real success: 97 / 64 / 97% on three tasks. [arXiv 2409.06613](https://arxiv.org/abs/2409.06613)
- **ResiP distillation** [B]: residual rollouts were distilled into a vision student. Scaling synthetic data from 10k to 100k moved success only from 78 to 80%, which the authors attribute to the distillation process. [arXiv 2407.16677v4](https://arxiv.org/html/2407.16677v4)
- **Counter-evidence to "hours of sim"** [A/C]: Policy Decorator's progressive-exploration horizon H alone is 30k-8M steps per task (for example 8M on PegInsertion with a BeT base). Some tasks clearly needed millions of steps. [arXiv 2412.13630](https://arxiv.org/html/2412.13630)
- **Internal reset mechanism** [D]: `sim/dagger_truss.py` already restores mid-episode states by "Rebuild + replay instead of mj_getState/mj_setState: the cutters and the detacher keep their state in Python". It replays the stored policy actions physics-only up to the takeover frame. `eval_truss --hybrid --rejoin` exists as well.

### Inferences
All of the following are [D].
- **B.L.U.S.H throughput.** 100 episodes of up to 750-1,350 steps in 25 min on 3 workers works out to about 60-90 control steps/s in total, or about 200-300k steps/h and about 5M steps/day.
  - That is with ACT inference only once per 100-step chunk.
  - A per-step residual with three-camera rendering every step would be slower: rendering cost per step was not measured.
- **Fit to each method.**
  - Off-policy residual (75k-250k steps): about 1-2 h of sim per run, about 1 day including learner time and seeds.
  - PPO residual (40M-500M steps): about 8-100 days on this machine. Infeasible.
- **Shorter episodes.** Training only the close-and-cut segment, reset from saved pre-close states (about 2-4 s = 60-120 steps each), cuts the steps per trial roughly 10x. It also focuses all the data on the failing phase.
  - Resets would reuse `dagger_truss.py`'s rebuild-and-replay. Each reset therefore costs a physics-only replay of the 10-20 s prefix. That is unmeasured, but probably much cheaper than a rendered step.
  - An RL-ready wrapper around it (gym-style reset/step for the close segment) does not exist, as far as a grep shows.
- Policy Decorator's millions-of-steps horizons are the counter-case. If the close needs that much, even off-policy is days to weeks here.
- **Memory.** Three cameras × 320×240×3 B = 0.69 MB per step.
  - A 200k-step buffer is about 138 GB, which does not fit in 30 GB RAM.
  - Downscaled to 3 × 84×84 it is about 12.7 GB, which fits but is tight next to the sim workers.
  - A state-based residual is about 100 floats per step: about 80 MB for 200k steps.
- **Deployment.** A state-based residual uses privileged sim state (stalk pose relative to the jaw), so it cannot run on the real arm. It must be distilled into the image ACT, PLD-style: SFT on successful hybrid rollouts.
  - Sim deployment would also be "privileged".
  - The distilled ACT is what counts. ResiP's flat 78 → 80% under 10x more synthetic data, which its authors blame on distillation, suggests some of the gain may be lost.
- **GPU sims.** Porting the truss (composite stalk, cut mechanics, spring pads) to MJX or MJWarp is unproven: feature coverage for this scene is unknown. Porting to ManiSkill3 or Isaac means rebuilding the scene. The 11-15 report estimated 40-80 h for a port. Worth it only if PPO-scale or DPPO-style whole-policy RL becomes the goal.

### Gaps
- Per-step rendering cost of B.L.U.S.H's three cameras was not measured. No compute jobs were run, per the brief.
- No public benchmark was found for MJX or MJWarp with a cut and composite truss.
- Learner speed of a ResFiT-size critic ensemble with UTD 4 on an RTX 1000 Ada (6 GB) is unknown.

---

## Q7. Feasibility for B.L.U.S.H now: re-checking the 2026-11-15 "not yet", with a costed path

### Takeaway
**Verdict: still "not yet" for RL as the main lever. It is softened to "a bounded, cheap residual pilot is justified after the non-RL steps, if mm-level close failures remain."**

The main new evidence since 11-15 is **PLD (ICLR 2026)**. Residual RL on the policy's own states, then distillation by SFT, beat both human demos and self-rollout data. That is the closest published recipe to an ACT-plus-teacher sim pipeline.

Smaller new points:
- The ACT latent is not a usable steering knob, so there is no cheap DSRL analogue.
- Filtered BC on the policy's own successes is weak.
- RECAP (RSS 2026) makes advantage-conditioning a credible non-RL middle step.
- Internally, the scripted teacher finished and kept only about 10 of 17 takeovers in the v7 DAgger trial. So "the teacher already is the finisher" holds only partly.

ResFiT (ACT base on the real robot, 75k-200k vs about 40M steps) was already in the 11-15 report and is not new.

RL will not teach re-picking a dropped truss. That stays a data and teacher problem.

### Cited Findings
- **The 11-15 verdict** [D, from the vault report `08 Modules/(C) RL for the Last Millimetres, Full Research Report (Nov 2026).md`, read via its project-memory summary, not re-opened]:
  - "Fix the aim before adding RL."
  - If RL is tried: a small capped per-step residual on a frozen ACT, off-policy, short episodes reset from saved hand-off states, built from the ResFiT code. Not PPO, not whole-ACT, not an RL token.
  - Proposed order: hybrid score → diagnostics → repair the base → snapshot harness → non-RL local last-stage policy → RL residual only if that stalls.
- **New, supporting a residual pilot**:
  - PLD [A]: off-policy residual, 250k steps, Cal-QL critic warm-start on 50 successful base rollouts, residual scale 0.1-0.5. Distilled data beats human demos (LIBERO-90: 87.1 against 81.5%) and base rollouts (48.8%); real cube 30/30 against 16/30 (RLPD data) and 10/30 (human). [arXiv 2511.00091](https://arxiv.org/html/2511.00091v1)
  - RECAP [B]: advantage-conditioning beat AWR and PPO on a VLA. [arXiv 2511.14759v2](https://arxiv.org/html/2511.14759v2)
  - Policy Decorator [A/C]: a bounded α plus progressive exploration made the residual stable and smooth. [arXiv 2412.13630](https://arxiv.org/html/2412.13630)
- **Cautioning**:
  - ResFiT: behaviour stays near the base [B]. [arXiv 2509.19301](https://arxiv.org/html/2509.19301v2)
  - SimpleVLA-RL: RL needs base competence; a 0% base gives nothing [B]. [arXiv 2509.09674](https://arxiv.org/html/2509.09674)
  - ResiP: distilled success flat at 78 → 80% for 10x more synthetic data [B]. [arXiv 2407.16677v4](https://arxiv.org/html/2407.16677v4)
  - The ACT latent appears to carry little information [C]. [arXiv 2609.16745](https://arxiv.org/abs/2609.16745)
  - Policy Decorator: exploration horizons up to 8M steps on some tasks [A/C]. [arXiv 2412.13630](https://arxiv.org/html/2412.13630)
- **Internal** [D], `outputs/notes/2026-11-29_v7/PREDICTIONS.md` §6 and `research_notes/Truss grip and carry research/own_sim_measurements.md` (about line 1500), v7 DAgger trial:
  - Teacher takeovers were kept in about 10 of 17 cases.
  - Half the stuck hand-overs were an open jaw hovering 2-3 cm short.
  - The full run kept 300 of 1,252 scenes.
  - "10 of 14 stuck takeovers never cut alone" describes the policy without the teacher.
- **Internal** [D], `research_notes/Harvest policy failures and fixes/own_day1_findings.md`, 11-29 funnel for v6 20k (an older policy than the current v7 best):
  - 25 never cut.
  - 7 lost within 0.5 s of the cut.
  - 13 cut and held but not in the crate (7 of the 16 re-failed drops lie across a crate wall).
  - 49 succeeded.
  - Lost cuts sit mostly too near the fingertips: median −1.6 to −8.3 mm across checkpoints.

### Inferences
All of the following are [D] estimates.
- **Step 0: no RL (about 1-2 days of code, no extra GPU).**
  - Build the **v7 funnel** on the 200 held-out scenes from existing logs: never-cut, lost-at-cut, held-not-delivered, across-the-wall.
  - Measure the per-step render cost.
  - Wrap `dagger_truss.py`'s rebuild-and-replay as a reset-to-pre-close-state function, about 1 s before the policy's first close.
- **Step 1: cheapest learning fix (about 1 day of code plus 1 ACT training run on Kaggle/Colab).**
  - Advantage-conditioned ACT (RECAP-style) on teacher data plus about 2-4k of the policy's own recorded rollouts, with a Monte Carlo value from the sim predicates.
  - Continue teacher DAgger where the teacher can finish.
  - Expect a modest gain at best. It is evidenced on a VLA (RSS 2026), not on ACT.
- **Step 2: state-based bounded residual pilot on the close-and-cut segment only.**
  - **Trigger:** start only if, after Step 1, the v7 funnel shows the close itself as a large share of failures. That means "lost at the cut" plus "never cut, with the jaw near the stalk" together making up a third or more of failures. Also require that teacher takeovers from those states are often not kept.
  - Algorithm: off-policy TD3 or SAC with the ResFiT stabilisers (n-step 3, LayerNorm critic, UTD 2-4, 50/50 teacher-demo sampling). Optionally a Cal-QL warm-start, as in PLD.
  - Residual bound: α of about 5-10 mm and a few degrees per step, plus a gripper-channel bound.
  - Inputs: privileged stalk-in-jaw pose, joints, and the base action.
  - Reward: +1 on `CleanCut.held`; optionally a capped depth-in-jaw potential; penalties for pressing the stalk or peduncle.
  - Budget: 100k-250k steps of 60-120-step episodes, which is 1-4k resets. About 0.5-2 laptop-days including learner time and replay cost.
    - If it needs Policy-Decorator-scale millions of steps, stop.
  - **Go/no-go:** close-phase success on 200 held-out pre-close states beats the base by at least 15 pp, paired on the same states.
- **Step 3: distil (about 0.5 day of recording plus 1 ACT training run).**
  - Run hybrid rollouts PLD-style: ACT for a random fraction of the episode, the residual from the pre-close state on. Record about 1-2k successful episodes with the 3 cameras.
  - Add them to v7 and retrain ACT.
  - Expect only part of the residual's gain to survive (ResiP's flat distillation curve).
- **What RL will NOT fix:**
  - Re-picking dropped trusses. That needs teacher-from-drop-state DAgger or a scripted re-pick skill with a drop detector; a grep found no re-pick routine in `sim/truss_teacher.py`.
  - Trusses released across the crate wall. That needs a place-target fix or teacher data.
  - Both are cheaper as data than as RL.
- **What would flip the verdict to "do RL now":**
  - (a) The reset wrapper exists.
  - (b) The v7 funnel shows close-phase failures dominate.
  - (c) The teacher's takeovers from those pre-close states are often not kept, so DAgger cannot supply the fix.
  - (d) A 1-day state-residual pilot clears the go/no-go above.
- **What would justify PPO, DPPO or a GPU-sim port:** only a decision to RL-train the whole visuomotor policy rather than a residual. The evidence does not favour that for ACT.
- **Real arm:** RL's pay-off is likely larger on the real SO-101, where there is no scripted teacher. HIL-SERL, DSRL and ResFiT show real residual or steering gains in 15-90 min of robot time, on simpler tasks with human resets and labels.

### Gaps
- No published RL result exists on a hanging, deformable, cut-and-hold harvesting task, in sim or real.
- No ACT-base sim RL numbers were read. ResFiT's ACT result is real-world only, and the fetch did not state its sim base type.
- Whether a privileged-state residual's gain survives distillation into a 3-camera ACT is untested.
- The current v7 failure funnel was not available here; only the v6 20k funnel was. The Step 2 trigger depends on it.
- Why the 7 of 17 DAgger takeovers were not kept (teacher failure, or damage the policy had already done) was not broken down.
- Teacher re-pick capability was checked only by a grep.
- The 11-15 report itself was not re-opened, only its memory summary.
- Time figures are own estimates from the throughput arithmetic, not measured.
