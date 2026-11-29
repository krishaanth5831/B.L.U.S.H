# Action chunking, gripper action representation and statistical evaluation of imitation-learned manipulation policies

Research notes, 2026-11-29. Our setup: LeRobot ACT on a simulated 5-joint SO-101 with a cutting jaw; chunk of 100 joint-position targets (3.3 s at 30 Hz), whole chunk executed open loop; gripper = 1 continuous dim of 6 (0 = shut, 50 = open), L1 loss.

Tags used: **[sim]** = simulation result, **[real]** = real-robot result, **[toy]** = synthetic or diagnostic setup, **[code]** = taken from an official repo.

Where a number exists only in a figure that did not extract as text, it is listed under Gaps, not estimated.

---

## Q1. ACT (Zhao et al. 2023): chunk size and temporal ensembling ablations

### Takeaway
In ACT, chunking was the big win: with no ensembling, success rose from 1% at k=1 to 44% at k=100, averaged over 4 simulated settings, then dipped slightly at k=200/400. The paper attributes the dip to lost reactivity. Temporal ensembling (TE) was only a small win (+3.3% for ACT, each variant tuned separately), and it hurt VINN, a method that replays actions retrieved from the dataset. Neither ablation tests what we tested, which was executing fewer steps of a fixed k=100 policy.

### Cited Findings
- **Chunk-size ablation design [sim]:** k=1 means no chunking; k = episode length means fully open loop from the first observation. TE was **disabled** for these runs, and a separate policy was trained for each k. Success was averaged over 4 settings: 2 simulated bimanual tasks (cube transfer, bimanual insertion), each with scripted and human data — [ACT, arXiv 2304.13705, §VI-A](https://arxiv.org/abs/2304.13705)
- **Result [sim]:** "performance improves drastically from 1% at k = 1 to 44% at k = 100, then slightly tapers down with higher k." The authors attribute the dip at k=200 and 400 ("close to open-loop control") to "the lack of reactive behavior and the difficulty in modeling long action sequences" — [ACT §VI-A](https://arxiv.org/abs/2304.13705)
- **Chunking generalises [sim]:** adding chunking to BC-ConvMLP (output k×action_dim) and to VINN (retrieve the next k actions) shows the same trend, more chunking is better. ACT still beats both — [ACT §VI-A, Fig. 8a](https://arxiv.org/abs/2304.13705)
- **TE ablation [sim]:** each method's best success with vs without TE across the same 4 settings and different k. The runs with and without TE were tuned separately. BC-ConvMLP gained +4%, ACT +3.3%, and VINN "a performance drop". The authors' hypothesis: "a temporal ensemble mostly benefits parametric methods by smoothing out the modeling errors", whereas VINN replays ground-truth actions — [ACT §VI-A, Fig. 8b](https://arxiv.org/abs/2304.13705)
- **TE mechanism:** the policy is queried every timestep, and all predictions made for the same timestep are averaged with weights w_i = exp(−m·i), **where w_0 is the weight of the oldest action**. A smaller m incorporates new observations faster. The authors call it unlike ordinary smoothing because only predictions for the same timestep are averaged — [ACT §IV-A](https://arxiv.org/abs/2304.13705)
- **Defaults:** chunk size 100, β (KL weight) 10, 4 encoder / 7 decoder layers, hidden 512, batch 8, lr 1e-5, dropout 0.1. Actions are absolute joint positions (14-D bimanual), on ALOHA at 50 Hz — [ACT Table III, §IV-C](https://arxiv.org/abs/2304.13705)
- **L1 vs L2 [real/sim, qualitative only]:** "We use L1 loss for reconstruction instead of the more common L2 loss: we noted that L1 loss leads to more precise modeling of the action sequence." The authors also noted "degraded performance when using delta joint positions as actions instead of target joint positions." No numbers are given. (Algorithm 1 in the PDF writes MSE; the body text says L1, and LeRobot's port uses L1, see below.) — [ACT §IV-C](https://arxiv.org/abs/2304.13705)
- **CVAE ablation [sim]:** on scripted data, removing the CVAE "makes almost no difference". On human data, success drops from 35.3% to 2% — [ACT §VI-B](https://arxiv.org/abs/2304.13705)
- **Evaluation protocol:** sim results average 3 seeds × 50 trials. Real tasks use 1 seed × 25 trials. Real final success rates: Slide Ziploc 88%, Slot Battery 96%, Cup Open 84%, Thread Velcro 20%, Prep Tape 64%, Put On Shoe 92% — [ACT §V](https://arxiv.org/abs/2304.13705)
- **Gripper-timing failure [real]:** Thread Velcro falls from 92% at stage 1 to 20% final. One named failure mode: "the right arm closes its gripper too early and fails to grasp the tail of the cable tie mid-air" — [ACT §V](https://arxiv.org/abs/2304.13705)
- **Gripper in ALOHA:** the leader's "handle and scissor" gives "continuous control of the gripper, instead of binary opening or closing". The gripper is a continuous joint target inside the 14-D action — [ACT §III](https://arxiv.org/abs/2304.13705)
- **High frequency matters [real, user study]:** in a 6-participant user study, dropping teleoperation from 50 Hz to 5 Hz made task completion 62% slower — [ACT §VI-C](https://arxiv.org/abs/2304.13705)
- **LeRobot ACT defaults [code]:** `chunk_size=100`, `n_action_steps=100` (whole chunk executed open loop), `n_obs_steps=1` (no history), `temporal_ensemble_coeff=None`, `use_vae=True`, `kl_weight=10.0`, `dropout=0.1`. TE requires `n_action_steps == 1` — [lerobot configuration_act.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/configuration_act.py)

- **LeRobot TE implementation [code]:** "wᵢ = exp(-temporal_ensemble_coeff * i) where w₀ is the oldest action". The docstring says the original ACT default is 0.01. The config only checks `n_action_steps == 1`, and does not check the sign of the coefficient — [lerobot modeling_act.py ACTTemporalEnsembler](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py)
- **L1 in code [code]:** LeRobot ACT computes `F.l1_loss` over all action dims, the gripper included, with equal weight — [lerobot modeling_act.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py)

Use for B.L.U.S.H: re-run TE with m swept downward from the value used earlier, through {0.01, 0.0, −0.01, −0.05, −0.1}. Larger m weights *older* predictions more. m=0 weights all predictions equally, and negative m (the config accepts it; `exp(-m*i)` just flips) weights the newest more. Use the same 50 fixed scenes as the open-loop baseline (paired) and log the final jaw-to-stem distance per run. If the ~10 mm shortfall shrinks as m falls, the shortfall comes from TE averaging stale predictions, not from the policy.

### Inferences
- **Our "fewer steps is worse" result is not contradicted by ACT.** ACT never ablated the execution horizon at fixed k. Its k-sweep retrained a policy per k with TE off. Our k=100 / execute-100 setup is ACT's best ablation point and LeRobot's default.
- **ACT's own guard against stale chunks was TE, and its gain was small (+3.3%).**
- **Why TE stops short (likely, untested).** With w_0 on the oldest prediction and a small m, the executed target at time t is dominated by predictions made up to 99 steps earlier, from observations taken before the arm got close. Example: if m = 0.01, the oldest-to-newest weight ratio is e^{0.99} ≈ 2.7, so old predictions get more weight than the newest. If those predictions systematically undershoot an approach that the newest prediction corrects, the average lags behind. This matches a stop ~10 mm short. RTC's argument (Q3) adds that averaging predictions which disagree yields an action none of them would take.
- **Our chunk is long in seconds.** It is 3.3 s, versus ACT's 2 s (100 steps at 50 Hz). That exceeds ACT's own setting, and BID's theory (Q3) says longer open-loop windows cost the most when the scene changes inside the window. A truss slipping out after the cut is exactly that case.

### Gaps
- Per-k numbers other than k=1 (1%) and k=100 (44%), the exact VINN drop, and the separate per-task numbers in Fig. 8a/8b did not extract from the PDF.
- ACT has no ablation of execution horizon at fixed k.
- No ablation of the gripper dimension.

---

## Q2. Diffusion Policy (Chi et al. 2023/2024): action/execution horizon and position vs velocity

### Takeaway
In Diffusion Policy, an action-execution horizon of 8 steps (T_a=8, T_p=16 in most rows of the hyperparameter table) was optimal for most tasks. Their real-world policies run at 10 Hz. That is a trade-off between temporal consistency and slow reaction. Position control beat velocity control for Diffusion Policy, while LSTM-GMM and BET did better with velocity. Position control with receding-horizon execution held peak performance at up to 4 steps of latency.

### Cited Findings
- **Notation:** T_o = observation horizon, T_p = action prediction horizon, T_a = action execution horizon. The paper calls the scheme receding-horizon control — [Diffusion Policy, arXiv 2303.04137](https://arxiv.org/abs/2303.04137)
- **Action-horizon trade-off [sim]:** "having an action horizon greater than 1 helps the policy predict consistent actions and compensate for idle portions of the demonstration, but too long a horizon reduces performance due to slow reaction time… found the action horizon of 8 steps to be optimal for most tasks that we tested." Fig. 5 (left) plots each task's success change relative to its maximum — [DP §5 / Fig. 5](https://arxiv.org/abs/2303.04137)
- **Latency [sim]:** "Diffusion Policy is able to maintain peak performance with latency up to 4 steps"; "velocity control is more affected by latency than position control, likely due to compounding error effects" — [DP Fig. 5 right](https://arxiv.org/abs/2303.04137)
- **Position vs velocity [sim]:** DP with position control "consistently outperforms" DP with velocity control, whereas BC-RNN (LSTM-GMM) and BET get worse when switched to position control. The authors' explanations:
  - multimodality is more pronounced in position mode, and DP models it well;
  - position control "suffers less than velocity control from compounding error effects and is thus more suitable for action-sequence prediction".
  — [DP §4.2, Fig. 4](https://arxiv.org/abs/2303.04137)
- **Observation horizon [sim]:** state-based DP is insensitive to T_o. Vision-based DP prefers a low T_o that is still >1, with 2 a good compromise — [DP Appendix, Fig. 14](https://arxiv.org/abs/2303.04137)
- **Idle actions:** pauses in demonstrations (repeated positions or zero velocities) make single-step BC-RNN and IBC "get stuck" in real-world tests. Chunked prediction tolerates them — [DP §4.3](https://arxiv.org/abs/2303.04137)
- **Evaluation protocol [sim]:**
  - Results are given as (max over checkpoints) / (average of last 10 checkpoints, saved every 50 epochs), "across 3 training seeds and 50 environment initializations (an average of 1500 experiments in total)".
  - A footnote admits a bug: only 22 environment initialisations were used for robomimic tasks.
  - The max-vs-average gap shows checkpoint noise. Examples, max/avg: LSTM-GMM on Transport-mh 0.62/0.20; BET on ToolHang-ph 0.58/0.20; DP-T on ToolHang-ph 1.00/0.87.
  — [DP Table 1, §5 Evaluation Methodology](https://arxiv.org/abs/2303.04137)
- **DROID setup:** DROID-style Diffusion Policy at 15 Hz used T=16 / X=8 (predict 16, execute 8 open loop); at 5 Hz it used T=8 / X=3 — [OpenVLA, arXiv 2406.09246, baseline description](https://arxiv.org/abs/2406.09246)

Use for B.L.U.S.H: keep absolute joint-position actions; DP supports them, and ACT reported delta actions as worse. Report every policy as both the best checkpoint and the mean of the last N checkpoints on the same scene set. Our past "best 20k" picks are max-over-checkpoints numbers, which DP Table 1 shows can overstate a policy by tens of points.

### Inferences
- **DP's T_a = 8 means 0.8 s of open loop for the real-world policies, which predict commands at 10 Hz, interpolated to 125 Hz ([DP real-world setup](https://arxiv.org/abs/2303.04137)); I did not check the sim control rates. Ours is 100 steps = 3.3 s, about 4× longer in wall-clock time than DP real and 12× longer in steps.** DP's finding is that reactivity is lost when T_a gets too long. The way to recover it without the jitter we saw at 25 steps is a consistency-preserving replanning scheme (Q3), not simply a shorter T_a.
- **DP's latency robustness comes from position targets.** Our absolute joint targets have the same property.

### Gaps
- The per-task action-horizon curves (Fig. 5 left) and the position-vs-velocity deltas (Fig. 4) are figure-only and did not extract.
- DP does not ablate horizon specifically around grasp/release events.

---

## Q3. Later work on chunk execution: BID, RTC, training-time RTC, adaptive chunking

### Takeaway
All of this later work frames chunked execution as a trade-off between consistency and reactivity:
- **BID:** the trade-off depends on environment stochasticity. BID sampling buys reactivity back (+32% relative over vanilla closed-loop in sim; +46% combined with EMA/TE).
- **RTC:** keeps chunks consistent while replanning asynchronously, and is the only method whose success keeps rising as the execution horizon shrinks.
- **TE:** performs poorly on multimodal tasks in these comparisons.

BID and inference-time RTC require a stochastic sampler (diffusion/flow). Our ACT decodes deterministically (z = 0), so applying them is not plug-and-play. Training-time RTC (prefix conditioning) is closer to architecture-agnostic.

### Cited Findings
**BID — Bidirectional Decoding (Liu et al., ICLR 2025)**
- **Theory:** "action chunking allows the learner to better capture the temporal dependencies in demonstrations but at the cost of reduced reactivity to unexpected states" — [BID, arXiv 2408.17355](https://arxiv.org/abs/2408.17355)
- **Toy diagnostic [toy]:** 1-D chain with an expert that pauses, varying action horizon h ∈ {1,2,3,5,7,10} and transition noise δ:
  - δ = 0 (deterministic): larger h is better, and h=10 matches the expert exactly (zero TV distance);
  - δ = 0.4: h=1 is best;
  - δ = 0.2: no monotonic pattern, and h=5 is best.
  — [BID §5.1](https://arxiv.org/abs/2408.17355)
- **Method:** at each step, BID samples a batch of candidate chunks and picks one by two criteria. "Backward coherence" favours candidates close to the previous chunk's still-unexecuted actions. "Forward contrast" favours candidates likely under a strong policy and unlikely under a weak (early-checkpoint) policy — [BID §4](https://arxiv.org/abs/2408.17355)
- **Results [sim]:** over 7 simulation tasks (diffusion policy, closed loop, 3 seeds), BID gives "32% relative improvements over the vanilla baseline". Combined with EMA (= temporal ensembling, λ=0.5 by default), the gain rises to 46%. Warmstart and EMA alone "lack robustness"; Warmstart degrades 3 of 7 tasks — [BID §5.2, Fig. 6–7](https://arxiv.org/abs/2408.17355)
- **Noise robustness [sim]:** under injected stochastic noise on Push-T, vanilla open-loop "exhibits a rapid performance decline as the environment becomes increasingly stochastic". Closed-loop BID was the most robust — [BID §5.2.3, Table 4](https://arxiv.org/abs/2408.17355)
- **TE decay is task-specific [sim]:** "The optimal decay rate varies by task, leading to a practical challenge of identifying a universal temporal ensembling strategy." The authors' explanation: averaging consecutive predictions helps when they follow the same latent strategy and hurts when strategies diverge — [BID App. A.4, Fig. 13](https://arxiv.org/abs/2408.17355)
- **Distance metric [sim]:** Square / Lift / Kitchen success:
  - Vanilla: 0.68 / 0.12 / 0.22
  - BID with L2: 0.76 / 0.58 / 0.64
  - BID with L1: 0.76 / 0.68 / 0.70
  - BID with cosine: 0.73 / 0.70 / 0.61
  — [BID Table 5](https://arxiv.org/abs/2408.17355)
- **Real [real]:** two dynamic tasks (Franka delivering into a moving cup; UR5 picking a cup pulled on a string), 20 episodes per method and setting. "In the dynamic picking task, BID achieves a 2x higher success rate than all other baselines" — [BID §5.3, Figs. 8–9](https://arxiv.org/abs/2408.17355)

Use for B.L.U.S.H: make ACT stochastic at inference by sampling z ~ N(0, I) instead of z = 0 and draw N=16 to 32 candidate chunks at every replan (every 10 steps, say). Pick the candidate with the smallest L1 distance to the unexecuted tail of the previous chunk (backward coherence only), and compare it paired against open-loop k=100 on the same scenes. Caveat: with kl_weight=10, ACT's z may carry little information, so first check candidate diversity, e.g. the spread of the jaw-close timestep across samples.

**RTC — Real-Time Chunking (Black, Galliker, Levine; Physical Intelligence, 2025)**
- **Execution horizon:** the paper names s the execution horizon (often ≈ H/2). "A long execution horizon reduces a policy's responsiveness to new information, while a short one increases the likelihood of mode-jumping, jerky behavior resulting from discontinuities between chunks" — [RTC, arXiv 2506.07339 §2](https://arxiv.org/abs/2506.07339)
- **Method:** the next chunk is generated while the current one executes. The first d actions (d = inference delay) are "frozen" because they are guaranteed to execute, and the rest are "inpainted" with guided flow sampling. A soft mask gives exponentially decaying weight to the overlapping actions. Works with any diffusion/flow policy, no retraining — [RTC §3](https://arxiv.org/abs/2506.07339)
- **Sim results [sim]:** 12 dynamic Kinetix tasks (force control, so there is no "hold position"), H=8, delays d=0–4, 2048 trials per data point, 95% Wilson intervals:
  - "TE performs poorly across the board, even with an inference delay of d = 0… averages of valid actions are not necessarily valid";
  - RTC outperforms BID, and the gap widens with delay, even though BID samples 64 chunks;
  - soft masking beats hard masking, most at small d;
  - "RTC is better able to take advantage of closed-loop corrections, always performing better with a decreasing execution horizon".
  — [RTC §4.1, Fig. 5](https://arxiv.org/abs/2506.07339)
- **Real results [real]:** π0.5 (H=50, Δt=20 ms) on 6 bimanual tasks, 10 trials per task per method, 480 episodes, 28 h of robot time.
  - Baseline "synchronous" executes s=25 and then pauses.
  - RTC has the best average throughput at all delays, statistically significant at +100 ms and +200 ms.
  - RTC "is completely robust to injected delay", while synchronous degrades linearly.
  - Both TE variants could not run at +100/200 ms because oscillations triggered the robot's protective stop.
  - On the precision task (light candle, no retries) RTC had a large final-score advantage.
  - Error bars are ±1 SEM.
  — [RTC §4.2, Fig. 6](https://arxiv.org/abs/2506.07339)

Use for B.L.U.S.H: copy RTC's sim sweep design. Plot success against execution horizon s ∈ {100, 50, 25, 10} separately for (i) plain replanning and (ii) a consistency-preserving variant (see training-time RTC below). Only the consistency-preserving curve should rise as s shrinks. If neither rises, reactivity is not our bottleneck.

**Training-time RTC (Black, Ren, Equi, Levine; Physical Intelligence, Dec 2025)**
- **Method:** inference delay is simulated during training, and the model is conditioned directly on the action prefix. "Requires no modifications to the model architecture or robot runtime, and can be implemented with only a few additional lines of code." It beats inference-time RTC at higher delays in sim and matches it on real tasks with π0.6 — [arXiv 2512.05964](https://arxiv.org/abs/2512.05964)

Use for B.L.U.S.H: an ACT-compatible version of RTC is training-time prefix conditioning. During training, feed the first d ground-truth actions of the target chunk into the decoder (e.g. as extra tokens) and train ACT to predict the remaining 100−d. At deployment, replan every s=10 to 25 steps, conditioned on the committed prefix. Test whether the drop-after-cut and wall-release failures fall without the 25-step jitter.

**Adaptive chunking**
- **AAC (Liang et al., CVPR 2026):** an inference-time method. It uses the "action entropy" of the current predictions as a cue for chunk size: high entropy gives short chunks and frequent replanning, low entropy gives long chunks. It is training-free and built on GR00T N1.5, a diffusion VLA. (I did not extract exactly how the entropy is estimated.) — [AAC, arXiv 2604.04161](https://arxiv.org/abs/2604.04161)
- **AAC results [sim]:** RoboCasa average 59.7 (default h=16) → 62.0, while fixed h=8 gives 61.2. LIBERO average 94.1 (h=16) → 95.0, while fixed h=8 gives 94.7. Fixed h=2 is much worse (47.0 RoboCasa / 90.2 LIBERO). The text says "We evaluate AAC using 100 rollouts" (the unit was not extracted) — [AAC Table 1, §4](https://arxiv.org/abs/2604.04161)

Use for B.L.U.S.H: before building anything adaptive, run fixed execution horizons {100, 50, 25} paired on the same scenes. AAC shows that a well-chosen fixed horizon gets most of the benefit.
- **Unread:** several 2026 papers appeared only as search snippets: DVAC (denoising-variance adaptive chunking, arXiv 2606.03847), attention-entropy chunking (arXiv 2609.00908), policy-aligned predictive verification (arXiv 2610.21434), SparkVLA (arXiv 2608.16172). None was opened, so no numbers are reported here.

**Corroborating: full-chunk open loop can be best**
- **OpenVLA-OFT [sim]:** with chunk K=8, the authors "execute full chunks before replanning, which we find improves both speed and performance" on LIBERO — [OpenVLA-OFT, arXiv 2502.19645 §IV-A](https://arxiv.org/abs/2502.19645)

Use for B.L.U.S.H: OFT's full-chunk result is evidence for our own. Before blaming the 100-step horizon, train one ACT with chunk_size=50 executed in full (1.7 s), and compare it paired with the current k=100 policy. This separates "chunk too long" from "partial execution is harmful".

Use for B.L.U.S.H (adaptive-chunking proxy for ACT, building on AAC): Sample K z-draws at each replan and measure the spread of the predicted jaw channel and end-effector path. Execute a short prefix (e.g. 10 steps) when the spread is high (contact phases: approach-to-cut, release) and the full chunk when it is low (transit). Compare paired against fixed k=100.

### Inferences
- **Why 25-step execution and TE hurt our policy.** BID and RTC describe both failure mechanisms we likely hit:
  - Replanning more often without a consistency mechanism switches between chunks that disagree (jerk, mode-jumping).
  - TE averages chunks that disagree into an invalid action (RTC: TE "performs poorly… even with d = 0").
  The fix is consistency-preserving replanning (backward coherence, prefix conditioning or inpainting), not a shorter horizon alone.
- **AAC's gains are small.** The improvement over the best fixed horizon is ~1 point, which is within typical evaluation noise at 100 rollouts per task (see Q5). The robust lesson is "don't use extreme short horizons", not "adaptive is much better".
- **Wall-clock open-loop window vs drops.** RTC and π0 use H=50 at 50 Hz (1 s) with s≈25 (0.5 s). Our 3.3 s open-loop window is long by comparison. A truss drop mid-carry can go unnoticed for up to 3.3 s simply because no new observation is consumed.

### Gaps
- None of these papers tests chunk execution specifically on a cut-then-hold event, or ablates around grasp/release moments.
- BID and RTC numbers for individual tasks are figure-only.
- No published BID or RTC applied to a CVAE-ACT with deterministic decoding was found.

---

## Q4. Gripper action representation: continuous vs binary/classification, separate heads, loss weighting

### Takeaway
I found no clean published head-to-head that swaps only the gripper head (continuous L1 vs binary/BCE) and measures grasp/release timing. Practice splits into three camps:
- binned per-dimension classification of a continuous closedness value (RT-1, OpenVLA);
- continuous regression or generative modelling of the gripper as just another dimension (ACT, π0, OpenVLA-OFT);
- binarised gripper labels in dataset preprocessing (Octo on Bridge), or a separate BCE head with a small weight (several VLA papers, not verified here).

The closest evidence (Oct 2026) says discrete/categorical heads represent sharp, step-like transitions better. It also finds that continuous heads emit gripper commands outside the demonstrated values far more often (0.78–0.94 vs ~0.22 of commands).

### Cited Findings
- **RT-1 [real]:** each action dimension is discretised into 256 bins. The 7 arm dimensions include "opening of the gripper", so gripper closedness is a continuous quantity in 256 bins, not a binary. For Kuka data, "we transform the binary gripper-close command into a continuous gripper-closedness command". Replacing the discretised actions with a continuous Gaussian gave "a significant decline in performance" because "the Gaussian distribution captures only a single mode" (this is all-dims, not gripper-only) — [RT-1, arXiv 2212.06817](https://arxiv.org/abs/2212.06817)
  - Use for B.L.U.S.H: test whether the jaw channel is multimodal in our demos. Histogram the jaw value at each phase (pre-cut, post-cut carry, release). If the carry phase has two clusters (partly open vs shut), L1's median can sit between them.
- **OpenVLA:** "we discretize each dimension of the robot actions separately into one of 256 bins", with the bin width "to uniformly divide the interval between the 1st and 99th quantile of the actions in the training data". The gripper is one of the 7 dimensions — [OpenVLA, arXiv 2406.09246 §3](https://arxiv.org/abs/2406.09246)
  - Use for B.L.U.S.H: if we try a classified jaw, set bin edges from jaw-value quantiles rather than min/max, so rare outliers don't waste bins.
- **Octo / OXE data pipeline [code]:** `binarize_gripper_actions` "Converts gripper actions from continous to binary values (0 and 1)… intermediate values [relabelled] based on the state that is reached _after_ those intermediate values". It is used in the Bridge dataset transform — [octo data_utils.py](https://github.com/octo-models/octo/blob/main/octo/data/utils/data_utils.py), [oxe_standardization_transforms.py](https://github.com/octo-models/octo/blob/main/octo/data/oxe/oxe_standardization_transforms.py)
  - Use for B.L.U.S.H: relabel the jaw target Octo-style (each transition snaps to the state reached afterwards) in a copy of the dataset, and retrain. This tests whether sharper jaw labels alone reduce in-between commands.
- **π0:** flow matching over continuous action chunks, H=50, gripper included as an action dimension — [π0, arXiv 2410.24164](https://arxiv.org/abs/2410.24164) (I did not verify how π0 normalises or post-processes the gripper.)
  - Use for B.L.U.S.H: none directly. It only confirms that "gripper as one continuous dimension" is also the default in large VLAs.
- **OpenVLA-OFT [sim]:** continuous actions (all dims, gripper included) trained with L1 regression beat discrete tokens by ~5% absolute on LIBERO, and "L1 regression and diffusion variants achieve comparable performance". Parallel decoding + chunking add +14% absolute over autoregressive OpenVLA. Overall LIBERO goes from 76.5% to 97.1%, over 500 trials per suite — [OpenVLA-OFT §IV-B, Table I](https://arxiv.org/abs/2502.19645)
  - Use for B.L.U.S.H: keep L1 for the arm joints. OFT says it is competitive, so only the jaw channel's representation is worth ablating.
- **"When Do Discrete Actions Make Good Continuous Controllers?" (Yi et al., CMU/Amazon FAR, Oct 2026):**
  - Across RoboMimic, LIBERO/RoboCasa and real tasks, "discrete action prediction, even the most naive, uniform-bin quantization, can match or even outperform continuous-action policies in task success rate" [sim+real].
  - The bottleneck for discrete policies is "factorization error", not precision.
  - Their action format uses "a binary gripper coordinate ag ∈ {0, 1}" in end-effector space.
  - On synthetic targets [toy]: smooth targets favour continuous regression (CR error ~250× lower than discrete regression). On a square-wave target, discrete regression has "3.2 times lower MSE and 4.5 times lower MAE than CR"; "The regression heads follow the steps but round off the corners, while the categorical heads jump to the next bin right at the edge… The logits can change smoothly while the decoded bin jumps, which lets the model represent sharp transitions."
  - In an appendix diagnostic of held-out predictions: "the fraction of gripper commands outside the demonstrated values is about 0.22 for discrete heads and 0.78–0.94 for continuous heads" (bin-scale tolerance; the demonstrated values are binary here).
  — [arXiv 2610.20429](https://arxiv.org/abs/2610.20429)
  - Use for B.L.U.S.H: measure our own version of the gripper-support metric. Compute the fraction of predicted jaw commands during the carry phase that lie outside the range of jaw values seen in carry-phase demos (± a 2-unit tolerance).
- **Separate BCE gripper heads (search snippets only, unverified):** one 2026 VLA/inverse-dynamics paper trains L1 on end-effector offsets plus BCE on gripper open/close with a small weight ([arXiv 2605.29577](https://arxiv.org/abs/2605.29577)); ActionMap uses a cross-entropy gripper heatmap ([arXiv 2606.06904](https://arxiv.org/abs/2606.06904)). Neither reports a gripper-only ablation in what I saw.
  - Use for B.L.U.S.H: arm (c) below.
- **Gripper-timing failures in ACT itself [real]:** ACT's Thread Velcro failure "closes its gripper too early" — [ACT §V](https://arxiv.org/abs/2304.13705)
  - Use for B.L.U.S.H: add "jaw event timing error" (predicted vs demo-like close/open step relative to the cut) as a logged metric in every eval.

Use for B.L.U.S.H (combined ablation): run three arms on the same trained checkpoint, on the same paired scene set, logging the timestep and position of jaw close/open relative to the cut and to the crate-wall plane:
- (a) continuous jaw, as now;
- (b) execution-time binarisation of the jaw channel with hysteresis, e.g. command shut if the prediction is < 20 and open if > 35, otherwise hold the last command;
- (c) a retrained policy with an added 2-class jaw head (BCE, weight 0.1–1.0) whose argmax drives the jaw, with labels relabelled Octo-style to the state reached after each transition.
Arm (b) needs no training and tests whether in-between jaw values loosen the grip during the carry.

### Inferences
- **A continuous L1 jaw may command partially-open values during the carry.** This is a hypothesis to check. The 0.78–0.94 out-of-support finding was measured against *binary* gripper demos, whereas our jaw demos are continuous, so it transfers only loosely. For a cutting jaw holding a truss after the cut, a few millimetres of drift toward "open" during the carry could explain the truss falling out. Check by plotting the commanded jaw value from cut to release in failed vs successful episodes.
- **The "rounded corners" effect.** A regression head smears a step-like release over several steps, so the release timing becomes a function of the chunk's averaged trajectory. In a long open-loop chunk, this can place the release where the demos' mean release position lies. That is not necessarily inside the crate if demonstrations release at varied positions (multimodality averaged by L1 + z=0).
- **ACT's L1 + CVAE with z=0 returns roughly one conditional mode/median per chunk.** For a multimodal release location, the median can land between modes, e.g. across the wall. RT-1's Gaussian-vs-bins ablation argues the same point in general form.

### Gaps
- No primary-source head-to-head of continuous vs binary gripper representation on grasp/release timing was found.
- Loss-weighting ablations for the gripper dimension: none found.
- RT-2 and Octo's handling of the gripper in their action heads was not verified beyond the Bridge preprocessing code.

---

## Q5 (objective c). Making a policy react to a lost grasp: event-triggered replanning, history/proprioception, force/current input

### Takeaway
IL policies trained only on successful demos tend to proceed to the post-grasp phase even when the grasp has failed. This was shown explicitly [real] for forced empty closes. The documented fixes are:
- a signal that distinguishes "closed on object" from "closed on nothing" (force/effort or pseudo-tactile gripper feedback), ideally combined with a low-level controller that turns an empty close into an open state the policy has seen;
- force as an input, which made ACT recover from missed grasps;
- runtime monitors that detect erratic or stalled behaviour and trigger replanning.
Naive history conditioning often hurts (copycat / spurious correlations) unless regularised.

### Cited Findings
- **Pseudo-tactile gripper feedback (Yang et al., 2025/2026) [real]:**
  - They simulated a slip as the gripper closing before the grasp pose. "The policy failed to recognize the unsuccessful grasp and instead transitioned directly to the post-grasp stage, outputting a 'pull' action despite not having secured the handle."
  - Root cause, "gripper state ambiguity": the observation is identical for grasp-close and empty-close. Humans rely on tactile feedback during teleop; the policy only sees the commanded gripper state.
  - Fix: a low-level closed-loop gripper controller uses the force-controlled gripper's joint angle as pseudo-tactile feedback and converts an empty close into an empty open. The policy then sees an unambiguous binary state and re-grasps.
  - The authors report 100% disturbance-resilience success across 3 real tasks (pick-and-lift, drawer, oven), with policies trained purely in sim.
  — [arXiv 2503.23835](https://arxiv.org/abs/2503.23835)
  - Use for B.L.U.S.H: add a scripted jaw reflex. If the jaw is commanded shut but the measured jaw angle reaches fully shut (no stem or truss in between) during the carry, force the jaw open, so the policy sees an "empty open" state it knows from pre-cut frames. Then measure whether it re-approaches.
- **GELLO + force, ACT policies (Sujit et al., 2025):**
  - Setup: ACT (chunk 50, β=50, 50 Hz), with vs without force inputs; 22 training demos per task, 3 seeds × 15 rollouts = 45 per cell. Nut and Door are sim (RoboHive/MuJoCo); Drawer and Whiteboard are real.
  - Success with position only vs position + force: Nut 0.60 vs 0.42 [sim], Door 0.96 vs 1.0 [sim], Drawer 0.62 vs 0.93 [real], Whiteboard 0.24 vs 0.36 [real].
  - On Drawer: "With force information, the policy was able to recognise missed grasps by not feeling a resistance when pulling away from the drawers, and autonomously recovered… Without force information, the policy was unable to recover."
  - Force hurt Nut, where force "arguably" is not important.
  - "Performance across seeds was relatively consistent."
  — [arXiv 2507.13602](https://arxiv.org/abs/2507.13602)
  - Use for B.L.U.S.H: retrain the same ACT with jaw actuator effort (MuJoCo `actuator_force`) appended to the state vector, and compare paired with and without it on scenes with injected post-cut drops.
- **Sentinel runtime monitor (Agia et al., 2024) [sim+real]:**
  - Failures are split into "erratic" failures, detected by STAC (statistical temporal action consistency between overlapping action-chunk distributions, at negligible cost), and "task progression" failures (stalling or drifting), detected by a VLM watching the rollout.
  - Combined, the two detectors catch 18% more failures than either alone, "over 97% of unknown failures" in their evaluations.
  — [arXiv 2410.04640](https://arxiv.org/abs/2410.04640)
  - Use for B.L.U.S.H: compute a STAC-like score offline on logged rollouts. Use the L1 distance between the overlapping parts of consecutive chunks (or between z-samples), and check whether it spikes before drop/wall-release failures. If it does, use it as a replan trigger.
- **Gripper-width signal as a grasp check:** Kress-Gazit et al. write an STL formula over the change in gripper width between steps and the end-effector height, to quantify grasp quality in evaluation — [arXiv 2409.09491 App.](https://arxiv.org/abs/2409.09491)
  - Use for B.L.U.S.H: add an automatic "truss in jaw" predicate to the evaluator, from sim contact between the jaw geoms and the truss. Log the time the truss leaves the jaw, so drop-after-cut is counted, not eyeballed.
- **History inputs, Past-Token Prediction (Torne, Tang, Liu, Finn, 2025) [sim+real]:**
  - "Policy performance often degrades as a result of spurious correlations" with longer context, and many works drop history.
  - The authors find recent diffusion policies under-use history ("fail to capture essential dependencies between past and future actions").
  - Fix: an auxiliary loss that predicts past action tokens. Results: "increases the success rate of long-context policies by 3×… 80% success on history-critical tasks where existing methods fail entirely".
  — [arXiv 2505.09561](https://arxiv.org/abs/2505.09561)
  - Use for B.L.U.S.H: give ACT a short state history (n_obs_steps of 2–5 on proprioception and jaw effort only, not images), with an auxiliary loss that predicts the past actions. This lets "jaw closed, but effort just dropped" become visible.
- **RT-1 [real]:** adding history mainly helped generalisation to distractors — [RT-1 ablations](https://arxiv.org/abs/2212.06817)
  - Use for B.L.U.S.H: treat this as a reminder that history is not free. Always compare history variants paired against n_obs_steps=1.
- **Force in the action space, FARM (Helmut et al., 2025/2026):** predicts grip width and grip force jointly with pose, plus a dual-mode controller. Seen only via search snippets ([TU Darmstadt PDF](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/ErikHelmut/GRC2026_FARM.pdf)); I did not read it and report no numbers.
  - Use for B.L.U.S.H: try a jaw target expressed as "shut with force F" instead of position 0 (MuJoCo actuator force limit during the carry). This makes holding the truss independent of small position errors in the jaw command.

Use for B.L.U.S.H: four experiments, in order of cost.
1. **Observability check.** In MuJoCo, log jaw joint position, jaw actuator force (`data.actuator_force`) and position error (commanded − measured) for held-truss vs empty-jaw carries. If the measured jaw angle or effort separates the two cases cleanly, the signal exists and the policy merely ignores it.
2. **Effort input.** Add jaw effort (or position error) as an extra state input and retrain on the same data. Then test with scripted drops: delete the truss weld or contact at a random carry timestep, on 50 paired scenes.
3. **Event-triggered replan.** When effort drops below a threshold during the carry, discard the remaining chunk and query the policy at once. Then add a scripted fallback (open jaw, return to pre-cut pose) to see if the policy re-attempts.
4. **Recovery data.** Generate demos in which the truss is knocked out and the scripted expert recovers, so the post-drop state is in-distribution.

Optionally, add a STAC-style alarm by sampling several z per replan and flagging high chunk-to-chunk divergence.

### Inferences
- **Our "carry with an empty jaw" failure is the gripper-state-ambiguity failure described in 2503.23835.** The policy's jaw observation is a position that, after a cut, is near-identical with or without the truss. Our demos contain no drop-and-recover examples, so even a perfect signal would have no learned response. Both the signal (effort/contact) and some recovery data, or a scripted reflex, are probably needed.
- **With 100-step open-loop chunks, the earliest reaction to any drop is the next replan (up to 3.3 s later).** Event-triggered chunk flushing is a runtime-only change that bounds this delay without retraining.
- **Force inputs can hurt tasks where force is irrelevant** (GELLO Nut 0.60 → 0.42, though within wide error bars). Effort should be tested as an ablation, not assumed to help.

### Gaps
- No paper found tests event-triggered chunk flushing for ACT specifically.
- Sentinel was evaluated on diffusion policies; its STAC metric needs a stochastic sampler.
- The quantitative pseudo-tactile tables (SR-D, SR-ND) did not extract cleanly, so only the 100% resilience claim is reported.

---

## Q6. Evaluation methodology: number of trials, confidence intervals, paired comparisons, per-scene repeats, sim noise, recommended tests

### Takeaway
Current best practice (TRI's Kress-Gazit et al. 2024; TRI LBM 2025; STEP 2025):
- define success precisely in advance;
- fix and share initial conditions (same seeds in sim) across policies, blind and interleaved on hardware;
- report counts, not just percentages;
- show Bayesian Beta posteriors (uniform prior) or proper binomial intervals;
- compare policies with paired, sequential tests that control Type-I error (STEP, or Lai's test as used by LBM), with Bonferroni across pairs;
- do not "add a few more trials" after looking, which is p-hacking under batch tests.

TRI used 200 sim rollouts and 50 real rollouts per task, per policy, per condition. At ~50 trials, a 95% interval on a 50% success rate is about ±13 points.

### Cited Findings
**Kress-Gazit et al. 2024, "Robot Learning as an Empirical Science: Best Practices for Policy Evaluation" (TRI)**
- **Practices:** define success "ahead of time" in detail, with the behaviour designer writing the criteria and someone else evaluating; match initial conditions; A/B-interleave policies within one session, blind to the evaluator; report the number of evaluations per condition — [arXiv 2409.09491 §2.3, §4.1](https://arxiv.org/abs/2409.09491)
- **IC dependence [real]:** policies A and B were similar overall (72% vs 80%), "but success is highly dependent on the IC". Unmatched ICs could produce a spurious "significant" difference. After a lab reorganisation, A went from 13/20 to 0/8 on the same ICs, which revealed a distribution shift — [§2.2](https://arxiv.org/abs/2409.09491)
- **Bayesian example [real]:** with 15/18 vs 11/17 and a uniform prior, "we estimate a .11 probability that B actually performs better than A". (I re-computed this by Monte Carlo: 0.112.) The authors recommend frequentist intervals or Bayesian posteriors over point estimates, and Kruschke's reporting guidelines — [§4.2](https://arxiv.org/abs/2409.09491)
- **Failure modes:** report categories, frequencies and videos — [§4.3](https://arxiv.org/abs/2409.09491)
- Use for B.L.U.S.H: write the success definition down in advance. For example: truss cut, never leaves the jaw before the release point, released with its centre of mass inside the crate's inner footprint, no part resting on the wall. Add per-scene IC images to the eval report.

**TRI LBM team 2025, "A Careful Examination of Large Behavior Models"**
- **Rollout counts:** 50 real rollouts and 200 sim rollouts per task, per policy, per condition. Tasks are designed to target ~50% success "so that the relative success rates are as informative as possible" — [arXiv 2507.05331 §II](https://arxiv.org/abs/2507.05331)
- **Fairness:** blind evaluators, randomised policy order, matched ICs. In sim, "the same simulation parameters and initial conditions (set via random seed) for all policies being compared" — [§IV-A1](https://arxiv.org/abs/2507.05331)
- **Sim determinism:** "Each simulation is deterministic given a random seed (however, the GPU-based policies do not have the same guarantee)" — [§V](https://arxiv.org/abs/2507.05331)
- **Statistics:**
  - Success is treated as Bernoulli, assumed i.i.d.
  - Plots show the Beta posterior under a uniform prior, as violins. These are preferred to CIs because "one may wrongly conclude that two results are not separated with statistical significance if their corresponding CIs overlap".
  - Pairwise tests: k(k−1)/2 with Bonferroni, summarised with a Compact Letter Display.
  - Binary outcomes use a sequential test "which sequentially compares paired outcomes of each evaluation trial", namely Lai (1988), as suggested by STEP, with Type-I error ≤ 5%.
  - Task-completion scores use Welch's t-test at n≈50+.
  - The posteriors "do not capture the randomness from the training process" (one checkpoint per policy).
  — [§IV-A4–5](https://arxiv.org/abs/2507.05331)
- Use for B.L.U.S.H: plot Beta(1+s, 1+f) violins per policy, and label policies with compact letters after Bonferroni-corrected pairwise tests whenever more than two variants are compared.

**Snyder et al. 2025, STEP: "Is Your Imitation Learning Policy Better than Mine? Policy Comparison with Near-Optimal Stopping" (TRI/Princeton)**
- **Problem:** typical robot evaluations use 10–60 trials. Batch tests (e.g. Barnard's) need a fixed n, and "extending the test with additional trials risks inducing inadvertent p-hacking" — [arXiv 2503.10966 §I](https://arxiv.org/abs/2503.10966)
- **Method:** a sequential test on paired Bernoulli outcomes with a user-chosen N_max and α. It lets the evaluator stop as soon as a decision is reached. It "reduces the number of evaluation trials by up to 32%" vs state-of-the-art sequential baselines (Lai, SAVI) while keeping Type-I error control. The paper shows that naively running a batch test repeatedly during evaluation inflates the false-positive rate — [§I, §V, Fig. 3](https://arxiv.org/abs/2503.10966)
- Use for B.L.U.S.H: for each A-vs-B comparison, fix N_max (e.g. 100 scenes) and α=0.05 in advance. Run paired scene-by-scene and stop when STEP (or Lai's test) decides.

**RTC's reporting (Physical Intelligence) [sim/real]:** 2048 trials per sim point with 95% Wilson score intervals; real results as ±1 SEM over 10 trials per task — [arXiv 2506.07339](https://arxiv.org/abs/2506.07339)
- Use for B.L.U.S.H: show Wilson intervals on every success-rate number in our checkpoint tables.

**Diffusion Policy's reporting [sim]:** 3 training seeds × 50 inits, max vs average of the last 10 checkpoints. The gaps show checkpoint-to-checkpoint noise of up to ~40 points for some baselines — [arXiv 2303.04137 Table 1](https://arxiv.org/abs/2303.04137)
- Use for B.L.U.S.H: add a "mean of last 3 checkpoints" column next to "best checkpoint" in `checkpoint_table.py` output.

**RL evaluation precedent (not opened here; cited by LBM [76]):** Agarwal et al. argue against point estimates from few runs. The paper is known for recommending stratified-bootstrap CIs and the interquartile mean (from memory, not re-read). LBM cites it to justify aggregating across tasks — [Agarwal et al., NeurIPS 2021, arXiv 2108.13264](https://arxiv.org/abs/2108.13264)
- Use for B.L.U.S.H: when aggregating over scene families (e.g. truss orientations), bootstrap over scenes, not over episodes.

**Computed (by me, standard formulas; not from a paper):**
- **95% Wilson intervals:**
  - n=20: 50% → [30, 70]; 20% → [8, 42]
  - n=50: 50% → [37, 63]; 20% → [11, 33]
  - n=100: 50% → [40, 60]; 20% → [13, 29]
  - n=200: 50% → [43, 57]; 20% → [15, 26]
- **Unpaired two-proportion test (α=0.05, power 0.8), n per arm needed:**
  - 50→60%: ~387
  - 50→70%: ~93
  - 20→35%: ~138
  - 30→50%: ~93
  Paired designs on shared scenes need fewer trials when scene difficulty dominates the variance.

Use for B.L.U.S.H: adopt a fixed evaluation protocol.
1. **Frozen scene set.** Freeze M=50 to 100 scene seeds, with geometry, truss pose and crate position stored.
2. **Same seeds for every policy.** Every policy variant runs the same seeds, so results are paired.
3. **Repeats.** Run each scene R=3 times per policy with a different simulator/inference seed, and record per-scene success counts (0–3). These repeats measure fragility; they are not independent pairs.
4. **Comparison test.** The **scene is the test unit**. Either:
   - feed one run per scene (e.g. the first repeat) into an exact McNemar / sign test on discordant scenes, or into STEP/Lai sequential paired testing with N_max fixed in advance; or
   - compare per-scene success fractions (0, 1/3, 2/3, 1) with a paired Wilcoxon signed-rank test or a scene-level bootstrap.
5. **Reporting.**
   - Report the Beta posterior and Wilson interval with raw counts.
   - Report best checkpoint and mean of the last N checkpoints.
   - Report a failure-category table: drop-after-cut, empty carry, release across wall, miss.
6. **Stopping rule.** Never extend n after peeking unless using a sequential test.

### Inferences
- **What "1 in 7 outcomes flip" means.** If every scene had the same success probability p, two repeats would disagree with probability 2p(1−p) = 1/7, which needs p ≈ 0.08 or 0.92. Our overall success is moderate, so the more plausible reading is a mixture: most scenes nearly deterministic, and a subset that are coin flips. For example, ~29% of scenes at p≈0.5 and the rest at p≈0 or 1 gives a flip rate of 0.29 × 0.5 ≈ 1/7. Repeated per-scene trials would identify these fragile scenes directly, and they are the best targets for the chunking and jaw experiments above.
- **Why outcomes flip at all.** Plausible sources: GPU nondeterminism in policy inference (LBM's caveat), render noise, or deliberate inference randomness. The physics should be identical given the same state and seed. Check this first: run one scene 10 times with `torch.use_deterministic_algorithms(True)` and CPU inference. If flips vanish, the fragility comes from tiny numeric perturbations being amplified near contact events. That is itself a robustness metric worth tracking, e.g. success under ±1 mm initial-pose jitter.
- **One evaluation of a policy has two noise sources:** per-scene Bernoulli noise and training/checkpoint noise. LBM explicitly does not capture the second. Comparing two training runs of the same config is needed before attributing a 5–10 point difference to a design change.
- **A difference of ~10 points (e.g. 19 vs 29%) at n=100 unpaired is not reliably detectable** (~93–140 per arm needed for 15–20 point gaps). Paired same-scene designs with repeats are the efficient route.

### Gaps
- No robot-learning paper found that quantifies per-scene repeat variance (within-scene flip rates) for a policy that should be deterministic in simulation.
- No published guidance specific to MuJoCo determinism with GPU-inferred policies, beyond LBM's one-line caveat.
- The STEP paper's exact sample-size tables for small N_max were not extracted.
- LIBERO-style sim reporting was seen only as search snippets, not opened. They suggest 50 trials per task × 3 seeds is common, with "std" across seed-level success rates rather than a binomial interval. I found no authoritative standard.
