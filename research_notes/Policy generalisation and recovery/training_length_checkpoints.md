# Training length and checkpoints: why BC success peaks and drops while the loss keeps falling, and how to make longer training help (B.L.U.S.H v9)

Research notes, 2026-12-07. Our case: LeRobot ACT trained on scripted-teacher demos of a MuJoCo SO-101 truss harvest:
- 1,998 episodes, about 960k frames, about 15k updates per epoch at batch 64.
- CVAE with kl_weight 10, ResNet18, chunk 100 executed open loop.
- Constant lr 3e-5, wd 1e-4, dropout 0, no EMA, fp16 on a T4.

Kaggle v7 run on 200 scenes: 30k 82, 35k 128, 40k 76, 50k 67. Training loss fell from 0.068 to 0.054 over the same span.

How to read this file:
- **Evidence grades.**
  - STRONG = several peer-reviewed sources, or our own paired test at p < 0.01.
  - MEDIUM = one peer-reviewed source, or several consistent preprints.
  - WEAK = one preprint, a vendor page, a search snippet, or an inference.
  - OWN = a project measurement, cited by local path.
- **SIM** means simulation and **REAL** means a real robot.
- **"Carried over"** means the item was already sourced in `../Harvest policy failures and fixes/bc_training_failure_modes.md` (2026-11-29, "the 11-29 note"). It is repeated only where needed and was not re-fetched.
- **The section name in the brief.** The 11-29 note has no section literally called "Longer training adds shallow closings". The matching material is:
  - its section 4 inferences;
  - `../Harvest policy failures and fixes/own_day1_findings.md` (late checkpoints cut with the stalk short of the blade);
  - `../Truss grip and carry research/own_sim_measurements.md` §30-31 (traced reruns: "the arm stops short, then closes").

  Where this note confirms or contradicts the 11-29 note, it says so inline.

---

## 1. Is non-monotonic or high-variance success across checkpoints documented in BC/IL, and how large are the swings?

### Takeaway
Yes, checkpoint-to-checkpoint instability is well documented (STRONG):
- robomimic: the last checkpoint sits 10-20 points under the best.
- Diffusion Policy: max beats the mean of the last 10 checkpoints by 7-36 points.
- Seed-to-seed SDs of 5-13 points for ACT on its own benchmark.
- Selection and reporting choices that flip which method "wins".

A sustained late decline in mean success is documented much more rarely. The clearest cases are coverage loss in Diffusion Policy (Sun et al. 2026, carried over) and isolated over-training anecdotes.

Our swings are larger than anything published for a single run: 128 → 76 of 200 between checkpoints 5k updates apart. That points first at our task's sensitivity and our training noise, and only second at classic over-training.

### Cited Findings
**Carried over from the 11-29 note (not re-fetched)**
- robomimic (CoRL 2021, SIM; older work): "policy performance can change significantly from epoch to epoch".
  - The val-loss pick is far worse than the best checkpoint (Square PH image: 35.3 vs 82.0).
  - The last checkpoint is about 10-20 points under the best.
  - [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Diffusion Policy (RSS 2023, SIM; older work): max vs mean-of-last-10 checkpoints is 0.95/0.73 (ToolHang image, DP-C) and 0.91/0.84 (Push-T). — [Diffusion Policy](https://arxiv.org/html/2303.04137)
- Sun, Simchowitz & Song 2026 (preprint, SIM + REAL):
  - Pass@1 plateaus while pass@k (coverage) declines late in training.
  - Per-condition success polarises toward 0 or 1.
  - An offline quantile criterion picked epoch 46 over final epoch 200 for +10 points pass@1 (REAL).
  - [arXiv 2611.01565](https://arxiv.org/html/2611.01565)

**New sources**
- **Kang 2026, "The Latent That Never Was"** (single-author preprint, Sept 2026; ACT, original code and LeRobot, SIM ALOHA tasks; 3-10 training seeds; 128-512 poses per policy and seed). [arXiv 2609.16745](https://arxiv.org/pdf/2609.16745)
  - "Training length and checkpoint selection can reverse which policy has the higher mean success rate."
  - At 10k steps, picking the lowest-val-loss checkpoint instead of the final one lowered success with the encoder by 20 points.
  - Seed SDs for the same recipe at 100k steps: 13.2 points (Bimanual Insertion, scripted, "ours"), 8.0 (Transfer Cube, human, original code) and 10.8 (Transfer Cube at 10k, E3 split repeat).
  - "More poses reduce sampling uncertainty but cannot resolve variation between training runs."
  - On Transfer Cube with human demos, "both policies improve with training" from 10k to 100k steps at batch 8. That is about 20,000 samples per training episode (40 training episodes), with no collapse reported.
- **CuraEval 2026** (preprint; Diffusion Policy and BC-RNN on robomimic, SIM). [arXiv 2610.38221](https://arxiv.org/pdf/2610.38221)
  - Their first protocol took the max success over checkpoints, 50 rollouts each. Their second used the final checkpoint, 200 rollouts and a common evaluator seed.
  - Switching protocols turned a curation "gain" of 76.7 → 86.7% into 80.5 → 79.5% (DP Square). For BC-RNN, 76.0/82.7 became 67.2/66.2.
  - Other papers use other rules: FAKTUAL takes the max over 20 checkpoints × 50 rollouts, while CUPID averages the last 10 checkpoints.
  - Their recommendation: "independent testing after checkpoint selection, or a prespecified endpoint or averaging rule".
- **OpenVLA-OFT** (arXiv 2502.19645 v2, Apr 2025; no venue stated on the fetched page).
  - LIBERO: "We test checkpoints every 50K steps and report the best performance for each run." The 150K checkpoint was best in every suite except LIBERO-Goal.
  - The RDT-1B baseline on real ALOHA was reported at an earlier checkpoint, because 18K steps (73.3%) beat 40K (70.0%).
  - [OpenVLA-OFT](https://arxiv.org/html/2502.19645v2)
- **DiffClone** (preprint 2024; REAL scooping, one comparison). Success was 58.3% after 130 epochs and 25% after 600 epochs. Search snippet only, UNVERIFIED. — [arXiv 2401.09243](https://arxiv.org/pdf/2401.09243)
- **Evaluation budgets in the field.** Real-robot comparisons typically use "only a small number of trials (e.g., 10–60)". For close policies (59% vs 68%) no method reached significance at N=100, and about 500 trials would be needed. — [STEP, arXiv 2503.10966](https://arxiv.org/html/2503.10966v4)

**OWN measurements**
- Kaggle v7 on 200 scenes: 30k 82, 35k 128, 40k 76, 50k 67.
  - Paired, 35k vs 40k: 74 scenes only 35k solves against 22 only 40k solves (p 9e-8). That is 96 of 200 scenes changing outcome across 5k updates.
  - Rerunning one checkpoint flips about 6/100 (v7 20k), 13/100 (v6 20k) and 7/100 (v6 30k).
  - So checkpoint-to-checkpoint change is roughly 4-8× rerun noise.
  - Sources: `outputs/notes/2026-12-06_v7_kaggle/README.md`; `research_notes/Truss grip and carry research/own_sim_measurements.md` §31, §35.
- **Rebounds as well as slides.**
  - Laptop watcher runs at 10k/15k/20k updates on heldout_v5: v7 52/22/62, v8 47/26/52, step 1 49/42/61.
  - Kaggle 25-scene curve every 5k: 6 12 13 17 12 17 20 10 12 9.
  - Source: `own_sim_measurements.md` §37 and the Kaggle README.
- **Selection bias on the peak.** 35k was picked on its 25-scene score. On the 175 scenes not used for the pick, it scored 107 against v7-laptop 20k's 100 (p 0.41). — `outputs/notes/2026-12-06_v7_kaggle/README.md`

### Inferences
- **Two phenomena, not one.**
  - **(a) Large checkpoint-to-checkpoint instability.** Swings of about ±25 points up and down, rebounds, and about half the scenes flipping every 5k updates. This is the dominant effect in our data (OWN STRONG).
  - **(b) A smaller sustained late decline.**
    - 25-scene mean of 15.2/25 over 10k-35k (13.9 over 5k-35k) against 10.3/25 over 40k-50k.
    - v6 30k below 20k at paired p 0.001.
    - v5 70k at 32 against 44 at 45k.
    - OWN MEDIUM: one seed per recipe, so (b) cannot yet be separated from (a) plus bad luck.
- **"Every run peaks mid-way" is weak evidence by itself.** The maximum of a noisy 6-10-point series usually falls in the interior. Only the paired late-vs-peak tests show a real drop: v6 20k vs 30k p 0.001, and Kaggle 35k vs 50k p 3.5e-9.
- **The peak sits at very different data exposures.** Samples per episode at each run's peak:
  - v6b64 20k: 20k × 64 / 1,398 ≈ 920;
  - Kaggle v7 35k: ≈ 1,120;
  - v5b64 45k: 45k × 64 / 800 episodes ≈ 3,600 (v5 had 383,877 frames; `outputs/notes/2026-11-19_v5_postmortem/FINDINGS.md` §2).

  A fixed "overfitting point" would put the peak at similar exposure. A noisy curve would not. This is WEAK evidence for instability over a single over-training threshold.
- **Our swing is larger than the published single-run ranges.** DP's max minus last-10 mean is up to 36 points, but averaged over 3 seeds × 50 conditions. Our 128 → 76 is 26 points between adjacent checkpoints on 200 paired scenes.
- **Comparing against the ACT README does not settle "too long".** By samples per episode we train less than ACT's sim recipe; by total samples we train about 28× more (section 3). The 11-29 note read our result as cutting against the README; that reading is now open.

### Gaps
- No paper reports an ACT success-vs-steps curve with a sharp mid-training spike and collapse. A Stanford CS224R course report on sim ALOHA insertion surfaced in search with "degradation with further training", but the PDF returned 404, so it is UNVERIFIED and excluded.
- No published per-scene flip counts between adjacent checkpoints exist to compare with our 96/200.

---

## 2. Why does offline loss correlate poorly with rollout success, and which offline metrics do correlate?

### Takeaway
The mean training or validation action error is dominated by easy free-space frames. Success is decided at a few critical states, and closed-loop compounding amplifies small errors there. So the mean loss can fall while error at the decisive state stays flat or rises (STRONG across robomimic, Cowling 2026, Sun 2026 and SCRIM 2026).

Metrics that track success better:
- error weighted by state criticality (SCRIM);
- quantile or coverage criteria on held-out data (Sun 2026);
- for us, the **signed stop-depth error at the last plan before the close**, measured on held-out teacher episodes.

That last one is an inference: no paper tests it.

The CVAE prior/posterior mismatch is unlikely to matter at kl_weight 10, because the latent is dead: our own v5 KL went to 0.00000 (OWN), as Kang 2026 predicts (MEDIUM).

### Cited Findings
**Carried over**
- robomimic: the val-loss-selected checkpoint was near 0% while the best was 64-84%. — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Cowling 2026 (REAL SO-101) [arXiv 2611.00283](https://arxiv.org/html/2611.00283):
  - Hold-out action error does not rank checkpoints at a fixed data budget (ACT ρ +0.28).
  - Training loss correlates *positively* with success across budgets.
  - Trimming idle lead-in turned 2/40 into 34/70 successes, with validation loss slightly worse.
- Sun et al. 2026: held-out denoising loss at the low-noise end rises while training loss falls. The quantile criterion picks better checkpoints. — [arXiv 2611.01565](https://arxiv.org/html/2611.01565)

**New sources**
- **SCRIM, "Where Small Mistakes Matter: Quantifying State Criticality for Imitation Learning"** (Ciftci, Kang, Sathya, Bansal; arXiv 2610.17709 v2, Oct 2026; preprint). [SCRIM](https://arxiv.org/pdf/2610.17709)
  - "In a small number of critical states, even a slight deviation from the expert action can lead to a failure." Their manipulation example of a critical state is pre-grasp alignment.
  - Under uniform BC (StackCube), "the action error rank-correlates positively with criticality". Errors concentrate where they matter most.
  - Reweighting BC by criticality, SIM, 100 rollouts, uniform → SCRIM:

    | Task | Uniform BC | SCRIM-weighted |
    |---|---|---|
    | StackCube | 68 | 91 |
    | TurnFaucet | 39 | 47 |
    | PegInsertion | 26 | 25 |
    | Hammer | 61 | 83 |
    | Average | 48.5 | 61.5 |

  - Heuristic weights did worse. Action magnitude (34.0 average) and distance to object (2.0) "fare poorly", and action magnitude "spikes at every phase transition".
  - REAL, π0.5 fine-tuned, 25 rollouts: StackCube 56 → 76, TapeHang 56 → 88.
  - Limitation: weighting helps "only when the base policy exhibits higher action errors at critical states".
- **Kang 2026, on ACT's latent** (ACT tasks, SIM) [arXiv 2609.16745](https://arxiv.org/pdf/2609.16745):
  - Across a KL-weight sweep from 0.001 to 10 (25k steps), "all have no active units and z-advantages near zero". Even at the smallest weight, KL is about 0.0021 nats.
  - Replacing posterior samples with zero, or shuffling them, "changes reconstruction error little", within a 1% tolerance, through 100k updates (original code).
  - Only with the KL penalty removed does z help reconstruction (+84%).
  - On scripted demos, the encoder gives no consistent success advantage (Transfer Cube 97.4 vs 97.5; Insertion 49.6 vs 57.2 without it).
  - Removing the encoder raised training throughput by 24.5% (LeRobot) and 7.8% (original code).
- **LeRobot's ACT loss** (local clone at 5aa74557, `src/lerobot/policies/act/modeling_act.py` lines 147-164, checked):
  - `loss = l1_loss + mean_kld * kl_weight`. Both `l1_loss` and `kld_loss` are in `loss_dict`.
  - At inference `latent_sample = torch.zeros(...)` (line 458).
  - The v6/v7 logs store only the total. — `research_notes/Truss grip and carry research/act_teacher_v6b64_train_log.tsv`
- **OWN, measured KL (v5, batch 8, kl 10).** `kld` by 10k block: 0.135, 0.0028, 0.0010, 0.0003, then 0.00000. A random latent code at inference "changes nothing ... the latent is ignored, as expected from the collapsed KL term." — `outputs/notes/2026-11-19_v5_postmortem/FINDINGS.md` §2 and the section on dropout and the random code

**OWN**
- **The decisive error is a few millimetres of stop depth.** Lost cuts at v6 30k had the stalk a median 8.2 mm short along the fingers when the jaw command fell; held cuts were at 0.8 mm. In 27 of 35, the arm had stopped. — `own_sim_measurements.md` §31
- **The close is decided 0.9-2.2 s ahead (median 1.35 s)** by the plan made when the jaw is still 2-4 cm away. Success by that distance: <20 mm 73%, >45 mm 29%. — §35
- **The teacher closes on a clock** (v6 teacher), and `NOISE_OFF` removes recovery noise at the stalk, the cut, the squeeze and the release. — §31, §35

### Inferences
- **Why our loss and success diverge (MEDIUM).**
  - The L1 is averaged over 100 future steps × all action dims × all frames.
  - The 1-2 s approach-and-close window is a few percent of the frames. Inside it, the signal that matters is a signed bias of about 5-8 mm in the arm's final depth, against an 8 mm jaw tolerance.
  - A falling mean L1 is fully compatible with that bias drifting by a few mm between checkpoints. This is the SCRIM picture: errors concentrate at critical states.
- **The CVAE explanation is essentially ruled out for v5, and very likely for v6-v8 (STRONG for v5, MEDIUM for later runs).**
  - Our own v5 run measured a KL of 0.00000 after about 40k steps, and a random code changed nothing. Kang 2026 predicts the same at kl_weight 10.
  - With a dead latent, z=0 at inference equals what the decoder saw in training, so it cannot cause the late decline.
  - For v6-v8, only the total loss was logged. Confirm by logging `kld_loss` in v9, then consider `use_vae=false`.
- **Offline metric to build for v9 (inference, untested):**
  - On held-out teacher episodes, take every frame in the 2 s before the teacher's close.
  - Run each checkpoint's predicted chunk through forward kinematics to the jaw.
  - Report the signed error of the predicted jaw position along the fingers at the predicted close time, plus the error in close timing.
  - Correlate both across all saved checkpoints (5k...50k) with the 200-scene "held after first closing".

  If it tracks the 82/128/76/67 pattern, it is our checkpoint picker. Cowling's warning still applies: validate it before trusting it.

### Gaps
- No paper validates an offline metric for ACT that ranks converged checkpoints of one run.
- Sun et al.'s criterion needs M samples per observation. ACT is deterministic at z=0. Sampling z from N(0, I) is meaningless if the latent is collapsed, so their criterion may not transfer to ACT.

---

## 3. Which remedies work, and with what numbers? (EMA, averaging, schedules, lr, batch size, epochs, regularisation, early stopping, seeds and evaluation counts)

### Takeaway
No single remedy has published evidence of turning a peak-and-collapse BC curve into a monotone one.

The common modern choice, from DP, the openpi pi0 default and OFT, plus deep-learning theory:
- warmup plus a decay over a planned horizon, or warmup-stable-decay with a 5-20% cool-down;
- EMA of weights, with its timescale matched to batch size;
- selection by rollouts with a pre-registered rule;
- 2+ seeds.

Not every strong recipe decays: openpi's `pi05_libero` is constant after warmup, but with EMA 0.999.

Our own evidence on these levers is mostly null or negative (OWN):
- Averaging checkpoints 5k apart did not help, and once it hurt significantly (v7 15k+20k: 49 vs 62, p 0.02).
- A cool-down from a peak gave no gain, including on a fresh list (61 vs 60).
- Cosine-decay runs (v3, v5, batch 8) still peaked mid-run and slid.

So decay and averaging remain plausible ways to *raise the floor*, but they are unproven for us. The one cheap decisive test left is a cool-down from a collapsed checkpoint.

Whether we "train too long" depends on how training length is normalised, and the comparison with ACT does not settle it (see Inferences).

### Cited Findings
**Lr schedule**
- **Hägele et al. 2024, "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations"** (NeurIPS 2024; LLM pretraining; read via search summary).
  - Constant lr plus a short cool-down (WSD) "almost perfectly matches" a tuned cosine across durations.
  - A (1-sqrt) cool-down beats linear, and a 5% cool-down nearly matched cosine on a 20B-token run.
  - A separate paper (IMU-1) found a 20% cool-down matched cosine and shorter ones underperformed.
  - [arXiv 2405.18392](https://arxiv.org/pdf/2405.18392); [IMU-1, arXiv 2602.02522](https://arxiv.org/pdf/2602.02522)
- **Bergsma et al., "Straight to Zero"** (ICLR 2025; LLMs; read via search summary). Linear decay to zero beats cosine-to-10%, most clearly when gradient noise is high (small batches, long training). It is framed as AdamW acting as a weighted average of past updates. — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/37eb3a53e5931a811c1a9498edce298a-Paper-Conference.pdf)
- **Robot recipes are mixed:**
  - DP uses cosine plus 500-1000 warmup (carried over). — [Diffusion Policy](https://arxiv.org/html/2303.04137)
  - The openpi pi0 default is cosine with 1k warmup, peak 2.5e-5, decaying to 2.5e-6 over 30k steps (from community mirrors and the LeRobot pi0 config, not the official optimizer file). — [LeRobot pi0 config](https://huggingface.co/lerobot/pi0/blob/main/config.json)
  - **But** openpi's `pi05_libero` (10k warmup) and the full-DROID fine-tunes (1k warmup) set `decay_lr` equal to `peak_lr` (5e-5 → 5e-5). That is a *constant lr after warmup*, with EMA 0.999 on `pi05_libero`. — [openpi config.py](https://raw.githubusercontent.com/Physical-Intelligence/openpi/main/src/openpi/training/config.py)
  - OpenVLA-OFT uses 5e-4 → 5e-5 after 100k steps (LIBERO) or after 50k (ALOHA). — [OpenVLA-OFT](https://arxiv.org/html/2502.19645v2)
  - ACT and LeRobot ACT use a constant lr with no EMA (`get_scheduler_preset()` returns None; carried over). — [LeRobot configuration_act.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/configuration_act.py)
- **OWN: the cosine runs slid too.**
  - `act_teacher_v3` and `act_teacher_v5` used `cosine_decay_with_warmup` (1k warmup, peak 1e-5, 1e-6 at 100k, batch 8). — `outputs/notes/2026-11-19_v5_postmortem/FINDINGS.md` §g
  - v3's 25-scene curve "peaks 9 at 45k and ends 3 at 100k" (lr about 6e-6 at 45k), and v5 peaks at 7 at 70k. — `own_sim_measurements.md` §34
  - Moving v5 from batch 8 to batch 64 (v5b64) was "the biggest step" (18 → 47 on 100 scenes). — §34

**EMA and averaging**
- **openpi official `config.py`.** `ema_decay=0.99` by default, `0.999` for pi05_libero. Defaults are batch 32 and 30k steps. — [openpi config.py](https://raw.githubusercontent.com/Physical-Intelligence/openpi/main/src/openpi/training/config.py)
- **Morales-Brotons, Vogels & Hendrikx, "Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits"** (TMLR 2024; image classification; read via search summary).
  - "EMA requires less learning rate decay compared to SGD since averaging naturally reduces noise."
  - EMA models show better "prediction consistency", calibration and noise robustness.
  - [arXiv 2411.18704](https://arxiv.org/abs/2411.18704)
- **Busbridge et al., "How to Scale Your EMA"** (NeurIPS 2023). When batch size is multiplied by κ, use EMA momentum ρ^κ. Snippet-level, not fully read. — [arXiv 2307.13813](https://arxiv.org/pdf/2307.13813)
- **LeRobot EMA** (local clone 5aa74557, `src/lerobot/configs/default.py` `EMAConfig`, checked):
  - Default schedule `decay_t = 1 - (1 + t/inv_gamma)^-power` with power 0.75 and max 0.9999.
  - A constant `--ema.decay` is also possible ("openpi-style, e.g. 0.99").
  - Each checkpoint saves `pretrained_model_ema/`.
- Carried over:
  - FLUX 3 Action (vendor): raw 36.5% → online EMA 42.0%; too much averaging hurt (25% at σ_rel 0.25). — [bfl.ai](https://bfl.ai/models/flux-3-action)
  - Cowling 2026: EMA changed REAL closed-loop starts (12/20 vs 2/20) with no offline change, confounded. — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- **A correction to a search snippet.** BID (arXiv 2408.17355) is often cited as "EMA helps but is decay-sensitive". Its "EMA" is temporal ensembling of *actions* across chunks (λ=0.5), not weight averaging. VQ-BeT Push-T closed loop: vanilla 38.9 vs EMA 35.6 on average. Not evidence about weight EMA. — [BID](https://arxiv.org/html/2408.17355v4)

**Batch size and lr**
- **Malladi et al., "On the SDEs and Scaling Rules for Adaptive Gradient Algorithms"** (NeurIPS 2022; read via search summary and the author's blog). For Adam, batch ×κ goes with lr ×√κ, β₁,β₂ → 1−κ(1−β), ε → ε/√κ. The rule is contested for other regimes. — [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/32ac710102f0620d0f28d5d05a44fe08-Abstract.html); [Malladi blog](https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules)
- **Wang & Aitchison, "How to set AdamW's weight decay as you scale model and dataset size"** (ICML 2025; read via search summary). AdamW weights are an EMA of updates with timescale τ_iter = 1/(ηλ). The optimal timescale measured in epochs is roughly constant. — [arXiv 2405.13698](https://arxiv.org/html/2405.13698v2)
- robomimic (older work): a 10× higher lr roughly halved image-agent success (carried over). — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)

**Training length**
- **ACT recipe.** The repo's sim command uses 50 scripted episodes, `--num_epochs 2000`, batch 8, lr 1e-5. The README says "train for at least 5000 epochs or 3-4 times the length after the loss has plateaued" for real data. — [ACT README](https://raw.githubusercontent.com/tonyzhaozh/act/main/README.md)
  - The dataset's `__len__` is the number of episodes, and each item is one random timestep (`start_ts = np.random.choice(episode_len)`), split 80/20 by episode. — [ACT utils.py](https://raw.githubusercontent.com/tonyzhaozh/act/main/utils.py)
  - So 2000 epochs works out to about 2,000 samples per training episode (10k updates at batch 8). Kang 2026's 100k-step runs reach about 20,000 per episode and still improve.
- openpi defaults to 30k steps at batch 32; OFT runs 50-150k steps (sources above).

**Regularisation**
- DP Transformer: dropout and weight decay "vary greatly across tasks" (carried over). — [Diffusion Policy](https://arxiv.org/html/2303.04137)
- No isolated dropout or weight-decay ablation for ACT was found.

**Early stopping and evaluation counts**
- Sequential tests need far more trials for close policies. Examples: 40% vs 56.4% needed about 125-192 trials at α=0.01; 59% vs 68% about 500. — [STEP, arXiv 2503.10966](https://arxiv.org/html/2503.10966v4)
- CuraEval's protocol change reversed a published-style gain (section 1).

**OWN nulls and losses**
- Blend of v6 15k+20k+25k: 48/100, against 49 for 20k (components 39/49/36). — `own_sim_measurements.md` §31
- Blends of the v7-laptop run against 20k's 62 on heldout_v5:
  - 15k+20k: 49 (only the blend solves 8 scenes, only 20k solves 21; p 0.02);
  - 10k+15k+20k: 57.
  - The note's own reading: "Blends of a constant-rate run lose." — `own_sim_measurements.md` §36
- Cool-down from v7 20k (cosine 3e-5 → 0 over 5k updates, LeRobot EMA): 116 against 122 of 200. On the fresh heldout_v7 list it scored 61 against 60. — §37

### Inferences
- **Training length against ACT's recipe (computed; does not settle the question).**

  | Run | Point | Samples per episode | Total samples |
  |---|---|---|---|
  | Kaggle v7 | peak at 35k | 35k × 64 / 1,998 ≈ 1,120 | 2.24M |
  | Kaggle v7 | 50k | ≈ 1,600 | 3.2M |
  | v6 | peak at 20k | ≈ 920 | 1.28M |
  | v5b64 | peak at 45k | ≈ 3,600 | 2.9M |
  | ACT sim recipe (10k × 8) | end of training | ≈ 2,000 | 80k |
  | Kang 2026 (100k × 8) | end of training | ≈ 20,000 | 800k |
  | ACT real-data advice | end of training | ≥ 5,000 | — |

  - **Per episode** (memorisation exposure), we train *less* than ACT's sim recipe.
  - **In total optimisation time**, we train far longer. Under the Adam √-rule, batch ×κ corresponds to 1/κ as many steps at √κ the lr, so equivalent time is counted in samples. On that count we have run about 28× the ACT sim recipe and about 3-4× Kang's 100k-step runs.

  So "we train too long" is neither confirmed nor refuted. What is clear: (1) the peak falls at very different exposures in different runs (920-3,600 per episode), and (2) ACT on its own benchmark does not collapse at 800k samples. This refines the 11-29 note, which only said our result "cuts against" the README.
- **Our lr is not anomalous once batch size is accounted for.** By the Adam √-rule, the noise temperature lr/√B is 3e-5/√64 ≈ 3.75e-6 for us and 1e-5/√8 ≈ 3.5e-6 for ACT. Both use a constant lr. The 11-29 note called our lr "3× higher than default"; in noise terms it is about equal.

  The difference from ACT is the task: millimetre stop depth decided 1-2 s ahead.
- **Our weight decay is inert.** τ_iter = 1/(3e-5 × 1e-4) ≈ 3.3 × 10⁸ updates, against a 50k-update run. If we want weight decay to act at all, it must be about 10³× larger. That is untested for ACT, so it is low priority.
- **What the nulls do and do not rule out.**
  - **Averaging checkpoints 5k apart is not supported by our data.** It gave 1 tie (v6: 48 vs 49; the component mean was 41.3, but that gap is only about 1.3 SE) and 2 losses (v7: 49 and 57 vs 62).
    - Weights 5k constant-lr updates apart (about 0.33 epoch) differ enough to flip half the scenes (section 1). Averaging them mixes different behaviours at the close instead of removing noise.
    - An EMA with a window of about 2k updates averages much closer weights. It is a different, still untested, lever.
  - **The cool-down null is clean but narrow.**
    - On the fresh heldout_v7 list it scored 61 vs 60, so the winner's curse does not explain it.
    - It started *at* a peak.
    - If its EMA counter restarted at the resume, LeRobot's warmup formula gives a decay of only about 1 − 5001^−0.75 ≈ 0.9983 at the end, a window of about 600 updates, which is nearly the final weights. Check whether it restarted (`own_sim_measurements.md` §37 does not say).
  - **The cosine runs count against pure weight noise.** v3 slid from 9/25 at 45k to 3/25 at 100k while its lr fell from about 6e-6 to 1e-6. Shrinking noise should have stabilised it. The evidence is only 25 scenes (about 1.8 SD apart unpaired), and batch 8 is a different noise regime, so the weight is WEAK.
  - **The decisive cheap test: cool down from a collapsed checkpoint (Kaggle 40k or 50k).**
    - If 5k updates of decay plus EMA lift 50k from 67 to about 110-130 of 200, the collapse is weight noise, and decay plus EMA will make late checkpoints good.
    - If it stays near 67-80, the late weights have drifted (memorisation or coverage loss), and the fix must come from data and objective (section 5).
- **EMA timescale for batch 128 (inference from Busbridge and LeRobot's formula).**
  - LeRobot's default warmup EMA at t = 35k has 1 − 35001^−0.75 ≈ 0.99961, a window of about 2,600 updates, about 0.17 epoch at batch 64.
  - At batch 128, a fixed decay covers twice the samples per window. By Busbridge, ρ_128 = ρ_64².
  - Suggested starting point at batch 128: a constant decay of 0.9995 (about 2k-update window ≈ 256k samples ≈ 0.27 epoch).
  - Evaluate both `pretrained_model` and `pretrained_model_ema` at every checkpoint; LeRobot saves both, so this costs no extra training.
  - openpi's 0.99-0.999 at batch 32-256 averages far fewer steps. No source says which is better for ACT.
- **Batch size is the one recipe lever with a large OWN effect.** v5 → v5b64 (same data, batch 8 → 64 at a higher lr) went from 18 to 47 of 100. This supports trying batch 128, though the two changes are confounded.

### Gaps
- No ACT- or DP-specific ablation of constant vs cosine vs WSD with rollout curves was found. The LLM results (Hägele, Bergsma) transfer only by analogy.
- No ACT EMA ablation was found, and no study of averaging checkpoints within one robot BC run.
- The Busbridge EMA rule was read from snippets, and the openpi optimizer defaults from mirrors. The official optimizer file was not fetched.

---

## 4. What do recent strong recipes (2024-2026) use for lr schedule, EMA, steps relative to dataset size, and evaluation protocol?

### Takeaway
Most recent recipes either decay the lr or average the weights, and usually both:
- DP: cosine + EMA.
- openpi pi0 default: cosine with 1k warmup + EMA 0.99.
- openpi `pi05_libero` and the full-DROID fine-tunes: *constant after warmup*, with EMA 0.999 on `pi05_libero`.
- OFT: a 10× step decay.
- Lin et al.'s data-scaling study: cosine with a 10× lower encoder lr (carried over).

ACT (and LeRobot ACT) is the only recipe found with **neither** decay nor EMA, and its checkpoint is picked by validation loss.

Evaluation protocols are inconsistent. Max-over-checkpoints, the last checkpoint and the mean of the last 10 are all in use, and the choice can flip conclusions (STRONG).

### Cited Findings
| Recipe | lr / schedule | Averaging | Length | Checkpoint rule | Source |
|---|---|---|---|---|---|
| Diffusion Policy (RSS 2023, older work) | 1e-4, cosine, 500-1000 warmup | EMA power 0.75, max 0.9999 | 3000-4500 epochs | top-5 by rollout; report max and mean of last 10 | carried over; [DP config](https://raw.githubusercontent.com/real-stanford/diffusion_policy/main/diffusion_policy/config/train_diffusion_unet_hybrid_workspace.yaml) |
| ACT (RSS 2023, older work) | 1e-5 constant, batch 8 | none | 2000 epochs sim (≈2,000 samples per episode); ≥5000 real | lowest val loss | [ACT README](https://raw.githubusercontent.com/tonyzhaozh/act/main/README.md) |
| openpi pi0 / pi05 (2024-25) | cosine, 1k warmup, peak 2.5e-5 → 2.5e-6 over 30k (pi0 default); pi05_libero 10k warmup, then constant 5e-5 (`decay_lr` = `peak_lr`), batch 256; full-DROID fine-tunes constant 5e-5 after 1k warmup | EMA 0.99 (0.999 pi05_libero) | 20k-30k steps fine-tune, 100k full DROID | not stated in config | [openpi config.py](https://raw.githubusercontent.com/Physical-Intelligence/openpi/main/src/openpi/training/config.py); [LeRobot pi0 config](https://huggingface.co/lerobot/pi0/blob/main/config.json) |
| OpenVLA-OFT (2025) | 5e-4 → 5e-5 after 100k (LIBERO) / 50k (ALOHA) | not stated | 50-150k steps; trained until normalised L1 < 0.01 | best of checkpoints every 50k; 500 trials per suite | [OFT](https://arxiv.org/html/2502.19645v2) |
| LeRobot ACT docs (2026) | defaults, batch 8 suggested | none by default (opt-in `--ema.enable`) | "a few hours for 100k training steps" | not stated | [LeRobot ACT docs](https://huggingface.co/docs/lerobot/act) |
| FLUX 3 Action (vendor, 2026) | linear cool-down of 5k steps | online power EMA best | — | best during cool-down, evaluated every 1k | carried over; [bfl.ai](https://bfl.ai/models/flux-3-action) |
| Lin et al. data scaling (ICLR 2025) | cosine; encoder lr 10× lower | — | — | final checkpoint | carried over; [arXiv 2410.18647](https://arxiv.org/html/2410.18647) |

- CuraEval names the rules in use: FAKTUAL takes the max of 20 checkpoints × 50 rollouts, CUPID averages the last 10 × 50. CuraEval recommends a prespecified endpoint or averaging rule. — [CuraEval](https://arxiv.org/pdf/2610.38221)

### Inferences
- **Our recipe copies ACT's constant-lr, no-EMA choice** but applies it to 40× more episodes, a harder precision task, and evaluation every 5k.
  - Every other recipe in the table has *something* that removes weight noise from the evaluated checkpoint: a decay phase, an EMA, or both.
  - This is a plausible structural reason why our late checkpoints behave like noisy draws (MEDIUM, by analogy).
  - Caveat: our cosine runs (v3, v5) also slid (section 3), so decay alone is not enough.
- **Recommended protocol for v9.** Pre-register **"mean of the last 3 saved checkpoints of the decay phase, on 200 scenes"** as the recipe score, and **"best on heldout_v5, confirmed on heldout_v7"** as the deployable pick. Never select and report on the same scenes.

### Gaps
- No 2024-2026 paper trains ACT with a decaying lr plus EMA and reports rollout curves against the constant-lr baseline.

---

## 5. Is "loses the truss after the cut at late checkpoints" a specific symptom, and which explanation fits our measurements best?

### Takeaway
The symptom is specific and repeatable across v5, v6, v7-Kaggle and v8 (OWN STRONG):
- late checkpoints still cut, but the first closing more often fails to hold the truss;
- traced reruns show *the arm stops about 6-8 mm short and then closes*;
- the jaw command itself is not imprecise.

The ranked fit to our data:
1. **High sensitivity of the stop depth to small weight changes under a constant lr** (best fit for the swings; it does not explain why the cosine run v3 also slid).
2. **Gradual overfitting or coverage loss at the close**, possibly by tying the close to the teacher's clock rather than to the view of the stalk (plausible, a close second; untested). Explanations 1 and 2 probably both act, and tests 5(a) and 5(b) separate them.
3. **The gripper channel's own precision** (weak: the failure is in the arm joints).
4. **A CVAE mismatch** (weak: v5's measured KL went to 0.00000 and a random code changed nothing).
5. **fp16** (essentially ruled out: the fp32 runs slid too).

### Cited Findings
- **OWN, Kaggle v7** (`outputs/notes/2026-12-06_v7_kaggle/README.md`):
  - 50k cuts 133/200 against 167 at 35k, but "first closing + held" is 55 against 127, and in crate 58 against 118.
  - 40k: cut 144, held 82. 30k: cut 144, held 81.
  - 25-scene "closest to cut point" medians: 15k 9.1, 20k 8.8, 25k 5.5, 30k 4.3, 35k 5.4, 40k 6.7, 45k 4.9, 50k 5.7 mm. Aiming at the cut point does not degrade late.
- **OWN, v6** (`own_sim_measurements.md` §30-31):
  - After 20k, lost-at-the-cut went 7 → 24 → 37 while cuts held at 71-75.
  - Lost cuts' stalk offset along the fingers: −6.8/−1.6/−4.3/−8.3 mm (15k-30k) against about 0 for held cuts.
  - At 30k, 27 of 35 lost cuts had the arm *stopped* (0.0 mm/s) when the jaw command fell. "My first reading ('closes too early') was wrong."
  - 8 mm short is the v5 jaw's edge in the catch map (depth −6: 8/9 delivered; −9: 0/9).
- **OWN, v7 laptop 20k** (§35): lost at the cut 12, stalk a median 5.9 mm short, arm stopped 12/12. "Closes on a clock" fits planning every 25 frames: shallow cuts fall from 12 to 3, but 21 scenes never close.
- **OWN, precision.**
  - v6b64 ran on an A100 with `mixed_precision "no"` and slid from 20k (49) to 30k (26).
  - The first v7 run was fp32 (`own_sim_measurements.md` §30; Kaggle README "Settings").
  - The Kaggle v7 run is fp16.
- **SCRIM:** pre-grasp alignment is the canonical critical state, and BC action error concentrates there. — [SCRIM](https://arxiv.org/pdf/2610.17709)
- **Sun et al. 2026:** late training loses coverage of hard conditions and polarises per-condition success (carried over). — [arXiv 2611.01565](https://arxiv.org/html/2611.01565)
- **Kang 2026:** the ACT latent is collapsed at kl_weight 10. — [arXiv 2609.16745](https://arxiv.org/pdf/2609.16745)

### Inferences
- **Explanation 1: sensitivity plus constant-lr weight noise (best fit, MEDIUM).** It predicts:
  - large swings in both directions;
  - per-scene outcomes reshuffled between adjacent checkpoints (96/200 flip, 4-8× rerun noise);
  - a flat training loss;
  - a failure located at the tightest tolerance in the task (about 8 mm of depth decided 1-2 s ahead).

  All four are observed.

  It also predicts that removing the noise should *raise the floor*, the late-checkpoint mean. But averaging checkpoints 5k apart gave 1 tie and 2 losses (section 3), and a cool-down from a peak gave no gain. So the prediction is only partly supported, and the cool-down from a collapsed checkpoint is the test that decides it.
- **Unexplained lead: a shared dip at 15k updates.** All three laptop runs dip at 15k updates and recover at 20k (v7 52/22/62, v8 47/26/52, step 1 49/42/61, heldout_v5). Independent weight noise does not predict a dip at the same step.
  - On the laptop (batch 32 × accumulation 2), 15k updates is about 1 epoch of v7.
  - All three runs share seed 1000.
  - Candidates: an epoch-boundary or data-order effect, or chance.
  - Check: which v7 frames each run saw in 10k-15k (per-episode or per-phase share), and whether the Kaggle run with a true batch of 64 shows the same dip on 100 scenes. Its 25-scene 15k score is 13 and shows nothing at this resolution.
- **Explanation 2: overfitting or coverage loss (plausible, WEAK-MEDIUM).** It predicts a monotone slide in the *mean* across many late checkpoints, plus a growing gap between training scenes and held-out scenes. The 25-scene late mean (10.3 vs 15.2) hints at it, but one seed cannot separate it from explanation 1.

  The cosine runs that slid while their lr shrank (v3: 9/25 at 45k → 3/25 at 100k; section 3) lean this way, which argues against explanation 1 being the whole story.

  A "clock overfit" variant: the policy ties the close time to the progress through the chunk, copying the teacher's clock, more tightly than to the view of the stalk depth. When the approach runs a little short on a held-out scene, it closes anyway.
- **Discriminating tests (no new training unless marked).**

  | Test | What it costs | What separates the explanations |
  |---|---|---|
  | (a) Train-scene vs held-out success | 35k and 50k on about 100 seeds drawn from *training* episodes | If 50k stays high on training scenes but low on held-out scenes → memorisation (explanation 2). If it is low on both → noise or optimisation drift (explanation 1). |
  | (b) Cool-down from 50k | 5k updates of linear decay to 0 with EMA. Training: about 1.5 h laptop or 1.5 h Kaggle | Recovery → explanation 1. |
  | (c) Clock vs vision test | Sim only. Delay the arm (scale the executed approach by 0.9, or add a −5 mm offset to the last 1 s of the approach) on 50 scenes for 35k and 50k; log the jaw close time | Close time unchanged and jaw short → clock-driven. Close delayed until the stalk is in the jaw → vision-driven. |
  | (d) Gripper vs arm split | Offline, on held-out teacher episodes: per-dimension, per-phase L1 at 30k/35k/40k/50k | If the arm-joint error in the last 2 s before the close tracks the success pattern and the gripper-dim error does not, the gripper precision explanation is out. |
  | (e) CVAE check | Log `kld_loss`; on held-out batches compare L1 with z = posterior mean vs z = 0 | If KL ≈ 0 and the difference is < 1%, drop it (expected from Kang 2026). |
  | (f) fp16 check | Low priority: v6 was fp32 and slid. For v9 on an A100, use bf16 or fp32 anyway; this removes the GradScaler's inf steps (`grdn inf` on the first line with fp16, `outputs/notes/2026-12-04_v8_colab/README.md`) | — |

### Gaps
- No paper documents "the BC arm stops short before a grasp at late checkpoints" as a named failure mode. The clock-overfit mechanism is our hypothesis only.
- Whether the late decline (explanation 2) exists beyond the noise cannot be settled without 2+ seeds of one recipe, evaluated at the same steps.

---

## 6. What diagnostics should we run, and what should v9 change? (including batch 128 on an A100)

### Takeaway
Measure the right thing first, then change the recipe in one step that the literature supports:
- warmup plus decay-to-zero (WSD);
- EMA evaluated side by side with the live weights;
- 2 seeds;
- a pre-registered selection rule.

Optionally add a criticality-weighted loss on the approach-and-close window, which has the strongest published effect size of any objective change (+13 points average SIM, +20/+32 REAL; SCRIM, preprint).

At batch 128 on an A100, keep the peak lr at 3e-5 (this lowers the noise by √2) rather than scaling it up. Plan the length in samples, not steps.

### Cited Findings
- A WSD cool-down nearly matches cosine at 5% of training ((1-sqrt) beats linear), read via search summary. — [Hägele et al. 2024](https://arxiv.org/pdf/2405.18392). Another paper found a 20% cool-down matched cosine. — [IMU-1](https://arxiv.org/pdf/2602.02522)
- Decay to zero is best when gradient noise is high. — [Bergsma et al. ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/37eb3a53e5931a811c1a9498edce298a-Paper-Conference.pdf)
- Adam √-scaling of lr with batch size. — [Malladi et al. 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/32ac710102f0620d0f28d5d05a44fe08-Abstract.html)
- EMA momentum ρ^κ for batch ×κ. — [Busbridge et al. 2023](https://arxiv.org/pdf/2307.13813)
- EMA reduces the need for lr decay and improves prediction consistency. — [Morales-Brotons et al. TMLR 2024](https://arxiv.org/abs/2411.18704)
- Criticality-weighted BC: 48.5 → 61.5% average (SIM), 56 → 76 / 56 → 88% (REAL). — [SCRIM](https://arxiv.org/pdf/2610.17709)
- Seed variation cannot be fixed by more poses; repeat training. — [Kang 2026](https://arxiv.org/pdf/2609.16745)
- Prespecify the endpoint or averaging rule. — [CuraEval](https://arxiv.org/pdf/2610.38221)
- No encoder benefit on scripted ACT data, and 24.5% faster training without it in LeRobot. — [Kang 2026](https://arxiv.org/pdf/2609.16745)
- LeRobot's scheduler steps once per loop step, not per update, under gradient accumulation (OWN, `own_sim_measurements.md` §37).

### Inferences
**Diagnostics first, on existing checkpoints (no training; ordered by cost):**
1. Log `l1_loss` and `kld_loss` separately from now on. Run the z-probe from section 5(e) on 35k and 50k.
2. Build a held-out *teacher* validation set by recording teacher episodes on about 100 heldout_v7 seeds; their dry runs already exist. On every saved Kaggle checkpoint (5k...50k), compute:
   - L1 per phase (approach / last 2 s before the close / carry / release) and per action dimension;
   - the signed jaw-depth error at the predicted close (section 2).

   Plot each against the 200-scene "held after first closing" for 30k/35k/40k/50k, plus the 25-scene curve. This is the candidate cheap picker.
3. Run tests 5(a), train vs held-out scenes, and 5(c), the clock perturbation.
4. Cool down from 50k (5(b)). Judge it against 50k itself (67) and against the mean of the measured late checkpoints: 30k/40k/50k ≈ 75/200, or 88 with the 35k spike included. Do not judge it against 128. Skip more blends 5k apart: they tied or lost three times (section 3).
5. Peak width: 36k is already running (`outputs/notes/2026-12-06_v7_kaggle/run_200_spike.sh`). Add 33k and 37k if the Hub still has them; saves were every 1k ("50 checkpoints", Kaggle README). Rerun 35k once to measure its own flip noise.

**v9 recipe, on v7 data so that only the recipe changes (A100, batch 128):**

| Setting | v9 value | Why |
|---|---|---|
| Batch | 128 | 1 update = 128 samples; 35k@64 ≈ 17.5k@128 |
| Peak lr | 3e-5 (backbone 3e-5); test 4.2e-5 (√2-scaled) only as a second arm | Keeping 3e-5 lowers the noise temperature by √2 relative to v7 |
| Warmup | 1k updates linear | openpi, DP |
| Schedule | WSD: constant to 30k, then (1-sqrt) or linear decay to 0 over 30k → 40k (25%) | Hägele, Bergsma. The constant phase can be branched: extra cool-downs from 15k and 22.5k cost 10k updates each and give a length sweep |
| Length | 40k updates × 128 = 5.1M samples ≈ 2,560 samples per episode ≈ 5.3 epochs | About 2.3× the samples at our 35k peak and 1.8× v5b64's peak. The right length is unknown (section 3), so the WSD branches at 15k and 22.5k (1.9M and 2.9M samples) cover shorter lengths too |
| EMA | on, constant decay 0.9995 (≈2k-update window); evaluate live and EMA at every save | Busbridge scaling; LeRobot saves both |
| Weight decay | 1e-4 is inert (τ ≈ 3 × 10⁸ updates). Leave it, or move it only in a separate arm | Wang & Aitchison |
| Dropout | 0. The cosine runs v3/v5 used LeRobot's default dropout 0.1 and still slid (v3) or peaked mid-run (v5) | `outputs/notes/2026-11-19_v5_postmortem/FINDINGS.md` |
| Precision | bf16 or fp32 on the A100 | Removes the fp16 scaler as a variable |
| Saves | every 2.5k in the decay phase, every 5k before | — |
| Seeds | 2 (different data order) | The noise floor for every comparison |
| Logging | `l1_loss`, `kld_loss`, grad norm, and the per-phase held-out L1 from diagnostic 2 every 5k | — |

- **Optional second arm (one change each, same schedule):**
  - (i) `use_vae=false`, if diagnostic 1 shows KL ≈ 0;
  - (ii) oversample the 2 s before the teacher's close by about 3-5×, a heuristic stand-in for SCRIM weights.

  SCRIM warns that weighting helps only if the base policy errs at those states. Diagnostic 2 shows whether it does.
- **Gradient accumulation trap.** If batch 128 needs accumulation anywhere (it should fit on an A100: 9 GB at batch 64 fp16 on the T4, Kaggle README), LeRobot's scheduler and EMA count loop steps. Set the warmup, decay and EMA lengths in loop steps.
- **Success criteria (pre-registered).**
  - **Recipe:** the mean of the final checkpoint's live and EMA scores and the 37.5k checkpoint's, on 200 scenes. Compare with the Kaggle v7 late checkpoints (30k/40k/50k mean ≈ 75/200; 88 with 35k) and with v7-laptop 20k (122).
  - **The user's goal, "improves steadily with steps", is met if:**
    - the end-of-cool-down scores of the branches at 15k, 22.5k and 30k (40k) are non-decreasing with length on 200 scenes, using paired tests;
    - the longest branch reaches ≥ 122.

    (Checkpoints inside one decay phase will agree with each other almost automatically as the lr goes to 0, so agreement there is not the test.)
  - **Peak:** best on heldout_v5, confirmed on heldout_v7.
- **What would change the plan.** If diagnostic 5(a) shows memorisation, or the 50k cool-down does *not* recover, the slide is drift, not noise. A schedule will then only freeze a good point, and the lever moves to data (DART/DAgger noise at the stalk where `NOISE_OFF` is set today) and to the objective (critical-phase weighting). That is the 11-29 note's section 4 path, which this note confirms as the fallback.

### Gaps
- None of the recipe numbers above has been tested on ACT for this task. The effect sizes are unknown. They are borrowed from LLM schedule studies, VLA fine-tuning configs and one preprint (SCRIM).
- Two seeds give only a rough noise floor. Kang 2026 needed 10 seed pairs to get a ±10-point CI on a two-task mean.
- I did not find how many held-out teacher episodes an offline per-phase metric needs to rank checkpoints reliably.
