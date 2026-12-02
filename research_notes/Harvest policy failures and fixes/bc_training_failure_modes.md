# BC training failure modes: peak-then-slide, checkpoint choice, shortcuts, data scaling, recovery data

Research notes, 2026-11-29. Our case: LeRobot ACT, ResNet18, three cameras, joint-position actions, chunk 100 executed open loop, 1,398 scripted-teacher demos (MuJoCo, 5-joint arm, cut truss + carry to crate). Settings: batch 64, constant LR 3e-5, AdamW, dropout OFF, image augmentation on. 100 held-out scenes: 15k 39, 20k 49, 25k 36, 30k 26. Cut rate flat (~72-75), but holding and placing after the cut get worse. An earlier run with dropout 0.1 and cosine decay peaked at 45k and then also slid. Only 2/100 scenes were solved by all four checkpoints. One earlier run keyed on clock time.

How to read this file:
- SIM means simulation, REAL means a real robot.
- Every source group ends with "Use for B.L.U.S.H:".
- Sources marked UNVERIFIED were seen only as search snippets or abstracts, so treat their numbers as leads.

Reference point, checked in the local clone `~/Desktop/personal_projects/github/lerobot` (upstream [configuration_act.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/configuration_act.py)). The LeRobot ACT defaults are:
- `optimizer_lr = 1e-5`
- `optimizer_lr_backbone = 1e-5`
- `optimizer_weight_decay = 1e-4`
- `dropout = 0.1`
- `kl_weight = 10.0`
- `chunk_size = n_action_steps = 100`
- `temporal_ensemble_coeff = None`
- `get_scheduler_preset()` returns None, which means a constant LR with no schedule.

Our run differs from these defaults in at least two ways: the LR is 3x higher (3e-5) and dropout is off. Batch size also differs from the ACT paper (64 vs 8), and our weight decay and backbone LR are not stated in the task.

---

## 1. robomimic (Mandlekar et al. 2021): success over epochs, validation loss as a selection signal, checkpoint selection

### Takeaway
robomimic is the strongest primary evidence that **validation loss is a poor checkpoint picker for BC**. The lowest-val-loss checkpoint was often near 0% success while the best rollout checkpoint was 64-84% (SIM). Success also swings a lot from checkpoint to checkpoint. It does **not** document a systematic peak-then-slide: in its runs success usually kept rising, or stayed noisy, long after val loss bottomed out. The paper's answer is to evaluate rollouts often and report the max.

### Cited Findings
**robomimic, "What Matters in Learning from Offline Human Demonstrations for Robot Manipulation" (CoRL 2021), [ar5iv 2108.03298](https://ar5iv.labs.arxiv.org/html/2108.03298). All SIM (robosuite) unless noted.**
- Challenge C4: "policy performance can change significantly from epoch to epoch", which makes it hard to pick the best model. — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Sec. 4.5: picking by best validation loss, or taking the final checkpoint, gives a policy "significantly worse than the best one (10% to 100% decrease)". — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Appendix: "Policy checkpoints can vary substantially in performance during training, even when performance appears to converge." — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Val-loss pick vs best checkpoint, with 30% of the data held out for validation over 3 seeds:
  - Square (PH): best 80.7±0.9, lowest val loss 2.7±1.9.
  - Transport (PH): best 64.0±2.8, lowest val loss 0.7±0.9.
  - Holding out more validation data did not improve the pick.
  - [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- The best val loss typically comes around epoch 100-300, and the best success much later. Success often keeps rising while val loss increases substantially. Conclusion: "validation loss is a poor measure of policy performance." — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Table 29 (BC-RNN), shown as val-loss pick / last checkpoint / best checkpoint:

  | Task | Val-loss pick | Last | Best |
  |---|---|---|---|
  | Square PH low-dim | 7.3±5.0 | 74.0±7.5 | 84.0±0.0 |
  | Transport PH low-dim | 4.0±5.7 | 59.3±5.0 | 71.3±6.6 |
  | Square PH image | 35.3±10.0 | 64.7±9.0 | 82.0±0.0 |
  | Transport PH image | 0.0±0.0 | 58.7±5.7 | 72.0±4.3 |

  The last checkpoint is roughly 10-20 points under the best. — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Epoch-to-epoch performance varies widely even with 50 rollouts per checkpoint. The authors put this down to the mismatch between the training objective and the evaluation objective. — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Protocol:
  - Image agents: 600 epochs × 500 gradient steps, evaluated every 20 epochs.
  - Low-dim agents: 2000 × 100 steps, evaluated every 50 epochs.
  - 50 rollouts per evaluation. The reported number is the max success over training, averaged over 3 seeds.
  - Lesson L3: "Improving offline policy selection is important for real world settings."
  - [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Learning-rate ablation (BC-RNN image agents, 1e-3 vs the default 1e-4):
  - Square PH 82.0 → 41.3±7.7; Transport PH 72.0 → 46.7±20.4; Square MH 76.7 → 28.7±4.1.
  - For image agents, a 10x higher LR roughly halved success. Low-dim agents were far less sensitive (Square PH 84.0 → 86.0).
  - [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Augmentation and observation ablations:
  - Removing pixel-shift (random-crop) augmentation: −47% relative on Square, −35% on Transport.
  - Removing the wrist camera: −9% and −43%.
  - Adding extra proprioception (end-effector velocity, joint info) hurt low-dim agents by 49-88% relative, but image agents by only 2-29%.
  - [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Overfitting by capacity: larger per-timestep MLPs reduced performance uniformly, "suggesting that it is possible to overfit to dataset actions if network architectures are too large." — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Use for B.L.U.S.H: never pick by val loss. Keep evaluating on rollouts, but tighten the grid to every 2.5k steps. Also report "last" and "mean of last N", alongside "best", so we can see how much of our 49 is a lucky draw.

### Inferences
- Our 49 → 26 slide by 30k is a steeper drop than anything robomimic reports for BC-RNN. There the last checkpoint is usually 10-20 points under the best, not half. Our earlier run with dropout 0.1 and cosine decay also slid, only later (peak 45k). So dropout and decay delayed the peak but did not remove the slide. Still untested: lr 1e-5, EMA and weight averaging, the executed open-loop horizon, and the data (diversity, recovery states).
- robomimic's image-agent LR sensitivity (10x higher LR → about half the success) is the closest published analogue to our "LR a bit high, no decay" setup. It is a different architecture, though, so this is a hint and not a measurement for ACT.

### Gaps
- robomimic does not test LR decay, EMA or weight averaging, so it cannot say whether those flatten the checkpoint-to-checkpoint noise.
- It gives no correlation coefficient between val loss and success, only the selection table.

---

## 2. ACT/ALOHA (Zhao et al. 2023) and Diffusion Policy (Chi et al. 2023): EMA, training length, checkpoint choice, ablations

### Takeaway
The two reference papers pull in opposite directions:
- **ACT picks the lowest-validation-loss checkpoint and uses no EMA.** Yet its own README says "train longer, success improves way after loss plateaus".
- **Diffusion Policy uses EMA weights**, cosine LR with warmup, evaluation every 50 epochs, and reports both the max and the mean of the last 10 checkpoints. The gap between those two numbers is itself a published measure of checkpoint instability.

Neither paper reports a training-length ablation or a peak-then-slide curve.

### Cited Findings
**ACT, "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (RSS 2023), [arXiv 2304.13705](https://arxiv.org/html/2304.13705)**
- Checkpoint choice: "we load the policy that achieves the lowest validation loss and roll it out in the environment." EMA is not mentioned. — [ACT paper](https://arxiv.org/html/2304.13705)
- Hyperparameters (Table III): LR 1e-5, batch 8, dropout 0.1, KL weight β=10, chunk k=100. About 5 h on one RTX 2080 Ti, about 80M parameters, trained from scratch per task. — [ACT paper](https://arxiv.org/html/2304.13705)
- Ablations (SIM, averaged over 2 tasks × scripted/human data):
  - Chunk size: success rises from 1% at k=1 to 44% at k=100, then dips slightly at k=200 and k=400.
  - Temporal ensembling: +3.3% for ACT.
  - CVAE: no difference on scripted data. On human data, success drops 35.3% → 2% without it.
  - [ACT paper](https://arxiv.org/html/2304.13705)
- Scripted vs human data (SIM, Table I), shown as scripted / human: Transfer Cube 97 / 82, Bimanual Insertion 90 / 60. Evaluation used 3 seeds × 50 trials. REAL used 1 seed × 25 trials. — [ACT paper](https://arxiv.org/html/2304.13705)

**ACT repo README, [tonyzhaozh/act](https://github.com/tonyzhaozh/act)**
- "TL;DR: if your ACT policy is jerky or pauses in the middle of an episode, just train for longer! Success rate and smoothness can improve way after loss plateaus." For real data: "train for at least 5000 epochs or 3-4 times the length after the loss has plateaued." The `--eval` flag loads "the best validation checkpoint." — [ACT repo](https://github.com/tonyzhaozh/act)
- Conflict: the README's "train much longer" and robomimic's "late checkpoints beat the val-loss pick" both cut against ACT's own lowest-val-loss selection. Our result (peak at 20k, slide after) cuts against "train longer" for our setup. — [ACT repo](https://github.com/tonyzhaozh/act); [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Use for B.L.U.S.H: the dropout + cosine run already showed that those two alone do not stop the slide. What remains to test is the LR level and averaging. Run one LeRobot-default ACT (lr 1e-5, dropout 0.1, wd 1e-4) with `--ema.enable=true` on the same v6 data, with the same 100-scene evaluation every 5k steps to 50k. If it still slides, look at the executed horizon and the data (Sections 4-6), not the optimiser.

**Diffusion Policy (RSS 2023 / IJRR), [arXiv 2303.04137](https://arxiv.org/html/2303.04137), plus the official config**
- Protocol (SIM): checkpoints every 50 epochs. Headline metric = mean of the last 10 checkpoints × 3 seeds × 50 initial conditions, about 1,500 rollouts per number. The best checkpoint is also reported. Training ran 3000 epochs for image tasks and 4500 for state tasks (paper). — [Diffusion Policy](https://arxiv.org/html/2303.04137)
- Max vs mean-of-last-10 shows how much checkpoints wobble (SIM, success fraction):

  | Task | DP-C | DP-T | LSTM-GMM |
  |---|---|---|---|
  | ToolHang ph, image | 0.95 / 0.73 | 0.76 / 0.47 | — |
  | Push-T, image | 0.91 / 0.84 | 0.78 / 0.66 | 0.69 / 0.54 |
  | ToolHang ph, state | — | — | 0.67 / 0.31 |

  The best checkpoint can sit 7-36 points above the mean of the late checkpoints. — [Diffusion Policy](https://arxiv.org/html/2303.04137)
- EMA: the paper has **no EMA ablation and no decay value**. It mentions EMA only to explain why it uses GroupNorm instead of BatchNorm (BatchNorm misbehaves with EMA). — [Diffusion Policy](https://arxiv.org/html/2303.04137)
- EMA and schedule values from the official config [train_diffusion_unet_hybrid_workspace.yaml](https://raw.githubusercontent.com/real-stanford/diffusion_policy/main/diffusion_policy/config/train_diffusion_unet_hybrid_workspace.yaml):
  - EMAModel with `power: 0.75`, `inv_gamma: 1.0`, `max_value: 0.9999`, `use_ema: True`.
  - AdamW, lr 1e-4, betas [0.95, 0.999], weight_decay 1e-6.
  - `lr_scheduler: cosine`, `lr_warmup_steps: 500`, `num_epochs: 3050` (the paper says 3000).
  - `rollout_every: 50`, and top-5 checkpoints kept by `test_mean_score`. The repo selects checkpoints by rollout score, not by loss.
- Appendix hyperparameters (paper):
  - LR 1e-4, cosine with linear warmup (500 steps CNN, 1000 Transformer).
  - Weight decay 1e-6 (CNN), 1e-3 to 1e-1 (Transformer).
  - Transformer attention dropout 0.01-0.3, which "varies greatly across different tasks".
  - Augmentation: random crop at train time, centre crop at test time.
  - Batch 64 for image tasks.
  - [Diffusion Policy](https://arxiv.org/html/2303.04137)
- REAL: Push-T used a fixed 12 h of training and the **last** checkpoint. The sauce tasks used 1000 epochs and the last checkpoint. — [Diffusion Policy](https://arxiv.org/html/2303.04137)
- IBC's "evaluation success rate oscillates, making checkpoint selection difficult", while its training loss falls smoothly (SIM, Fig. 6). — [Diffusion Policy](https://arxiv.org/html/2303.04137)
- Encoder ablation (SIM, Square PH), shown as from scratch / frozen pretrained / finetuned:
  - ResNet-18: 0.94 / 0.58 / 0.92.
  - CLIP ViT-B/16: 0.22 / 0.70 / 0.98.
  - Finetuning used a 10x lower LR for the encoder.
  - [Diffusion Policy](https://arxiv.org/html/2303.04137)
- Position vs velocity control: position control "consistently outperforms" velocity control (Fig. 4, no numbers in the text). An 8-step action horizon was best for most tasks. — [Diffusion Policy](https://arxiv.org/html/2303.04137)
- Use for B.L.U.S.H:
  - Copy the DP recipe onto ACT: cosine decay with 500 warmup steps, plus EMA (power 0.75, max 0.9999).
  - Pick checkpoints by rollout score.
  - Report "max" next to "mean of last 4 checkpoints" so the instability is visible in every table.

**LeRobot now ships EMA ([upstream PR #4323](https://github.com/huggingface/lerobot/pull/4323), "feat(train): add opt-in EMA of the policy weights (--ema.enable=true)"). Checked in our local clone `~/Desktop/personal_projects/github/lerobot`, `src/lerobot/configs/default.py` and `src/lerobot/scripts/lerobot_train.py`.**
- `EMAConfig` is off by default. Its defaults mirror the DP reference: `power=0.75`, `inv_gamma=1.0`, `max_decay=0.9999`. A constant `--ema.decay` (openpi style, 0.99) is also possible. `use_for_eval=True`.
- Every checkpoint also saves `pretrained_model_ema/`, which loads directly with `--policy.path=<ckpt>/pretrained_model_ema`.
- Offline eval loss always uses the live weights, not the EMA weights.
- Use for B.L.U.S.H: check that the Colab/training install includes #4323 (`grep -n "class EMAConfig" src/lerobot/configs/default.py`). Then rerun with `--ema.enable=true`, and evaluate `pretrained_model` and `pretrained_model_ema` side by side at every 5k step on the same 100 scenes. One run gives both curves, so it costs no extra training.

### Inferences
- No ACT-specific evidence says EMA helps, and none says it hurts. DP's practice and LeRobot's new flag make it the cheapest stabiliser to try. The paired raw/EMA evaluation within one run is the clean way to measure it.
- With batch 64 (8x the ACT paper's batch 8) and lr 3e-5, our steps cover far more data per step than ACT's. A 30k-step run here sees about 1.9M samples. Comparing step counts to the ACT README's epoch advice needs care.

### Gaps
- No published ACT training-length ablation was found.
- No published EMA ablation for ACT or the original DP was found.

---

## 3. Weight averaging (EMA, SWA, model soups, checkpoint merging) for robot imitation policies: effect sizes

### Takeaway
The evidence is thin. I found **no controlled study of SWA or model soups over checkpoints of one small BC run** such as ACT or DP. The direct numbers that exist:
- An EMA ablation on a large VLA-type model in SIM (vendor page): 36.5% raw → 42.0% with EMA.
- A confounded real-robot EMA comparison on DP (2 → 12 starts out of 20).
- Merging papers that combine *different* fine-tuned specialists or pre/post-finetune weights. That is a different problem from averaging checkpoints of one run, and naive averaging often fails there.

### Cited Findings
- **FLUX 3 Action (Black Forest Labs, vendor page, 7B "world action model", SIM, RoboLab-120 suite)**, [bfl.ai](https://bfl.ai/models/flux-3-action):
  - Raw model without EMA: 36.50%.
  - Online Power EMA (σ_rel 0.10): 42.00%, the best of 18 variants.
  - Post-hoc Power EMA peaks at 41.33% (σ_rel 0.15) and drops to 25% at σ_rel 0.25, so too much averaging hurts.
  - Offline EMA on raw checkpoints peaks at 40.83% (β=0.9997).
  - Online EMA beat the post-hoc reconstruction.
  - Caveats: a vendor report, not peer reviewed, and internally inconsistent elsewhere (DROID peak 40% at 26k vs a figure caption of 40.13% at 20k).
  - Use for B.L.U.S.H: sweep 2-3 EMA strengths (decay 0.999 / 0.9995 / 0.9999). Expect an optimum, and expect too strong a decay to hurt.
- **Cowling 2026, "Does Validation Loss Predict Real-Robot Success?" (REAL SO-101, ball pick)**, [arXiv 2611.00283](https://arxiv.org/html/2611.00283):
  - Across 11 paired EMA / non-EMA models, hold-out action error differed by ≤1.5%.
  - Untrimmed DP with EMA *started* 12/20 rollouts vs 2/20 without (Fisher p=0.002). π0.5 and trimmed DP showed no change.
  - The author warns the EMA models were retrained on different days, so the effect cannot be attributed to EMA alone. About 10 rollouts per checkpoint gives roughly ±15 points.
  - Main point: EMA can change closed-loop behaviour without any visible change in offline metrics.
  - Use for B.L.U.S.H: never judge EMA by eval loss. Judge it only by the 100-scene rollouts.
- **Offline checkpoint-averaging substitute (no merging): JEPA Policy, [arXiv 2609.09630](https://arxiv.org/pdf/2609.09630). UNVERIFIED (snippet only).** Reporting the last checkpoint instead of an averaged evaluation reportedly dropped mean success 77.4 → 62.5. This is about the evaluation protocol, not weight averaging.
- **Merging different policies (not one run's checkpoints). UNVERIFIED (snippets / abstracts):**
  - RETAIN, [arXiv 2512.08333](https://arxiv.org/pdf/2512.08333): linear interpolation between pretrained and finetuned VLA weights improves OOD performance while keeping generalist skills.
  - Trajectory-Calibrated Merging, [arXiv 2611.25575](https://arxiv.org/html/2611.25575): argues that cutting weight conflicts does not guarantee closed-loop success. Reports 77.83% on LIBERO when merging 4 specialists, 33 points above direct averaging (SIM).
  - Robot Fleet Learning via Policy Merging, [arXiv 2310.01362](https://arxiv.org/html/2310.01362): naive averaging of independently trained networks "would easily fail" without permutation alignment.
- Why one-run averaging is different (inference from the papers above): checkpoints from a single run share an initialisation and the same loss basin. That is the regime where EMA and SWA work in vision. The permutation problem the fleet-merging paper describes applies to independently trained networks, not to our 15k/20k/25k checkpoints.
- Use for B.L.U.S.H (cheap, no retraining):
  - Average the weights of the existing 15k + 20k + 25k checkpoints of `act_teacher_v6b64` (uniform soup, about 20 lines of torch). Also try 20k + 25k.
  - Run the 100-scene evaluation and compare with 49.
  - Then try a "greedy soup": add a checkpoint only if success does not drop.
  - Cost: three evaluations.

### Inferences
- If the slide comes from the weights wandering on a noisy, high-LR, no-decay path, averaging nearby checkpoints, or EMA, should recover at least the 20k level and smooth the curve. If the slide is real overfitting to the teacher's trajectories, averaging late checkpoints will not help and early stopping or data changes are needed. The soup test above tells these two apart with no new training.

### Gaps
- No SWA or model-soup study on ACT or DP checkpoints from a single run (SIM or REAL) was found.
- No effect size exists for EMA on ACT specifically.

---

## 4. Why policies get worse with longer training, and remedies with measured effects (LR decay, dropout, weight decay, augmentation, early stopping, data/recovery fixes)

### Takeaway
The best direct evidence for "success falls while training loss falls" is recent:
- **Sun, Simchowitz & Song 2026 ("Beyond Validation Loss"):** in single-task Diffusion Policy BC, mean success (pass@1) plateaus late, while coverage (pass@k, i.e. whether hard scenes stay solvable) **declines**. Success **polarises**: more initial conditions go to zero success and more go to high success. Overfitting drives it. An offline quantile-based criterion picks a better, earlier checkpoint.
- Older work: robomimic (checkpoint noise), Codevilla 2019 (seed variance; more data can hurt), DART / DAgger (compounding error).

Measured remedies: early stopping by rollouts, offline coverage/reliability selection, generative augmentation, DART noise injection (49 → 79% REAL), and recipe changes (LR, crop augmentation).

### Cited Findings
**Sun, Simchowitz & Song, "Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining" (Nov 2026), [arXiv 2611.01565](https://arxiv.org/html/2611.01565)**
- Setup:
  - SIM: Diffusion Policy trained from scratch on 200 demos for each of 5 MimicGen tasks; π0.5 on RoboCasa.
  - REAL: Push-T variant, 740 demos, 200 epochs, chunk 16.
  - [arXiv 2611.01565](https://arxiv.org/html/2611.01565)
- Pass@1 keeps improving or plateaus while large-k pass@k declines. The peak moves earlier as k grows. — [arXiv 2611.01565](https://arxiv.org/html/2611.01565)
- Polarisation (Appendix B, 500 Threading conditions × 32 rollouts): late training increases both the fraction of conditions with zero successes and the fraction with high success counts. — [arXiv 2611.01565](https://arxiv.org/html/2611.01565)
- Mechanism: two policies trained on split data first agree more on held-out inputs, then diverge as each fits its own split. Held-out denoising loss rises at the low-noise end while training loss keeps falling. — [arXiv 2611.01565](https://arxiv.org/html/2611.01565)
- Offline selection criterion, shown as pass@1 / pass@32, selected vs final checkpoint:
  - How it works: sample M actions per held-out observation, take error quantiles, normalise across checkpoints, then minimise max(coverage score from lower quantiles, reliability score from upper quantiles).
  - Threading D2: 0.371 / 0.886 vs 0.321 / 0.812.
  - Mug Cleanup D1: 0.558 / 0.914 vs 0.502 / 0.866.
  - On Threading it picked epoch 350, the same as the closed-loop oracle.
  - REAL: selected epoch 46 vs final epoch 200 gave pass@1 +10 points and pass@5 +20 points (20 initial states × 5 rollouts).
  - [arXiv 2611.01565](https://arxiv.org/html/2611.01565)
- Generative joint observation-action augmentation ("JointAug", 50/50 real/generated loss) prevents the late loss of coverage while matching or improving pass@1 (SIM). — [arXiv 2611.01565](https://arxiv.org/html/2611.01565)
- Use for B.L.U.S.H:
  - Re-score 15k/20k/25k/30k per scene with k>1. Run each of the 100 scenes 4-8 times with small perturbations (initial joint noise of a few mrad, truss pose jitter, render noise) and log pass@1 and pass@k per scene.
  - If late checkpoints show more all-or-nothing scenes, we have the polarisation effect.
  - Then try their offline criterion on the v6 hold-out episodes. LeRobot ACT sets the latent to zeros when not training (checked locally: `modeling_act.py`, `latent_sample = torch.zeros(...)` outside `self.training`), so it is deterministic at inference. To get M action samples, sample the CVAE latent z from the prior N(0, I) instead (a small code change).

**Cowling 2026 (REAL SO-101; ACT, DP, SmolVLA, π0.5; 930 rollouts, 82 checkpoints), [arXiv 2611.00283](https://arxiv.org/html/2611.00283)**
- Hold-out action error correlates with bench success within a model (ACT Spearman ρ −0.88). The paper says this is no stronger than episode count alone would produce. — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- At a fixed data budget the correlation vanishes (ACT +0.28). Across models at 200 episodes it inverts (ρ +0.90): "the policy with the lowest hold-out error succeeded in 3 of 110 rollouts." — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- Training loss correlates *positively* with success (+0.86 for ACT), so it orders data budgets backwards. — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- ACT hold-out action error plateaus by 20k-40k steps (from the fetched paper). Snippet-sourced, not seen in the fetched text: training ten times longer cut it only about 2%, while 12 → 200 episodes cut it 31-40%. — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- Trimming the idle lead-in from demos: DP went from 2/40 to 34/70 successes. Validation loss did not anticipate the gain (trimmed models scored slightly *worse* on validation). — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- Recommendation: use hold-out action error for stopping and for spotting broken runs. Do not use it to choose between converged checkpoints, seeds or model families. Report initiation failures separately. — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- Use for B.L.U.S.H:
  - Log hold-out action error only as a "run is broken" alarm.
  - Split every evaluation table into stage-wise failures (no cut / cut-but-dropped / held-but-misplaced / timeout). The cut-vs-place split is exactly where our slide lives.

**Codevilla et al. 2019, "Exploring the Limitations of Behavior Cloning for Autonomous Driving" (ICCV; SIM, CARLA), [ar5iv 1904.08980](https://ar5iv.labs.arxiv.org/html/1904.08980)**
- Estimated success variance from random seed and data order alone (CILRS, NoCrash): 23% (Empty), 26% (Regular), 42% (Dense). ImageNet initialisation reduces it to 4% / 12% / 38%. — [Codevilla 2019](https://ar5iv.labs.arxiv.org/html/1904.08980)
- Two models differing only in seed failed in different ways: one collided more, the other timed out by stopping needlessly. — [Codevilla 2019](https://ar5iv.labs.arxiv.org/html/1904.08980)
- More data did not reliably help. The best results came from 10 h of data, not 100 h. The "inertia" causal-confusion failure rose with more data. A speed-prediction auxiliary head reduced it (no-speed-head variant up to 14% worse). — [Codevilla 2019](https://ar5iv.labs.arxiv.org/html/1904.08980)
- Protocol: validation every 20k iterations, stop after 3 consecutive rises, LR ÷10 when the training loss stalls. They recommend several seeds per configuration. — [Codevilla 2019](https://ar5iv.labs.arxiv.org/html/1904.08980)
- Use for B.L.U.S.H: before reading any recipe change as an improvement, train 2 seeds of the baseline recipe. The seed-to-seed spread at a fixed step is the noise floor every ablation has to beat.

**Run-to-run instability in other manipulation BC (SIM, RLBench), "Effective Tuning Strategies for Generalist Robot Manipulation Policies", [arXiv 2410.01220](https://arxiv.org/html/2410.01220)**
- With 20 demos, the mean success of 31.2% ranged from 18.8% (worst run) to 49.2% (best run), a 30.4-point spread. This spread is across repeated tuning runs, not across checkpoints of one run, and the paper's wording of the lowest-run figure is ambiguous. They evaluated 25 trials × 10 tasks × 10 tuning runs, about 2,500 rollouts per configuration, against the 80-129 rollouts used for Octo / OpenVLA. — [arXiv 2410.01220](https://arxiv.org/html/2410.01220)
- Use for B.L.U.S.H: our 100 rollouts per checkpoint give a binomial SE of about ±5 points near 50%. Treat a 10-point difference between two checkpoints as unproven.

**Recipe levers with measured effects**
- LR: in robomimic image agents, a 10x higher LR roughly halved success (82.0 → 41.3 on Square PH, SIM). — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)
- Crop / shift augmentation: removing it cost 35-47% relative (robomimic, SIM). DP uses random crop at train time and centre crop at test time. — [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298); [Diffusion Policy](https://arxiv.org/html/2303.04137)
- LR decay plus EMA plus warmup is the DP default ([config](https://raw.githubusercontent.com/real-stanford/diffusion_policy/main/diffusion_policy/config/train_diffusion_unet_hybrid_workspace.yaml)). The Lin et al. data-scaling paper uses cosine decay, a 10x lower encoder LR (3e-5 vs 3e-4) and the final checkpoint ([arXiv 2410.18647](https://arxiv.org/html/2410.18647)). FLUX picks the best checkpoint during a 5k-step linear LR cooldown, evaluated every 1k steps ([bfl.ai](https://bfl.ai/models/flux-3-action)).
- Dropout and weight decay: the ACT default is dropout 0.1 and wd 1e-4 (local LeRobot config). DP Transformer dropout and weight decay "varies greatly across different tasks" ([Diffusion Policy](https://arxiv.org/html/2303.04137)). I found no isolated dropout ablation for ACT.
- Use for B.L.U.S.H: run a "cooldown" test with no retraining from zero. Resume the 20k checkpoint with a 5k-step linear LR decay to 0 (FLUX style), with EMA on, and evaluate every 1k steps.

### DART / DAgger-style recovery data (sub-topic e)
- **DART (Laskey et al. 2017, CoRL), [ar5iv 1703.09327](https://ar5iv.labs.arxiv.org/html/1703.09327):**
  - Method: inject noise into the *supervisor* while collecting demos so the data contains recoveries. The noise covariance is estimated from where the trained policy deviates from the supervisor, then scaled to a target error level α. Collection is iterative.
  - REAL (Toyota HSR, grasping in clutter): BC 49% → DART (α=3) 79% → DART (α=6) 72%, 20 evaluations each.
  - SIM MuJoCo: parity with DAgger and up to 3x less computation. On Humanoid, the noisy supervisor lost only 5% reward during collection, while DAgger policies had 80% less reward than the supervisor.
  - Isotropic noise *without* the optimised level performed poorly and gave unsafe policies.
  - Labels: the training target appears to be the supervisor's noise-free action at the visited state. This is my reading of their loss; the paper does not state it explicitly.
  - [DART](https://ar5iv.labs.arxiv.org/html/1703.09327)
- **DAgger:** de Haan 2019 reports DAgger needing hundreds of expert queries on MountainCar and tens of thousands on Hopper (SIM). In Wen 2020, DAgger with 1,000 queries beats the offline copycat fix on some tasks. — [de Haan 2019](https://ar5iv.labs.arxiv.org/html/1905.11979); [Wen 2020](https://ar5iv.labs.arxiv.org/html/2010.14876)
- Use for B.L.U.S.H: our scripted teacher can be queried anywhere in the sim, so DAgger is nearly free here.
  - **(a) DART:** re-record a few hundred episodes with joint-space Gaussian noise on the *executed* action, sized to the policy's measured deviation from the teacher in the carry phase. Store the teacher's clean action as the label.
  - **(b) DAgger:** roll out the 20k checkpoint on training scenes, re-label every visited state with the teacher's action (especially after the cut, while holding and placing), aggregate, and fine-tune.
  - Make sure the teacher can re-plan from off-nominal states (truss swinging, partial grip). Otherwise the labels are wrong.

### Inferences
- Our pattern fits a mechanism specific to the carry stage: the cut stays flat at about 72-75 while hold/place fall:
  - The cut happens under tight visual guidance at the truss.
  - Hold and carry run long after the cut, inside 100-step open-loop chunks.
  - Small grip or pose errors compound there, and a policy that has fitted the teacher's nominal trajectories more tightly (later checkpoints) has less slack to absorb them. This is the coverage-loss / polarisation story of 2611.01565 plus the compounding error DART targets.
  - This is an inference. To test it, rerun with `n_action_steps` 25-50 instead of 100 (no retraining) and see whether late checkpoints recover more than early ones.
- **Overlap check (inference):** if scene outcomes were independent across checkpoints, the expected number of scenes solved by all four is 100 × 0.39 × 0.49 × 0.36 × 0.26 ≈ **1.8**. We saw **2**. ⚠️ This assumes cut failures are also independent. If the same ~27 scenes fail the cut at every checkpoint, the independent-after-the-cut expectation rises to about 4.6 (73 × Π(p_i/0.73)), and 2 is then slightly *below* chance. Check first whether the cut-failing scenes coincide across checkpoints. Either way there is no sign of positive per-scene correlation. So per-scene success is close to uncorrelated across checkpoints. That is what high per-scene variance (outcomes near a knife edge), or polarisation that reshuffles which scenes are solvable, would produce. Do not read it as each checkpoint learning a different skill until repeat rollouts (the pass@k test above) show that a given checkpoint solves the same scene reliably.
- Statistical noise: 49 vs 39 (Δ10) is about 1.4 SE apart (SE of the difference ≈ 7 points at n=100), so it is not significant. 49 vs 26 (Δ23, about 3.3 SE) is a real decline.

### Gaps
- No paper isolates "constant LR, no decay" vs "cosine" for ACT with rollout curves.
- No ACT dropout ablation was found.
- I did not read the polarisation numbers in Appendix B of 2611.01565 beyond the summary (the figures were not extracted).

---

## 5. Causal confusion, copycat and shortcut learning in BC, and tests for it

### Takeaway
Giving a BC policy *more* information can lower validation error and still give worse closed-loop performance:
- de Haan 2019: adding the previous action to the input.
- Wen 2020: adding observation history leads the policy to copy the previous action.
- 2025-2026: proprioceptive state lets the policy memorise trajectories.

The tests are simple ablations and probes:
- Remove or noise the suspect input.
- Probe whether the shortcut variable (previous action, timestep) can be decoded from the features.
- Build perturbation tests where the shortcut and the true cause disagree.

### Cited Findings
**de Haan, Jayaraman & Levine 2019, "Causal Confusion in Imitation Learning" (NeurIPS), [ar5iv 1905.11979](https://ar5iv.labs.arxiv.org/html/1905.11979)**
- Test design: same architecture and demos. "Original" observation = noise in place of the previous action. "Confounded" = the previous action included (in Atari, as an overlaid symbol). Environments: MountainCar, Hopper, Atari Pong / Enduro / UpNDown. Not CARLA. — [de Haan 2019](https://ar5iv.labs.arxiv.org/html/1905.11979)
- Confounded policies reach lower training and validation error but earn less reward. As demos increase, the original approaches expert level, while the confounded policy "either requires many more demonstrations to reach equivalent performance, or fails completely." — [de Haan 2019](https://ar5iv.labs.arxiv.org/html/1905.11979)
- Real-world evidence they cite (Wang et al., driving): history-based models had better validation perplexity (0.834 vs 0.989) but more interventions (2.94 vs 1.30) and collisions (6.49 vs 3.38). — [de Haan 2019](https://ar5iv.labs.arxiv.org/html/1905.11979)
- Remedy: a graph-parameterised policy plus targeted interventions. Policy execution approached the original's level after "tens of episodes" on MountainCar and Hopper (GAIL needed about 1.5k on Hopper). — [de Haan 2019](https://ar5iv.labs.arxiv.org/html/1905.11979)
- Use for B.L.U.S.H: run de Haan's ablation per input. Train or evaluate variants with the joint-state input noised or zeroed, and with one camera dropped, and compare closed-loop success, not loss.

**Wen et al. 2020, "Fighting Copycat Agents in Behavioral Cloning from Observation Histories" (NeurIPS), [ar5iv 2010.14876](https://ar5iv.labs.arxiv.org/html/2010.14876)**
- Setting: six MuJoCo tasks made partially observable by keeping only joint positions. SIM, no CARLA. — [Wen 2020](https://ar5iv.labs.arxiv.org/html/2010.14876)
- Diagnostic 1, action predictability: an MLP predicts the next action from the previous 9 actions. The history policy's actions are *more* predictable than the expert's (Walker2d MSE 0.46e-2 vs 2.47e-2). A higher ratio correlates with lower reward. — [Wen 2020](https://ar5iv.labs.arxiv.org/html/2010.14876)
- Diagnostic 2, probe: decode the previous action from the policy embedding. For BC-OH on Hopper the probe MSE is 0.38e-3, vs 5.00e-3 using only the target action. — [Wen 2020](https://ar5iv.labs.arxiv.org/html/2010.14876)
- Fix: a target-conditioned adversary that removes previous-action information, plus an information bottleneck. Reward, BC-OH → fix: Walker2d 592 → 1296, Hopper 293 → 1086, HalfCheetah 820 → 1250 (expert 2428 / 1780 / 1336). — [Wen 2020](https://ar5iv.labs.arxiv.org/html/2010.14876)
- Use for B.L.U.S.H: for the clock-time collapse, train a linear probe on frozen ACT encoder features to predict the episode timestep. A high R² on held-out episodes means time is decodable, so the policy *can* key on it. Track probe R² across 15k → 30k: if it rises as success falls, that is strong evidence of shortcut growth.

**Proprioception shortcut: "Do You Need Proprioceptive States in Visuomotor Policies?" (2025), [arXiv 2509.18644](https://arxiv.org/html/2509.18644v2), REAL**
- Claim: state inputs make policies "prone to overfitting by simply memorizing the training trajectories." Test: change table height or shift objects outside the training range. — [arXiv 2509.18644](https://arxiv.org/html/2509.18644v2)
- ACT without vs with state, height / horizontal generalisation: 0.933 / 0.517 vs 0 / 0.084. DP: 0.867 / 0.533 vs 0 / 0. In-domain performance was comparable (LIBERO 0.945 vs 0.938). — [arXiv 2509.18644](https://arxiv.org/html/2509.18644v2)
- Important limit: the state-free gains appeared **only with relative end-effector actions**. In the state-free setting (Table III), absolute EEF, relative joint and **absolute joint actions scored 0 on both generalisation splits** (height and horizontal). The gains also needed a wide field of view, and noise-augmenting the state reached only 24/30 and 11/30. — [arXiv 2509.18644](https://arxiv.org/html/2509.18644v2)
- Use for B.L.U.S.H: we use absolute joint-position actions, so do not drop state outright. Instead, add Gaussian noise to `observation.state` during training (cheap) and do a held-out "shifted scene" evaluation. A test-time stress check is also free: at evaluation, perturb the state input by ±a few degrees and see whether carry success collapses.

**Shortcut learning across datasets (UNVERIFIED, abstract only): "Shortcut Learning in Generalist Robot Policies: The Role of Dataset Diversity and Fragmentation", [arXiv 2508.06426](https://arxiv.org/html/2508.06426v1)**
- Attributes shortcuts to low diversity within sub-datasets and gaps between them. It studies augmentation as a mitigation.

**Timing / idle shortcuts in REAL data: Cowling 2026, [arXiv 2611.00283](https://arxiv.org/html/2611.00283)**
- Untrimmed demos (idle lead-in) caused 96% "initiation failure" for DP. Trimming took DP from 2/40 to 34/70. Validation loss did not catch it. — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- Use for B.L.U.S.H: check that the scripted teacher has no fixed-duration phases (fixed wait before closing the jaw, fixed dwell before release). Fixed phase lengths make clock time predictive of the action. Randomise phase durations per episode in the generator.

### Inferences
- Our earlier clock-time collapse is *consistent with* this family of shortcuts, but nothing fetched here establishes its mechanism. Confirm with the pause and probe checks below before treating it as causal confusion.
- **Clock-time test (perturbation where shortcut and true cause disagree):** insert a random 0-3 s pause at the start, or slow the arm by a random factor, then measure whether the jaw opens at a fixed time or at the right arm pose. This is de Haan's intervention idea applied to time. If our teacher's phase timing was deterministic, randomising it in the data is the fix, as Wen and de Haan suggest: remove the spurious correlation from the data.
- 100-step open-loop chunks also create a time-like structure: the chunk index acts like a clock inside each chunk. Shorter executed horizons reduce how long a shortcut can act without visual feedback.

### Gaps
- I found no paper that studies "keying on clock time" in ACT specifically. The Wen probe method is the closest test.
- I did not read the full shortcut-learning (2508.06426) or data-quality (Belkhale et al. 2023, [arXiv 2306.02437](https://arxiv.org/abs/2306.02437); abstract only: "state diversity is not always beneficial"; action divergence and transition diversity interact) papers.

---

## 6. Data scaling in imitation learning (more demos vs more diverse scenes), plus community reports

### Takeaway
In REAL manipulation data scaling (Lin et al. 2024), **diversity of environments and objects follows roughly a power law, while the number of demos per environment saturates fast** (plateau at about 50 demos per env-object pair). robomimic and Codevilla show that more data usually, but not always, helps, and that dataset bias can make more data hurt. At 1,398 demos, the likely lever for us is **scene diversity and recovery states**, not raw episode count. Community (LeRobot / ACT) reports of peak-then-slide are anecdotal guides, not measurements.

### Cited Findings
**Lin et al. 2024, "Data Scaling Laws in Imitation Learning for Robotic Manipulation" (REAL, more than 15,000 rollouts), [arXiv 2410.18647](https://arxiv.org/html/2410.18647)**
- Generalisation to new objects / environments scales roughly as a power law in the number of training objects / environments / env-object pairs. Demo count shows no clear power law: it rises fast, then plateaus. — [Lin 2024](https://arxiv.org/html/2410.18647)
- Plateaus: about 400 / 800 / 1,600 demos for 8 / 16 / 32 env-object pairs, i.e. about 50 per pair. Diversity is "far more effective than increasing the absolute number of demonstrations." — [Lin 2024](https://arxiv.org/html/2410.18647)
- Recipe: about 32 env-object pairs, 50 demos each, one object per environment. Results: 85-92.5% success in 8 unseen environments across 4 tasks. — [Lin 2024](https://arxiv.org/html/2410.18647)
- Training: AdamW, LR 3e-4 for the policy and 3e-5 for the encoder, cosine decay, batch 256, final checkpoint. DINOv2 ViT-L fully fine-tuned scored 0.90, vs frozen 0.00 and from scratch 0.03. A bigger U-Net did not help (0.88 / 0.90 / 0.83). — [Lin 2024](https://arxiv.org/html/2410.18647)
- Use for B.L.U.S.H: run a data-scaling ablation on v6 as subsets: (a) 350 / 700 / 1,398 episodes with all scene types; (b) the same counts with scene diversity reduced (e.g. half the truss/plant layouts). If (a) plateaus early and (b) hurts more, the next data budget should go to new scene variation (truss geometry, stem angles, crate positions, lighting), not more episodes of the same distribution.

**robomimic dataset size (SIM), [robomimic](https://ar5iv.labs.arxiv.org/html/2108.03298)**
- Lift and Can reach 75-100% success with 20% of the data. Harder tasks gain significantly from 20 → 50 → 100%.
- Multi-human (MH, 300 demos) results came out below proficient-human (PH, 200 demos). Mixed-quality data hurts, so quality and consistency beat quantity.
- Use for B.L.U.S.H: our scripted teacher is consistent, like PH. Do not add a second inconsistent teacher variant without a quality filter.

**Codevilla 2019 (SIM driving), [ar5iv 1904.08980](https://ar5iv.labs.arxiv.org/html/1904.08980)**
- Best results came from 10 h of data, not 100 h. Dataset bias makes more data saturate or hurt, and inertia failures rise with data. — [Codevilla 2019](https://ar5iv.labs.arxiv.org/html/1904.08980)
- Use for B.L.U.S.H: if we scale data, balance it by scene type and phase, and avoid over-representing easy scenes.

**Cowling 2026 (REAL SO-101, closest hardware analogue), [arXiv 2611.00283](https://arxiv.org/html/2611.00283)**
- Snippet-sourced (search result, not seen in the fetched text): going from 12 to 200 episodes cut ACT hold-out action error by 31-40%, while training 10x longer cut it by about 2%. Data beats steps. — [arXiv 2611.00283](https://arxiv.org/html/2611.00283)
- A companion scaling study is UNVERIFIED (snippet only): "From 12 to 200 Demonstrations: How ACT, Diffusion Policy, SmolVLA and π0.5 Scale on a Low-Cost Arm", [arXiv 2610.37170](https://arxiv.org/pdf/2610.37170). It reportedly found ACT flat between 100 and 200 demos and could not tell a ceiling from under-training.

**Diffusion Policy**: DP beat LSTM-GMM "at every training dataset size" (SIM, Appendix A.5). — [Diffusion Policy](https://arxiv.org/html/2303.04137)

**Community reports on ACT / LeRobot overfitting with training (anecdotal, not measured)**
- ACT README: success and smoothness "can improve way after loss plateaus"; "train for at least 5000 epochs or 3-4 times the length after the loss has plateaued" (REAL guidance). This argues *against* a generic slide. — [ACT repo](https://github.com/tonyzhaozh/act)
- Hugging Face forum: there is no universal ACT success number for 50 episodes. One example policy's 60% success was concentrated in well-covered parts of the workspace, and slow inference (about 8 Hz vs 27-28 Hz teleop) made the policy look worse. It also references closed LeRobot issue #545 (more episodes did not fix unseen spatial combinations). — [HF forum](https://discuss.huggingface.co/t/what-is-the-expected-success-rate-for-a-act-trained-model-using-50-episodes/178517)
- Seeed Studio guide (vendor tutorial, UNVERIFIED wording from a snippet): evaluate earlier checkpoints when later ones underperform, and stop when evaluation success plateaus. — [Seeed wiki](https://wiki.seeedstudio.com/robotics/hands_on_act_training/)
- LeRobot ACT docs give no guidance on when more steps hurt. — [LeRobot docs](https://huggingface.co/docs/lerobot/en/act)
- Use for B.L.U.S.H: the community has no evidence that ACT *must* slide. Our dropout + cosine run delayed the slide without removing it, so the remaining suspects are the LR level, the lack of averaging, the 100-step open-loop horizon and the data. The default-recipe + EMA control run (Section 2) separates the first two from the last two.

### Inferences
- With 1,398 demos from one scripted teacher, we are probably well past the "demos per scene type" plateau and short on (i) scene diversity and (ii) off-nominal states after the cut. The second is what DART / DAgger supply and what the slide in hold/place points to.
- Published evidence for "BC gets worse the longer you train" is **thin and recent**. The clearest primary source is 2611.01565 (coverage falls while mean success plateaus). Older classics show noise and val-loss mismatch, not a monotonic slide. Our 49 → 26 is stronger than the literature. Since dropout + cosine only delayed it, the more likely specifics are the LR level (3e-5), no weight averaging, 100-step open-loop chunks through a long carry stage, and a lack of off-nominal carry states in the data.

### Gaps
- I found no published LeRobot GitHub issue documenting an ACT success curve that peaks and then declines.
- I did not verify the 2610.37170 numbers beyond the snippet.
- I found no data-scaling study for SIM scripted-teacher datasets of our size (about 1-2k episodes) that separates "more episodes" from "more scene variety".

---

### Cheap experiment queue (ordered by cost, all from the sources above; filed under Section 6)
1. **No training: weight soup.** Uniform average of the 15k/20k/25k checkpoints, and of 20k/25k. Evaluate on 100 scenes. (Section 3)
2. **No training: shorter open-loop horizon.** `n_action_steps` 25/50 on 20k and 30k. (Section 4 inference)
3. **No training: repeat-rollout pass@k.** 100 scenes × 4-8 perturbed repeats at each checkpoint. Check polarisation and the 1.8-vs-2 overlap. (Sections 4 and 6; [2611.01565](https://arxiv.org/html/2611.01565))
4. **No training: clock-time probe and pause test.** Linear probe for the timestep on encoder features; random start pause at evaluation. (Section 5; [Wen 2020](https://ar5iv.labs.arxiv.org/html/2010.14876))
5. **Short fine-tune: cooldown from 20k.** 5k steps of linear LR decay to 0 with `--ema.enable=true`, evaluated every 1k steps. ([FLUX](https://bfl.ai/models/flux-3-action); LeRobot PR #4323)
6. **Full run: LeRobot-default control** (lr 1e-5, dropout 0.1, wd 1e-4) with EMA on, evaluated every 5k steps on raw and EMA weights, 2 seeds. ([ACT](https://arxiv.org/html/2304.13705); [Codevilla](https://ar5iv.labs.arxiv.org/html/1904.08980))
7. **Data: DART / DAgger** carry-phase recovery episodes from the scripted teacher, then fine-tune. ([DART](https://ar5iv.labs.arxiv.org/html/1703.09327))
8. **Data: diversity-vs-count subset ablation.** ([Lin 2024](https://arxiv.org/html/2410.18647))

Per project rules, nothing trains or records without K7's go-ahead. Items 1-4 are evaluation-only.
