# Model and training-recipe levers that push a BC policy toward task competence instead of memorisation (B.L.U.S.H ACT, v9 planning)

Research notes, 2026-12-07. Scope: the model and the training recipe only. Dataset content and curation, training length, recovery data and RL fine-tuning belong to other researchers; they get one-line pointers here at most.

Our case (v7): LeRobot ACT with a CVAE (latent 32, kl_weight 10), ResNet18 ImageNet backbone, dim 512, 4 encoder layers and 1 decoder layer, chunk 100 with all 100 executed and no temporal ensembling, n_obs_steps 1. Inputs are 3 cameras at 320x240, 6-D joint state and 6-D environment_state. Dropout 0, AdamW lr 3e-5 constant, wd 1e-4, batch 64, fp16 on a T4. Data: 1,998 episodes, about 960k frames, about 3.3 epochs at 50k steps. The best is 128/200 at 35k (82 / 128 / 76 / 67 at 30k / 35k / 40k / 50k). Misses cluster at the stalk close.

**How to read this file**
- Evidence grades:
  - **[PR-rep]** peer-reviewed and replicated across papers;
  - **[PR]** a single peer-reviewed paper;
  - **[Pre]** an arXiv preprint;
  - **[Anec]** a blog, issue, doc or single-user report.
- SIM or REAL is the setting of the cited result.
- **UNVERIFIED** means the claim was seen only in a search snippet, not in the fetched paper.
- **[Prior]** means the finding is already in `../Harvest policy failures and fixes/bc_training_failure_modes.md` or `chunking_gripper_evaluation.md` (2026-11-29). It is cited here only to confirm or contradict it, not repeated, and its full citation is in those files.
- **[Prior; agrees]** means new evidence in this note agrees with the prior finding. It does **not** mean the prior source was re-read.
- Every item ends with **Use for B.L.U.S.H / Cost**.

Primary URLs for the [Prior] sources:
- ACT [arXiv 2304.13705](https://arxiv.org/abs/2304.13705)
- Diffusion Policy [arXiv 2303.04137](https://arxiv.org/abs/2303.04137)
- robomimic [ar5iv 2108.03298](https://ar5iv.labs.arxiv.org/html/2108.03298)
- de Haan 2019 [ar5iv 1905.11979](https://ar5iv.labs.arxiv.org/html/1905.11979)
- Wen 2020 [ar5iv 2010.14876](https://ar5iv.labs.arxiv.org/html/2010.14876)
- proprioception [arXiv 2509.18644](https://arxiv.org/html/2509.18644v2)
- coverage / polarisation [arXiv 2611.01565](https://arxiv.org/html/2611.01565)

Code facts below were read in the local LeRobot clone at commit `5aa74557`. Upstream files:
- [configuration_act.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/configuration_act.py)
- [modeling_act.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py)

The LeRobot ACT docs advise only "Start with defaults", batch 8 and about 100k steps ([LeRobot ACT docs](https://huggingface.co/docs/lerobot/en/act)) [Anec].

**Local code facts checked for this note.** These change several recommendations.
1. **Random shift augmentation is already partly on. This contradicts the brief's "no random crop/shift".**
   - Where: LeRobot commit `5aa74557`, the commit pinned in `sim/colab_train_act_v8.ipynb`, file `~/Desktop/personal_projects/github/lerobot/src/lerobot/transforms/transforms.py` lines 640-684. There, `--dataset.image_transforms.enable=true` turns on the default set of six transforms:
     - brightness, contrast, saturation and hue (`ColorJitter`);
     - `SharpnessJitter`;
     - **`RandomAffine(degrees=±5, translate=(0.05, 0.05))`**, added upstream 2025-10-19 (#2145).
   - `max_num_transforms=3` is sampled without replacement and with equal weights. Each camera image therefore gets the affine with probability 0.5.
   - What the affine does: a shift of up to ±16 px horizontally and ±12 px vertically at 320x240, plus up to ±5° rotation. It is drawn independently per camera, the claw camera included (`dataset_reader.py:450` calls the transform per camera key).
   - **Confirmed for v7:** the saved config `outputs/train/act_teacher_v7s5b64/checkpoints/030000/pretrained_model/train_config.json` has `enable: True`, `max_num_transforms: 3`, and `affine: RandomAffine degrees [-5,5], translate [0.05,0.05]`.
   - Both `sim/colab_train_act_v7.ipynb` and `..._v8.ipynb` pin `lerobot@5aa74557` and pass only `--dataset.image_transforms.enable=true`.
   - Consequence: the shifted image and the **unshifted** `environment_state` pixel numbers disagree on about half the frames. The drawn box and cross move with the image.
   - Size of the disagreement: up to 16 px at 320 px, i.e. 32 px in the 640-px frame the cue is measured in. At the birdseye scale of about 1 mm/px at the stalk (`truss_target.py` comment), that is about 3 cm. The v7 cue comes from the trio rig's `high` camera, whose scale I did not check. So treat "centimetre order" as unverified.
2. **`environment_state` is a per-episode constant cue.**
   - Contents: `[box_cx, box_cy, box_w, box_h, cut_u, cut_v]`, the target truss's box and cut point in pixels. They are taken on the start frame and "held for the whole episode" (`sim/truss_target.py` lines 1-33; `so101_mujoco.py` `env_state()`).
   - So it is a 6-number key that nearly identifies the episode. Together with joint state, it is an ideal lookup index (see Q1, Q6).
   - Local measurement: the v5 post-mortem's gate "share of a 30 px cue shift the jaw follows" scored **0.00-0.19** (`sim/scripts/postmortem_v5/README.md`). The v5 policy largely ignored the cue. This has not been re-measured for v7. `eval_truss.py --cue-shift` exists for that.
3. **Dropout 0 was a deliberate post-mortem fix.**
   - On v5 with dropout 0.1, the inference-mode answer was 4-6% "stretched" relative to the training-mode answer.
   - Jaw error at the teacher's close: 11.0 mm at inference against 4.9 mm for the mean of 16 dropout-on answers (`sim/scripts/postmortem_v5/README.md`).
   - Any advice to put dropout back must keep that gate.
4. **ACT plumbing:**
   - `n_decoder_layers=1` is LeRobot's default. Its comment says that, although the original ACT has 7 decoder layers, a bug in the code means only the first is used (tonyzhaozh/act issue #25). So our 1 layer is the effective original, not a reduction.
   - The backbone uses `FrozenBatchNorm2d` (`modeling_act.py:331`), so BN statistics stay at their ImageNet values.
   - `optimizer_lr_backbone` is a real separate parameter group (`modeling_act.py:75-92`). v8 sets it equal to lr (3e-5).
   - `replace_final_stride_with_dilation` exists (config line 100). It turns the stride-32 ResNet into stride 16.
   - **`n_obs_steps != 1` raises an error** in ACT (`configuration_act.py:148`), so history needs code.
   - Only torchvision backbones load (`getattr(torchvision.models, ...)`), so DINOv2 or SigLIP needs code.
   - LeRobot ships `diffusion`, `smolvla`, `pi0`, `pi05` and `groot` policies (`src/lerobot/policies/`).
5. **Already tried on v7, from `reports/Where v7 fails and the v8 plan.md`.** All results are out of 200 held-out scenes unless noted.
   - **Cool-down:** v7 20k plus 5k updates, lr 3e-5 → 0 cosine, with EMA. **116 vs 122, no gain** (p 0.55). The jaw ended closer to the cut point (median 5.0 vs 4.3 mm) but lost the truss at the cut more often.
   - **Execution horizon with absolute actions:** 75 or 50 actions per plan gave 61 / 61 vs 62 of 100. The report's reading: "The close follows the plan's clock, whatever the clock."
   - **Refiner** (re-plan every 10 frames near the close): 115 vs 122.
   - **Weight blends:** worse (49 and 57 vs 62 of 100).
   - **Conflicting labels near the stalk are real:** 211 of v7's 300 DAgger rescues first move the jaw *away* from the stalk. Training without them gave 113 vs 94 when planning every 25 frames.

   Recommendations below that overlap these tests are marked.

---

## Q1. How do papers tell memorisation from task learning in BC, and what does "memorisation" mean at about 3 epochs?

### Takeaway
The 2025-26 view is that small-data visuomotor BC policies behave much like a **lookup table over training trajectories**:
- the input is mapped to the nearest stored action chunk;
- "generalisation" is interpolation where demos are locally dense.

Papers detect this in four ways:
- inputs far out of distribution still yield a *training* trajectory;
- a similarity score shows rollouts re-executing one demo;
- success falls with distance from the demonstrated configurations;
- a nearest-neighbour or lookup baseline matches the learned policy.

At 3.3 epochs, memorisation is not per-sample overfitting. Each trajectory is seen hundreds of times through its near-duplicate frames. The risk is retrieval keyed on a few shortcut inputs.

### Cited Findings
- **ALT, "Demystifying Diffusion Policies: Action Memorization and Simple Lookup Table Alternatives" (ICLR 2026) [PR] REAL** ([arXiv 2505.05787](https://arxiv.org/html/2505.05787v1); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10009689)):
  - Abstract: diffusion policies "essentially memorize an action lookup table—and this is beneficial."
  - "Even when conditioned on wildly out of distribution (OOD) images of cats and dogs, the Diffusion Policy still outputs an action sequence from the training data."
  - Setup: cup grasping, "30 demonstrations of cup locations evenly spaced throughout the workspace", third-person plus wrist camera.
  - Metric: S = 1 − s(τ_r, τ_1)/s(τ_1, τ_2), the distance of a rollout to its nearest training trajectory, normalised by the gap between the two nearest. S = 1.0 means exact re-execution; S = 0.5 means halfway between the two.
  - The authors note the metric "does not measure action quality, just action recall."
  - Caveat in the paper: memorisation "is not absolute: when the training data is locally dense, models may still interpolate between nearby points."
  - Table 1: DP ID recall 100%; the ALT lookup also had 100% recall, at 0.0034 of the inference time and 0.0085 of the memory.
- **VINN (Pari et al., arXiv 2112.01511; RSS 2022 per my memory, venue not verified here) [Pre/older]:**
  - Decouples representation from behaviour and predicts actions by "non-parametric Locally Weighted Regression" over learned embeddings.
  - It is the standard lookup baseline: if kNN over frozen features matches end-to-end BC, the BC policy adds little beyond retrieval.
  - [arXiv 2112.01511](https://arxiv.org/abs/2112.01511)
- **ACT paper [Prior]:** the chunked VINN baseline improved with chunking but stayed below ACT ([chunking_gripper_evaluation.md Q1](../Harvest%20policy%20failures%20and%20fixes/chunking_gripper_evaluation.md)).
- **DemoGen (arXiv 2502.16932; RSS 2025 per memory, unverified) [Pre] REAL:** names "limited spatial generalization capability" as the key reason visuomotor policies need so much data. The fix is synthesising demos at new object configurations, i.e. covering the space rather than hoping for extrapolation. — [arXiv 2502.16932](https://arxiv.org/abs/2502.16932)
- **Data Scaling Laws in Imitation Learning (Lin et al., arXiv 2410.18647; ICLR 2025 per memory) [PR] REAL:**
  - Tested on 8 unseen environments × 2 unseen objects.
  - "the diversity of environments and objects is far more important than the absolute number of demonstrations".
  - With environments and objects fixed, there is "no clear power law" in demo count; performance plateaus.
  - Their memorisation test is simply held-out environments and objects.
  - [arXiv 2410.18647](https://arxiv.org/html/2410.18647)
- **Proprioception shortcut [Prior, confirmed]:** 2509.18644 tests memorisation by moving the table height or the objects outside the training range. With state, ACT went to 0 / 0.084; without state, 0.933 / 0.517. — [arXiv 2509.18644](https://arxiv.org/html/2509.18644v2)
- **Sim is a weak proxy for real (Dasari et al., CoRL 2023) [PR] SIM+REAL:**
  - Sim and real performance across pre-training datasets: R² = 32%.
  - Design choices (dropout) flip sign between sim and real.
  - Relevant to us because our *only* test bed is sim held-out scenes.
  - [arXiv 2310.09289](https://arxiv.org/pdf/2310.09289)
- **Measurement noise [Pre] REAL:** on SO-101, "the same checkpoint tested twice differs by 2 successes in 10 on average". — [Cowling, arXiv 2610.37170](https://arxiv.org/pdf/2610.37170)
- **Coverage vs pass@1 and polarisation [Prior]:** 2611.01565 (late training makes scenes all-or-nothing). Already in bc_training_failure_modes.md §4.

### Inferences
- **What memorisation means for us at about 3.3 epochs:**
  - 960k frames over 1,998 episodes is about 480 frames per episode.
  - Within an episode, consecutive frames are near-duplicates.
  - Each frame is a training sample about 3.3 times. But each action is also a target inside up to 100 overlapping chunks, and neighbouring frames are near-duplicates.
  - So the *path* of each demo is fitted far more often than "3.3 epochs" suggests.
  - "Few epochs" therefore does not protect against trajectory retrieval. This is my inference; no source quantifies it.
  - Our ACT is deterministic at inference (z = 0 [Prior]), which makes it a natural regressor onto the nearest demo chunk.
- **Cheap tests that need no training, in priority order** (all use existing `eval_truss.py` options or the offline scripts):
  1. **Train-scene vs held-out gap at the same checkpoint.** Run the 35k checkpoint on 200 *training* scenes (start states from the dataset) and on the 200 held-out scenes.
     - A large gap (for example 85% vs 64%) means retrieval works where a demo exists.
     - A small gap means the failures are skill failures, not memorisation.
  2. **Cue-shift test.** `--cue-shift` with `--cue-shift-what numbers` and then `overlay`: what share of a 30 px cue shift the jaw follows (the v5 gate scored 0.00-0.19).
     - A low share for both means the policy is not using the target cue. It is placing the jaw where similar-looking demos placed it.
  3. **ALT-style similarity score.**
     - For each held-out rollout, find the nearest training episode by joint trajectory (DTW or mean L2 over the approach phase). Compute S.
     - Rollouts with S near 1 that end 3-8 mm short at the close would be direct evidence of "re-executing the neighbour's close".
  4. **kNN baseline (VINN/ALT).** Retrieve the nearest training frame by frozen ResNet18 features plus env_state, then replay its 100-action chunk.
     - If kNN gets within about 10 points of 64%, ACT is mostly retrieving.
     - Cost: a laptop script and an evaluation, no GPU training.
- **Statistical guard.** Re-runs flip about 6 of 100 scenes, so about 12 of 200, which gives a net SD of about √12 ≈ 3.5 scenes. The 30k → 35k jump of 46/200 is about 13 SD.
  - So checkpoint-to-checkpoint behaviour changes are real, not sim noise. The recipe produces unstable solutions (Q2, Q3 and the ranking).

### Gaps
- No paper found applies an ALT-style similarity score to **ACT** specifically, or to sim-teacher data.
- The exact VINN vs BC numbers were not extracted (abstract only).
- The DemoGen distance-vs-success curve was not extracted.

---

## Q2. Image augmentation: random crop/shift vs colour jitter only

### Takeaway
Shift and crop augmentation is the most consistently replicated cheap regulariser in pixel BC, with large effects:
- robomimic: removing it costs 35-47% relative [Prior];
- Hansen 2023: from-scratch BC 22 → 74.8 on Adroit Pen with ±12 px shift;
- fine-tuning pretrained encoders *only* beats freezing them when augmentation is on.

**Our runs already apply a ±5% affine shift and ±5° rotation to about half the images** (local fact 1). The question for v9 is therefore not "add shift" but:
- make it consistent with the env_state cue;
- choose its strength and per-camera policy deliberately.

### Cited Findings
- **Hansen et al., "On Pre-Training for Visuo-Motor Control: Revisiting a Learning-from-Scratch Baseline" (ICML 2023) [PR] SIM+REAL**, BC Table 2, LfS without → with random shift ([arXiv 2212.05749](https://arxiv.org/html/2212.05749v2); [PMLR](https://proceedings.mlr.press/v202/hansen23c.html)):

  | Task | No aug | With shift | Notes |
  |---|---|---|---|
  | Adroit Pen | 22.0 | 74.8 | |
  | Adroit Relocate | 16.9 | 51.4 | |
  | DMC Reacher Easy | 261 | 657 | |
  | DMC Walker Stand | 699 | 875.5 | |
  | DMC Cheetah Run | 469.8 | 448.9 | no gain |
  | REAL Pick | 25 | 55 | best pre-trained encoder: 35 |

  - Shift padding: **12 px** for BC.
  - Fine-tuning on Adroit (Table 5):

    | Encoder | Frozen | Fine-tuned, no aug | Fine-tuned + aug |
    |---|---|---|---|
    | R3M | 64.0 | 55.5 | 80.5 |
    | MVP | 44.0 | 18.7 | 31.1 |
    | PVR | 52.9 | 50.5 | 65.0 |

  - "Finetuning without augmentation generally hurt."
- **robomimic and Diffusion Policy crop [Prior, confirmed]:** removing crop costs 35-47% relative in robomimic. DP uses random crop at train time and centre crop at test time.
- **Dasari et al. (CoRL 2023) [PR]:** their fine-tuning stack applies "random crops and random blur" (RandomResizedCrop) and validates it among the deviations from prior work. — [arXiv 2310.09289](https://arxiv.org/pdf/2310.09289)
- **LeRobot default affine [code]:** `RandomAffine(degrees=(-5,5), translate=(0.05,0.05))` is in the default `tfs`, so v7/v8 trained with it (local fact 1).
  - The affine pads with black. DP and robomimic instead crop and resize, so the test-time picture distribution matches better (centre crop).

### Inferences
- The brief's premise "colour jitter only" is likely wrong for v7/v8. Verify this by printing `cfg.dataset.image_transforms.tfs` from a saved `train_config.json` on the Hub before acting on it.
  - If the affine was on, part of the robomimic/Hansen gain is already banked. The expected gain from "adding shift" is smaller than the 35-47% figure.
- **The inconsistency matters for precision:**
  - An image shifted by 16 px with an unshifted `cut_u, cut_v` teaches the network that the cue and the picture can disagree by up to 32 cue-pixels. That is on the order of centimetres at the stalk (local fact 1; scale unverified for the `high` camera).
  - This could *teach* it to discount the cue. That would be consistent with v5's 0.00-0.19 cue-follow share and with the 3-8 mm short closes (hypothesis).
  - Two consistent options:
    - (a) shift the env_state numbers by the same pixel offset for the camera that defines them;
    - (b) drop the numeric cue and rely on the drawn overlay, which shifts with the image.
- **Claw camera:** rotating or shifting the wrist view changes the apparent jaw-to-stalk offset, which is exactly the quantity that must be precise at the close. Many DP and robomimic setups crop all cameras, but none of the sources here ablates wrist-camera shift specifically. An A/B with the claw camera unaugmented is a defensible cheap variant (untested hypothesis).
- **Use for B.L.U.S.H / Cost:**
  - Use DP-style crop-and-resize (about 90% crop, i.e. 288x216 of 320x240) on the two fixed cameras. Use a centre crop at eval. Make the cue consistent. Make claw-camera augmentation a switch.
  - Cost: a small code change in the dataset transform (`tfs` override plus about 20 lines to keep env_state in step) and one training run.

### Gaps
- No paper found ablates **wrist-camera** shift vs fixed-camera shift.
- No paper found studies augmentation when a numeric image-coordinate cue is also an input.
- No paper found compares LeRobot's affine against crop-resize.

---

## Q3. Dropout and weight decay

### Takeaway
- The only controlled dropout evidence found:
  - Dasari CoRL 2023: dropout p = 0.2 on the policy head **improves REAL** generalisation and robustness (adversarial push 10% → 24%) but **hurts SIM**.
  - ACT's default 0.1 is unablated.
- In *our* stack, dropout 0.1 caused a measured train/inference "stretch" of about 4-6%, or 11.0 vs 4.9 mm at the close (local fact 3). Re-enabling it is a risk, not a free regulariser.
- Weight decay 1e-4 under AdamW at lr 3e-5 is effectively zero regularisation. No robot-BC paper found isolates weight decay.

### Cited Findings
- **Dasari et al., "An Unbiased Look at Datasets for Visuo-Motor Pre-Training" (CoRL 2023) [PR] SIM+REAL** ([arXiv 2310.09289](https://arxiv.org/pdf/2310.09289)):
  - "adding dropout [23] to the policy network (w/ p = 0.2) significantly improved the robot's qualitative behavior: the commanded motions became smoother, with improved generalization to new scenarios."
  - Fig. 4: "Dropout frequently harms performance in simulation (blue) but consistently improves real world (orange) success rate."
  - Block Stacking Robust, where a human pushes the cube away right before the grasp: success averaged over models went from 10% to 24% with dropout.
  - Their fine-tuning also used L2 weight decay 0.0001 (Appendix B).
- **ACT / LeRobot defaults [Prior, confirmed]:**
  - dropout 0.1, wd 1e-4 (`configuration_act.py`);
  - the ACT paper used dropout 0.1;
  - no ACT dropout ablation was found, which confirms the prior note's gap.
- **DP [Prior]:** transformer dropout and weight decay "varies greatly across different tasks".
- **Local [code + post-mortem]:** the dropout-on vs inference gap was about half of the close miss on v5 training frames. In rollouts, `--unstretch` gave no clear held-out gain: 21 and 12 vs 19 of 100. With the right start picture on training scenes it went from 20/50 to 24/50 (`sim/scripts/postmortem_v5/README.md`).

### Inferences
- **Arithmetic on weight decay:** AdamW decoupled decay shrinks each weight by lr × wd = 3e-5 × 1e-4 = 3e-9 per step, so about 1.5e-4 relative over 50k steps. That is negligible.
  - To regularise at all, wd would need to be about 1e-2 to 1e-1 (the usual ViT/LLM range). That value is my extrapolation from general deep learning, not from robot-BC evidence.
- **Hypothesis, not sourced here:** the stretch in our post-mortem could come from dropout's variance shift. Inverted dropout keeps the mean of each unit but not its variance through the ReLU MLPs and attention.
  - Lower-risk regularisers that do not change the train/inference graph: augmentation (Q2), weight decay, EMA, and input noise (Q6).
- **Use for B.L.U.S.H / Cost:**
  - Keep dropout 0 as the base. If tested, use 0.1 with the stretch gate (`offline_train_vs_inference.py`) as a pass/fail before any rollouts.
  - Try wd 1e-2 as a single-variable arm.
  - Cost: config only, one run each.
  - Expected effect: small and uncertain. Rank it below augmentation, cue consistency and LR decay.

### Gaps
- No ACT or LeRobot dropout ablation exists.
- No robot-BC weight-decay ablation was found.
- The Dasari numbers per model in Fig. 4 were not extracted (they are in the figure only).

---

## Q4. Vision encoders: frozen vs fine-tuned vs stronger pretrained (R3M, MVP, DINOv2, SigLIP), separate backbone lr, spatial resolution

### Takeaway
Across 2023-2026 the replicated pattern is:
- **pretrained + fine-tuned + augmented** beats frozen, which is about equal to from-scratch with augmentation;
- **larger and better self-supervised encoders (DINOv2) help when fine-tuned at a lower lr than the head** (Lin et al.: encoder 3e-5 vs head 3e-4);
- frozen DINOv2 can collapse entirely on a precise task (0.00);
- SigLIP is weaker than DINOv2 for control in the one study found.

For a precision close, **spatial resolution of the features** matters. A ResNet18 at stride 32 on 320x240 gives a 10x8 token grid per camera.

### Cited Findings
- **Lin et al., Data Scaling Laws (arXiv 2410.18647) [PR] REAL** "Pour Water", Table 2 ([arXiv 2410.18647](https://arxiv.org/html/2410.18647)):

  | Encoder | Score |
  |---|---|
  | From scratch ViT-L/14 | 0.03 |
  | Frozen DINOv2 | 0.00 |
  | LoRA rank 8 | 0.72 |
  | Full fine-tune | 0.90 |
  | DINOv2 ViT-S/14, fine-tuned | 0.66 |
  | DINOv2 ViT-B/14, fine-tuned | 0.81 |
  | DINOv2 ViT-L/14, fine-tuned | 0.90 |

  - Fine-tuned DINOv2 "outperforms both ImageNet pre-trained ResNet" and CLIP ViT (no numbers given).
  - **Encoder lr 3e-5 vs action model 3e-4**, cosine decay, AdamW β = (0.95, 0.999), batch 256, 224x224, bf16.
- **"Compact Robot Policies Need Fine-Grained Visual Representations" (arXiv 2610.08183, Oct 2026) [Pre] SIM+REAL** ([arXiv 2610.08183](https://arxiv.org/html/2610.08183)):
  - LIBERO average: frozen DINOv2 ViT-S/14 77.2% vs fine-tuned 97.0%.
  - Fine-tuned random-init ViT-S 78.1%; ImageNet ResNet-34 74.5%.
  - A learned-query resampler (48 tokens per view) gave 97.0% vs 83.2% with all 256 patch tokens.
  - Simulated peg insertion with 0.1 mm clearance: 84%.
  - Conclusion: "a compact policy works when its representation is pretrained, task-adapted, and compressed".
- **Hansen et al. ICML 2023 [PR]:** "a well-designed LfS method is competitive with frozen pre-trained representations across all tasks". Finetuning pretrained encoders helps only with augmentation (see the Q2 table). — [arXiv 2212.05749](https://arxiv.org/html/2212.05749v2)
- **DSPv2 (arXiv 2509.16063) [Pre] REAL, UNVERIFIED (search snippet):**
  - DINOv2 full fine-tune: 90% in-scene, **60% in a changed scene**;
  - LoRA: 90% / 80%;
  - frozen: 70% / 60%.
  - Full fine-tuning can cost generalisation. — [arXiv 2509.16063](https://arxiv.org/pdf/2509.16063)
- **Patch Policy (arXiv 2607.18236) [Pre], UNVERIFIED snippet:** "SigLIP 2 falls short across the environments". WebSSL or DINOv2 is recommended. — [arXiv 2607.18236](https://arxiv.org/pdf/2607.18236)
- **HIVE-Bench (arXiv 2611.30813) [Pre], UNVERIFIED snippet:** frozen → fine-tuned DINOv2 gains are small on RoboCasa (+2.39) and RoboTwin (+2.22). — [arXiv 2611.30813](https://arxiv.org/pdf/2611.30813)
- **DINOv3-DP (arXiv 2509.17684) [Pre], UNVERIFIED snippet:** fine-tuned DINOv3 matches or exceeds ResNet-18; frozen DINOv3 "remains competitive". — [arXiv 2509.17684](https://arxiv.org/html/2509.17684v1)
- **VLA representation erosion (arXiv 2509.11417) [Pre], UNVERIFIED snippet:** "directly finetuning pretrained VLMs on robot data leads to significant representation degradation". A partially frozen encoder is proposed. — [ar5iv 2509.11417](https://ar5iv.labs.arxiv.org/html/2509.11417)

### Inferences
- Our ResNet18 is fine-tuned, has frozen BN, and trains at the same lr as the head (3e-5). That matches Hansen's "fine-tune + augment" recipe, so the encoder *type* is probably not the first bottleneck.
- **Two encoder levers look more relevant to the 3-8 mm miss than swapping to DINOv2:**
  1. **Resolution.**
     - At stride 32 each feature cell covers 32x32 input px.
     - The 3-5 mm stalk is about 3-5 px in the 640-px *birdseye* at 0.6 m (`truss_target.py` comment), so about 2 px at 320. v7 uses the trio rig (high, low and claw cameras), whose scale I did not check; the claw camera sees the stalk much larger near the close.
     - **No direct evidence** links stride or dilation to grasp precision. The one number extracted from the Compact Policies preprint cuts the other way: 48 resampled tokens scored 97.0 against 83.2 for all 256 patch tokens.
     - `replace_final_stride_with_dilation=true` gives a 20x15 grid, i.e. 4x the tokens per camera: 3 × 300 = 900 image tokens instead of 240.
     - Encoder attention cost grows about 14x, so batch 64 on a T4 likely needs to drop to 16-32. This is unmeasured.
  2. **Backbone lr ratio.**
     - Lin's 10x lower encoder lr protects pretrained features.
     - For us, the equivalent is head 1e-4 / backbone 1e-5. That is a 3.3x higher head lr than now, which robomimic warns can hurt [Prior: 10x higher LR halved success].
     - The safer arm is head 3e-5 / backbone 3e-6 to 1e-5.
- A DINOv2 ViT-S/14 at 224 (256 patches per camera, 22M params) is T4-feasible, but it needs an encoder adapter in ACT. The fine-tuned-ViT-S score in Lin (0.66) was *below* ViT-L, so the cheap ViT does not obviously beat a fine-tuned ResNet18.
- **Use for B.L.U.S.H / Cost:**
  - (a) Dilation: a config flag, one run at reduced batch; medium T4 cost.
  - (b) Backbone lr 1e-5 with head 3e-5: config only.
  - (c) DINOv2-S: about 100-200 lines of code plus a run; low priority.

### Gaps
- No ACT-specific encoder ablation was found.
- No study tests stride/dilation vs grasp precision directly.
- R3M and MVP evidence is from 2022-23 and frozen-encoder settings (Hansen Table 5 only).
- No controlled frozen vs fine-tuned SigLIP comparison was found.

---

## Q5. Observation history (n_obs_steps)

### Takeaway
History is double-edged:
- It enables memory (noticing a dropped truss, stopping repeated failing motions).
- It also invites copycat and causal confusion: the policy copies the previous action instead of reading the scene.

Diffusion Policy found a short history (T_o = 2) best for vision [Prior]. 2025-26 preprints argue that long context is "not as brittle as advertised" when trained well, or fix it with past-token supervision. LeRobot ACT cannot take history without code changes.

### Cited Findings
- **DP [Prior, confirmed]:** vision-based DP prefers T_o > 1 but small; 2 is a good compromise.
- **Wen et al. 2020 copycat; de Haan 2019 causal confusion [Prior, confirmed].**
- **Past-Token Prediction (Torne et al., arXiv 2505.09561) [Pre] SIM+REAL:**
  - Trains DP to predict past actions as well as future ones and uses that as a self-check at inference.
  - Reports about 3x better long-context policies and more than 10x faster training via cached embeddings.
  - Argues longer histories invite spurious correlations.
  - [arXiv 2505.09561](https://arxiv.org/html/2505.09561v1)
- **Agarwal et al., "benchmarking context length" (arXiv 2606.16447, v2 July 2026) [Pre]:**
  - Naive context scaling "not as brittle as advertised" with a UNet + cross-attention backbone.
  - Short-history policies "can get stuck repeatedly executing the same failing motions".
  - No numbers were extracted.
  - [arXiv 2606.16447](https://arxiv.org/abs/2606.16447)
- **BPP (arXiv 2602.15010) [Pre]:** keyframe history selected by a VLM; up to 70% higher real success; frames the problem as coverage over histories. — [arXiv 2602.15010](https://arxiv.org/html/2602.15010)
- **LeRobot ACT [code]:** `n_obs_steps != 1` raises "Multiple observation steps not handled yet" (`configuration_act.py:148`). LeRobot Diffusion supports it.

### Inferences
- With 100-step open-loop chunks, ACT sees the scene only once every 3.3 s, so history inside a chunk would not be used anyway. History matters only if replanning is more frequent.
- History is not a plausible cause of our precise-close miss. It is a plausible part of "dropped truss never re-picked", but that belongs to the recovery researcher.
- **Use for B.L.U.S.H / Cost:** low priority for v9.
  - If a DP arm is trained (Q8), use n_obs_steps 2 there (config only).
  - ACT history: code change of the encoder token layout (moderate). Skip it.

### Gaps
- No ACT history ablation was found.
- The Agarwal and PTP numbers were not extracted.

---

## Q6. Proprioception and privileged-state over-reliance (copycat, causal confusion, shortcuts) and fixes

### Takeaway
Evidence is strong that state inputs let visuomotor policies memorise trajectories:
- 2509.18644 [Prior, confirmed];
- Wen and de Haan [Prior].

A new 2026 preprint models this quantitatively. Policies build a "proprioceptive anchor" (the robot's own state predicts where the target is, because demos steer toward it). In closed loop this anchor feeds back, so the policy follows its own state more than offline analysis predicts.

Our 6-D `environment_state` is a **per-episode constant target cue**. Together with joint state, it is a near-perfect episode index. The fix families are:
- remove the state;
- noise or drop the state;
- relative actions.

Only removal (with relative EEF actions) has measured effects. **State noise or dropout as an anti-memorisation fix is an open question in the literature.**

### Cited Findings
- **"Imitation Policies Learn a Proprioceptive Anchor" (arXiv 2611.17658v2, 25 Nov 2026, single author) [Pre] SIM (robomimic, synthetic Gaussian noise)** ([arXiv 2611.17658](https://arxiv.org/pdf/2611.17658)):
  - "Because demonstrators steer toward the object, the robot's own state carries information about where the object is."
  - The policy weights the object reading by α = V/(V + s²), where s² is the reading noise and V is the anchor's error variance. V is "far smaller than a linear model of the demonstrations implies".
  - Prediction: MAE 0.025 vs 0.37 for classical errors-in-variables.
  - Deployment: "closed-loop sensitivity to a persistent reading offset exceeded α in all 15 policies".
  - "lower α went with lower success, steeply for diffusion".
  - Its limitations list whether noise or dropout on proprioception removes the cost as **untested** (search snippet plus fetched abstract).
- **2509.18644 [Prior, confirmed]:** removing state helped generalisation only with **relative EEF** actions. With absolute joint actions, state-free policies scored 0 on both generalisation splits.
- **Codevilla 2019 [Prior]:** a speed-prediction auxiliary head reduced inertia causal confusion.
- **"Adapt Your Body" (arXiv 2506.23944) [Pre, WITHDRAWN in v2]:** proprio noise scaled by Wasserstein distance. Do not rely on it. — [arXiv 2506.23944](https://web3.arxiv.org/abs/2506.23944v2)
- **Local:** v5 followed 0.00-0.19 of a 30 px cue shift (local fact 2). The policy *ignored* the numeric cue and must have localised the target some other way: images, joint state, or scene look.

### Inferences
- **Two distinct shortcut risks:**
  - (a) **Joint state as a clock or trajectory index.** Mid-episode, the joint configuration identifies how far along the nearest demo the arm is. The policy can continue that demo's actions rather than look at the stalk. This is the anchor effect.
  - (b) **env_state as an episode key.** It is constant for the whole episode. If the policy uses it (v7 is unmeasured), it is a retrieval key. If it ignores it (v5), a 6-D input is wasted and the cue-vs-shift inconsistency (Q2) may be why.
- At the close, both shortcuts predict closing *where the neighbouring demo closed*, i.e. a few mm off for a new truss geometry. That matches the 3-8 mm short closes.
- **Cheapest tests (no training):**
  - eval with Gaussian noise added to `observation.state` (σ ≈ 1-2° per joint) and see whether success collapses;
  - zero or shuffle env_state across episodes;
  - `--cue-shift` numbers only vs overlay only.
  - Large sensitivity to state noise plus low sensitivity to the cue is evidence of anchor-style memorisation.
- **Use for B.L.U.S.H / Cost:**
  - Training-time state noise: about 10 lines in a batch hook, σ around 1° in joint space, applied to the *input only*.
  - env_state: either drop it or make it consistent with augmentation (Q2), and add 10-30% per-sample dropout of the token (zero vector), so the image path has to carry the target.
  - Cost: small code plus one run. Evidence grade for the fix itself: none (open question). The *problem* is graded [PR] / [Pre].

### Gaps
- No paper tests state-noise or state-dropout augmentation as a memorisation fix. The anchor paper names it as open.
- No study of constant per-episode target cues as a shortcut was found.

---

## Q7. Action representation: chunk length, absolute vs delta, actions executed per plan

### Takeaway
The strongest new evidence is Feng et al. (ICML 2026, 13,000+ real rollouts, 500+ models). **Chunk-wise delta actions** (each action in the chunk relative to the state at prediction time) beat absolute actions for ACT-style regression in joint space (71.2 → 79.7) and in EE space (63.4 → 78.4). Chunk-wise delta also beats step-wise delta by about 10 points.
- Absolute actions want **longer** execution horizons; delta actions peak shorter (they trained k = 60, executed 60 for absolute and 30 for delta).
- SmolVLA's LIBERO ablation shows execution length matters a lot: executing 50 of 50 scored 51.8 vs 80-83 for 1-10.

This partly contradicts our own result that fewer executed steps did not help: 75 or 50 per plan gave 61 vs 62 (local fact 5). The likely reconciliation is that our test used **absolute** actions on a model *trained* for 100-step open loop.

**Rank 3 below (delta actions) contradicts the 11-29 advice to "keep absolute joint-position actions"** ([chunking_gripper_evaluation.md Q2](../Harvest%20policy%20failures%20and%20fixes/chunking_gripper_evaluation.md)). That advice rested on ACT's qualitative remark about *step-wise* delta. Feng's evidence is about *chunk-wise* delta.

### Cited Findings
- **Feng et al., "Demystifying Action Space Design for Robotic Manipulation Policies" (ICML 2026, PMLR v306) [PR] REAL+SIM** ([arXiv 2602.23408](https://arxiv.org/html/2602.23408v1); [PMLR](https://proceedings.mlr.press/v306/feng26ab.html)):
  - Table 1 overall, absolute → delta:

    | Space / policy | Absolute | Delta |
    |---|---|---|
    | Joint / DP (flow) | 79.6 ± 2.2 | 88.0 ± 2.3 |
    | EE / DP | 71.9 ± 4.8 | 82.9 ± 1.6 |
    | EE / ACT | 63.4 ± 2.7 | 78.4 ± 1.4 |
    | Joint / ACT | 71.2 ± 2.9 | 79.7 ± 2.5 |

  - "chunk-wise delta consistently and significantly outperforms step-wise delta across all tasks" (about 10% on average).
  - "absolute control benefits from a significantly longer horizon, whereas delta control peaks at a shorter horizon."
  - Joint space is better with ample data and compute; task space is better for cross-embodiment and transfer.
  - Their ACT-style model: FiLM ResNet-18 + 6-layer decoder, MSE loss.
- **MolmoB0T (arXiv 2603.16861) [Pre], UNVERIFIED snippet:** absolute actions "substantially" better than delta on a real Franka; similar in sim. Contradicts Feng for that setup. — [arXiv 2603.16861](https://arxiv.org/pdf/2603.16861)
- **SmolVLA (arXiv 2506.01844) [Pre] SIM, LIBERO ablations** ([arXiv 2506.01844](https://arxiv.org/html/2506.01844v1)):
  - Chunk size: 1 → 50.0; 10 → 84.0; 30 → 78.5; 50 → 80.3; 100 → 74.5.
  - Executed actions before re-observing: 1 → 80.3; 10 → 82.8; 30 → 70.8; 50 → 51.8.
- **ACT chunk-size sweep and temporal ensembling (TE) +3.3% [Prior, confirmed].** Delta *joint* actions were "degraded" per the ACT authors, but that was qualitative and step-wise. Feng's *chunk-wise* delta is a different representation, so this does not contradict it.
- **Cowling 2610.37170 [Pre] REAL SO-101:**
  - ACT 100/100 at 30 Hz = 3.3 s.
  - The chunk-boundary jump in commanded joints falls with data (4.6° at 12 demos).
  - ACT reached 37/40 at 100 demos with this chunking, so a 100/100 open loop is not fatal for a simple pick task.
  - [arXiv 2610.37170](https://arxiv.org/pdf/2610.37170)

### Inferences
- With absolute joint targets, a chunk planned 3.3 s earlier encodes *where the demo's jaw went*, not *where it should go relative to where it is now*.
  - Chunk-wise delta makes every target an offset from the current pose, which removes the absolute "where" from the label.
  - **The evidence is weaker than that sounds:**
    - Feng's +8.5 is *overall success*, not a generalisation split. Feng says task space, not joint space, wins in generalised settings.
    - In 2509.18644, relative **joint** actions scored 0 on both generalisation splits, the same as absolute; only relative **EEF** actions helped.
  - So delta-joint is supported as a success-rate lever, not as a proven anti-memorisation fix (my inference).
- **Use for B.L.U.S.H / Cost:**
  - Retrain with `action_t+i − state_t` labels (normalisation stats recomputed) and execute 30-50 per plan.
  - Code: a dataset transform plus an inverse at inference (about 30-60 lines in our eval/plugin). One run.
  - Strongest peer-reviewed effect size in this note for ACT (+8.5 points in joint space, real).

### Gaps
- Feng's per-task numbers were not extracted.
- No study isolates delta vs absolute on *sim scripted* data.
- MolmoB0T's contrary result was not verified.

---

## Q8. Model capacity, and CVAE (ACT) vs diffusion/flow heads (with ACT-specific settings)

### Takeaway
Capacity on the **action-head side does not help** (Lin: a larger U-Net was slightly worse). Capacity on the **vision side does** (Q4).

On the head type, "Much Ado About Noising" (ICLR 2026) shows the generative-vs-regression gap is not about multimodality. It exists "only on a small subset of tasks requiring high precision" (Tool-Hang, Transport). A two-step regression ("MIP") recovers most of it.
- On a **deterministic-expert** dataset, the closest analogue to our scripted teacher, Table 2 gives flow 0.72 vs regression 0.64.
- The fetched text does not tie that table to the precision tasks.
- Our failure, the precise stalk close, is plausibly in the precision regime, but the expected gain is modest.

Head-to-head ACT vs DP results on real low-cost arms go both ways and depend on the recipe:
- ACT is better at ≥100 demos on SO-101 (Cowling);
- DP is better in some robustness reports (snippets only).

For kl_weight, ACT's own ablation says the CVAE barely matters on scripted data [Prior].

### Cited Findings
- **"Much Ado About Noising: Dispelling the Myths of Generative Robotic Control" (ICLR 2026) [PR] SIM** ([arXiv 2512.01809v3](https://arxiv.org/html/2512.01809v3); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9299ca9ed58731945e934adb5b71728c-Abstract-Conference.html)):
  - Generative control policies "do not owe their success to their ability to capture multi-modality". The advantage "stems from iterative computation" with supervised intermediate steps and suitable stochasticity.
  - "the choice between GCPs and RCPs is largely negligible outside of high-precision regimes"; the gaps are on Tool-Hang and Transport.
  - Table 2, deterministic-expert dataset: Original, Flow 0.78 vs Reg 0.58; Deterministic, Flow 0.72 vs Reg 0.64.
  - Off-manifold L2 under OOD observations: Regression 0.058, MIP 0.043, Flow 0.032.
  - The "action-chunking horizon" influences success more than the choice of objective.
  - LIBERO with fine-tuned π0: ℓ2 regression vs flow is within ±5 points.
  - MIP: two supervised passes (from 0, and from an interpolate at t* = 0.9), deterministic inference with z = 0 and NFE = 2.
- **ALT (ICLR 2026) [PR]:** DP memorises too (Q1). A diffusion head is not a cure for memorisation. — [arXiv 2505.05787](https://arxiv.org/html/2505.05787v1)
- **Lin et al. [PR]:** U-Net small 0.88, base 0.90, large 0.83 ("slightly declines with the largest"). — [arXiv 2410.18647](https://arxiv.org/html/2410.18647)
- **ACT CVAE ablation [Prior, confirmed]:**
  - Removing the CVAE "makes almost no difference" on scripted data; on human data, 35.3% → 2%.
  - **Anec, UNVERIFIED snippet:** the original ACT tuning doc suggests kl_weight "10 or 100" or training without the CVAE encoder, and a chunk of about 1 s of motion ([ACT tuning tips doc](https://docs.google.com/document/d/1FVIZfoALXg_ZkYKaYVh-qOlaXveq5CtvJHXkY25eYhs/export?format=pdf)).
- **ACT decoder depth [code]:** 1 layer is the effective original because of the 7-layer bug (tonyzhaozh/act #25, cited in `configuration_act.py:108-110`).
- **Cowling 2610.37170 [Pre] REAL SO-101, single-author industry lab:**
  - Abstract: "ACT, trained from scratch, rose from 1 success in 40 episodes at 12 demonstrations to 37 in 40 at 100… from 100 demonstrations ACT was ahead" of π0.5.
  - "SmolVLA and Diffusion Policy peaked near 50%".
  - Recipes:
    - ACT: lr 1e-5 constant, 100k × batch 8, 100/100 chunk;
    - DP: 1e-4 cosine, 100k × 64, 48/24;
    - SmolVLA: 1e-4 cosine, 20k × 64, 50/50;
    - π0.5 expert-only: 2.5e-5 → 2.5e-6, 6k × 32.
  - EMA made no measurable difference.
  - [arXiv 2610.37170](https://arxiv.org/pdf/2610.37170)
- **Mixed head-to-head reports, [Pre], UNVERIFIED snippets only:**
  - door-opening: DP more robust to disturbances and visual variability, ACT converges faster ([arXiv 2605.15352](https://arxiv.org/pdf/2605.15352));
  - force-hand removal: ACT 21-28/30 vs DP 6-9/30, horizons differ ([arXiv 2611.15981](https://arxiv.org/pdf/2611.15981));
  - CAGE: both DP and ACT generalise "only to minor environmental variations" ([arXiv 2410.14974](https://arxiv.org/html/2410.14974v2)).
- **Temporal ensembling [Prior, confirmed]:** +3.3% in ACT, which requires `n_action_steps=1`.

### Inferences
- **kl_weight and conflicting labels:**
  - Conflicting labels near the stalk are documented locally: 211 of v7's 300 DAgger rescues back off from the stalk first, and removing them helped (local fact 5).
  - Whether the wobble episodes also conflict is unknown; that is the dataset researcher's question.
  - With z = 0 at inference and L1 loss, ACT returns roughly a per-dimension median of conflicting modes. At the close, that can mean a jaw "beside" the stalk (hypothesis).
  - A flow/diffusion head, or MIP, may handle such labels better. Much Ado's deterministic-data gap (0.64 → 0.72) is the closest evidence.
  - The cleaner fix is removing the conflicting labels, which v8 already did.
  - Raising kl_weight to 100 only pushes the CVAE toward unused. It does not add precision.
- **Use for B.L.U.S.H / Cost:**
  - (a) A LeRobot `diffusion` arm on the same data: DP-style crop, n_obs_steps 2, horizon 32-48, execute 8-16, cosine lr 1e-4, EMA. Cost: one full training; DP trains slower per step (1 T4 session per 10-20k steps, unmeasured).
  - (b) MIP on top of ACT, i.e. a second refinement pass of the decoder: research code; skip for v9.
  - (c) kl_weight: leave at 10. Low expected value.

### Gaps
- No controlled ACT vs DP comparison under perturbation was found with matched budgets.
- Much Ado's per-task regression numbers are only in its Fig. 2 (not extracted).
- No kl_weight ablation beyond the ACT paper and the anecdotal tuning doc was found.
- A search for LeRobot GitHub issues on ACT dropout, kl_weight, ensembling or backbone lr returned only model-card configs and docs. No issue thread with evidence was found.

---

## Q9. VLA backbones (π0 / π0.5, SmolVLA, GR00T) and co-training

### Takeaway
On low-cost SO-100/101 arms, VLAs win when data is **scarce**:
- π0.5 16/40 vs ACT 1/40 at 12 demos;
- SmolVLA ID/OOD 90/50 vs ACT 70/40 at 50 demos.

ACT catches up or leads at **≥100 demos per task** (Cowling). A 2026 SO-101 benchmark with 100 demos still had π0.5 at 56% vs ACT 34%, with SmolVLA at 32.5%. With our 2,000 sim episodes, the data-scarcity advantage is mostly gone. The remaining argument is pretrained visual-semantic features.

π0 / π0.5 LoRA fine-tuning needs more than 22.5 GB, so it **does not fit a T4 (16 GB)**. SmolVLA (450M) is the only VLA plausibly trainable on our hardware.

### Cited Findings
- **SmolVLA (arXiv 2506.01844, Hugging Face) [Pre] REAL** ([arXiv 2506.01844](https://arxiv.org/html/2506.01844v1)):
  - SO-100 average: ACT (single-task) 48.3, π0 61.7, SmolVLA 78.3.
  - SO-101 Pick-Place-Lego, ID / OOD: ACT 70 / 40, SmolVLA 90 / 50.
  - Data: 50 demos per dataset.
  - Ablation: single-task without pretraining 40, multi-task without pretraining 51.7, multi-task with pretraining 78.3. Both co-training and pretraining matter.
  - Fine-tune: 200k steps real, 100k sim, batch 64. About 450M params, of which about 100M is the action expert. Chunk 50.
- **SO-101 benchmark (arXiv 2606.08881, June 2026) [Pre] REAL, 100 teleop demos per task, 20 episodes each:**

  | Policy | Pen Transfer | Color Sorting | Object Packing | Pen Placement | Average |
  |---|---|---|---|---|---|
  | ACT | 75 | 0 | 10 | 50 | 33.75 |
  | SmolVLA | 70 | 5 | 10 | 45 | 32.5 |
  | Wall-X | 95 | 0 | 30 | 80 | 51.25 |
  | π0.5 | 95 | 10 | 55 | 65 | 56.25 |

  - No hyperparameters were reported. — [arXiv 2606.08881](https://arxiv.org/html/2606.08881)
- **Cowling 2610.37170 [Pre] REAL SO-101:**
  - π0.5 expert-only is best at 12 and 25 demos (16/40, 28/40), then "stayed near 70%"; ACT is ahead from 100 demos.
  - π0.5 LoRA recipe: 4/110 vs expert-only 130/200 ("the fine-tuning recipe mattered more than the amount of data"). A 10x LoRA lr took one cell from 0/10 to 5/10.
  - SmolVLA "never started moving in 47% of episodes".
  - [arXiv 2610.37170](https://arxiv.org/pdf/2610.37170)
- **openpi README [Anec/official docs]:**

  | Use | GPU memory |
  |---|---|
  | Inference | > 8 GB |
  | LoRA fine-tuning | > 22.5 GB |
  | Full fine-tuning | > 70 GB |

  - PyTorch port: no LoRA and no mixed precision yet.
  - [openpi](https://github.com/Physical-Intelligence/openpi)
- **Lin et al. [PR]:** diversity beats demo count, and fine-tuned large encoders matter (Q4). That is the generalisation argument for pretrained VLA vision.

### Inferences
- Our failure is millimetre precision at a cut, not semantic recognition. VLA evidence is about task breadth and low data. No source here shows VLAs being more *precise* than ACT at ≥100 demos.
- SmolVLA's 47% failure-to-start and its frozen-VLM recipe suggest a debugging tax.
- **Use for B.L.U.S.H / Cost:**
  - SmolVLA fine-tune on Kaggle or Colab T4: fp16 only, since the T4 has no bf16. Memory is unverified.
  - It is a parallel exploration, not the v9 mainline.
  - π0.5 needs a ≥24 GB GPU: TU/e HPC L4 has 24 GB, borderline; A100 needs approval.
  - GR00T was not researched (gap).

### Gaps
- GR00T N1.x fine-tuning requirements and SO-101 results were not researched.
- SmolVLA fp16 / T4 memory was not verified.
- No sim+real co-training evidence was gathered (the dataset researcher's scope).

---

## Q10. Which of these plausibly explain our pattern (sensitive precise close, rare adaptation to new states, big checkpoint swings)?

### Takeaway
The pattern best fits **retrieval-style memorisation with a coarse spatial readout**, run open loop:
- the policy closes where the nearest demo's absolute joint chunk closed;
- that chunk was computed from a 10x8-cell feature map up to 3.3 s earlier;
- a regression head averages the conflicting corrections near the stalk.

The large checkpoint swings are consistent with an un-decayed lr (3e-5 constant) moving among many near-equal-loss solutions that differ at the one precision-critical moment. Each candidate below has a no-training test.

### Cited Findings
- Retrieval behaviour of small-data visuomotor policies, with local interpolation only — [ALT ICLR 2026](https://arxiv.org/html/2505.05787v1).
- The state anchor amplifies in closed loop — [arXiv 2611.17658](https://arxiv.org/pdf/2611.17658).
- State memorisation and absolute actions — [arXiv 2509.18644](https://arxiv.org/html/2509.18644v2) [Prior].
- The regression-vs-generative gap is concentrated in high-precision tasks — [Much Ado ICLR 2026](https://arxiv.org/html/2512.01809v3).
- Absolute vs chunk-wise delta (+8.5 for joint ACT) — [Feng ICML 2026](https://arxiv.org/html/2602.23408v1).
- Executing 50 of 50 steps → 51.8 vs about 81 for 1-10 — [SmolVLA](https://arxiv.org/html/2506.01844v1).
- The v5 cue-follow share was 0.00-0.19, and the dropout stretch was 11.0 vs 4.9 mm (local post-mortem README).

### Inferences
Candidate causes, ranked by fit, each with its cheapest discriminating test:

1. **Trajectory retrieval keyed on joint state and scene look; the cue is ignored.**
   - Predicts: high success on training scenes, short or beside closes on new truss geometry, low cue-follow share, high ALT similarity S.
   - Test (eval only): train vs held-out at 35k; `--cue-shift`; state-noise eval; S on rollouts.
2. **Coarse features (stride 32, 320x240) plus absolute targets.**
   - Predicts: closes within one feature cell of the stalk (several mm) even when the approach is right. Errors would be similar across checkpoints in *size* but not in *sign*.
   - Test: plot the signed jaw-stalk offset at close per scene across 30k/35k/40k. With a constant bias, suspect the stretch or anchor; with a scatter of about 3-8 mm, suspect resolution or retrieval.
3. **Conflicting labels near the stalk, averaged by L1/CVAE with z = 0.** Already partly **confirmed** locally: the back-off rescues hurt (local fact 5), and v8 dropped them.
   - Any remaining conflict from the wobble episodes is untested.
   - Test (offline): for held-out frames near the close, compare the predicted chunk with the teacher's and with the nearest wobble episode's.
4. **The open-loop horizon at the close** [Prior: 3.3 s chunk].
   - Locally, 50 or 75 per plan did not change the total; misses only shifted from "lost at cut" to "closed beside" (local fact 5).
   - Feng suggests re-testing the horizon *after* switching to delta actions.
5. **Checkpoint swings (82 → 128 → 76) from constant lr and no EMA.** The swing is about 13 SD of sim-rerun noise (Q1).
   - The cool-down (decay to 0 plus EMA from v7 20k) has **already been tried: 116 vs 122, no gain** (local fact 5).
   - So LR decay alone does not fix it post hoc. A from-scratch decayed schedule is the training-length researcher's question.
6. **Dropout stretch:** not active (dropout 0). Not a cause for v7.
7. **Dropped truss never re-picked:** no history, no recovery data. This is recovery and dataset scope; pointer only.

### Gaps
- Whether v7 uses env_state at all is unmeasured; the v5 gate has not been re-run on v7.
- The signed offset distribution at the close per checkpoint is not in the brief.

---

## Q11. Ranked recipe changes for v9 (model and training-recipe side only)

### Takeaway
1. Run the eval-only diagnostics first: they decide between retrieval and resolution as the cause.
2. Change the recipe where the evidence is strongest and the cost lowest:
   - fix the augmentation/cue inconsistency (the affine shift is confirmed on in v7) and switch to crop-style shift;
   - chunk-wise **delta** joint actions with a shorter execution horizon;
   - state-input noise and env_state dropout;
   - a lower backbone lr.
3. Demote LR decay: the post-hoc cool-down already failed locally.
4. Treat dilation as speculative.
5. Run a Diffusion Policy arm in parallel as a modest-odds test.
6. Leave dropout at 0 unless it passes the stretch gate.
7. Treat VLAs as exploration only.

### Cited Findings
Each item's evidence is cited in Q1-Q9 above; grades are repeated here.

| Rank | Change | Evidence (grade) | Cost | Expected effect |
|---|---|---|---|---|
| 0 | **Diagnostics, no training:** train-vs-held-out at 35k; `--cue-shift` numbers / overlay; eval with state noise (σ ≈ 1-2°/joint); env_state zeroed or shuffled; ALT similarity S; signed close offset across checkpoints | ALT [PR], 2509.18644 [Pre], anchor [Pre], de Haan [PR] | laptop eval hours only. Not done on v7 as far as I found: the v5 post-mortem has cue-shift and train-scene runs, but the v7 report has neither | decides between causes 1 and 2 in Q10 |
| 1 | **Make augmentation consistent:** confirm the affine is on (`train_config.json`); replace it with crop-resize about 90% on fixed cams plus centre crop at eval; shift env_state with the image or drop the numbers; claw-cam augmentation as an A/B switch | robomimic [PR-rep], Hansen [PR], DP [PR], Dasari [PR] | about 20-40 lines plus 1 run | moderate; removes a cue-image conflict of up to 16 px |
| 2 | **Chunk-wise delta joint actions** (a_t+i − s_t), re-normalised, executed 30-50 per plan (contradicts the 11-29 "keep absolute" advice) | Feng ICML 2026 [PR], ACT joint 71.2 → 79.7 REAL overall success; 2509.18644 says relative *joint* does not fix generalisation [Pre]; contra MolmoB0T [Pre, unverified] | about 30-60 lines (dataset transform plus inverse at eval) plus 1 run | largest peer-reviewed ACT success effect found; anti-memorisation effect unproven |
| 3 | **From-scratch LR decay (+EMA)** instead of constant 3e-5. The post-hoc cool-down is **already done: no gain** (116 vs 122) | robomimic LR sensitivity [PR], Lin cosine [PR], DP default [PR]; Cowling EMA no gain [Pre]; local cool-down null | config; owned by the training-length researcher | uncertain; demoted after the local null |
| 4 | **Input noise on `observation.state`** (σ ≈ 1° joint, inputs only) **plus env_state token dropout 10-30%** | the problem is [PR]/[Pre]; the fix is untested in the literature (anchor paper names it open) | about 10-20 lines; combine with rank 1 | unknown; cheap; check with the rank-0 state-noise eval |
| 5 | **Backbone lr 1e-5 with head 3e-5**; optionally `replace_final_stride_with_dilation=true` | lr ratio: Lin [PR]. Dilation: **no direct evidence** (Compact Policies' token result cuts the other way) | config; dilation needs batch about 16-32 on T4 | small or unknown; dilation is speculative and carries T4 memory risk |
| 6 | **Weight decay 1e-2** as a single-variable arm | none robot-specific (general DL); current wd is effectively 0 | config | small; low priority |
| 7 | **Diffusion Policy arm** (LeRobot `diffusion`: crop, n_obs_steps 2, horizon 32-48, execute 8-16, cosine 1e-4, EMA) on the same v7/v8 data | Much Ado: gap only in precision tasks; deterministic data 0.64 → 0.72 [PR]; ALT says DP memorises too [PR]; Cowling DP failure-to-start [Pre] | 1 full training on T4 (slower) | modest; tests "regression head too blunt at the close" |
| 8 | **Dropout 0.1** only behind the stretch gate | Dasari: real gains, **sim losses** [PR]; local 11.0 vs 4.9 mm stretch | config plus offline gate | likely ≤0 in sim |
| 9 | **SmolVLA fine-tune** as exploration; π0.5 needs ≥24 GB | SmolVLA [Pre], 2606.08881 [Pre], Cowling [Pre] | T4 memory unverified; π0.5 not on T4 | uncertain at 2k demos; low priority |
| 10 | ACT history (n_obs_steps > 1), kl_weight changes, a bigger decoder | DP T_o = 2 [PR]; ACT CVAE irrelevant on scripted data [PR]; Lin larger head worse [PR] | code / config | low |

### Inferences
- Change one thing per run, or use a 2-arm comparison with a baseline seed repeat [Prior: seed spread is the noise floor].
- Score every arm on the same 200 held-out scenes **plus** 200 training scenes. The train-minus-held-out gap is the memorisation metric to track across v9 arms (Q1).
- Ranks 1 and 4 can share one run, because both touch the input pipeline. Rank 2 (delta actions) needs its own run.
- The v8 data change (back-off rescues dropped) is the baseline these arms should be compared against.

### Gaps
- No source gives the size of the combined effect of these changes in a sim-scripted-teacher ACT setting.
- T4 memory for the dilated backbone and for SmolVLA is unmeasured.
