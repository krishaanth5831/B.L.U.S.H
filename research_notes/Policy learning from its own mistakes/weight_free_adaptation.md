# Weight-free ways for a robot policy to avoid repeating its mistakes (failure detection, memory/retrieval, in-context adaptation, test-time steering)

Scope note: the notes cover methods that change behaviour at deployment without updating the base policy's weights. Several papers that look weight-free turn out to update weights. These are flagged as **NOT weight-free**: FAR's FCPA, STRAP, ExpReS-VLA, YAY Robot's 15→45 result and RaC. Dates are arXiv first-submission dates. "Preprint" means no peer-reviewed venue was found. Numbers marked *(search summary, unverified)* came from search-result summaries, not the paper text I read myself.

Relevance anchor: B.L.U.S.H runs ACT with 100-step chunks and was trained by behaviour cloning on scripted demos. Its failures cluster at the gripper close: it closes a few mm off the stalk and decides to close about 1.5 s early.

---

## 1. Failure / mistake detection for manipulation policies: how well, how early?

### Takeaway
Detectors that need no failure data have matured. They learn from successful rollouts only and set the alarm threshold with conformal prediction. The best reach roughly 75–78% accuracy with about 91% of failures caught, but at only about 65% true-negative rate. Detection time is reported as a fraction of the episode, not as seconds of warning before the failure. Almost all were built for stochastic generative policies (diffusion, flow matching, VLAs), not for deterministic ACT.

### Cited Findings
**FIPER (NeurIPS 2025; arXiv Oct 2025, TUM)**
- Needs no failure data. It combines two signals:
  - an out-of-distribution score on observations, from random network distillation in the policy's embedding space (RND-OE);
  - an "action-chunk entropy" score (ACE) on generated action chunks.
- Both are calibrated on successful rollouts with conformal prediction. The alarm fires only when both cross threshold over a short window. — [arXiv 2510.09459](https://arxiv.org/abs/2510.09459v2); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119369)
- Averages over 5 tasks (FIPER): accuracy 0.78, time-weighted accuracy (TWA) 0.65 ± 0.01, detection time (DT) 0.30 ± 0.02. DT is normalised by maximum episode length; no times in seconds are given. — [arXiv HTML](https://arxiv.org/html/2510.09459v2)
- FIPER detection rates: TPR 0.91 ± 0.00 and TNR 0.65 ± 0.01 in Table 2. The text says "overall TPR of 0.92" / "91% of all failures"; the paper does not explain the mismatch. — [arXiv HTML](https://arxiv.org/html/2510.09459v2)
- Average baselines (Accuracy / DT / TWA):

  | Detector | Accuracy | DT | TWA |
  |---|---|---|---|
  | STAC | 0.68 | 0.42 | 0.57 |
  | logpZO | 0.69 | 0.35 | 0.60 |
  | RND-A | 0.62 | 0.34 | 0.56 |
  | PCA-kmeans | 0.61 | (0.09), unreliable | 0.57 |
  | ACE alone | 0.74 | 0.25 | 0.63 |
  | RND-OE alone | 0.67 | 0.18 | 0.59 |

  — [arXiv HTML](https://arxiv.org/html/2510.09459v2)
- FIPER accuracy per task: Sorting 0.66, Stacking 0.73, PushT 0.71, Pretzel 0.85, PushChair 0.96. — [arXiv HTML](https://arxiv.org/html/2510.09459v2)
- **FIPER was tested on an ACT-style transformer backbone trained with flow matching** (Sorting, Stacking), plus diffusion policies (PushT, Pretzel, PushChair). Every setup used a ResNet-18 image encoder. — [arXiv HTML](https://arxiv.org/html/2510.09459v2)
- Calibration needed 50 successful rollouts per simulated environment and 10 per real task. — [arXiv HTML](https://arxiv.org/html/2510.09459v2)
- Overhead is described only as "little runtime computation"; no number is given.
- The authors' limitations:
  - it needs successful rollouts and a separately trained RND-OE model;
  - it was tested only on single-task, vision-based imitation-learning policies.

  — [arXiv abs](https://arxiv.org/abs/2510.09459v2)

**FAIL-Detect (RSS 2025; arXiv Mar 2025, Toyota Research Institute)**
- Treats failure detection as sequential out-of-distribution detection, trained on successful data only, with conformal-prediction thresholds. — [arXiv 2503.08558](https://arxiv.org/abs/2503.08558v3); [RSS 2025](https://roboticsproceedings.org/rss21/p073.html)
- Tested on diffusion policy and flow-matching policies. Deterministic policies like ACT were not tested. — [arXiv HTML](https://arxiv.org/html/2503.08558v1)
- Its flow-based density score (logpZO) and RND were the strongest detectors:
  - in simulation, logpZO was best in 10 of 16 cases and RND in 4 of 16;
  - the learned detectors were fastest in all 8 timing cases.

  — [arXiv HTML](https://arxiv.org/html/2503.08558v1)
- The average best accuracy was about 75% in simulation and about 74% on hardware. Hardware used 50 rollouts per setting; simulation used 2,000. — [arXiv HTML](https://arxiv.org/html/2503.08558v1)
- Latency on an A6000:
  - logpZO: 0.04 s per step (Square), 0.033 s (Transport);
  - STAC: 1.45 s per step (256 action samples), a 36–44× slowdown, so STAC was dropped from the hardware tests as too slow for real time.

  — [arXiv HTML](https://arxiv.org/html/2503.08558v1)
- STAC was the slowest detector, often alarming only after the average successful trajectory had already ended. — [arXiv HTML](https://arxiv.org/html/2503.08558v1)
- Detection time is measured from rollout start, not from failure onset. — [arXiv HTML](https://arxiv.org/html/2503.08558v1)

**SAFE (NeurIPS 2025; arXiv Jun 2025)**
- A failure probe on VLA internal features that outputs one failure-likelihood scalar. It is trained on both successful and failed rollouts, uses a functional conformal-prediction threshold, and was tested on OpenVLA, π0 and π0-FAST. — [arXiv 2506.09937](https://arxiv.org/abs/2506.09937v1); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/392d0d05e2f514063e6ce6f8b370834c-Abstract-Conference.html)
- Claimed finding: VLA feature spaces hold success/failure knowledge that generalises across tasks. Numbers were not retrieved.

**Sentinel / STAC (CoRL 2024, PMLR 270; arXiv Oct 2024, Stanford/NVIDIA)**
- Two detectors run in parallel:
  - STAC (statistical temporal action consistency) catches "erratic" failures by measuring how much the action distribution drifts between consecutive chunk predictions;
  - a VLM (GPT-4o) checks for task progress.
- It needs only successful rollouts plus a task description. — [arXiv 2410.04640](https://arxiv.org/abs/2410.04640); [PMLR v270](https://proceedings.mlr.press/v270/agia25a.html); [project](https://sites.google.com/stanford.edu/sentinel)
- Reported numbers *(search summary, unverified)*:
  - STAC above 90% balanced accuracy on PushT;
  - on a real task, STAC caught 80% of failures with 1 false alarm, and adding the VLM reached 100%;
  - Sentinel catches 18% more failures than either detector alone (another summary says "over 97%");
  - **STAC catches under 50% of failures when the failing behaviour is temporally consistent.**

  — [arXiv 2410.04640](https://arxiv.org/abs/2410.04640)

**AHA (ICLR 2025; arXiv Sep/Oct 2024)**
- A VLM fine-tuned to detect and explain manipulation failures in free-form language. Its training data comes from FailGen, which procedurally generates failures: over 49K image-query pairs across 79 simulated tasks. — [arXiv 2410.00371](https://arxiv.org/abs/2410.00371v1); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/70a06501001e1820fd1eb9ee821302d2-Abstract-Conference.html)
- Reported numbers *(search summary, unverified)*:
  - 10.3% better than GPT-4o in-context learning;
  - 35.3% better than the average of six compared models;
  - +21.4% average task success when plugged into three downstream frameworks, compared with GPT-4 models.

  — [arXiv 2410.00371](https://arxiv.org/abs/2410.00371v1)
- A later critique (I-FailSense) argues AHA is not optimised for high-accuracy binary failure classification. — [arXiv 2509.16072](https://arxiv.org/pdf/2509.16072)

### Inferences
- **The cleanest fit for B.L.U.S.H is the failure-data-free, conformally calibrated family (FIPER, FAIL-Detect).** B.L.U.S.H already has thousands of simulated successful rollouts, and FIPER has been run on an ACT-like transformer backbone. FIPER's action-entropy half still needs multiple samples per observation.
- **ACT as trained here is deterministic (z = 0, see §5).** So only the observation-side scores port directly:
  - RND on the policy's embeddings;
  - logpZO-style density on the features.

  STAC and ACE need a sampling source first (see §5).
- **The B.L.U.S.H failure is "confident and consistent": a smooth close a few mm off.** Sentinel found that STAC catches under 50% of exactly that kind of failure. Out-of-distribution or uncertainty scores may also stay low, because the state looks like a normal pre-close state. A task-specific learned close-success classifier is more likely to fire. It would be trained on the B.L.U.S.H simulation's own successful and failed closes (labels are free in MuJoCo) and fed the wrist image plus jaw–stalk geometry. That is inference, not a tested result.
- **None of these papers measure lead time in seconds before failure onset.** So whether a detector can fire inside the about 1.5 s window before the premature close is untested.

### Gaps
- REFLECT (CoRL 2023), RT-H, OLAF and plain learned success classifiers were not retrieved, so no numbers are given for them.
- SAFE's accuracy and detection-time numbers were not retrieved.
- FIPER's per-step runtime cost is not quantified.
- No detector paper evaluates deterministic ACT as trained (z = 0).
- Late-2026 titles seen only in search listings, not read:
  - LIBERO-RECOVER ([arXiv 2609.05178](https://arxiv.org/pdf/2609.05178));
  - ProTracer ([arXiv 2609.21369](https://arxiv.org/pdf/2609.21369)), proprioception-guided failure diagnosis that keeps a calibrated "lesson" memory;
  - "Failure Identification in IL via Statistical and Semantic Filtering" ([arXiv 2604.13788](https://arxiv.org/pdf/2604.13788)).

---

## 2. Test-time steering and verification (sample many, pick with a verifier/critic; consistency decoding; temporal ensembling)

### Takeaway
Sample-and-select methods give measurable gains with frozen policies. Reported figures include about +32% relative (BID), +8–9 points in-distribution and +25 out-of-distribution (RoboMonkey), about 82% average improvement for Octo on real tasks (V-GPS), more than 30% (FOREWARN) and about 35% (VERITAS, preprint). They all need (a) a policy that produces diverse candidates and (b) a scorer that can tell good from bad. For a deterministic small policy, the scorer must be built or trained separately, and ACT's own temporal ensembling is the only steering tested on ACT itself (+3.3%).

### Cited Findings
**VERITAS (preprint, arXiv Jun 2026)**
- A gradient-free visual verifier steers a frozen generalist policy:
  - a VLM call finds the target object and a detector localises it;
  - a second VLM call proposes pixel waypoints forming a "visual trace";
  - candidate action chunks are scored by how well they follow the trace.
- Successful steered rollouts are later used for fine-tuning; that stage does update weights. — [arXiv 2606.18247](https://arxiv.org/abs/2606.18247); [project](https://veritas-improvement.github.io)
- Reported "35% average" real-world improvement over the base policy without fine-tuning, on 4 real tasks. The project page does not say whether this is absolute or relative. Candidate count and latency are not reported. — [project](https://veritas-improvement.github.io)

**RoboMonkey (CoRL 2025, PMLR 305; arXiv Jun 2025, Stanford/Berkeley/NVIDIA)**
- At each step it samples a few VLA actions, builds a proposal distribution by Gaussian perturbation and majority voting, then picks with a trained 7B VLM action verifier. The verifier is trained on synthetic action-preference data.
- Reported numbers *(search summary, unverified)*:
  - +25% absolute on out-of-distribution tasks;
  - +8% on in-distribution tasks (v2 HTML says 9% on SIMPLER);
  - 16 candidates in about 650 ms (about 1.5 Hz);
  - action error falls with sample count following an "exponentiated power law".

  — [arXiv 2506.17811](https://arxiv.org/html/2506.17811v2); [PMLR](https://proceedings.mlr.press/v305/kwok25a.html); [project](https://scalingintelligence.stanford.edu/pubs/robomonkey)
- A competing paper notes that RoboMonkey only perturbs single-step actions and does not compare distinct strategies. — [arXiv 2606.18247](https://arxiv.org/abs/2606.18247)

**FOREWARN (RSS 2025; arXiv Feb 2025)**
- A latent world model predicts the outcome of each candidate action plan from a generative imitation-learning policy. A VLM aligned to those latents then "narrates" and scores the predicted outcomes. — [arXiv 2502.01828](https://arxiv.org/abs/2502.01828); [RSS 2025](https://roboticsproceedings.org/rss21/p076.html)
- Reported gains *(search summary, unverified; versions differ)*: more than 30% over the base generative imitation-learning policy (v1); about 40% over VLM methods that do not decouple prediction from verification (v3).
- Main failure source per the authors: imprecise world-model "imagination". Inference overhead is a noted bottleneck. — [arXiv HTML v3](https://arxiv.org/html/2502.01828v3)

**Bidirectional Decoding, BID (ICLR 2025; arXiv Aug 2024, Stanford)**
- For action-chunking policies. It samples N candidate chunks per step and picks the one that scores best on two terms:
  - backward coherence: weighted L2 distance to the overlapping steps of the previous chunk;
  - forward contrast: close to samples from a strong policy, far from samples from a weak checkpoint. — [arXiv HTML v4](https://arxiv.org/html/2408.17355v4)
- Setup: N=16 and K=3 for Diffusion Policy; N = 8/16/32 for VQ-BeT. Performance kept improving up to N=16. — [arXiv HTML v4](https://arxiv.org/html/2408.17355v4)
- Gains with Diffusion Policy on 7 simulated tasks: about 32% relative over vanilla, and 46% relative when combined with EMA. — [arXiv HTML v4](https://arxiv.org/html/2408.17355v4)
- VQ-BeT on Push-T, closed-loop success:

  | Method | Success |
  |---|---|
  | Vanilla | 38.9% |
  | EMA | 35.6% |
  | BID | 43.8% |

  — [arXiv HTML v4](https://arxiv.org/html/2408.17355v4)
- Real dynamic picking: about 2× the success of all baselines. — [project](https://bid-robot.github.io)
- Latency (VQ-BeT, A5000): 13.2 ms per decision vanilla, against 25.2 ms (N=8), 25.9 ms (N=16) and 26.8 ms (N=32) with BID. — [arXiv HTML v4](https://arxiv.org/html/2408.17355v4)
- **Requirements:** it needs sample diversity (VQ-BeT temperature was set to 0.5) and a weaker reference checkpoint. Removing either the positive or the negative set "significantly" drops performance. ACT was not tested. — [arXiv HTML v4](https://arxiv.org/html/2408.17355v4)

**V-GPS (CoRL 2024, PMLR 270; arXiv Oct 2024, Berkeley)**
- Re-ranks sampled actions from a frozen generalist policy with a value function learned by offline RL. It needs no access to the policy's weights.
- A single value function trained on Bridge V2 plus Fractal improved Octo-small, Octo-base, Octo-small-1.5, RT1-X and OpenVLA in SIMPLER.
- Reported "82.8%" average improvement for Octo on real tasks *(search summary; the abstract says "+82%"; whether this is relative was not verified)*.

— [arXiv 2410.13816](https://arxiv.org/html/2410.13816); [PMLR](https://proceedings.mlr.press/v270/nakamoto25a.html); [project](https://nakamotoo.github.io/V-GPS)

**ITPS: Inference-Time Policy Steering through human interaction (arXiv Nov 2024, revised Mar 2025)**
- Steers a frozen diffusion policy toward user input (points, sketches) by conditional sampling. "Stochastic sampling", an MCMC-style four-line change to guided diffusion, gave the best trade-off between alignment and distribution shift.
- Needs a human in the loop and a diffusion policy. Numbers were not retrieved. — [arXiv 2411.16627](https://arxiv.org/abs/2411.16627)

**ACT itself (RSS 2023)**
- At test time "we set z to be the mean of the prior distribution i.e. zero to deterministically decode", so one observation always gives one chunk. — [arXiv HTML 2304.13705](https://arxiv.org/html/2304.13705)
- Temporal ensembling (querying every step and averaging overlapping chunks) improved ACT by 3.3%. BC-ConvMLP gained about 4%, and VINN got worse. — [arXiv HTML 2304.13705](https://arxiv.org/html/2304.13705)
- Chunk-size ablation, averaged over 4 settings: 1% success at k=1 and 44% at k=100, with a slight dip at k=200 and k=400 attributed to lower reactivity. — [arXiv HTML 2304.13705](https://arxiv.org/html/2304.13705)

### Inferences
- **For B.L.U.S.H, the cheapest steering lever already in the stack is execution horizon.** With 100-step chunks executed open-loop, a close decided about 1.5 s early is "locked in". Querying more often, with temporal ensembling or a shorter executed horizon, lets new images override the early decision. BID's motivation is exactly that long chunks lose reactivity. This needs no training, but it was not measured on B.L.U.S.H.
- **Sample-and-select needs a candidate source that deterministic ACT lacks.** Options, none tested on ACT in the sources read:
  - sampling z ~ N(0, I) from the CVAE prior; ACT's latent may be weakly used, so diversity may be small;
  - Gaussian perturbation of chunks, as in RoboMonkey;
  - an ensemble of saved checkpoints; B.L.U.S.H keeps several saves, which also gives BID a "weak" checkpoint for free.
- **A narrow scorer is probably enough here; a general VLM verifier is unlikely to be needed.** The failure is a geometric mm-scale misalignment at the close, which a VLM verifier like VERITAS's visual traces or RoboMonkey's 7B model is unlikely to resolve. One option is a small value or success head trained on simulated close outcomes (V-GPS-style re-ranking). Another is a hand-written gate, "don't close unless the stalk is between the jaws", using simulator ground truth in sim and a wrist-camera check on the real arm.
- **Latency budget:** BID roughly doubles per-decision time (about 13 → 26 ms). RoboMonkey's 7B verifier runs at about 1.5 Hz. A small scorer on a laptop GPU would sit near the BID end. That is an estimate, not a measurement.

### Gaps
- No paper found evaluates sample-and-verify on ACT trained by behaviour cloning, or on a sub-1B non-language policy with a learned critic, apart from BID's VQ-BeT/DP and V-GPS's Octo-small.
- Exact per-task numbers are missing for FOREWARN, V-GPS, RoboMonkey and VERITAS, as are VERITAS's sample count and latency.
- Whether sampling ACT's CVAE latent gives useful diversity: no source found.
- Not retrieved: DSRL (steering a frozen diffusion policy via its latent noise) and Hume or other value-guided "System-2" VLAs.

---

## 3. In-context / retrieval adaptation and episodic memory of failures

### Takeaway
True weight-free in-context adaptation (ICRT, RICL) needs a policy architecture built or fine-tuned to read demonstrations in its context, which ACT is not. A 2026 study found no retrieval method consistently better, with random retrieval "non-trivial". Most "memory of past failures" papers, on close reading, either update weights (FAR's FCPA, ExpReS-VLA, STRAP) or work at the language/planner level (ProTracer lessons, YAY Robot). So "remember the mistake and avoid it without training" has thin, mostly preprint evidence for low-level control.

### Cited Findings
**FAR: Failure-Aware Retry (CoRL 2026 per arXiv comment; arXiv Jul 2026, revised Oct 2026, CMU)**
- Despite the framing, there is **no separate cross-episode failure memory**. After a failed attempt:
  - each action chunk in that same episode is scored by value change, ΔV = V(s_{t+H}) − V(s_t);
  - chunks at or below the ρ-th percentile become negatives;
  - policy samples near each negative, ranked by a critic, become positives.

  — [arXiv HTML 2607.01111](https://arxiv.org/html/2607.01111)
- **FCPA (Failure-Contrastive Preference Adaptation) updates the weights at test time:** 10 gradient steps on a preference loss, about 1.5–3 s per adaptation on an A5000. **NOT weight-free.** Its retry perturbation (small action noise during retries) is the weight-free part. — [arXiv HTML 2607.01111](https://arxiv.org/html/2607.01111)
- Base policy: Diffusion Policy with ResNet-18 and 2-frame history. ACT is not mentioned. Retries: up to 5 attempts in simulation and 3 in the real world. — [arXiv HTML 2607.01111](https://arxiv.org/html/2607.01111)
- Sim average (Table 1, 6 ManiSkill/RoboSuite tasks): DP 47.0 → DP-FAR 63.4 (+16.4 by the table; the abstract says 17.6%).

  | Task | DP | DP-FAR |
  |---|---|---|
  | Door | 46.7 | 86.7 |
  | Stack | 42.7 | 68.7 |
  | PullCube | 58.7 | 70.7 |

  — [arXiv HTML 2607.01111](https://arxiv.org/html/2607.01111)
- RoboMimic average: 52.2 → 70.9. Real world: +11.7% (abstract only; per-task numbers are in a figure not read). — [arXiv HTML 2607.01111](https://arxiv.org/html/2607.01111)
- **Ablation (Table 3, average over tasks)**, the most decision-relevant comparison:

  | Variant | Average success |
  |---|---|
  | "DP-NR" (label not expanded in the text read; presumably plain retries) | 68.3 |
  | DP w/ FCPA only (weight update) | 72.8 |
  | DP w/ Perturbation only (weight-free) | 72.0 |
  | Full DP-FAR | 74.9 |

  — [arXiv HTML 2607.01111](https://arxiv.org/html/2607.01111)
- No principled failure detector: FAR relies on environment success signals and time limits. A real-time-detection variant (DP-FAR-Realtime) scored lower, at 56.2 average. — [arXiv HTML 2607.01111](https://arxiv.org/html/2607.01111)

**ExpReS-VLA (preprint, arXiv Nov 2025)**
- Retrieves compressed past experiences and uses a contrastive loss to avoid past failures. Retrieved failures shape training. **NOT weight-free.** Numbers were not retrieved. — [arXiv 2511.06202](https://arxiv.org/pdf/2511.06202)

**RICL (CoRL 2025, PMLR 305)**
- Fine-tunes a pre-trained VLA (π0-FAST) so that it can afterwards use retrieved demonstration pieces in context. Adaptation to new tasks is then weight-free, but it needs the one-time "RICL" fine-tune and a small demo set. Numbers were not retrieved. — [PMLR](https://proceedings.mlr.press/v305/sridhar25a.html); [paper](https://ricl-vla.github.io/static/docs/RICL.pdf)

**"When Does Retrieval Help? A Study of In-Context Adaptation in VLA Models" (NeurIPS 2026 Workshop PTA; arXiv Oct 2026)**
- Compared four retrieval methods within RICL: image, image plus state, VLA features, and random. The findings:
  - no method consistently dominates;
  - random retrieval reaches a "non-trivial" success rate;
  - retrieval-quality diagnostics do not predict downstream success.

  — [arXiv 2610.05492](https://arxiv.org/abs/2610.05492)

**STRAP (ICLR 2025; arXiv Dec 2024)**
- Retrieves sub-trajectories from an offline corpus using DINOv2 features and dynamic time warping, then **trains** a policy on them at test time (**NOT weight-free**).
- Reported +12.20% / +12.47% average on LIBERO-10 *(search summary; baseline not confirmed)*.
- The COLLAGE paper could not exactly reproduce STRAP's numbers.

— [arXiv 2412.15182](https://arxiv.org/abs/2412.15182v2); [project](https://weirdlabuw.github.io/strap); [COLLAGE](https://arxiv.org/pdf/2508.01131)

**Chameleon (preprint, arXiv Mar 2026)**
- Argues that similarity-based episodic memory retrieves look-alike but decision-irrelevant episodes. Its memory-bank baseline stayed near chance on a context-dependent task *(search summary)*. — [arXiv 2603.24576](https://arxiv.org/html/2603.24576v1)

**YAY Robot, "Yell At Your Robot" (RSS 2024)**
- A high-level language policy commands a low-level policy, and humans issue verbal corrections.
- On-the-fly corrections raised success 15% → 50%. This is weight-free, but it needs a human live.
- Fine-tuning the high-level policy on the logged corrections raised it 15% → 45% (**NOT weight-free**).

*(Search summary of the arXiv v1 numbers.)* — [arXiv 2403.12910](https://arxiv.org/abs/2403.12910); [RSS 2024](https://roboticsproceedings.org/rss20/p025.html)

**ProTracer (preprint, arXiv Sep 2026)**
- Keeps a "reflective memory" of lessons prepended to inference prompts for failure diagnosis. A lesson is kept only if it corrects the original prediction on calibration data *(search summary; listing only)*. — [arXiv 2609.21369](https://arxiv.org/pdf/2609.21369)

### Inferences
- **ACT has no context slot for retrieved demonstrations or failure notes.** Making it "in-context" would mean retraining with an ICRT/RICL-style architecture. That is a weight change up front, even if deployment is then weight-free.
- **The most transferable weight-free memory idea is FAR's retry perturbation.** It is a small exploratory perturbation of actions on the next attempt, worth +3.7 points over plain retry on FAR's Table 3, against +4.5 for the weight-updating FCPA.
- **A failure-memory analogue for B.L.U.S.H could also be hand-built:**
  - log the pose and jaw offset at each failed close;
  - on the retry, bias the approach target or close gate away from that offset.

  This is untested and is an inference only.
- **Language-level memory (YAY, ProTracer, Reflexion-style) does not apply to a language-free ACT.** It would only help if a planner or VLM supervisor were added above it.

### Gaps
- ICRT, MoMa-style in-context learning, RAEA, OLAF, RT-H and Reflexion-style robot loops were not retrieved, so their numbers are unknown.
- RICL and "When Does Retrieval Help?" success numbers were not retrieved.
- Late-2026 titles seen only in search listings, not read: VICTR ([arXiv 2611.08698](https://arxiv.org/pdf/2611.08698)), RAGu ([arXiv 2611.10894](https://arxiv.org/pdf/2611.10894)), RA-VLA ([arXiv 2608.25585](https://arxiv.org/pdf/2608.25585)), ICI-VLA ([arXiv 2609.07581](https://arxiv.org/pdf/2609.07581)) and CoreSense ([arXiv 2609.19512](https://arxiv.org/pdf/2609.19512)).
- FAR's "DP-NR" label definition was not read; the rest of the HTML past character 100,000 was not read.

---

## 4. Recovery behaviours: detect a failure, then retry or regrasp

### Takeaway
Retry is the most direct form of "don't repeat the mistake". The strongest evidence comes from training-time recovery data (RaC) or test-time weight updates (FAR). The weight-free part of retry, re-attempting with perturbation, gives a few points on top of plain retry. Every retry scheme depends on a trigger, and real-time triggers performed worse than oracle success signals.

### Cited Findings
- **RaC (preprint, arXiv Sep 2025, CMU):** human-in-the-loop data collection in which operators intervene, rewind to an in-distribution state, and demonstrate recovery plus correction segments. **It is training data, NOT weight-free at deployment.** — [arXiv 2509.07953](https://arxiv.org/abs/2509.07953)
- RaC's reported numbers *(project page / search summary)*:
  - beats prior state of the art on 3 real bimanual tasks and 1 simulated task with about 10× less data-collection time;
  - test-time success rises with the number of recovery manoeuvres shown;
  - 48/60 (80%) full successes on airtight lid sealing.

  — [project](https://rac-scaling-robot.github.io)
- **FAR retry results:**
  - plain retry ("DP-NR") averages 68.3;
  - adding weight-free perturbation gives 72.0;
  - full FAR with test-time weight updates gives 74.9;
  - an oracle success signal triggers the retry, and the real-time detection variant drops to 56.2.

  — [arXiv HTML 2607.01111](https://arxiv.org/html/2607.01111)
- **Sentinel's framing:** on alarm, execution is stopped. Detection is meant to hand over to a fallback (stop, backtrack, ask for help); it does not repair anything itself. — [arXiv 2410.04640](https://arxiv.org/abs/2410.04640); [SAFE](https://arxiv.org/abs/2506.09937v1)
- **Retry-Supervised Value Learning (ReTVL; preprint 2026, Microsoft Research):** uses retry events in demonstrations to supervise value learning. It is training-time. Numbers were not retrieved. — [arXiv 2606.24633](https://arxiv.org/pdf/2606.24633)

### Inferences
- **For B.L.U.S.H, a scripted recovery primitive is the weight-free analogue of FAR's retry** (an inference, not a tested result):
  1. A close-gate or post-close check says "stalk not between jaws".
  2. Open, back off a few cm, re-run the policy, optionally with perturbation, and skip the earlier failed offset.

  Its value depends on (a) the detector's TNR and (b) whether the scene is still recoverable after a bad close: a knocked or swinging truss may not be.
- **The scripted teacher demos probably contain no recovery segments.** If so, an unaided ACT policy cannot learn retry behaviour; RaC shows that recovery has to be present in the data. Adding retry episodes to the scripted teacher is a training change, but a cheap one in simulation.

### Gaps
- No retrieved paper reports retry success for ACT.
- No retrieved paper reports retry for grasp-close failures on deformable or hanging objects such as a truss stalk.
- Regrasp-primitive literature (e.g. classical regrasp planners) was not retrieved.
- LIBERO-RECOVER benchmark numbers were not retrieved.

---

## 5. Per-method summary: gains, inference cost, applicability to a small non-language ACT

### Takeaway
The deciding constraint is that ACT decodes deterministically (z = 0). Every multi-sample method (BID, STAC, ACE, V-GPS, RoboMonkey, VERITAS, FOREWARN) needs a candidate source added before it applies. Observation-side detectors (RND, density) and execution-horizon changes apply directly. All gains below come from other policies and tasks, so none transfers as a B.L.U.S.H prediction.

### Cited Findings
| Method | Weight-free at deployment? | Reported gain | Inference cost | Tested policies | ACT fit |
|---|---|---|---|---|---|
| ACT temporal ensembling | Yes | +3.3% ([ACT](https://arxiv.org/html/2304.13705)) | Policy query every step | ACT | Native |
| FIPER detector | Yes (needs RND-OE trained once + 50 calibration rollouts) | Accuracy 0.78, TPR 0.91, TNR 0.65 ([FIPER](https://arxiv.org/html/2510.09459v2)) | "Little"; not quantified | Flow matching on ACT-style backbone; diffusion policy | Observation half yes; entropy half needs samples |
| FAIL-Detect (logpZO/RND) | Yes (detector trained once) | Average best accuracy ~75% sim / ~74% real ([FAIL-Detect](https://arxiv.org/html/2503.08558v1)) | 0.033–0.04 s/step on A6000 | Diffusion policy, flow matching | Observation scores yes |
| STAC / Sentinel | Yes | STAC >90% balanced accuracy on PushT; <50% on consistent failures *(unverified)* ([Sentinel](https://arxiv.org/abs/2410.04640)) | 1.45 s/step at 256 samples ([FAIL-Detect](https://arxiv.org/html/2503.08558v1)) | Diffusion policy | Needs samples |
| BID | Yes (needs weak checkpoint) | ~32% relative; 46% with EMA ([BID](https://arxiv.org/html/2408.17355v4)) | ~2× (13 → 26 ms) | Diffusion policy, VQ-BeT | Needs samples |
| V-GPS | Yes (value function trained once by offline RL) | "+82%" Octo real *(unverified)* ([V-GPS](https://arxiv.org/html/2410.13816)) | Not retrieved | Octo, RT1-X, OpenVLA | Needs samples + value function |
| RoboMonkey | Yes (7B verifier trained once) | +25 OOD / +8–9 ID *(unverified)* ([RoboMonkey](https://arxiv.org/html/2506.17811v2)) | 16 samples ~650 ms | VLAs | Needs samples; heavy verifier |
| FOREWARN | Yes (world model + VLM aligned once) | >30% over base *(unverified)* ([FOREWARN](https://arxiv.org/abs/2502.01828)) | Noted bottleneck | Generative imitation-learning policy | Needs samples + world model |
| VERITAS | Steering yes | "35%" average real ([project](https://veritas-improvement.github.io)) | Not reported | Generalist policies | Needs samples; VLM |
| FAR | **No** (FCPA = 10 gradient steps); the perturbation part is weight-free | 47.0 → 63.4 sim ([FAR](https://arxiv.org/html/2607.01111)) | 1.5–3 s per adaptation | Diffusion policy | Perturbation retry portable |
| RICL | After one RICL fine-tune, yes | Not retrieved ([RICL](https://proceedings.mlr.press/v305/sridhar25a.html)) | Not retrieved | π0-FAST VLA | Architecture change needed |
| YAY Robot (live corrections) | Yes, but needs a human | 15 → 50% *(unverified)* ([YAY](https://arxiv.org/abs/2403.12910)) | Human in loop | Language-conditioned hierarchy | Needs language interface |

### Inferences
- **Weight-free options ranked by fit to the B.L.U.S.H close failure** (an inference):
  1. Shorter executed horizon or temporal ensembling, so a premature close decision can be overridden. Zero training, native to ACT.
  2. A close-gate verifier: a learned close-success head or a geometric check, vetoing or delaying the close. One small training job for the verifier; the policy is untouched.
  3. Detect-and-retry with perturbation, a FAR-style weight-free half.
  4. Sample-and-select (BID or V-GPS-style), after adding a candidate source: z-sampling, perturbation, or a checkpoint ensemble.

  Weight-free in-context or retrieval memory is the poorest fit for ACT without an architecture change.
- **These are cheaper and safer than online weight updates:**
  - the policy weights that scored 62/100 never change;
  - any veto or retry layer can be switched off;
  - the evidence base (FAR Table 3) puts weight-free perturbation at about 80% of the gain from test-time weight updates (+3.7 versus +4.5 points over plain retry, on diffusion policy).

### Gaps
- No head-to-head study was found comparing weight-free steering against online fine-tuning on the same small behaviour-cloning policy, apart from FAR's ablation.
- Latency for V-GPS, FOREWARN and VERITAS was not retrieved.
- Several headline numbers above are from search summaries and should be checked against the PDFs before quoting: AHA, V-GPS, Sentinel, RoboMonkey, FOREWARN, STRAP, YAY and RaC.
