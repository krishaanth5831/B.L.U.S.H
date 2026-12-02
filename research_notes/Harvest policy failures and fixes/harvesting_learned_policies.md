# Learned (imitation / visuomotor / VLA) policies for selective harvesting: who is close to B.L.U.S.H, what they measured, what we can reuse

Scope note: researched 2026-11-29. "Real" = real robot; "sim" = simulation. Sources already covered in `reports/Truss grip and carry research.md` (AHPPEBot mechanics, the TU Delft hook gripper, van den Bent crate grasping) get one line each here and are not repeated. Everything not read in full is marked.

## 1. Which papers or projects train IL / VLA policies for harvesting, how well do they do, and on how many demonstrations?

### Takeaway
Only a handful of learned end-to-end harvesting policies exist as of Nov 2026, and none does cut-and-hold of a tomato truss. The closest analogue to B.L.U.S.H is CMU's diffusion-policy pepper harvester: one tool that cuts and holds the peduncle in one motion, 300 demos, 28.95% real outdoors. Every ACT result on fruit sits between 0% (plain ACT, untargeted) and about 70–88% (ACT with a target or end-pose signal added), on 100–511 demos. Our 49/100 in sim with 1,398 scripted demos is within the published range. It is not an outlier.

### Cited Findings

**CMU "Autonomous Robotic Pepper Harvesting: Imitation Learning in Unstructured Agricultural Environments" (Kim, Silwal, Kantor; arXiv Nov 2024, older than 12 months)**
- Real, unprotected outdoor field (Iowa). UR5e on a Husky. Custom shear-gripper end-effector that cuts and grasps the peduncle in one actuation, driven by a Dynamixel servo. A handheld twin of the tool (UMI-derived) was used for data, with a fiducial cube tracked by an external camera instead of SLAM — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- 300 human demonstrations collected over 2 days on 2.5 rows. Tested on 2.5 held-out rows. Diffusion policy with only a fisheye camera mounted below the gripper at deployment. The camera is placed so that "once the peduncle is cut and grasped, the harvested pepper remains clearly visible" — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- Results: 28.95% (64/221) overall, cycle 31.7 s. By difficulty: easy 42.57% (43/101), medium 20.21% (19/93), hard 7.31% (2/27). The policy only does approach, cut/grasp and retract. Placement into the crate is open-loop, triggered by a small 2-conv-layer CNN grasp detector with accuracy 0.83 — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- Comparison with classical pepper robots (their Table II): modified-crop success of 29%, 31% and 49% (Sweeper-type greenhouse systems) against their 43%. Unmodified: 4%, 25%, 18% against their 18% — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- Emergent recovery: when a pepper was not retained, the policy re-attempted the harvest, "a behavior that was not part of any demonstration". Project page with open dataset: [kantor-lab.github.io/roboharvest](https://kantor-lab.github.io/roboharvest/) — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- Use for B.L.U.S.H: copy their open-loop "grasp detector → scripted place" split as a quick hybrid test of how much of our placement loss the policy causes. Note that this conflicts with our policy-only test rule, so it is a diagnostic only, not a deliverable. Also copy their camera rule: the wrist camera must see the held truss after the cut.

**HarvestPoint-ACT (arXiv 2608.18446, Aug 2026)**
- Real, lab. Custom 6-DoF arm, D405 wrist camera only. Artificial citrus tree with magnet-held oranges, so detachment is a constant pull and nothing is cut. LeRobot ACT. Chunk H=100, first k=50 executed, 12 Hz. 100 teleop demos (leader arm). Adds an 8-D "harvest point" state token: relative vector 3, absolute point 3, validity 1, confidence 1. The token comes from a Mask R-CNN keypoint head, plus a tracker that holds the last estimate and decays confidence — [arXiv 2608.18446](https://arxiv.org/html/2608.18446)
- Table I, about 25 cases: plain ACT 0% success (76% approach), ACT+masks 0% (80%), Diffusion Policy 0% (80%), SmolVLA 0% (84%), HarvestPoint-ACT 88% (92% approach), 21.5 s. By occlusion: 90 / 80 / 80 / 75%. Baseline failure: "the gripper closes before the fingers touch the fruit" — [arXiv 2608.18446](https://arxiv.org/html/2608.18446)
- Caveats: the text and tables disagree (88.5 vs 90, 76 vs 75; "44 layouts" vs "25 cases"). The baselines differ in more than the conditioning. No code — [arXiv 2608.18446](https://arxiv.org/html/2608.18446); mismatch also flagged by [pith.science](https://pith.science/paper/2608.18446)
- Use for B.L.U.S.H: add a stalk-cut-point token (3-D relative vector + validity) to ACT. In sim the teacher already knows the point exactly, so the ablation costs one retrain: with the token versus without it, scored on our "never cut" bucket.

**"Learning to Pick: A Visuomotor Policy for Clustered Strawberry Picking" (Zhejiang Univ.; arXiv 2509.14530, Sep 2025)**
- Real lab mock-up: artificial plants, flexible-wire stems, magnetic stem/fruit joints. 4-DoF SCARA plus 1-DoF gripper. 511 teleop demos of about 10 s across five cluster scenarios. ACT with chunk 100 and temporal ensembling, 30 Hz, ResNet18. Two wrist cameras (upper D405, lower USB webcam) — [arXiv 2509.14530](https://arxiv.org/html/2509.14530)
- Results, 10 trials per state: ACT averages 35.0%. EPACT-L (ACT + end-pose loss) averages 66.7%. EPACT-EE (decoupled arm-IK branch + gripper branch + end-pose loss) averages 71.7%. The text says the gains are +36.7 / +41.7 points; the table gives +31.7 / +36.7 — [arXiv 2509.14530](https://arxiv.org/html/2509.14530)
- Camera ablation: up only, down only, and both. Both cameras did best. The single-camera winner flipped between the two variants. Failure types named qualitatively: target misidentification, multi-picking, trajectory errors. No counts. No code mentioned — [arXiv 2509.14530](https://arxiv.org/html/2509.14530)
- Use for B.L.U.S.H: add an auxiliary loss that predicts the end pose of the chunk, i.e. where the jaw should be at the cut. It is cheap to add to LeRobot ACT, and our teacher logs the pose.

**Pedicel-targeted strawberry harvesting with ACT on an SO-ARM101 (Univ. Florida + USDA-ARS; arXiv 2610.22765, Oct 2026, IROS 2026 workshop)**
- Real. SO-ARM101 (the same arm as ours), bilateral leader–follower teleop. About 130 episodes, about 250k frames at 30 FPS, 19–42 s each. Wrist camera only. ACT with a ResNet-50 backbone instead of ResNet-18, chosen for the small pedicel target. Runs on a Jetson AGX Orin at about 15–17 Hz — [arXiv 2610.22765](https://arxiv.org/abs/2610.22765)
- No success rate is reported. Full abscission was never demonstrated because they had no task-specific end-effector, and "full pedicel detachment was not reliably achieved". The paper is internally inconsistent: it gives 100K, 150K and 160K training steps, and 25 Hz versus 15 Hz — [arXiv 2610.22765](https://arxiv.org/abs/2610.22765)
- Lessons the authors list: wrist-camera placement "is very critical", because it can occlude the gripper–pedicel contact. Sim-to-real is hard for pedicels. Future work: at least 300 demos and a "phase-aware weighted loss" that up-weights contact and detachment frames. Dataset and weights are on the HF Hub (`nitindominicrai/strawberry_pedicel_grasp_teleoperation`, `nitindominicrai/act_strawberry_pedicel`) — [arXiv 2610.22765](https://arxiv.org/abs/2610.22765)
- Use for B.L.U.S.H: their proposed phase-weighted L1 loss (up-weighting frames around jaw close and cut) has not been tested by them, so we would be the first to run it, and it is a one-line change in our training loop. Also try the ResNet-50 backbone swap as a cheap ablation.

**Object-centric diffusion policy on tomato plants (Kasu & Um, Frontiers in Robotics and AI, 2026)**
- Real. Two MyCobot 6-DOF arms (an actor teleoperates, an imitator executes). Tomato plant in a "biocell". Task: localise a target in foliage, approach, grasp or prune, reposition, disengage. Three RGB views. A frozen DETR-style detector supplies object-query embeddings that condition a diffusion policy. No simulation. The number of demos was not found in the text — [Frontiers 2026](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1829436/full)
- 50 trials per method: CNN-MLP 62.4%, ViT 71.2%, DETR+CVAE (ACT-like) 79.0%, DINO+CDP 89.1%. Against DETR+CVAE the difference is not significant (Fisher p=0.262). Under occlusion/clutter: 78.6% versus 60.6% — [Frontiers 2026](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1829436/full)
- Use for B.L.U.S.H: report Fisher exact p-values whenever we compare two checkpoints on 100 scenes. A 49 vs 55 difference is not significant at n=100.

**Target-Conditioned Flow-Matching policy for citrus pre-grasp (Lei, Li, Zuo; Frontiers in Plant Science, 2026)**
- Real UR5, VR teleop, 160 episodes (144 train / 16 test). The target condition is the YOLOv11 box plus confidence. DINOv3 global plus ROI branches. Prediction horizon 8. Approach only, no cut — [Frontiers Plant Sci 2026](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2026.1853570/full)
- 50 trials, multi-fruit: TCFM 76% vs target-conditioned diffusion 62%. Ablations, low light: removing the ROI branch gives 68%. Removing target-oriented augmentation gives 46%, and wrong-target errors jump from 4% to 38%. Removing both gives 44% — [Frontiers Plant Sci 2026](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2026.1853570/full)
- Use for B.L.U.S.H: a cropped close-up of the target truss (from the known target pose in sim) as an extra image token is a cheap ablation against the "never cut" bucket.

**DRAIL: task-relevant / task-irrelevant augmentation for agricultural IL (arXiv 2603.04845, 2026)**
- Real. Diffusion policy. 40 demos per task (artificial tomato pinch-and-lift, carrot pull), 23 for real lettuce. In an unseen test environment, plain diffusion policy scored 0/0% on tomato. With both augmentations (recolour or composite the crop, plus fractal texture on the background) it scored 100/100% at n=10. Masks came from SAM + XMem++ — [arXiv 2603.04845](https://arxiv.org/html/2603.04845)
- Use for B.L.U.S.H: our sim already has perfect segmentation masks, so recolouring trusses and texturing the background per episode is nearly free. It also matters for sim-to-real.

**Other items (thin or not read in full)**
- SeeReach-VLA (arXiv 2609.35039): a vineyard peduncle-cut VLA on a quadruped plus 6-DoF arm, primarily in sim. It is a pre-registered preprint with no results ("to be reported in the final version"). It plans a berry-loss metric — [arXiv 2609.35039](https://arxiv.org/html/2609.35039v1). Use for B.L.U.S.H: nothing yet. Watch for its final version.
- TU Delft MSc thesis (2026), "Interactive Imitation Learning for Robotic Tomato Picking using a Generalist Robot Policy" (Kober group). Sim only. Monte Carlo Dropout uncertainty triggers corrective demos (DAgger-style). Gains over uninformed data collection are "limited and not yet conclusive". Abstract only, not read in full — [TU Delft repository](https://repository.tudelft.nl/person/Person_2624d304-bd26-4cb0-bee2-cb35a120be98). Use for B.L.U.S.H: uncertainty-gated teacher relabelling is directly implementable with our scripted teacher in sim, but expect a modest gain.
- Wageningen (Kootstra / van Henten group) learning from demonstration for apples. DualLQR (arXiv 2024, real): UR5e with a suction cup, a fake apple on a pendulum, 40 demos, 99% grasp success (one failure in 110), mean 14.9 s at the best setting. It is grasp-only and uses movement primitives, not a visuomotor policy. It reuses the demo set of van de Ven et al. 2024, "Using LfD to perform the complete apple harvesting task" (*Comput. Electron. Agric.* 224:109195), whose per-phase numbers I did not retrieve — [arXiv 2409.16957](https://arxiv.org/html/2409.16957v3). Use for B.L.U.S.H: their phase framing (approach / detach / place) is the same split as ours. Their task-parameterized trick of expressing the motion in the frame of a moving target fits a truss swinging after the cut.
- HF Hub: no tomato or strawberry harvesting LeRobot datasets for SO-100/101 turned up beyond the Florida strawberry set above. Only generic fruit pick-place sets, e.g. [jinseonylee/SO101_PickAndPlace_Fruit](https://huggingface.co/datasets/jinseonylee/SO101_PickAndPlace_Fruit). Use for B.L.U.S.H: none. We would be the first public SO-101 truss-harvest dataset.

### Inferences
- Plain, untargeted ACT does poorly on fruit whenever several candidates or occlusion are present: 0% (HarvestPoint-ACT) and 35% (EPACT). Every paper that got past about 70% added an explicit target or end-pose signal. Our 49% without such a signal is consistent with this, and adding one is the best-supported next ablation.
- Demonstration counts in the literature are 100–511 real demos. Our 1,398 is already more. On this evidence, more of the same data is unlikely to be the lever. Better data (recovery, augmentation) and conditioning are the levers.

### Gaps
- No learned policy for tomato-truss or grape-bunch cut-and-hold was found, in sim or real.
- No paper reports a pi0 / pi0.5 fine-tune for harvesting. SmolVLA appears only as a 0% baseline (HarvestPoint-ACT).
- The pepper paper's diffusion hyperparameters (observation and action horizon) were not extracted.

## 2. Which report failure breakdowns by phase, and what dominated?

### Takeaway
Phase-level counts are rare. The pepper paper gives the clearest qualitative ranking, and it matches our failures almost one to one. First come missed cuts: the policy servoed to the fruit rather than the stalk. Second come drops after a successful cut: the policy re-opened the jaw. Placement was handled by a script. AHPPEBot (classical) gives the only real per-phase percentages for truss tomatoes.

### Cited Findings
- Pepper (diffusion, real): "The most frequent issue involved the gripper's inability to position the peduncle accurately between its fingers, resulting in missed cuts… the policy's actions tended to position the gripper relative to the fruit rather than accurately targeting the peduncle." — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- Pepper: second "common failure involved the occasional dropping of peppers after a successful cut", because "many human demonstrations required multiple triggers of the shear to fully sever through tough peduncles. In some instances, the policy would inadvertently reopen the gripper after the peduncle had been successfully severed". Third: crushing low fruit against the ground — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- Pepper, proposed fixes (not tested): a dedicated peduncle camera on both sides of the end-effector, and conditioning the policy on detected peduncle parameters — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- AHPPEBot (classical planner, real commercial greenhouse, 2024; mechanics already in our grip report). Per-phase results, pruned plants, left- and inward-facing trusses excluded, up to 3 attempts: cut-point keypoint 85.41% (41/48), bottom-up wrap 93.75% (44/48), detach 95.56% (43/45), overall 89.58% (43/48). Continuous unpruned test: wrap 14/15, detach 13/14, overall 86.67% (13/15). Failure causes: the tool displacing the target, pose-estimation error, and the tool rotating so the peduncle missed the blade slot — [arXiv 2405.06959](https://arxiv.org/abs/2405.06959)
- HarvestPoint-ACT: only "approach" against "success" is separated. All baselines reached 76–84% approach but 0% grasp, closing too early — [arXiv 2608.18446](https://arxiv.org/html/2608.18446)
- TCFM citrus: failures split into wrong target (4%) and right target but offset pick point (20%) — [Frontiers Plant Sci 2026](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2026.1853570/full)
- Use for B.L.U.S.H: adopt AHPPEBot's per-phase conditional table (each phase's success counted given that the previous phase succeeded) as our standard report format. Add the pepper paper's "jaw re-opened after cut" as a separate auto-detected failure label: gripper command opens while the truss is attached to the jaw and not over the crate.

### Inferences
- Our "truss falls out at the moment of the cut" bucket may partly be the pepper paper's failure, a policy-commanded jaw opening, rather than a mechanical slip. That is checkable in our logs: compare the gripper action against the jaw state in the frames around the cut. If the teacher ever opens or re-closes near the cut (re-grasps, retries), ACT can learn that mode. Removing such frames or episodes from the data, or clamping the gripper action to "closed" after a detected cut, would test it.
- The pepper "servo to the fruit, not the peduncle" finding matches our "never cut" bucket (25/100). The literature's answer is explicit stalk or cut-point conditioning, or a camera that sees the stalk.

### Gaps
- No learned-policy paper reports separate hold and carry phases, or a release-placement failure rate (landing across the crate wall). Our placement bucket has no published IL analogue. The pepper team scripted placement, and AHPPEBot drops trusses into a mesh pocket.

## 3. Which used a scripted or planner teacher in simulation, and how did they handle sim-to-real?

### Takeaway
No harvesting paper found trains IL from a scripted sim teacher the way we do. Sim work in agriculture is almost all RL (MuJoCo strawberry, OrchardBench apples, lettuce). Sim-to-real is handled with domain randomization, and authors from the real-data side are openly skeptical that soft stalks transfer.

### Cited Findings
- Williams and Polydoros: custom MuJoCo strawberry-cluster environment with domain randomization, Franka Panda, deep RL (dormant-ratio minimization), zero-shot sim-to-real into a real lab. The abstract gives no numbers. A search summary quoted "50%" on a dense 5-green / 1-red cluster, but this was not verified from the paper — [arXiv 2505.08458](https://arxiv.org/abs/2505.08458)
- OrchardBench (2026): GPU-parallel, domain-randomized apple-orchard simulator built for RL and IL pre-training. Snippet only, not read in full — [arXiv 2607.06337](https://arxiv.org/html/2607.06337)
- The Florida SO-101 strawberry team: "synthetic environments fail to replicate the dynamic nature of the strawberry pedicel and the light variation within a real plant canopy, limiting the utility of large-scale data augmentation" — [arXiv 2610.22765](https://arxiv.org/abs/2610.22765)
- The Frontiers tomato-plant diffusion paper used "no simulation environments, domain randomization, or synthetic pretraining" — [Frontiers 2026](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1829436/full)
- The pepper team's sim-free route to cheap data was a handheld twin of the robot tool (UMI-style), fiducial-tracked. Their reason: field disturbances break SLAM — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- Use for B.L.U.S.H: for the real arm, the pepper team's handheld-twin idea, a hand-held copy of our cut-and-hold jaw with a wrist camera, is the cheapest way to collect real truss demos with zero embodiment gap at the jaw. Use it as a real-data top-up on our sim pretraining.

### Inferences
- Our scripted-RRT teacher has one advantage none of these papers has: we can relabel, inject perturbations and query the teacher at any state (DART / DAgger) at no human cost. Recovery-data ablations are something we can do that the real-data papers cannot.

### Gaps
- No paper found trains ACT or diffusion from planner-generated sim demos for any crop and reports real transfer. The kiwifruit review's mention of a CNN trained on "hundreds of thousands" of hand-engineered-algorithm demos was not traced to a primary source — [arXiv 2507.15484](https://arxiv.org/pdf/2507.15484)

## 4. Which experiments could we cheaply replicate in our sim?

### Takeaway
The published ablations that map directly onto our failures are these: target or end-pose conditioning (+31 to +88 points in two papers), camera-view ablation (EPACT), augmentation of task-relevant and irrelevant regions (DRAIL, TCFM), and a phase-weighted loss (proposed, untested). None of the harvesting papers ablates data size, chunk length or training length. That leaves our "longer training got worse" observation without a harvesting reference.

### Cited Findings
- Conditioning: plain ACT 0% → 88% with a harvest-point token (HarvestPoint-ACT, real, confounded baselines) — [arXiv 2608.18446](https://arxiv.org/html/2608.18446). ACT 35% → 71.7% with an end-pose loss and IK branch (EPACT, real mock-up, n=10 per state) — [arXiv 2509.14530](https://arxiv.org/html/2509.14530)
- Cameras: two wrist cameras beat either alone. Which single camera was best depended on the head design — [arXiv 2509.14530](https://arxiv.org/html/2509.14530). The pepper camera was placed to keep the cut fruit in view — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929)
- Augmentation: removing target-oriented augmentation cut success from 76% to 46% (TCFM) — [Frontiers Plant Sci 2026](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2026.1853570/full). Dual augmentation took an unseen environment from 0% to 100% (DRAIL, n=10) — [arXiv 2603.04845](https://arxiv.org/html/2603.04845)
- Chunking: HarvestPoint-ACT predicts 100 and executes 50 at 12 Hz — [arXiv 2608.18446](https://arxiv.org/html/2608.18446). EPACT uses 100 with temporal ensembling at 30 Hz — [arXiv 2509.14530](https://arxiv.org/html/2509.14530). Neither ablates it.
- Phase-weighted loss on contact and detachment frames: proposed as future work by the SO-101 strawberry team — [arXiv 2610.22765](https://arxiv.org/abs/2610.22765)
- Recovery: the diffusion policy showed emergent re-attempts without recovery demos — [arXiv 2411.09929](https://arxiv.org/abs/2411.09929). Uncertainty-gated corrective demos gave inconclusive gains in sim (TU Delft thesis, abstract only) — [TU Delft](https://repository.tudelft.nl/person/Person_2624d304-bd26-4cb0-bee2-cb35a120be98)
- Use for B.L.U.S.H: a five-arm ablation on our fixed 100 held-out scenes, each scored with the per-phase table (never cut / dropped at cut / placement / success). (a) Cut-point token. (b) End-pose auxiliary loss. (c) Wrist-only versus two fixed + wrist cameras. (d) Mask-based recolour + background texture. (e) Phase-weighted L1 around the cut. Compare each against the 49/100 baseline with Fisher's exact test.

### Inferences
- Given our peak-then-decline curve, chunk length and checkpoint selection are worth sweeping. But that recommendation rests on general IL practice, not on any harvesting source found here.

### Gaps
- No harvesting paper reports data-size scaling, chunk-length sweeps or overfitting with longer training.

## 5. Tomato-truss harvesting robots specifically: how they cut, hold and deposit

### Takeaway
Published truss harvesters do not hold the cut truss by pad friction. AHPPEBot saws inside a ring tool and lets the truss fall into a mesh pocket. Eternal.ag (trade press) grips the peduncle, cuts and places the truss in a basket, and skips any truss without a collision-free path. Older Chinese and Japanese clamp-and-cut end-effectors report 50–88.6% success. None of the commercial systems publishes a learned-policy result.

### Cited Findings
- AHPPEBot (2024, classical, real; mechanics already in our grip report): a ring end-effector with spike-shaped guide grooves sized so "only the peduncle can fit", and a saw blade. The end-effector rotates to cut, and the truss "temporarily collects in a mesh pocket" — [arXiv 2405.06959](https://arxiv.org/abs/2405.06959)
- Eternal.ag: stereo 3D model of truss and canopy, grips the peduncle, cuts, places the whole truss in a basket, and skips the truss if no safe collision-free path exists. Source: trade press; the fetch was refused (403), so this comes from the search snippet only — [The Packer](https://www.thepacker.com/news/packer-tech/precision-over-pressure-how-eternal-ag-solving-hardest-challenges-autonomous-tom)
- Older truss end-effector (China, Applied Mechanics and Materials, about 2013): a flexible-transmission tool that cuts and grasps, 88.6% success, 37.2 s per truss. Snippet only — [Scientific.net](https://www.scientific.net/AMM.442.480)
- Japanese tomato-cluster end-effector that grasps and cuts the peduncle without needing its direction: 50% (10/20). The main cause was that the tool could not extend into the plant. Snippet only — [EAEF J-STAGE](https://www.jstage.jst.go.jp/article/eaef/3/1/3_1_20/_pdf)
- Harvested-truss grasping from a crate (TU Delft, ICRA 2024; already in our grip report): 93% first-try grasp, 100% clearance — [arXiv 2309.17170](https://arxiv.org/abs/2309.17170). Hook gripper thesis (2024): 80% for trusses at crate edges — [TU Delft](https://repository.tudelft.nl/record/uuid:d81da13c-650f-4b86-be9c-d579cdba7558)
- A "TDFNet" truss system with a rotary cutter is reported at 89.58% in a search summary. That figure is identical to AHPPEBot's 43/48 and was likely conflated, so it is not counted — [IEEE 10989552](https://ieeexplore.ieee.org/document/10989552/)
- Use for B.L.U.S.H: test a "skip if no clear path" rule in the scene sampler or evaluation, as Eternal.ag does. Count skipped trusses separately rather than as failures, which is how commercial systems report pick rate.

### Inferences
- The commercial and classical answer to "hold at the cut" is a passive catch (pocket or basket) or a stalk grip followed by an immediate place. Neither relies on a learned policy keeping the jaw closed at the right moment. For a learned policy, the analogue is to make "hold" a property of the jaw (a latch, or a spring pad that stays closed) rather than of the gripper action stream.

### Gaps
- Searched but no primary detail found for Root AI / AppHarvest Virgo, Four Growers, Panasonic, Ridder / MetoMotion GRoW, Priva, or a Wageningen (Kootstra group) truss harvester's cut-and-deposit method.
- Rong et al.: the closest match found is Rong, Dai and Wang (2022), "A peduncle detection method of tomato for autonomous harvesting", *Complex & Intelligent Systems*. It is a perception paper for cherry-tomato bunches: YOLOv4-Tiny, then a curve fitted to the peduncle mask, with three keypoints giving the peduncle pose and cut point. Snippet only, not read in full. No Computers and Electronics in Agriculture truss-harvesting paper by Rong was found, so whether one exists is still unconfirmed — [Springer](https://link.springer.com/article/10.1007/s40747-021-00522-7). Use for B.L.U.S.H: their three-keypoint peduncle model is a ready definition for the cut-point token in §1 and §4.
