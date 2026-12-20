# Open-source frameworks for a policy that keeps learning from its own mistakes (catalogue, checked 2026-12-09)

Scope: open code, models and frameworks for online RL fine-tuning, human/teacher-in-the-loop correction, continual learning and self-improvement of manipulation policies, judged for fit with B.L.U.S.H (LeRobot ACT, 100-action chunks, 640x480 or 320x240 images + joint state, SO-101, custom CPU MuJoCo 4.0.1 with a few envs, a scripted teacher that can take over at any moment, laptop RTX 1000 Ada 6 GB, free Colab T4 and Kaggle, own HG-DAgger path already working).

How facts were gathered: GitHub REST API (`api.github.com/repos/...`, unauthenticated) and raw README / LICENSE / source files from `raw.githubusercontent.com`, all on 2026-12-09.
- "Last push" below is the API field `pushed_at`, which is the last push to any branch. It is not necessarily the last commit on the default branch.
- "No LICENSE file found" means the API reported no licence and `LICENSE`, `LICENSE.md` and `LICENSE.txt` at the repo root all returned 404. Without a licence, default copyright applies. That is a fact about the files, not legal advice.
- Star counts are as returned by the API on 2026-12-09.
- Facts listed under a repo heading come from that repo's README, LICENSE file or the GitHub API unless another link is given.
- "Signals: not stated" / "compute: not stated" means the README parts I read did not say. It does not mean none are needed.
- Where only the repo description was read (not the README), the entry says so.

---

## 1. What does LeRobot itself offer for learning from mistakes (main branch, Dec 2026)?

### Takeaway
LeRobot `main` now has three relevant pieces. (a) A HIL-SERL stack: SAC with a new `gaussian_actor` policy, a reward classifier and an actor/learner over gRPC, with `gym-hil` (MuJoCo Franka) as its sim. (b) A `lerobot-rollout --strategy.type=dagger` human-in-the-loop correction recorder (RaC-style) that officially supports ACT and SO-101 leader arms, but is wired to real robot and teleoperator hardware. (c) Reward-model scoring (SARM, RoboMeter, TOPReward) with RA-BC sample weighting, whose docs list only PI0, PI0.5, SmolVLA and FastWAM as supported, not ACT. None of these RL-fine-tunes an existing ACT checkpoint.

### Cited Findings
**Repo facts**
- `huggingface/lerobot`: Apache-2.0, 29,348 stars, last push 2026-12-09. Releases: v0.7.0 (2026-11-05), v0.6.1 (2026-08-03), v0.6.0 (2026-07-06), v0.5.0 (2026-03-09). — [GitHub API / repo](https://github.com/huggingface/lerobot); [releases](https://github.com/huggingface/lerobot/releases)
- The v0.6.0 release notes say "The RL stack was rebuilt: the `sac` policy type is now `gaussian_actor` under the new modular RL API." — [v0.6.0 release](https://github.com/huggingface/lerobot/releases/tag/v0.6.0)
- `main` holds `src/lerobot/rl/` (actor.py, learner.py, learner_service.py, buffer.py, `algorithms/sac/`, `data_sources/data_mixer.py`, gym_manipulator.py), `src/lerobot/policies/gaussian_actor/`, `src/lerobot/rewards/{classifier,sarm,robometer,topreward}/` and `src/lerobot/rollout/strategies/dagger.py`. The only registered RL algorithm directory is `sac`. — [lerobot tree, main](https://github.com/huggingface/lerobot/tree/main/src/lerobot/rl)
- `data_mixer.py` defines `OnlineOfflineMixer`, which samples a batch from an online and an offline replay buffer at a set `online_ratio`. — [data_mixer.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/rl/data_sources/data_mixer.py)

**HIL-SERL**
- The HIL-SERL guide pipeline: a few teleop demos, then a vision reward classifier (optional: "You can start the first round of RL experiments by annotating the success manually with your gamepad or keyboard"), then "a distributed Soft Actor Critic (SAC) learner" with an actor on the robot and human interventions. — [hilserl.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hilserl.mdx)
- The guide configures the policy as `type="gaussian_actor"` and the algorithm as `type="sac"`. It requires "A Nvidia GPU". It recommends learning in end-effector space ("some tasks are nearly impossible to learn in joint space"), with an SO-101 URDF for EE kinematics. — [hilserl.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hilserl.mdx)
- On images, the guide says vision policies "have been validated on square inputs of either 128×128 (default) or 64×64 pixels". — [hilserl.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hilserl.mdx)
- On the SO-101 leader, the guide says it "has reduced gears that allows it to move and track the follower arm during exploration", which makes takeover smoother than on the SO-100. — [hilserl.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hilserl.mdx)
- The HIL-SERL sim guide uses `gym_hil`: "Currently, the main environment is a Franka Panda robot simulation based on MuJoCo", with tasks like `PandaPickCubeBase-v0` and gamepad/keyboard variants. — [hilserl_sim.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hilserl_sim.mdx)
- `huggingface/gym-hil`: Apache-2.0, 242 stars, last push 2026-12-08. Its `info` dict carries `is_intervention` and `teleop_action`. — [gym-hil](https://github.com/huggingface/gym-hil)

**DAgger / human-in-the-loop correction**
- The HIL data-collection doc covers `lerobot-rollout --strategy.type=dagger`: watch the policy, pause, take over, recover/correct, hand back. Only correction segments are recorded by default; `--strategy.record_autonomous=true` records everything, with corrections tagged `intervention=True`. — [hil_data_collection.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hil_data_collection.mdx); [dagger.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/rollout/strategies/dagger.py)
- The doc's mode table lists "Standard (default): ACT, Diffusion Policy" and "RTC: Pi0, Pi0.5, SmolVLA". It says this requires "teleoperators with active motors", lists `so100_leader / so101_leader` as compatible, and uses an ACT pretrain as its example. — [hil_data_collection.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hil_data_collection.mdx)
- The `dagger.py` docstring says it "Implements the RaC paradigm (Recovery and Correction)". The code takes `ctx.hardware.robot_wrapper` and a `Teleoperator`, with keyboard or foot-pedal input. — [dagger.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/rollout/strategies/dagger.py)

**Reward models and RA-BC**
- `lerobot-score` runs reward models (RoboMeter, SARM, TOPReward) over dataset episodes and writes frame-aligned scores. RA-BC is enabled with `--sample_weighting.type=rabc`. — [reward_scoring.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/reward_scoring.mdx)
- RA-BC weights each sample by the progress change over one chunk (`progress[t+chunk_size] - progress[t]`). Samples that go backwards get zero weight. — [rabc.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/rewards/sarm/rabc.py)
- The SARM doc says: "PI0, PI0.5, SmolVLA and FastWAM support RA-BC". — [sarm.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/sarm.mdx)

### Inferences
- **HIL-SERL trains a new policy.** LeRobot's HIL-SERL trains a separate SAC `gaussian_actor` at 128x128, preferably in EE space. It does not fine-tune the existing ACT checkpoint. This is inferred from the tree (one algorithm, `sac`) and the docs, which never mention ACT in the RL path. For B.L.U.S.H that means a second, much smaller policy, or a large porting job to make ACT the actor. Whole-truss harvest with 100-step chunks is far beyond the single-cube tasks the docs show.
- **What it can still give B.L.U.S.H:** the actor/learner plumbing, the online/offline replay mixing (`OnlineOfflineMixer`, which reads as RLPD-style demo/online mixing) and the reward classifier. These are useful if B.L.U.S.H builds a residual RL head (ResFiT-style) inside LeRobot rather than in another codebase. The scripted teacher's takeovers map onto gym-hil's `is_intervention` / `teleop_action` convention.
- **`--strategy.type=dagger` is aimed at hardware.** It is built for real follower + leader arms (it reads `ctx.hardware.robot_wrapper` and a `Teleoperator`). I found no sim/gym path in what I read. B.L.U.S.H's own HG-DAgger recorder stays the right tool in MuJoCo. The LeRobot one becomes relevant the day the real SO-101 + leader arm is used, since it already supports ACT and `so101_leader`.
- **RA-BC is not listed for ACT.** ACT's `forward()` returns one scalar L1 loss averaged over the batch, with no per-sample weight hook visible. Using RA-BC on ACT would need a small patch. The "unsupported" status is the doc's statement; the "small patch" part is my inference from reading `modeling_act.py`.

### Gaps
- The `main`-branch facts may differ from the released v0.7.0 package. I did not diff them.
- I did not find any LeRobot feature that does online RL fine-tuning of ACT, diffusion or VLA weights directly (for example a Recap-, RLT- or DSRL-style algorithm). Absence was checked only by path names in the tree.
- Whether HIL-SERL's gaussian_actor can take joint-space actions at 320x240 for SO-101 was not tested.

---

## 2. Residual and off-policy RL on top of a behaviour-cloned policy (ResFiT and alternatives)

### Takeaway
ResFiT is still the closest match to B.L.U.S.H on method. Its README trains an ACT base policy through a vendored LeRobot and then learns a residual TD3 policy. But its LICENSE file is **CC BY-NC 4.0 (non-commercial)**, a blocker for a company to reuse the code (not legal advice). MIT-licensed alternatives exist: ResiP (diffusion base, Isaac Gym), CR-DAgger (residual learned from human corrections, real robot), RLPD (MIT, stale). DSRL, PA-RL, IBRL, Cal-QL and WSRL have no licence file.

### Cited Findings
**ResFiT** — [amazon-far/residual-offpolicy-rl](https://github.com/amazon-far/residual-offpolicy-rl)
- API licence "NOASSERTION". The LICENSE file begins "Attribution-NonCommercial 4.0 International". 166 stars, last push 2025-12-02.
- The README trains the base policy with `python resfit/lerobot/scripts/train_bc_dexmg.py --policy act ...` (DexMimicGen TwoArmCoffee, `--eval_num_envs 16`).
- It then runs `train_residual_td3.py` with `algo.n_step=5`, `algo.buffer_size=300_000`, `agent.actor.action_scale=0.2` and `algo.learning_starts=10_000`.
- The setup script is `setup_rlpd_robosuite.sh`. It needs HF and wandb logins.
- Paper: arXiv 2509.19301.
- Signals (reward / success source) and GPU memory: not stated in the README.

**ResiP** — [ankile/robust-rearrangement](https://github.com/ankile/robust-rearrangement)
- MIT, 269 stars, last push 2025-12-02. Repo description: "From Imitation to Refinement -- Residual RL for Precise Assembly".
- The README's BC examples use `+experiment=state/diff_unet` (a diffusion UNet) on FurnitureBench tasks, and its troubleshooting mentions Isaac Gym (`carb.gym.plugin`).

**CR-DAgger** — [yifan-hou/cr-dagger](https://github.com/yifan-hou/cr-dagger)
- MIT, 98 stars, last push 2025-12-10. Paper: "Compliant Residual DAgger: Improving Real-World Contact-Rich Manipulation with Human Corrections".
- The README describes an actor that "loads the base policy and optionally the residual policy", sends "human correction motion data" to a learner, and receives new residual weights at the start of every base-policy loop. Real hardware (`PYRITE_RAW_DATASET_FOLDERS=$HOME/data/real`).

**IBRL** — [hengyuan-hu/ibrl](https://github.com/hengyuan-hu/ibrl)
- No LICENSE file found. 81 stars, last push 2024-09-23.
- Contains "IBRL and baselines (RLPD, RFT) on Robomimic and Meta-World", including pixel Robomimic configs. Needs MuJoCo 2.1 / mujoco-py. Signals and compute: not stated in the parts read.

**RLPD** — [ikostrikov/rlpd](https://github.com/ikostrikov/rlpd)
- MIT, 421 stars, last push 2023-02-13. README not read.

**Cal-QL** — [nakamotoo/Cal-QL](https://github.com/nakamotoo/Cal-QL)
- No LICENSE file found. 124 stars, last push 2024-07-31.
- JAX/Flax. "only has AntMaze and Adroit implemented". Needs MuJoCo 2.1 binaries and key.

**WSRL** — [zhouzypaul/wsrl](https://github.com/zhouzypaul/wsrl)
- No LICENSE file found. 153 stars, last push 2026-02-26.
- JAX. D4RL antmaze/adroit/kitchen/locomotion. The Franka robot code is in a separate repo, [wsrl-robot](https://github.com/zhouzypaul/wsrl-robot).

**PA-RL** — [MaxSobolMark/PolicyAgnosticRL](https://github.com/MaxSobolMark/PolicyAgnosticRL)
- No LICENSE file found. 91 stars, last push 2025-08-04.
- JAX (XLA flags). Pre-trains a diffusion policy with BC, then PA-RL; an OpenVLA fine-tuning path exists. Real robot via Bridge Data Robot. The README says "To train faster on small GPUs, consider reducing the critic ensemble size to 2."

**DSRL** — [ajwagen/dsrl](https://github.com/ajwagen/dsrl)
- No LICENSE file found. 246 stars, last push 2025-08-05.
- RL acts in the latent noise space of a diffusion or flow policy. It needs "a diffusion or flow policy with the ability to control the noise initializing the denoising process" (DDIM for diffusion). Robomimic and Gym configs.
- RLinf also implements DSRL for Pi0 — [RLinf README](https://github.com/RLinf/RLinf).

**DPPO** — [irom-princeton/dppo](https://github.com/irom-princeton/dppo)
- MIT, 882 stars, last push 2025-02-04. Description: "Official implementation of Diffusion Policy Policy Optimization". README not read.

**ReinFlow** — [ReinFlow/ReinFlow](https://github.com/ReinFlow/ReinFlow)
- MIT, 386 stars, last push 2026-04-24. Description: "Fine-tuning Flow Policy with Online Reinforcement Learning" (NeurIPS 2025). README not read.

**Policy Decorator**
- No official repo found by GitHub search. One third-party repo (hatttoomma/qam-dawn-o2o, 0 stars) re-implements it as a baseline. — [GitHub search](https://github.com/search?q=policy+decorator+residual&type=repositories)

**A third-party residual-RL-on-ACT fork** — [CharlesXue18/LeRobot-fixes-residualRL](https://github.com/CharlesXue18/LeRobot-fixes-residualRL)
- Apache-2.0, 0 stars, last push 2026-09-10.
- Its description says it fixes LeRobot's ACT and another user's HIL-SERL update, "along with my implementation" of residual RL. The README is upstream LeRobot boilerplate, so nothing beyond the description was verified.

### Inferences
- **The licence is the new problem with ResFiT.** On method it remains the best fit: an ACT base trained through a LeRobot copy, then an off-policy (TD3) residual. Whether the base is frozen and how the residual handles chunks is from the paper or the earlier internal review, not verified in this README pass. Under CC BY-NC 4.0, Vinea should treat the repo as reading material and re-implement the method (or ask the authors) rather than copy code into B.L.U.S.H. A lawyer, not this note, should judge whether paper-method re-implementation is fine.
- **Compute and sim mismatch for ResFiT.** The README example uses 16 parallel eval envs, a 300k replay buffer and robosuite / DexMimicGen. The few CPU MuJoCo envs in B.L.U.S.H will give far fewer transitions per hour. Its `learning_starts` / `critic_warmup` of 10k steps is cheap, but full runs in the paper may need many more steps (not verified here).
- **Diffusion/flow-only methods need a different base policy.** DSRL, DPPO, ReinFlow, PA-RL and ResiP's diffusion variant all assume a diffusion or flow policy. ACT (a CVAE that outputs a deterministic chunk at test time) has no noise input to steer. DSRL's README explicitly requires control of the initial noise. These only become options if B.L.U.S.H switches to Diffusion Policy, SmolVLA or π0.x.
- **CR-DAgger is the closest open code to "teacher takes over, a residual learns online".** It is MIT. It is real-robot and force-centred (compliance), so the sim and hardware adapters would need rewriting for MuJoCo and SO-101.
- **Licence or staleness rules out the rest for reuse.** IBRL, Cal-QL, WSRL and PA-RL are JAX and/or MuJoCo 2.1 / mujoco-py era code without licence files. They are useful to read, not to vendor.

### Gaps
- ResFiT: I did not verify whether the vendored LeRobot version can load B.L.U.S.H's current LeRobot ACT checkpoints, nor whether its env wrapper can be swapped for a custom MuJoCo 4.0.1 env. Its exact GPU memory needs are not stated in the README.
- No official Policy Decorator or ResiP-on-ACT code was found.
- The READMEs for RLPD, DPPO and ReinFlow were not read. Supported policies are taken from descriptions only.

---

## 3. Human-in-the-loop RL suites and SO-101-specific projects

### Takeaway
SERL and HIL-SERL (Berkeley) are the reference real-robot HIL RL suites, but they are built around Franka (real infra plus a MuJoCo Franka sim) and had no pushes after 2025-10-27. ConRFT adds a consistency-policy fine-tune of Octo on top of HIL-SERL. The most SO-101-specific open code found is third-party: `RL-Token-Pi05-open` (π0.5 + RL-token actor-critic + human y/n reward + interventions on a real SO-101) and `so101-rim-grasp` (π0.5 LoRA + DAgger in Isaac Sim). Both need more than the 6 GB laptop: so101-rim-grasp reports a 10.76 GiB peak, RL-Token's VRAM is not stated, and π0.5 inference alone is > 8 GB per openpi. No official RoboCopilot code was found.

### Cited Findings
**SERL** — [rail-berkeley/serl](https://github.com/rail-berkeley/serl)
- Apache-2.0, 871 stars, last push 2025-10-27.
- Includes `franka_sim` ("Franka mujoco simulation gym environment") and real Franka infra. It recommends "providing interventions online during training in addition to loading the offline demos".

**HIL-SERL** — [rail-berkeley/hil-serl](https://github.com/rail-berkeley/hil-serl)
- Apache-2.0, 1,614 stars, last push 2025-10-27.
- Ships scripts for "policy training, demonstration data collection, reward classifier training" and a Franka walkthrough.

**ConRFT** — [cccedric/conrft](https://github.com/cccedric/conrft)
- Apache-2.0, 382 stars, last push 2026-03-30.
- Fine-tunes Octo "on the top of HIL-SERL" with actor and learner threads, a personal Octo fork, and Franka robot infra. Ships scripts for demo collection and reward classifier training. Compute: not stated in the parts read.

**Sirius** — [UT-Austin-RPL/sirius](https://github.com/UT-Austin-RPL/sirius)
- MIT, 67 stars, last push 2023-10-26.
- "Robot Learning on the Job: Human-in-the-Loop Autonomy and Learning During Deployment". Built on robomimic and robosuite.

**AutoEval** — [zhouzypaul/auto_eval](https://github.com/zhouzypaul/auto_eval)
- MIT, 111 stars, last push 2026-03-26.
- Autonomous real-world evaluation on WidowX (interbotix), optional SIMPLER sim. A Slack bot pings a human "when human intervention is required". It is an evaluation system (success detection + resets), not a learner. Signals and compute: not stated in the parts read.

**RoboCopilot**
- GitHub search for "RoboCopilot" returned only unrelated projects with the same name (for example AI coding copilots). No official code was found. — [GitHub search](https://github.com/search?q=RoboCopilot&type=repositories)

**RL-Token-Pi05-open** — [Zhengsw03/RL-Token-Pi05-open](https://github.com/Zhengsw03/RL-Token-Pi05-open)
- Apache-2.0 (README badge and API), 114 stars, last push 2026-10-28.
- "RL Token pipeline for the SO-101 arm": record demos → fine-tune π0.5 (`lerobot-train`, LeRobot 0.6.2 badge) → train RL Token → critical-phase classifier → "online reinforcement learning on the real robot" (actor + critic) → deploy.
- The operator's "y/n judgement provides the reward". Pressing `h` hands control to the leader arm, and "Intervention steps are kept as corrections".
- It says commands were "verified on a single SO-101 cell (two arms and two cameras)".

**so101-rim-grasp** — [Appendix41/so101-rim-grasp](https://github.com/Appendix41/so101-rim-grasp)
- MIT, 1 star, last push 2026-11-24. README is in Chinese.
- SO-101 in Isaac Sim with frozen π0.5 plus two LoRAs. DAgger: the expert labels the states the student actually reaches, and the LoRA is retrained on the merged data.
- Grasp-LoRA training peak memory was "10.76 GiB" on an RTX PRO 5000 Blackwell. Real-robot pick-and-place is still "待测" (to be tested).

**LeRobot fork with SiLRI, HG-DAgger and HIL-SERL** — [nuomizai/lerobot](https://github.com/nuomizai/lerobot)
- Apache-2.0, 4 stars, last push 2026-10-29.
- Description: "A fork of the LeRobot repository that includes online methods such as SiLRI, HG-Dagger, and HIL-SERL". The README is upstream boilerplate; nothing else was verified.

**`imitation` library** — [HumanCompatibleAI/imitation](https://github.com/HumanCompatibleAI/imitation)
- MIT, 1,817 stars, last push 2025-01-07. Description: "Clean PyTorch implementations of imitation and reward learning algorithms". README not read.

**TRANSIC** — [transic-robot/transic](https://github.com/transic-robot/transic)
- MIT, 109 stars, last push 2024-09-05. README not read.

### Inferences
- **SERL and HIL-SERL are better read than run.** Their core ideas (classifier reward, demos plus online data, human interventions) are in LeRobot's PyTorch port (Section 1). For B.L.U.S.H that port is the lower-friction code base. The originals are Franka-bound and would add a second framework (JAX per my prior knowledge, not checked in this pass).
- **ConRFT is bound to Octo and Franka.** It is a HIL-SERL fork for an Octo policy on a real Franka, so it does not fit ACT on SO-101 in MuJoCo. Its consistency-policy fine-tuning idea is the reusable part.
- **AutoEval does not train anything.** It is evaluation infrastructure for a real WidowX. Its pattern (success detector + reset + human ping) is a model for running the real SO-101 unattended later.
- **RL-Token-Pi05-open shows the SO-101 + LeRobot + online RL + human-takeover loop end to end.** It matches B.L.U.S.H's interaction pattern: the teacher takes over and the takeover becomes a correction. But it is built on π0.5, not ACT, so the base model alone needs more than 8 GB to run (openpi table, Section 6). It is a real-robot pipeline; the scripted teacher could stand in for the human `h` key and y/n reward, but that is a port.
- **Sirius is the closest conceptual match to "learn from deployment with a human/teacher taking over".** From my prior knowledge of the paper (not verified in this pass), it re-weights intervention and pre-intervention samples. The code is 2023 robomimic/robosuite, so the idea is the thing to borrow, not the code.

### Gaps
- The VRAM needs of RL-Token-Pi05-open were not stated in the parts read. Its README says the encoder/decoder use a single GPU.
- RoboCopilot: no code found. Status unknown.
- SiLRI (in the nuomizai fork) was not researched further.

---

## 4. Large-scale RL frameworks for VLAs (RLinf, SimpleVLA-RL, VLA-RL, RL4VLA, openpi / Recap and others)

### Takeaway
RLinf is by far the most active and broad framework (5,808 stars, pushed 2026-12-09). It covers PPO, GRPO, SAC, RLPD, DAgger, HG-DAgger, RECAP, RLT, DSRL and SAC-Flow, on π0/π0.5, GR00T, OpenVLA(-OFT), CNN and MLP policies, in ManiSkill, LIBERO, MetaWorld, IsaacLab and RoboTwin plus real Franka. Its SO-101 support is demo collection and π0.5 SFT only. ACT is not listed in its README. The VLA-RL frameworks centre on large VLAs (OpenVLA / OpenVLA-OFT, π0.x, GR00T). RLinf's published speed figures are on A800/H800 GPUs; its smallest recipe (ManiSkill PPO MLP) runs on one GPU. SimpleVLA-RL, RL4VLA, RIPT-VLA and GRAPE state no GPU figures in what I read. No official π*0.6 / Recap code is in openpi.

### Cited Findings
**RLinf** — [RLinf/RLinf](https://github.com/RLinf/RLinf)
- Repo: Apache-2.0, 5,808 stars, last push 2026-12-09.
- Algorithms listed in the README include SAC, RLPD and SAC-Flow, along with PPO and GRPO. Policies listed include "CNN-Policy" and ResNet reward models.
- Timeline of relevant features (all README news items):
  - 2026/03: DAgger for embodied policies.
  - 2026/04: HG-DAgger for real-world Franka, and "RECAP (RL with Experience and Corrections via Advantage-conditioned Policies) for offline advantage-based policy optimization".
  - 2026/07: "RLT for online RL fine-tuning of VLA policies".
  - 2026/02: DSRL for Pi0.
  - 2026/11: "SO-101 joint-space demonstration collection, OpenPI π₀.₅ supervised fine-tuning, and local evaluation".
  - 2026/11: "MuJoCo Warp for batched GPU simulation on five classic locomotion tasks".
  - 2026/10: v0.4 with "real-robot SOTA post-training algorithms (RLT, STEAM, OPD, RTC)".
  - 2026/10: CEL (fleet learning from deployment) announced with "Code will release soon".
- The quick start ("ManiSkill3 PPO MLP training on one GPU") is the smallest documented recipe.
- The reported results (for example π0.5 `water_plant` 78.1% → 98.4%, throughput figures) are the project's own claims.

**SimpleVLA-RL** — [PRIME-RL/SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL)
- MIT, 1,925 stars, last push 2026-01-06 (ICLR 2026).
- Models: OpenVLA, OpenVLA-OFT. Benchmarks: LIBERO, RoboTwin. Built on veRL (FSDP). Uses "Binary (0/1) outcome rewards".

**VLA-RL** — [GuanxingLu/vlarl](https://github.com/GuanxingLu/vlarl)
- Apache-2.0, 467 stars, last push 2025-11-08.
- "Improving OpenVLA-7B with outcome-based multi-task reinforcement learning". Uses vLLM + Ray + FSDP. "Support SERL-style Real-world RL" is an unchecked to-do.

**RL4VLA** — [gen-robot/RL4VLA](https://github.com/gen-robot/RL4VLA)
- MIT, 298 stars, last push 2025-08-25. OpenVLA in ManiSkill, with Octo-Small used for warm-up data.

**RIPT-VLA** — [Ariostgx/ript-vla](https://github.com/Ariostgx/ript-vla)
- No LICENSE file found. 175 stars, last push 2025-06-04. Description: "Interactive Post-Training for Vision-Language-Action Models". README not read.

**GRAPE** — [aiming-lab/GRAPE](https://github.com/aiming-lab/GRAPE)
- MIT, 164 stars, last push 2025-04-06. "Guided-Reinforced Vision-Language-Action Preference Optimization" (ICRA'26). README not read.

**openpi** — [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)
- Apache-2.0, 14,895 stars, last push 2026-08-24.
- The README lists π0, π0-FAST and π0.5 base and fine-tuned checkpoints and supervised fine-tuning on LeRobot-format data. My grep of the README found no RL, Recap or π0.6 code.

**Unofficial Recap reproductions**
- RLinf's RECAP is one (above).
- [Starsshine21/recap](https://github.com/Starsshine21/recap): no licence, 1 star, last push 2026-05-15. Description: "a reproduction of pi0.6 recap algorithm". Not read.

**SmolVLA online RL (third-party)**
- [mturan33/smolvla_flow_rl](https://github.com/mturan33/smolvla_flow_rl): Apache-2.0, 5 stars, last push 2026-10-04. Online RL for SmolVLA's flow-matching head on LIBERO. It makes part of the integration stochastic so a chunk has a log-probability. Sparse terminal reward. Mentions a "consumer GPU".
- [BlackMirean/FlowVLA-RL](https://github.com/BlackMirean/FlowVLA-RL): MIT, 5 stars, last push 2026-08-07. "Online GRPO for SmolVLA's flow-matching action expert on LIBERO". Description only.

**Test-time RL for VLAs**
- [marmotlab/RL2-VLA](https://github.com/marmotlab/RL2-VLA): Apache-2.0, 45 stars, last push 2026-10-20. "Adaptive RL Latent Compositional Steering with Test-Time Scaling for Vision-Language-Action". PI0 via a custom LeRobot copy. Requires a "CUDA-capable GPU (e.g. H100, A6000, RTX5090)".

### Inferences
- **RLinf is the framework to watch if Vinea ever moves from ACT to π0.5 or GR00T.** It already does π0.5 SFT for SO-101, has DAgger, HG-DAgger, RECAP and RLT recipes, and is Apache-2.0.
- **For B.L.U.S.H today it is mostly a mismatch.** ACT is not listed (which is not the same as unsupported, since "CNN-Policy" exists). There is no custom-MuJoCo-env recipe for manipulation. Its scale assumptions (Ray, FSDP, A800/H800 numbers) do not fit a 6 GB laptop or a 4-hour T4.
- **RLinf's RECAP and RLT are the most interesting pieces to read.** RECAP (advantage-conditioned policy from experience and corrections) is conceptually close to "learn from teacher takeovers plus own failures" and could be re-implemented on ACT as an advantage-conditioning input. That is a research project, not a plug-in.
- **The OpenVLA-based frameworks are out of reach.** SimpleVLA-RL, VLA-RL and RL4VLA are built on OpenVLA / OpenVLA-OFT. VLA-RL uses a vLLM + Ray + FSDP launch script with a GPU-count argument. Their compute was not stated in what I read, but a 7B VLA will not train on 6 GB. RIPT-VLA and GRAPE were not read. SimpleVLA-RL's 0/1 outcome reward is easy to produce from B.L.U.S.H's success rule (truss in or partly in the crate); the policy class is the blocker.
- **SmolVLA online-RL repos are the nearest small-VLA path.** They are tiny (5 stars), LIBERO-only, and unproven.

### Gaps
- Per-recipe GPU memory for RLinf's RLT, RECAP and DAgger examples was not checked. The docs pages were not fetched.
- Whether RLinf can wrap an arbitrary Gymnasium MuJoCo env plus a LeRobot ACT policy was not verified.
- No official Physical Intelligence code for π*0.6 / Recap was found in openpi. Other official PI repos were not searched.
- The RIPT-VLA, GRAPE and FlowVLA-RL READMEs were not read.

---

## 5. Failure detectors, success classifiers and verifiers with released code

### Takeaway
Released code exists for FIPER (MIT, NeurIPS 2025: RND on observation embeddings + action-chunk entropy), Sentinel (MIT, runtime monitoring of generative/diffusion policies), V-GPS (value-guided action reranking on Octo, no licence file) and RoboMonkey (MIT, OpenVLA sampling + verifier, tested on 2x RTX 4090). AHA's code could not be located. FIPER's action-chunk entropy idea is the most directly portable to ACT's 100-step chunks. LeRobot's own reward classifier and SARM progress model are the in-stack options.

### Cited Findings
**FIPER** — [learnsyslab/fiper](https://github.com/learnsyslab/fiper)
- MIT, 60 stars, last push 2025-11-03.
- "[NeurIPS 2025] Official code repository for 'Failure Prediction at Runtime for Generative Robot Policies'".
- Methods: "Random Network Distillation for observation embeddings (RND-OE), action chunk entropy (ACE), and numerous baselines".
- Its README also cites a utiasdsl/fiper LICENSE link. Signals: rollouts of the generative policy (calibration on successful runs per the method names; details not read). Compute: not stated. A third-party fork (ljnel/fiper, 0 stars) adds another method.

**Sentinel** — [agiachris/sentinel](https://github.com/agiachris/sentinel)
- MIT, 38 stars, last push 2025-02-06.
- "Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress".
- Releases rollout datasets and diffusion-policy checkpoints ("requires ~82Gb of disk space") and evaluation scripts for sim and a real mobile manipulator. Compute: not stated.

**V-GPS** — [nakamotoo/V-GPS](https://github.com/nakamotoo/V-GPS)
- No LICENSE file found. 60 stars, last push 2025-04-28.
- Trains a "language-conditioned Cal-QL value function" and combines it "with the Octo model for test-time action sampling". Evaluated in SIMPLER, trained on Open X-Embodiment.

**RoboMonkey** — [robomonkey-vla/RoboMonkey](https://github.com/robomonkey-vla/RoboMonkey)
- MIT, 49 stars, last push 2026-04-09.
- "tested on 2×RTX 4090 GPUs". Uses an SGLang-served OpenVLA. SIMPLER environment.

**AHA**
- A GitHub search for the AHA failure-detection VLM returned nothing, and `NVlabs/AHA` has no README at that path. Code location could not be verified.

**In-stack options in LeRobot**
- LeRobot's reward classifier "uses a pretrained vision model" and can output binary success/fail or multi-class. — [hilserl.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hilserl.mdx)
- The SARM reward model gives per-frame normalised progress in [0, 1]. — [sarm.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/sarm.mdx)

### Inferences
- **FIPER's action-chunk entropy needs several sampled chunks.** LeRobot's ACT sets `latent_sample = torch.zeros(...)` outside training ([modeling_act.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/act/modeling_act.py), around line 466), so test-time chunks are deterministic. Using ACE would need sampling z from the prior or another noise source, a small change.
- **Uses in B.L.U.S.H.** A detector would decide when the scripted teacher should take over, replacing a hand-written trigger, and could label failure segments for RA-BC-style down-weighting. In sim the scripted teacher and success rule already give ground truth, so a learned detector matters mainly for the real robot.
- **The verifiers do not port directly.** V-GPS and RoboMonkey rerank sampled actions from generalist VLAs (Octo, OpenVLA). The idea (sample N chunks, pick the best by a learned value or verifier) works with any stochastic policy. Since ACT's test-time latent is zero (above), sampling z from the prior would be needed. The same fact is why DSRL-style noise steering (Section 2) has nothing to steer in ACT as shipped.

### Gaps
- AHA code: not found.
- Whether Sentinel's or FIPER's code accepts LeRobot-format rollouts without conversion was not checked.

---

## 6. Pretrained open models that advertise post-training or self-improvement (GR00T, π0.5, SmolVLA, Octo)

### Takeaway
None of the open base models ships with built-in online or continual learning. GR00T N1.7 and π0/π0.5 support supervised post-training (both readable as LeRobot policies or via LeRobot-format data), and RL for them lives in RLinf. Their documented memory needs (π0.5 LoRA fine-tune > 22.5 GB, inference > 8 GB; GR00T fine-tune 40 GB+, inference 16 GB+) exceed the 6 GB laptop GPU and the 16 GB T4 for training. Octo has had no push since 2024-07-31. SmolVLA is the only one small enough to be plausible, and its online-RL code is third-party and tiny.

### Cited Findings
**GR00T N1.7** — [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)
- Apache-2.0, 8,459 stars, last push 2026-12-08.
- "adaptable through post-training for specific embodiments, tasks and environments". "Inference: 1 GPU with 16 GB+ VRAM". "Fine-tuning: 1 or more GPUs with 40 GB+ VRAM recommended".
- Available in LeRobot as the `groot` policy type. Includes an SO100 demo dataset.
- RL fine-tuning for GR00T N1.5/N1.6/N1.7 is offered by RLinf, not by NVIDIA's repo. — [RLinf README](https://github.com/RLinf/RLinf)

**openpi (π0 / π0.5)** — [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)
- Memory table: "Inference > 8 GB (RTX 4090)", "Fine-Tuning (LoRA) > 22.5 GB", "Fine-Tuning (Full) > 70 GB (A100/H100)".
- Base checkpoints are "pre-trained on 10k+ hours of robot data". Data is converted to LeRobot format for fine-tuning.

**Octo** — [octo-models/octo](https://github.com/octo-models/octo)
- MIT, 1,864 stars, last push 2024-07-31.
- "transformer-based diffusion policies, trained on a diverse mix of 800k robot trajectories". ConRFT and V-GPS build on it (Sections 3 and 5).

**SmolVLA**
- LeRobot lists SmolVLA among RTC-supported policies for DAgger rollouts and among RA-BC-supported policies. — [hil_data_collection.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/hil_data_collection.mdx); [sarm.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/sarm.mdx)
- Its third-party online-RL repos are covered in Section 4.

### Inferences
- **These models are not drop-in "learn from mistakes" options.** In each case, learning from experience means collecting corrections or rollouts and running supervised post-training (DAgger, RA-BC) or an external RL framework (RLinf).
- **Compute rules out GR00T and π0.5 on current hardware.** They cannot be fine-tuned on the 6 GB laptop. π0.5 LoRA (> 22.5 GB) also exceeds a T4 (16 GB), so they would need paid or university GPUs (for example TU/e HPC).
- **SmolVLA is the one model that keeps the "switch base policy" door open.** If B.L.U.S.H ever switched, SmolVLA would unlock LeRobot's RA-BC, RTC DAgger rollouts and flow-policy RL methods (DSRL-style steering, flow GRPO) at a size that might fit Kaggle or Colab. The trade-off is giving up the ACT results already measured.

### Gaps
- SmolVLA's exact fine-tuning VRAM was not checked in this pass.
- Whether π0.5 or GR00T can be fine-tuned with LoRA under 16 GB (T4) with tricks was not verified.
- π*0.6 open weights: none found (only π0, π0-FAST and π0.5 appear in the openpi README).
