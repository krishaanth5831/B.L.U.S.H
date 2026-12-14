#!/usr/bin/env bash
# train_laptop.sh: the Colab ACT recipe of act_teacher_v6b64 (sim/colab_train_act_v6.ipynb, cell 3) on the laptop's
# GPU, plus a 100-scene policy-only test of every checkpoint as it lands (pick_checkpoint.py --watch).
# K7 2026-11-30: "we will try training on downsampled video and if it doesn't work then we will switch back to full size
# videos", then chose the laptop route for v7 at 320x240 (Colab's free machines have 2 CPU cores).
#   sim/scripts/train_laptop.sh <run> <dataset> [updates] [img-scale] [first tested update]
#   sim/scripts/train_laptop.sh act_teacher_v7s5b64 krish5831/blush_sim_teacher_v7_s5 20000 0.5 10000
# Starts two systemd user units (they survive a Claude Code restart; the laptop doesn't sleep while training, even
# with the lid closed):
#   blush-<run>        training on the GPU (log outputs/train_<run>.log)
#   blush-<run>-alone  the tests, on the GPU next to it (log outputs/watch_<run>_alone.log; outputs/eval/<run>_*)
#
# The same recipe as v6b64: ACT defaults (chunk 100, the preset AdamW with no scheduler), learning rate 3e-5 for every
# weight, weight decay 1e-4, dropout 0, lerobot's picture augmentation on, full precision, seed 1000 (the default),
# 64 samples per update. ⚠️ Only the batch is split: 64 doesn't fit the laptop's GPU at 320x240 (RTX 1000 Ada, 6 GB;
# measured 2026-11-30: 32 fits at 4.2 GB, 40 and more run out of memory, bf16 saves no memory), so lerobot adds up two
# steps of 32 before each update (--accelerator.gradient_accumulation.steps=2: the gradient is clipped and the optimizer
# steps only on the summed gradient, lerobot_train.py update_policy). ACT's backbone uses FrozenBatchNorm2d
# (modeling_act.py), so nothing in the network depends on how the 64 are split.
# ⚠️ lerobot counts LOOP steps (one per 32 samples): --steps, --save_freq and the checkpoint names are 2x the updates.
# Checkpoint 040000 = 20k updates = v6b64's 20k.
# Speed (measured 2026-11-30 on one 23-episode part at 320x240): 0.58 s per loop step in full precision, so 20k updates
# ~6.5 h. The tests: one 100-scene test took ~1 h (the 20k half-resolution test, 2026-11-30).
# RAM (K7 2026-11-18): training up to 12 GB (step 3 peaked at 8.4 GB) + the test 7 GB; keep 8 GB free for K7.
set -euo pipefail
RUN=${1:?run name, e.g. act_teacher_v7s5b64}; DS=${2:?dataset, e.g. krish5831/blush_sim_teacher_v7_s5}
UPDATES=${3:-20000}; SCALE=${4:-}; FROM=${5:-10000}
ACCUM=${ACCUM:-2}                    # 2 x 32 = v6b64's 64 per update (see the header)
BATCH=${BATCH:-32}                   # the largest that fits at 320x240 (measured 2026-11-30)
WORKERS=${WORKERS:-4}                # 4 kept the GPU fed at 320x240 (data_s 0.003, 2026-11-30 benchmark)
# ⚠️ THE VIDEO DECODER CACHE MUST HOLD EVERY VIDEO FILE OF THE DATASET, or the training's memory grows all run long.
# lerobot keeps LEROBOT_VIDEO_DECODER_CACHE_SIZE decoders open per data worker (video_utils.py, pin 5aa74557; its
# default 100) and makes a new one for every frame from a file that is not among them. Each decoder made and dropped
# leaves ~3.5-4 kB behind (torchcodec 0.11.1). Measured 2026-12-02 on v7_s5's 196 video files, one process
# (outputs/notes/2026-12-02_v8_step1/decoder_mem.py): cache of 1: +61 MB over 16,000 frames and still rising; cache
# of 20: +99 MB; cache of 400 (all 196 stay open): flat over 24,000 frames, and 2.6 instead of 6.2 ms per frame.
# What it did to the trainings (cgroup memory.stat anon, MemoryMax 12G):
#   100 decoders: act_teacher_v7s5b64 killed at loop step 28,456 (2026-12-01 08:32)
#    50 decoders: act_teacher_v7nobackoff_s5b64 killed at loop step 25,244 (2026-12-02 17:40)
#    20 decoders: its resume: 7.46 GB at loop 26,537 -> 8.84 GB at 30,700 = 0.33 MB per loop step (86 of a step's 96
#                 frames need a new decoder); stopped by hand and resumed again from 030000
# So DECODERS defaults to the dataset's number of video files + 4. An open decoder costs 3.2 MB (196 open: +623 MB,
# the same measurement), so v7_s5 = ~0.65 GB per worker, 2.6 GB for 4, once, instead of 3.3 GB more every 10k loop
# steps. ⚠️ Capped at DECODER_GB (4 GB over all workers: a guess that leaves the 12G room): a dataset with more files
# than that gets a smaller cache and a warning, and then one process lasts only 23-28k loop steps under 12G: resume
# from a checkpoint on the way (--resume=true --config_path=<ckpt>/pretrained_model/train_config.json: same data
# order, optimizer and step). ⚠️ Not yet seen over a whole training: the first run with it is step 3's cool-down
# (2026-12-02); the main process grew ~0.05 MB per loop step by itself (3.42 GB after 10.7k steps, 2.89 GB at start).
NVID=$({ find "$HOME/.cache/huggingface/lerobot/$DS/videos" -name '*.mp4' 2>/dev/null || true; } | wc -l)
DECODER_GB=${DECODER_GB:-4}
CAP=$(( DECODER_GB * 1000 * 10 / (32 * WORKERS) ))           # 3.2 MB per open decoder, per worker
if [[ -z ${DECODERS:-} ]]; then
  if (( NVID == 0 )); then DECODERS=100; echo "⚠️ no videos found for $DS under ~/.cache/huggingface/lerobot: decoder cache 100 (lerobot's default)"
  elif (( NVID + 4 > CAP )); then DECODERS=$CAP; echo "⚠️ $NVID video files, decoder cache capped at $CAP per worker: memory will grow, resume every ~20k loop steps"
  else DECODERS=$(( NVID + 4 )); fi
fi
# EXTRA: more lerobot-train arguments, each word quoted for the unit's bash -c (v8 step 1, 2026-12-02:
#   EXTRA="--dataset.exclude_episodes=[...]" from sim/scripts/v7_backoff_rescues.py). WATCH=0: no test unit (dry runs).
EXTRA=${EXTRA:-}; WATCH=${WATCH:-1}
EXTRA_Q=""; for w in $EXTRA; do EXTRA_Q+=" $(printf '%q' "$w")"; done
STEPS=$((UPDATES * ACCUM))
# A checkpoint every 5k updates, as v6b64. SAVE (LOOP steps) overrides it: the v9 stage A seed repeat (2026-12-08)
# saves every 1k updates (SAVE=2000), because checkpoints 1k updates apart scored 69-128 of 200 on the Kaggle v7
# run, so one checkpoint alone says little. A different seed goes in through EXTRA="--seed=N".
SAVE=${SAVE:-$((5000 * ACCUM))}
# LR = the learning rate of every weight (backbone included, as the recipe has it). 3e-5 = v6b64's and v7's value, so
# the default changes nothing. Added 2026-12-09 for the v9 rate experiments (K7: "lets experiment with higher
# learning rates"): outputs/notes/2026-12-09_v9_rates/README.md. ⚠️ No warm-up here (ACT's preset has no scheduler).
LR=${LR:-3e-5}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
# WORK = the checkout whose outputs/ the run is written to and where lerobot-train runs. The same as REPO unless
# this script is started from a frozen copy of the repo (sim/scripts/gpu_chain.sh, 2026-12-09), which has no outputs/.
WORK=${WORK:-$REPO}
# V9 = the v9 changes to the policy's inputs and labels, a spec that sim/v9_inputs.py describes
# ("noenv,crop=0.9,clawaug=0,jointnoise=1" = step 5, "offsets" = step 7; K7 2026-12-09: "yea do step 5, 6, 7").
# Set: the training runs through sim/scripts/train_v9.py, which wraps lerobot's own train() and marks every save.
# Unset: lerobot-train, and the command below is character for character what it was before.
# ⚠️ With WATCH=1 the test unit below plays 100 actions per plan; an "offsets" run is read at 50 (the plan's
# 30 to 50), so start those with WATCH=0 and test them through sim/scripts/gpu_chain.sh.
V9=${V9:-}
TRAIN=lerobot-train; [[ -n $V9 ]] && TRAIN="env V9=$V9 python -u $REPO/sim/scripts/train_v9.py"
U=blush-$(echo "$RUN" | tr '_' '-')
ENV="source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4"   # MuJoCo 4.0.1 (K7 2026-11-21)
[[ -e $WORK/outputs/train/$RUN ]] && { echo "$WORK/outputs/train/$RUN exists"; exit 1; }
echo "decoder cache: $DECODERS per data worker ($NVID video files in $DS)"
systemd-run --user --unit="$U" --collect -q -p MemoryMax=12G -p MemorySwapMax=0 \
  systemd-inhibit --what=sleep:idle:handle-lid-switch --why="B.L.U.S.H training $RUN" \
  bash -c "$ENV && cd $WORK && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$REPO/sim/plugin \
    LEROBOT_VIDEO_DECODER_CACHE_SIZE=$DECODERS && $TRAIN \
    --dataset.repo_id=$DS --dataset.image_transforms.enable=true --dataset.video_backend=torchcodec \
    --policy.type=act --policy.device=cuda --policy.dropout=0.0 --policy.push_to_hub=false \
    --policy.optimizer_lr=$LR --policy.optimizer_lr_backbone=$LR --policy.optimizer_weight_decay=1e-4 \
    --batch_size=$BATCH --accelerator.gradient_accumulation.steps=$ACCUM --num_workers=$WORKERS \
    --steps=$STEPS --save_freq=$SAVE --log_freq=200 --wandb.enable=false \
    --output_dir=outputs/train/$RUN --job_name=$RUN$EXTRA_Q > outputs/train_$RUN.log 2>&1"
[[ $WATCH == 1 ]] || { echo "started $U ($UPDATES updates = $STEPS loop steps, rate $LR${V9:+, V9=$V9}), no test unit (WATCH=0)"; exit 0; }
# The test settings of every v6b64 score (the 57/100 of 20k): heldout_v5's 100 scenes, the policy looks every 100
# frames, world crate23, rig base, both guards. --img-scale gives the policy the pictures it was trained on.
ARGS="--headless --no-dr --no-yolo --n-action-steps 100 --world crate23 --layout-rig base --start-guard --clip-actions \
--seeds-from heldout_v5.jsonl --scenes 100${SCALE:+ --img-scale $SCALE}"
systemd-run --user --unit="$U-alone" --collect -q -p MemoryMax=7G -p MemorySwapMax=0 \
  bash -c "$ENV && cd $REPO/sim && export MUJOCO_GL=egl OMP_NUM_THREADS=2 && python -u pick_checkpoint.py \
    $WORK/outputs/train/$RUN --watch --from-step $((FROM * ACCUM)) --until $STEPS -- $ARGS \
    > $WORK/outputs/watch_${RUN}_alone.log 2>&1"
echo "started $U ($UPDATES updates = $STEPS loop steps) and $U-alone (tests from update $FROM); logs in $WORK/outputs/"
