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
# ⚠️ MEMORY GROWS ALL RUN LONG: plan a resume every ~20k loop steps. The training's memory (cgroup memory.stat
# anon) keeps rising, and the size of lerobot's video decoder cache (LEROBOT_VIDEO_DECODER_CACHE_SIZE, decoders kept
# open per data worker; video_utils.py, pin 5aa74557; lerobot's default 100) shows no effect on that:
#   100 decoders: act_teacher_v7s5b64 killed by MemoryMax 12G at loop step 28,456 (2026-12-01 08:32)
#    50 decoders: act_teacher_v7nobackoff_s5b64 killed at loop step 25,244 (2026-12-02 17:40)
#    20 decoders: its resume: 7.46 GB at loop 26,537 -> 8.84 GB at 30,700 (2026-12-02 18:45-19:18) = 0.33 MB per
#                 loop step; from the ~5 GB that line starts at, 12G is reached after ~23k loop steps
# So one process lasts 23-28k loop steps under 12G and a 40k run needs a resume from a checkpoint on the way
# (--resume=true --config_path=<ckpt>/pretrained_model/train_config.json: same data order, optimizer and step). Both
# runs above were resumed from 020000 after the kill; the second again from 030000 by hand before it got there
# (outputs/notes/2026-12-02_v8_step1/restart_from_030000.sh). Cause not found (2026-12-02): at 19:18 the 4 data
# workers held ~2.2 GB each with ~50 threads each, the main process 3.4 GB. 20 stays the default: it was not shown
# to cost speed (1.97 loop steps/s, as with 50).
DECODERS=${DECODERS:-20}
# EXTRA: more lerobot-train arguments, each word quoted for the unit's bash -c (v8 step 1, 2026-12-02:
#   EXTRA="--dataset.exclude_episodes=[...]" from sim/scripts/v7_backoff_rescues.py). WATCH=0: no test unit (dry runs).
EXTRA=${EXTRA:-}; WATCH=${WATCH:-1}
EXTRA_Q=""; for w in $EXTRA; do EXTRA_Q+=" $(printf '%q' "$w")"; done
STEPS=$((UPDATES * ACCUM)); SAVE=$((5000 * ACCUM))   # a checkpoint every 5k updates, as v6b64
REPO=$(cd "$(dirname "$0")/../.." && pwd)
U=blush-$(echo "$RUN" | tr '_' '-')
ENV="source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4"   # MuJoCo 4.0.1 (K7 2026-11-21)
[[ -e $REPO/outputs/train/$RUN ]] && { echo "$REPO/outputs/train/$RUN exists"; exit 1; }
systemd-run --user --unit="$U" --collect -q -p MemoryMax=12G -p MemorySwapMax=0 \
  systemd-inhibit --what=sleep:idle:handle-lid-switch --why="B.L.U.S.H training $RUN" \
  bash -c "$ENV && cd $REPO && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    LEROBOT_VIDEO_DECODER_CACHE_SIZE=$DECODERS && lerobot-train \
    --dataset.repo_id=$DS --dataset.image_transforms.enable=true --dataset.video_backend=torchcodec \
    --policy.type=act --policy.device=cuda --policy.dropout=0.0 --policy.push_to_hub=false \
    --policy.optimizer_lr=3e-5 --policy.optimizer_lr_backbone=3e-5 --policy.optimizer_weight_decay=1e-4 \
    --batch_size=$BATCH --accelerator.gradient_accumulation.steps=$ACCUM --num_workers=$WORKERS \
    --steps=$STEPS --save_freq=$SAVE --log_freq=200 --wandb.enable=false \
    --output_dir=outputs/train/$RUN --job_name=$RUN$EXTRA_Q > outputs/train_$RUN.log 2>&1"
[[ $WATCH == 1 ]] || { echo "started $U ($UPDATES updates = $STEPS loop steps), no test unit (WATCH=0)"; exit 0; }
# The test settings of every v6b64 score (the 57/100 of 20k): heldout_v5's 100 scenes, the policy looks every 100
# frames, world crate23, rig base, both guards. --img-scale gives the policy the pictures it was trained on.
ARGS="--headless --no-dr --no-yolo --n-action-steps 100 --world crate23 --layout-rig base --start-guard --clip-actions \
--seeds-from heldout_v5.jsonl --scenes 100${SCALE:+ --img-scale $SCALE}"
systemd-run --user --unit="$U-alone" --collect -q -p MemoryMax=7G -p MemorySwapMax=0 \
  bash -c "$ENV && cd $REPO/sim && export MUJOCO_GL=egl OMP_NUM_THREADS=2 && python -u pick_checkpoint.py \
    $REPO/outputs/train/$RUN --watch --from-step $((FROM * ACCUM)) --until $STEPS -- $ARGS \
    > $REPO/outputs/watch_${RUN}_alone.log 2>&1"
echo "started $U ($UPDATES updates = $STEPS loop steps) and $U-alone (tests from update $FROM); logs in $REPO/outputs/"
