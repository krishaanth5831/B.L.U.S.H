#!/usr/bin/env bash
# cooldown_laptop.sh: v8 step 3 (K7 2026-12-02: "do cool down with weight averaging"; on the to-do list since
# 2026-11-29). Continue a finished laptop run for a few thousand updates with the learning rate falling from the
# recipe's 3e-5 to 0 (cosine) and an exponential moving average (EMA) of the weights, on the run's own data. Targets
# the checkpoint-to-checkpoint reshuffling at a constant learning rate (v7: 10k 52, 15k 22, 20k 62/100).
#   sim/scripts/cooldown_laptop.sh <run> <start pretrained_model> <dataset> [updates]
#   EXTRA="--dataset.exclude_episodes=[...]" sim/scripts/cooldown_laptop.sh act_teacher_x_cool \
#       outputs/train/act_teacher_x/checkpoints/040000/pretrained_model krish5831/blush_sim_teacher_v7_s5 5000
# One systemd user unit, blush-<run>; log outputs/train_<run>.log; no test unit (test checkpoints/*/pretrained_model_ema
# with eval_truss.py). The rest of train_laptop.sh's recipe, unchanged: batch 2 x 32 = 64 per update, full precision,
# picture augmentation on, weight decay 1e-4, gradient clip 10, seed 1000, the decoder cache sized to the dataset.
# ⚠️ lerobot's policy preset replaces any --scheduler with ACT's (none) unless --use_policy_training_preset=false
#   (configs/train.py validate), so the optimizer is spelled out: AdamW 3e-5 on every weight (lerobot then puts all
#   weights in one group; the recipe gives the backbone 3e-5 too), weight decay 1e-4 (AdamWConfig's default is 1e-2),
#   clip 10 (its default; ACT's preset uses it too).
# ⚠️ The weights are saved twice per checkpoint: pretrained_model = the live weights, pretrained_model_ema = the
#   average (lerobot_train.py save). Test the _ema folder.
# ⚠️ The scheduler steps once per LOOP step, not per update (smoke run 2026-12-02, 10 updates = 20 loop steps with 10
#   scheduler steps: the rate was 0 from loop step 10 on, i.e. after only 5 updates). So DECAY defaults to STEPS (= the
#   updates x ACCUM): with DECAY = the updates, the second half of a cool-down would run at a rate of 0.
# EMA: lerobot's defaults (diffusers' warmup, decay 1 - (1 + t)^-0.75, at most 0.9999: about 0.998 after 5k updates,
#   an average over the last ~600 updates; the reference implementation's settings, unverified for ACT).
set -euo pipefail
RUN=${1:?run name}; FROM=${2:?the pretrained_model folder to start from}; DS=${3:?dataset repo id}
UPDATES=${4:-5000}
ACCUM=${ACCUM:-2}; BATCH=${BATCH:-32}; WORKERS=${WORKERS:-4}   # train_laptop.sh's
# ⚠️ The decoder cache holds every video file of the dataset (train_laptop.sh's header: a smaller one makes the
# memory grow ~0.33 MB per loop step; 3.2 MB per open decoder per worker, capped at DECODER_GB over all workers).
NVID=$({ find "$HOME/.cache/huggingface/lerobot/$DS/videos" -name '*.mp4' 2>/dev/null || true; } | wc -l)
DECODER_GB=${DECODER_GB:-4}
CAP=$(( DECODER_GB * 1000 * 10 / (32 * WORKERS) ))
if [[ -z ${DECODERS:-} ]]; then
  if (( NVID == 0 )); then DECODERS=100; echo "⚠️ no videos found for $DS under ~/.cache/huggingface/lerobot: decoder cache 100 (lerobot's default)"
  elif (( NVID + 4 > CAP )); then DECODERS=$CAP; echo "⚠️ $NVID video files, decoder cache capped at $CAP per worker: memory will grow, resume every ~20k loop steps"
  else DECODERS=$(( NVID + 4 )); fi
fi
STEPS=$((UPDATES * ACCUM))
DECAY=${DECAY:-$STEPS}               # scheduler steps until the rate is 0: one per loop step (see the header)
SAVE=${SAVE:-$((1000 * ACCUM))}      # a checkpoint (live + EMA) every 1k updates
LOGF=${LOGF:-200}
# v9 stage A, step 3 (2026-12-08): two switches, both off by default so the 12-02 cool-down is unchanged.
# WARMUP = scheduler (LOOP) steps of linear warm-up from ~0 to 3e-5 before the decay. A cool-down starts with an
#   empty optimizer memory, and Adam's first updates then move every weight by about the full rate (its step is
#   rate x sign(gradient) until the averages fill): the 12-02 run's first logged loss was 0.103 against 0.079 at
#   the end of the run it continued. A short warm-up lets the averages fill while the steps are still tiny.
# EMA_DECAY = a constant decay for the weight average (lerobot --ema.decay; one EMA step per UPDATE, lerobot_train.py
#   L758): 0.999 averages over about the last 1,000 updates. Unset = lerobot's warm-up schedule (about the last 600
#   updates after 5k).
WARMUP=${WARMUP:-0}; EMA_DECAY=${EMA_DECAY:-}
# LR = the rate the cool-down starts from (after the warm-up) and the optimizer's rate. 3e-5 = the recipe's, so the
# default changes nothing. Added 2026-12-09 for the v9 rate experiments: a training run at another rate cools down
# from that rate (outputs/notes/2026-12-09_v9_rates/README.md). A different batch order goes in through
# EXTRA="--seed=N" (lerobot's default seed is 1000, which every cool-down before 2026-12-09 used).
LR=${LR:-3e-5}
EXTRA=${EXTRA:-}; EXTRA_Q=""; for w in $EXTRA; do EXTRA_Q+=" $(printf '%q' "$w")"; done
REPO=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${WORK:-$REPO}                  # where outputs/ lives and lerobot-train runs (train_laptop.sh's note on WORK)
# V9 = the v9 spec of the run this cool-down continues (train_laptop.sh's note; sim/v9_inputs.py). ⚠️ A cool-down
# is a training: it needs the SAME changes as the run it starts from (lerobot would otherwise put the dataset's
# own statistics and augmentation back without a word), so a v9 save is refused without its spec, and
# sim/scripts/train_v9.py refuses a spec that differs from the starting folder's marker.
V9=${V9:-}
TRAIN=lerobot-train; [[ -n $V9 ]] && TRAIN="env V9=$V9 python -u $REPO/sim/scripts/train_v9.py"
[[ -e $FROM/blush_v9.json && -z $V9 ]] && { echo "⚠️ $FROM is a v9 save (blush_v9.json): pass its spec as V9=..."; exit 1; }
U=blush-$(echo "$RUN" | tr '_' '-')
ENV="source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4"
[[ -e $WORK/outputs/train/$RUN ]] && { echo "$WORK/outputs/train/$RUN exists"; exit 1; }
echo "decoder cache: $DECODERS per data worker ($NVID video files in $DS)"
[[ -e $FROM/model.safetensors ]] || { echo "no model.safetensors in $FROM"; exit 1; }
systemd-run --user --unit="$U" --collect -q -p MemoryMax=12G -p MemorySwapMax=0 \
  systemd-inhibit --what=sleep:idle:handle-lid-switch --why="B.L.U.S.H cool-down $RUN" \
  bash -c "$ENV && cd $WORK && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$REPO/sim/plugin \
    LEROBOT_VIDEO_DECODER_CACHE_SIZE=$DECODERS && $TRAIN \
    --policy.path=$FROM --policy.device=cuda --policy.push_to_hub=false \
    --dataset.repo_id=$DS --dataset.image_transforms.enable=true --dataset.video_backend=torchcodec \
    --use_policy_training_preset=false --optimizer.type=adamw --optimizer.lr=$LR --optimizer.weight_decay=1e-4 \
    --optimizer.grad_clip_norm=10 --scheduler.type=cosine_decay_with_warmup --scheduler.num_warmup_steps=$WARMUP \
    --scheduler.num_decay_steps=$DECAY --scheduler.peak_lr=$LR --scheduler.decay_lr=0 --ema.enable=true${EMA_DECAY:+ --ema.decay=$EMA_DECAY} \
    --batch_size=$BATCH --accelerator.gradient_accumulation.steps=$ACCUM --num_workers=$WORKERS \
    --steps=$STEPS --save_freq=$SAVE --log_freq=$LOGF --wandb.enable=false \
    --output_dir=outputs/train/$RUN --job_name=$RUN$EXTRA_Q > outputs/train_$RUN.log 2>&1"
echo "started $U: $UPDATES updates = $STEPS loop steps from $FROM, rate $LR -> 0 over $DECAY scheduler steps (warm-up $WARMUP), EMA on${EMA_DECAY:+ (constant $EMA_DECAY)}${V9:+, V9=$V9}"
