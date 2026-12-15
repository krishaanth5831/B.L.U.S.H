#!/usr/bin/env bash
# smoke_v9.sh: a few CPU-only steps of each v9 spec (sim/v9_inputs.py) on a small dataset, then sim/check_v9.py on
# what they saved. It proves the plumbing, not the learning: a training (2 saves), a RESUME from its first save
# (what sim/scripts/gpu_chain.sh does when a unit dies), a cool-down with the running average on, and the checks.
#   bash sim/scripts/smoke_v9.sh            both specs (about 10 minutes on CPU)
#   ONLY=step7 bash sim/scripts/smoke_v9.sh one of them (step5, step7, step6)
# Everything lands in outputs/train/_v9smoke_* (deleted first) and outputs/v9_smoke/. No GPU, no simulator:
# ⚠️ safe to run beside a training (batch 2, one data worker), but run it under a memory cap all the same:
#   systemd-run --user --unit=blush-v9-smoke --collect -p MemoryMax=3200M -p MemorySwapMax=0 bash sim/scripts/smoke_v9.sh
# (its peak measured 2.8 GB on 2026-12-09, in the cool-downs, which keep a running average of the weights).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
DS=${DS:-krish5831/blush_sim_teacher_v8s5_dagger_trial_nobackoff}   # 13 episodes, 5,155 frames, 155 MB (local)
# ⚠️ Since 2026-12-15 (K7's Drive move) the pre-v9, step 5 and step 7 run folders named below are on Google Drive only
# (01 Robotics data (Vinea)/Policies/blush_<run>/<run>_laptop_2026-12-14.tar): unpack them into outputs/train first,
# or pass other folders through the variables.
OLD=${OLD:-outputs/train/act_teacher_v7s5b64_seed2000_cool20k/checkpoints/010000/pretrained_model}  # a pre-v9 save
ONLY=${ONLY:-}
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONPATH=$REPO/sim/plugin
mkdir -p outputs/v9_smoke
[[ -e outputs/v9_offset_stats/${DS//\//__}__chunk100.json ]] || python sim/scripts/train_v9.py --offset-stats "$DS"
COMMON="--dataset.repo_id=$DS --dataset.image_transforms.enable=true --dataset.video_backend=torchcodec \
  --policy.device=cpu --policy.push_to_hub=false --batch_size=2 --accelerator.gradient_accumulation.steps=2 \
  --num_workers=1 --log_freq=1 --wandb.enable=false --seed=2000"
note() { echo; echo "=== $* ==="; }
for pair in "step5 noenv,crop=0.9,clawaug=0,jointnoise=1" "step7 offsets" "step6 nearstalk=3"; do
  name=${pair%% *}; spec=${pair#* }
  [[ -n $ONLY && $ONLY != "$name" ]] && continue
  run=_v9smoke_$name; log=outputs/v9_smoke/$name
  rm -rf outputs/train/$run outputs/train/${run}_cool
  note "$name ($spec): a training of 4 loop steps, saves at 2 and 4"
  probe_n=16; [[ $name == step6 ]] && probe_n=200     # step 6: 400 windows, enough to see the near share (check_v9 probe)
  V9=$spec V9_PROBE=$log.probe.pt V9_PROBE_N=$probe_n python -u sim/scripts/train_v9.py $COMMON --policy.type=act --policy.dropout=0.0 \
    --policy.optimizer_lr=3e-5 --policy.optimizer_lr_backbone=3e-5 --policy.optimizer_weight_decay=1e-4 \
    --steps=4 --save_freq=2 --output_dir=outputs/train/$run --job_name=$run > $log.train.log 2>&1
  grep -a "^v9: " $log.train.log | cut -c1-400
  note "$name: the unit 'dies' after its first save, and is resumed through the wrapper with NO V9 in the environment"
  rm -rf outputs/train/$run/checkpoints/000004
  ln -sfn 000002 outputs/train/$run/checkpoints/last
  python -u sim/scripts/train_v9.py --resume=true \
    --config_path=outputs/train/$run/checkpoints/000002/pretrained_model/train_config.json > $log.resume.log 2>&1
  grep -a "^v9: " $log.resume.log | cut -c1-400
  from=outputs/train/$run/checkpoints/000004/pretrained_model
  note "$name: a cool-down of 4 loop steps from the last save, running average on"
  V9=$spec python -u sim/scripts/train_v9.py $COMMON --policy.path=$from \
    --use_policy_training_preset=false --optimizer.type=adamw --optimizer.lr=3e-5 --optimizer.weight_decay=1e-4 \
    --optimizer.grad_clip_norm=10 --scheduler.type=cosine_decay_with_warmup --scheduler.num_warmup_steps=1 \
    --scheduler.num_decay_steps=2 --scheduler.peak_lr=3e-5 --scheduler.decay_lr=0 --ema.enable=true \
    --steps=4 --save_freq=4 --output_dir=outputs/train/${run}_cool --job_name=${run}_cool > $log.cool.log 2>&1
  grep -a "^v9: " $log.cool.log | cut -c1-400
  note "$name: a start the wrapper must refuse (a cool-down with another spec, and one from a pre-v9 save)"
  other=offsets; [[ $name == step7 ]] && other=noenv
  for bad in "$other $from" "$spec $OLD"; do
    if V9=${bad%% *} python sim/scripts/train_v9.py --policy.path=${bad#* } > $log.refuse.log 2>&1; then
      echo "FAIL a cool-down with V9=${bad%% *} from ${bad#* } was NOT refused"; exit 1
    else echo "PASS refused: $(tail -n 1 $log.refuse.log | cut -c1-200)"; fi
  done
  note "$name: the checks"
  python sim/check_v9.py folders outputs/train/$run
  python sim/check_v9.py folders outputs/train/${run}_cool $from
  python sim/check_v9.py probe $log.probe.pt $from --png outputs/v9_smoke/${name}_pictures
  python sim/check_v9.py replay outputs/train/${run}_cool/checkpoints/000004/pretrained_model_ema
  [[ $name == step6 ]] && python sim/check_v9.py same outputs/train/${run}_cool/checkpoints/000004/pretrained_model_ema
done
if [[ -z $ONLY ]]; then
  note "the test's gate, and the replay on a checkpoint from before v9 (nothing may change for it)"
  python sim/check_v9.py refuse outputs/train/_v9smoke_step5/checkpoints/000004/pretrained_model \
    outputs/train/_v9smoke_step7/checkpoints/000004/pretrained_model "$OLD"
  python sim/check_v9.py replay "$OLD"
  python sim/check_v9.py same "$OLD"
fi
echo; echo "SMOKE DONE: every check above passed"
