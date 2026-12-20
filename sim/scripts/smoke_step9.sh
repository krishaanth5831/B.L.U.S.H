#!/usr/bin/env bash
# smoke_step9.sh: step 9's outcome mark (sim/v9_inputs.py token outcome=D, train_v9.py hook 5) on a small dataset,
# CPU only, modelled on smoke_v9.sh: a training of 4 loop steps with the step 9 spec (2 saves), a RESUME from its
# first save with no V9 in the environment, a cool-down with the running average on, the starts the wrapper must
# refuse, then sim/check_v9.py and sim/rollouts.py on what they saved, and the switch-off checks on the checkpoints
# from before step 9 (nothing may change for them). It proves the plumbing, not the learning.
#   bash sim/scripts/smoke_step9.sh
# ⚠️ The marks are MADE UP (even episodes good, odd bad): the smoke writes them to the dataset's mark file
# outputs/v9_outcome/<user>__<name>.jsonl with an "about" row saying so, and stops if a mark file of another origin
# is there. Everything else lands in outputs/train/_v9smoke_step9* (deleted first) and outputs/v9_smoke/step9*.
# No GPU, no simulator. Safe beside a training (batch 2, one data worker), but run it under a memory cap all the same:
#   systemd-run --user --unit=blush-step9-smoke --collect -p MemoryMax=3200M -p MemorySwapMax=0 bash sim/scripts/smoke_step9.sh
# (smoke_v9.sh's peak measured 2.8 GB on 2026-12-09; this one is not measured yet: written 2026-12-14, not run).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
DS=${DS:-krish5831/blush_sim_teacher_v8s5_dagger_trial_nobackoff}   # 13 episodes, 5,155 frames, 155 MB (local)
# ⚠️ Since 2026-12-15 (K7's Drive move) the pre-v9, step 5 and step 7 run folders named below are on Google Drive only
# (01 Robotics data (Vinea)/Policies/blush_<run>/<run>_laptop_2026-12-14.tar): unpack them into outputs/train first,
# or pass other folders through the variables.
OLD=${OLD:-outputs/train/act_teacher_v7s5b64_seed2000_cool20k/checkpoints/010000/pretrained_model}  # a pre-v9 save
# the best policy since 2026-12-14 (step 6, final weights; K7: "this will be our best policy now"): marker nearstalk=3
BEST=${BEST:-outputs/train/act_teacher_v9s5b64_step6_seed2000_cool20k/checkpoints/010000/pretrained_model}
STEP5=${STEP5:-outputs/train/act_teacher_v7s5b64_step5_seed2000_cool20k/checkpoints/010000/pretrained_model}
STEP7=${STEP7:-outputs/train/act_teacher_v7s5b64_step7_seed2000_cool20k/checkpoints/010000/pretrained_model}
SPEC="nearstalk=3,outcome=0.3"          # step 9's proposed spec (outputs/notes/2026-12-14_v9_step9/README.md)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONPATH=$REPO/sim/plugin
mkdir -p outputs/v9_smoke
run=_v9smoke_step9; log=outputs/v9_smoke/step9
LAB=outputs/v9_outcome/${DS//\//__}.jsonl
ABOUT="made up by sim/scripts/smoke_step9.sh: even episodes good, odd bad; NOT outcomes, for the plumbing only"
COMMON="--dataset.repo_id=$DS --dataset.image_transforms.enable=true --dataset.video_backend=torchcodec \
  --policy.device=cpu --policy.push_to_hub=false --batch_size=2 --accelerator.gradient_accumulation.steps=2 \
  --num_workers=1 --log_freq=1 --wandb.enable=false --seed=2000"
COOL="--use_policy_training_preset=false --optimizer.type=adamw --optimizer.lr=3e-5 --optimizer.weight_decay=1e-4 \
  --optimizer.grad_clip_norm=10 --scheduler.type=cosine_decay_with_warmup --scheduler.num_warmup_steps=1 \
  --scheduler.num_decay_steps=2 --scheduler.peak_lr=3e-5 --scheduler.decay_lr=0 --ema.enable=true --steps=4 --save_freq=4"
note() { echo; echo "=== $* ==="; }
# a start that must be refused: $1 = a text its log must hold, $2 = the log, the rest = the command
refused() {
  local want=$1 out=$2; shift 2
  if "$@" > "$out" 2>&1; then echo "FAIL NOT refused: $*"; exit 1; fi
  if grep -aqF -- "$want" "$out"; then echo "PASS refused: $(grep -aF -- "$want" "$out" | tail -n 1 | cut -c1-200)"
  else echo "FAIL refused, but not for the expected reason ($want): $(tail -n 1 "$out" | cut -c1-200)"; exit 1; fi
}

note "the made-up marks for $DS"
python - "$DS" "$LAB" "$ABOUT" <<'EOF'
import json, pathlib, sys
from lerobot.utils.constants import HF_LEROBOT_HOME
ds, lab, about = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
n = json.loads((HF_LEROBOT_HOME / ds / "meta/info.json").read_text())["total_episodes"]
if lab.exists() and json.loads(lab.read_text().splitlines()[0]).get("about") != about:
    sys.exit(f"⚠️ {lab} exists and is not the smoke's own: stopping (nothing was changed)")
lab.parent.mkdir(parents=True, exist_ok=True)
rows = [{"about": about}] + [{"episode": e, "label": "good" if e % 2 == 0 else "bad", "source": "smoke"}
                             for e in range(n)]
lab.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{lab}: {n} made-up marks ({sum(e % 2 == 0 for e in range(n))} good)")
EOF
cp "$LAB" "$log.marks.keep"
trap 'cp "$log.marks.keep" "$LAB"' EXIT                 # the refusal below changes the file: always put it back

rm -rf outputs/train/$run outputs/train/${run}_cool outputs/train/${run}_refuse
note "step9 ($SPEC): a training of 4 loop steps, saves at 2 and 4"
# 200 batches = 400 windows: enough to see the near share and the dropped share of the marks (check_v9 probe)
V9=$SPEC V9_PROBE=$log.probe.pt V9_PROBE_N=200 python -u sim/scripts/train_v9.py $COMMON --policy.type=act \
  --policy.dropout=0.0 --policy.optimizer_lr=3e-5 --policy.optimizer_lr_backbone=3e-5 \
  --policy.optimizer_weight_decay=1e-4 --steps=4 --save_freq=2 --output_dir=outputs/train/$run --job_name=$run \
  > $log.train.log 2>&1
grep -a "^v9: " $log.train.log | cut -c1-400
note "step9: the unit 'dies' after its first save, and is resumed through the wrapper with NO V9 in the environment"
rm -rf outputs/train/$run/checkpoints/000004
ln -sfn 000002 outputs/train/$run/checkpoints/last
python -u sim/scripts/train_v9.py --resume=true \
  --config_path=outputs/train/$run/checkpoints/000002/pretrained_model/train_config.json > $log.resume.log 2>&1
grep -a "^v9: " $log.resume.log | cut -c1-400
from=outputs/train/$run/checkpoints/000004/pretrained_model
note "step9: a cool-down of 4 loop steps from the last save, running average on"
V9=$SPEC python -u sim/scripts/train_v9.py $COMMON --policy.path=$from $COOL \
  --output_dir=outputs/train/${run}_cool --job_name=${run}_cool > $log.cool.log 2>&1
grep -a "^v9: " $log.cool.log | cut -c1-400

note "step9: starts the wrapper must refuse"
refused "must carry that folder's v9 settings" $log.refuse.log \
  env V9=nearstalk=3 python sim/scripts/train_v9.py --policy.path=$from          # the mark left out of a cool-down
refused "must carry that folder's v9 settings" $log.refuse.log \
  env V9=$SPEC python sim/scripts/train_v9.py --policy.path=$OLD                 # a cool-down from a pre-v9 save
python - "$LAB" <<'EOF'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
for r in rows:
    if r.get("episode") == 0:
        r["label"] = "bad" if r["label"] == "good" else "good"
p.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{p}: episode 0's mark flipped for the next refusal (put back after it)")
EOF
refused "is not the mark file" $log.refuse.log \
  env V9=$SPEC python sim/scripts/train_v9.py $COMMON --policy.path=$from $COOL \
  --output_dir=outputs/train/${run}_refuse --job_name=${run}_refuse              # the marks changed under a cool-down
rm -rf outputs/train/${run}_refuse
mv "$LAB" "$LAB.away"
refused "no marks for" $log.refuse.log \
  env V9=$SPEC python sim/scripts/train_v9.py $COMMON --policy.type=act --steps=4 --save_freq=2 \
  --output_dir=outputs/train/${run}_refuse --job_name=${run}_refuse              # a fresh start without a mark file
rm -rf outputs/train/${run}_refuse "$LAB.away"
cp "$log.marks.keep" "$LAB"

note "step9: the checks"
python sim/check_v9.py folders outputs/train/$run
python sim/check_v9.py folders outputs/train/${run}_cool $from
python sim/check_v9.py probe $log.probe.pt $from --png outputs/v9_smoke/step9_pictures
python sim/check_v9.py replay outputs/train/${run}_cool/checkpoints/000004/pretrained_model_ema
python sim/check_v9.py outcome outputs/train/${run}_cool/checkpoints/000004/pretrained_model_ema --old "$BEST"
python sim/check_v9.py outcome outputs/train/${run}_cool/checkpoints/000004/pretrained_model_ema --old "$OLD"
note "step9: the test's own refusals (eval_truss.py exits after loading the policy on CPU, before any scene)"
refused "was not trained with the outcome mark" $log.refuse.log \
  python sim/eval_truss.py "$BEST" --headless --outcome-label bad          # the flag on a checkpoint without the mark
refused "not built with ['--inference-delay']" $log.refuse.log \
  python sim/eval_truss.py outputs/train/${run}_cool/checkpoints/000004/pretrained_model_ema --headless \
  --inference-delay 3                                                      # plan_exec would drop the mark
note "the switches off: nothing changed for the checkpoints from before step 9"
python sim/check_v9.py unit
python sim/rollouts.py unit
python sim/check_v9.py same "$OLD"
python sim/check_v9.py same "$BEST"
python sim/check_v9.py refuse "$STEP5" "$STEP7" "$OLD"
python sim/check_v9.py replay "$OLD"
echo; echo "SMOKE DONE: every check above passed"
