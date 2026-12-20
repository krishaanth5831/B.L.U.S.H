#!/usr/bin/env bash
# gpu_chain.sh: ONE self-running chain that owns the laptop's GPU and the simulator job slots for days. Trainings
# and cool-downs run one after the other; 200-scene tests run in the slots beside them. Written 2026-12-09 for the
# v9 rate experiments and steps 5-7 (K7: "lets experiment with higher learning rates", "do step 5, 6, 7"), after
# two queues sharing one slot cost an out-of-memory crash on 2026-12-02. Rules it keeps (K7's):
#   - at most 3 simulator jobs at once, and only ONE beside a training (WIDTH below);
#   - a training gets 12 GB, a test 7 GB, as systemd units with MemoryMax (set by the scripts it calls).
#   sim/scripts/gpu_chain.sh <queue file>
# ⚠️ Start it OUTSIDE the sandbox as its own user unit, FROM A FROZEN COPY of the repo (a `git archive` of one
# commit under <main checkout>/outputs/queue_tree/<commit>/), with WORK pointing at the main checkout. Every job
# then imports that copy, so files edited in the main checkout while the chain runs cannot reach a queued job:
#   WORK=<main> systemd-run --user --unit=blush-gpu-chain --collect -q \
#     bash -c "WORK=<main> bash <main>/outputs/queue_tree/<commit>/sim/scripts/gpu_chain.sh <queue> >> <log> 2>&1"
# New code reaches the chain only through a `tree <commit>` line, at a job boundary.
#
# The queue file is read top to bottom, one line at a time, and re-read whenever the chain needs its next line, so
# lines may be APPENDED while it runs. ⚠️ Never change or remove a line above the cursor (a line number, kept in
# <queue file>.pos). Blank lines and lines starting with # are skipped. Paths are relative to WORK.
#   train <run> <dataset> <updates> [KEY=VALUE ...]   sim/scripts/train_laptop.sh, WATCH=0 (no test unit of its own)
#   cool  <run> <start pretrained_model> <dataset> <updates> [KEY=VALUE ...]   sim/scripts/cooldown_laptop.sh
#       KEY=VALUE go to the script's environment (LR, SAVE, WARMUP, EXTRA, V9, ...); write %20 for a space in a value.
#       V9=<spec> makes it a v9 run (sim/v9_inputs.py): the training goes through sim/scripts/train_v9.py, a died
#       unit is resumed through it too, and a save without its marker (blush_v9.json) is never resumed.
#       ⚠️ A chain started from a copy OLDER than 2026-12-09 evening (commit 8069827) resumes with plain
#       lerobot-train, which would drop the v9 hooks without an error: v9 lines belong to a chain started from a
#       newer copy, and a `tree` line does not help (the chain's own functions are already loaded).
#       STOPIF=<n>:<loss> is the chain's own: if the n-th logged loss (one per 200 loop steps) is above <loss>, or
#       any logged loss is nan/inf, the run is stopped and the chain moves on (the lines that need it skip themselves).
#   test  <name> <pretrained_model folder> [eval_truss.py flags ...]   the six jobs of one 200-scene test join the
#                                             side lane (does not block); the flags come after the standard ones
#   check [<pretrained_model folder>] [flags ...]   a ONE-scene test from the code tree, alone; if it does not end
#                                             with its summary row the chain STOPS (better than nights of dead tests)
#   job   <name> <command ...>                ONE command as one side-lane job (a recording, a one-off analysis):
#                                             it runs in <code tree>/sim with a test job's environment and 7 GB cap,
#                                             counts as one simulator job, writes <LOGS>/<name>.log (no | in it)
#   avg   <out pretrained_model> <checkpoint> <checkpoint> ...   plain average of checkpoints (CPU, a few seconds)
#   waitfor <file> <text>                     block until <text> shows up in <file> (the side lane keeps moving)
#   drain                                     block until the side lane is empty
#   tree  <commit>                            drain, then run every later job from a frozen copy of <commit>, after
#                                             a one-scene check of that copy (it fails: the old copy stays)
#   say   <text>                              a line in the log
#   end                                       drain and stop ("CHAIN DONE")
# At the end of the file without `end`, the chain idles (tests keep running, three wide) and looks for new lines
# once a minute.
# Tests: the settings of every 200-scene score since v9 stage A (see sim/scripts/test200.sh, the stand-alone
# version of the same queue). Logs: <LOGS>/<name>/; a finished test prints one score line (score200.py).
# DRY=1: every heavy command becomes a short sleep that leaves the files the chain looks for (rehearsal).
# ⚠️ systemd-run substitutes ${NAME} inside a command's words itself (an unknown name becomes empty), before the
# unit's bash sees it: text meant for the unit's own shell must use $NAME without braces (found in the rehearsal
# of 2026-12-09, where a dummy save landed in checkpoints/0000).
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)            # the code this chain started from (a frozen copy)
Q=${1:?queue file}
WORK=${WORK:-$REPO}                                  # the main checkout: outputs/, .git, the untracked sim assets
[[ $Q = /* ]] || Q=$WORK/$Q
[[ -e $Q ]] || { echo "no queue file $Q"; exit 2; }
[[ -d $WORK/outputs ]] || { echo "WORK=$WORK has no outputs/ folder: set WORK to the main checkout"; exit 2; }
CODE=$REPO                                           # where jobs take their code from; `tree` changes it
QT=${QT:-$WORK/outputs/queue_tree}                   # frozen copies live here (outputs/ is git-ignored)
LOGS=${LOGS:-$(dirname "$Q")/logs}                   # test logs
POS=$Q.pos                                           # the cursor: lines of the queue file already taken
# ⚠️ The thirds of the two held-out lists live in notes folders that git ignores (test200.sh's header).
S7=${S7:-$WORK/outputs/notes/2026-12-01_v7_failures/seeds}
S5=${S5:-$WORK/outputs/notes/2026-12-08_v9_stageA/seeds}
TR=${TR:-$WORK/outputs/train}
ACCUM=2                                              # loop steps per update (train_laptop.sh: 2 x 32 = 64 per update)
TICK=${TICK:-30}                                     # seconds between looks at the lanes (step4.sh's value)
IDLE=${IDLE:-60}                                     # seconds between looks for new queue lines at the end of the file
DRY=${DRY:-0}; DRY_JOB_S=${DRY_JOB_S:-4}; DRY_TRAIN_S=${DRY_TRAIN_S:-20}
ENV="source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4"   # MuJoCo 4.0.1 (K7 2026-11-21)
# test200.sh's FLAGS, character for character (the 200-scene settings since stage A)
FLAGS="--headless --no-dr --no-yolo --world crate23 --layout-rig base --start-guard --clip-actions --img-scale 0.5 --n-action-steps 100"
[[ $DRY = 1 ]] && PFX=dryc || PFX=blush-t200
# the checkpoint of the one-scene checks: the best policy (step 6's cool-down, 157 of 200 at 25 actions per plan).
# Until 2026-12-15 it was v7 laptop 20k (act_teacher_v7s5b64/checkpoints/040000, 122 of 200): that run lives on
# Google Drive only since K7's Drive move, and a `tree` or `check` line fails on a missing folder.
SMOKE_CKPT=${SMOKE_CKPT:-$TR/act_teacher_v9s5b64_step6_seed2000_cool20k/checkpoints/010000/pretrained_model}
say() { echo "$(date '+%a %H:%M:%S') $*"; }
active() { systemctl --user is-active -q "$1"; }
abs() { if [[ $1 = /* ]]; then echo "$1"; else echo "$WORK/$1"; fi; }
py() { bash -c "$ENV && python $*"; }
unit_of() { if [[ $DRY = 1 ]]; then echo "dryc-train-$(echo "$1" | tr '_' '-')"; else echo "blush-$(echo "$1" | tr '_' '-')"; fi; }
losses() { tr '\r' '\n' < "$WORK/outputs/train_$1.log" 2>/dev/null | grep -a -o -E "step:[0-9.]+[KM]? .*loss:[0-9.a-zA-Z+-]+.*lr:[0-9.e+-]+"; }

# ---- the side lane: test jobs "name|checkpoint|list|part", up to WIDTH at once
SIDE=(); RUN=(); declare -A LEFT=() OF=() KIND=()    # KIND[name]=cmd: a `job` line (anything else is a test)
TRAINING=""                                          # the unit of the training that runs now, if any
job() {
  local name=$1 c=$2 L=$3 i=$4 x=${5:-} n=33 sd u; [[ $i = 0 ]] && n=34      # 34 + 33 + 33 = one list's 100 scenes
  if [[ $L = cmd ]]; then                            # a `job` line: c is the command itself
    u="$PFX-job-$(echo "$name" | tr '_' '-')"
    if [[ $DRY = 1 ]]; then
      systemd-run --user --unit="$u" --collect -q bash -c "sleep $DRY_JOB_S; echo 'dry job' > $LOGS/$name.log"
    else
      systemd-run --user --unit="$u" --collect -q -p MemoryMax=7G -p MemorySwapMax=0 \
        -p "RestrictAddressFamilies=AF_INET AF_UNIX AF_NETLINK" systemd-inhibit --what=sleep:idle --why="B.L.U.S.H job $name" \
        bash -c "$ENV && cd $CODE/sim && export MUJOCO_GL=egl OMP_NUM_THREADS=2 PYTHONPATH=$CODE/sim/plugin WORK=$WORK && $c > $LOGS/$name.log 2>&1"
    fi
    echo "$u"; return 0
  fi
  [[ $L = v7 ]] && sd=$S7/heldout_v7_third$i.jsonl || sd=$S5/heldout_v5_third$i.jsonl
  u="$PFX-$(echo "$name" | tr '_' '-')-h$L-w$i"; mkdir -p "$LOGS/$name"
  if [[ $DRY = 1 ]]; then
    systemd-run --user --unit="$u" --collect -q bash -c "sleep $DRY_JOB_S; printf '{\"seed\": %s, \"success\": true}\n{\"summary\": true}\n' \$RANDOM\$RANDOM > $LOGS/$name/h${L}_w$i.jsonl"
  else
    # PYTHONPATH pins the plugin of the frozen copy (the env's editable install points at the main checkout)
    systemd-run --user --unit="$u" --collect -q -p MemoryMax=7G -p MemorySwapMax=0 \
      -p "RestrictAddressFamilies=AF_INET AF_UNIX AF_NETLINK" systemd-inhibit --what=sleep:idle --why="B.L.U.S.H 200-scene test $name" \
      bash -c "$ENV && cd $CODE/sim && export MUJOCO_GL=egl OMP_NUM_THREADS=2 PYTHONPATH=$CODE/sim/plugin && python -u eval_truss.py $c $FLAGS $x --seeds-from $sd --scenes $n --log-dir $LOGS/$name > $LOGS/$name/h${L}_w$i.log 2>&1"
  fi
  echo "$u"
}
pump() {   # pump [MAX]: finished jobs leave, queued jobs start. MAX (default 3) caps the jobs at once.
  local keep=() u name c L i x width=${1:-3}         # K7: at most 3 simulator jobs at once ...
  [[ -n $TRAINING ]] && active "$TRAINING" && width=1   # ... and only ONE beside a training
  for u in "${RUN[@]}"; do
    if active "$u"; then keep+=("$u"); else
      name=${OF[$u]}; LEFT[$name]=$(( ${LEFT[$name]} - 1 ))
      if (( ${LEFT[$name]} == 0 )); then
        if [[ ${KIND[$name]:-test} = cmd ]]; then say "job $name done; its log's last line: $(tr '\r' '\n' < "$LOGS/$name.log" 2>/dev/null | tail -n 1 | cut -c1-200)"
        else say "$name done: $(py "$CODE/sim/scripts/score200.py" "$LOGS/$name" | cut -d: -f2-)"; fi
      fi
    fi
  done
  RUN=("${keep[@]}")
  while (( ${#RUN[@]} < width && ${#SIDE[@]} )); do
    IFS='|' read -r name c L i x <<< "${SIDE[0]}"; SIDE=("${SIDE[@]:1}")
    u=$(job "$name" "$c" "$L" "$i" "$x"); OF[$u]=$name; RUN+=("$u")
  done
}
drain() { while :; do pump; (( ${#SIDE[@]} + ${#RUN[@]} )) || break; sleep "$TICK"; done; }
only_one() { while :; do pump 1; (( ${#RUN[@]} <= 1 )) && break; sleep "$TICK"; done; }   # before a training starts
enq() {   # enq NAME CHECKPOINT [flags ...]
  local name=$1 c L i x; c=$(abs "${2%/}"); shift 2; x="$*"
  [[ -e $c/model.safetensors ]] || { say "⚠️ test $name: no model.safetensors in $c, skipped"; return 0; }
  if compgen -G "$LOGS/$name/*.jsonl" > /dev/null; then say "⚠️ test $name: $LOGS/$name already holds test logs, skipped"; return 0; fi
  for L in v7 v5; do for i in 0 1 2; do SIDE+=("$name|$c|$L|$i|$x"); done; done
  LEFT[$name]=6; say "test $name queued ($c${x:+; extra flags: $x})"
}
check() {   # check [CHECKPOINT] [flags ...]: one scene from the code tree, nothing else running in the side lane
  local c=${1:-$SMOKE_CKPT} d u; shift || true; c=$(abs "${c%/}")
  [[ $DRY = 1 ]] && { say "dry: check"; return 0; }
  drain; d=$LOGS/_check_$(basename "$CODE")_$(date +%m%d_%H%M%S); mkdir -p "$d"; u=$PFX-check
  systemd-run --user --unit="$u" --collect -q -p MemoryMax=7G -p MemorySwapMax=0 \
    bash -c "$ENV && cd $CODE/sim && export MUJOCO_GL=egl OMP_NUM_THREADS=2 PYTHONPATH=$CODE/sim/plugin && python -u eval_truss.py $c $FLAGS $* --seeds-from $S7/heldout_v7_third0.jsonl --scenes 1 --log-dir $d > $d/check.log 2>&1"
  sleep 5; while active "$u"; do sleep 5; done
  if grep -q -s '"summary"' "$d"/*.jsonl; then say "check passed: one scene ran from $CODE ($d)"; return 0; fi
  say "⚠️ check FAILED: no summary row from a one-scene test of $CODE (log $d/check.log)"; return 1
}

# ---- one training or cool-down: start it, keep the side lane moving, resume it if its unit dies early
heavy() {   # heavy train|cool RUN LAST_SAVE STOPIF -- the launch command
  local kind=$1 run=$2 fin=$3 stopif=$4; shift 5
  local u fin_dir try last t0 guard=0 checked=0 n loss lim stopped=0 v9="" w tool f
  for w in "${ENVS[@]}"; do [[ $w = V9=* ]] && v9=${w#V9=}; done      # the queue line's v9 spec, if it has one
  u=$(unit_of "$run")
  if [[ -e $TR/$run ]]; then say "⚠️ $kind $run: $TR/$run exists already, skipped"; return 1; fi
  only_one
  say "before $kind $run: GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null), RAM available $(free -g | awk 'NR==2{print $7}') GB"
  if [[ $DRY = 1 ]]; then
    systemd-run --user --unit="$u" --collect -q bash -c "sleep $DRY_TRAIN_S; mkdir -p $fin ${fin}_ema; touch $fin/model.safetensors ${fin}_ema/model.safetensors; for k in 036000 038000 040000 042000 044000; do d=$TR/$run/checkpoints/\$k/pretrained_model; mkdir -p \$d; touch \$d/model.safetensors; done"
    say "dry: started $u"
  else
    say "$("$@" 2>&1 | tail -n 1)"
  fi
  TRAINING=$u; t0=$SECONDS
  for try in 1 2 3; do
    while active "$u"; do
      pump; sleep "$TICK"
      [[ $DRY = 1 ]] && continue
      if (( guard == 0 && SECONDS - t0 > 300 )); then
        guard=1
        if tr '\r' '\n' < "$WORK/outputs/train_$run.log" 2>/dev/null | grep -a -q -E "Fetching [0-9]{3,} files"; then
          systemctl --user stop "$u"; stopped=1; say "⚠️ $run started DOWNLOADING the dataset: stopped"
        fi
      fi
      if losses "$run" | grep -a -q -i -E "loss:(nan|inf)"; then systemctl --user stop "$u"; stopped=1; say "⚠️ $run: a logged loss is nan/inf: stopped"; fi
      if [[ -n $stopif && $checked = 0 ]]; then
        n=${stopif%%:*}; lim=${stopif##*:}
        loss=$(losses "$run" | sed -n "${n}p" | grep -o -E "loss:[0-9.]+" | head -n 1 | cut -d: -f2)
        if [[ -n $loss ]]; then
          checked=1
          if awk -v a="$loss" -v b="$lim" 'BEGIN{exit !(a > b)}'; then
            systemctl --user stop "$u"; stopped=1; say "⚠️ $run: logged loss number $n is $loss, above the bar $lim: stopped as diverged"
          else say "$run: logged loss number $n is $loss (bar $lim): goes on"; fi
        fi
      fi
    done
    [[ -e $fin/model.safetensors || $stopped = 1 ]] && break
    last=$(ls -d "$TR/$run"/checkpoints/0*/ 2>/dev/null | sort | tail -n 1); last=${last%/}
    if [[ -z $last || $try = 3 || $DRY = 1 ]]; then say "⚠️ $run ended without its last save (last: ${last:-none}; outputs/train_$run.log)"; TRAINING=""; return 1; fi
    # a v9 run resumes through its wrapper, which rebuilds the hooks from the save's own marker; plain
    # lerobot-train would carry on with the dataset's own labels and pictures and say nothing
    tool="lerobot-train"
    if [[ -e $last/pretrained_model/blush_v9.json ]]; then tool="python -u $CODE/sim/scripts/train_v9.py"
    elif [[ -n $v9 ]]; then say "⚠️ $run is a v9 run (V9=$v9) but its last save $(basename "$last") has no blush_v9.json: NOT resumed"; TRAINING=""; return 1; fi
    say "⚠️ $run's unit ended at $(basename "$last"): resuming with ${tool##*/}, try $try (⚠️ a resumed run: check its running average)"
    systemd-run --user --unit="$u" --collect -q -p MemoryMax=12G -p MemorySwapMax=0 \
      systemd-inhibit --what=sleep:idle:handle-lid-switch --why="B.L.U.S.H $run (resume)" \
      bash -c "$ENV && cd $WORK && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LEROBOT_VIDEO_DECODER_CACHE_SIZE=200 PYTHONPATH=$CODE/sim/plugin \
        && $tool --resume=true --config_path=$last/pretrained_model/train_config.json >> outputs/train_$run.log 2>&1"
    sleep 120
  done
  TRAINING=""
  if [[ $stopped = 1 ]]; then say "⚠️ $kind $run was stopped; the lines that need its saves will skip themselves"; return 1; fi
  [[ $DRY = 1 ]] && { say "dry: $kind $run ended"; return 0; }
  say "$kind $run ended. Loss: first 3 logged lines, the highest of the first 12, the last:"
  losses "$run" | cut -c1-120 > "$LOGS/loss_$run.txt"
  sed -n '1,3p' "$LOGS/loss_$run.txt" | awk '{print "    " $0}'
  sed -n '1,12p' "$LOGS/loss_$run.txt" | grep -o -E "loss:[0-9.]+" | sort -t: -k2 -n | tail -n 1 | awk '{print "    highest of the first 12: " $0}'
  tail -n 1 "$LOGS/loss_$run.txt" | awk '{print "    " $0}'
  say "$run as saved: $(py "$CODE/sim/scripts/read_train_config.py" "$fin/train_config.json" 2>&1 | tail -n 1)"
  [[ -e ${fin}_ema/model.safetensors ]] && say "$run: final weights to their running average: $(py "$CODE/sim/scripts/weight_dist.py" "$fin" "${fin}_ema" 2>&1 | tail -n 1)"
  if [[ -n $v9 ]]; then            # every saved folder of a v9 run carries its marker, or its tests refuse to run
    for f in "$fin" "${fin}_ema"; do
      [[ -e $f/model.safetensors ]] || continue
      if [[ -e $f/blush_v9.json ]]; then say "$run $(basename "$f") marker: $(grep -o '"spec": "[^"]*"' "$f/blush_v9.json")"
      else say "⚠️ $run is a v9 run (V9=$v9) but $(basename "$f") has no blush_v9.json: its tests will refuse it"; fi
    done
    grep -a -m 2 "^v9: " "$WORK/outputs/train_$run.log" | cut -c1-300 | awk '{print "    " $0}'
  fi
  if [[ $kind = cool ]]; then      # a cool-down must normalise exactly as the save it started from (`from`: the queue line's)
    for f in policy_preprocessor_step_3_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
      if cmp -s "$from/$f" "$fin/$f"; then say "$run: $f is identical to its start's"
      else say "⚠️ $run: $f DIFFERS from its start's ($from): this cool-down normalised differently, do not read its tests"; fi
    done
  fi
  return 0
}
envs() {   # the KEY=VALUE words of a queue line, as `env` arguments (%20 = a space); STOPIF is the chain's own
  local w; ENVS=(); STOPIF=""
  for w in "$@"; do
    [[ $w = STOPIF=* ]] && { STOPIF=${w#STOPIF=}; continue; }
    [[ $w = *=* ]] || { say "⚠️ not KEY=VALUE, ignored: $w"; continue; }
    ENVS+=("${w//%20/ }")
  done
}
tree() {
  local sha=$1 d
  sha=$(git -C "$WORK" rev-parse --short=7 "$sha" 2>/dev/null) || { say "⚠️ tree: no commit $1 in $WORK; the code stays $CODE"; return 1; }
  d=$QT/$sha
  if [[ ! -e $d/sim/eval_truss.py ]]; then
    mkdir -p "$d" && git -C "$WORK" archive "$sha" | tar -x -C "$d" || { say "⚠️ tree: could not unpack $sha; the code stays $CODE"; return 1; }
    ln -sfn "$WORK/sim/assets/so101" "$d/sim/assets/so101"       # the arm's meshes are fetched, not tracked (.gitignore)
  fi
  local old=$CODE; CODE=$d
  if check; then say "code tree is now $sha ($d)"; else CODE=$old; say "⚠️ tree $sha failed its check: the code stays $old"; return 1; fi
}

# ---- the queue
mkdir -p "$LOGS"
[[ -e $POS ]] || echo 0 > "$POS"
say "chain started: queue $Q (cursor at line $(cat "$POS")), code $CODE, work $WORK, test logs $LOGS"
for i in 0 1 2; do
  [[ -e $S7/heldout_v7_third$i.jsonl && -e $S5/heldout_v5_third$i.jsonl ]] || { say "⚠️ a seed list is missing (third $i in $S7 or $S5): chain NOT started"; exit 1; }
done
while :; do
  pos=$(cat "$POS"); total=$(wc -l < "$Q")
  if (( pos >= total )); then pump; sleep "$IDLE"; continue; fi
  line=$(sed -n "$((pos + 1))p" "$Q"); echo $((pos + 1)) > "$POS"
  [[ -z ${line// /} || $line = \#* ]] && continue
  read -r -a W <<< "$line"
  case ${W[0]} in
    say) say "${line#say }" ;;
    train)   # train RUN DATASET UPDATES [KEY=VALUE ...]
      run=${W[1]}; ds=${W[2]}; up=${W[3]}; envs "${W[@]:4}"
      fin=$TR/$run/checkpoints/$(printf '%06d' $((up * ACCUM)))/pretrained_model
      heavy train "$run" "$fin" "$STOPIF" -- env "${ENVS[@]}" WORK="$WORK" WATCH=0 bash "$CODE/sim/scripts/train_laptop.sh" "$run" "$ds" "$up" ;;
    cool)    # cool RUN START DATASET UPDATES [KEY=VALUE ...]
      run=${W[1]}; from=$(abs "${W[2]%/}"); ds=${W[3]}; up=${W[4]}; envs "${W[@]:5}"
      fin=$TR/$run/checkpoints/$(printf '%06d' $((up * ACCUM)))/pretrained_model
      if [[ $DRY != 1 && ! -e $from/model.safetensors ]]; then say "⚠️ cool $run: no start checkpoint at $from, skipped"
      else heavy cool "$run" "$fin" "$STOPIF" -- env "${ENVS[@]}" WORK="$WORK" bash "$CODE/sim/scripts/cooldown_laptop.sh" "$run" "$from" "$ds" "$up"; fi ;;
    test) enq "${W[@]:1}"; pump 1 ;;
    job)     # job NAME COMMAND ...
      name=${W[1]}; cmd=${line#job "$name" }
      if [[ ${#W[@]} -lt 3 || $cmd = *'|'* ]]; then say "⚠️ line $((pos + 1)): job needs a name and a command without |, skipped"
      elif [[ -e $LOGS/$name.log ]]; then say "⚠️ job $name: $LOGS/$name.log exists already, skipped"
      else SIDE+=("$name|$cmd|cmd|0|"); LEFT[$name]=1; KIND[$name]=cmd; say "job $name queued ($cmd)"; pump 1; fi ;;
    check) if ! check "${W[@]:1}"; then say "⚠️ CHAIN STOPPED at line $((pos + 1)): fix the code tree, then start the chain again (the cursor is past this line)"; exit 1; fi ;;
    avg)
      out=$(abs "${W[1]}"); srcs=(); ok=1
      for s in "${W[@]:2}"; do s=$(abs "${s%/}"); [[ -e $s/model.safetensors ]] || ok=0; srcs+=("$s"); done
      if [[ $ok = 0 ]]; then say "⚠️ avg ${W[1]}: a source checkpoint is missing, skipped"
      elif [[ -e $out/model.safetensors ]]; then say "⚠️ avg ${W[1]}: exists already, kept"
      elif [[ $DRY = 1 ]]; then mkdir -p "$out"; touch "$out/model.safetensors"; say "dry: avg ${W[1]}"
      else say "avg ${W[1]}: $(py "$CODE/sim/scripts/make_avg.py" "$out" "${srcs[@]}" 2>&1 | tail -n 1 | cut -c1-220)"; fi ;;
    waitfor)
      f=$(abs "${W[1]}"); txt=${line#waitfor "${W[1]}" }
      say "waiting for \"$txt\" in $f"
      until grep -q -F "$txt" "$f" 2>/dev/null; do pump 1; sleep "$TICK"; done
      say "found \"$txt\"" ;;
    drain) say "draining the side lane"; drain; say "side lane empty" ;;
    tree) drain; tree "${W[1]}" ;;
    end) drain; say "CHAIN DONE"; exit 0 ;;
    *) say "⚠️ line $((pos + 1)) not understood, skipped: $line" ;;
  esac
done
