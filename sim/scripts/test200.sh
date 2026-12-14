#!/usr/bin/env bash
# test200.sh: the standard 200-scene policy-only test of one or more checkpoints, as a self-running queue.
# 200 scenes = heldout_v5's 100 + heldout_v7's 100, each list cut in thirds (34 + 33 + 33), so one test = six jobs.
# The settings of every 200-scene score since v9 stage A (2026-12-08): copied unchanged from stage B's step4.sh
# (outputs/notes/2026-12-08_v9_stageB/, not in the repo), which copied stage A's overnight2.sh. Policy alone, world
# crate23, rig base, both guards, pictures at half size (the 320x240 policies), one plan per 100 frames.
#   sim/scripts/test200.sh <log root> <name> <pretrained_model folder> [<name> <folder> ...]
#   WIDTH=1 sim/scripts/test200.sh outputs/notes/<day>_<what>/logs run_x_final outputs/train/run_x/checkpoints/010000/pretrained_model
# WIDTH = jobs at once. 3 by default (K7: at most 3 simulator jobs at once); WIDTH=1 beside a training (K7
# 2026-12-02: only ONE simulator job beside a training, after a test ran the GPU out of memory beside one).
# EXTRA_FLAGS = more eval_truss.py arguments for every job (a test that needs another plan length, for instance).
# ⚠️ Run it OUTSIDE the sandbox as its own user unit: it starts units itself and has to outlive the session.
#   systemd-run --user --unit=blush-t200-<what> --collect -q bash -c "bash sim/scripts/test200.sh ... >> <log> 2>&1"
# Each job is its own unit <PFX>-<name>-h<list>-w<part> (MemoryMax 7G: K7 2026-11-18, a test gets 7 GB).
# Logs: <log root>/<name>/h{v5,v7}_w{0,1,2}.log plus eval_truss's own .jsonl files. A finished test prints one score
# line (sim/scripts/score200.py); the last line is "TESTS DONE".
# Time (measured 2026-12-08/09): one test about 35-45 min at three jobs, about 100 min at one job beside a training.
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
N=${1:?log root, e.g. outputs/notes/2026-12-08_v9_stageB/logs}; shift
(( $# >= 2 && $# % 2 == 0 )) || { echo "usage: test200.sh <log root> <name> <pretrained_model folder> [<name> <folder> ...]"; exit 2; }
[[ $N = /* ]] || N=$REPO/$N
# ⚠️ The thirds live in two notes folders that git ignores (they are the files every earlier 200-scene test read, so
# the scenes of a job and their order stay the same). heldout_v7: cut 2026-12-01; heldout_v5: cut 2026-12-08.
S7=${S7:-$REPO/outputs/notes/2026-12-01_v7_failures/seeds}
S5=${S5:-$REPO/outputs/notes/2026-12-08_v9_stageA/seeds}
WIDTH=${WIDTH:-3}                    # K7's limit of simulator jobs at once (see the header)
TICK=${TICK:-30}                     # seconds between looks at the queue (step4.sh's value)
PFX=${PFX:-blush-t200}               # unit-name prefix of the jobs
EXTRA_FLAGS=${EXTRA_FLAGS:-}
ENV="source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4"   # MuJoCo 4.0.1 (K7 2026-11-21)
SIM="$ENV && cd $REPO/sim && export MUJOCO_GL=egl OMP_NUM_THREADS=2"
# step4.sh's FLAGS, character for character (the 200-scene settings since stage A)
FLAGS="--headless --no-dr --no-yolo --world crate23 --layout-rig base --start-guard --clip-actions --img-scale 0.5 --n-action-steps 100"
say() { echo "$(date '+%a %H:%M:%S') $*"; }
active() { systemctl --user is-active -q "$1"; }
for i in 0 1 2; do
  [[ -e $S7/heldout_v7_third$i.jsonl && -e $S5/heldout_v5_third$i.jsonl ]] || { say "⚠️ a seed list is missing (third $i in $S7 or $S5): nothing started"; exit 1; }
done

# one job: job NAME CHECKPOINT LIST(v7|v5) PART(0..2) -> starts its unit, prints the unit's name
job() {
  local name=$1 c=$2 L=$3 i=$4 n=33 sd u; [[ $i = 0 ]] && n=34      # 34 + 33 + 33 = one list's 100 scenes
  [[ $L = v7 ]] && sd=$S7/heldout_v7_third$i.jsonl || sd=$S5/heldout_v5_third$i.jsonl
  u="$PFX-$(echo "$name" | tr '_' '-')-h$L-w$i"; mkdir -p "$N/$name"
  systemd-run --user --unit="$u" --collect -q -p MemoryMax=7G -p MemorySwapMax=0 \
    -p "RestrictAddressFamilies=AF_INET AF_UNIX AF_NETLINK" systemd-inhibit --what=sleep:idle --why="B.L.U.S.H 200-scene test $name" \
    bash -c "$SIM && python -u eval_truss.py $c $FLAGS $EXTRA_FLAGS --seeds-from $sd --scenes $n --log-dir $N/$name > $N/$name/h${L}_w$i.log 2>&1"
  echo "$u"
}

Q=(); RUN=(); declare -A LEFT=() OF=()
while (( $# )); do
  name=$1; c=${2%/}; shift 2
  [[ $c = /* ]] || c=$REPO/$c
  [[ -e $c/model.safetensors ]] || { say "⚠️ $name: no model.safetensors in $c, skipped"; continue; }
  if compgen -G "$N/$name/*.jsonl" > /dev/null; then say "⚠️ $name: $N/$name already holds test logs, skipped (a second test into one folder would be counted as one)"; continue; fi
  for L in v7 v5; do for i in 0 1 2; do Q+=("$name|$c|$L|$i"); done; done
  LEFT[$name]=6; say "$name queued ($c)"
done
(( ${#Q[@]} )) || { say "nothing to test"; say "TESTS DONE"; exit 1; }

while :; do
  keep=()
  for u in "${RUN[@]}"; do
    if active "$u"; then keep+=("$u"); else
      name=${OF[$u]}; LEFT[$name]=$(( ${LEFT[$name]} - 1 ))
      if (( ${LEFT[$name]} == 0 )); then
        say "$name done: $(bash -c "$ENV && python $REPO/sim/scripts/score200.py $N/$name" | cut -d: -f2-)"
      fi
    fi
  done
  RUN=("${keep[@]}")
  while (( ${#RUN[@]} < WIDTH && ${#Q[@]} )); do
    IFS='|' read -r name c L i <<< "${Q[0]}"; Q=("${Q[@]:1}")
    u=$(job "$name" "$c" "$L" "$i"); OF[$u]=$name; RUN+=("$u")
  done
  (( ${#Q[@]} + ${#RUN[@]} )) || break
  sleep "$TICK"
done
say "TESTS DONE"
