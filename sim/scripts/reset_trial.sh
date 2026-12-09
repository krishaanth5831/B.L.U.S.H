#!/usr/bin/env bash
# reset_trial.sh: the checks and the trial of v9 step 6's reset episodes (generate_truss.py --reset-at-stalk).
# ONE simulator process at a time; start it as ONE capped unit, and only while the GPU queue's side lane is empty
# (the queue's rule: one simulator job beside a training). From the repo root:
#   systemd-run --user --unit=blush-v9-reset --collect -p MemoryMax=5G -p MemorySwapMax=0 -p RuntimeMaxSec=<s> \
#       bash sim/scripts/reset_trial.sh <stage> [OLD_TREE]
# Stages, in the order to run them (each writes into outputs/notes/2026-12-09_v9_step6/<stage>/):
#   smoke              first: the cheapest crash detector. The dry list's first 5 scenes, 3 offsets each, every
#                      kind, dry, with the stalk trace, until 6 resets are kept
#   smokerec           the scenes the smoke solved, STORED (up to 3 episodes) into a throwaway dataset
#                      krish5831/v9reset_smokerec_<time>: proves the stored pass end to end; then
#                      `python check_reset.py part <that id>`
#   dry                the dry trial: seed_plan_v9/dry.jsonl in three processes of 10 scenes (a recorder's memory is
#                      only released when its process ends), 3 offsets per scene, the close-box sweep
#   flagoff OLD_TREE   LAST, on the final code (any later edit of truss_teacher.py or generate_truss.py makes it
#                      stale): the switch OFF changes nothing. The same commands from OLD_TREE (a frozen copy of the
#                      code before the edit, e.g. outputs/queue_tree/e307863) and from this tree must give the same
#                      bytes: (a) a plain teacher episode trace (eval_truss.py --teacher-drives, 4 scenes; the
#                      2026-12-03 check's command), (b) the recorder's dry runs with noise, (c) the same with v7's
#                      wobble. ⚠️ "SAME" only counts if the trace holds cuts and the dry runs kept scenes: both are
#                      printed
#   record             one stored part of 25: seed_plan_v9/p00.jsonl -> krish5831/blush_sim_teacher_v9_reset_trial.
#                      From a FROZEN commit only (run the frozen tree's copy of this script)
# Every stage ends with a "<stage> done" line in its result.txt, with the unit's memory peak.
# ⚠️ Recording writes a dataset under ~/.cache/huggingface/lerobot and refuses to overwrite one.
set -uo pipefail
STAGE=${1:?stage: smoke | smokerec | dry | flagoff | record}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$REPO/outputs/notes/2026-12-09_v9_step6/$STAGE
mkdir -p "$OUT"
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
# dataset v7's wobble recipe (sim/scripts/record_parts.sh header, 2026-11-29) without its noise and wobble
RECIPE="--teacher --no-dr --no-yolo --rig trio --layout-rig base --world crate23 --start-jitter-deg 3 --retries 6"
KINDS="side,turn,short"
# the close-box sweep (truss_teacher V9_ALIGN_*): the code's own, and a strict one (1.0 mm held for 3 frames). Two
# settings only: the smoke showed the line-up leg starts with the arm already back on the cut pose, so the box
# decides little, and a play takes 6 to 40 s depending on the scene (2026-12-09)
SWEEP='[{}, {"V9_ALIGN_X_MM": 1.0, "V9_ALIGN_Z_MM": 1.0, "V9_ALIGN_FRAMES": 3}]'
LOGDIR=~/.cache/blush_sim/truss
newest() { ls -t "$LOGDIR"/"$1"_*.jsonl 2>/dev/null | head -n 1; }
# the unit's highest memory so far, MB (its own cgroup; "?" outside a unit)
peak() { local c; c=/sys/fs/cgroup$(awk -F: '$1 == 0 {print $3}' /proc/self/cgroup)/memory.peak
         if [ -r "$c" ]; then echo $(( $(cat "$c") / 1048576 )); else echo "?"; fi; }

case $STAGE in
flagoff)
  OLD=$(cd "${2:?the frozen tree of the code before the edit}" && pwd)
  CKPT=$REPO/outputs/train/act_teacher_v7s5b64/checkpoints/040000/pretrained_model
  SEEDS=$REPO/outputs/notes/2026-12-01_v7_failures/seeds/heldout_v5_third0.jsonl
  head -n 4 "$REPO/sim/seed_plan_v7/p00.jsonl" | grep seed > "$OUT/seeds3.jsonl"      # 3 scenes v7 already used
  for side in old new; do
    T=$REPO; [[ $side == old ]] && T=$OLD
    mkdir -p "$OUT/$side"
    ( cd "$T/sim" && export PYTHONPATH=$T/sim/plugin &&
      python -u eval_truss.py "$CKPT" --headless --no-dr --no-yolo --n-action-steps 100 --world crate23 \
        --layout-rig base --img-scale 0.5 --hybrid --rejoin --trigger failing --teacher-drives --seeds-from "$SEEDS" \
        --scenes 4 --trace "$OUT/$side/trace.jsonl" --log-dir "$OUT/$side" > "$OUT/$side/trace_run.log" 2>&1
      echo "$side trace: exit $?" >> "$OUT/result.txt"
      python -u generate_truss.py $RECIPE --noise-share 0.5 --dry --seeds "$OUT/seeds3.jsonl" --episodes 3 \
        --repo-id "krish5831/v9flagoff_${side}_noise" > "$OUT/$side/dry_noise.log" 2>&1
      echo "$side dry noise: exit $?" >> "$OUT/result.txt"
      python -u generate_truss.py $RECIPE --noise-share 1.0 --stalk-wobble --dry --seeds "$OUT/seeds3.jsonl" \
        --episodes 3 --repo-id "krish5831/v9flagoff_${side}_wobble" > "$OUT/$side/dry_wobble.log" 2>&1
      echo "$side dry wobble: exit $?" >> "$OUT/result.txt" )
    cp "$(newest "v9flagoff_${side}_noise_dry")" "$OUT/$side/noise.jsonl"
    cp "$(newest "v9flagoff_${side}_wobble_dry")" "$OUT/$side/wobble.jsonl"
  done
  python3 - "$OUT" >> "$OUT/result.txt" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
sha = {s: hashlib.sha256((out / s / "trace.jsonl").read_bytes()).hexdigest() for s in ("old", "new")}
tr = [json.loads(x) for x in open(out / "new" / "trace.jsonl") if x.strip()]
print("teacher trace sha256 old", sha["old"][:16], "new", sha["new"][:16], "SAME" if sha["old"] == sha["new"] else "DIFFERENT",
      f"(the 2026-12-03 check read 85501baaad34bec2); {len(tr)} frames of {len({r['seed'] for r in tr})} scenes, "
      f"{len({r['seed'] for r in tr if r.get('cut')})} with a cut")
CLOCK = ("wall_s", "minutes")      # the attempt log's two clock-time fields; everything else must be equal
def diff(a, b, path=""):           # the paths where two log rows differ
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) if k not in CLOCK
                for d in (diff(a[k], b[k], f"{path}.{k}") if k in a and k in b else [f"{path}.{k} (only one side)"])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {str(a)[:40]} | {str(b)[:40]}"]
for name in ("noise", "wobble"):
    a, b = ([json.loads(x) for x in open(out / s / f"{name}.jsonl") if x.strip()] for s in ("old", "new"))
    d = diff(a, b)
    kept = sum(bool(r.get("kept")) for r in a if not r.get("summary"))
    print(f"recorder dry runs ({name}): {len(a)} and {len(b)} log lines, {kept} scenes kept on the old side,",
          "SAME" if not d else f"DIFFERENT at {len(d)} places: {d[:5]}")
PY
  ;;
smoke)
  head -n 5 "$REPO/sim/seed_plan_v9/dry.jsonl" > "$OUT/seeds5.jsonl"
  cd "$REPO/sim" && python -u generate_truss.py $RECIPE --dry --reset-at-stalk --reset-draws 3 --reset-kinds $KINDS \
    --stalk-trace --seeds "$OUT/seeds5.jsonl" --episodes 6 --repo-id krish5831/v9reset_smoke > "$OUT/run.log" 2>&1
  echo "smoke: exit $?" >> "$OUT/result.txt"
  cp "$(newest v9reset_smoke_dry)" "$OUT/attempts.jsonl"
  ;;
smokerec)
  ID=krish5831/v9reset_smokerec_$(date +%H%M%S)
  python3 - "$REPO/outputs/notes/2026-12-09_v9_step6/smoke/attempts.jsonl" > "$OUT/seeds_solved.jsonl" <<'PY'
import json, sys
seen = []
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kept") and "draw" in r and r["seed"] not in seen:
        seen.append(r["seed"])
print("\n".join(json.dumps({"seed": s}) for s in seen))
PY
  grep -q seed "$OUT/seeds_solved.jsonl" || { echo "smokerec: the smoke solved no scene" >> "$OUT/result.txt"; exit 1; }
  cd "$REPO/sim" && python -u generate_truss.py $RECIPE --reset-at-stalk --reset-draws 3 --reset-kinds $KINDS \
    --seeds "$OUT/seeds_solved.jsonl" --episodes 3 --repo-id "$ID" > "$OUT/run.log" 2>&1
  echo "smokerec: exit $? into $ID" >> "$OUT/result.txt"
  cp "$(newest "$(basename "$ID")")" "$OUT/attempts.jsonl"
  ;;
dry)
  split -l 10 -d "$REPO/sim/seed_plan_v9/dry.jsonl" "$OUT/seeds_"          # seeds_00, seeds_01, seeds_02
  cd "$REPO/sim"
  for f in "$OUT"/seeds_0?; do
    n=${f##*seeds_}
    python -u generate_truss.py $RECIPE --dry --reset-at-stalk --reset-draws 3 --reset-kinds $KINDS \
      --reset-sweep "$SWEEP" --seeds "$f" --episodes 30 --repo-id "krish5831/v9reset_dry_$n" > "$OUT/run_$n.log" 2>&1
    echo "dry $n: exit $?, memory peak so far $(peak) MB" >> "$OUT/result.txt"
    cp "$(newest "v9reset_dry_${n}_dry")" "$OUT/attempts_$n.jsonl"
  done
  ;;
record)
  cd "$REPO/sim" && python -u generate_truss.py $RECIPE --reset-at-stalk --reset-draws "${DRAWS:-1}" \
    --reset-kinds "${KINDS_REC:-$KINDS}" \
    --seeds "$REPO/sim/seed_plan_v9/p00.jsonl" --episodes 25 \
    --repo-id krish5831/blush_sim_teacher_v9_reset_trial > "$OUT/run.log" 2>&1
  echo "record: exit $?" >> "$OUT/result.txt"
  cp "$(newest blush_sim_teacher_v9_reset_trial)" "$OUT/attempts.jsonl"
  ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "$STAGE done $(date '+%a %H:%M:%S'), memory peak $(peak) MB" >> "$OUT/result.txt"
