#!/usr/bin/env bash
# colab_tests.sh: the laptop half of a Colab training run (K7 2026-11-22: train on Colab, a test every 5k steps).
# Colab (sim/colab_train_act.ipynb) pushes a checkpoint to a private Hub repo every 5k steps; this starts three
# systemd user units, all holding off sleep (a sleeping laptop also drops the Colab tab, which ends the session):
#   blush-<run>-pull     pull_hub_checkpoints.py: each new checkpoint's weights into outputs/train/<run>/
#   blush-<run>-alone    pick_checkpoint.py --watch: the policy alone, TEST_SCENES held-out scenes + 5 holds
#   blush-<run>-hybrid   the same scenes, the teacher steps in only when the policy is failing (only with
#                        KINDS="alone hybrid": K7 2026-11-23, policy-only tests from now on)
# The testers are the same as train_and_test.sh's (so the tables compare with act_teacher_v5's), from FROM on.
#   sim/scripts/colab_tests.sh act_teacher_v5b64 krish5831/blush_sim_act_v5b64 [steps] [first tested step]
# A v6 run (dataset = v5's 800 re-made + 600 new, rig trio; running since 2026-11-28 with exactly this line, the
# first test = 5k at 21:46-22:05, 19 min for 25 scenes + 5 holds):
#   EXTRA="--world crate23 --layout-rig base" sim/scripts/colab_tests.sh act_teacher_v6b64 \
#       krish5831/blush_sim_act_v6b64 50000         # K7 2026-11-28: the run stops at 50k
#   ⚠️ --world crate23: the dataset's world is v5's 23 x 28 cm crate, not the code default (truss_scene.WORLDS).
#   ⚠️ --layout-rig base: dataset v6's scenes are decided with the old camera bracket standing in them and shown with
#   the new ones (own_sim_measurements.md section 21), so the held-out lists (heldout_v5*.jsonl) keep their targets.
#   The rig, the picture path and the encoder come from the checkpoint and its dataset by themselves.
# The two guards outside the policy (post-mortem 5.9) are the standard for every policy test since 2026-11-27 (K7,
# asked whether they become the standard: "finish the four smaller things also"): --start-guard (the policy is not
# started in a nothing-ripe scene whose cue has no target box) and --clip-actions (its commands are kept inside the
# range of its own training data). GUARDS="" runs a test without them, e.g. to compare with a table from before;
# checkpoint_table.py says per row which guards a test ran with. eval_truss.py's own defaults stay off.
# Through this script since 2026-11-28 (act_teacher_v6b64): at 5k the start guard took all 5 holds (the policy was
# not run there) and the clip held 8427 commands inside the training range over the 25 scenes. Before that the
# guards ran once by hand, on act_teacher_v5b64 70k (own_sim_measurements.md section 23).
# Tables: python3 sim/scripts/checkpoint_table.py <run> [--wait <step>]
# The v8 run on Colab's free T4 (K7 2026-12-04: "25 scene test should be enough and for like the top 3 checkpoints
# we run 100 scene tests"): the laptop's GPU is free, so the policy runs on it (CPU=""), no hold scenes (HOLDS="",
# as the laptop runs' watcher: the same command as v7's and v8's 100-scene tests apart from --scenes), the pictures
# at the size the policy was trained on, and only every second saved checkpoint is pulled and tested (EVERY=5000;
# the run saves every 2,500 steps so that a session that ends loses little):
#   EXTRA="--world crate23 --layout-rig base --img-scale 0.5" CPU="" HOLDS="" EVERY=5000 sim/scripts/colab_tests.sh \
#       act_teacher_v8s5b64_t4 krish5831/blush_sim_act_v8s5b64_t4 50000
# ⚠️ Never more than 3 simulator jobs at once (memory feedback_memory_cap): these are 2, so one slot is left.
set -euo pipefail
RUN=${1:?run name, e.g. act_teacher_v5b64}; HUB=${2:?Hub repo, e.g. krish5831/blush_sim_act_v5b64}
STEPS=${3:-100000}; FROM=${4:-5000}
SEEDS=${SEEDS:-heldout_v5.jsonl}; N=${TEST_SCENES:-25}
KINDS=${KINDS:-alone}; EXTRA=${EXTRA:-}
GUARDS=${GUARDS-"--start-guard --clip-actions"}   # unset = both guards; GUARDS="" = none (see the header)
CPU=${CPU-"--cpu"}                   # unset = the policy on the CPU (the runs before v8-T4); CPU="" = on the GPU
HOLDS=${HOLDS-5}                     # unset = 5 hold scenes after the test scenes; HOLDS="" = none
EVERY=${EVERY:-1}                    # pull (and so test) only the steps that are a multiple of this
REPO=$(cd "$(dirname "$0")/../.." && pwd)
U=blush-$(echo "$RUN" | tr '_' '-')
ENV="source ~/miniforge3/etc/profile.d/conda.sh && conda activate lerobot-mj4"   # MuJoCo 4.0.1 (K7 2026-11-21)
NOSLEEP=(systemd-inhibit --what=sleep:idle --why="B.L.U.S.H Colab run $RUN")
# ⚠️ IPv4 only (2026-11-28): on the home Wi-Fi the IPv6 route to huggingface.co is dead (curl -6 times out, -4
# answers in 0.4 s), and a Hub call that picks it hangs without a word (dataset v6's upload sat in SYN-SENT).
# AF_UNIX and AF_NETLINK stay for local sockets; MuJoCo's EGL needs none.
NET=(-p "RestrictAddressFamilies=AF_INET AF_UNIX AF_NETLINK")
systemd-run --user --unit="$U-pull" --collect -q -p MemoryMax=2G "${NET[@]}" \
  "${NOSLEEP[@]}" bash -c "$ENV && cd $REPO && python -u sim/scripts/pull_hub_checkpoints.py $HUB $RUN --until $STEPS --every $EVERY \
    > outputs/pull_$RUN.log 2>&1"
COMMON="--headless --no-dr --no-yolo --n-action-steps 100 --seeds-from $SEEDS --scenes $N $EXTRA $GUARDS"
for KIND in $KINDS; do
  if [[ $KIND == alone ]]; then ARGS="$COMMON${HOLDS:+ --holds $HOLDS}"; else ARGS="$COMMON --hybrid --rejoin --trigger failing"; fi
  systemd-run --user --unit="$U-$KIND" --collect -q -p MemoryMax=7G -p MemorySwapMax=0 "${NET[@]}" \
    "${NOSLEEP[@]}" bash -c "$ENV && cd $REPO/sim && export MUJOCO_GL=egl OMP_NUM_THREADS=2 && python -u pick_checkpoint.py \
      $REPO/outputs/train/$RUN --watch --from-step $FROM --until $STEPS $CPU -- $ARGS \
      > $REPO/outputs/watch_${RUN}_$KIND.log 2>&1"
done
echo "started $U-pull and the testers ($KINDS); logs in $REPO/outputs/{pull,watch}_${RUN}*.log"
