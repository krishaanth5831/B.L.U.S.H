#!/usr/bin/env python3
"""v8 step 1 (K7 2026-12-02: "retrain the v8 step 1"): which episodes of blush_sim_teacher_v7_s5 are the DAgger
rescues that BEGIN BY BACKING OFF the stalk, so a retrain can leave them out (lerobot-train
--dataset.exclude_episodes). Report: "Where v7 fails and the v8 plan", item 1. Run in lerobot-mj4 (pandas):
    python sim/scripts/v7_backoff_rescues.py            # writes sim/v7_backoff_rescues.json, prints the argument
The rescues' first move is each recorded row's handoff_leg in the DAgger parts' eval logs
(outputs/notes/2026-11-29_v7/logs/dagger/pNN): rejoin:escape (100) and rejoin:to_standoff (111) back off first,
slide:slide_in (80) and the resync after a failed rejoin (9) do not and stay in.
⚠️ The merge order (sim/merge_parts.py): the PREFIXES in the order given on its command line, each prefix's parts in
name order. v7_s5 was merged with "v7s5_a_v6 v7s5_wobble v7s5_dagger" (outputs/notes/2026-11-30_downsample/
v7s5_chain2.sh), so v6 = episodes 0-1397, wobble 1398-1697, DAgger 1698-1997. (Alphabetical order would put the
DAgger parts at 1398: checked 2026-12-02, 299 of 300 lengths then differ.) The check below: every mapped episode's
length in v7_s5's meta must equal the rescue's record_frames in its log, all 300 or the script stops.
"""
import glob
import json
import pathlib

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[2]
DS = pathlib.Path.home() / ".cache/huggingface/lerobot/krish5831/blush_sim_teacher_v7_s5"
LOGS = REPO / "outputs/notes/2026-11-29_v7/logs/dagger"
# the parts merged into v7, in name order (p11 was stopped and split into p12 + p13; the trials are not in v7)
PARTS = ["p00", "p01", "p02", "p03", "p04", "p05", "p06", "p07", "p08", "p09", "p10", "p12", "p13"]
DAGGER_FIRST = 1398 + 300   # v6's 1,398 episodes, then the 300 wobble episodes (see the merge order above)
BACK_OFF = ("rejoin:escape", "rejoin:to_standoff")   # handoff_leg prefixes of a rescue that backs off first
OUT = REPO / "sim/v7_backoff_rescues.json"

em = pd.concat([pd.read_parquet(f) for f in sorted(DS.glob("meta/episodes/*/*.parquet"))]).set_index("episode_index")
length = em["length"].to_dict()
assert len(length) == 1998, len(length)
rows, start = [], DAGGER_FIRST
for p in PARTS:
    logs = glob.glob(str(LOGS / p / "*.jsonl"))
    assert len(logs) == 1, (p, logs)
    rec = [r for r in (json.loads(ln) for ln in open(logs[0]) if ln.strip()) if r.get("recorded") is True]
    assert [r["episode_index"] for r in rec] == list(range(len(rec))), p
    for r in rec:
        i = start + r["episode_index"]
        rows.append(dict(v7_episode=i, part=p, episode_in_part=r["episode_index"], seed=r["seed"],
                         handoff_leg=r["handoff_leg"], frames=r["record_frames"], length_in_v7=int(length[i]),
                         backs_off=str(r["handoff_leg"]).startswith(BACK_OFF)))
    start += len(rec)
bad = [r for r in rows if r["frames"] != r["length_in_v7"]]
assert len(rows) == 300 and start == 1998 and not bad, f"{len(rows)} rescues, ends at {start}, {len(bad)} lengths differ"
exclude = [r["v7_episode"] for r in rows if r["backs_off"]]
frames_left = int(em["length"].sum()) - sum(r["frames"] for r in rows if r["backs_off"])
OUT.write_text(json.dumps(dict(
    note="v7_s5 episodes of the DAgger rescues that begin by backing off (v8 step 1 leaves them out); written by "
         "sim/scripts/v7_backoff_rescues.py, every length checked against v7_s5's meta",
    exclude_episodes=exclude, episodes_left=1998 - len(exclude), frames_left=frames_left, rescues=rows), indent=1))
print(f"{len(rows)} rescues mapped (lengths all match); {len(exclude)} back off first -> {1998 - len(exclude)} episodes, "
      f"{frames_left} frames left; wrote {OUT.relative_to(REPO)}")
print("--dataset.exclude_episodes=[" + ",".join(map(str, exclude)) + "]")
