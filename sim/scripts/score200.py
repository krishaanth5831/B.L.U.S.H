#!/usr/bin/env python3
"""score200.py LOGDIR [LOGDIR...]: successes / scenes of the eval logs in each folder (the main rule: `success`),
one line per folder; only logs that end with their summary row count as complete. Last token = the successes."""
import glob
import json
import sys

for d in sys.argv[1:]:
    per, open_ = {}, 0
    for f in sorted(glob.glob(d.rstrip("/") + "/*.jsonl")):
        rows = [json.loads(ln) for ln in open(f) if ln.strip()]
        open_ += not any(r.get("summary") for r in rows)
        per.update({r["seed"]: r for r in rows if not r.get("summary") and not r.get("hold")})
    ok = sum(bool(r["success"]) for r in per.values())
    strict = sum(bool(r.get("success_all_in_crate")) for r in per.values())
    print(f"{d.rstrip('/').split('/')[-1]}: {len(per)} scenes, every fruit in the crate {strict}, "
          f"logs without a summary {open_}, successes {ok}")
