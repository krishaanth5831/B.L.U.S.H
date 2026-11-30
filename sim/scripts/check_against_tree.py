#!/usr/bin/env python3
"""A local copy of a dataset checked file by file against the Hub's own record of it: the tree json huggingface_hub
kept in <copy>/.cache/huggingface/trees/<commit>.json when the dataset was first downloaded (path -> size, blob_id,
lfs_sha256). K7 2026-11-30: v6 came back from Google Drive (a Chrome zip download) for the laptop's 320x240 v7, and
every file must be the Hub's, byte for byte, before anything is made from it.

    python scripts/check_against_tree.py ~/Downloads/v6_unzipped/blush_sim_teacher_v6 \
        ~/.cache/huggingface/lerobot/krish5831/blush_sim_teacher_v6/.cache/huggingface/trees/<commit>.json

Exit 0 and "ALL <n> FILES MATCH" when every recorded file is there with the recorded size and hash (sha256 for files
the Hub kept in LFS: videos, parquet; the git blob sha1 for the small ones). Files the record doesn't list (the
.cache folder of the Drive copy) are ignored and counted.
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from hub_backup import check  # noqa: E402  (size first, then sha256 / git sha1 in one read)


def record_from_tree(tree_json):
    """hub_backup's record {path: {size, sha256} | {size, sha1}} from a huggingface_hub tree json."""
    files = json.load(open(tree_json))["files"]
    return {p: (dict(size=int(f["size"]), sha256=f["lfs_sha256"]) if f.get("lfs_sha256") else
                dict(size=int(f["size"]), sha1=f["blob_id"])) for p, f in files.items()}


def main():
    copy, tree = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    record = record_from_tree(tree)
    ok, problems = check(record, str(copy))
    extra = [os.path.relpath(os.path.join(d, f), copy) for d, _, fs in os.walk(copy) for f in fs]
    extra = [p for p in extra if p not in record]
    gb = sum(v["size"] for v in record.values()) / 1e9
    print(f"{len(record)} recorded files ({gb:.2f} GB); {len(problems)} problems; {len(extra)} files not in the record "
          f"(e.g. {extra[:3]})")
    for p in problems[:30]:
        print("  ", p)
    print(f"ALL {len(record)} FILES MATCH" if ok else "⚠️ THE COPY DIFFERS FROM THE HUB'S RECORD: don't use it")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
