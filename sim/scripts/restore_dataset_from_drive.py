#!/usr/bin/env python3
"""restore_dataset_from_drive.py: put a B.L.U.S.H dataset back together from Google Drive with its RESTORE.json.

Since the close-out of 2026-12-20 (round 4 of the Drive transfers, outputs/notes/2026-12-20_closeout/) two datasets are
kept on Drive as the files Drive did not hold yet plus a RESTORE.json:
    Datasets/blush_sim_teacher_v9_s5/             the best policy's training set (2,398 episodes, 320x240)
    Datasets/blush_sim_teacher_v9_policy_v1_s5/   step 9's training set (4,398 episodes)
Their other files are byte copies of files in Datasets/blush_sim_teacher_v8_s5/ (and, for step 9's set, in
Datasets/blush_sim_teacher_v9_s5/). RESTORE.json lists every file of the dataset: its path, bytes, sha256 and the
Drive path (under MyDrive) that holds those bytes. (v7_s5 and v8_s5 need no rebuilding: each is a whole plain folder
in Datasets/, copied from the Hub on 2026-12-12 and 2026-12-06, equal to the laptop's copies file by file.)

In Colab, with Drive mounted (from google.colab import drive; drive.mount("/content/drive")):
    python restore_dataset_from_drive.py --drive /content/drive/MyDrive \
        --dataset blush_sim_teacher_v9_s5 --out /content/blush_sim_teacher_v9_s5
Every file is copied to <out>/<path> and its size and sha256 are checked; any difference stops the run (the bad copy
is removed). Then LeRobot can read <out> (or push it to a private Hub repo for the laptop: harvest/datasets.md).

--map PREFIX=DIR reads a Drive path that starts with PREFIX from DIR instead (the laptop test of 2026-12-20 used it
to point at the lerobot cache), and --link makes hard links instead of copies (only on one file system).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drive", required=True, help="the mounted MyDrive folder, e.g. /content/drive/MyDrive")
    ap.add_argument("--dataset", required=True, help="e.g. blush_sim_teacher_v9_s5")
    ap.add_argument("--out", required=True, help="the folder to build (must not exist yet)")
    ap.add_argument("--restore-json", help="default: <drive>/01 Robotics data (Vinea)/Datasets/<dataset>/RESTORE.json")
    ap.add_argument("--map", action="append", default=[], metavar="PREFIX=DIR")
    ap.add_argument("--link", action="store_true", help="hard links instead of copies")
    a = ap.parse_args()
    maps = [m.split("=", 1) for m in a.map]

    def local(drive_path):
        for prefix, d in maps:
            if drive_path == prefix or drive_path.startswith(prefix + "/"):
                return os.path.join(d, drive_path[len(prefix):].lstrip("/"))
        return os.path.join(a.drive, drive_path)

    rj = a.restore_json or local(f"01 Robotics data (Vinea)/Datasets/{a.dataset}/RESTORE.json")
    doc = json.load(open(rj))
    assert doc["dataset"].endswith("/" + a.dataset), f"{rj} is for {doc['dataset']}, not {a.dataset}"
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists: give a new folder")
    total = sum(f["bytes"] for f in doc["files"])
    print(f"{a.dataset}: {len(doc['files'])} files, {total / 1e9:.2f} GB, {doc['episodes']} episodes -> {a.out}", flush=True)
    done = 0
    for i, f in enumerate(doc["files"], 1):
        src, dst = local(f["drive"]), os.path.join(a.out, f["path"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if a.link:
            os.link(src, dst)
        else:
            shutil.copyfile(src, dst)
        size, digest = os.path.getsize(dst), sha256(dst)
        if size != f["bytes"] or digest != f["sha256"]:
            if not a.link:
                os.remove(dst)
            sys.exit(f"FAIL {f['path']}: from {f['drive']} got {size} bytes, sha256 {digest[:16]}..., "
                     f"want {f['bytes']}, {f['sha256'][:16]}...")
        done += size
        if i % 25 == 0 or i == len(doc["files"]):
            print(f"  {i}/{len(doc['files'])} files, {done / 1e9:.2f} of {total / 1e9:.2f} GB, every sha256 so far equal",
                  flush=True)
    print(f"PASS: {a.dataset} rebuilt in {a.out}, all {len(doc['files'])} files equal to RESTORE.json (size + sha256)")


if __name__ == "__main__":
    main()
