#!/usr/bin/env python3
"""Unpacks files Chrome downloads from Drive as they finish, without anyone answering Chrome's save prompt (the same
way as outputs/notes/2026-11-30_downsample/pieces_harvest.py): a finished file is recognised by its size, then its
sha256, in a manifest (lines: bytes sha256 name [drive id]); a match is unpacked with tar into --dest and noted in
--done. Chrome's temp and .crdownload files are only read; a file Chrome renamed to its real name is removed once
unpacked (the original stays on Drive).

    python3 sim/scripts/drive_harvest.py --manifest old_runs_MANIFEST.txt --dest <repo>/outputs/train \
        --done done.txt [names]
Used 2026-12-01 for the six old run tars of the all-policy evals (outputs/notes/2026-12-01_all_evals/). ⚠️ A waiting
Chrome download can vanish (3 of 6 that morning): if the temp files stop growing, queue the download again.
"""
import argparse
import hashlib
import pathlib
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--dest", required=True)
ap.add_argument("--done", required=True)
ap.add_argument("--min-new", type=int, default=0, help="return once this many new files are unpacked")
ap.add_argument("--wait-s", type=float, default=7200)
ap.add_argument("names", nargs="*", help="the files to wait for (default: every file in the manifest)")
a = ap.parse_args()
HOME = pathlib.Path.home()
man = {}
for line in open(a.manifest):
    p = line.split()
    if len(p) >= 3 and p[0].isdigit():
        man[p[2]] = (int(p[0]), p[1])
sizes = {s for s, _ in man.values()}
want = set(a.names or man)
done_f = pathlib.Path(a.done)
pathlib.Path(a.dest).mkdir(parents=True, exist_ok=True)


def done():
    return set(done_f.read_text().split()) if done_f.exists() else set()


def candidates():
    out = []
    for d in (HOME / "Downloads", HOME / "Desktop"):
        out += list(d.glob(".com.google.Chrome.*")) + list(d.glob("*.crdownload"))
        out += [d / n for n in man if (d / n).exists()]
    return [p for p in out if p.is_file()]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


start, seen, checked, t0 = done(), {}, {}, time.time()
while want - done() and time.time() - t0 < a.wait_s and not (a.min_new and len(done() - start) >= a.min_new):
    for p in candidates():
        try:
            size = p.stat().st_size
        except FileNotFoundError:
            continue
        last = seen.get(p)
        if not last or last[0] != size:
            seen[p] = (size, time.time())
            continue
        if size not in sizes or time.time() - last[1] < 30 or checked.get(p, (None,))[0] == size:
            continue
        sha = sha256(p)
        checked[p] = (size, sha)
        hit = [n for n, (s, h) in man.items() if s == size and h == sha]
        if not hit or hit[0] in done():
            continue
        r = subprocess.run(["tar", "-xf", str(p), "-C", a.dest], capture_output=True, text=True)
        if r.returncode:
            print(f"{time.strftime('%H:%M')} {hit[0]}: tar failed: {r.stderr[-300:]}", flush=True)
            continue
        with open(done_f, "a") as f:
            f.write(hit[0] + "\n")
        gone = ""
        if p.name == hit[0]:
            p.unlink()
            gone = ", file removed"
        print(f"{time.strftime('%H:%M')} {hit[0]}: sha256 OK, unpacked into {a.dest} (from {p.name}{gone})", flush=True)
    time.sleep(20)
left = sorted(want - done())
print(f"unpacked: {len(done())} of {len(man)}" + (f"; still waiting for {left}" if left else ""))
sys.exit(0 if not left or (a.min_new and len(done() - start) >= a.min_new) else 1)
