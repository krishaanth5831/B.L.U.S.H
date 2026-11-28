#!/usr/bin/env python3
"""Take ONE episode out of a finalized part of dataset v6 without re-compressing a single picture, so that the parts
can be merged again (merge_parts.py) and the merge still passes the picture gate.

    python scripts/v6_drop_episode.py krish5831/blush_sim_teacher_v6_new_p06 --seed 10100475 \
        --why "the carried truss knocks the camera post (was episode 953 of the merge); K7 2026-11-28"

(from sim/, env lerobot-mj4. Run once, 2026-11-28, with exactly this line: K7 on the episode of notes section 29,
"i want that episode out". Dataset v6 has 1,398 episodes since.)

Why not lerobot's own tool as it is: dataset_tools.delete_episodes (lerobot-edit-dataset) RE-ENCODES the video file
the episode sat in, so every other episode of that file comes out as a copy of a copy, and the picture gate
(picture_store.py) then fails on them, rightly. Dataset v6 stores every frame by itself (H.264, g 1), so the other
episodes' frames can be copied as the stored packets they are. This script runs lerobot's delete_episodes with only
its video function swapped for that packet copy: the numbers, the per-episode records and the stats stay lerobot's
own work.

What it does, in this order:
  1. moves the part aside as <part>_asrecorded (a name merge_parts.py and v6_check.py do not pick up),
  2. writes the part again under its own name, without the episode,
  3. carries the picture gate file: the episode's row out, the later rows renumbered,
  4. writes a NEW attempt log beside the old one (v6_check.py reads a part's newest log): the scene is listed as
     taken out, the later episodes are numbered one lower. The old log stays as it is,
  5. proves the result (exit 1 if one of these fails, with the lines that put the part back):
       - the stored-video settings and every other feature are unchanged,
       - every kept episode's numbers (joint readings, commands, cue numbers, time stamps) are the same bit for bit,
       - EVERY kept frame of every camera decodes to the same pixels as before,
       - the frames lerobot's reader hands out for the first, a middle and the last frame of every episode are
         the same as before (that is the check on the new time stamps),
       - the picture gate passes on the part.
Afterwards: scripts/v6_check.py parts on the part, then the merge again.

⚠️ In the merge every episode behind the dropped one moves up by one number. Analyses written before (notes
section 29, the state logs' session.json) name episodes by the old numbers.
⚠️ The part is then one short of its plan in the dropped scene's zone, and v6_check.py says so. Filling it again
is a new recording (v6_seed_plan.py --topup), which needs K7's go.
"""
import argparse
import datetime
import glob
import hashlib
import json
import pathlib
import shutil
import sys

import av
import numpy as np

import v6_check as vc       # same folder; puts sim/ on the path
import picture_store

ASIDE = "_asrecorded"       # suffix of the part as it was recorded. ⚠️ Must not end in _pNN: that is how
#                             merge_parts.py and v6_check.py pick the parts (re.search(r"_p\d{2}$", name))
SAME_READER_FRAMES = 3      # frames per episode compared through lerobot's reader: first, middle, last


def keep_copy(input_path, output_path, episodes_to_keep, fps, video_encoder=None):
    """Stands in for lerobot's dataset_tools._keep_episodes_from_video_with_av (same arguments): the frames of the
    half-open ranges [start, end), as the stored packets they are, renumbered from 0 at the same spacing.
    ⚠️ Only right for a video in which every frame is a key frame, with no reordering: checked on every packet."""
    ranges = sorted(episodes_to_keep)
    want = sum(e - s for s, e in ranges)
    tmp = pathlib.Path(str(output_path) + ".copying.mp4")
    src = av.open(str(input_path))
    s_in = src.streams.video[0]
    dst = av.open(str(tmp), mode="w", options={"movflags": "faststart"})    # as lerobot's concatenate_video_files
    s_out = dst.add_stream_from_template(template=s_in, opaque=True)
    s_out.time_base = s_in.time_base
    n = kept = 0
    pts0 = step = None
    for pkt in src.demux(s_in):
        if pkt.dts is None:         # the demuxer's closing packet
            continue
        if not pkt.is_keyframe or pkt.pts != pkt.dts:
            raise RuntimeError(f"{input_path}: frame {n} is not a key frame by itself (key {pkt.is_keyframe}, "
                               f"pts {pkt.pts}, dts {pkt.dts}): a packet copy would not be lossless here")
        if n == 0:
            pts0 = pkt.pts
        elif n == 1:
            step = pkt.pts - pts0
        if n and pkt.pts != pts0 + n * step:
            raise RuntimeError(f"{input_path}: frame {n} is not evenly spaced (pts {pkt.pts}, expected "
                               f"{pts0 + n * step})")
        if any(s <= n < e for s, e in ranges):
            pkt.pts = pkt.dts = pts0 if not kept else pts0 + kept * (step if step is not None else pkt.duration)
            pkt.stream = s_out
            dst.mux(pkt)
            kept += 1
        n += 1
    dst.close()
    src.close()
    if kept != want or ranges[-1][1] > n:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{input_path}: copied {kept} frames, wanted {want} (the file has {n})")
    shutil.move(tmp, output_path)
    print(f"      {pathlib.Path(input_path).parent.parent.name}/{pathlib.Path(input_path).name}: {kept} of {n} "
          f"frames copied as stored")


def frame_prints(root, cam):
    """sha1 of every decoded frame (the decoder's own planes, before any colour conversion) of one camera, over
    the camera's files in order = the part's frames in order."""
    out = []
    for f in sorted(glob.glob(str(root / "videos" / f"observation.images.{cam}" / "chunk-*" / "file-*.mp4"))):
        with av.open(f) as c:
            for fr in c.decode(video=0):
                out.append(hashlib.sha1(fr.to_ndarray().tobytes()).digest())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", help="repo id of the part, e.g. krish5831/blush_sim_teacher_v6_new_p06")
    ap.add_argument("--seed", type=int, required=True, help="the scene of the episode to take out")
    ap.add_argument("--why", required=True, help="one line for the new attempt log: why, and who decided")
    a = ap.parse_args()
    part = vc.home() / a.part
    aside = part.with_name(part.name + ASIDE)
    if aside.exists():
        sys.exit(f"⚠️ {aside} exists already: an episode was taken out of this part before (nothing was changed)")
    log, rows = vc.log_rows(a.part)
    hit = [r for r in rows if r.get("seed") == a.seed and r.get("kept") and "episode_index" in r]
    if len(hit) != 1:
        sys.exit(f"⚠️ {len(hit)} kept episodes of seed {a.seed} in {log} (nothing was changed)")
    k = hit[0]["episode_index"]
    before = vc.info(part)
    print(f"{a.part}: {before['total_episodes']} episodes, {before['total_frames']} frames; taking out episode {k} "
          f"(seed {a.seed}); log {log.name}")

    from lerobot.datasets import LeRobotDataset, dataset_tools
    part.rename(aside)
    undo = (f"   to put the part back:  rm -r {part}  &&  mv {aside} {part}   (and delete the new log, if one "
            f"was written)")
    try:
        old = LeRobotDataset(a.part, root=aside)
        e_old = old.meta.episodes[k]
        cut = (int(e_old["dataset_from_index"]), int(e_old["dataset_to_index"]))
        dataset_tools._keep_episodes_from_video_with_av = keep_copy
        new = dataset_tools.delete_episodes(old, [k], output_dir=part, repo_id=a.part)
        # 3. the gate file
        gate_rows = [json.loads(x) for x in open(aside / picture_store.GATE_FILE) if x.strip()]
        if [r["episode"] for r in gate_rows] != list(range(before["total_episodes"])):
            raise RuntimeError("the gate file does not list every episode once, in order")
        with open(part / picture_store.GATE_FILE, "w") as g:
            for r in gate_rows:
                if r["episode"] != k:
                    r["episode"] -= r["episode"] > k
                    g.write(json.dumps(r) + "\n")
    except BaseException:
        print("⚠️ stopped before the part was whole again.\n" + undo)
        raise

    # 4. the new attempt log (the old one is not touched)
    new_log = vc.LOG_DIR / f"{part.name}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    with open(new_log, "w") as g:
        for line in open(log):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("summary"):
                r = {**r, "kept": vc.info(part)["total_episodes"], "taken_out": [a.seed], "copied_from": log.name}
            elif r.get("seed") == a.seed and r.get("kept") and r.get("episode_index") == k:
                r = {**{x: y for x, y in r.items() if x != "episode_index"}, "kept": False,
                     "reason": f"taken out afterwards: {a.why}", "was_episode_index": k}
            elif r.get("kept") and r.get("episode_index", -1) > k:
                r = {**r, "episode_index": r["episode_index"] - 1}
            g.write(json.dumps(r) + "\n")
    print(f"   new attempt log {new_log.name} (the old one stays)")

    # 5. the proofs
    bad = []

    def say(ok, text):
        print(f"   {'ok ' if ok else '⚠️ '} {text}")
        if not ok:
            bad.append(text)

    after = vc.info(part)
    n_cut = cut[1] - cut[0]
    say((after["total_episodes"], after["total_frames"]) == (before["total_episodes"] - 1,
                                                              before["total_frames"] - n_cut),
        f"{after['total_episodes']} episodes, {after['total_frames']} frames ({n_cut} frames out)")
    same = {x: after.get(x) == before.get(x) for x in before if x not in ("total_episodes", "total_frames", "splits")}
    say(all(same.values()), "features (stored-video settings included), frame rate and file sizes as before"
        + ("" if all(same.values()) else f": NOT {[x for x, y in same.items() if not y]}"))
    A, B = vc.numbers(aside), vc.numbers(part)
    A = A[A["episode_index"] != k].reset_index(drop=True)
    cols = [c for c in A.columns if c not in ("episode_index", "index")]
    diff = [c for c in cols if np.stack(A[c].to_numpy()).tobytes() != np.stack(B[c].to_numpy()).tobytes()]
    moved = (A["episode_index"] - (A["episode_index"] > k)).to_numpy()
    say(len(A) == len(B) and not diff and (moved == B["episode_index"].to_numpy()).all()
        and (B["index"].to_numpy() == np.arange(len(B))).all(),
        f"the kept episodes' numbers are the same bit for bit ({', '.join(cols)}), renumbered without a gap"
        + (f": NOT {diff}" if diff else ""))
    for cam in vc.CAMS:
        pa, pb = frame_prints(aside, cam), frame_prints(part, cam)
        say(len(pa) == before["total_frames"] and pa[:cut[0]] + pa[cut[1]:] == pb,
            f"camera {cam}: all {len(pb)} kept frames decode to the same pixels as before")
    wrong = 0
    for e in range(before["total_episodes"]):
        if e == k:
            continue
        eo, en = old.meta.episodes[e], new.meta.episodes[e - (e > k)]
        n = int(eo["dataset_to_index"]) - int(eo["dataset_from_index"])
        for j in sorted({0, n // 2, n - 1})[:SAME_READER_FRAMES]:
            x, y = old[int(eo["dataset_from_index"]) + j], new[int(en["dataset_from_index"]) + j]
            wrong += any(not (x[f"observation.images.{c}"] == y[f"observation.images.{c}"]).all() for c in vc.CAMS)
    say(not wrong, "lerobot's reader hands out the same pictures for the first, middle and last frame of every "
        "episode" + (f": NOT in {wrong} frames" if wrong else ""))
    checked, failed = picture_store.gate(a.part, root=part)
    say(checked == 2 * len(vc.CAMS) * after["total_episodes"] and not failed,
        f"picture gate: {checked} fingerprints, {len(failed)} differ")
    if bad:
        print("⚠️ the part FAILS a proof: do not merge it.\n" + undo)
        return 1
    print(f"the part passes. The part as recorded is in {aside.name} (delete it with the other parts).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
