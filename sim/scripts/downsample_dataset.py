#!/usr/bin/env python3
"""A dataset of this project with its pictures at a smaller size (K7 2026-11-30: "lets test the downsampling and how
that works on the laptop first and see the results and then we will go for colab based on what is a better option").

    python scripts/downsample_dataset.py krish5831/blush_sim_teacher_v7_wobble_p01 --scale 0.5   # -> ..._p01_s05
    (from sim/, env lerobot-mj4; HF_LEROBOT_HOME as for every script here)

Every video file is decoded the way training reads it (picture_store._decode: lerobot's decoder), each frame is shrunk
with cv2 INTER_AREA and stored again with the dataset's own setting (picture_store.encoder(): H.264 one frame at a
time, qp 23), through lerobot's encode call from PNG files as the recorder does. Frame k stays frame k, so the episodes'
timestamps hold; the data (parquet) and the episode metadata are copied as they are, info.json gets the new shapes.
The picture gate is made anew: for frames 0 and 30 of every episode and camera the fingerprint of that shrunk frame
sent through the encoder ALONE; picture_store.gate then reads the new videos back as training does and must match
(each stored frame depends on its own picture only). eval_truss.py --img-scale gives a policy the same pictures:
through_encoder(full size) -> shrunk the same way -> through_encoder.
⚠️ Training this dataset needs the laptop's tests to run with --img-scale (the policy's input shape is the small one).
"""
import argparse
import json
import pathlib
import shutil
import sys
import tempfile

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import picture_store as ps  # noqa: E402

CHUNK = 100                      # frames decoded at a time (640x480x3 x 100 = 92 MB): ⚠️ 300 per worker x 6 workers
                                 # hit a 7 GB memory cap (OOM-killed on wobble p03, 2026-11-30)


def shrink(img, scale):
    """The one shrinking step, shared with eval_truss.py --img-scale (even sizes: H.264 4:2:0)."""
    h, w = img.shape[:2]
    size = (int(round(w * scale / 2)) * 2, int(round(h * scale / 2)) * 2)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def n_frames(path):
    import av
    with av.open(str(path)) as c:
        return c.streams.video[0].frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="repo id of a local dataset (HF_LEROBOT_HOME)")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="repo id of the result (default <src>_s5 for 0.5)")
    ap.add_argument("--workers", type=int, default=1, help="video files shrunk at once (each in its own process)")
    a = ap.parse_args()
    from lerobot.utils.constants import HF_LEROBOT_HOME
    src = HF_LEROBOT_HOME / a.src
    out_id = a.out or f"{a.src}_s{str(a.scale).replace('.', '').lstrip('0')}"
    dst = HF_LEROBOT_HOME / out_id
    if dst.exists():
        sys.exit(f"⚠️ {dst} exists already")
    info = json.load(open(src / "meta" / "info.json"))
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("videos", "picture_gate.jsonl", ".cache", ".claude"))
    jobs = [(str(f), str(dst / f.relative_to(src)), str(dst), a.scale)
            for cam in cams for f in sorted((src / "videos" / cam).glob("chunk-*/file-*.mp4"))]
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for line in pool.imap_unordered(_shrink_file, jobs):
                print(line, flush=True)
    else:
        for j in jobs:
            print(_shrink_file(j), flush=True)
    for cam in cams:                                 # the new shapes
        ft = info["features"][cam]
        h, w = ft["shape"][:2] if ft.get("names", [""])[0] == "height" else ft["shape"][1:]
        h2, w2 = int(round(h * a.scale / 2)) * 2, int(round(w * a.scale / 2)) * 2
        ft["shape"] = [h2, w2, 3] if ft.get("names", [""])[0] == "height" else [3, h2, w2]
        if "info" in ft:
            ft["info"]["video.height"], ft["info"]["video.width"] = h2, w2
    json.dump(info, open(dst / "meta" / "info.json", "w"), indent=4)
    _new_gate(src, dst, cams, a.scale)
    checked, failed = ps.gate(out_id, root=dst)
    if failed or not checked:
        sys.exit(f"⚠️ {out_id} FAILS the picture gate ({len(failed)} of {checked}): do not train on it")
    print(f"done: {dst}")


def _shrink_file(job):
    """One video file: decoded as training reads it, shrunk, stored again with the dataset's setting."""
    f, out, dst, scale = job
    f, out = pathlib.Path(f), pathlib.Path(out)
    n = n_frames(f)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst) as td:         # PNGs on disk, not in /tmp (RAM)
        d = pathlib.Path(td)
        for k0 in range(0, n, CHUNK):
            for k, img in enumerate(_decode_from(f, k0, min(CHUNK, n - k0)), start=k0):
                cv2.imwrite(str(d / f"frame-{k:06d}.png"), cv2.cvtColor(shrink(img, scale), cv2.COLOR_RGB2BGR))
        from lerobot.datasets.video_utils import encode_video_frames
        encode_video_frames(d, out, ps.FPS, video_encoder=ps.encoder(), overwrite=True, log_level=None)
    return f"{out.relative_to(dst)}: {n} frames"


def _decode_from(path, k0, n):
    from lerobot.datasets.video_utils import decode_video_frames
    fr = decode_video_frames(str(path), [(k0 + k) / ps.FPS for k in range(n)], 1e-3, backend=ps.backend(),
                             return_uint8=True)
    return [x.permute(1, 2, 0).numpy() for x in fr]


def _new_gate(src, dst, cams, scale):
    """picture_gate.jsonl of the shrunk dataset: frames 0 and 30 of every episode, read from the ORIGINAL as
    training reads it, shrunk, sent through the encoder alone, fingerprinted."""
    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset(src.relative_to(src.parent.parent).as_posix(), root=src)
    rows = []
    for e in range(ds.meta.total_episodes):
        ep = ds.meta.episodes[e]
        i0, n = int(ep["dataset_from_index"]), int(ep["dataset_to_index"]) - int(ep["dataset_from_index"])
        frames = {}
        for k in ps.GATE_FRAMES:
            if k >= n:
                continue
            item = ds[i0 + k]
            frames[str(k)] = {}
            for cam in cams:
                img = (item[cam].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                frames[str(k)][cam.split(".")[-1]] = ps.fingerprint(ps.through_encoder(shrink(img, scale)))
        rows.append(dict(episode=e, frames=frames))
    with open(dst / ps.GATE_FILE, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
