#!/usr/bin/env python3
"""Blend checkpoints of ONE training run into one policy: the plain average of their weights (K7 2026-11-29, Day 1:
"blend 15k-25k", a free stand-in for a learning rate that falls at the end, or an average of the weights over
training, without training anything; act_teacher_v6b64 ran at a constant 3e-5 and peaked at 20k).
    python sim/scripts/blend_checkpoints.py outputs/train/act_teacher_v6b64 015000 020000 025000 \
        --out outputs/train/act_teacher_v6b64_blend/checkpoints/blend_15k_20k_25k
Writes <out>/pretrained_model: model.safetensors = the mean of the listed checkpoints' floating-point tensors;
everything else (config, normaliser stats, train_config) copied from the MIDDLE checkpoint, after checking that the
normaliser stats are the same in all of them (same dataset). Integer tensors (counters) are copied, not averaged.
⚠️ Only checkpoints of the same run (same start, same data): an average of unrelated networks is noise.
⚠️ The output folder is not named by a step, so pick_checkpoint.py and checkpoint_table.py never mistake it for one;
test it with eval_truss.py directly, with --log-dir outside outputs/eval.
Run in the lerobot-mj4 env (torch + safetensors).
"""
import argparse
import pathlib
import shutil

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("steps", nargs="+")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    src = [a.run / "checkpoints" / s / "pretrained_model" for s in a.steps]
    mid = src[len(src) // 2]
    for name in ("policy_preprocessor_step_3_normalizer_processor.safetensors",
                 "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
        ref = load_file(mid / name)
        for p in src:
            other = load_file(p / name)
            # ⚠️ compare the values, not the tensor shapes: act_teacher_v7s5b64's 020000 (saved before the 2026-12-01
            # resume) stores 56 count / index entries as shape (1,) or (1, 1, 1), 030000 and 040000 (saved after it)
            # as shape (); every value is the same, and the action un-normaliser is byte-identical
            assert ref.keys() == other.keys() and all(torch.equal(ref[k].reshape(-1), other[k].reshape(-1))
                                                      for k in ref), (p, name)
    sds = [load_file(p / "model.safetensors") for p in src]
    keys = sds[0].keys()
    assert all(sd.keys() == keys for sd in sds)
    out = {}
    for k in keys:
        if sds[0][k].is_floating_point():
            out[k] = torch.stack([sd[k].float() for sd in sds]).mean(0).to(sds[0][k].dtype).contiguous()
        else:
            out[k] = sds[len(sds) // 2][k]
    dst = a.out / "pretrained_model"
    dst.mkdir(parents=True, exist_ok=False)
    for f in mid.iterdir():
        if f.is_file() and not f.name.startswith(".") and f.name != "model.safetensors":
            shutil.copy2(f, dst / f.name)
    save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})
    diff = max(float((out[k].float() - sds[len(sds) // 2][k].float()).abs().max()) for k in keys
               if sds[0][k].is_floating_point())
    (dst / "BLEND.txt").write_text(f"mean of {', '.join(str(p) for p in src)}\n"
                                   f"largest change of a weight against {mid.parent.name}: {diff:.3g}\n")
    print(f"wrote {dst} ({len(keys)} tensors; largest change against {mid.parent.name}: {diff:.3g})")


if __name__ == "__main__":
    main()
