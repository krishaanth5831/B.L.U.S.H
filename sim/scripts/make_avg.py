#!/usr/bin/env python3
"""make_avg.py: the plain average of the weights of several checkpoints of ONE run, saved as a checkpoint folder
eval_truss.py can test (v9 stage A, step 3's question without any training, 2026-12-08: if the 69..128 swing between
checkpoints 1k updates apart is the weights jittering around a good middle, the middle of 33k..37k should score like
the good ones or better; if the average is bad, a running average during training will not rescue the wander either).
    python make_avg.py OUT_PRETRAINED_MODEL CKPT_PRETRAINED_MODEL...
Float tensors are averaged; anything else (integer counters) and every other file (configs, the normaliser's
statistics: identical within a run) come from the MIDDLE checkpoint of the list. ACT's backbone uses
FrozenBatchNorm2d (see sim/scripts/train_laptop.sh), so no statistics need re-estimating after averaging."""
import pathlib
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

out, srcs = pathlib.Path(sys.argv[1]), [pathlib.Path(p) for p in sys.argv[2:]]
assert len(srcs) >= 2, "give at least two checkpoints"
mid = srcs[len(srcs) // 2]
sds = [load_file(str(s / "model.safetensors")) for s in srcs]
assert all(sd.keys() == sds[0].keys() for sd in sds), "the checkpoints do not hold the same tensors"
avg, n_float, n_other, spread = {}, 0, 0, []
for k, v in sds[len(srcs) // 2].items():
    if v.is_floating_point():
        stack = torch.stack([sd[k].double() for sd in sds])
        avg[k] = stack.mean(0).to(v.dtype)
        n_float += 1
        spread.append((float((stack - stack.mean(0)).norm()), float(stack.mean(0).norm())))
    else:
        avg[k] = v.clone()
        n_other += 1
out.mkdir(parents=True, exist_ok=True)
for f in mid.iterdir():
    if f.name != "model.safetensors":
        shutil.copy2(f, out / f.name)
save_file(avg, str(out / "model.safetensors"))
num, den = sum(a * a for a, _ in spread) ** 0.5, sum(b * b for _, b in spread) ** 0.5
print(f"averaged {n_float} float tensors of {len(srcs)} checkpoints ({n_other} others from {mid.parent.name}); "
      f"the checkpoints sit {num / den:.2e} of the weights' size away from their average -> {out}")
