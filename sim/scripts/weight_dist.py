#!/usr/bin/env python3
"""weight_dist.py A B: how far apart two checkpoints' weights are (the square root of the summed squared differences of
every float tensor: the measure of stage A's 3.0-3.1 per 1k updates), and the size of A's weights for scale.
A and B are pretrained_model folders. CPU only."""
import sys

from safetensors.torch import load_file

a, b = (load_file(p.rstrip("/") + "/model.safetensors") for p in sys.argv[1:3])
d = sum(((a[k].double() - b[k].double()) ** 2).sum().item() for k in a if a[k].is_floating_point()) ** 0.5
size = sum((a[k].double() ** 2).sum().item() for k in a if a[k].is_floating_point()) ** 0.5
print(f"{d:.2f} apart (weights' size {size:.1f})")
