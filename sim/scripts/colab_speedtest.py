#!/usr/bin/env python3
"""How fast does a Colab machine train the v8 recipe? A short lerobot-train run on ONE small part of the data
(2026-12-04: the free T4 has 2 CPU cores and every step of 64 decodes 192 pictures on them; the 35 GB training set
was still uploading, and K7 should know early how long 50k steps take).

In a Colab cell, after the notebook's cells 1-3 (lerobot installed, HF_TOKEN in the environment):
    !wget -q -O /content/st.py https://raw.githubusercontent.com/krishaanth5831/B.L.U.S.H/dev/sim/scripts/colab_speedtest.py && python /content/st.py 100 fp16
On Kaggle (2026-12-05) the same after cells 1-3, with /kaggle/temp/blush/st.py; the work folder is found below.
Arguments: steps (default 100), precision no | fp16 | bf16 (default fp16), workers (default the core count, at
least 2). Pushes nothing to the Hub. The flags are sim/colab_train_act_v8.ipynb's COMMON without the left-out
episodes (this part has none of them to leave out).
⚠️ A speed check only: 28 episodes in 3 video files, where the real set has 2,334 in 222.
"""
import os
import re
import shutil
import subprocess
import sys
import threading

from huggingface_hub import snapshot_download

DS = "krish5831/blush_sim_teacher_v8s5_straight_p00"   # 28 rescues at 320x240, 0.3 GB (on the Hub for this check)
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
prec = sys.argv[2] if len(sys.argv) > 2 else "fp16"
workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(2, min(12, os.cpu_count()))
# the notebook's work folder (its cell 1): /content on Colab, /kaggle/temp/blush on Kaggle
WORK = "/kaggle/temp/blush" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(WORK, exist_ok=True)
home = os.environ.setdefault("HF_LEROBOT_HOME", f"{WORK}/lerobot_home")
snapshot_download(DS, repo_type="dataset", local_dir=f"{home}/{DS}")
os.environ["LEROBOT_VIDEO_DECODER_CACHE_SIZE"] = "226"  # as the run (train_laptop.sh: every video file stays open)
out = f"{WORK}/speedtest_{prec}_{workers}"
shutil.rmtree(out, ignore_errors=True)
cmd = ["lerobot-train", f"--dataset.repo_id={DS}", "--dataset.image_transforms.enable=true",
       "--dataset.video_backend=torchcodec", "--policy.type=act", "--policy.device=cuda", "--policy.dropout=0.0",
       "--policy.optimizer_lr=3e-5", "--policy.optimizer_lr_backbone=3e-5", "--policy.optimizer_weight_decay=1e-4",
       "--batch_size=64", f"--num_workers={workers}", "--wandb.enable=false", f"--steps={steps}",
       f"--save_freq={steps}", "--log_freq=20", "--policy.push_to_hub=false", f"--output_dir={out}",
       "--job_name=speedtest"]
if prec != "no":                                    # lerobot reads a literal "no" as False: leave the flag out
    cmd.append(f"--accelerator.mixed_precision={prec}")
peak, low, stop = [0], [1e9], threading.Event()


def watch():
    while not stop.wait(2):
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        peak[0] = max(peak[0], int(r.stdout.split()[0])) if r.stdout.strip() else peak[0]
        free = [int(ln.split()[1]) / 1e6 for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")]
        low[0] = min(low[0], free[0]) if free else low[0]


threading.Thread(target=watch, daemon=True).start()
env = dict(os.environ, TQDM_MININTERVAL="30", PYTHONUNBUFFERED="1")
pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
lines = []
for line in pr.stdout:
    lines.append(line)
    if "updt_s:" in line or "Error" in line or "error" in line or "Traceback" in line or "num_frames" in line:
        print(line.replace("\r", "\n").strip()[-400:], flush=True)
pr.wait()
stop.set()
if pr.returncode != 0:
    print("".join(lines)[-4000:])
    sys.exit(f"lerobot-train stopped with exit {pr.returncode}")
m = [ln for ln in "".join(lines).replace("\r", "\n").split("\n") if "updt_s:" in ln]
updt, data = (float(re.search(p, m[-1]).group(1)) for p in (r"updt_s:([\d.]+)", r"data_s:([\d.]+)"))
print(f"\nSPEED ({prec}, batch 64, {workers} workers, {os.cpu_count()} cores): {updt:.3f} s per step on the GPU + "
      f"{data:.3f} s waiting for pictures = {updt + data:.2f} s per step -> 50k steps = "
      f"{50000 * (updt + data) / 3600:.1f} h, 5k steps every {5000 * (updt + data) / 60:.0f} min; "
      f"peak GPU memory {peak[0] / 1024:.1f} GB, least RAM left free {low[0]:.1f} GB")
