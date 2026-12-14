#!/usr/bin/env python3
"""read_train_config.py TRAIN_CONFIG_JSON: one line with the settings a run was really saved with (seed, updates,
rate, scheduler, weight average), read back from a checkpoint's train_config.json. The v9 chain prints it after
every training (sim/scripts/gpu_chain.sh), so a switch that did not take effect shows up in the log."""
import json
import sys

c = json.load(open(sys.argv[1]))
acc = ((c.get("accelerator") or {}).get("gradient_accumulation") or {}).get("steps") or 1
opt, sch, ema, pol = c.get("optimizer") or {}, c.get("scheduler"), c.get("ema") or {}, c.get("policy") or {}
if sch:
    sched = (f"{sch.get('type')} warm-up {sch.get('num_warmup_steps')} decay {sch.get('num_decay_steps')} "
             f"peak {sch.get('peak_lr')} -> {sch.get('decay_lr')}")
else:
    sched = "none"
avg = "off"
if ema.get("enable"):
    avg = f"on (decay {ema.get('decay')})" if ema.get("decay") else "on"
print(f"seed {c.get('seed')}, {c.get('steps')} loop steps = {c.get('steps', 0) // acc} updates of "
      f"{c.get('batch_size')} x {acc}, save every {c.get('save_freq')} loop steps, optimizer rate {opt.get('lr')} "
      f"(policy {pol.get('optimizer_lr')} / backbone {pol.get('optimizer_lr_backbone')}), "
      f"weight decay {opt.get('weight_decay')}, scheduler {sched}, running average {avg}")
