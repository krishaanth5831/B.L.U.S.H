#!/usr/bin/env python3
"""Watch a Colab training run from the laptop through the Hub (the v8 run on the free T4, K7 2026-12-04: "make sure
to monitor the colab incase it stops by itself, so you can restart it ... give updates every 5k steps").

sim/colab_train_act_v8.ipynb pushes its training log to the side repo's logs/ every 5 minutes, but only while the
log changes. So a log that has gone quiet means the session has stopped (or lost its network), whatever the Colab
tab shows.

    python sim/scripts/colab_wait.py RUN MODEL_REPO AUX_REPO --status
        where the run is: the step in the newest log, how old that log is, the checkpoints on the Hub, the tests done
    python sim/scripts/colab_wait.py RUN MODEL_REPO AUX_REPO --step 5000
        waits, then ends with one of
          exit 0  the 25-scene test of that step is in: prints the checkpoint table
          exit 3  STOPPED: that step is not on the Hub yet and the log has been quiet for --stale-min minutes
          exit 4  --timeout-min is over
    python sim/scripts/colab_wait.py RUN MODEL_REPO AUX_REPO --hub-step 2500
        the same waiting and the same exits, but done as soon as that step's checkpoint is complete on the Hub
        (weights AND training state: what a restart needs); no test is waited for
⚠️ Run it IPv4-only on the home Wi-Fi (the IPv6 route to huggingface.co is dead, memory note 2026-11-28):
    systemd-run --user --wait --pipe -q -p "RestrictAddressFamilies=AF_INET AF_UNIX AF_NETLINK" bash -c "..."
Needs the lerobot-mj4 env (huggingface_hub) and the HF token on the laptop. Reads only; changes nothing on the Hub.
"""
import argparse
import datetime as dt
import re
import sys
import time

from huggingface_hub import HfApi, hf_hub_download

import checkpoint_table

POLL_S = 120                                      # the log comes every 5 min, a 25-scene test takes about 15


def hub_state(api, model_repo, aux_repo):
    """(steps of the complete checkpoints, newest log's name, its age in minutes, the progress bar's last reading,
    its last metrics line)."""
    parts = {}
    for f in api.list_repo_files(model_repo):
        p = f.split("/")
        if len(p) >= 3 and p[0] == "checkpoints" and p[1].isdigit():
            parts.setdefault(int(p[1]), set()).add(p[2])
    steps = sorted(s for s, have in parts.items() if {"pretrained_model", "training_state"} <= have)
    logs = sorted(f for f in api.list_repo_files(aux_repo) if f.startswith("logs/"))
    if not logs:
        return steps, None, None, None, ""
    newest = logs[-1]                             # the names carry the session's start time, so the last one is newest
    commits = api.list_repo_commits(aux_repo)
    age = (dt.datetime.now(dt.timezone.utc) - commits[0].created_at).total_seconds() / 60
    text = open(hf_hub_download(aux_repo, newest, force_download=True), errors="replace").read()
    at = re.findall(r"(\d+)/(\d+) \[", text)      # tqdm's "12345/50000 [": exact, the INFO lines round to "12K"
    metrics = [ln for ln in text.replace("\r", "\n").split("\n") if "updt_s:" in ln]
    # ⚠️ after a restart the bar counts the steps that were left ("1123/47500" = 1,123 steps into this session)
    return steps, newest, age, (f"{at[-1][0]}/{at[-1][1]} of this session" if at else None), (
        metrics[-1][-150:] if metrics else "")


def tested(run, scenes):
    return sorted({k[0] for k, v in checkpoint_table.load(run, scenes).items() if not k[1] and "alone" in v})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("model_repo"); ap.add_argument("aux_repo")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--step", type=int, help="wait for the test of this step")
    ap.add_argument("--hub-step", type=int, help="wait only until this step's checkpoint is complete on the Hub")
    ap.add_argument("--scenes", type=int, default=25)
    ap.add_argument("--stale-min", type=float, default=25, help="a log this quiet = the session has stopped (it is "
                    "pushed every 5 min; a checkpoint push or a Hub hiccup can skip one or two)")
    ap.add_argument("--timeout-min", type=float, default=600)
    a = ap.parse_args()
    api = HfApi()

    def line():
        steps, newest, age, at, metrics = hub_state(api, a.model_repo, a.aux_repo)
        print(f"{time.strftime('%m-%d %H:%M')} | step {at} | log {newest} is {age:.0f} min old | on the Hub: "
              f"{[s // 100 / 10 for s in steps]}k | tested ({a.scenes} scenes): {[s // 1000 for s in tested(a.run, a.scenes)]}k"
              if newest else f"{time.strftime('%m-%d %H:%M')} | no log on the Hub yet | on the Hub: {steps}", flush=True)
        if metrics:
            print("   " + metrics, flush=True)
        return steps, age

    want = a.hub_step if a.hub_step is not None else a.step   # the step whose checkpoint is waited for
    if a.status or want is None:
        line()
        print(checkpoint_table.table(a.run, a.scenes))
        return 0
    t0 = time.time()
    while True:
        if a.hub_step is None and a.step in tested(a.run, a.scenes):
            line()
            print(checkpoint_table.table(a.run, a.scenes))
            return 0
        try:
            steps, _newest, age, _at, _metrics = hub_state(api, a.model_repo, a.aux_repo)
            if a.hub_step in steps:               # --hub-step: on the Hub with weights and training state
                print(f"checkpoint {a.hub_step} is complete on the Hub")
                line()
                return 0
            if want not in steps:                 # still to be trained: is the session alive?
                if age is not None and age > a.stale_min:
                    print(f"STOPPED? step {want} is not on the Hub and the log has been quiet for {age:.0f} min")
                    line()
                    return 3
        except Exception as e:                    # a network blip on the laptop is not a stopped session
            print(f"{time.strftime('%H:%M')} Hub not reached ({type(e).__name__}), trying again", flush=True)
        if time.time() - t0 > a.timeout_min * 60:
            print(f"timeout after {a.timeout_min:.0f} min")
            try:
                line()
            except Exception:
                pass
            return 4
        time.sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main())
