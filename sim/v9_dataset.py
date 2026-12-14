"""v9_dataset.py: the training-side half of sim/v9_inputs.py as a dataset CLASS (K7 2026-12-09: "yea do step 5, 6,
7"). It lives in its own importable module because lerobot's data loader starts its workers with "spawn"
(configs/train.py, dataloader_multiprocessing_context): each worker receives the dataset pickled and has to import
its class by name, which a class made inside a function, or inside a script run as __main__, cannot offer.
⚠️ Never constructed: sim/scripts/train_v9.py takes the dataset lerobot's own train() built, sets its class to
V9Dataset and gives it `_v9` (the settings below). Everything else about the object stays lerobot's.
"""
import torch
from lerobot.datasets import LeRobotDataset

import v9_inputs as v9


class V9Dataset(LeRobotDataset):
    """A LeRobotDataset whose items pass through the v9 changes after lerobot has read them (its own augmentation
    taken off the reader first, see train_v9.py). `_v9` holds:
      cams    {picture key: camera name}
      crop    None or {"frac": share of each side, "cams": [camera names]}: a random crop, before the augmentation
      aug     lerobot's own augmentation (its ImageTransforms) or None
      no_aug  camera names that get no augmentation
      dims    None, or the joints whose labels become offsets from the frame's stored reading
      units   None, or the spread of the noise on the joint readings, per joint, in the dataset's units
      outcome (only with the spec's outcome=D, step 9) {"values": the mark per episode, "drop": D, "none": the value
              of a dropped mark}: appended to the joint readings AFTER their noise (which covers the joints only)
    ⚠️ The random draws come from torch's global generator, which the data loader seeds differently in every
    worker; and the labels are built from the reading BEFORE the noise goes on it."""

    def _v9_item(self, item):
        s = self._v9
        for key, name in s["cams"].items():
            img = item[key]
            if s["crop"] and name in s["crop"]["cams"]:
                img = v9.random_crop(img, s["crop"]["frac"])
            if s["aug"] is not None and name not in s["no_aug"]:
                img = s["aug"](img)
            item[key] = img
        if s["dims"] is not None:
            item[v9.ACTION] = v9.to_offsets(item[v9.ACTION], item[v9.OBS_STATE], s["dims"])
        if s["units"] is not None:
            item[v9.OBS_STATE] = item[v9.OBS_STATE] + torch.randn(s["units"].shape) * s["units"]
        oc = s.get("outcome")
        if oc is not None:
            mark = float(oc["values"][int(item["episode_index"])])
            if oc["drop"] > 0 and float(torch.rand(())) < oc["drop"]:
                mark = oc["none"]
            item[v9.OBS_STATE] = v9.with_outcome(item[v9.OBS_STATE], mark)
        return item

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        return self._v9_item(super().__getitem__(idx))

    def __getitems__(self, indices):                 # what the data loader calls for a whole batch
        return [self._v9_item(item) for item in super().__getitems__(indices)]
