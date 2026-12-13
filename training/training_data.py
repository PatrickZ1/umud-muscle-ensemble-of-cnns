"""Reads the training data that ``dataset/build_dataset.py`` writes (file formats: dataset/README.md)."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from augmentation import draw_parameters, vertical_scale

SIZE = 512


def load_info(folder):
    return pd.read_csv(Path(folder) / "info.csv", index_col="id", dtype={"id": str})


class TrainingData(torch.utils.data.Dataset):
    """Images with the targets of one task, "direct" or "segmentation".

    With ``augment``, each sample also contains random parameters, with which ``augmentation.augment`` changes the whole batch on the GPU.
    They depend only on the epoch and on the position of the sample, so a training run can be repeated exactly.
    """

    def __init__(self, folder, ids, task, augment):
        self.folder, self.ids, self.task, self.augment, self.epoch = Path(folder), list(ids), task, augment, 0
        self.info = load_info(folder)
        self.row = {name: i for i, name in enumerate(self.info.index)}
        self.arrays = {name: np.load(self.folder / f"{name}.npy", mmap_mode="r")
                       for name in ("images", "valid", "edges", "fascicle_angle", "fascicle_kappa")}

    def __len__(self):
        return len(self.ids)

    def direct_targets(self, name):
        edges = np.array(self.arrays["edges"][self.row[name]])
        known = np.isfinite(edges)
        row = self.info.at[name, "fascicle_row"]
        direction, kappa = np.zeros((2, SIZE, SIZE), np.float32), np.zeros((SIZE, SIZE), np.float32)
        if row >= 0:
            angle = self.arrays["fascicle_angle"][row].astype(np.float32) / 65535 * np.pi - np.pi / 2
            direction = np.stack([np.cos(2 * angle), np.sin(2 * angle)]).astype(np.float32)
            kappa = self.arrays["fascicle_kappa"][row].astype(np.float32)
        return {"direction": direction, "kappa": kappa, "has_fascicles": np.bool_(row >= 0),
                "edges": np.where(known, edges, 0).astype(np.float32), "edges_known": known}

    def segmentation_targets(self, name):
        with np.load(self.folder / "segmentation" / f"{name}.npz") as labels:
            return {"masks": np.concatenate([labels["aponeurosis"], labels["fascicle"][None]]).astype(np.float32) / 255,
                    "aponeurosis_weight": labels["aponeurosis_weight"].astype(np.float32) / 255, "fascicle_class": labels["fascicle_class"]}

    def __getitem__(self, i):
        name = self.ids[i]
        row = self.row[name]
        sample = {"image": (self.arrays["images"][row].astype(np.float32) - 127.5)[None] / 127.5,
                  "valid": np.unpackbits(self.arrays["valid"][row], axis=-1).astype(bool)}
        sample |= self.direct_targets(name) if self.task == "direct" else self.segmentation_targets(name)
        mm_per_px = self.info.at[name, "mm_per_px"]
        if self.augment:
            parameters = draw_parameters(np.random.default_rng([0, self.epoch, i]))
            mm_per_px *= vertical_scale(parameters)
            sample |= parameters
        return sample | {"mm_per_px": np.float32(mm_per_px)}
