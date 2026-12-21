"""NYUDv2 multi-task dataset (raw MTI-Net layout at <root>/NYUDv2).

Layout:
  images/{id}.png        uint8 RGB
  segmentation/{id}.png   uint8 0=void, 1..40 classes  -> remap label-1, void->255
  depth/{id}.npy          float32 metres (valid where >0)
  normals/{id}.png        uint8 3ch -> (x/255)*2-1 -> unit normals
  edge/{id}.png           uint8 {0,255} -> {0,1}
  gt_sets/{split}.txt     plain id list

Returns a sample dict of (C,H,W) float tensors (image in [0,1]); the transform
(per-task resize/crop/flip) + Finalize cast to loss-ready shapes.
"""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from cove.data.transforms import IMAGE_KEY, train_transform, val_transform

NYUD_TASKS = ("semantic_segmentation", "depth_estimation", "surface_normal", "boundary_detection")


def _load_rgb(path):
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _decode_normal(path):
    n = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
    return torch.from_numpy(n).permute(2, 0, 1).contiguous()


class NYUDDataset(Dataset):
    def __init__(self, root, split="train", tasks=NYUD_TASKS, transform=None):
        self.root = root
        self.tasks = list(tasks)
        with open(os.path.join(root, "gt_sets", f"{split}.txt")) as f:
            self.ids = [ln.strip() for ln in f if ln.strip()]
        self.transform = transform if transform is not None else (
            train_transform() if split == "train" else val_transform())

    def __len__(self):
        return len(self.ids)

    def _load_label(self, task, sid):
        r = self.root
        if task == "semantic_segmentation":
            seg = np.asarray(Image.open(os.path.join(r, "segmentation", f"{sid}.png")), dtype=np.int64)
            seg = seg - 1            # 1..40 -> 0..39
            seg[seg < 0] = 255       # void(0) -> ignore
            return torch.from_numpy(seg).unsqueeze(0).float()
        if task == "depth_estimation":
            d = np.load(os.path.join(r, "depth", f"{sid}.npy")).astype(np.float32)
            return torch.from_numpy(d).unsqueeze(0)
        if task == "surface_normal":
            return _decode_normal(os.path.join(r, "normals", f"{sid}.png"))
        if task == "boundary_detection":
            e = np.asarray(Image.open(os.path.join(r, "edge", f"{sid}.png")), dtype=np.float32) / 255.0
            return torch.from_numpy(e).unsqueeze(0)
        raise KeyError(f"unknown NYUD task '{task}'")

    def __getitem__(self, idx):
        sid = self.ids[idx]
        sample = {IMAGE_KEY: _load_rgb(os.path.join(self.root, "images", f"{sid}.png"))}
        for t in self.tasks:
            sample[t] = self._load_label(t, sid)
        return self.transform(sample)
