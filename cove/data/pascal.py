"""PASCAL-Context multi-task dataset (raw MTI-Net layout at <root>/PASCALContext).

Layout:
  JPEGImages/{id}.jpg
  semseg/pascal-context/{id}.png   uint8 0..20 (0=bg valid), ignore=255
  normals_distill/{id}.png         uint8 3ch -> unit normals
  sal_distill/{id}.png             uint8 -> /255 -> {0,1}
  human_parts/{id}.mat             PASCAL-Part struct -> 6 person parts + bg (255 if no person ann)
  pascal-context/trainval/{id}.mat LabelMap uint16 (459-class) -> boundary via label change
  ImageSets/Context/{split}.txt    master id list
  ImageSets/Parts/{split}.txt      JSON dict; ids with human-part annotation

Returns a sample dict of (C,H,W) float tensors (image in [0,1]).
"""

import json
import os

import numpy as np
import scipy.io as sio
import torch
from PIL import Image
from torch.utils.data import Dataset

from cove.data.transforms import IMAGE_KEY, train_transform, val_transform

PASCAL_TASKS = ("semantic_segmentation", "human_parsing", "saliency_detection",
                "surface_normal", "boundary_detection")

# fine PASCAL-Part name -> coarse 6-part id (0=bg). Standard PASCAL-Person-Part scheme.
_PERSON_PART = {
    "head": 1, "hair": 1, "lear": 1, "rear": 1, "lebrow": 1, "rebrow": 1,
    "leye": 1, "reye": 1, "nose": 1, "mouth": 1, "neck": 1,
    "torso": 2,
    "luarm": 3, "ruarm": 3,
    "llarm": 4, "rlarm": 4, "lhand": 4, "rhand": 4,
    "luleg": 5, "ruleg": 5,
    "llleg": 6, "rlleg": 6, "lfoot": 6, "rfoot": 6,
}


def _load_rgb(path):
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _decode_normal(path):
    n = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
    return torch.from_numpy(n).permute(2, 0, 1).contiguous()


def _label_to_edge(lab):
    """1-px boundary where the (459-class) label changes between 4-neighbours."""
    lab = torch.from_numpy(lab.astype(np.int64))
    e = torch.zeros_like(lab, dtype=torch.bool)
    dh = lab[1:, :] != lab[:-1, :]
    dw = lab[:, 1:] != lab[:, :-1]
    e[1:, :] |= dh; e[:-1, :] |= dh
    e[:, 1:] |= dw; e[:, :-1] |= dw
    return e.float().unsqueeze(0)


class PASCALContextDataset(Dataset):
    def __init__(self, root, split="train", tasks=PASCAL_TASKS, transform=None):
        self.root = root
        self.tasks = list(tasks)
        with open(os.path.join(root, "ImageSets", "Context", f"{split}.txt")) as f:
            self.ids = [ln.strip() for ln in f if ln.strip()]
        self.parts_ids = set()
        if "human_parsing" in self.tasks:
            with open(os.path.join(root, "ImageSets", "Parts", f"{split}.txt")) as f:
                self.parts_ids = set(json.load(f).keys())
        self.transform = transform if transform is not None else (
            train_transform() if split == "train" else val_transform())

    def __len__(self):
        return len(self.ids)

    def _human_parts(self, sid, hw):
        if sid not in self.parts_ids:
            return torch.full((1, *hw), 255.0)          # no annotation -> ignore
        m = sio.loadmat(os.path.join(self.root, "human_parts", f"{sid}.mat"),
                        struct_as_record=False, squeeze_me=True)
        out = np.zeros(hw, dtype=np.int64)               # bg = 0
        for o in np.atleast_1d(m["anno"].objects):
            if str(getattr(o, "class")) != "person":
                continue
            parts = getattr(o, "parts", None)
            if parts is None or np.size(parts) == 0:
                continue
            for p in np.atleast_1d(parts):
                pid = _PERSON_PART.get(str(p.part_name))
                if pid is not None:
                    out[np.asarray(p.mask, dtype=bool)] = pid
        return torch.from_numpy(out).unsqueeze(0).float()

    def _load_label(self, task, sid, hw):
        r = self.root
        if task == "semantic_segmentation":
            s = np.asarray(Image.open(os.path.join(r, "semseg", "pascal-context", f"{sid}.png")), dtype=np.int64)
            return torch.from_numpy(s).unsqueeze(0).float()
        if task == "saliency_detection":
            s = np.asarray(Image.open(os.path.join(r, "sal_distill", f"{sid}.png")), dtype=np.float32) / 255.0
            return torch.from_numpy((s > 0.5).astype(np.float32)).unsqueeze(0)
        if task == "surface_normal":
            return _decode_normal(os.path.join(r, "normals_distill", f"{sid}.png"))
        if task == "human_parsing":
            return self._human_parts(sid, hw)
        if task == "boundary_detection":
            lab = sio.loadmat(os.path.join(r, "pascal-context", "trainval", f"{sid}.mat"))["LabelMap"]
            return _label_to_edge(lab)
        raise KeyError(f"unknown PASCAL task '{task}'")

    def __getitem__(self, idx):
        sid = self.ids[idx]
        img = _load_rgb(os.path.join(self.root, "JPEGImages", f"{sid}.jpg"))
        hw = (img.shape[-2], img.shape[-1])
        sample = {IMAGE_KEY: img}
        for t in self.tasks:
            sample[t] = self._load_label(t, sid, hw)
        return self.transform(sample)
