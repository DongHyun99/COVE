"""NYUD-v2 / PASCAL-Context multi-task datasets (MTI-Net layout) and transforms.

Samples are dicts of tensors with the image as RGB in [0, 1]; expert-specific
normalization happens inside ``FrozenExperts``.
"""

import os

from cove.data.nyud import NYUDDataset
from cove.data.pascal import PASCALContextDataset


def build_dataset(config, split: str, root: str):
    """``root`` contains ``NYUDv2/`` and/or ``PASCALContext/``."""
    tasks = list(config.tasks)
    if config.dataset == "NYUD":
        return NYUDDataset(os.path.join(root, "NYUDv2"), split, tasks)
    if config.dataset == "PASCAL":
        return PASCALContextDataset(os.path.join(root, "PASCALContext"), split, tasks)
    raise ValueError(f"unknown dataset {config.dataset!r}")


__all__ = ["NYUDDataset", "PASCALContextDataset", "build_dataset"]
