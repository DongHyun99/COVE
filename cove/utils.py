"""Distributed helpers, EMA, LR schedule, and checkpoint I/O."""

from __future__ import annotations

import copy
import json
import math
import os
import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

from cove.config import COVEConfig

# ---- distributed -----------------------------------------------------------


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if is_dist() else 0


def world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return rank() == 0


def setup_distributed():
    """Initialize from torchrun env vars; single process otherwise. Returns the device."""
    if "RANK" not in os.environ:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    return torch.device("cuda", local_rank)


def cleanup_distributed():
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


def barrier():
    if is_dist():
        dist.barrier()


def reduce_mean(value: float, device) -> float:
    if not is_dist():
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return (t / world_size()).item()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unwrap(model):
    model = model.module if hasattr(model, "module") else model
    return getattr(model, "_orig_mod", model)


class AverageMeter:
    def __init__(self):
        self.sum, self.count = 0.0, 0

    def update(self, value, n: int = 1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


# ---- optimization ----------------------------------------------------------


def param_groups(model, weight_decay: float):
    """AdamW groups: no weight decay on biases, norms, and other 1-D parameters."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class WarmupCosine:
    """Linear warmup, then cosine decay from the base LR to ``base * min_lr_ratio`` (per step)."""

    def __init__(self, optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float):
        self.optimizer = optimizer
        self.total_steps = max(1, total_steps)
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.last_step = -1
        self.step()

    def scale(self, step: int) -> float:
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        progress = min(1.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def step(self):
        self.last_step += 1
        s = self.scale(self.last_step)
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * s

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self):
        return {"last_step": self.last_step, "base_lrs": self.base_lrs, "total_steps": self.total_steps,
                "warmup_steps": self.warmup_steps, "min_lr_ratio": self.min_lr_ratio}

    def load_state_dict(self, state):
        self.total_steps = state["total_steps"]
        self.warmup_steps = state["warmup_steps"]
        self.min_lr_ratio = state["min_lr_ratio"]
        self.base_lrs = state["base_lrs"]
        self.last_step = state["last_step"] - 1
        self.step()


class ModelEMA:
    """EMA of model weights with timm-style warmup of the decay."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.num_updates = 0
        self.shadow = copy.deepcopy(unwrap(model)).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        live = unwrap(model).state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(live[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(live[k])

    @contextmanager
    def apply(self, model):
        """Temporarily load the EMA weights into ``model``."""
        target = unwrap(model)
        backup = copy.deepcopy(target.state_dict())
        target.load_state_dict(self.shadow.state_dict())
        try:
            yield
        finally:
            target.load_state_dict(backup)

    def state_dict(self):
        return {"shadow": self.shadow.state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, state):
        self.shadow.load_state_dict(state["shadow"])
        self.num_updates = state["num_updates"]


# ---- checkpoints -----------------------------------------------------------


def save_checkpoint(path, model, config: COVEConfig, step: int, epoch: int, optimizer=None, scheduler=None,
                    ema=None):
    if not is_main():
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {"config": config.to_dict(), "model": unwrap(model).state_dict(), "step": step, "epoch": epoch}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if ema is not None:
        state["ema"] = ema.state_dict()
    torch.save(state, path)


def export_release(state: dict, out_dir: str):
    """Write a released checkpoint: ``config.json`` + ``model.safetensors`` (trainable modules only)."""
    os.makedirs(out_dir, exist_ok=True)
    weights = {k: v.contiguous() for k, v in state["model"].items()}
    save_file(weights, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(state["config"], f, indent=2)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    """Load a training ``.pt`` file, a release directory, or ``hf://<user>/<repo>/<folder>``."""
    if path.startswith("hf://"):
        user, repo, folder = path.removeprefix("hf://").strip("/").split("/", 2)
        root = snapshot_download(f"{user}/{repo}", allow_patterns=[f"{folder}/*"])
        path = os.path.join(root, folder)
    if os.path.isdir(path):
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
        return {"config": config, "model": load_file(os.path.join(path, "model.safetensors"), device=map_location)}
    return torch.load(path, map_location=map_location, weights_only=False)


def checkpoint_config(state: dict) -> COVEConfig:
    return COVEConfig.from_dict(state["config"])
