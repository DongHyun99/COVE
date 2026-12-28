"""Validation-set evaluation of a COVE checkpoint.

    uv run python -m cove.evaluate --checkpoint runs/<run>/best.pt --data-root /data1/MTL

Reports mIoU (segmentation, parsing), RMSE (depth), mErr (normals), maxF (saliency), and
a per-pixel boundary maxF proxy. The paper's boundary odsF requires the BSDS matching
protocol: pass ``--save-dir`` to dump boundary probabilities (and every other
post-processed prediction) as .npy for the offline evaluator.
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from cove import utils
from cove.data import build_dataset
from cove.experts import FrozenExperts
from cove.instructions import load_instructions
from cove.metrics import build_metrics
from cove.model import COVE


def prediction_array(task: str, pred: torch.Tensor) -> np.ndarray:
    """Post-processed prediction of one sample (C, H, W) as a numpy array."""
    if task in ("semantic_segmentation", "human_parsing"):
        return pred.argmax(0).cpu().numpy().astype(np.uint8)
    if task == "saliency_detection":
        return pred.softmax(0)[1].cpu().numpy().astype(np.float32)
    if task == "boundary_detection":
        return pred[0].sigmoid().cpu().numpy().astype(np.float32)
    return pred.cpu().numpy().astype(np.float32)                       # depth (1,H,W) / normals (3,H,W)


@torch.no_grad()
def evaluate(model, experts, loader, instructions, config, device, autocast, save_dir=None, ids=None):
    """Returns (mean val loss, {task: (metric name, value, higher_better)})."""
    model.eval()
    metrics = build_metrics(config, device)
    loss_meter = utils.AverageMeter()
    index = 0
    for batch in tqdm(loader, desc="val", leave=False, disable=not utils.is_main()):
        image = batch["image"].to(device, non_blocking=True)
        labels = {t: batch[t].to(device, non_blocking=True) for t in config.tasks}
        with autocast():
            out = model(image, experts(image), instructions, labels=labels)
        loss_meter.update(out["loss"].item(), image.shape[0])
        for task, meter in metrics.items():
            meter.update(out["predictions"][task].float(), labels[task])
        if save_dir is not None:
            for b in range(image.shape[0]):
                sid = ids[index] if ids is not None else f"{index:05d}"
                for task, pred in out["predictions"].items():
                    path = os.path.join(save_dir, task, f"{sid}.npy")
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    np.save(path, prediction_array(task, pred[b].float()))
                index += 1
    model.train()
    results = {}
    for task, meter in metrics.items():
        meter.reduce()
        results[task] = (meter.name, meter.value(), meter.higher_better)
    return utils.reduce_mean(loss_meter.avg, device), results


def main():
    p = argparse.ArgumentParser(description="Evaluate a COVE checkpoint on the validation split")
    p.add_argument("--checkpoint", required=True,
                   help=".pt file, release directory, or hf://<user>/<repo>/<folder>")
    p.add_argument("--data-root", default="/data1/MTL")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--weights", choices=["ema", "model"], default="ema",
                   help="evaluate the EMA weights (default) or the raw model weights of a training checkpoint")
    p.add_argument("--save-dir", default=None, help="dump post-processed predictions as .npy (single process)")
    p.add_argument("--output", default=None, help="metrics JSON (default: next to the checkpoint; working directory for hf://)")
    args = p.parse_args()

    device = utils.setup_distributed()
    if args.save_dir and utils.is_dist():
        raise ValueError("--save-dir requires a single process")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    state = utils.load_checkpoint(args.checkpoint)
    config = utils.checkpoint_config(state)
    config.query_pretrained = None                       # weights come from the checkpoint
    model = COVE(config).to(device)
    weights = state["ema"]["shadow"] if args.weights == "ema" and "ema" in state else state["model"]
    model.load_state_dict(weights, strict=True)
    experts = FrozenExperts(config).to(device)
    instructions = load_instructions(config).to(device)

    dataset = build_dataset(config, "val", args.data_root)
    sampler = DistributedSampler(dataset, shuffle=False) if utils.is_dist() else None
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    use_bf16 = args.precision == "bf16" and device.type == "cuda"
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else nullcontext
    val_loss, results = evaluate(model, experts, loader, instructions, config, device, autocast,
                                 save_dir=args.save_dir, ids=dataset.ids)
    if utils.is_main():
        print(f"[COVE] {config.dataset} val ({len(dataset)} images) checkpoint={args.checkpoint}")
        for task, (name, value, _) in results.items():
            print(f"  {task:24s} {name:5s} {value:.4f}")
        if args.output:
            output = args.output
        elif args.checkpoint.startswith("hf://"):
            output = args.checkpoint.removeprefix("hf://").strip("/").replace("/", "_") + "_metrics.json"
        else:
            output = os.path.splitext(args.checkpoint.rstrip("/"))[0] + "_metrics.json"
        with open(output, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "weights": args.weights, "val_loss": val_loss,
                       "results": {t: {"metric": n, "value": v} for t, (n, v, _) in results.items()}}, f, indent=2)
        print(f"[COVE] wrote {output}")
    utils.cleanup_distributed()


if __name__ == "__main__":
    main()
