"""COVE training (DDP via torchrun).

    torchrun --standalone --nproc_per_node=8 -m cove.train --dataset NYUD --data-root /data1/MTL

Defaults reproduce the paper recipe: AdamW (lr 5e-4, wd 0.01), global batch 32 (8 x 4),
5,000 (NYUD-v2) / 31,200 (PASCAL-Context) steps, 10% linear warmup then cosine decay to
5e-6, bf16 autocast, Gaussian routing noise sigma_0 = 1.0 cosine-decayed to zero, and
L = L_task + 0.5 L_cf with CCA enabled after 500 steps and applied every other step.
Evaluation uses an EMA of the weights (decay 0.9998).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from cove import cca, utils
from cove.config import EXPERTS, preset
from cove.data import build_dataset
from cove.evaluate import evaluate
from cove.experts import FrozenExperts
from cove.instructions import load_instructions
from cove.model import COVE

DEFAULT_STEPS = {"NYUD": 5000, "PASCAL": 31200}


def parse_args():
    p = argparse.ArgumentParser(description="Train COVE")
    p.add_argument("--dataset", choices=["NYUD", "PASCAL"], required=True)
    p.add_argument("--data-root", default="/data1/MTL")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--run-name", default=None)
    p.add_argument("--batch-size", type=int, default=4, help="per-GPU batch size")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=None, help="default: 5000 (NYUD) / 31200 (PASCAL)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--min-lr-ratio", type=float, default=0.01, help="final LR = lr * ratio (5e-6)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.9998)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--eval-interval-epochs", type=int, default=5)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None, help="resume from runs/<run>/last.pt")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", default="cove")
    # Model / CCA overrides for ablations (defaults = paper).
    p.add_argument("--experts", default=None, help=f"comma-separated subset of {sorted(EXPERTS)}")
    p.add_argument("--no-composer", action="store_true", help="route raw experts only")
    p.add_argument("--noise-sigma0", type=float, default=None)
    p.add_argument("--cf-weight", type=float, default=None, help="lambda_cf (0 disables CCA)")
    p.add_argument("--cf-kappa", type=float, default=None)
    p.add_argument("--cf-warmup", type=int, default=None)
    p.add_argument("--cf-period", type=int, default=None)
    return p.parse_args()


def build_config(args):
    config = preset(args.dataset)
    if args.experts:
        names = [n.strip() for n in args.experts.split(",") if n.strip()]
        unknown = sorted(set(names) - set(EXPERTS))
        if unknown:
            raise ValueError(f"unknown experts {unknown}")
        config.experts = {n: dict(EXPERTS[n]) for n in names}
    if args.no_composer:
        config.use_composer = False
    for field in ("noise_sigma0", "cf_weight", "cf_kappa", "cf_warmup", "cf_period"):
        value = getattr(args, field)
        if value is not None:
            setattr(config, field, value)
    config.__post_init__()
    return config


def make_loader(config, args, split):
    dataset = build_dataset(config, split, args.data_root)
    train = split == "train"
    sampler = DistributedSampler(dataset, shuffle=train, drop_last=train) if utils.is_dist() else None
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, shuffle=train and sampler is None,
                        num_workers=args.workers, pin_memory=True, drop_last=train,
                        persistent_workers=args.workers > 0)
    return loader, sampler


def aggregate_score(results) -> float:
    """Mean signed log-metric over tasks (higher is better).

    Differences between epochs approximate the average relative improvement (Delta_m), without
    needing per-task reference scores.
    """
    logs = [math.log(max(v, 1e-8)) * (1 if higher else -1) for _, v, higher in results.values()]
    return sum(logs) / len(logs)


def main():
    args = parse_args()
    device = utils.setup_distributed()
    utils.set_seed(args.seed + utils.rank())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    resume = utils.load_checkpoint(args.resume) if args.resume else None
    config = utils.checkpoint_config(resume) if resume else build_config(args)
    if resume:
        out_dir = os.path.dirname(args.resume)
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(args.out_dir, f"{args.run_name or config.dataset.lower()}_{stamp}")
        if utils.is_dist():
            holder = [out_dir]
            torch.distributed.broadcast_object_list(holder, src=0)
            out_dir = holder[0]
    if utils.is_main():
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump({"config": config.to_dict(), "args": vars(args)}, f, indent=2)

    # Instruction embeddings: rank 0 computes the cache, other ranks read it.
    if utils.is_main():
        load_instructions(config)
    utils.barrier()
    instructions = load_instructions(config, compute=False).to(device)

    experts = FrozenExperts(config).to(device)
    model = COVE(config).to(device)
    if resume:
        model.load_state_dict(resume["model"])
    ema = utils.ModelEMA(model, args.ema_decay)
    if utils.is_dist():
        model = DDP(model, device_ids=[device.index])

    optimizer = torch.optim.AdamW(utils.param_groups(utils.unwrap(model), args.weight_decay), lr=args.lr,
                                  fused=device.type == "cuda")
    train_loader, train_sampler = make_loader(config, args, "train")
    val_loader, _ = make_loader(config, args, "val")
    total_steps = args.max_steps or DEFAULT_STEPS[config.dataset]
    scheduler = utils.WarmupCosine(optimizer, total_steps, round(args.warmup_ratio * total_steps), args.min_lr_ratio)

    step, epoch = 0, 0
    if resume:
        # A resumed run continues its original schedule (total steps live in the scheduler state).
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        ema.load_state_dict(resume["ema"])
        step, epoch = resume["step"], resume["epoch"]
        total_steps = scheduler.total_steps

    use_bf16 = args.precision == "bf16" and device.type == "cuda"

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)

    n_params = sum(p.numel() for p in utils.unwrap(model).parameters())
    n_frozen = sum(p.numel() for p in experts.parameters())
    wandb_run = None
    if utils.is_main():
        print(f"[COVE] {config.dataset} tasks={list(config.tasks)} candidates={utils.unwrap(model).candidate_names}")
        print(f"[COVE] params: trainable {n_params / 1e6:.1f}M + frozen experts {n_frozen / 1e6:.1f}M; "
              f"steps={total_steps} ({len(train_loader)}/epoch) world={utils.world_size()} out={out_dir}")
        if args.wandb:
            import wandb
            wandb_run = wandb.init(project=args.wandb_project, name=os.path.basename(out_dir),
                                   config={"config": config.to_dict(), "args": vars(args)}, resume="allow")

    best_path = os.path.join(out_dir, "best.json")
    best = {}
    if resume and os.path.exists(best_path):
        with open(best_path) as f:
            best = json.load(f)
    done = step >= total_steps
    while not done:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        meter, t0 = utils.AverageMeter(), time.time()
        bar = tqdm(train_loader, desc=f"epoch {epoch}", leave=False, disable=not utils.is_main())
        for batch in bar:
            image = batch["image"].to(device, non_blocking=True)
            labels = {t: batch[t].to(device, non_blocking=True) for t in config.tasks}
            sigma = cca.noise_sigma(config.noise_sigma0, step, total_steps)
            cf_active = config.cf_weight > 0 and step >= config.cf_warmup and step % config.cf_period == 0
            with autocast():
                out = model(image, experts(image), instructions, labels=labels, noise_sigma=sigma,
                            compute_cf=cf_active)
            loss = out["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            step += 1
            meter.update(loss.item(), image.shape[0])

            if utils.is_main() and step % args.log_interval == 0:
                lr = scheduler.get_last_lr()[0]
                bar.set_postfix(loss=f"{meter.avg:.4f}", lr=f"{lr:.2e}")
                if wandb_run is not None:
                    names = utils.unwrap(model).candidate_names
                    routing = out["routing_weights"].detach().float().mean(dim=(0, 2, 3))   # (T, K)
                    log = {"train/loss": loss.item(), "train/lr": lr, "train/noise_sigma": sigma}
                    log.update({f"train/loss_{t}": v.item() for t, v in out["task_losses"].items()})
                    for t, task in enumerate(config.tasks):
                        log.update({f"routing/{task}/{n}": routing[t, k].item() for k, n in enumerate(names)})
                    if "cf_loss" in out:
                        log["train/cf_loss"] = out["cf_loss"].item()
                        log.update({f"cf_target/{n}": v for n, v in zip(names, out["cf_target_mean"].tolist())})
                        log.update({f"cf_gap/{n}": v for n, v in zip(names, out["cf_gap_mean"].tolist())})
                    wandb_run.log(log, step=step)
            if step >= total_steps:
                done = True
                break

        train_loss = utils.reduce_mean(meter.avg, device)
        if utils.is_main():
            print(f"[epoch {epoch}] step {step} train_loss {train_loss:.4f} ({time.time() - t0:.0f}s)", flush=True)

        if (epoch + 1) % args.eval_interval_epochs == 0 or done:
            with ema.apply(model):
                val_loss, results = evaluate(model, experts, val_loader, instructions, config, device, autocast)
                if utils.is_main():
                    print(f"[epoch {epoch}] val_loss {val_loss:.4f} " + " ".join(
                        f"{t}/{n} {v:.4f}" for t, (n, v, _) in results.items()), flush=True)
                    if wandb_run is not None:
                        wandb_run.log({"val/loss": val_loss, **{f"val/{t}_{n}": v for t, (n, v, _) in results.items()}},
                                      step=step)
                # Best checkpoints store the evaluated EMA weights only.
                candidates = {"best": (aggregate_score(results), True)}
                candidates.update({f"best_{t}": (v, higher) for t, (_, v, higher) in results.items()})
                for name, (value, higher) in candidates.items():
                    prev = best.get(name)
                    if prev is None or (value > prev if higher else value < prev):
                        best[name] = value
                        utils.save_checkpoint(os.path.join(out_dir, f"{name}.pt"), model, config, step, epoch + 1)
                if utils.is_main():
                    with open(best_path, "w") as f:
                        json.dump(best, f, indent=2)
            utils.save_checkpoint(os.path.join(out_dir, "last.pt"), model, config, step, epoch + 1,
                                  optimizer=optimizer, scheduler=scheduler, ema=ema)
            utils.barrier()
        epoch += 1

    if utils.is_main():
        with ema.apply(model):
            utils.save_checkpoint(os.path.join(out_dir, "final.pt"), model, config, step, epoch)
    if wandb_run is not None:
        wandb_run.finish()
    utils.cleanup_distributed()


if __name__ == "__main__":
    main()
