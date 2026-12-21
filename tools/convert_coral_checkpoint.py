"""Convert a schema-2 CoRAL checkpoint (pre-release code base) into a COVE checkpoint.

    uv run python tools/convert_coral_checkpoint.py --src <coral>/pascal_best.pt --dst runs/converted/pascal.pt

Supports the pairwise-composer configuration used in the paper (synergy_fc_init, four
stages, per-task router projections, task block, per-task separable decoder). The
CoRAL router carried a learnable per-(task, head) pair-logit bias initialized at zero;
COVE has no such bias (paper Eq. 6), so it is dropped (|bias| < 0.15 in the released runs).
"""

from __future__ import annotations

import argparse
import re

import torch

from cove.config import preset

RULES = [
    (r"^encoder\.(img_mean|img_std)$", None),
    (r"^router\.pair_logit_bias$", None),
    (r"^encoder\.task_registers$", "query_encoder.registers"),
    (r"^encoder\.patch_embed\.projection\.", "query_encoder.patch_embed."),
    (r"^encoder\.task_proj\.", "query_encoder.instruction_proj."),
    (r"^encoder\.", "query_encoder."),
    (r"^router\.mlp\.0\.", "router.fc1."),
    (r"^router\.mlp\.3\.", "router.fc2."),
    (r"^synergy\.endpoint_bank\.", "composer.endpoints."),
    (r"^synergy\.pair_stacks\.([^.]+)\.first_proj\.", r"composer.pairs.\1.init_proj."),
    (r"^synergy\.pair_stacks\.([^.]+)\.stages\.", r"composer.pairs.\1.levels."),
    (r"^synergy\.pair_stacks\.", "composer.pairs."),
    (r"^decoder\.([^.]+)\.stages\.(\d+)\.up\.conv\.", r"decoders.\1.decoder.stages.\2.up."),
    (r"^decoder\.([^.]+)\.", r"decoders.\1.decoder."),
    (r"^task_block\.blocks\.([^.]+)\.last\.", r"decoders.\1.block."),
    (r"^heads\.([^.]+)\.", r"decoders.\1.head."),
]


def convert_state(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        for pattern, repl in RULES:
            if re.search(pattern, key):
                if repl is not None:
                    out[re.sub(pattern, repl, key)] = value
                break
        else:
            out[key] = value
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    args = p.parse_args()

    src = torch.load(args.src, map_location="cpu", weights_only=False)
    arch = src["architecture_config"]
    if not (arch.get("synergy_fc_init") and arch.get("task_block") and arch.get("router_task_proj")
            and arch.get("decoder_separable") and arch.get("norm_type") == "rmsnorm"):
        raise ValueError("only the paper configuration of CoRAL checkpoints can be converted")
    config = preset(arch["dataset"])
    config.normal_cos_weight = float(arch["normal_cos_weight"])
    config.cf_weight = float(arch.get("cf_weight", 0.0))
    if config.cf_weight > 0:
        config.cf_kappa = float(arch["cf_tau"])
    for t, spec in arch["task"].items():
        config.tasks[t]["weight"] = spec["weight"]

    from cove.model import COVE
    from cove.utils import save_checkpoint

    config.query_pretrained = None
    model = COVE(config)
    model.load_state_dict(convert_state(src["ema"]["shadow"] if "ema" in src else src["model"]), strict=True)
    save_checkpoint(args.dst, model, config, step=src["step"], epoch=src["epoch"])
    print(f"converted {args.src} ({'EMA' if 'ema' in src else 'raw'} weights, step {src['step']}) -> {args.dst}")


if __name__ == "__main__":
    main()
