"""Per-task dense decoder and prediction heads.

Each task owns: a transformer block on its orchestrated tokens, a three-stage x2
upsampling conv decoder (32 -> 64 -> 128 -> 256, depthwise-separable convs with a
re-injected bottleneck shortcut per stage), and a head that upsamples to the full
512x512 resolution and applies the task-specific output activation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cove.config import COVEConfig
from cove.model.layers import TransformerBlock, to_grid


def group_norm(channels: int, per_group: int = 16) -> nn.GroupNorm:
    groups = max(1, channels // per_group)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def sep_conv3x3(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch),
        nn.Conv2d(in_ch, out_ch, kernel_size=1),
    )


class ResidualConvUnit(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = group_norm(channels)
        self.conv1 = sep_conv3x3(channels, channels)
        self.norm2 = group_norm(channels)
        self.conv2 = sep_conv3x3(channels, channels)

    def forward(self, x):
        h = self.conv1(F.gelu(self.norm1(x)))
        return x + self.conv2(F.gelu(self.norm2(h)))


class DecoderStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bottleneck_ch: int, num_rcu: int):
        super().__init__()
        self.up = sep_conv3x3(in_ch, out_ch)
        self.norm = group_norm(out_ch)
        self.blocks = nn.Sequential(*[ResidualConvUnit(out_ch) for _ in range(num_rcu)])
        self.shortcut = nn.Conv2d(bottleneck_ch, out_ch, kernel_size=1)
        self.shortcut_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, bottleneck):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.blocks(F.gelu(self.norm(self.up(x))))
        res = F.interpolate(self.shortcut(bottleneck), size=h.shape[-2:], mode="bilinear", align_corners=False)
        return h + self.shortcut_scale * res


class Decoder(nn.Module):
    def __init__(self, config: COVEConfig):
        super().__init__()
        chans = list(config.decoder_channels)
        ins = [config.hidden_size] + chans[:-1]
        self.stages = nn.ModuleList([
            DecoderStage(i, o, config.hidden_size, config.decoder_rcu) for i, o in zip(ins, chans)
        ])

    def forward(self, tokens):
        bottleneck = to_grid(tokens)
        x = bottleneck
        for stage in self.stages:
            x = stage(x, bottleneck)
        return x


class Head(nn.Module):
    def __init__(self, config: COVEConfig, in_ch: int, out_ch: int):
        super().__init__()
        w = max(out_ch, config.head_hidden_size)
        self.image_size = config.image_size
        self.reduce = nn.Conv2d(in_ch, w, kernel_size=1)
        self.norm = group_norm(w)
        self.refine = sep_conv3x3(w, w)
        self.norm2 = group_norm(w)
        self.blocks = nn.Sequential(*[ResidualConvUnit(w) for _ in range(config.head_refine_blocks)])
        self.predictor = sep_conv3x3(w, out_ch)

    def forward(self, x):
        r = F.gelu(self.norm(self.reduce(x)))
        r = F.interpolate(r, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        h = self.blocks(F.gelu(self.norm2(self.refine(r))))
        return self.predictor(h)


class TaskDecoder(nn.Module):
    """Orchestrated tokens (B, N, d) -> task prediction (B, C, H, W) after output activation."""

    def __init__(self, config: COVEConfig, task: str):
        super().__init__()
        self.task = task
        self.block = TransformerBlock(config.hidden_size, config.num_heads,
                                      config.hidden_size * config.task_block_ffn_ratio, config.rms_norm_eps)
        self.decoder = Decoder(config)
        self.head = Head(config, config.decoder_channels[-1], config.tasks[task]["channels"])
        self.min_depth, self.max_depth = config.min_depth, config.max_depth

    def forward(self, tokens):
        out = self.head(self.decoder(self.block(tokens)))
        if self.task == "depth_estimation":
            return self.min_depth + (self.max_depth - self.min_depth) * torch.sigmoid(out)
        if self.task == "surface_normal":
            return F.normalize(out, p=2, dim=1, eps=1e-6)
        return out                                   # logits (segmentation / saliency / boundary)
