"""Per-expert alignment MLPs mapping heterogeneous expert features to a shared d-dim space."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from cove.config import COVEConfig


class AlignMLP(nn.Module):
    """LN -> Linear -> GELU -> Linear, residual on the normalized input, output LN.

    The output LayerNorm puts every expert on a common scale so that no high-norm expert
    dominates the magnitude-sensitive dot-product routing.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, eps=eps)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.norm_out = nn.LayerNorm(out_dim, eps=eps)
        self.residual = in_dim == out_dim

    def forward(self, x):
        xn = self.norm(x)
        h = self.fc2(F.gelu(self.fc1(xn)))
        return self.norm_out(xn + h if self.residual else h)


class ExpertAligner(nn.Module):
    """One MLP per (expert, block): {expert: {block: (B,N,D_e)}} -> {expert: {block: (B,N,d)}}."""

    def __init__(self, config: COVEConfig):
        super().__init__()
        self.mlps = nn.ModuleDict({
            name: nn.ModuleDict({
                f"block_{b:02d}": AlignMLP(spec["hidden_size"], config.aligner_hidden_size,
                                           config.hidden_size, config.layer_norm_eps)
                for b in config.expert_blocks
            })
            for name, spec in config.experts.items()
        })

    def forward(self, features: dict) -> dict:
        return {
            name: {b: self.mlps[name][f"block_{b:02d}"](x) for b, x in levels.items()}
            for name, levels in features.items()
        }
