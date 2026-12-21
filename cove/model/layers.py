"""Small building blocks shared by the COVE modules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rms_norm(dim: int, eps: float, affine: bool = True) -> nn.RMSNorm:
    return nn.RMSNorm(dim, eps=eps, elementwise_affine=affine)


def to_grid(tokens: torch.Tensor) -> torch.Tensor:
    """(B, N, C) row-major tokens -> (B, C, g, g)."""
    B, N, C = tokens.shape
    g = math.isqrt(N)
    if g * g != N:
        raise ValueError(f"token count {N} is not a square grid")
    return tokens.transpose(1, 2).reshape(B, C, g, g)


class TransformerBlock(nn.Module):
    """Pre-norm self-attention + GELU FFN block (RMSNorm)."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, eps: float):
        super().__init__()
        self.heads = heads
        self.norm1 = rms_norm(dim, eps)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = rms_norm(dim, eps)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
