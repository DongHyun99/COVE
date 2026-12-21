"""Synergy Composer: pairwise multi-level expert-axis composition (paper Eqs. 1-3).

For each expert pair (e_i, e_j) and selected blocks (b_1, ..., b_L) = (3, 6, 9, 12):

    U^(0)   = FC(Concat_c[R_i^{b_1}, R_j^{b_1}])                                   (1)
    U_hat_n = U_n + Attn(U_n, Stack_e[R_{i,n}^{b_l}, R_{j,n}^{b_l}])               (2)
    U       = U_hat + DWConvFFN(U_hat)                                             (3)

The attention in Eq. (2) is expert-axis only: every state token attends to its two
co-located expert tokens, so the cost is O(N). The shallowest block b_1 forms the
initial state, and Eqs. (2)-(3) refine it at the remaining blocks (6, 9, 12) in
ascending depth; the composite candidate is C_ij = RMSNorm(U) after the last block.
This is the configuration behind the reported results and the 34M-parameter composer
budget in supplementary Table 7.
"""

from __future__ import annotations

import math
from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cove.config import COVEConfig
from cove.model.layers import rms_norm


class EndpointProjection(nn.Module):
    """Per-(expert, block) key/value projection shared by every pair containing the expert."""

    def __init__(self, dim: int, rank: int, eps: float):
        super().__init__()
        self.norm = rms_norm(dim, eps, affine=False)
        self.k_proj = nn.Linear(dim, rank, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, heads: int):
        z = self.norm(x)
        B, N, _ = z.shape
        k = self.k_proj(z).reshape(B, N, heads, -1).transpose(1, 2)    # (B, H, N, r/H)
        v = self.v_proj(z).reshape(B, N, heads, -1).transpose(1, 2)    # (B, H, N, d/H)
        return k, v


class CompositionLevel(nn.Module):
    """One composition level: expert-axis cross-attention (Eq. 2) + DWConv FFN (Eq. 3)."""

    def __init__(self, dim: int, rank: int, heads: int, ffn_dim: int, eps: float):
        super().__init__()
        self.heads = heads
        self.qk_head_dim = rank // heads
        self.ffn_dim = ffn_dim
        self.q_norm = rms_norm(dim, eps)
        self.q_proj = nn.Linear(dim, rank)
        self.q_head_norm = rms_norm(self.qk_head_dim, eps)
        self.k_head_norm = rms_norm(self.qk_head_dim, eps)
        self.out_proj = nn.Linear(dim, dim)
        self.ff_norm = rms_norm(dim, eps)
        self.pw1 = nn.Linear(dim, ffn_dim)
        self.dw_conv = nn.Conv2d(ffn_dim, ffn_dim, kernel_size=3, padding=1, groups=ffn_dim)
        self.pw2 = nn.Linear(ffn_dim, dim)

    def forward(self, state, keys, values):
        """state: (B, N, d); keys: (B, H, N, 2, r/H); values: (B, H, N, 2, d/H)."""
        B, N, _ = state.shape
        q = self.q_proj(self.q_norm(state)).reshape(B, N, self.heads, self.qk_head_dim).transpose(1, 2)
        q = self.q_head_norm(q)
        logits = torch.einsum("bhnd,bhnkd->bhnk", q, self.k_head_norm(keys)) * self.qk_head_dim ** -0.5
        message = torch.einsum("bhnk,bhnkd->bhnd", logits.softmax(dim=-1), values)
        u = state + self.out_proj(message.transpose(1, 2).reshape(B, N, -1))
        g = math.isqrt(N)
        h = self.pw1(self.ff_norm(u)).transpose(1, 2).reshape(B, self.ffn_dim, g, g)
        h = F.gelu(self.dw_conv(h).flatten(2).transpose(1, 2))
        return u + self.pw2(h)


class PairComposer(nn.Module):
    def __init__(self, levels: tuple, dim: int, rank: int, heads: int, ffn_dim: int, eps: float):
        super().__init__()
        self.init_proj = nn.Linear(2 * dim, dim)
        self.levels = nn.ModuleDict({
            f"block_{b:02d}": CompositionLevel(dim, rank, heads, ffn_dim, eps) for b in levels
        })
        self.out_norm = rms_norm(dim, eps)


class SynergyComposer(nn.Module):
    """forward({expert: {block: (B,N,d)}}) -> (B, P, N, d) composites in ``pair_names`` order."""

    def __init__(self, config: COVEConfig, expert_names: list):
        super().__init__()
        dim, eps = config.hidden_size, config.rms_norm_eps
        self.heads = config.composer_heads
        self.init_block = config.composer_blocks[0]
        self.levels = config.composer_blocks[1:]
        self.pair_names = [f"{a}|{b}" for a, b in combinations(expert_names, 2)]
        self.endpoints = nn.ModuleDict({
            name: nn.ModuleDict({
                f"block_{b:02d}": EndpointProjection(dim, config.composer_rank, eps) for b in self.levels
            })
            for name in expert_names
        })
        self.pairs = nn.ModuleDict({
            pair: PairComposer(self.levels, dim, config.composer_rank, self.heads, config.composer_ffn_dim, eps)
            for pair in self.pair_names
        })

    def forward(self, features: dict) -> torch.Tensor:
        # Endpoint keys/values are computed once per expert and shared across its pairs.
        kv = {
            name: {b: proj[f"block_{b:02d}"](features[name][b], self.heads) for b in self.levels}
            for name, proj in self.endpoints.items()
        }
        composites = []
        for pair in self.pair_names:
            left, right = pair.split("|")
            composer = self.pairs[pair]
            state = composer.init_proj(torch.cat(
                (features[left][self.init_block], features[right][self.init_block]), dim=-1))
            for b in self.levels:
                (kl, vl), (kr, vr) = kv[left][b], kv[right][b]
                state = composer.levels[f"block_{b:02d}"](
                    state, torch.stack((kl, kr), dim=3), torch.stack((vl, vr), dim=3))
            composites.append(composer.out_norm(state))
        return torch.stack(composites, dim=1)
