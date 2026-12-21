"""Candidate routing of the Task-Conditioned Router (paper Eqs. 6-8).

For every task t, token n, and candidate k the router scores the candidate against the
task-conditioned query with a scaled dot product in a 384-d routing space (12 heads,
per-head RMS-normalized query/key; the learned norm gains act as the routing
temperature) and normalizes over the candidate axis:

    z^t_{k,n} = <q_proj_t(Q^t_n), k_proj_t(Z_{k,n})> / sqrt(d_h),   q = softmax_k(z)   (6)

During training the logits are perturbed with Gaussian noise, q_tilde = softmax(z + xi),
xi ~ N(0, sigma^2) (Eq. 8). The orchestrated representation is the convex combination
of the per-task value-projected candidates (Eq. 7), followed by an output projection, a
query residual, and an FFN.

Routing is split into ``scores`` (logits + values, computed once) and ``fuse`` (the
weighted combination and output block). Counterfactual Credit Assignment reuses the
cached scores/values and only re-runs ``fuse`` and the decoder per leave-one-out weight.
Keys of raw expert candidates are detached: those features are frozen evidence, so the
routing metric is learned on the query side and on the composite candidates.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cove.config import COVEConfig
from cove.model.layers import rms_norm


class TaskConditionedRouter(nn.Module):
    def __init__(self, config: COVEConfig):
        super().__init__()
        dim, eps = config.hidden_size, config.rms_norm_eps
        self.heads = config.num_heads
        self.r_head_dim = config.routing_dim // self.heads
        self.v_head_dim = dim // self.heads
        self.scale = self.r_head_dim ** -0.5
        tasks = list(config.tasks)
        self.q_proj = nn.ModuleDict({t: nn.Linear(dim, config.routing_dim) for t in tasks})
        self.k_proj = nn.ModuleDict({t: nn.Linear(dim, config.routing_dim) for t in tasks})
        self.v_proj = nn.ModuleDict({t: nn.Linear(dim, dim) for t in tasks})
        self.key_norm = rms_norm(dim, eps, affine=False)
        self.q_norm = rms_norm(self.r_head_dim, eps)
        self.k_norm = rms_norm(self.r_head_dim, eps)
        self.proj = nn.Linear(dim, dim)
        self.norm_ctx = rms_norm(dim, eps)
        self.norm = rms_norm(dim, eps)
        self.fc1 = nn.Linear(dim, config.ffn_dim)
        self.fc2 = nn.Linear(config.ffn_dim, dim)
        self.task_names = tasks

    def _heads(self, x, head_dim):
        # (B, S, N, C) -> (B, H, N, S, head_dim)
        B, S, N, _ = x.shape
        return x.view(B, S, N, self.heads, head_dim).permute(0, 3, 2, 1, 4)

    def scores(self, queries, candidates, num_raw: int):
        """Routing logits and per-task values.

        queries: (B, T, N, d); candidates: (B, K, N, d), the first ``num_raw`` being raw experts.
        Returns logits (B, T, H, N, K) and values [T x (B, H, N, K, d/H)].
        """
        keys = torch.cat((candidates[:, :num_raw].detach(), candidates[:, num_raw:]), dim=1)
        keys = self.key_norm(keys)
        logits, values = [], []
        for t, task in enumerate(self.task_names):
            B, N, _ = queries[:, t].shape
            q = self.q_proj[task](queries[:, t]).view(B, N, self.heads, self.r_head_dim).transpose(1, 2)
            q = self.q_norm(q)                                              # (B, H, N, r)
            k = self.k_norm(self._heads(self.k_proj[task](keys), self.r_head_dim))
            logits.append(torch.einsum("bhnd,bhnkd->bhnk", q, k) * self.scale)
            values.append(self._heads(self.v_proj[task](candidates), self.v_head_dim))
        return torch.stack(logits, dim=1), values

    def fuse(self, query, weights, values):
        """Orchestrated representation for one task.

        query: (B, N, d); weights: (B, H, N, K); values: (B, H, N, K, d/H) -> (B, N, d).
        """
        ctx = torch.einsum("bhnk,bhnkd->bnhd", weights.to(values.dtype), values).flatten(2)
        x = query + self.proj(self.norm_ctx(ctx))
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))
