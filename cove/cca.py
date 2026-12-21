"""Counterfactual Credit Assignment (paper Eqs. 9-12, supplementary Algorithm 1).

All functions are stateless tensor transforms. Shapes use B (batch), H (routing heads),
N (router tokens), K (candidates).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def noise_sigma(sigma0: float, step: int, total_steps: int) -> float:
    """Gaussian logit-noise scale: sigma0 cosine-decayed to zero over training (Eq. 8)."""
    progress = min(1.0, step / max(1, total_steps))
    return sigma0 * 0.5 * (1.0 + math.cos(math.pi * progress))


def leave_one_out(q, k: int, eps: float = 1e-6):
    """Eq. (9): drop candidate k and renormalize the rest with a clamped denominator.

    q: (..., K) deterministic routing weights -> (..., K) with q[..., k] = 0.
    """
    keep = torch.ones(q.shape[-1], dtype=q.dtype, device=q.device)
    keep[k] = 0
    masked = q * keep
    return masked / masked.sum(dim=-1, keepdim=True).clamp_min(eps)


def pool_to_tokens(loss_map, valid, grid: int, eps: float = 1e-6):
    """Pool_n of Eq. (10): masked average of a (B, H, W) loss map over each token's region.

    Returns pooled (B, N) in fp32 and token validity (B, N) (tokens with no valid pixel).
    """
    with torch.autocast(device_type=loss_map.device.type, enabled=False):
        v = valid.float().unsqueeze(1)
        num = F.adaptive_avg_pool2d(loss_map.float().unsqueeze(1) * v, grid)
        den = F.adaptive_avg_pool2d(v, grid)
        pooled = num / den.clamp_min(eps)
    return pooled.flatten(1), (den > 0).flatten(1)


def counterfactual_target(gaps, kappa: float, eps: float = 1e-6):
    """Eq. (11): p = softmax_k(Delta / (kappa * std_k(Delta) + eps)). gaps: (..., K)."""
    gaps = gaps.float()
    std = gaps.std(dim=-1, keepdim=True, unbiased=False)
    return torch.softmax(gaps / (kappa * std + eps), dim=-1)


def counterfactual_loss(q_tilde, target, token_valid, eps: float = 1e-8):
    """Eq. (12) for one task: mean over valid tokens of sum_k [p - q~]_+ * (-log q~).

    q_tilde: (B, N, K) perturbed routing weights of the training forward (attached).
    target:  (B, N, K) counterfactual target p (detached).
    The target and the deficit coefficient are detached, so the gradient reaches the
    router only through -log q~.
    """
    q_tilde = q_tilde.float()
    deficit = (target - q_tilde).clamp_min(0).detach()
    per_token = (deficit * -torch.log(q_tilde.clamp_min(eps))).sum(dim=-1)
    valid = token_valid.float()
    return (per_token * valid).sum() / valid.sum().clamp_min(1.0)
