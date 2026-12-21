"""Task-conditioned query encoder of the Task-Conditioned Router (paper Eq. 4).

Image patch embeddings X (a 16x16 patch conv on the 512px input, 32x32 grid) are
processed jointly with the task instruction by a lightweight three-layer ViT. Each task
t prepends R registers to X: slot 0 is the projected frozen sentence embedding s_t and
slots 1..R-1 are learnable. The ViT runs once per task with task-owned weights, so image
content and task semantics interact in every layer; the contextualized image tokens are
the task-conditioned routing queries Q^t. Position is injected with 2D axial RoPE
(registers are not rotated).

Patch embedding, attention, and LayerNorm weights are initialized from an ImageNet-21k
ViT-B/16; the 1024-wide FFNs are trained from scratch.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from cove.config import COVEConfig


class RoPE2D(nn.Module):
    """Axial 2D rotary embedding for a square grid with an unrotated register prefix."""

    def __init__(self, head_dim: int, grid: int, num_prefix: int, theta: float):
        super().__init__()
        if head_dim % 4:
            raise ValueError("RoPE2D needs head_dim divisible by 4")
        d_axis = head_dim // 2
        inv_freq = 1.0 / theta ** (torch.arange(0, d_axis, 2).float() / d_axis)
        rows = torch.arange(grid).repeat_interleave(grid).float()
        cols = torch.arange(grid).repeat(grid).float()
        freqs = torch.cat((torch.outer(rows, inv_freq), torch.outer(cols, inv_freq)), dim=-1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = torch.cat((torch.ones(num_prefix, head_dim), emb.cos()))
        sin = torch.cat((torch.zeros(num_prefix, head_dim), emb.sin()))
        self.register_buffer("cos", cos[None, None], persistent=False)
        self.register_buffer("sin", sin[None, None], persistent=False)

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q, k):
        cos, sin = self.cos.to(q.dtype), self.sin.to(q.dtype)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x, rope: RoPE2D):
        B, S, D = x.shape
        split = lambda t: t.view(B, S, self.heads, D // self.heads).transpose(1, 2)
        q, k = rope(split(self.q_proj(x)), split(self.k_proj(x)))
        out = F.scaled_dot_product_attention(q, k, split(self.v_proj(x)))
        return self.o_proj(out.transpose(1, 2).reshape(B, S, D))


class MLP(nn.Module):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class ViTLayer(nn.Module):
    """Pre-norm ViT layer; parameter names match HF ``ViTLayer`` for pretrained loading."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, eps: float):
        super().__init__()
        self.layernorm_before = nn.LayerNorm(dim, eps=eps)
        self.attention = Attention(dim, heads)
        self.layernorm_after = nn.LayerNorm(dim, eps=eps)
        self.mlp = MLP(dim, ffn_dim)

    def forward(self, x, rope):
        x = x + self.attention(self.layernorm_before(x), rope)
        return x + self.mlp(self.layernorm_after(x))


class TaskQueryEncoder(nn.Module):
    """forward(image, instructions) -> task-conditioned queries (B, T, N, d)."""

    def __init__(self, config: COVEConfig):
        super().__init__()
        dim, heads = config.hidden_size, config.num_heads
        self.num_tasks = len(config.tasks)
        self.grad_checkpointing = config.grad_checkpointing
        patch = config.image_size // config.token_grid
        self.register_buffer("img_mean", torch.tensor(config.query_image_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(config.query_image_std).view(1, 3, 1, 1), persistent=False)
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.instruction_proj = nn.Linear(config.instruction_dim, dim)
        self.registers = nn.Parameter(torch.randn(self.num_tasks, config.query_registers - 1, dim) * 0.02)
        self.rope = RoPE2D(dim // heads, config.token_grid, config.query_registers, config.query_rope_theta)
        self.task_layers = nn.ModuleList([
            nn.ModuleList([ViTLayer(dim, heads, config.ffn_dim, config.layer_norm_eps)
                           for _ in range(config.query_layers)])
            for _ in range(self.num_tasks)
        ])
        self.layernorm = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.num_registers = config.query_registers
        if config.query_pretrained:
            self._load_pretrained(config.query_pretrained)

    @torch.no_grad()
    def _load_pretrained(self, path: str):
        from transformers import ViTModel

        src = ViTModel.from_pretrained(path, add_pooling_layer=False)
        self.patch_embed.load_state_dict(src.embeddings.patch_embeddings.projection.state_dict())
        layers = [m for m in src.modules() if m.__class__.__name__ == "ViTLayer"]
        for depth in range(len(self.task_layers[0])):
            partial = {k: v for k, v in layers[depth].state_dict().items()
                       if k.startswith(("attention.", "layernorm_"))}
            for stack in self.task_layers:
                missing, unexpected = stack[depth].load_state_dict(partial, strict=False)
                if unexpected or any(not k.startswith("mlp.") for k in missing):
                    raise RuntimeError(f"unexpected pretrained query-ViT keys: {unexpected or missing}")
        self.layernorm.load_state_dict(src.layernorm.state_dict())

    def _run_stack(self, seq, layers):
        for layer in layers:
            seq = layer(seq, self.rope)
        return seq

    def forward(self, image, instructions):
        """image: (B, 3, H, W) in [0, 1]; instructions: (T, instruction_dim)."""
        x = self.patch_embed((image - self.img_mean) / self.img_std).flatten(2).transpose(1, 2)
        B = x.shape[0]
        seed = self.instruction_proj(instructions)                          # (T, d)
        regs = torch.cat((seed.unsqueeze(1), self.registers), dim=1)      # (T, R, d)
        use_ckpt = self.grad_checkpointing and self.training and torch.is_grad_enabled()
        queries = []
        for t, layers in enumerate(self.task_layers):
            seq = torch.cat((regs[t].unsqueeze(0).expand(B, -1, -1), x), dim=1)
            if use_ckpt:
                seq = ckpt.checkpoint(self._run_stack, seq, layers, use_reentrant=False)
            else:
                seq = self._run_stack(seq, layers)
            queries.append(self.layernorm(seq[:, self.num_registers:]))
        return torch.stack(queries, dim=1)
