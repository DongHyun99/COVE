"""Frozen vision foundation model experts.

Every wrapper resizes nothing itself: ``FrozenExperts`` resizes the shared [0, 1]
RGB input to the expert's own resolution (32 x patch size, so every expert yields
the common 32x32 token grid), applies the expert's normalization, and collects the
requested blocks as token maps ``{block: (B, N, D_expert)}``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cove.config import COVEConfig


class SAMExpert(nn.Module):
    """SAM-B/16 image encoder (``facebook/sam-vit-base``), position embedding resized."""

    def __init__(self, spec: dict, blocks: tuple, grid: int):
        super().__init__()
        from transformers import SamModel

        self.blocks = blocks
        self.model = SamModel.from_pretrained(spec["path"]).vision_encoder
        patch = self.model.config.patch_size
        self.image_size = patch * grid
        pos = self.model.pos_embed.permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(grid, grid), mode="bicubic", align_corners=False)
        self.model.pos_embed = nn.Parameter(pos.permute(0, 2, 3, 1))
        self.model.config.image_size = self.image_size
        self.model.image_size = self.image_size
        self.model.patch_embed.image_size = (self.image_size, self.image_size)
        self.model.patch_embed.num_patches = grid * grid

    def forward(self, x):
        hidden = self.model(x, output_hidden_states=True).hidden_states   # (B, h, w, D)
        return {b: hidden[b].flatten(1, 2) for b in self.blocks}


class DINOv2Expert(nn.Module):
    """DINOv2-B/14 with registers; CLS and register tokens are discarded."""

    def __init__(self, spec: dict, blocks: tuple, grid: int):
        super().__init__()
        from transformers import Dinov2WithRegistersModel

        self.blocks = blocks
        self.model = Dinov2WithRegistersModel.from_pretrained(spec["path"])
        self.image_size = self.model.config.patch_size * grid
        self.skip = 1 + self.model.config.num_register_tokens

    def forward(self, x):
        hidden = self.model(x, output_hidden_states=True).hidden_states
        return {b: hidden[b][:, self.skip:] for b in self.blocks}


class DepthAnythingExpert(nn.Module):
    """Depth Anything V2-B/14 backbone (alternative-pool experiments only)."""

    def __init__(self, spec: dict, blocks: tuple, grid: int):
        super().__init__()
        from transformers import DepthAnythingForDepthEstimation

        self.blocks = blocks
        self.model = DepthAnythingForDepthEstimation.from_pretrained(spec["path"]).backbone
        self.image_size = self.model.config.patch_size * grid

    def forward(self, x):
        hidden = self.model.forward_with_filtered_kwargs(x, output_hidden_states=True).hidden_states
        return {b: hidden[b][:, 1:] for b in self.blocks}


class VJEPA21Expert(nn.Module):
    """V-JEPA 2.1 ViT-B/16 (distilled from ViT-G, 384 px) in 2D image mode.

    The encoder is initialized from the checkpoint's ``ema_encoder`` weights. Block b is
    read through ``out_layers`` (0-based index b - 1), each normalized by its own
    ``norms_block`` as in the official hierarchical outputs.
    """

    def __init__(self, spec: dict, blocks: tuple, grid: int):
        super().__init__()
        from cove.experts.vjepa2.vision_transformer import vit_base

        self.blocks = blocks
        self.image_size = spec["patch_size"] * grid
        self.model = vit_base(
            patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2,
            use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
            use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
            return_all_tokens=True,
        )
        state = torch.load(spec["path"], map_location="cpu", weights_only=False)["ema_encoder"]
        state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        layers = [b - 1 for b in blocks]
        missing = [b for b, i in zip(blocks, layers) if i not in self.model.hierarchical_layers]
        if missing:
            raise ValueError(f"V-JEPA 2.1 exposes blocks {[i + 1 for i in self.model.hierarchical_layers]}, "
                             f"not {missing}")
        self.model.out_layers = layers

    def forward(self, x):
        outs = self.model(x.unsqueeze(2))               # (B,3,H,W) -> (B,3,1,H,W): image path
        return dict(zip(self.blocks, outs))


EXPERT_CLASSES = {
    "sam": SAMExpert,
    "dinov2": DINOv2Expert,
    "depth_anything": DepthAnythingExpert,
    "vjepa2_1": VJEPA21Expert,
}


class FrozenExperts(nn.Module):
    """Run every configured expert (frozen, eval mode, no grad).

    forward(image) -> {expert: {block: (B, N, D_expert)}} for ``config.expert_blocks``.
    ``image`` is RGB in [0, 1]; augmentation happens before this module.
    """

    def __init__(self, config: COVEConfig):
        super().__init__()
        self.blocks = config.expert_blocks
        self.experts = nn.ModuleDict()
        self.interp = {}
        for name, spec in config.experts.items():
            self.experts[name] = EXPERT_CLASSES[name](spec, self.blocks, config.token_grid)
            self.interp[name] = spec["interp"]
            self.register_buffer(f"mean_{name}", torch.tensor(spec["image_mean"]).view(1, 3, 1, 1),
                                 persistent=False)
            self.register_buffer(f"std_{name}", torch.tensor(spec["image_std"]).view(1, 3, 1, 1),
                                 persistent=False)
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def _preprocess(self, image, name):
        size = self.experts[name].image_size
        if image.shape[-2:] != (size, size):
            mode = self.interp[name]
            down = size < image.shape[-1] or size < image.shape[-2]
            image = F.interpolate(image, size=(size, size), mode=mode, align_corners=False, antialias=down)
        return (image - getattr(self, f"mean_{name}")) / getattr(self, f"std_{name}")

    @torch.no_grad()
    def forward(self, image):
        return {name: expert(self._preprocess(image, name)) for name, expert in self.experts.items()}
