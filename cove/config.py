"""COVE configuration: one dataclass plus the NYUD-v2 / PASCAL-Context presets.

The presets reproduce the paper recipe (main paper "Implementation details" and the
supplementary "Additional Implementation Details"):

* three frozen ViT-B experts (SAM-B/16, DINOv2-B/14 with registers, V-JEPA 2.1-B/16)
  on a common 32x32 token grid, aligned to d=768;
* Synergy Composers over every expert pair at blocks (3, 6, 9, 12);
* Task-Conditioned Router with a 384-d routing metric;
* Counterfactual Credit Assignment with sigma_0=1.0 (cosine decay), kappa=0.5,
  lambda_cf=0.5, 500 warm-up steps, applied every other step.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields

# ---------------------------------------------------------------------------
# Frozen experts. ``blocks`` maps a canonical ViT block index (1-based, the
# paper's b_l) to the index used by the expert wrapper. HF models expose
# ``hidden_states[b]`` as the output of block b; the V-JEPA 2.1 encoder exposes
# 0-based ``out_layers`` (block b -> b - 1).
# ---------------------------------------------------------------------------
EXPERTS = {
    "sam": {
        "path": "facebook/sam-vit-base",
        "hidden_size": 768,
        "patch_size": 16,
        "image_mean": (0.485, 0.456, 0.406),
        "image_std": (0.229, 0.224, 0.225),
        "interp": "bilinear",
    },
    "dinov2": {
        "path": "facebook/dinov2-with-registers-base",
        "hidden_size": 768,
        "patch_size": 14,
        "image_mean": (0.485, 0.456, 0.406),
        "image_std": (0.229, 0.224, 0.225),
        "interp": "bicubic",
    },
    "vjepa2_1": {
        "path": "pretrained/vjepa2_1_vitb_dist_vitG_384.pt",
        "hidden_size": 768,
        "patch_size": 16,
        "image_mean": (0.485, 0.456, 0.406),
        "image_std": (0.229, 0.224, 0.225),
        "interp": "bilinear",
    },
    # Alternative-pool expert (paper Table 5 / supplementary Table 2). Excluded from
    # the default pool because it is pretrained for monocular depth.
    "depth_anything": {
        "path": "depth-anything/Depth-Anything-V2-Base-hf",
        "hidden_size": 768,
        "patch_size": 14,
        "image_mean": (0.485, 0.456, 0.406),
        "image_std": (0.229, 0.224, 0.225),
        "interp": "bicubic",
    },
}
DEFAULT_EXPERTS = ("sam", "dinov2", "vjepa2_1")

# ---------------------------------------------------------------------------
# Tasks: output channels, static multi-task loss weight, natural-language
# instruction (encoded once by the frozen sentence encoder; supplementary Table 9).
# ---------------------------------------------------------------------------
NYUD_TASKS = {
    "semantic_segmentation": {
        "channels": 40,
        "weight": 1.5,
        "instruction": "Given an RGB-D image from the NYUDv2 dataset, which consists of synchronized color and depth data captured from a Kinect camera, the task is to perform pixel-level classification. Accurately assign a class label (e.g., chair, bed, wall) to every pixel in the image to produce a dense semantic segmentation map. The output should be a classification mask that delineates the distinct objects and surfaces present in the indoor scene, effectively parsing the image into its constituent semantic components.",
    },
    "depth_estimation": {
        "channels": 1,
        "weight": 1.0,
        "instruction": "Based on a single RGB image from the NYUDv2 dataset, predict the dense depth map. The NYUDv2 dataset provides aligned RGB and depth images, but this task specifically challenges the model to infer depth from a monocular (single-view) perspective. The objective is to estimate the distance of each pixel from the camera, resulting in a continuous, dense depth map that accurately represents the 3D geometry of the indoor environment.",
    },
    "surface_normal": {
        "channels": 3,
        "weight": 4.0,
        "instruction": "Using an RGB-D image pair from the NYUDv2 dataset, the goal is to estimate the surface normal for each pixel. A surface normal is a vector that is perpendicular to the surface at a given point, providing crucial information about the 3D orientation of objects and surfaces in the scene. The output should be a dense surface normal map, where each pixel's color represents the three-dimensional orientation of the corresponding surface patch, which is essential for understanding the geometric structure of the indoor scene.",
    },
    "boundary_detection": {
        "channels": 1,
        "weight": 3.0,
        "instruction": "For a given RGB-D image from the NYUDv2 dataset, identify and precisely localize object boundaries and depth discontinuities. This task goes beyond simple semantic segmentation to pinpoint the fine-grained edges that separate distinct objects and surfaces, especially where there are abrupt changes in depth. The instruction vector should guide the model to output a high-precision boundary map that highlights these critical lines and contours, providing geometric context that complements the semantic and depth information.",
    },
}

PASCAL_TASKS = {
    "semantic_segmentation": {
        "channels": 21,
        "weight": 1.5,
        "instruction": "Given an image from the PASCAL Context dataset, which is a rich dataset containing images of complex everyday scenes with a wide variety of objects, perform pixel-level classification. The task is to accurately assign a class label (e.g., person, car, sky, road) to every pixel in the image to produce a dense semantic segmentation map. The output should be a classification mask that delineates the distinct objects, scenes, and stuff categories present, effectively parsing the entire image into its constituent semantic components.",
    },
    "human_parsing": {
        "channels": 7,
        "weight": 1.5,
        "instruction": "For an image from the PASCAL Context dataset, specifically focus on the human subjects present in the scene. The objective is to perform a detailed segmentation of each person into their constituent body parts and clothing. The output should be a fine-grained parsing map where each pixel belonging to a person is assigned a specific label, such as 'head,' 'torso,' 'leg,' or 'coat,' effectively dissecting the human form into its fundamental components and providing a more detailed understanding of the human figure than standard semantic segmentation.",
    },
    "saliency_detection": {
        "channels": 2,
        "weight": 1.0,
        "instruction": "Given an image from the PASCAL Context dataset, which often contains complex scenes with multiple objects, the task is to predict a saliency map. This map should highlight the most visually conspicuous or attention-grabbing regions in the image. The output should be a continuous map where pixel values correspond to their likelihood of being salient, effectively identifying the key objects or regions that are most likely to capture human visual attention.",
    },
    "surface_normal": {
        "channels": 3,
        "weight": 4.0,
        "instruction": "For an image from the PASCAL Context dataset, which contains diverse outdoor and indoor scenes, the goal is to estimate the surface normal for each pixel. A surface normal is a vector perpendicular to the surface at a given point, providing crucial information about the 3D orientation of objects and surfaces in the scene. The output should be a dense surface normal map, where the color of each pixel represents the three-dimensional orientation of the corresponding surface patch, which is essential for understanding the geometric structure of the scene.",
    },
    "boundary_detection": {
        "channels": 1,
        "weight": 3.0,
        "instruction": "For a given image from the PASCAL Context dataset, identify and precisely localize object boundaries and contours. This task goes beyond simple semantic segmentation to pinpoint the fine-grained edges that separate distinct objects and surfaces. The instruction vector should guide the model to output a high-precision boundary map that highlights these critical lines and contours, providing geometric context that complements the semantic and other task-specific information.",
    },
}


@dataclass
class COVEConfig:
    dataset: str = "NYUD"                       # NYUD | PASCAL
    tasks: dict = field(default_factory=lambda: copy.deepcopy(NYUD_TASKS))
    experts: dict = field(default_factory=lambda: {n: copy.deepcopy(EXPERTS[n]) for n in DEFAULT_EXPERTS})

    # Shared geometry: 512x512 input, common 32x32 token grid (N=1024), d=768.
    image_size: int = 512
    token_grid: int = 32
    hidden_size: int = 768
    num_heads: int = 12
    ffn_dim: int = 1024
    layer_norm_eps: float = 1e-12
    rms_norm_eps: float = 1e-6
    instruction_dim: int = 768
    instruction_encoder: str = "sentence-transformers/all-mpnet-base-v2"

    # Per-expert alignment MLPs.
    aligner_hidden_size: int = 768

    # Synergy Composer: pairwise multi-level expert-axis composition.
    use_composer: bool = True
    composer_blocks: tuple = (3, 6, 9, 12)
    composer_rank: int = 384
    composer_heads: int = 12
    composer_ffn_dim: int = 1024

    # Task-Conditioned Router.
    routing_dim: int = 384
    query_layers: int = 3                       # lightweight ViT depth
    query_registers: int = 8                    # slot 0 = projected instruction
    query_rope_theta: float = 100.0
    query_pretrained: str | None = "google/vit-base-patch16-224-in21k"
    query_image_mean: tuple = (0.5, 0.5, 0.5)   # normalization of the pretrained query ViT
    query_image_std: tuple = (0.5, 0.5, 0.5)
    task_block_ffn_ratio: int = 2

    # Decoder / heads.
    decoder_channels: tuple = (256, 128, 64)
    decoder_rcu: int = 2
    head_hidden_size: int = 32
    head_refine_blocks: int = 2
    min_depth: float = 0.7
    max_depth: float = 10.0

    # Auxiliary task-loss terms.
    seg_lovasz_weight: float = 1.5
    parsing_dice_weight: float = 1.5
    sal_balanced_ce: bool = True
    depth_grad_weight: float = 0.5
    normal_cos_weight: float = 10.0

    # Counterfactual Credit Assignment.
    noise_sigma0: float = 1.0                   # Gaussian logit perturbation, cosine-decayed to 0
    cf_weight: float = 0.5                      # lambda_cf (0 disables L_cf)
    cf_kappa: float = 0.5                       # target sharpness kappa
    cf_period: int = 2                          # apply L_cf every cf_period steps
    cf_warmup: int = 500                        # L_cf disabled for the first cf_warmup steps

    grad_checkpointing: bool = True

    def __post_init__(self):
        self.composer_blocks = tuple(int(b) for b in self.composer_blocks)
        self.decoder_channels = tuple(self.decoder_channels)
        self.query_image_mean = tuple(self.query_image_mean)
        self.query_image_std = tuple(self.query_image_std)
        for spec in self.experts.values():
            spec["image_mean"] = tuple(spec["image_mean"])
            spec["image_std"] = tuple(spec["image_std"])
        if self.dataset not in ("NYUD", "PASCAL"):
            raise ValueError(f"dataset must be NYUD or PASCAL, got {self.dataset!r}")
        if self.use_composer and len(self.experts) < 2:
            raise ValueError("the Synergy Composer needs at least two experts")
        if self.composer_blocks[-1] != 12:
            raise ValueError("composer_blocks must end at the final expert block (12)")
        if self.hidden_size % self.num_heads or self.routing_dim % self.num_heads:
            raise ValueError("hidden_size and routing_dim must be divisible by num_heads")

    # Expert blocks consumed by the model: composer levels plus the final block,
    # which is the raw candidate Z_k = R_k^{b_4}.
    @property
    def expert_blocks(self) -> tuple:
        blocks = self.composer_blocks if self.use_composer else ()
        return tuple(sorted(set(blocks) | {12}))

    @property
    def num_tokens(self) -> int:
        return self.token_grid * self.token_grid

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "COVEConfig":
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - names)
        if unknown:
            raise ValueError(f"unknown COVEConfig fields: {unknown}")
        return cls(**copy.deepcopy(values))


def preset(dataset: str) -> COVEConfig:
    """Paper configuration for ``NYUD`` or ``PASCAL``."""
    if dataset == "NYUD":
        return COVEConfig(dataset="NYUD", tasks=copy.deepcopy(NYUD_TASKS))
    if dataset == "PASCAL":
        # PASCAL normals use plain L1 (the angular term hurt PASCAL normals).
        return COVEConfig(dataset="PASCAL", tasks=copy.deepcopy(PASCAL_TASKS), normal_cos_weight=0.0)
    raise ValueError(f"unknown dataset {dataset!r}")
