"""Multi-task geometric transforms (InvPT / MTI-Net style).

A sample is a ``dict[str, Tensor]`` where every entry is ``(C, H, W)`` float and
shares the same spatial size. Geometric ops (scale / crop / flip) apply the SAME
parameters to every entry, but the *interpolation* and *pad* differ per task —
this is why resize-sensitive tasks (normals, depth, label maps) must be handled
per key, not with one blanket resize.

Per-task semantics live in ``SPEC`` (keyed by canonical task name):
  - ``interp``  : 'bilinear' (image only) | 'nearest' (all labels — no class
                  blending, no depth-edge bleed, no vector interpolation).
  - ``pad``     : fill value when a crop runs past the border (seg/parsing -> 255
                  ignore; everything else -> 0).
  - ``normal``  : True for surface normals -> a horizontal flip must NEGATE the
                  x-component (channel 0); a plain pixel flip yields wrong normals.
                  Re-L2-normalized in ``finalize`` since resize breaks unit norm.
  - ``kind``    : 'image' (3ch float[0,1]) | 'index' (-> long (H,W) at the end) |
                  'float' (-> keep (C,H,W)).
  - ``holes``   : True for maps where value 0 means INVALID (raw depth has holes).
                  Bilinear resize then uses a mask-aware path so a 0-hole does not
                  bleed a fake intermediate value into valid neighbours.

Normalization (per-expert mean/std) is NOT done here — ``FrozenExpertExtractor``
applies it. Image stays RGB in [0, 1].
"""

import math

import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as T


IMAGE_KEY = "image"

SPEC = {
    IMAGE_KEY:                {"interp": "bilinear", "pad": 0.0, "normal": False, "kind": "image"},
    "semantic_segmentation":  {"interp": "nearest",  "pad": 255, "normal": False, "kind": "index"},
    "human_parsing":          {"interp": "nearest",  "pad": 255, "normal": False, "kind": "index"},
    "saliency_detection":     {"interp": "nearest",  "pad": 0,   "normal": False, "kind": "index"},
    "boundary_detection":     {"interp": "nearest",  "pad": 0.0, "normal": False, "kind": "float"},
    "depth_estimation":       {"interp": "bilinear", "pad": 0.0, "normal": False, "kind": "float", "holes": True},
    "surface_normal":         {"interp": "nearest",  "pad": 0.0, "normal": True,  "kind": "float"},
}


def _spec(key):
    if key not in SPEC:
        raise KeyError(f"no transform spec for '{key}' (add to SPEC)")
    return SPEC[key]


def _resize_holes(t: torch.Tensor, size, down: bool) -> torch.Tensor:
    """Mask-aware bilinear resize for maps where value 0 == invalid (depth holes).

    A plain bilinear average mixes a 0-hole with valid neighbours and emits a fake
    intermediate value (later counted as GT by the ``label>0`` loss mask). Here the
    average is weighted by the valid mask (sum(t*valid)/sum(valid)), and a target
    cell whose support is majority hole is kept invalid (0).
    """
    valid = (t > 0).float()
    num = F.interpolate((t * valid).unsqueeze(0), size=size, mode="bilinear",
                        align_corners=False, antialias=down).squeeze(0)
    den = F.interpolate(valid.unsqueeze(0), size=size, mode="bilinear",
                        align_corners=False, antialias=down).squeeze(0)
    out = num / den.clamp_min(1e-6)
    out[den < 0.5] = 0.0
    return out


def _resize(t: torch.Tensor, size, interp: str, holes: bool = False) -> torch.Tensor:
    """Resize a (C, H, W) tensor to (h, w). antialias only on bilinear downscale."""
    h, w = size
    if t.shape[-2] == h and t.shape[-1] == w:
        return t
    if interp == "bilinear":
        down = h < t.shape[-2] or w < t.shape[-1]
        if holes:
            return _resize_holes(t, (h, w), down)
        return F.interpolate(
            t.unsqueeze(0), size=(h, w), mode="bilinear",
            align_corners=False, antialias=down,
        ).squeeze(0)
    return F.interpolate(t.unsqueeze(0).float(), size=(h, w), mode="nearest").squeeze(0).to(t.dtype)


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


class RandomResizedCrop:
    """Crop a random area/aspect region from the NATIVE-res sample, THEN resize to
    (size x size) -- the crop-then-resize order (torchvision/albumentations style).

    Unlike a resize-first pipeline (squash the whole frame to size, then crop a
    zoom-in window of an already-downsampled image), this keeps the cropped region
    at native sampling density and resizes exactly ONCE -- so detail/values are far
    better preserved for dense geometry tasks (depth/normal/boundary).

    ``scale`` is the kept fraction of the source AREA (zoom-in only at the lower
    end), ``ratio`` is the crop aspect range (log-uniform; kept tight to limit the
    distortion that frozen experts -- pretrained on a fixed input distribution --
    are sensitive to). With prob 1-p the crop is skipped and the full frame is
    resized straight to size (the validation framing), so the model still sees the
    canonical whole scene on a fraction of samples.
    """

    def __init__(self, size=512, scale=(0.5, 1.0), ratio=(0.85, 1.18), p=0.8):
        self.size = size
        self.scale = scale
        self.log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        self.p = p

    def _params(self, h, w):
        """Sample a valid (top, left, crop_h, crop_w); torchvision-style retry."""
        area = float(h * w)
        for _ in range(10):
            target = area * (self.scale[0] + torch.rand(1).item() * (self.scale[1] - self.scale[0]))
            ar = math.exp(self.log_ratio[0] + torch.rand(1).item() * (self.log_ratio[1] - self.log_ratio[0]))
            cw = int(round(math.sqrt(target * ar)))
            ch = int(round(math.sqrt(target / ar)))
            if 0 < cw <= w and 0 < ch <= h:
                top = int(torch.randint(0, h - ch + 1, (1,)).item())
                left = int(torch.randint(0, w - cw + 1, (1,)).item())
                return top, left, ch, cw
        # fallback: largest centre crop that fits the mean aspect
        side = min(h, w)
        return (h - side) // 2, (w - side) // 2, side, side

    def __call__(self, sample):
        ref = sample[IMAGE_KEY]
        h, w = ref.shape[-2], ref.shape[-1]
        s = self.size
        if torch.rand(1).item() >= self.p:                       # pass-through = val framing
            return {k: _resize(v, (s, s), _spec(k)["interp"], _spec(k).get("holes", False))
                    for k, v in sample.items()}
        top, left, ch, cw = self._params(h, w)
        out = {}
        for k, v in sample.items():
            crop = v[..., top:top + ch, left:left + cw]
            out[k] = _resize(crop, (s, s), _spec(k)["interp"], _spec(k).get("holes", False))
        return out


class RandomHorizontalFlip:
    """Flip horizontally with prob p; surface-normal x-component (ch 0) is negated."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, sample):
        if torch.rand(1).item() >= self.p:
            return sample
        out = {}
        for k, v in sample.items():
            v = torch.flip(v, dims=[-1])
            if _spec(k)["normal"]:
                v = v.clone()
                v[0] = -v[0]
            out[k] = v
        return out


class FixedResize:
    """Resize every entry to (size, size) — validation / inference path."""

    def __init__(self, size=512):
        self.size = size

    def __call__(self, sample):
        return {k: _resize(v, (self.size, self.size), _spec(k)["interp"], _spec(k).get("holes", False))
                for k, v in sample.items()}


def _fancy_pca(img, alpha_std=0.1):
    """AlexNet-style PCA colour jitter; per-image RGB eigen perturbation."""
    c, h, w = img.shape
    flat = img.reshape(c, -1)
    mean = flat.mean(dim=1, keepdim=True)
    cov = (flat - mean) @ (flat - mean).t() / flat.shape[1]
    evals, evecs = torch.linalg.eigh(cov)
    alpha = torch.randn(c, device=img.device) * alpha_std
    delta = (evecs @ (alpha * evals)).reshape(c, 1, 1)
    return img + delta


class Photometric:
    """Appearance jitter — IMAGE ONLY, never touches labels (no geometry).

    OneOf(ColorJitter, FancyPCA) p=0.5, Gaussian noise (std in [0.01, 0.02]) p=0.3,
    Gaussian blur (kernel in {3, 5}) p=0.3, and random brightness/contrast (+-0.15)
    p=0.3, as in the supplementary. Operates on the (3,H,W) float image in [0,1] and
    re-clamps to [0,1].
    """

    def __init__(self):
        self.jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)

    @staticmethod
    def _rand():
        return torch.rand(1).item()

    def __call__(self, sample):
        img = sample[IMAGE_KEY]
        if self._rand() < 0.5:                                   # OneOf(ColorJitter, FancyPCA)
            img = self.jitter(img) if self._rand() < 0.5 else _fancy_pca(img)
        if self._rand() < 0.3:                                   # GaussNoise ~U(0.01, 0.02)
            std = 0.01 + self._rand() * 0.01
            img = img + torch.randn_like(img) * std
        if self._rand() < 0.3:                                   # GaussianBlur, kernel in {3,5}
            k = 3 if self._rand() < 0.5 else 5
            img = T.functional.gaussian_blur(img, kernel_size=k)
        if self._rand() < 0.3:                                   # RandomBrightnessContrast (+-0.15)
            alpha = 1.0 + (self._rand() * 2.0 - 1.0) * 0.15      # contrast gain
            beta = (self._rand() * 2.0 - 1.0) * 0.15             # brightness shift
            img = img * alpha + beta
        sample[IMAGE_KEY] = img.clamp(0.0, 1.0)
        return sample


class Finalize:
    """Cast to loss-ready tensors: index -> long (H,W); normals re-L2-normalized."""

    def __call__(self, sample):
        out = {}
        for k, v in sample.items():
            spec = _spec(k)
            if spec["normal"]:
                norm = v.norm(dim=0, keepdim=True)
                v = torch.where(norm > 1e-6, v / norm.clamp_min(1e-6), torch.zeros_like(v))
            if spec["kind"] == "index":
                out[k] = v.squeeze(0).round().long()
            else:
                out[k] = v.contiguous()
        return out


def train_transform(crop_size=512):
    """Supplementary "Input and augmentation": RandomResizedCrop (p=0.8, scale [0.5, 1],
    ratio [0.85, 1.18]) -> horizontal flip (p=0.5) -> photometric jitter."""
    return Compose([
        RandomResizedCrop(crop_size, scale=(0.5, 1.0), ratio=(0.85, 1.18), p=0.8),
        RandomHorizontalFlip(0.5),
        Photometric(),
        Finalize(),
    ])


def val_transform(size=512):
    return Compose([FixedResize(size), Finalize()])
