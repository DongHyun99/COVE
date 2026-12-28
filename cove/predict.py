"""Predict every task for image files and save the results as PNGs.

    uv run python -m cove.predict --checkpoint hf://Donghyun99/COVE/pascal --input image.jpg

For each image, ``<output>/<image name>/`` receives one ``<task>.png`` per task at the original
resolution, plus ``overview.png`` (the input and all predictions side by side). ``--save-npy``
also writes the values behind the PNGs: class ids, probabilities, metres, or unit normals.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm

from cove import utils
from cove.data.transforms import IMAGE_KEY, val_transform
from cove.evaluate import prediction_array
from cove.experts import FrozenExperts
from cove.instructions import load_instructions
from cove.model import COVE

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _voc_palette(n: int = 256) -> np.ndarray:
    """PASCAL VOC colour map: class-id bits spread over the high bits of R, G, B."""
    ids = np.arange(n)
    palette = np.zeros((n, 3), dtype=np.uint8)
    for bit in range(8):
        for channel in range(3):
            palette[:, channel] |= (((ids >> (3 * bit + channel)) & 1) << (7 - bit)).astype(np.uint8)
    return palette


PALETTE = _voc_palette()


def find_images(inputs: list[str]) -> list[Path]:
    """Expand files and directories (non-recursive); image names must be unique."""
    paths = []
    for item in map(Path, inputs):
        if item.is_dir():
            paths += sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        elif item.is_file():
            paths.append(item)
        else:
            raise FileNotFoundError(f"no such image or directory: {item}")
    if not paths:
        raise FileNotFoundError(f"no images found in {inputs}")
    seen = {}
    for path in paths:
        if path.stem in seen:
            raise ValueError(f"{seen[path.stem]} and {path} would share one output folder; rename one of them")
        seen[path.stem] = path
    return paths


def restore(task: str, pred: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """Resize a (C, h, w) prediction to ``size`` = (H, W), then post-process it."""
    pred = F.interpolate(pred[None].float(), size=size, mode="bilinear", align_corners=False)[0]
    if task == "surface_normal":
        pred = F.normalize(pred, dim=0)
    return prediction_array(task, pred)


def render(task: str, array: np.ndarray, dataset: str) -> Image.Image:
    """Colour image of a post-processed prediction."""
    if task in ("semantic_segmentation", "human_parsing"):
        # PASCAL class 0 is background (black); NYUD has no background class.
        offset = 1 if dataset == "NYUD" else 0
        return Image.fromarray(PALETTE[array.astype(np.int64) + offset])
    if task == "surface_normal":
        rgb = (array.transpose(1, 2, 0) + 1) / 2
        return Image.fromarray((rgb * 255).round().clip(0, 255).astype(np.uint8))
    if task == "depth_estimation":                       # per-image range, near = bright
        depth = array[0]
        array = (depth.max() - depth) / max(float(depth.max() - depth.min()), 1e-6)
    gray = Image.fromarray((array * 255).round().clip(0, 255).astype(np.uint8))
    return gray.convert("RGB")


def overview(images: list[Image.Image], height: int = 384) -> Image.Image:
    width = max(1, round(images[0].width * height / images[0].height))
    canvas = Image.new("RGB", (width * len(images), height))
    for i, image in enumerate(images):
        canvas.paste(image.resize((width, height), Image.Resampling.BILINEAR), (i * width, 0))
    return canvas


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Predict every task for image files")
    p.add_argument("--checkpoint", required=True,
                   help=".pt file, release directory, or hf://<user>/<repo>/<folder>")
    p.add_argument("--input", required=True, nargs="+", help="image files and/or directories")
    p.add_argument("--output", default="predictions", help="output directory")
    p.add_argument("--save-npy", action="store_true", help="also save the prediction values as .npy")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    paths = find_images(args.input)
    device = torch.device(args.device)
    state = utils.load_checkpoint(args.checkpoint)
    config = utils.checkpoint_config(state)
    config.query_pretrained = None                       # weights come from the checkpoint
    model = COVE(config).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    experts = FrozenExperts(config).to(device)
    instructions = load_instructions(config).to(device)
    transform = val_transform(config.image_size)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    for path in tqdm(paths, desc="predict"):
        source = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        image = torch.from_numpy(np.asarray(source, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
        image = transform({IMAGE_KEY: image})[IMAGE_KEY][None].to(device)
        with autocast:
            predictions = model(image, experts(image), instructions)["predictions"]
        folder = Path(args.output) / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        panels = [source]
        for task, pred in predictions.items():
            array = restore(task, pred[0], (source.height, source.width))
            panels.append(render(task, array, config.dataset))
            panels[-1].save(folder / f"{task}.png")
            if args.save_npy:
                np.save(folder / f"{task}.npy", array)
        overview(panels).save(folder / "overview.png")
    print(f"[COVE] wrote {len(paths)} prediction folder(s) to {args.output}")


if __name__ == "__main__":
    main()
