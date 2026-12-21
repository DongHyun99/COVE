"""Task-instruction embeddings from the frozen sentence encoder (computed once, cached).

all-mpnet-base-v2 is loaded through ``transformers``; mean pooling over valid tokens and
l2 normalization reproduce the standard sentence-transformers embedding (768-d).

    uv run python -m cove.instructions      # precompute NYUD + PASCAL caches
"""

from __future__ import annotations

import hashlib
import os

import torch
import torch.nn.functional as F

from cove.config import COVEConfig, preset

DEFAULT_CACHE = "cache/instructions"


@torch.no_grad()
def encode(texts: list, model_name: str) -> torch.Tensor:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out = []
    for text in texts:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        out.append(F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9), dim=-1)[0])
    return torch.stack(out).float()


def cache_path(config: COVEConfig, cache_dir: str = DEFAULT_CACHE) -> str:
    names = list(config.tasks)
    texts = [config.tasks[n]["instruction"] for n in names]
    key = "|".join(names) + "||" + "||".join(texts) + "||" + config.instruction_encoder
    digest = hashlib.md5(key.encode()).hexdigest()[:10]
    return os.path.join(cache_dir, f"{config.dataset}_{len(names)}tasks_{digest}.pt")


def load_instructions(config: COVEConfig, cache_dir: str = DEFAULT_CACHE, compute: bool = True) -> torch.Tensor:
    """(T, 768) instruction embeddings in ``config.tasks`` order."""
    path = cache_path(config, cache_dir)
    if os.path.exists(path):
        return torch.load(path, map_location="cpu")
    if not compute:
        raise FileNotFoundError(f"instruction cache missing: {path}")
    tokens = encode([config.tasks[n]["instruction"] for n in config.tasks], config.instruction_encoder)
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(tokens, path)
    return tokens


if __name__ == "__main__":
    for dataset in ("NYUD", "PASCAL"):
        cfg = preset(dataset)
        print(f"{dataset}: {tuple(load_instructions(cfg).shape)} -> {cache_path(cfg)}")
