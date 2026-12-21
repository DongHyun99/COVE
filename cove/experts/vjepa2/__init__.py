"""Minimal vendored copy of the V-JEPA 2.1 image encoder.

Source: https://github.com/facebookresearch/vjepa2 (MIT License, see LICENSE).
Only the encoder modules needed to load ``vjepa2_1_vitb_dist_vitG_384.pt`` are kept;
imports were rewritten to this package and the timm ``drop_path`` import was inlined.
"""
