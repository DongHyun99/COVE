"""Export a ``best*.pt`` / ``final.pt`` checkpoint (EMA weights) to a release directory.

    uv run python tools/export_release.py --src runs/<run>/best.pt --dst release/pascal
"""

import argparse

from cove import utils

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    args = p.parse_args()
    state = utils.load_checkpoint(args.src)
    if "ema" in state:
        raise SystemExit("last.pt holds raw training weights; export best*.pt or final.pt instead")
    utils.export_release(state, args.dst)
    print(f"[COVE] wrote {args.dst} (step {state['step']}, epoch {state['epoch']})")
