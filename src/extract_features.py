"""Phase 1a: embed every image with a frozen DINOv3 backbone.

Each image gives (n_crops x [1 or 2 flips]) square views. Embeddings are averaged
across views. Per image we store:
  cls   - CLS token
  patch - mean of patch tokens

Usage:
  python src/extract_features.py --model vitb16 --size 224
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import (DATA, FEATURES, PALETTE_COLORS, SPLITS, device, dinov3_tokens, list_images, load_dinov3,
                    load_rgb, make_views)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vitb16", help="vits16|vitb16|vitl16|vith16 or a HF repo id")
    ap.add_argument("--size", type=int, default=224, help="square input side (multiple of 16)")
    ap.add_argument("--crops", type=int, default=3, help="square crops along the long side")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--no-palette-defense", action="store_true",
                    help="skip palette quantization (leaks file format; for audits only)")
    args = ap.parse_args()

    dev = device()
    print(f"device={dev}  model={args.model}  size={args.size}")
    model = load_dinov3(args.model, dev)

    names, splits, labels, cls_l, patch_l = [], [], [], [], []
    t0 = time.time()
    for split, y in SPLITS.items():
        paths = list_images(split)
        print(f"{split}: {len(paths)} images")
        for i, p in enumerate(paths):
            try:
                im = load_rgb(p, palette_defense=not args.no_palette_defense)
            except Exception as e:  # unreadable file: report and skip
                print(f"  !! skipping {p.name}: {e}")
                continue
            x = make_views(im, args.size, args.crops, not args.no_flip).to(dev)
            cls, patches, _ = dinov3_tokens(model, x)
            cls_l.append(cls.mean(0).float().cpu().numpy())
            patch_l.append(patches.mean(1).mean(0).float().cpu().numpy())
            names.append(str(p.relative_to(DATA)))
            splits.append(split)
            labels.append(-1 if y is None else y)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(paths)}  ({time.time() - t0:.0f}s)")
            if dev.type == "mps":
                torch.mps.empty_cache()

    FEATURES.mkdir(exist_ok=True)
    tag = "" if args.no_palette_defense else f"_pal{PALETTE_COLORS}"
    out = FEATURES / f"{args.model.split('/')[-1]}_{args.size}{tag}.npz"
    np.savez(out, names=np.array(names), splits=np.array(splits), labels=np.array(labels),
             cls=np.stack(cls_l), patch=np.stack(patch_l),
             meta=np.array([args.model, args.size, args.crops, int(not args.no_flip),
                             int(not args.no_palette_defense)], dtype=str))
    print(f"saved {out}  ({len(names)} images, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
