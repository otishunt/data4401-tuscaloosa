"""Phase 2 helper: occlusion maps showing which regions drive P(Kelly).

A grey square is slid over a grid of positions in the (centre-crop) image, and the
change in log-odds of Kelly is recorded at each position. Red means covering that region
lowers it, so the region looks like a Kelly photo. Blue means it looks like Alex.
The method works for any head (logreg or SVM).

Usage:
  python src/heatmaps.py --run outputs/vitb16_224 --n 12          # most confident + misclassified
  python src/heatmaps.py --run outputs/vitb16_224 --images alex/IMG_001.jpg kelly/IMG_9.jpg
"""
from __future__ import annotations

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import DATA, device, dinov3_tokens, load_dinov3, load_rgb, square_crops, to_tensor
from train import get_X


def embed(model, x):
    cls, patches, _ = dinov3_tokens(model, x)
    return {"cls": cls.float().cpu().numpy(), "patch": patches.mean(1).float().cpu().numpy()}


@torch.no_grad()
def occlusion(model, clf, fs, crop, size, grid, dev):
    base = to_tensor(crop, size)
    cell = size // grid
    batch = [base]
    for i in range(grid):
        for j in range(grid):
            x = base.clone()
            x[:, i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = 0.0  # 0 = mean colour after normalisation
            batch.append(x)
    probs = []
    for k in range(0, len(batch), 16):
        e = embed(model, torch.stack(batch[k:k + 16]).to(dev))
        probs.append(clf.predict_proba(get_X(e, fs))[:, 1])
    probs = np.clip(np.concatenate(probs), 1e-6, 1 - 1e-6)
    lo = np.log(probs / (1 - probs))  # log-odds stay informative when P is near 0 or 1
    return probs[0], (lo[0] - lo[1:]).reshape(grid, grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output folder written by train.py")
    ap.add_argument("--images", nargs="*", help="paths relative to data/")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--grid", type=int, default=8)
    args = ap.parse_args()

    bundle = joblib.load(f"{args.run}/final_model.joblib")
    clf, fs = bundle["model"], bundle["features"]
    meta = np.load(bundle["source"])["meta"]
    model_name, size = str(meta[0]), int(meta[1])
    pal = len(meta) > 4 and meta[4] == "1"  # older feature files predate the palette defense

    if args.images:
        imgs = args.images
    else:
        oof = pd.read_csv(f"{args.run}/oof_predictions.csv")
        k = args.n // 3
        imgs = (list(oof.nlargest(k, "p_kelly").image) + list(oof.nsmallest(k, "p_kelly").image)
                + list(oof[~oof.correct].sample(min(args.n - 2 * k, (~oof.correct).sum()), random_state=0).image))

    dev = device()
    model = load_dinov3(model_name, dev)
    out = f"{args.run}/heatmaps"
    import os

    os.makedirs(out, exist_ok=True)
    for rel in imgs:
        crop = square_crops(load_rgb(DATA / rel, palette_defense=pal), 1)[0].resize((size, size))
        p, heat = occlusion(model, clf, fs, crop, size, args.grid, dev)
        lim = max(abs(heat).max(), 1e-3)
        fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
        ax[0].imshow(crop)
        ax[0].set_title(f"{rel}\nP(Kelly) = {p:.2f}", fontsize=9)
        ax[1].imshow(crop)
        im = ax[1].imshow(heat, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.55,
                          extent=(0, size, size, 0), interpolation="bilinear")
        ax[1].set_title("red = region says Kelly, blue = says Alex", fontsize=9)
        fig.colorbar(im, ax=ax[1], fraction=0.046, label="drop in log-odds(Kelly) when hidden")
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fn = f"{out}/{rel.replace('/', '__').rsplit('.', 1)[0]}.png"
        fig.savefig(fn, dpi=110)
        plt.close(fig)
        print(f"{rel}: P(Kelly)={p:.2f} -> {fn}")


if __name__ == "__main__":
    main()
