"""Leakage audit: does the model react to file artifacts instead of photo content?

The training files differ by author in ways that are not photographic style:
  - format: Alex = RGBA (178) or 256-colour palette (78); Kelly = RGB (229)
  - size:   short side 225 or 169 px is almost always Kelly
Counterfactual test: alter only the artifact (identical content), then measure how far
the cross-validated P(Kelly) moves. A content-only model should barely react.

Variants (each applied to every training photo before the normal crop pipeline):
  quantize  - dithered 256-colour palette, as in Alex's P-mode files
  quantize88 - dithered 88-colour palette, like Alex's lowest-colour file (tests colour count)
  short225  - downscale so the short side = 225 px
  short169  - downscale so the short side = 169 px
  jpeg70    - re-save as JPEG quality 70 (a different compression history)

Also reports CV accuracy when training AND testing on quantized images (the "quantize
everything" defence that neutralizes the palette artifact).

Usage:
  python src/audit_leakage.py --features features/vitl16_224.npz
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import DATA, device, dinov3_tokens, load_dinov3, load_rgb, make_views, neutralize_palette
from train import get_X, heads

VARIANTS = {
    "quantize": lambda im: im.quantize(256).convert("RGB"),
    "quantize88": lambda im: im.quantize(88).convert("RGB"),
    "short225": lambda im: shrink(im, 225),
    "short169": lambda im: shrink(im, 169),
    "jpeg70": lambda im: jpeg(im, 70),
}


def jpeg(im: Image.Image, q: int) -> Image.Image:
    import io

    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def shrink(im: Image.Image, short: int) -> Image.Image:
    w, h = im.size
    s = short / min(w, h)
    return im if s >= 1 else im.resize((round(w * s), round(h * s)), Image.LANCZOS)


@torch.no_grad()
def embed_all(model, paths, fn, size, n_crops, flip, pal, dev):
    cls_l, patch_l = [], []
    for p in paths:
        im = fn(load_rgb(p, palette_defense=False))  # alter the raw file pixels first...
        if pal:
            im = neutralize_palette(im)  # ...then apply the same defense as the real pipeline
        x = make_views(im, size, n_crops, flip).to(dev)
        cls, patches, _ = dinov3_tokens(model, x)
        cls_l.append(cls.mean(0).float().cpu().numpy())
        patch_l.append(patches.mean(1).mean(0).float().cpu().numpy())
    return {"cls": np.stack(cls_l), "patch": np.stack(patch_l)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--feature-set", default="cls")
    ap.add_argument("--seed", type=int, default=4401)
    args = ap.parse_args()

    d = np.load(args.features)
    meta = d["meta"]
    model_name, size, n_crops, flip = str(meta[0]), int(meta[1]), int(meta[2]), bool(int(meta[3]))
    pal = len(meta) > 4 and meta[4] == "1"
    print(f"{args.features}: palette defense {'ON' if pal else 'OFF'}")
    m = d["labels"] >= 0
    names, y = d["names"][m], d["labels"][m]
    X0 = get_X(d, args.feature_set)[m]

    dev = device()
    model = load_dinov3(model_name, dev)
    paths = [DATA / n for n in names]
    Xv = {}
    for v, fn in VARIANTS.items():
        print(f"embedding variant {v} ...", flush=True)
        e = embed_all(model, paths, fn, size, n_crops, flip, pal, dev)
        Xv[v] = get_X(e, args.feature_set)

    skf = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    p0 = np.zeros(len(y))
    pv = {v: np.zeros(len(y)) for v in VARIANTS}
    pq = np.zeros(len(y))  # train+test on quantized
    for k, (tr, te) in enumerate(skf.split(X0, y)):
        clf = heads(args.seed + k)["logreg"].fit(X0[tr], y[tr])
        p0[te] = clf.predict_proba(X0[te])[:, 1]
        for v in VARIANTS:
            pv[v][te] = clf.predict_proba(Xv[v][te])[:, 1]
        cq = heads(args.seed + k)["logreg"].fit(Xv["quantize"][tr], y[tr])
        pq[te] = cq.predict_proba(Xv["quantize"][te])[:, 1]

    rows = [{"test_images": "original", "acc": accuracy_score(y, p0 > .5), "auc": roc_auc_score(y, p0)}]
    for v in VARIANTS:
        dp = pv[v] - p0
        rows.append({"test_images": v, "acc": accuracy_score(y, pv[v] > .5), "auc": roc_auc_score(y, pv[v]),
                     "mean_dP_alex": dp[y == 0].mean(), "mean_dP_kelly": dp[y == 1].mean(),
                     "mean_abs_dP": np.abs(dp).mean(),
                     "flipped": int(((pv[v] > .5) != (p0 > .5)).sum())})
    rows.append({"test_images": "quantize (train+test)", "acc": accuracy_score(y, pq > .5), "auc": roc_auc_score(y, pq)})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nModel trained on ORIGINAL images, tested on altered copies (single 5-fold CV):")
    print(res.round(3).to_string(index=False))

    # palette-mode Alex photos vs other Alex photos: does the model treat them differently?
    from PIL import Image as _I
    is_p = np.array([_I.open(p).mode == "P" for p in paths])
    a = y == 0
    print(f"\nAlex palette-mode photos: mean P(Kelly)={p0[a & is_p].mean():.3f} (n={int((a & is_p).sum())}); "
          f"other Alex photos: {p0[a & ~is_p].mean():.3f} (n={int((a & ~is_p).sum())})")
    print("(positive dP = pushed toward Kelly)")


if __name__ == "__main__":
    main()
