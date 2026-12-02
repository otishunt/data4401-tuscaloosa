"""Phase 2: relate hand-labeled features to the DINOv3 model's predictions.

  1. --make-template   writes labels/feature_labels.csv (one row per training photo, features blank)
  2. (hand-label it)
  3. python src/phase2.py --run outputs/vitb16_224

Analyses:
  a) Per feature: how common it is for each author, and mean P(Kelly) with vs. without it
     (point-biserial correlation with the model's out-of-fold P(Kelly)).
  b) Which features jointly explain the model: OLS of logit(P(Kelly)) on all features (R^2 + coefficients).
  c) Can the features alone predict the author? (CV accuracy, logistic regression and random forest)
  d) Do the features add anything to the model? (CV: model logit alone vs. logit + features)
"""
from __future__ import annotations

import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, ROOT, list_images

LABELS = ROOT / "labels" / "feature_labels.csv"
CODEBOOK = ROOT / "labels" / "codebook.md"


def make_template():
    cols = re.findall(r"^\| `(\w+)` \|", CODEBOOK.read_text(), flags=re.M)
    imgs = [str(p.relative_to(DATA)) for s in ["alex", "kelly"] for p in list_images(s)]
    if not imgs:
        raise SystemExit("no images in data/alex or data/kelly yet")
    if LABELS.exists():
        raise SystemExit(f"{LABELS} already exists; refusing to overwrite hand labels")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"image": imgs})
    df = df.iloc[rng.permutation(len(df))]  # shuffled so labelers don't see author blocks
    for c in cols:
        df[c] = ""
    df["labeler"] = ""
    df.to_csv(LABELS, index=False)
    print(f"wrote {LABELS}: {len(df)} photos x {len(cols)} features")


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cv_acc(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    s = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    return s.mean(), s.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-template", action="store_true")
    ap.add_argument("--run", help="output folder from train.py")
    ap.add_argument("--labels", default=str(ROOT / "labeled_data.csv"), help="hand-label CSV")
    args = ap.parse_args()
    if args.make_template:
        return make_template()

    lab = pd.read_csv(args.labels)
    if "image" not in lab.columns:  # teammate format: image_id like "Kelly/Kelly-Image68.png"
        lab = lab.rename(columns={"image_id": "image"})
    # match data/ naming: lowercase folder + filename
    lab["image"] = lab["image"].map(lambda s: "/".join([s.split("/")[0].lower(), s.split("/")[-1]]))
    oof = pd.read_csv(f"{args.run}/oof_predictions.csv")
    feats = [c for c in lab.columns
             if c not in {"image", "labeler", "author"} and pd.api.types.is_numeric_dtype(lab[c])]
    missing = set(oof["image"]) - set(lab["image"])
    if missing:
        print(f"warning: {len(missing)} training photos have no labels, e.g. {sorted(missing)[:3]}")
    df = oof.merge(lab, on="image", how="inner")
    df = df.dropna(subset=feats)
    print(f"{len(df)} photos with complete labels, {len(feats)} features")
    y = (df["true"] == "Kelly").astype(int).values
    F = df[feats].astype(int).values
    z = logit(df["p_kelly"].values)

    # a) univariate
    rows = []
    for i, f in enumerate(feats):
        x = F[:, i]
        r, pr = stats.pointbiserialr(x, df["p_kelly"]) if 0 < x.sum() < len(x) else (np.nan, np.nan)
        tab = [[((x == 1) & (y == 1)).sum(), ((x == 1) & (y == 0)).sum()],
               [((x == 0) & (y == 1)).sum(), ((x == 0) & (y == 0)).sum()]]
        _, pf = stats.fisher_exact(tab)
        rows.append({"feature": f, "pct_alex": x[y == 0].mean().round(3), "pct_kelly": x[y == 1].mean().round(3),
                     "author_fisher_p": round(pf, 4),
                     "mean_pKelly_if_yes": df["p_kelly"][x == 1].mean().round(3),
                     "mean_pKelly_if_no": df["p_kelly"][x == 0].mean().round(3),
                     "corr_with_pKelly": round(r, 3), "corr_p": round(pr, 4)})
    uni = pd.DataFrame(rows).sort_values("corr_with_pKelly", key=abs, ascending=False)
    uni.to_csv(f"{args.run}/phase2_univariate.csv", index=False)
    print("\n(a) features most associated with model P(Kelly):")
    print(uni.to_string(index=False))

    # b) jointly explaining the model
    Fz = StandardScaler().fit_transform(F)
    ols = LinearRegression().fit(Fz, z)
    r2 = ols.score(Fz, z)
    coefs = pd.Series(ols.coef_, index=feats).sort_values()
    print(f"\n(b) hand features explain R^2 = {r2:.2f} of the model's logit(P(Kelly))")
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(feats) + 1))
    ax.barh(coefs.index, coefs.values, color=np.where(coefs.values > 0, "#c0392b", "#2c6fbb"))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("standardized effect on logit P(Kelly)  (→ Kelly, ← Alex)")
    ax.set_title(f"What the DINOv3 model 'sees' (R² = {r2:.2f})")
    fig.tight_layout()
    fig.savefig(f"{args.run}/phase2_feature_effects.png", dpi=130)

    # c) features alone -> author
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    rf = RandomForestClassifier(500, min_samples_leaf=3, random_state=0)
    print("\n(c) hand features alone predicting author (CV accuracy):")
    print("    logistic: %.3f ± %.3f" % cv_acc(lr, F, y))
    print("    forest:   %.3f ± %.3f" % cv_acc(rf, F, y))

    # d) do features add to the model? (the model logit is already out-of-fold, so this is fair)
    base = cv_acc(LogisticRegression(), z[:, None], y)
    both = cv_acc(make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
                  np.column_stack([z, F]), y)
    print("\n(d) DINOv3 logit alone:      %.3f ± %.3f" % base)
    print("    DINOv3 logit + features:  %.3f ± %.3f" % both)
    print(f"\nwrote {args.run}/phase2_univariate.csv and phase2_feature_effects.png")


if __name__ == "__main__":
    main()
