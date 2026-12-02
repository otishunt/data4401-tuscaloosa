"""Phase 1b: classify Alex vs Kelly from frozen DINOv3 embeddings.

- Compares feature sets (cls / patch / cls+patch) and heads (logistic regression, RBF SVM).
- Estimates performance honestly with nested CV: hyperparameters are tuned in an inner
  loop, and repeated stratified 5-fold CV forms the outer loop.
- Writes out-of-fold P(Kelly) for every training photo; Phase 2 uses these.
- Refits the best configuration on all labeled photos and predicts both holdout sets.

Usage:
  python src/train.py --features features/vitb16_224.npz
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

from common import CLASS_NAMES, OUTPUTS

FEATURE_SETS = ["cls", "patch", "cls+patch"]


def get_X(d, which: str) -> np.ndarray:
    parts = [d[k] for k in which.split("+")]
    # L2-normalize each block so neither dominates when concatenated
    parts = [p / np.linalg.norm(p, axis=1, keepdims=True) for p in parts]
    return np.concatenate(parts, axis=1)


def heads(seed: int):
    return {
        "logreg": GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
            {"logisticregression__C": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]},
            cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="neg_log_loss"),
        "svm": GridSearchCV(
            make_pipeline(Normalizer(), CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False)),
            {"calibratedclassifiercv__estimator__C": [0.3, 1, 3, 10]},
            cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="neg_log_loss"),
    }


def nested_cv(X, y, head_name, repeats, seed):
    """Return metrics dict and out-of-fold probabilities averaged over repeats."""
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    oof_sum, oof_n = np.zeros(len(y)), np.zeros(len(y))
    accs, aucs, lls = [], [], []
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        m = heads(seed + k)[head_name].fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        oof_sum[te] += p
        oof_n[te] += 1
        accs.append(accuracy_score(y[te], p > 0.5))
        aucs.append(roc_auc_score(y[te], p))
        lls.append(log_loss(y[te], p, labels=[0, 1]))
    return ({"acc": np.mean(accs), "acc_sd": np.std(accs), "auc": np.mean(aucs),
             "logloss": np.mean(lls)}, oof_sum / oof_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=4401)
    args = ap.parse_args()

    d = np.load(args.features)
    names, splits, labels = d["names"], d["splits"], d["labels"]
    tr_mask = labels >= 0
    y = labels[tr_mask]
    print(f"{args.features}: {tr_mask.sum()} labeled ({(y == 0).sum()} Alex / {(y == 1).sum()} Kelly)")

    rows, oofs = [], {}
    for fs in FEATURE_SETS:
        X = get_X(d, fs)[tr_mask]
        for h in ["logreg", "svm"]:
            met, oof = nested_cv(X, y, h, args.repeats, args.seed)
            rows.append({"features": fs, "head": h, **met})
            oofs[(fs, h)] = oof
            print(f"  {fs:10s} {h:7s} acc={met['acc']:.3f}±{met['acc_sd']:.3f} "
                  f"auc={met['auc']:.3f} logloss={met['logloss']:.3f}")

    res = pd.DataFrame(rows).sort_values("logloss")
    best = res.iloc[0]
    fs, h = best["features"], best["head"]
    print(f"\nbest: {fs} + {h}  (CV acc {best['acc']:.3f}, AUC {best['auc']:.3f})")

    tag = args.features.split("/")[-1].removesuffix(".npz")
    out = OUTPUTS / tag
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "cv_results.csv", index=False)

    oof = oofs[(fs, h)]
    pd.DataFrame({"image": names[tr_mask], "true": [CLASS_NAMES[v] for v in y],
                  "p_kelly": oof.round(4),
                  "pred": [CLASS_NAMES[int(v)] for v in oof > 0.5],
                  "correct": (oof > 0.5) == (y == 1)}).to_csv(out / "oof_predictions.csv", index=False)

    # final model on all labeled photos
    X_all = get_X(d, fs)
    final = heads(args.seed)[h].fit(X_all[tr_mask], y)
    joblib.dump({"model": final.best_estimator_, "features": fs, "head": h,
                 "source": args.features}, out / "final_model.joblib")
    for split in ["holdout1", "holdout2"]:
        m = splits == split
        if not m.any():
            continue
        p = final.predict_proba(X_all[m])[:, 1]
        pd.DataFrame({"image": names[m], "p_kelly": p.round(4),
                      "prediction": [CLASS_NAMES[int(v)] for v in p > 0.5],
                      "confidence": np.maximum(p, 1 - p).round(3)}).to_csv(out / f"{split}_predictions.csv", index=False)
        print(f"{split}: {m.sum()} predicted -> {out / f'{split}_predictions.csv'}")

    (out / "summary.json").write_text(json.dumps(
        {"best_features": fs, "best_head": h, "cv_acc": best["acc"], "cv_auc": best["auc"],
         "best_params": final.best_params_}, indent=2, default=str))
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
