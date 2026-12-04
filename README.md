# DATA 4401 Project 4: Alex vs. Kelly with DINOv3

Can we tell photos taken by Alex from photos taken by Kelly? See `DATA4401-Project04.pdf` for the full spec.

## Approach

**Phase 1: frozen DINOv3 + a small head.** With only about 400 labeled photos, fine-tuning a big network
overfits. Instead we use [DINOv3](https://github.com/facebookresearch/dinov3) (Meta's self-supervised ViT, trained on 1.7B images)
as a frozen feature extractor. On top of its embeddings we fit a regularized logistic regression or an RBF SVM.

- **Pixels only.** Every image is cut into **square crops** before the model sees it, so aspect ratio
  (a device proxy, banned by the spec) can't leak in. Metadata is dropped as soon as the file is decoded.
  - Each crop is resampled to a common 160 px first, so the original resolution can't leak through as blur.
  - Every photo is reduced to a dithered 64-colour palette. All of the palette-format (dithered, ≤256-colour) files
    are Alex's, so otherwise "dithered" or "few colours" → Alex would be learnable. 64 is below every file's own
    colour count, so every image comes out with the same number of colours. `src/audit_leakage.py` checks that file artifacts don't move predictions.
- **Test-time averaging.** 3 square crops along the long side × horizontal flip = 6 views per photo, with embeddings averaged.
- **Features.** CLS token, mean patch token, or both concatenated (`cls+patch`).
- **Honest evaluation.** Nested CV: hyperparameters are tuned in an inner 5-fold loop, and repeated stratified 5-fold CV
  forms the outer loop. The out-of-fold P(Kelly) for every photo feeds Phase 2.

**Phase 2:** hand-label at least 20 yes/no features (`labels/codebook.md`), then measure which ones track the model's
P(Kelly), whether they predict the author on their own, and whether they add anything to DINOv3.
Occlusion heatmaps show *where* in each photo the model is looking.

**Phase 3:** `outputs/<run>/holdout2_predictions.csv` holds our P(Kelly) for each photo, ready to average with the other teams'.

## Setup

```bash
pip install -r requirements.txt
```

DINOv3 weights on Hugging Face are **gated**:
1. Open https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m (and `-vitl16-` if you want the larger model),
   then click "Agree and access". Approval is usually quick.
2. `hf auth login` with a read token from https://huggingface.co/settings/tokens

## Data

Copy the Dropbox folders in (git ignores the `data/` folder):

```
data/alex/       256 photos by Alex
data/kelly/      229 photos by Kelly
data/holdout1/   20 unlabeled
data/holdout2/   46 unlabeled (TestSet03)
```

## Run

```bash
# 1. embed (ViT-B/16 at 224px takes a few minutes on an M-series Mac; vitl16 is slower and usually a bit better)
python src/extract_features.py --model vitl16 --size 224     # -> features/vitl16_224_pal64.npz
python src/extract_features.py --model vitb16 --size 224     # optional, for comparison

# 2. classify: prints CV accuracy/AUC per config and writes outputs/vitl16_224_pal64/
python src/train.py --features features/vitl16_224_pal64.npz

# 3. heatmaps of the most confident and misclassified photos -> outputs/vitl16_224_pal64/heatmaps/
python src/heatmaps.py --run outputs/vitl16_224_pal64

# 4. leakage audit (~20 min): does changing only file artifacts move P(Kelly)?
python src/audit_leakage.py --features features/vitl16_224_pal64.npz

# 5. Phase 2
python src/phase2.py --make-template          # -> labels/feature_labels.csv (shuffled, blank)
#    ...hand-label it...
python src/phase2.py --run outputs/vitl16_224_pal64
```

### Outputs (`outputs/<model>_<size>/`)
| file | what |
|---|---|
| `cv_results.csv` | CV accuracy / AUC / log-loss for every feature set × head |
| `oof_predictions.csv` | out-of-fold P(Kelly) for each training photo (use this for Phase 2 and for error analysis) |
| `holdout1_predictions.csv`, `holdout2_predictions.csv` | final predictions + confidence |
| `heatmaps/` | occlusion maps |
| `phase2_univariate.csv`, `phase2_feature_effects.png` | Phase 2 results |
