# DATA 4401 Project 4: Alex vs. Kelly with DINOv3

Can we tell photos taken by Alex from photos taken by Kelly? See `DATA4401-Project04.pdf` for the full spec.

## Approach

Phase 1: we have about 485 labeled photos, which is too few to fine-tune a large network without overfitting. Instead
we use [DINOv3](https://github.com/facebookresearch/dinov3) (Meta's vision transformer, pretrained without labels on
1.7 billion images) without changing its weights, and use it only to turn each photo into an embedding. We then fit a
regularized logistic regression or an RBF SVM on the embeddings.

- Using pixels only:
  - Every image is cut into square crops before the model sees it, so aspect ratio (which the spec bans as a stand-in
    for the camera) can't be used. Metadata is never read; each file is decoded straight to pixel values.
  - Each crop is resized to 160 px first, so every photo is upscaled the same amount and the original resolution
    doesn't show up as blur.
  - Every photo is converted to a dithered 64-colour palette. All of the palette-format files (dithered, 256 colours or
    fewer) are Alex's, so without this step the model could learn that dithered or low-colour images are Alex's.
    Every file has more than 64 colours, so every image ends up with about the same number of colours.
  - `src/audit_leakage.py` checks that changing only these file properties doesn't change the predictions.
- Averaging views: 3 square crops along the long side, each also mirrored, gives 6 views per photo. We average their embeddings.
- Embedding options: the CLS token, the average patch token, or both joined together (`cls+patch`).
- Evaluation: nested cross-validation. Hyperparameters are tuned in an inner 5-fold loop, and the outer loop is
  stratified 5-fold CV repeated 3 times. The out-of-fold P(Kelly) for each photo is used in Phase 2.

Phase 2: hand-label at least 20 yes/no features (`labels/codebook.md`), then measure which ones are related to the
model's P(Kelly), whether they predict the author on their own, and whether adding them to DINOv3 helps.
Occlusion heatmaps show which parts of each photo the model relies on.

Phase 3: `outputs/<run>/holdout2_predictions.csv` has our P(Kelly) for each photo, so it can be averaged with other teams' predictions.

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
