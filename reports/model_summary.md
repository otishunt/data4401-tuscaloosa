# Project 4: Model Summary (Team Tuscaloosa)

## Approach
- **Backbone:** DINOv3 ViT-L/16 (Meta, 2025), a self-supervised vision transformer pretrained on 1.7B images. We kept it
  **frozen** and used it only to turn each photo into an embedding (CLS token + mean of the patch tokens).
  - Why frozen: ~485 labeled photos is far too few to fine-tune a 300M-parameter network without overfitting.
    A frozen backbone plus a small classifier is the standard move for small datasets.
- **Classifier:** L2-normalized embeddings → standardize → logistic regression (C tuned by inner CV).
  - We also tried an RBF SVM, CLS-only and patch-only features, and the smaller ViT-B/16. All landed within ~1–3 points;
    CLS+patch with logistic regression had the best log-loss.

## Pixels only: how we kept file artifacts out
The training files differ by author in ways that come from how the files were prepared, not from the photographer.
A model can exploit those differences without ever reading metadata, so we removed each one and then **tested** that it was gone.

| file property | Alex | Kelly | what we did |
|---|---|---|---|
| EXIF / PNG metadata | none | none | Never read. Each file is decoded straight to RGB values and rebuilt as a fresh image. |
| aspect ratio | mostly 4:3 and 3:2 | many 3:4 portrait (53 at 225×300, none for Alex) | The model only ever sees **square** crops: 3 along the long side + mirror images = 6 views, embeddings averaged. |
| resolution | short side almost always 300 px | 71 at 225 px, 9 at 169 px | Every crop is resampled to a common **160 px** (smaller than any photo) before the model's 224 px input, so upscaling blur can't reveal the original size. |
| file format / dithering | 178 RGBA + **78 palette files** (dithered) | 229 RGB | **Every** photo is reduced to a dithered colour palette, so the dithering pattern is the same for both authors. |
| colour count | palette files have 88–256 colours | ~48,000 colours | The palette has **64 colours**, fewer than any file has, so every image comes out with 60–64 colours whoever took it. |

(All RGBA files are fully opaque, so dropping alpha loses nothing.)

**Leakage audit** (`src/audit_leakage.py`): alter only the file artifact, keep the content identical, and see whether the
cross-validated P(Kelly) moves. A content-only model shouldn't react.

| altered copy | without defenses | final model: mean shift (Alex / Kelly) | flips |
|---|---|---|---|
| 256-colour palette | Kelly photos moved **0.094 toward Alex**, 17 flips | +0.002 / +0.006 | 7 |
| 88-colour palette (tests colour count) | not tested | 0.000 / +0.004 | 2 |
| shrunk to 225 px short side | 0.005 average shift, 0 flips | 0.000 / 0.000 | 2 |
| shrunk to 169 px short side | 0.012 average shift, 3 flips | +0.002 / +0.001 | 6 |
| re-saved as JPEG q70 | +0.048 / +0.013 (with the 256-colour defense) | +0.011 / +0.008 | 10 |

Every remaining shift is about 1 percentage point or less, with no consistent direction. The handful of flips are photos
already sitting near 50%.

The defenses cost accuracy: 92.2% → **89.0%**. We think part of the original number came from file artifacts rather than
from the photos, so 89.0% is the honest one.

## How well does it work?
- **Evaluation:** nested cross-validation. Repeated stratified 5-fold (×3), with hyperparameters tuned in an inner
  5-fold loop, so the reported numbers never saw their own test photos.

| model | CV accuracy | AUC |
|---|---|---|
| **DINOv3 ViT-L/16, CLS+patch, logistic, all defenses (final)** | **89.0% ± 3.0** | **0.960** |
| same, but without the palette/colour defenses (not compliant) | 92.2% ± 3.1 | 0.977 |
| hand-labeled features only (random forest) | 74.6% ± 3.0 | n/a |

- **Our honest expectation for the holdouts: lower than 89%.**
  - Holdout 2 looks unlike training: almost all 16:9 shots.
  - 7 of the 20 Holdout 1 predictions are below 70% confidence.
- **Least confident Holdout 1 calls:** 05 (P(Kelly)=0.42), 19 (0.43), 06 (0.39), 07 (0.36), 20 (0.36), 04 (0.64), 13 (0.31).

## Phase 2 so far: what is the model looking at?
- We hand-labeled 20 binary features (10 content, 10 composition) on all 485 training photos.
- Together they explain **R² = 0.54** of the model's log-odds of Kelly, up from 0.47 before the artifact defenses.
  The cleaned-up model relies more on things we can name.
- **Points to Alex:** buildings and architecture (58% of Alex photos vs 9% of Kelly's, by far the strongest signal) and vehicles.
- **Points to Kelly:** close-ups, people, blurred backgrounds (shallow focus).
- Hand features alone predict the author at ~73–75%. Adding them on top of DINOv3 does **not** improve accuracy
  (88.7% → 87.3%): the embedding already captures what they encode.
- Occlusion heatmaps (hide part of the photo, watch the prediction move) back this up. For example, the sky and the
  mountain in a photo taken from a moving train are what mark it as Alex.

## Holdout 1 predictions
| image | prediction | P(Kelly) |
|---|---|---|
| 01 | Kelly | 0.99 |
| 02 | Kelly | 0.84 |
| 03 | Alex | 0.21 |
| 04 | Kelly | 0.64 |
| 05 | Alex | 0.42 |
| 06 | Alex | 0.39 |
| 07 | Alex | 0.36 |
| 08 | Kelly | 1.00 |
| 09 | Alex | 0.09 |
| 10 | Kelly | 0.97 |
| 11 | Alex | 0.03 |
| 12 | Alex | 0.01 |
| 13 | Alex | 0.31 |
| 14 | Kelly | 0.88 |
| 15 | Kelly | 0.99 |
| 16 | Alex | 0.02 |
| 17 | Kelly | 0.96 |
| 18 | Alex | 0.07 |
| 19 | Alex | 0.43 |
| 20 | Alex | 0.36 |

*(Source: `outputs/vitl16_224_pal64/holdout1_predictions.csv`. The team prediction equals the model's prediction for every image; we did not overrule any calls by eye, including the close ones.)*
