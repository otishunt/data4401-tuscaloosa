# Project 4: Model Summary (Team Tuscaloosa)

## Approach
- **Backbone:** DINOv3 ViT-L/16 (Meta, 2025), a self-supervised vision transformer pretrained on 1.7B images. We kept it
  **frozen** and used it only to turn each photo into an embedding (the CLS token).
  - Why frozen: ~485 labeled photos is far too few to fine-tune a 300M-parameter network without overfitting.
    A frozen backbone plus a small classifier is the standard move for small datasets.
- **Classifier:** L2-normalized CLS embedding → standardize → logistic regression (C tuned by inner CV).
  - We also tried an RBF SVM, mean-pooled patch tokens, CLS+patch concatenated, and the smaller ViT-B/16. All landed
    within ~1–4 points of each other; CLS + logistic regression had the best log-loss.
- **Preprocessing (pixels only, no metadata):**
  - Each photo becomes 3 overlapping **square** crops along its long side, plus their mirror images, so 6 views.
    Their embeddings are averaged.
  - Square crops mean the model never sees aspect ratio, which matters here: e.g. 53 of Kelly's photos are
    225×300 portrait and none of Alex's are.
  - **Leak we caught:** even with square crops, a crop from a 225 px photo gets upscaled more than one from a 300 px
    photo, so it is blurrier, and blur would have smuggled image size back in. Every crop is first resampled to a
    common 160 px (smaller than any photo's short side), then fed to the model at 224 px.
  - No EXIF anywhere (the provided PNGs have none anyway).

## How well does it work?
- **Evaluation:** nested cross-validation. Repeated stratified 5-fold (×3), with hyperparameters tuned in an inner 5-fold
  loop, so the reported numbers never saw their own test photos.

| model | CV accuracy | AUC |
|---|---|---|
| **DINOv3 ViT-L/16 + logistic (final)** | **92.2% ± 3.1** | **0.977** |
| DINOv3 ViT-B/16 + logistic | 91.9% ± 2.5 | 0.972 |
| hand-labeled features only (random forest) | 74.6% ± 3.0 | n/a |

- **Our honest expectation for the holdouts: lower than 92%.**
  - The holdout photos may not come from the same mix of trips/cameras as training.
  - Holdout 2 in particular looks different: almost all 16:9 shots.
  - Two models we'd expect to agree (ViT-B and ViT-L) agree on 19/20 Holdout 1 photos but only 33/46 Holdout 2 photos.
- **Least confident Holdout 1 calls:** images 03 (P(Kelly)=0.54), 05 (0.53), 20 (0.36). Treat these as coin flips.

## Phase 2 so far: what is the model looking at?
- We hand-labeled 20 binary features (10 content, 10 composition) on all 485 training photos.
- Together they explain **R² = 0.47** of the model's log-odds of Kelly, so the model is picking up about half of its
  signal from things we can name.
- **Points to Alex:** buildings and architecture (58% of Alex photos vs 9% of Kelly's, by far the strongest signal) and vehicles.
- **Points to Kelly:** close-ups, people, indoor shots, blurred backgrounds (shallow focus).
- Hand features alone predict the author at ~73–75%. Adding them on top of DINOv3 does **not** improve accuracy
  (93.0% → 91.4%): the embedding already captures what they encode.
- Occlusion heatmaps (hide part of the photo, watch the prediction move) back this up. For example, the sky and the
  mountain in a photo taken from a moving train are what mark it as Alex.

## Holdout 1 predictions
| image | prediction | P(Kelly) |
|---|---|---|
| 01 | Kelly | 0.98 |
| 02 | Kelly | 0.86 |
| 03 | Kelly | 0.54 |
| 04 | Kelly | 0.89 |
| 05 | Kelly | 0.53 |
| 06 | Kelly | 0.92 |
| 07 | Alex | 0.16 |
| 08 | Kelly | 1.00 |
| 09 | Alex | 0.16 |
| 10 | Kelly | 0.86 |
| 11 | Alex | 0.07 |
| 12 | Alex | 0.00 |
| 13 | Kelly | 0.71 |
| 14 | Kelly | 0.82 |
| 15 | Kelly | 0.99 |
| 16 | Alex | 0.00 |
| 17 | Kelly | 0.97 |
| 18 | Alex | 0.10 |
| 19 | Alex | 0.09 |
| 20 | Alex | 0.36 |

*(Source: `outputs/vitl16_224/holdout1_predictions.csv`. If the team overrides any of the coin flips by eye, note it here.)*
