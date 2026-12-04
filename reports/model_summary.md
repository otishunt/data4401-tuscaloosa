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
| file format | 178 RGBA + **78 palette** (≤256 colours, dithered) | 229 RGB (~48k colours) | **Every** photo is reduced to a dithered 256-colour palette, so the dithering pattern is the same for both authors. (All RGBA files are fully opaque, so dropping alpha loses nothing.) |

**Leakage audit** (`src/audit_leakage.py`): alter only the file artifact, keep the content identical, and see whether the
cross-validated P(Kelly) moves. A content-only model shouldn't react.

| altered copy | before the palette fix | after (final model) |
|---|---|---|
| converted to 256-colour palette | Kelly photos moved **0.094 toward Alex**, 17 predictions flipped | **0.000 change, 0 flips** |
| shrunk to 225 px short side | mean change 0.005, 0 flips | mean change 0.011, 1 flip |
| shrunk to 169 px short side | mean change 0.012, 3 flips | mean change 0.020, 11 flips (all near 0.5; accuracy unchanged) |
| re-saved as JPEG q70 | not tested | Alex photos moved 0.048 toward Kelly, 20 flips |

- The palette fix cost about 1–2 points of CV accuracy (92.2% → 90.9%). We think the old number was partly inflated by the artifact.
- The JPEG test changes image quality in general (blocking, softening), which is part of what a camera puts into its pixels.
  The spec allows pixel content, so we left it alone, but it shows the model is somewhat sensitive to image quality.

## How well does it work?
- **Evaluation:** nested cross-validation. Repeated stratified 5-fold (×3), with hyperparameters tuned in an inner
  5-fold loop, so the reported numbers never saw their own test photos.

| model (all with the artifact defenses above) | CV accuracy | AUC |
|---|---|---|
| **DINOv3 ViT-L/16, CLS+patch, logistic (final)** | **90.9% ± 3.1** | **0.970** |
| DINOv3 ViT-B/16, best config (SVM) | 89.3% | 0.959 |
| hand-labeled features only (random forest) | 74.6% ± 3.0 | n/a |

- **Our honest expectation for the holdouts: lower than 91%.**
  - Holdout 2 looks unlike training: almost all 16:9 shots.
  - 8 of the 20 Holdout 1 predictions are below 70% confidence.
- **Least confident Holdout 1 calls:** 19 (P(Kelly)=0.49), 13 (0.46), 03 (0.42), 07 (0.40), 05 (0.39), 20 (0.37).

## Phase 2 so far: what is the model looking at?
- We hand-labeled 20 binary features (10 content, 10 composition) on all 485 training photos.
- Together they explain **R² = 0.53** of the model's log-odds of Kelly, up from 0.47 before the palette fix. The cleaned-up
  model relies more on things we can name.
- **Points to Alex:** buildings and architecture (58% of Alex photos vs 9% of Kelly's, by far the strongest signal) and vehicles.
- **Points to Kelly:** close-ups, people, indoor shots, blurred backgrounds (shallow focus).
- Hand features alone predict the author at ~73–75%. Adding them on top of DINOv3 does **not** improve accuracy
  (90.6% → 89.4%): the embedding already captures what they encode.
- Occlusion heatmaps (hide part of the photo, watch the prediction move) back this up. For example, the sky and the
  mountain in a photo taken from a moving train are what mark it as Alex.

## Holdout 1 predictions
| image | prediction | P(Kelly) |
|---|---|---|
| 01 | Kelly | 0.99 |
| 02 | Kelly | 0.76 |
| 03 | Alex | 0.42 |
| 04 | Kelly | 0.62 |
| 05 | Alex | 0.39 |
| 06 | Alex | 0.32 |
| 07 | Alex | 0.40 |
| 08 | Kelly | 1.00 |
| 09 | Alex | 0.12 |
| 10 | Kelly | 0.97 |
| 11 | Alex | 0.03 |
| 12 | Alex | 0.00 |
| 13 | Alex | 0.46 |
| 14 | Kelly | 0.93 |
| 15 | Kelly | 0.98 |
| 16 | Alex | 0.02 |
| 17 | Kelly | 0.97 |
| 18 | Alex | 0.07 |
| 19 | Alex | 0.49 |
| 20 | Alex | 0.37 |

*(Source: `outputs/vitl16_224_pal/holdout1_predictions.csv`. If the team overrides any of the coin flips by eye, note it here.)*
