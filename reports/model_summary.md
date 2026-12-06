# Project 4: Model Summary (Team Tuscaloosa)

## Approach
- Model: DINOv3 ViT-L/16 (Meta, 2025), a vision transformer pretrained without labels on 1.7 billion images. We did not
  fine-tune it. We used it only to turn each photo into an embedding (the CLS token plus the average of the patch tokens).
    - We kept it frozen because 485 labeled photos are too few to fine-tune a network with 300 million parameters
      without overfitting.
- Classifier: we L2-normalized and standardized the embeddings, then fit a logistic regression. The regularization
  strength C was tuned by cross-validation.
    - We also tried an RBF SVM, CLS-only and patch-only embeddings, and the smaller ViT-B/16 model. They all came within
      1 to 3 points of each other. CLS plus patch with logistic regression had the lowest log-loss, so we kept it.

## Using pixels only
Alex's and Kelly's files differ in ways that come from how the files were saved, not from the photos themselves. A model
can pick up on these differences even without reading any metadata. We removed each difference and then tested that
the model no longer reacted to it.

| file property | Alex | Kelly | what we did |
|---|---|---|---|
| EXIF / PNG metadata | none | none | Never read. Each file is decoded to RGB pixel values and rebuilt as a new image. |
| aspect ratio | mostly 4:3 and 3:2 | many 3:4 portrait (53 at 225×300, none for Alex) | The model only sees square crops: 3 along the long side plus their mirror images, 6 views in total. We average the 6 embeddings. |
| resolution | short side almost always 300 px | 71 at 225 px, 9 at 169 px | Every crop is resized to 160 px (smaller than any photo) before being scaled to the model's 224 px input, so every photo is upscaled the same way. |
| file format / dithering | 178 RGBA + 78 palette files (dithered) | 229 RGB | Every photo is converted to a dithered colour palette, so both authors' photos have the same dithering. |
| colour count | palette files have 88 to 256 colours | about 48,000 colours | The palette has 64 colours, fewer than any file has, so every image ends up with 60 to 64 colours. |

All of the RGBA files are fully opaque, so dropping the alpha channel loses nothing.

Leakage audit (`src/audit_leakage.py`): we made copies of the training photos that change only one file property and
kept the picture content the same. Then we checked how much the cross-validated P(Kelly) changed.

| altered copy | before the fixes | final model: mean change (Alex / Kelly) | photos that switched label |
|---|---|---|---|
| 256-colour palette | Kelly photos moved 0.094 toward Alex, 17 switched | +0.002 / +0.006 | 7 |
| 88-colour palette | not tested | 0.000 / +0.004 | 2 |
| shrunk to 225 px short side | 0.005 average change, 0 switched | 0.000 / 0.000 | 2 |
| shrunk to 169 px short side | 0.012 average change, 3 switched | +0.002 / +0.001 | 6 |
| re-saved as JPEG (quality 70) | +0.048 / +0.013 (with the 256-colour fix only) | +0.011 / +0.008 | 10 |

With the final model, every average change is about 1 percentage point or less, and the changes don't all go the same
way. The photos that switched label were already close to 50%.

These fixes lowered cross-validated accuracy from 92.2% to 89.0%. We believe some of the 92.2% came from file
differences rather than the photos, so we report 89.0%.

## Results
- Evaluation: nested cross-validation. The outer loop is stratified 5-fold CV repeated 3 times. Hyperparameters are
  tuned in an inner 5-fold loop, so no test photo is used to choose settings.

| model | CV accuracy | AUC |
|---|---|---|
| DINOv3 ViT-L/16, CLS + patch, logistic regression, all fixes (final model) | 89.0% ± 3.0 | 0.960 |
| same model without the palette and colour fixes (breaks the pixels-only rule) | 92.2% ± 3.1 | 0.977 |
| hand-labeled features only (random forest) | 74.6% ± 3.0 | n/a |

- We expect accuracy on the holdout sets to be below 89%:
    - Almost all of the Holdout 2 photos are 16:9, which is rare in the training set.
    - For 7 of the 20 Holdout 1 photos, the model is less than 70% confident.
- The closest Holdout 1 calls are 05 (P(Kelly) = 0.42), 19 (0.43), 06 (0.39), 07 (0.36), 20 (0.36), 04 (0.64) and 13 (0.31).

## Phase 2 progress: what the model uses
- We hand-labeled 20 yes/no features (10 about content, 10 about composition) for all 485 training photos.
- Together, the features explain 54% of the variance (R² = 0.54) in the model's log-odds of Kelly. Before the
  file-property fixes, they explained 47%.
- Features that go with Alex: buildings (in 58% of Alex's photos and 9% of Kelly's, the largest difference) and vehicles.
- Features that go with Kelly: close-ups, people, and blurred backgrounds.
- The hand-labeled features alone predict the author correctly 73 to 75% of the time. Adding them to the DINOv3
  embeddings did not improve accuracy (88.7% without them, 87.3% with them), which suggests the embeddings already
  contain the same information.
- Occlusion heatmaps (covering one part of a photo at a time and measuring how the prediction changes) agree with
  this. For example, in a photo taken from a train, the sky and the mountain are the parts that push the prediction
  toward Alex.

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

Source: `outputs/vitl16_224_pal64/holdout1_predictions.csv`. Our team prediction is the same as the model's
prediction for every image. We did not change any of them by hand.
