# Project 4: Did Alex or Kelly take this photo?

Team Tuscaloosa, DATA 4401, December 2026

## Summary

We built a classifier that looks at the pixels of a photo and estimates the probability that Kelly took it. It uses a pretrained vision model, DINOv3, to describe each photo as a list of numbers, and a logistic regression to separate Alex's photos from Kelly's. In cross-validation on the 485 labeled photos it is right 89.0% of the time, with an AUC of 0.960. Always guessing Alex would be right 52.8% of the time.

It did much worse on new photos. On Holdout Set 1 it got 12 of 20 right (60%), and it was wrong on some photos where it was very confident. Section 6 goes through this result and Section 7 covers what we think went wrong.

The model mostly goes by what is in the photo. Buildings and vehicles point to Alex. Close-ups, people and indoor scenes point to Kelly. For Holdout Set 2 we predict that Alex took 32 of the 46 photos and Kelly took 14.

The hardest part was that Alex's and Kelly's files had been saved differently, and some of those differences are visible in the pixels. Section 3 explains what we did about it. It lowered our cross-validated accuracy, but we think the lower number is a fairer measure.

## 1. The data

We had 256 photos from Alex and 229 from Kelly. Holdout Set 1 has 20 unlabeled photos. Holdout Set 2 has 46, although the assignment says 24. All of the files are PNGs with no EXIF data. We did not use any outside photos.

![](figures/examples.png)

*Figure 1. Training photos from Alex (top) and Kelly (bottom), cropped to squares for display.*

## 2. The model

DINOv3 is a vision transformer that Meta trained on 1.7 billion images without labels. We used the ViT-L/16 version, which has about 300 million parameters. We did not change any of its weights. With only 485 labeled photos, we expected that fine-tuning a network that large would overfit.

Each photo goes through these steps:

1. The file is decoded to RGB pixel values and rebuilt as a new image, so no metadata is carried along.
2. The colors are reduced to a 64-color palette with dithering.
3. We take three square crops along the long side of the photo. Each one is resized to 160 pixels and then to 224 pixels, the model's input size. We also use the mirror image of each crop, which gives six views.
4. DINOv3 turns each view into an embedding. We use the CLS token, which summarizes the whole image, joined with the average of the patch tokens, which describe small tiles of the image. That makes 2,048 numbers per view. We average them over the six views.
5. The embedding is normalized and standardized, and a logistic regression turns it into P(Kelly). We predict Kelly if P(Kelly) is above 0.5 and Alex otherwise.

### How we chose it

We compared three kinds of embedding and two classifiers, a logistic regression and an SVM with an RBF kernel. Table 1 shows the results with all of the preprocessing from Section 3.

| Embedding | Classifier | Accuracy | AUC | Log-loss |
|---|---|---|---|---|
| CLS + patch average (chosen) | Logistic regression | 89.0% | 0.960 | 0.258 |
| CLS + patch average | SVM | 88.7% | 0.961 | 0.270 |
| CLS | SVM | 89.1% | 0.958 | 0.272 |
| Patch average | SVM | 88.2% | 0.959 | 0.279 |
| Patch average | Logistic regression | 87.3% | 0.954 | 0.279 |
| CLS | Logistic regression | 88.2% | 0.953 | 0.281 |

*Table 1. Cross-validated results for DINOv3 ViT-L/16.*

The six options are within 2 points of each other, which is less than the variation between folds. We chose the one with the lowest log-loss because we wanted good probabilities as well as good labels. The CLS embedding with an SVM was 0.1 points more accurate, but that difference is too small to mean anything.

We also tried the smaller ViT-B/16 model. Its best accuracy was 89.3%, compared with 90.9% for ViT-L. We ran that comparison before the last preprocessing change, so those numbers should only be compared with each other.

### How we measured accuracy

We used nested cross-validation. The outer loop is stratified 5-fold cross-validation repeated 3 times. The regularization strength is tuned in a separate 5-fold loop inside each training set, so a test photo is never used to tune the model that predicts it. For the final model we tuned and trained once more on all 485 photos, which gave C = 0.03.

We did pick the best of six options using the same outer scores that we report, which can make the result look slightly better than it is. Since the options scored so similarly, we expect that effect to be small.

## 3. File differences between Alex and Kelly

The rules say to use pixel content only, and not metadata or stand-ins for it such as aspect ratio. We never read any metadata. But we found several differences between the two sets of files that a model could pick up from the pixels.

| Property | Alex | Kelly | What we did |
|---|---|---|---|
| Aspect ratio | Mostly 4:3 and 3:2 | Many 3:4 portraits, including 53 at 225×300 (Alex has none) | Use only square crops |
| Resolution | Short side almost always 300 px | Short side of 225 px for 71 photos and 169 px for 9 | Resize every crop to 160 px, smaller than any photo, before enlarging it to 224 px |
| File format | 178 RGBA files and 78 palette files with dithering | 229 RGB files | Convert every photo to a dithered palette |
| Number of colors | 88 to 256 in the palette files | About 48,000 | Use a 64-color palette, which is fewer than any file has |

*Table 2. Differences between the files and how we removed them.*

Resolution matters because a small photo has to be enlarged more to fit the model, which makes it blurrier. Without the 160-pixel step, the model could have used blur to tell the sizes apart.

### Did the model use these differences?

To find out, we made copies of the training photos with one file property changed and the picture left the same. Then we checked how much the predictions moved.

Before the palette step, saving Kelly's photos with a 256-color palette moved them 9.4 percentage points toward Alex on average, and 17 of them switched from Kelly to Alex. So the model had learned that dithered photos tend to be Alex's. Table 3 shows the same kind of test on the final model.

| Change to the photos | Average shift in P(Kelly), Alex's photos | Average shift in P(Kelly), Kelly's photos | Photos that switched label |
|---|---|---|---|
| 256-color palette | +0.002 | +0.006 | 7 |
| 88-color palette | 0.000 | +0.004 | 2 |
| Shrunk to 225 px | 0.000 | 0.000 | 2 |
| Shrunk to 169 px | +0.002 | +0.001 | 6 |
| Saved as JPEG, quality 70 | +0.011 | +0.008 | 10 |

*Table 3. Effect of file changes on the final model, out of 485 photos.*

The average shifts are now about 1 point or less. The photos that still switched label were already close to 0.5.

### What it cost

| Preprocessing | Best accuracy | AUC |
|---|---|---|
| Crops and resizing only | 92.2% | 0.977 |
| 256-color palette added | 90.9% | 0.970 |
| 64-color palette (final) | 89.0% | 0.960 |

*Table 4. Best cross-validated result at each stage. The first row is for the CLS embedding and the other two are for CLS + patch average, all with logistic regression.*

We think part of the drop is the model losing the file differences it had been using. Part of it could also be real information lost when the colors are reduced, and we can't separate the two. We kept the 64-color version because following the pixels-only rule mattered more to us than 3 points of accuracy.

The palette steps also changed some holdout predictions. Compared with the first version of the model, 4 of the 20 photos in Holdout Set 1 and 9 of the 46 in Holdout Set 2 switched from Kelly to Alex.

## 4. Results

The final model has a cross-validated accuracy of 89.0%, with a standard deviation of 3.0 points between folds. The AUC is 0.960 and the log-loss is 0.258.

| | Predicted Alex | Predicted Kelly |
|---|---|---|
| Taken by Alex | 227 | 29 |
| Taken by Kelly | 28 | 201 |

*Table 5. Predictions for the training photos, each made by models that did not train on that photo. We averaged each photo's prediction over the 3 repeats, so the accuracy here (88.2%) is slightly different from 89.0%.*

The errors are balanced. The model misses 11% of Alex's photos and 12% of Kelly's.

In cross-validation, the model's confidence was a good guide to whether it was right. When it was at least 90% confident, it was right 98% of the time. When it was under 70% confident, it did no better than a coin flip. This did not hold up on Holdout Set 1 (Section 6).

![](figures/confidence.png)

*Figure 2. Accuracy by model confidence, using the same predictions as Table 5.*

### Photos it got wrong

![](figures/mistakes.png)

*Figure 3. Four photos the model got wrong with high confidence.*

Many of the mistakes fit the pattern in the next section. Of the Alex photos the model got right, 64% have a building in them. Of the ones it missed, 10% do. Kelly's photos are the reverse: a building appears in 4% of the ones it got right and 43% of the ones it missed. When one of you takes the other's kind of photo, the model often gets it wrong.

## 5. What the model uses

### Hand-labeled features

We labeled all 485 training photos by hand for 20 yes or no features, 10 about content and 10 about composition. Then we compared each feature with the model's P(Kelly) from cross-validation.

![](figures/features.png)

*Figure 4. Correlation between each feature and P(Kelly).*

| Feature | Alex's photos | Kelly's photos | Average P(Kelly) with it | Average P(Kelly) without it |
|---|---|---|---|---|
| Building | 58% | 9% | 0.11 | 0.67 |
| Vehicle | 20% | 3% | 0.11 | 0.53 |
| Background in focus | 88% | 61% | 0.39 | 0.73 |
| Close-up | 5% | 27% | 0.84 | 0.41 |
| People | 18% | 42% | 0.67 | 0.40 |
| Indoors | 11% | 30% | 0.72 | 0.42 |

*Table 6. The six features most related to the model's predictions.*

Buildings have the strongest relationship. Vehicles and a background in focus also go with Alex. Close-ups, people and indoor photos go with Kelly. These six, along with centered subjects, nature and food, are the nine features that are still statistically significant after adjusting for testing 20 of them (p < 0.0025). The last three are much weaker, with correlations around 0.15.

Together, the 20 features explain 54% of the variance in the model's log-odds of Kelly (R² from a linear regression fit to all the photos). The rest could be things we did not label, or combinations of features that a linear regression misses.

These are correlations. They show that the model gives Alex higher odds on photos with buildings, but not that the building itself is the reason.

### Can the features predict the photographer?

Using only the 20 features, our models were right 73 to 75% of the time. A random forest did best, at 74.6%. That is well above the 52.8% from always guessing Alex, but well below DINOv3.

Adding the features to the DINOv3 embeddings did not help. Accuracy was 87.3% with them and 88.7% without them. (This used a different set of cross-validation splits than Section 4, so the 88.7% does not exactly match the 89.0%.) The embeddings probably already contain most of what we labeled.

### Heatmaps

We also covered one square of a photo at a time and measured how much the prediction changed. In Figure 5, blue areas push the prediction toward Alex and red areas push it toward Kelly.

![](figures/heatmaps.png)

*Figure 5. Two photos and their heatmaps. The color scale is set separately for each photo.*

In Alex's photo from a moving train, the sky and the mountain push the prediction toward Alex. In Kelly's waterfall photo, the mist and part of the tree line push it toward Kelly. Not every heatmap was this easy to read. For some photos the model was very confident, but no single area had much effect. The heatmaps also come from the final model, which was trained on these same photos, so they show what it learned and not how it handles new photos.

## 6. Holdout predictions

We used the model's prediction for every photo in both sets and did not change any by hand.

### Holdout Set 1

| Image | Guess | P(Kelly) | Correct | Image | Guess | P(Kelly) | Correct |
|---|---|---|---|---|---|---|---|
| 01 | Kelly | 0.99 | Yes | 11 | Alex | 0.03 | No |
| 02 | Kelly | 0.84 | No | 12 | Alex | 0.01 | Yes |
| 03 | Alex | 0.21 | Yes | 13 | Alex | 0.31 | No |
| 04 | Kelly | 0.64 | No | 14 | Kelly | 0.88 | Yes |
| 05 | Alex | 0.42 | Yes | 15 | Kelly | 0.99 | Yes |
| 06 | Alex | 0.39 | Yes | 16 | Alex | 0.02 | No |
| 07 | Alex | 0.36 | No | 17 | Kelly | 0.96 | No |
| 08 | Kelly | 1.00 | Yes | 18 | Alex | 0.07 | Yes |
| 09 | Alex | 0.09 | No | 19 | Alex | 0.43 | Yes |
| 10 | Kelly | 0.97 | Yes | 20 | Alex | 0.36 | Yes |

*Table 7. Our submitted guesses for Holdout Set 1 and whether they were correct.*

We got 12 of 20 right, or 60%. The set was split evenly, with 10 photos from each of you. We got 7 of Alex's and 5 of Kelly's. We guessed Alex too often: 5 of our 8 misses were Kelly's photos that we called Alex's (07, 09, 11, 13 and 16). The other three were Alex's photos that we called Kelly's (02, 04 and 17).

With only 20 photos there is a lot of uncertainty. A 95% confidence interval for our accuracy on photos like these runs from 39% to 78%, so we can't rule out that the model was only guessing. But it is hard to blame bad luck for the gap from cross-validation. If the model were really right 89% of the time, the chance of getting 12 or fewer out of 20 would be about 1 in 1,000.

| Model confidence | Cross-validation | Holdout Set 1 |
|---|---|---|
| 50–70% | 33 of 68 (49%) | 4 of 7 |
| 70–90% | 90 of 105 (86%) | 2 of 3 |
| 90–100% | 305 of 312 (98%) | 6 of 10 |
| All photos | 428 of 485 (88%) | 12 of 20 (60%) |

*Table 8. Accuracy by model confidence in cross-validation and on Holdout Set 1.*

The confident mistakes surprised us the most. The model was over 90% confident on images 09, 11, 16 and 17 and got all four wrong. In cross-validation it was wrong only 2% of the time at that level.

We also checked whether the palette steps in Section 3 caused the low score. They changed four guesses in this set from Kelly to Alex (03, 05, 06 and 13). Three of those changes made the guess right and one made it wrong, so the version without the palette steps would have scored 10 of 20.

### Would a different threshold have helped?

Since we called too many of Kelly's photos Alex's, we checked whether we should have guessed Kelly at a lower P(Kelly) than 0.5. Table 9 shows what each threshold would have scored on Holdout Set 1.

| Guess Kelly above | Correct on Holdout Set 1 |
|---|---|
| 0.20 | 9 of 20 |
| 0.30 | 10 of 20 |
| 0.40 | 10 of 20 |
| 0.50 (what we used) | 12 of 20 |
| 0.70 | 13 of 20 |
| 0.86 | 14 of 20 |

*Table 9. Holdout Set 1 score at different thresholds.*

A lower threshold would have made the score worse. Three of the five Kelly photos we missed had a P(Kelly) under 0.10, so a small change would not reach them. The three photos just below 0.5 (19, 05 and 06) were all Alex's, so they would have become mistakes first.

A higher threshold would have scored up to 14, but that depends on only two photos (02 and 04). When we chose the threshold using 19 of the photos and tested it on the one left out, for each photo in turn, the score was still 12 of 20. We did this check after making our Holdout Set 2 guesses, and it gave us no good reason to change them.

The larger problem is how the model ranked the photos. The AUC on Holdout Set 1 is 0.60, compared with 0.960 in cross-validation, and no threshold can fix a poor ranking. The log-loss is 1.05, which is worse than the 0.69 we would get by giving every photo a probability of 0.5. That is because of the confident mistakes.

### Holdout Set 2

![](figures/holdout2.png)

*Figure 6. Our guesses for all 46 photos in Holdout Set 2, sorted by P(Kelly). Each label has the image number, our guess and P(Kelly).*

We predict 32 photos by Alex and 14 by Kelly. Twelve of them are under 70% confidence. The closest calls are images 30 (0.46), 19 (0.45) and 43 (0.44).

We made these guesses before we knew our Holdout Set 1 score, using the same model. After that score, we expect to do well below 89% here too, and we would not put much trust in the confidence values. Almost all of these photos are also 16:9, which is rare in the training set, so they may have been taken with a different camera or at a different time.

<mark>[TO FILL IN: what the class submitted as its ensemble, how our predictions were used in it, and the scores for our model and the class.]</mark>

## 7. Limitations and what we would do differently

The biggest problem is the gap between 89.0% in cross-validation and 60% on Holdout Set 1. We have not tested the cause, but we have two possible explanations.

The first is our cross-validation splits, which were random. Several training photos seem to come from the same trip or even the same street. If one is in the training folds and another is in the test fold, the test photo is easier than a new one would be. That would make 89.0% too high, and it would also make the model look more reliable at high confidence than it is. Next time we would put photos from the same trip in the same fold.

The second is that the holdout photos may be different from the training photos, in what they show or in how they were taken or saved. A model trained on one set of trips may not carry over to others.

Both explanations fit with what we saw in Section 5. The model seems to have mostly learned what each of you takes pictures of, and less about how you take them. It would probably do worse whenever Alex takes more close-ups or Kelly takes more photos of buildings.

We would also compare the two sets of files before training anything. We trained our first models before we knew about the palette files, and their 92.2% looked better than it should have.

Finally, we only used the output of DINOv3's last layer. Earlier layers may say more about color, exposure and texture, which could help with photos where the subject does not give the photographer away.

## 8. Conclusion

Our model could tell Alex's photos from Kelly's 89% of the time in cross-validation, but only 60% of the time on Holdout Set 1. We think the 60% is closer to how it would do on new photos, although 20 photos is a small test. The model learned real patterns in the training photos, and buildings were the clearest sign of an Alex photo, but those patterns did not carry over well.

We took two lessons from this. The way a file was saved can affect a model even if it never reads the metadata. And a high cross-validation score does not mean a model will do well on new photos, so next time we would split the photos by trip and see if the score holds up.

## Reproducing this

The code is in our project repository and the README has the full instructions. `extract_features.py` computes the embeddings, `train.py` runs the cross-validation and makes the holdout predictions, `audit_leakage.py` runs the tests in Section 3, and `phase2.py` and `heatmaps.py` produce the results in Section 5. The final results are in `outputs/vitl16_224_pal64/`.
