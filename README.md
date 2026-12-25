# Biometric Fidelity Visual Restoration

## Research question

Can a learned ocular representation preserve physiologically meaningful eye movements while remaining invariant to variations in camera quality, lighting, resolution, and environmental conditions, such that measurement fidelity is consistent across users regardless of their acquisition hardware?

We use **LaPa** still images to test whether a model can match two copies of the same photograph under different simulated camera conditions. **300-VW** video clips provide a harder test. The model must distinguish one frame from seven others in the same clip, where the face and background can look nearly identical. Both datasets provide facial annotations for locating the eye region.

## What the experiment tests

Two webcam frames can differ even when the eyes stay still. A change in exposure can darken the iris, and compression can blur the edge of an eyelid. An eye tracker that responds to these changes may report movement where none occurred. Suppressing small changes indiscriminately can also hide genuine movement.

Biometric Fidelity Visual Restoration (BFVR) studies how to distinguish these two sources of variation. An **encoder** converts the image around both eyes into a grid of numbers that describes local visual features. This grid is the **ocular representation**. We want it to stay consistent when only the recording conditions change and to change predictably when the eyes move.

We test whether giving the encoder a separate output for camera conditions helps it keep those conditions out of the ocular representation. We compare two models on the same images.

| Model | What it learns |
|---|---|
| Single-branch Siamese encoder (control) | One feature grid that should agree across differently degraded copies of the same frame. |
| Two-branch encoder | An ocular grid trained for the same agreement and an environmental grid trained to identify the camera effect. |

If the separation works, a classifier should have more difficulty identifying the camera effect from the two-branch model’s ocular grid than from the control. The ocular grid should still distinguish different frames and detect small movements. We test these requirements separately using simulated camera effects and known shifts of eye-region patches. The shifts let us measure sensitivity without assuming the datasets contain accurate gaze labels.

## How the encoders learn

Dataset annotations define a 64 × 64 face crop. From each crop we take a normalized 28 × 48 grayscale strip covering both eyes. Each training example contains the original view and four copies with different simulated camera effects. We sample four of seven effects without replacement. These include Gaussian noise, sensor noise, dim exposure, side shadow, horizontal blur, resolution loss and a webcam simulation combining low light, blur, sensor noise and JPEG compression.

“Siamese” means the same encoder processes every view with the same weights. Both models start with identical ocular weights and see the same training views. Each grid has 7 rows and 12 columns, with 16 features per location. In the two-branch model, the first two convolutional layers feed both outputs.

- **Ocular objective for both models.** The loss averages squared differences at corresponding channels and grid positions across all ten view pairs. Variance and covariance penalties discourage identical outputs across frames and redundant channels.
- **Environmental branch.** A classifier predicts which of the seven effects was applied or whether the view was unchanged.
- **Separation penalty.** For each of 320 statistics per branch, the model subtracts the frame’s five-view mean and divides by the statistic’s batch standard deviation. It penalizes squared cross-covariance between branches when both respond to the same change in camera conditions.

The two-branch loss adds 0.02 times classification cross-entropy and 0.5 times the separation penalty to the ocular loss. Neither model trains on landmark coordinates or synthetic eye movements.

We trained both models separately on LaPa still images and 300-VW video frames. Training uses 18,086 LaPa faces for four epochs and 95,192 video frames for one epoch. Evaluation covers 1,122 LaPa faces in 1,090 source groups and 121,278 frames from 64 held-out 300-VW clips. Results weight each source group or clip equally. Paired 95% intervals use 2,000 group bootstrap samples.

## Can a classifier identify the camera effect from eye features?

We held the encoder weights fixed and trained a new classifier on each output using only training observations. Each classifier predicts eight effects at three severity levels. The eighth effect is JPEG compression alone. The seven-way test excludes standalone JPEG from the queries and possible answers. Severity accuracy combines probabilities across all eight effects.

| Classification task | Chance | Siamese control | Ocular branch | Environmental branch |
|---|---:|---:|---:|---:|
| LaPa camera effect | 14.29% | 45.57% | 50.84% | 77.09% |
| 300-VW camera effect | 14.29% | 42.52% | 45.99% | 68.04% |
| LaPa severity | 33.33% | 49.91% | 50.63% | 68.31% |
| 300-VW severity | 33.33% | 44.96% | 46.77% | 60.52% |

The environmental branch gave the highest classification accuracy. The ocular branch also exposed more camera information than the control. The 95% intervals for the increase in seven-way accuracy were 4.22 to 6.34 percentage points on LaPa and 2.58 to 4.34 points on 300-VW.

## Can the encoder recognize the same frame under different conditions?

An encoder could ignore camera effects by returning the same grid for every frame. To rule this out, we give each degraded image eight candidate matches from the same LaPa image batch or video clip. The correct frame must have the smallest mean squared feature distance. Ties fail.

The **two noisy views** test applies different effects to the query and its match. The **all seven effects** test uses the unmodified original as the match, holds the seven alternatives fixed and counts a frame as correct only if it passes every effect.

| Test | Siamese control | Ocular branch | Environmental branch |
|---|---:|---:|---:|
| LaPa, two noisy views | 99.63% | 99.72% | 99.08% |
| 300-VW, two noisy views | 89.27% | 89.15% | 73.25% |
| 300-VW, all seven effects | 97.25% | 97.30% | — |
| Same test, 10th percentile across clips | 90.33% | 91.18% | — |
| 300-VW, combined webcam effect | 97.88% | 97.94% | — |

The environmental branch matched 73.25% of video frames across noisy views against 12.50% chance. It retained substantial information about the source frame. The ocular branch gained 0.05 percentage points on the all-effects test (95% interval −0.005 to +0.107). The combined webcam effect was the hardest condition for both ocular encoders.

## Can the encoder distinguish movement from noise?

An encoder can match frames using eyebrows or skin texture while missing small eye movements. To test local sensitivity, we use the annotated eye outlines to locate one patch per eye. We shift both patches horizontally by 0.5, 1, 2 or 4 pixels on the 64 px crop while keeping the surrounding face fixed. For each displacement, the unmodified frame supplies reference changes for left and right movement at that exact distance.

The model compares the noisy feature change with the left, right and zero-motion references. A hit requires the correct direction to beat both alternatives. A false alarm occurs when either direction beats zero on two independently degraded copies of a stationary frame. The score averages the hit rate and the percentage of stationary trials correctly classified as stationary. Always predicting stationary scores 50%.

| Degradation | Intensity multiplier | Horizontal blur width | Noise SD on a 0–255 scale |
|---|---:|---:|---:|
| Mild | 0.80 | 1 px | 2 |
| Moderate | 0.45 | 3 px | 5 |
| Severe | 0.18 | 5 px | 9 |

| 300-VW, 1 px shift | Encoder | Hit rate | False alarms | Score |
|---|---|---:|---:|---:|
| Moderate | Siamese control | 90.79% | 10.76% | 90.01% |
| Moderate | Ocular branch | 90.33% | 10.75% | 89.79% |
| Severe | Siamese control | 57.27% | 61.22% | 48.02% |
| Severe | Ocular branch | 56.60% | 60.88% | 47.86% |

Under severe video degradation, the ocular branch reduced false alarms by 0.34 points but reduced the hit rate by 0.68 points. The score fell by 0.17 points (95% interval 0.06 to 0.28). On LaPa the 1 px score changed from 91.84% to 91.83% under moderate degradation and from 50.35% to 50.50% under severe degradation.

## Interpretation

The extra branch learned to identify camera effects, but the ocular features also made those effects easier to identify. Classification accuracy rose by 5.27 percentage points on LaPa and 3.48 points on 300-VW. Neither model beat the 50% stationary-only score for 1 px shifts under severe video degradation.

The shifted patches include eyelids and skin, and the test supplies the true displacement magnitude. Establishing gaze accuracy across devices would require recording the same eye movements on different cameras against an independent reference. The intervals reflect one training seed and repeated use of the evaluation splits. Participant identity separation is unverified.
