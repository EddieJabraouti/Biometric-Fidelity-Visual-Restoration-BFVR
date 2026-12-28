# Biometric Fidelity Visual Restoration

## Research question

Can a learned ocular representation preserve physiologically meaningful eye movements while remaining invariant to variations in camera quality, lighting, resolution, and environmental conditions, such that measurement fidelity is consistent across users regardless of their acquisition hardware?

We use LaPa still images to compare differently degraded copies of a photograph. The 300-VW videos make matching harder because seven alternatives come from the same clip. Both datasets provide facial annotations for locating the eye region.

## Current model

Our selected model is a **single-branch Siamese encoder with 8× agreement**. In the code it is `siamese_pull8`.

It takes a 64 × 64 grayscale face and outputs 16 numbers for each of the 7 × 12 grid cells covering the eyes. It has three convolutional layers and 7,368 parameters.

For each training photo, the same encoder processes the original and four degraded copies. The loss has two parts:

- **Agreement, weight 8:** the eye features of all five versions should match.
- **Diversity, unchanged:** features should vary between photos and should not duplicate each other. Without this, the encoder could give every photo the same output.

The baseline below is the same encoder with an agreement weight of 1.

| Dataset | Model | Relative distance ↓ | Frame matching ↑ | 1 px eye shift detection ↑ |
|---|---|---:|---:|---:|
| LaPa | Baseline | 0.080 | 99.8% | **91.1%** |
| LaPa | **Selected** | **0.046** | 99.8% | 87.9% |
| 300-VW | Baseline | 0.170 | 92.5% | **88.9%** |
| 300-VW | **Selected** | **0.125** | 92.8% | 85.2% |

Relative distance is how far degradation moves a frame's features, divided by the distance to other frames. Eye shift detection uses moderate degradation. LaPa results average three training runs and 300-VW results average two, so the baseline differs slightly from the single-run tables below.

**Why we chose it:** it is the best balance we found between ignoring degradation and keeping eye detail.

- It has a lower relative distance than every JEPA version we tested. Those models predict clean features from degraded or covered eyes.
- One model scored slightly lower on LaPa (0.042): the agreement-weight-1 baseline without the covariance penalty. We rejected it because it lost more eye detail. Its 1 px shift detection was 84.3% on LaPa, and its frame matching on 300-VW was 88.3% (one training run).

**What it does not solve:**

- It detects small eye shifts less often than the baseline, by 3 to 4 percentage points.
- On LaPa, webcam degradation, dim light and shadow each change the features more than a 4 px eye shift does.
- The weight of 8 was the highest we tried, in a sweep with one training run. A better value may exist.
- All degradations and eye shifts are simulated. We have not tested it across real cameras.

To train it on LaPa:

```
python -m src.upscale.predict_clean train --dataset lapa --arms siamese_pull8 --seeds 0 1 2
```

### Covariance ablation at weight 8

We also compared the selected weight-8 encoder with a covariance-free version using three matched LaPa seeds and all 1,122 eligible test faces. Removing only the covariance penalty reduced mean drift from 0.0678 to 0.0600, relative distance from 0.0462 to 0.0372, and camera-effect accuracy from 38.2% to 36.0%. Drift fell for all 21 simulated effect pairs. However, the 1 px movement score under moderate degradation fell from 87.9% to 83.8%, and the geometry diagnostic showed that selectivity for genuine eye shifts over degradation did not improve. The covariance term therefore still trades invariance for movement sensitivity at the selected agreement strength. No 300-VW run was made for this follow-up. See [the covariance ablation](docs/COVARIANCE_ABLATION.md) for all effect pairs, geometry results and reproduction commands.

### Ocular-latent teacher distillation

We tested whether a frozen teacher can supply a clean ocular target. The teacher is `siamese_pull8_cov0`, applied to the clean full face; its eye-cell latent (7 × 12 × 16) is the target. A JEPA student uses the same `EyeEncoder` plus a small predictor, sees a degraded full face, and learns to reproduce that clean latent. On one LaPa seed, student teacher-target error rose from 0.0262 clean to 0.0793 under dim and 0.1006 under webcam stress, and student drift (0.0578) matched the teacher's (0.0600). However, the student's eye-shift selectivity was only 0.304: degradation changed its latent far more than a 1 px eye movement. Distilling the best-invariant encoder therefore reproduces its movement-insensitivity tradeoff. See [ocular latent distillation](docs/OCULAR_LATENT_TEACHER.md) for the objective, metrics and limitations.

## Does full-face context stabilize the representation of the eyes?

The immediate objective is a consistent latent representation of the same frame across camera conditions. Shadows and exposure changes extend beyond the eyes. A model that sees the rest of the face may use those patterns to distinguish a lighting change from a change in ocular appearance.

An encoder converts a grayscale image into a grid of local features. This grid is the latent representation. Each cell contains 16 values. We test two architectures under three training conditions. The input determines what the encoder sees. The objective determines which cells must agree across different versions of the same frame.

| Training condition | Input | Grid used for consistency and diversity losses |
|---|---|---|
| Eye-only control | 28 × 48 strip containing both eyes | All 7 × 12 cells |
| Full-face objective | 64 × 64 face | All 16 × 16 cells |
| Eye-focused objective | 64 × 64 face | The 7 × 12 cells centered over the eye strip |

The face input retains the original eye resolution. The encoder samples one grid location every four pixels. The eye strip spans face rows 10–37 and columns 8–55. Its corresponding full-face grid cells are centered at rows 12–36 and columns 8–52 in four-pixel steps. Convolutions and normalization still allow surrounding pixels to influence these cells. The full-face grid starts two pixels lower within the eye strip than the eye-only grid.

### What Siamese means here

“Siamese” refers to the shared weights in the architecture described by [Bromley et al. (1993)](https://proceedings.neurips.cc/paper_files/paper/1993/hash/288cc0ff022877bd3df94bc9360b9c5d-Abstract.html). We apply the same encoder to the original frame and four degraded copies. A dim copy and a blurred copy show the same eyes at the same instant, so we want their features to agree at each corresponding grid cell.

The classic [contrastive loss of Hadsell, Chopra and LeCun (2006), Section 2.1](https://www.cs.toronto.edu/~hinton/csc2535/readings/hadsell-chopra-lecun-06-1.pdf#page=2) pulls matching pairs together and pushes nonmatching pairs apart until they reach a minimum distance.

Our loss follows the **[VICReg](https://arxiv.org/abs/2105.04906)** approach with five views and no negative pairs. We minimize the mean squared difference between corresponding features across all ten pairs of views. The original carries the same weight as each degraded copy.

An encoder could achieve perfect agreement by returning the same grid for every frame. To discourage this, we average the five grids for each frame and penalize low variation across frames. A separate covariance penalty discourages feature channels from carrying redundant information.

### What each model predicts

**Single-branch Siamese encoder.** The encoder produces one feature grid and trains with the consistency and diversity losses above.

**Two-branch Siamese encoder.** Two shared convolutional layers feed an ocular grid and an environmental grid. During training, a classifier attached to the environmental grid predicts one of eight labels, either unchanged or one of the seven effects below. It does not predict severity. The saved encoder produces feature grids. The classifier is discarded after training.

The two-branch objective adds 0.02 times the classification loss and 0.5 times a separation penalty. For each branch, we subtract each frame’s five-view mean from 320 spatial and channel statistics. The penalty measures squared cross-covariance between the standardized changes in both branches. The eye-focused variant uses the eye cells for the ocular statistics and the entire grid for the environmental statistics.

### Data and evaluation

For each frame we sample four effects without replacement from Gaussian noise, sensor noise, dim exposure, side shadow, horizontal blur, resolution loss and a webcam simulation combining blur, dim exposure, sensor noise and JPEG compression. All variants share the initial ocular weights, batches, simulated views, optimizer schedule and training duration. No model trains on landmark targets or synthetic eye movements.

| Dataset | Training | Evaluation | Equal weighting |
|---|---:|---:|---|
| LaPa | 18,086 faces, four epochs | 1,122 faces | 1,090 source groups |
| 300-VW | 95,192 frames from 50 clips, one epoch | 121,278 frames | 64 clips |

### Primary test of latent consistency

We apply all seven simulated effects separately to every evaluation frame. For each of the 21 possible pairs, we compute the mean squared difference between corresponding feature values. We call this **drift**. A lower value means that changing the camera condition moved the representation less. There is no classifier or movement label in this test.

The primary comparison uses the same number of eye cells for all models. We also measure the entire grid for full-face inputs. A whole-grid result can reflect the cheeks, nose and background as well as the eyes.

An encoder that returns a constant grid would have zero drift. To check that different frames remain distinguishable, we use a second test with two different simulated effects per frame. We divide mean same-frame distance by mean distance to seven other frames from the same clip or image batch. This relative distance also controls for uniform changes in feature scale. Lower is better.

| LaPa encoder | Input | Training objective | Mean drift | Hardest pair | Relative distance |
|---|---|---|---:|---:|---:|
| Single branch | Eye strip | Eyes | 0.1513 | 0.3160 | 0.0887 |
| Single branch | Full face | Full face | 0.1446 | 0.2926 | 0.0829 |
| Single branch | Full face | Eyes | 0.1393 | 0.2845 | 0.0799 |
| Two branches | Eye strip | Eyes | 0.1528 | 0.3204 | 0.0898 |
| Two branches | Full face | Full face | 0.1439 | 0.2931 | 0.0840 |
| Two branches | Full face | Eyes | 0.1385 | 0.2895 | 0.0814 |

On LaPa, side shadow versus combined webcam degradation produced the largest mean drift in every model. With the face input held fixed, restricting the objective to the eyes reduced average eye-cell drift by 3.6% for the single-branch model and 3.8% for the two-branch model.

## Secondary diagnostics

**Frame matching.** A degraded frame must match a differently degraded version of itself more closely than seven other frames. We use mean squared feature distance. Ties fail. Chance is 12.5%.

**Local movement.** We shift two tapered patches around the eyes horizontally by 0.5, 1, 2 or 4 pixels while keeping the surrounding face fixed. The frozen encoder converts each frame to a feature grid. We subtract the first grid from the second and compare that change with three references from the unperturbed source frame. The references are a left shift and a right shift at the known displacement, and zero change. A fixed rule selects the reference with the smallest mean squared distance. No movement classifier is trained.

A hit requires the correct direction to beat both alternatives. A false alarm occurs when a movement reference wins on independently degraded copies of a stationary frame. The score averages the hit rate and the stationary rejection rate. A score below 50% means the rule makes more false alarms per stationary trial than correct direction calls per movement trial. It does not establish how much motion information a trained classifier could recover from the same grids.

| Degradation | Intensity multiplier | Horizontal blur width | Noise standard deviation on a 0–255 scale |
|---|---:|---:|---:|
| Mild | 0.80 | 1 px | 2 |
| Moderate | 0.45 | 3 px | 5 |
| Severe | 0.18 | 5 px | 9 |

**Camera information.** We freeze the encoders and train new classifiers on training images only. They predict eight effects at three severity levels each. Standalone JPEG is the extra effect. The seven-way test excludes standalone JPEG queries and candidates. These evaluation classifiers are separate from the training classifier that distinguishes seven effects and the unchanged image.

| Test | Reference score | Interpretation |
|---|---:|---|
| Identify the camera effect | 14.29% for uniform guessing across seven effects | Lower accuracy on ocular features means less recoverable camera information. Higher accuracy on the environmental branch means it is learning the effect. |
| Identify the severity | 33.33% for uniform guessing across three levels | Accuracy measures whether the classifier detects the strength of the effect. |
| Match the frame | 12.50% for uniform guessing across eight candidates | Higher accuracy means more information about the source frame survives. |
| Detect local movement | 50% for always predicting stationary, 33.33% for uniform guessing among three choices | Higher scores require both correct movement calls and rejection of noise. |

Paired 95% intervals resample source groups or clips 2,000 times. These exploratory comparisons use one training seed and previously evaluated splits. Identity separation is unverified. The patches include skin and eyelids, and the movement test supplies the true displacement magnitude. These measurements cannot establish gaze accuracy or equal performance across real cameras.

### LaPa diagnostics

Each row uses only the 7 × 12 eye cells at evaluation. Camera accuracy measures how often a new classifier identifies the simulated effect from these cells (14.29% chance). The movement scores use 1 px shifts.

| Encoder | Input | Training objective | Camera accuracy | Moderate score | Severe score |
|---|---|---|---:|---:|---:|
| Single branch | Eye strip | Eyes | 45.57% | 91.84% | 50.35% |
| Single branch | Full face | Full face | 43.46% | 91.33% | 49.04% |
| Single branch | Full face | Eyes | 44.50% | 90.67% | 50.37% |
| Two branches | Eye strip | Eyes | 50.84% | 91.83% | 50.50% |
| Two branches | Full face | Full face | 46.86% | 91.54% | 51.02% |
| Two branches | Full face | Eyes | 47.85% | 91.17% | 50.08% |

All four full-face variants matched 100% of frames using the entire grid and 99.82% using the eye cells. The classifier identified the camera effect from the environmental branch on 82.52% of trials with the full-face objective and 84.71% with the eye-focused objective. The eye-only control reached 77.09%.
