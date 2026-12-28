# Biometric Fidelity Visual Restoration

## Research question

**How much geometric spatial information is sacrificed in order to ignore noise?**

This is the operational form of the broader question: how does degradation-invariant representation learning affect the preservation of fine-grained spatial information in localized image regions? "Noise" is used in the broad sense of environment-induced measurement degradation: sensor noise, blur, compression, resolution loss, exposure, dimming and shadow, not only additive Gaussian noise. "Ignoring" it means making a representation agree across those acquisition conditions. Geometric spatial information is the arrangement of image structure inside a localized region—local positions, separations, contours and small displacements. The current experiments probe only part of it through sensitivity to controlled local shifts, not through a calibrated geometric measurement.

The repository studies this tradeoff using controlled simulations. The original motivation was visual measurement fidelity: acquisition conditions—camera resolution, noise, lighting, blur, compression—change an image even when the person and the underlying observation do not. A representation intended for measurement would need to suppress those acquisition effects while retaining genuine differences.

Earlier versions of this work described the target as an "ocular representation" and treated the labeled region as the eyes. That framing is not supported by the available data or results. LaPa and 300-VW provide facial landmarks, not gaze, pupil size, oculomotor measurements, or an independent ocular reference. A 64 × 64 grayscale crop and its 7 × 12 feature grid are not a validated ocular measurement. We therefore use the periocular region—the face strip containing the eyes—only as a convenient, annotated localized region of interest within the image. The evidence concerns localized image features and their response to controlled perturbations. It is not evidence about ocular physiology, gaze, or clinical measurement.

### Working hypothesis

**Degradation invariance and preservation of geometric spatial information are at least partly competing objectives.** Training an encoder to make degraded views of the same frame agree should reduce cross-condition drift. But the agreement objective cannot tell whether a difference between views is an acquisition artifact or a genuine geometric difference. It should therefore also attenuate small localized changes, especially when the feature grid is coarse.

More specifically, we test whether:

- increasing agreement pressure lowers cross-degradation drift but also lowers sensitivity to small geometric changes in localized structure;
- the tradeoff depends on the agreement weight, the spatial resolution and stride of the feature grid, and the spatial extent over which agreement is enforced;
- surrounding context helps separate global acquisition changes from localized differences, or mainly adds another route by which localized detail can be smoothed away.

We do not assume that lower drift means higher fidelity. A representation can be very stable across degradations while discarding the very geometric detail it ought to preserve. Here, "invariant" means invariant to the specified simulated acquisition effects. It is not a claim of invariance to real camera variation, nor a reason to erase genuine differences in the image.

## Current model: `siamese_pull8`

Our selected single-branch Siamese encoder is **`siamese_pull8`**. It takes a 64 × 64 grayscale face crop and produces 16 numbers for each cell of a 7 × 12 grid centered on the annotated periocular region (face rows 10–37 and columns 8–55). It has three convolutional layers and 7,368 parameters. The readout has a 4-pixel stride, so spatial structure below that scale is not represented explicitly. The code retains names such as `eye_input` and `eye_cells`; these record which annotated region the grid covers, not a claim that the features measure eye function.

For each training photo, the same encoder processes the original and four degraded copies. The loss has two parts:

- **Agreement, weight 8:** the localized features of all five versions should match. The term is the mean squared difference between corresponding features over all ten pairs of views, multiplied by 8. Any disagreement between views incurs this cost; there is no threshold that separates acquisition variation from genuine spatial change.
- **Diversity, unchanged:** features should vary between photos and should not duplicate each other. A variance floor and an off-diagonal covariance penalty are applied to the five-view mean. They are not multiplied by 8.

The baseline below is the same encoder with an agreement weight of 1.

| Dataset | Model | Relative distance ↓ | Frame matching ↑ | 1 px localized shift detection ↑ |
|---|---|---:|---:|---:|
| LaPa | Baseline | 0.080 | 99.8% | **91.1%** |
| LaPa | **Selected** | **0.046** | 99.8% | 87.9% |
| 300-VW | Baseline | 0.170 | 92.5% | **88.9%** |
| 300-VW | **Selected** | **0.125** | 92.8% | 85.2% |

Relative distance is how far degradation moves a frame's features, divided by the distance to other frames. Localized shift detection comes from the test described below and uses moderate degradation. LaPa results average three training runs and 300-VW results average two, so the baseline differs slightly from the single-run tables further down.

**Why we chose it:** it was the best balance we found between cross-degradation stability and sensitivity to small localized changes.

- It has a lower relative distance than every JEPA version we tested. Those historical models predicted clean features from degraded or covered input.
- One model scored slightly lower on LaPa (0.042): the agreement-weight-1 baseline without the covariance penalty. We rejected it because it lost more localized sensitivity. Its 1 px shift detection was 84.3% on LaPa, and its frame matching on 300-VW was 88.3% (one training run).

**What it does not solve:**

- It detects small localized shifts less often than the baseline, by 3 to 4 percentage points.
- On LaPa, webcam degradation, dim light and shadow each change the features more than a 4 px localized shift does.
- The agreement weight of 8 was the highest we tried, in a sweep with one training run. A better value may exist.
- All degradations and shifts are simulated. We have not tested it across real cameras.
- Its coarse grid and low-resolution input do not establish how much fine spatial information survives. The features are not validated ocular, gaze, or pupil measurements.

To train the selected model on LaPa:

```
python -m src.upscale.predict_clean train --dataset lapa --arms siamese_pull8 --seeds 0 1 2
```

### Covariance ablation at agreement weight 8

We also compared the selected weight-8 encoder with a covariance-free version using three matched LaPa seeds and all 1,122 eligible test faces. Removing only the covariance penalty reduced mean drift from 0.0678 to 0.0600, relative distance from 0.0462 to 0.0372, and camera-effect accuracy from 38.2% to 36.0%. Drift fell for all 21 simulated effect pairs. However, the 1 px localized-shift score under moderate degradation fell from 87.9% to 83.8%, and the geometry diagnostic showed that selectivity for genuine localized shifts over degradation did not improve. The covariance term therefore still trades degradation invariance for localized spatial sensitivity at this agreement strength. No 300-VW run was made for this follow-up. See [the covariance ablation](docs/COVARIANCE_ABLATION.md) for all effect pairs, geometry results and reproduction commands.

### Frozen-latent distillation (exploratory; removed from the selected codebase)

We tested whether a frozen encoder could supply a clean target for degraded input. The teacher was `siamese_pull8_cov0`—agreement weight 8 with covariance off—applied to the clean full face. Its clean localized latent (7 × 12 × 16) was the target. A JEPA student used the same `EyeEncoder` plus a small predictor, saw a degraded full face, and learned to reproduce that clean latent. On one LaPa seed, student teacher-target error rose from 0.0262 clean to 0.0793 under dim and 0.1006 under webcam stress, and student drift (0.0578) matched the teacher's (0.0600). However, the student's localized-shift selectivity was only 0.304: degradation changed its latent far more than a 1 px localized shift. Distilling the best-invariant encoder reproduced its insensitivity to small spatial changes. This shows that matching a stable latent is not the same as preserving spatial information. The branch is no longer in `src`; the research record is in [the latent distillation note](docs/OCULAR_LATENT_TEACHER.md).

## Earlier study: input context and where agreement is enforced

This study predates the reduction of the executable codebase to `siamese_pull8`. Its two-branch and localized-input implementations are no longer in `src`; the results are retained as part of the research record.

The objective is a consistent latent representation of the same frame across acquisition conditions. Shadows and exposure changes extend beyond the annotated region. A model that sees the rest of the face may use that context to distinguish an acquisition change from a localized spatial change. Conversely, context may give the model another route by which to make features agree while suppressing localized detail.

An encoder converts its grayscale input into a grid of local features. Each cell contains 16 values. We compared two architectures under three training conditions. The input determines what the encoder sees. The objective determines which cells must agree across different versions of the same frame.

| Training condition | Input | Grid used for consistency and diversity losses |
|---|---|---|
| Localized-strip control | 28 × 48 strip containing both annotated periocular regions | All 7 × 12 cells |
| Full-grid objective | 64 × 64 face | All 16 × 16 cells |
| Localized objective on full face | 64 × 64 face | The 7 × 12 cells centered over the annotated strip |

The face input retains the same pixel resolution inside the strip as the strip-only input. The annotated strip spans face rows 10–37 and columns 8–55. Its corresponding full-face grid cells are centered at rows 12–36 and columns 8–52 in four-pixel steps. Convolutions and normalization still allow surrounding pixels to influence these cells. The full-face grid starts two pixels lower within the strip than the strip-only grid.

### What Siamese means here

"Siamese" refers to the shared weights in the architecture described by [Bromley et al. (1993)](https://proceedings.neurips.cc/paper_files/paper/1993/hash/288cc0ff022877bd3df94bc9360b9c5d-Abstract.html). We apply the same encoder to the original frame and four degraded copies. A dim copy and a blurred copy show the same underlying frame, so we want their features to agree at each corresponding grid cell. This is an objective, not a guarantee that the only differences between the views are acquisition effects.

The classic [contrastive loss of Hadsell, Chopra and LeCun (2006), Section 2.1](https://www.cs.toronto.edu/~hinton/csc2535/readings/hadsell-chopra-lecun-06-1.pdf#page=2) pulls matching pairs together and pushes nonmatching pairs apart until they reach a minimum distance.

Our loss follows the **[VICReg](https://arxiv.org/abs/2105.04906)** approach with five views and no negative pairs. We minimize the mean squared difference between corresponding features across all ten pairs of views. The original carries the same weight as each degraded copy.

An encoder could achieve perfect agreement by returning the same grid for every frame. To discourage this, we average the five grids for each frame and penalize low variation across frames. A separate covariance penalty discourages feature channels from carrying redundant information. These diversity terms prevent collapse, but they do not tell the encoder which spatial differences matter. Preservation must be measured separately.

### What each model predicts

**Single-branch Siamese encoder.** The encoder produces one feature grid and trains with the consistency and diversity losses above. This is the current model family.

**Two-branch Siamese encoder (historical).** Two shared convolutional layers feed a localized grid and an environmental grid. During training, a classifier attached to the environmental grid predicts one of eight labels, either unchanged or one of the seven effects below. It does not predict severity. The saved encoder produces feature grids. The classifier is discarded after training.

The two-branch objective adds 0.02 times the classification loss and 0.5 times a separation penalty. For each branch, we subtract each frame's five-view mean from 320 spatial and channel statistics. The penalty measures squared cross-covariance between the standardized changes in both branches. The localized variant uses the localized cells for the localized statistics and the entire grid for the environmental statistics.

### Data and evaluation

For each frame we sample four effects without replacement from Gaussian noise, sensor noise, dim exposure, side shadow, horizontal blur, resolution loss and a webcam simulation combining blur, dim exposure, sensor noise and JPEG compression. All variants share the initial encoder weights, batches, simulated views, optimizer schedule and training duration. No model trains on landmark targets or synthetic spatial shifts. Facial annotations are used to locate the localized region of interest and to construct the shift patches; they are not a biological reference for the learned features.

| Dataset | Training | Evaluation | Equal weighting |
|---|---:|---:|---|
| LaPa | 18,086 faces, four epochs | 1,122 faces | 1,090 source groups |
| 300-VW | 95,192 frames from 50 clips, one epoch | 121,278 frames | 64 clips |

### Primary test: cross-degradation drift

We apply all seven simulated effects separately to every evaluation frame. For each of the 21 possible pairs, we compute the mean squared difference between corresponding feature values. We call this **drift**. A lower value means that changing the camera condition moved the representation less. There is no classifier or spatial-change label in this test.

Drift measures stability, not information preservation. An encoder that returns a constant grid would have zero drift. To check that different frames remain distinguishable, we use a second test with two different simulated effects per frame. We divide mean same-frame distance by mean distance to seven other frames from the same clip or image batch. This relative distance also controls for uniform changes in feature scale. Lower is better.

The primary comparison uses the same number of localized cells for all models. We also measure the entire grid for full-face inputs. A whole-grid result can reflect surrounding facial structure and background as well as the localized region.

| LaPa encoder | Input | Training objective | Mean drift | Hardest pair | Relative distance |
|---|---|---|---:|---:|---:|
| Single branch | Localized strip | Localized | 0.1513 | 0.3160 | 0.0887 |
| Single branch | Full face | Full grid | 0.1446 | 0.2926 | 0.0829 |
| Single branch | Full face | Localized | 0.1393 | 0.2845 | 0.0799 |
| Two branches | Localized strip | Localized | 0.1528 | 0.3204 | 0.0898 |
| Two branches | Full face | Full grid | 0.1439 | 0.2931 | 0.0840 |
| Two branches | Full face | Localized | 0.1385 | 0.2895 | 0.0814 |

On LaPa, side shadow versus combined webcam degradation produced the largest mean drift in every model. With the face input held fixed, restricting the objective to the localized region reduced average localized-cell drift by 3.6% for the single-branch model and 3.8% for the two-branch model.

## Secondary diagnostics

**Frame matching.** A degraded frame must match a differently degraded version of itself more closely than seven other frames. We use mean squared feature distance. Ties fail. Chance is 12.5%.

**Localized spatial sensitivity.** We shift two tapered patches within the annotated region horizontally by 0.5, 1, 2 or 4 pixels while keeping the surrounding face fixed. The frozen encoder converts each frame to a feature grid. We subtract the first grid from the second and compare that change with three references from the unperturbed source frame. The references are a left shift and a right shift at the known displacement, and zero change. A fixed rule selects the reference with the smallest mean squared distance. No shift classifier is trained.

A hit requires the correct direction to beat both alternatives. A false alarm occurs when a shift reference wins on independently degraded copies of an unshifted frame. The score averages the hit rate and the unshifted rejection rate. A score below 50% means the rule makes more false alarms per unshifted trial than correct direction calls per shifted trial. It does not establish how much spatial information a trained classifier could recover, nor does it turn the feature grid into a measurement of eye movement. It is a sensitivity probe, not a calibrated measure of geometric error.

| Degradation | Intensity multiplier | Horizontal blur width | Noise standard deviation on a 0–255 scale |
|---|---:|---:|---:|
| Mild | 0.80 | 1 px | 2 |
| Moderate | 0.45 | 3 px | 5 |
| Severe | 0.18 | 5 px | 9 |

**Acquisition information.** We freeze the encoders and train new classifiers on training images only. They predict eight effects at three severity levels each. Standalone JPEG is the extra effect. The seven-way test excludes standalone JPEG queries and candidates. These evaluation classifiers are separate from the training classifier that distinguishes seven effects and the unchanged image.

| Test | Reference score | Interpretation |
|---|---|---|
| Identify the acquisition effect | 14.29% for uniform guessing across seven effects | Lower accuracy on localized features means less recoverable acquisition information. Higher accuracy on the environmental branch means it is learning the effect. |
| Identify the severity | 33.33% for uniform guessing across three levels | Accuracy measures whether the classifier detects the strength of the effect. |
| Match the frame | 12.50% for uniform guessing across eight candidates | Higher accuracy means more information about the source frame survives. |
| Detect a localized shift | 50% for always predicting unshifted, 33.33% for uniform guessing among three choices | Higher scores require both correct shift calls and rejection of noise. |

Paired 95% intervals resample source groups or clips 2,000 times. These exploratory comparisons use one training seed and previously evaluated splits; fresh observations would be needed for confirmatory inference. Identity separation is unverified. The shifted patches include skin and eyelids, and the shift test supplies the true displacement magnitude. These measurements cannot establish that the features represent ocular anatomy, gaze or pupil size, nor that performance is equal across real cameras or populations. All acquisition effects and shifts remain simulated.

### LaPa diagnostics

Each row uses only the 7 × 12 localized cells at evaluation. Camera accuracy measures how often a new classifier identifies the simulated effect from these cells (14.29% chance). The shift scores use 1 px shifts.

| Encoder | Input | Training objective | Camera accuracy | Moderate score | Severe score |
|---|---|---|---:|---:|---:|
| Single branch | Localized strip | Localized | 45.57% | 91.84% | 50.35% |
| Single branch | Full face | Full grid | 43.46% | 91.33% | 49.04% |
| Single branch | Full face | Localized | 44.50% | 90.67% | 50.37% |
| Two branches | Localized strip | Localized | 50.84% | 91.83% | 50.50% |
| Two branches | Full face | Full grid | 46.86% | 91.54% | 51.02% |
| Two branches | Full face | Localized | 47.85% | 91.17% | 50.08% |

All four full-face variants matched 100% of frames using the entire grid and 99.82% using the localized cells. The classifier identified the acquisition effect from the environmental branch on 82.52% of trials with the full-grid objective and 84.71% with the localized objective. The localized-strip control reached 77.09%.

## Open questions

The evidence so far is consistent with an invariance–geometry tradeoff in these models, at this resolution, for these simulated effects. It does not establish a general law.

- **Which differences should be invariant, and which should be preserved?** Agreement can only be defined relative to a specified set of acquisition effects. The current set is seven simulations. A representation that removes more of those effects is not automatically a better representation.
- **How much geometric information survives, and at what scale?** The 4-pixel stride and 7 × 12 readout limit what can be represented. Higher-resolution input, finer feature grids and localized probes at multiple scales are needed to determine whether sensitivity to fine structure can be retained alongside invariance.
- **How can the sacrifice be quantified?** The shift score measures sensitivity to one controlled perturbation, not geometric accuracy. Quantifying the loss would require geometric quantities with independent ground truth, held-out observations, and a way to separate information removed by invariance training from information the representation never captured at its resolution.
- **Does the tradeoff depend on the region and its context?** The annotated periocular region is one localized region. Comparing other regions and region sizes would test whether the observed behavior is general to localized image regions or specific to this one.
- **Does any of this transfer to real acquisition variation?** All degradations and shifts are simulated, and the evaluation splits have already been examined.
- **What independent measurement would validate fidelity?** Representation stability alone does not validate a biometric quantity. A downstream claim needs a target with an independent reference, such as separately annotated facial geometry, and validation on observations not used to develop the method.
