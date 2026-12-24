# Biometric Fidelity Visual Restoration

## Current code

| File | Purpose |
|---|---|
| [preprocessing/clean_process.py](src/preprocessing/clean_process.py) | Local crops, split isolation, duplicate checks and simulated degradation |
| [criterion/benchmark.py](src/criterion/benchmark.py) | Image and latent losses, matching and group comparisons |
| [criterion/test_position.py](src/criterion/test_position.py) | Focused tests |
| [upscale/encode_decode.py](src/upscale/encode_decode.py) | Model, training, inference and visual examples |



The current experiment asks whether different camera conditions can produce consistent spatial features for the same eyes while preserving differences between frames. Dataset annotations define the initial crop. 

## Five-view Siamese encoder

The Siamese approach uses one shared encoder. The input is a batch of aligned 64 px BGR crops. Each source produces the unmodified view and four different simulated conditions sampled without replacement from Gaussian noise, sensor noise, dim exposure, side shadow, motion blur, combined webcam degradation and resolution loss. A single forward pass on the five stacked views returns spatial features for both eyes.

The loss averages squared differences at corresponding channels and grid sites over all ten view pairs. The implementation computes this exactly as 2K/(K−1) times the mean squared deviation from the K-view average. The same variance and covariance penalties as the earlier teacher model apply to the per-source average representation. This rewards diversity between observations without rewarding differences between camera simulations of one observation.

Training uses 18,086 LaPa faces for four epochs and 95,192 video frames for one epoch in separate runs. Encoder initialization, optimizer, learning-rate schedule and source batch size (128) match the earlier runs. View sampling uses seed 529.


### Camera quality checks

The original paired benchmark compares two noisy views per observation. An additional matched benchmark applies each of seven conditions to every eligible observation. Each degraded query must identify its original crop from eight unperturbed candidates in the same shard or clip. The seven distractors and the original stay fixed across conditions. A tie fails. The all-conditions score requires success under every condition on the same frame. This is a more favorable reference setting than matching two noisy views.


Simulated effects cannot establish equal performance across real devices, income groups or people. Matching can exploit stable non-ocular appearance. A real-device parity study would need the same ocular events observed on different devices, plus independent motion references, participant-disjoint evaluation, and reporting of failures and rejected observations by condition.

### Siamese results

The hybrid is a previous reconstruction plus teacher model. Relative distance divides mean same-frame squared feature distance by mean different-frame distance. Matching uses the eight-way task described below.

| Test | Hybrid | Siamese |
|---|---:|---:|
| LaPa relative distance ↓ | 0.190 | 0.089 |
| LaPa noisy-view matching | 99.63% | 99.63% |
| 300-VW relative distance ↓ | 0.305 | 0.193 |
| 300-VW noisy-view matching | 83.98% | 89.27% |
| 300-VW noisy-view matching, clip 10th percentile | 65.87% | 76.60% |
| 300-VW matched original under all seven effects | 95.25% | 97.25% |
| Same all-effects test, clip 10th percentile | 85.22% | 90.33% |

On 121,278 video frames, 62 clips improved on noisy-view matching, one tied and one declined. The mean gain was 5.29 percentage points (95% paired interval 4.25 to 6.41). With the original as reference, the all-effects score increased on 52 clips, tied on four and fell on eight. The combined webcam simulation was hardest for the Siamese model (97.88% vs 96.81% hybrid). On 1,122 LaPa faces the original-reference test was near ceiling, with 99.63% passing all effects for Siamese vs 100% for hybrid.

| 300-VW synthetic movement | Hybrid score | Siamese score | Hybrid false alarms | Siamese false alarms |
|---|---:|---:|---:|---:|
| 1 px moderate | 86.97% | 90.01% | 8.33% | 10.76% |
| 1 px severe | 47.89% | 48.02% | 46.54% | 61.22% |
| 2 px severe | 60.44% | 64.95% | 22.63% | 36.27% |
| 4 px severe | 71.73% | 82.57% | 6.94% | 13.20% |

At 1 px under severe degradation, the combined score declined on 33 clips. At 2 px under severe degradation the mean improved while the clip 10th percentile fell from 52.21% to 50.91%. LaPa's moderate 1 px score rose from 84.46% to 91.84%, with false alarms rising from 3.03% to 8.12%. The increased false alarms warrant a comparison at matched false alarm rates on independent data before drawing conclusions about movement fidelity.

## Earlier decoder-free teacher model

The new `purely representation learning focused` model returns a 16 × 7 × 12 feature map. Training uses only the 64 px crops. There is no decoder, upscaling step, pixel objective, movement augmentation or landmark supervision. The unperturbed source goes to an exponential moving average teacher. The student sees one randomly degraded and masked view per presentation, following the same random sequence as the controls. Each view retains both eyes in their original spatial layout.

The loss sums three terms. Squared error to the detached teacher at corresponding grid sites gets double weight at masked sites. A penalty of twice the mean shortfall below 0.8 encourages variation across samples at each channel and site. An off-diagonal covariance penalty with weight 0.05 discourages redundant channels. Covariance pools sites after subtracting the batch mean at each site and uses the sum of squared off-diagonal entries divided by 16.

The two earlier models remain as controls. The label `latent` in their checkpoints refers to the **hybrid** objective, which includes reconstruction. All three use the same encoder initialization, training data, mask distribution, optimizer and schedule. Removing reconstruction also changes regularization and loss scaling, so this experiment compares complete objectives. It cannot isolate the effect of a single term.


### Frozen encoder results

Each cell lists **reconstruction / hybrid / decoder-free**. These exploratory comparisons reuse the same evaluation splits. The 95% paired bootstrap intervals capture source-group sampling variation for one seed. Person-level separation remains unverified.

| Dataset | Relative distance ↓ | Eight-way matching ↑ | 1 px moderate movement score ↑ | 1 px severe movement score ↑ |
|---|---|---|---|---|
| LaPa | 0.240 / 0.190 / 0.212 | 99.08 / 99.63 / 99.59% | 75.6 / 84.5 / 84.5% | 50.4 / 50.4 / 50.6% |
| 300-VW | 0.368 / 0.305 / 0.364 | 78.83 / 83.98 / 82.05% | 84.8 / 87.0 / 87.0% | 48.6 / 47.9 / 47.8% |

Relative to the hybrid, decoder-free matching changed by −1.92 percentage points on video (95% interval −2.43 to −1.43). The distance ratio increased by 0.058 (0.053 to 0.064). For moderate 1 px video movements the combined score changed by +0.07 points (−0.17 to +0.32). Under severe noise, decoder-free performance fell by 0.89 points for 2 px and 1.38 for 4 px. The hybrid remains the stronger cross-noise baseline. Only the encoder is needed at inference for either latent objective.

## Ocular representation controls

From a 64 × 64 aligned face the encoder takes a normalized 28 × 48 grayscale band covering both eyes. It produces 16 channels on a 7 × 12 grid with a stride of four pixels. The decoder reconstructs a 56 × 96 grayscale band. Both students receive identical simulated camera effects and random masking of 12.5% of grid cells on average. Both learn native grayscale intensity and signed image differences. They share initialization, batch order and learning rate schedule.

Only the latent student also matches a teacher encoding of the unperturbed source. The teacher follows the student encoder by exponential moving average (decay 0.99). Squared feature differences have weight 0.15, doubled at masked locations. The source itself may contain noise. Evaluation compares the two students with masking disabled.


Each eligible frame receives two distinct simulated conditions drawn from Gaussian noise, sensor noise, dim exposure, shadow, motion blur, combined webcam degradation and resolution loss. Each condition is tested on a subset. The JSON reports squared distance to the original for each condition and squared distance between noisy views overall. Matching requires the correct frame to beat seven other frames from the same LaPa shard or video clip. The shift check compares the shifted noisy band against the original at offsets of −1, 0 and +1 feature columns. A tie fails either test.

Results weight LaPa source groups or video clips equally. The paired bootstrap resamples these groups 2,000 times. Repeated use of these evaluation splits makes the results exploratory. Identity separation is unverified. Matching can exploit skin, brows or head pose. Translating the whole band by four pixels does not isolate pupil motion.

### First DirectML run

Separate training used 18,086 LaPa faces for four epochs and 95,192 frames from 50 training videos for one epoch. Each cell shows reconstruction alone → reconstruction plus teacher matching.

| Evaluation set | Same-frame MSE ↓ | Other-frame MSE | Eight-way match ↑ | Shift accuracy ↑ |
|---|---:|---:|---:|---:|
| LaPa, 1,122 faces in 1,090 groups | 0.3515 → 0.2621 | 1.4664 → 1.3825 | 99.08% → 99.63% | 99.08% → 100% |
| 300-VW, 121,278 frames in 64 clips | 0.2987 → 0.2548 | 0.8117 → 0.8348 | 78.83% → 83.98% | 99.68% → 99.78% |

The 95% paired bootstrap interval for the matching gain was +0.18 to +1.01 percentage points on LaPa and +4.13 to +6.26 points on 300-VW. These intervals capture group sampling variation for one training seed. Distance to the unperturbed frame fell for all seven conditions on LaPa and six on 300-VW. Video motion blur increased that distance from 0.1234 to 0.1347. A follow-up should measure isolated eye motion under blur with the surrounding face held fixed.

### Local movement benchmark

All eligible frames receive each of four horizontal displacements, measured on the 64 px face crop, in one randomly chosen direction per frame (seed 507). Eye contour means locate two elliptical patches. The central radii are 4 × 2 pixels, tapering to zero effect at 8 × 4 pixels. Both patches translate together with linear interpolation. This moves local texture including lids and skin. Blending and interpolation can themselves supply cues. Coordinates never define the correct answer.

Each trial compares independent noisy observations of a stationary frame, a stationary repeat and a moved frame. The three presets combine grayscale attenuation, horizontal box blur and additive Gaussian noise followed by 8-bit quantization.

| Preset | Intensity multiplier | Blur width (px) | Noise standard deviation (8-bit levels) |
|---|---:|---:|---:|
| Mild | 0.80 | 1 | 2 |
| Moderate | 0.45 | 3 | 5 |
| Severe | 0.18 | 5 | 9 |

For each method, compare the noisy change vector to the exact same frame's unperturbed left and right change vectors **at the known magnitude** using squared distance. Direction chooses between these two. A hit requires the correct direction to also beat the zero vector. A false alarm occurs if either direction beats zero on the stationary repeat. The combined score averages hit rate and stationary rejection rate, giving 50% for always predicting stationary. OSNR divides mean clean movement energy by mean noise energy relative to the unperturbed source. Cosine measures alignment of noisy and clean movement vectors. All summaries weight groups equally.

This tests how much signal survives given privileged access to clean templates. It does not estimate unknown movement size, detect real saccades, isolate the pupil or establish a minimum detectable gaze angle. The presets mix several effects, so differences cannot be assigned to a single camera factor.


#### Movement results on the same 1,122 faces and 121,278 video frames

Combined score (%) in each cell, ordered **pixels / reconstruction / latent**. Each method saw the same 1,468,800 trials across both datasets. The 12 repeated trials per observation are correlated.

| Set | Shift | Mild | Moderate | Severe |
|---|---:|---|---|---|
| LaPa | 0.5 | 100.0 / 99.5 / 99.8 | 57.9 / 63.4 / 73.4 | 49.4 / 43.5 / 43.5 |
| LaPa | 1 | 100.0 / 100.0 / 100.0 | 56.7 / 75.6 / 84.5 | 50.3 / 50.4 / 50.4 |
| LaPa | 2 | 100.0 / 100.0 / 100.0 | 82.1 / 95.2 / 98.0 | 50.5 / 55.9 / 61.7 |
| LaPa | 4 | 100.0 / 100.0 / 100.0 | 95.7 / 98.8 / 99.8 | 51.0 / 60.0 / 71.0 |
| 300-VW | 0.5 | 100.0 / 99.2 / 99.2 | 66.4 / 68.5 / 69.9 | 48.1 / 39.6 / 38.5 |
| 300-VW | 1 | 100.0 / 100.0 / 100.0 | 66.9 / 84.8 / 87.0 | 50.8 / 48.6 / 47.9 |
| 300-VW | 2 | 100.0 / 100.0 / 100.0 | 88.2 / 97.3 / 97.7 | 51.0 / 59.7 / 60.4 |
| 300-VW | 4 | 100.0 / 100.0 / 100.0 | 98.2 / 99.6 / 99.7 | 51.5 / 69.1 / 71.7 |

At 1 px under moderate degradation the latent gain over reconstruction was 8.91 points on LaPa (95% paired interval 7.22 to 10.63) and 2.13 on 300-VW (1.53 to 2.81). Under severe degradation the 1 px video score fell 0.72 points (−1.01 to −0.41). Its false alarm rate rose from 40.6% to 46.5%. For forced left/right choices alone, normalized pixels beat the latent encoder at every severe video displacement. The combined score depends on the fixed decision rule. Future comparisons should calibrate thresholds on separate development data and compare hits at matched false alarm rates.

## Full-face image baseline

The image baseline reconstructs a 128 × 128 BGR face from a degraded 64 × 64 crop. The existing example sheets show this baseline.

The restoration model trains on images alone. It learns a correction to bicubic interpolation from three convolutions and pixel shuffle. Its loss compares eye-band intensities and signed horizontal and vertical changes with a native-resolution crop from the same source. A full-face color term compares the downsampled output to the original crop.

Dataset annotations still define the initial face box. Training and inference use no landmark targets, landmark extractor, discriminator or quality classifier. Edge agreement is a proxy for position preservation. The translation test checks an artificial shift, and does not establish fidelity of real eye motion or recovery of missing detail.

