# Locating a Submerged Person in the Surf Zone: Stage 0 Software Proof

**Portable multi-pod imaging-sonar locator — detector, heatmap localization,
tracking simulation, and threshold/calibration analysis**

Sunil Kumar Mekalaboina · Independent researcher · December 25, 2026
Contact: sunilkumarmekalaboina@gmail.com

> **Scope and honesty statement.** This report documents a software proof of
> concept on open lake/shallow-water sonar data. It does **not** validate a
> surf-zone rescue system: no breaking waves, bubble clouds, rip drift, or
> wave motion are present in the data. All performance figures are measured
> on held-out data as described; simulator outputs are labelled as such and
> rest on stated assumptions. Nothing here is a claim of operational rescue
> performance.

## Abstract

Rip currents carry swimmers seaward; once a victim submerges in breaking
surf they are invisible to eyes, cameras, and drones, and the search area
grows with drift. We propose a portable system of 2–3 floating sonar pods
deployed near the last-seen point: each pod senses below the aerated surface
layer with imaging sonar, and multi-pod fusion produces a continuously
updated GPS pin (direction, distance, depth, confidence) for human rescuers.
The system locates; humans rescue.

As a first, zero-hardware step (Stage 0), we ask whether software can detect
a human body in real forward-looking sonar imagery and fuse repeated
detections into a localization heatmap. Using the open UATD dataset
(1,600 multibeam sonar images, 149 containing a human body), a small CNN
(23.6k parameters) trained with mined hard negatives achieves, across three
grouped train/val/test splits, crop-classification **F1 0.744 ± 0.046** and
heatmap **peak-inside-ground-truth-box rate 90.0% ± 3.3%** (30 held-out
human images per seed). A threshold-policy study (Stage 0.7) shows the
remaining precision/false-alarm variance is largely a threshold-selection
artifact: choosing the threshold on validation under a false-alarm cap of
2% yields **precision 0.767 ± 0.046, recall 0.761 ± 0.025, F1 0.764 ±
0.029, test false-alarm rate 1.86% ± 0.47%** — better and more stable than
max-F1 thresholding. A particle-filter tracking simulator (illustrative
assumptions) suggests three pods could hold a median pin error of ~2.1 m
versus ~15.2 m for a surface-search baseline. The next step is pool/lake
mannequin data with a borrowed sensor, then controlled surf trials with
lifeguard partners.

## 1. Problem and proposed system

Existing rescue technology is strong at delivering flotation to a visible
swimmer and weak at finding a submerged one. Handheld sonar (e.g. AquaEye
Pro) proves human-body detection in calm water but is limited in aerated,
moving water, where bubble clouds scatter and attenuate sound. A single
shore-based scanner must look *through* that bubble layer — the worst
geometry.

The proposed system instead places several close-range viewpoints *inside*
the search area:

1. **Deploy** 2–3 portable pods by drone, jet ski, boat, or lifeguard near
   the last-seen point and predicted rip-current path; pods drift roughly
   with the victim.
2. **Sense** with imaging sonar heads suspended 0.5–1 m below the hull,
   under the most aerated layer; IMU/GPS/compass/depth sensors record pod
   motion for ping-by-ping correction.
3. **Identify** human-like targets with edge AI (size/shape, acoustic
   shadow, repeat detections), rejecting rock, debris, and seaweed.
4. **Locate** by fusing multi-pod detections into a probability heatmap and
   live GPS pin with depth, drift, and confidence.
5. **Guide** human rescuers to the pin; retrieval remains human.

Key research risks are surf-zone acoustics (bubble attenuation), detector
generalization to unseen beaches/bodies/clothing, false-alarm trust, and
track maintenance through wave sets. Stage 0 addresses only the software
starting point: detection + heatmap fusion + tracking logic.

## 2. Data

**Bath sidescan archive — checked, not usable.** The University of Bath
archive (Rymansaib et al. 2024, DOI 10.15125/BATH-01467, CC BY 4.0) is a
6.16 GB zip whose README states the full labelled target/background set was
lost; only some `target` example subdirectories remain. It cannot support a
labelled benchmark without new annotation, so it was not downloaded. (This
corrects an earlier assumption that the labelled snippets of Nga et al.
2024 are directly downloadable.)

**UATD — used.** Underwater Acoustic Target Detection dataset (figshare
21331143; Xie et al., *Scientific Data* 2022, DOI
10.1038/s41597-022-01854-w), Test_1 + Test_2: 1,600 images (1024×1028)
from a Tritech Gemini 1200ik multibeam forward-looking sonar (720/1200 kHz,
5–25 m range, lake/shallow water), 2,332 annotated objects in 10 classes.
Human body: 149 images (9.3%). Other classes (ball, cube, cages, ROV, plane,
tyre, cylinder, bucket) serve as realistic negatives. No location/session
metadata is provided, so leave-one-location-out evaluation is impossible;
all splits are **grouped by image** and stratified on human presence
(60/20/20 train/val/test). The figshare record lists no explicit dataset
license; the paper is CC BY 4.0 — redistribution requires a license check.

*(figure excluded from this text snapshot — regenerate via scripts in `src/`)*

*Figure 1 — UATD sample images across classes.*

Crops: positives are human-body boxes (149, flip-augmented to 298);
negatives are other-object boxes plus one random background crop per image
(3,778). Test sets contain 800 crops with 60 positives (~30 unique bodies
×2 flips) in the v3/0.6/0.7 recipe.

## 3. Methods

**Baselines.** (v1) HistGradientBoosting on 48×48 percentile-normalized crop
+ gradient + thumbnail features (5,184 dims), class-weighted. (v2) Same
family plus hard-negative mining from sliding windows, positive sliding
windows (IoU ≥ 0.4), context features, and center-Gaussian heatmap
aggregation. (v3) SmallCNN (16/32/64 single-conv blocks, global average
pooling, 23,585 params) on 48×48 crops; training data = base crops +
447 positive windows + mined hard negatives (score > 0.01 under v1);
augmentation (flip, brightness, noise, shift); class-weighted BCE; 30
epochs, cosine schedule, early stop on validation AP. Thresholds are always
chosen on **validation only**.

**Localization.** Sliding windows at 3 scales over a full frame are scored;
scores are fused into a coverage-normalized center-Gaussian heatmap. Metric:
fraction of held-out human images whose heatmap peak falls inside the
ground-truth box, plus median/mean peak-to-center distance (30 images per
seed).

**Multi-seed protocol.** Stages 0.5/0.6 repeat training across seeds
42/7/2026 with independent grouped splits; results are mean ± std. Stage
0.5 omitted mined hard negatives (recipe ablation); Stage 0.6 restored the
exact v3 recipe per seed (seed 42 reproduced v3 exactly, a sanity check).
Flip test-time augmentation was A/B-tested on the same models.

**Tracking simulator.** Synthetic rip field (peak 1.2 ± 0.4 m/s, center
unknown to the filter), victim drift + diffusion, pods deploy at t = 20 s,
scans every 2 s, detection probability 0.78 at close range decaying with
range, bubble-dropout Markov bursts, range noise 1.5 m, bearing noise 3°,
pod GPS noise 0.8 m, false alarms 5%/pod/scan; 3,000-particle filter;
40 Monte Carlo runs. Assumptions are illustrative, anchored loosely to
detector performance — **not** measured surf performance.

**Threshold/calibration study (Stage 0.7).** Saved Stage 0.6 models, no
retraining; exact splits reproduced per seed. Operating points chosen on
validation only: max-F1; false-alarm-rate (FAR) caps of 1%/2%/5% (lowest
threshold meeting the cap = maximum recall under cap); fixed 0.5. Each is
applied unchanged to test. Calibration: 10-bin reliability, ECE/MCE, Brier
score, log-loss; temperature scaling fitted on validation logits.
Grouped bootstrap (2,000 resamples over test images) gives 95% CIs at the
recommended operating point.

## 4. Results

### 4.1 Detector and localization progression

| Stage | Model | Precision | Recall | F1 | FAR | Peak-inside | Median dist |
|---|---|---|---|---|---|---|---|
| v1 | HGB crops | 0.797 | 0.783 | 0.790 | 1.62% | 46.7% | 55.9 px |
| v2 | HGB + hard neg | 0.644 | 0.483 | 0.552 | 2.16% | 56.7% | 30.2 px |
| v3 | CNN + hard neg (seed 42) | 0.810 | 0.783 | 0.797 | 1.49% | 86.7% | 19.3 px |
| 0.5 | CNN, no hard neg (3 seeds) | 0.683±0.080 | 0.744±0.051 | 0.710±0.048 | 1.39%±0.53% | 60.0%±15.3% | 29.3±14.2 px |
| 0.6 | CNN + hard neg (3 seeds) | 0.697±0.098 | 0.806±0.025 | 0.744±0.046 | 2.92%±1.25% | **90.0%±3.3%** | 14.8±4.0 px |
| 0.6+TTA | flip TTA | 0.703±0.107 | 0.800±0.000 | 0.746±0.061 | 2.83%±1.37% | 87.8%±5.1% | 14.6±4.2 px |

ROC AUC / AP (0.6): 0.976 ± 0.007 / 0.810 ± 0.049. Thresholds from
validation (max-F1) except where noted. Caveat: v3/0.6 test positives are
flip-augmented; 0.5 test positives were not and its recipe differed, so
0.5-vs-0.6 is a recipe-level comparison.

Findings: (i) naive heatmap fusion mislocalizes (v1 peak outside the box on
the demo image; 46.7% over 30 images) because the classifier fires on bright
shadow/bottom returns; (ii) hard-negative mining + positive windows fix
localization but hurt a non-CNN classifier (v2); (iii) the CNN improves
classification and localization together (v3); (iv) multi-seed evaluation
shows v3's single run was a best seed for classification (F1 0.797 vs mean
0.744) but localization is reproducible at 90.0% ± 3.3% when hard negatives
are mined (0.6 vs 0.5: 60.0% ± 15.3%); (v) flip-TTA gives no overall gain
and is not adopted.

*(figure excluded from this text snapshot — regenerate via scripts in `src/`)*

*Figure 2 — Stage 0.6 multi-seed results (error bars ±1 std).*

*(figure excluded from this text snapshot — regenerate via scripts in `src/`)*

*Figure 3 — Heatmap localization examples (green = ground truth, cyan × =
peak), successes and failures.*

### 4.2 Tracking simulation (illustrative)

| Configuration | Median pin error (post-deploy) | Time within 10 m | Search area @180 s |
|---|---|---|---|
| 3 pods | 2.1 m | 94% | ~226 m² |
| 1 pod | 7.0 m | 62% | ~585 m² |
| Surface baseline | 15.2 m | 32% | ~35,968 m² |

*(figure excluded from this text snapshot — regenerate via scripts in `src/`)*

*Figure 4 — Simulator pin error / search area over time (assumptions in
§3; animation: `figures/tracking_sim.mp4`).*

### 4.3 Threshold policy and calibration (Stage 0.7)

Test results by validation-chosen threshold policy (mean ± std, 3 seeds):

| Policy | Threshold | Precision | Recall | F1 | Test FAR |
|---|---|---|---|---|---|
| val max-F1 | 0.514±0.201 | 0.697±0.098 | 0.806±0.025 | 0.744±0.046 | 2.92%±1.25% |
| val FAR ≤1% | 0.762±0.114 | 0.807±0.042 | 0.639±0.077 | 0.711±0.047 | 1.24%±0.42% |
| **val FAR ≤2%** | 0.611±0.128 | **0.767±0.046** | **0.761±0.025** | **0.764±0.029** | **1.86%±0.47%** |
| val FAR ≤5% | 0.390±0.157 | 0.636±0.053 | 0.883±0.050 | 0.739±0.040 | 4.08%±0.87% |
| fixed 0.5 | 0.500 | 0.707±0.044 | 0.817±0.073 | 0.755±0.014 | 2.76%±0.84% |

The max-F1 threshold itself is unstable across seeds (0.39–0.75), which
manufactures most of the precision/FAR variance. A validation FAR cap is a
more deployable policy: **FAR ≤2% improves mean F1 (0.744 → 0.764), halves
precision std (0.098 → 0.046), and cuts FAR std by ~2.7×**, at a recall
cost of ~4.5 points versus max-F1. FAR ≤1% buys precision 0.807 but recall
falls to 0.639 — too many missed bodies for a first-alert stage. FAR ≤5%
reaches recall 0.883 but precision 0.636 / FAR 4.08% would erode rescuer
trust if presented as alarms. Grouped-bootstrap 95% CIs at FAR ≤2% are wide
(e.g. seed 42 F1 0.67–0.89), reflecting ~30 unique test bodies per seed.

Calibration is moderate: test ECE 0.041 ± 0.017, Brier 0.032 ± 0.002,
log-loss 0.115 ± 0.007. Temperature scaling (T = 0.89 ± 0.26, fitted on
validation) improves test ECE to 0.035 ± 0.011 and Brier to 0.031 ± 0.002,
but T varies by seed (0.66–1.17) and mid-range reliability bins remain
noisy (MCE ~0.31–0.39, small bin counts). Predicted probabilities should
therefore be treated as ranking scores with approximate meaning, not as
literal rescue probabilities, until recalibrated on in-domain data.

*(figure excluded from this text snapshot — regenerate via scripts in `src/`)*

*Figure 5 — Threshold-policy comparison and calibration ECE.*

*(figure excluded from this text snapshot — regenerate via scripts in `src/`)*

*Figure 6 — Reliability curves per seed, raw vs temperature-scaled.*

**Recommended operating point.** For a rescue pipeline, use a two-stage
policy rather than a single alarm threshold: (1) candidate generation at a
validation FAR cap of ~2% (recall ~0.76, precision ~0.77 on this data),
feeding (2) heatmap + multi-pod + temporal-persistence confirmation before
a pin is presented as high-confidence. A lower candidate threshold
(FAR ≤5%, recall 0.883) is defensible *only* inside the fusion stage, where
repeated multi-view agreement suppresses false alarms; it must not page
rescuers directly. Crop-level FAR is not an alarm rate: a full-frame scan
scores thousands of windows, so per-scan false-alarm control must be
measured at the heatmap/track level in Stage 1.

## 5. Limitations

1. **Domain gap (largest).** Lake/shallow-water controlled targets; no
   surf, bubbles, drift, clothing variety, body poses, or wave motion. A
   submerged swimmer in breaking surf is a harder, different distribution.
2. **Crop classification ≠ detection.** Test crops are centered on
   annotated objects; full-frame search is harder (heatmap metrics capture
   part of this). A full-frame detector (YOLO-style) is untested.
3. **Possible near-duplicate frames** in UATD; grouped-by-image splits do
   not guarantee session independence. Metrics may be optimistic.
4. **Small effective sample.** ~30 unique test bodies per seed (flip-
   augmented to 60); bootstrap CIs are wide; localization uses 30 images
   per seed.
5. **Simulator assumptions** are illustrative; pin-error figures are not
   evidence about real surf performance.
6. **Calibration** is approximate and seed-variable; probabilities need
   in-domain recalibration before any confidence display is trusted.

## 6. Next steps

1. **Stage 1 — pool/lake mannequin data** with a borrowed sensor (AquaEye
   loaner or lab multibeam; no purchase): detection range, time-to-first-
   detection, pin error vs RTK ground truth, per-scan false-alarm rate,
   motion-correction proof on one pod.
2. **Full-frame detector** + hard-negative mining at scan level; evaluate
   peak-inside rate and per-scan FAR jointly with the FAR≤2% policy.
3. **Three-pod controlled trials** with lifeguard partners: track
   maintenance through wave sets, timed drills vs surface-search baseline,
   mannequin only, safety protocol first.
4. **Frequency/waveform study** for bubble penetration (lower-frequency
   detection vs high-frequency confirmation; nonlinear bubble-suppression
   methods such as TWIPS) — custom array only after data justifies it.
5. **Collaboration sought:** sonar/acoustics mentorship, equipment access,
   surf-zone science partnership, and lifeguard trial partners. The author
   is seeking a paid research-staff role (OPT from Feb 2027) and/or funded
   PhD path in this area.

## References

- Xie et al. (2022). A Dataset with Multibeam Forward-Looking Sonar for
  Underwater Object Detection. *Scientific Data*. DOI
  10.1038/s41597-022-01854-w. Data: figshare 21331143.
- Nga et al. (2024). Automated Recognition of Submerged Body-like Objects
  in Sonar Images Using CNNs. *Remote Sensing* 16(21):4036. DOI
  10.3390/rs16214036. Bath archive DOI 10.15125/BATH-01467.
- Nguyen, Lee & Lee (2019). Classification Performance of Underwater Sonar
  Image Classification Based on CNNs for Detecting a Submerged Human Body.
  *Sensors* 20(1):94.
- Leighton et al. (2010). Clutter suppression and classification using twin
  inverted pulse sonar (TWIPS). *Proc. R. Soc. A* 466:3453–3478.

## Reproducibility

Code, metrics JSON, and figures are in the Stage 0 repository folder
(`src/run_stage0.py`, `run_stage0_v2.py`, `run_stage0_v3.py`,
`run_stage05_multiseed.py`, `tracking_sim.py`,
`run_stage06_multiseed_hardneg.py`, `run_stage07_calibration.py`).
Environment: Python 3.12, PyTorch 2.16.0+cpu, scikit-learn 1.5.2, 4-CPU VM.
Dataset download commands are in `README.md`. Repository not yet public
pending dataset-license check.
