# Stage 0 Results — Human-Body Sonar Baseline (Dec 24, 2026)

## Question
Can software spot a human body in real forward-looking sonar imagery well
enough to justify building the multi-pod locator's tracking layer?

## Data actually used (and why not Bath)
- **Bath sidescan archive** (Rymansaib et al. 2024, DOI 10.15125/BATH-01467,
  CC BY 4.0): verified from the primary archive page. The zip is **6.16 GB**
  and the dataset README states: *"Images are unlabelled with regards to the
  target / background class… Unfortunately, the full set of labelled data has
  been lost."* Only some `target` example subdirectories remain. It therefore
  cannot support a labelled benchmark without new annotation, so it was not
  downloaded. This also corrects our earlier assumption that the Bath
  166-vs-13,054 labelled snippets (Nga et al. 2024) are directly downloadable.
- **Fallback used: UATD** (figshare 21331143), Test_1 + Test_2 zips
  (422 MB + 425 MB, downloaded and verified). Tritech Gemini 1200ik multibeam
  forward-looking sonar, 720/1200 kHz, ranges 5–25 m, lake/shallow water.
  Paper: Xie et al., Scientific Data 2022, DOI 10.1038/s41597-022-01854-w
  (CC BY 4.0). The figshare record lists no explicit dataset license; do not
  redistribute without checking.

## Dataset exploration
- 1,600 images (1024×1028 BMP) with Pascal-VOC-style XML boxes; 2,332 objects.
- Class objects: ball 391, cube 340, square cage 336, ROV 300, plane 270,
  tyre 243, circle cage 199, **human body 149**, cylinder 93, metal bucket 11.
- 149/1,600 images contain a human body (**9.3%** — the imbalance to handle).
- No location/session metadata in annotations (only sonar range/frequency),
  so leave-one-location-out is impossible here; split is grouped by image.
- Visual: `figures/sample_grid.png`.

## Method
- Crops: positive = human-body boxes (149, flip-augmented to 298);
  negative = other-object boxes + 1 random background crop per image (3,778).
- Features: 48×48 percentile-normalized crop + gradient magnitude + 24×24
  thumbnail (5,184 dims). Model: HistGradientBoosting (300 iters), class
  weights inversely proportional to class counts. CPU-only (no torch on VM).
- Split: **grouped by image**, stratified on human presence, 60/20/20
  train/val/test (2,462 / 814 / 800 crops; test positives = 60 incl. flips).
- Threshold chosen by max F1 on **validation only**, then applied to test.

## Measured test results
| Operating point | Precision | Recall | F1 | False-alarm rate | TP/FP/FN/TN |
|---|---|---|---|---|---|
| Val-chosen thr = 0.006 | **0.797** | **0.783** | **0.790** | **1.62%** | 47/12/13/728 |
| Thr = 0.5 | 0.933 | 0.467 | 0.622 | 0.27% | 28/2/32/738 |

ROC AUC **0.978**, average precision **0.847**. Curves/confusion:
`figures/curves_confusion.png`. Errors: `figures/error_gallery.png`.
Raw: `results/metrics.json`, `results/test_predictions.npz`.
Runtime: 214 s pipeline (295.8 s on rerun) on 4-CPU VM.

Reading: ranking is strong (AUC/AP), but at a rescue-useful recall (~78%)
roughly 1 in 5 alarms is false and 1 in 5 bodies is missed — with a
non-CNN baseline on cropped boxes. That is a starting point, not a product.

## Heatmap proof — honest failure on the demo image
Sliding-window ensemble (3,443 windows, 3 scales) on one human-body image
produced a clean heatmap blob, but its peak fell **outside** the ground-truth
box (177 px from box center; `figures/heatmap_proof.png`). The crop
classifier fires on bright elongated returns below the body (likely acoustic
shadow / bottom return), so naive sliding-window fusion mislocalizes.
Fixes to test next: train with hard background negatives from sliding
windows, add box-size/aspect priors, evaluate peak-inside-box rate over many
images (not one), and move to a CNN detector (YOLO-style) trained on full
frames. The heatmap *mechanism* works; the *detector* feeding it is weak.

## Limitations (domain gap — read before citing)
1. UATD is lake/shallow-water, controlled targets, no surf, no bubble
   clouds, no rip drift, no wave motion. A surf-zone submerged swimmer is a
   different, harder distribution.
2. Crop classification ≠ detection: test crops are centered on annotated
   objects; full-frame search will score worse (heatmap result shows this).
3. Sequential/near-duplicate frames may exist within UATD; grouped-by-image
   split does not guarantee session independence. Metrics may be optimistic.
4. Flip-augmented positives in test (60 = ~30 unique bodies ×2) narrow the
   effective sample; confidence intervals would be wide.
5. Single seed, single model, no CNN/transfer learning yet (VM has no torch;
   installing it is the next engineering step, not a blocker).

## Next step recommendation
1. Install PyTorch CPU (or use Colab-class GPU later) and train a small CNN /
   YOLO-nano detector on full UATD frames; compare AP and peak-inside-box
   heatmap rate against this baseline.
2. Hard-negative mining from sliding windows to fix heatmap mislocalization.
3. In parallel, annotate a small Bath `target`-example subset only if a
   sidescan cross-check is needed; otherwise request AquaEye loaner / lab
   multibeam access for pool mannequin data (Stage 1).

## v2 — localization fix attempt (Dec 24, 2026)
PyTorch CPU install was attempted and failed (download read timeouts from
download-r2.pytorch.org; approval timed out — needs Sunil's approval to retry),
so v2 used the fallback: HistGradientBoosting (200 iters) + hard-negative
mining + positive sliding windows + context features + center-Gaussian
(coverage-normalized) heatmap aggregation. Same grouped split as v1.
- Mined 1,428 candidate hard negatives from TRAIN sliding windows; used the
  577 scoring >0.01 under v1. Added 447 positive windows (IoU>=0.4 with GT,
  same scales as hard negatives to avoid a window-size shortcut).
- **Localization (30 held-out test human images, identical for both):**
  peak-inside-GT-box **46.7% (v1 area heatmap) -> 56.7% (v2 center)**;
  median peak-to-center distance **55.9 -> 30.2 px**; mean 138.1 -> 132.8 px
  (a few catastrophic misses remain in both).
- **Crop classification got worse:** precision 0.797->0.644, recall
  0.783->0.483, F1 0.790->0.552, FAR 1.62%->2.16%, ROC AUC 0.978->0.892,
  AP 0.847->0.600 (val-chosen thresholds). Window-distribution training
  traded crop accuracy for localization; v2 is NOT a strict improvement.
- Reading: v1's single demo-image heatmap failure was not representative
  (46.7% inside-box over 30 images), and center-weighted aggregation +
  window training improves the pin, but a real detector (CNN/YOLO) is still
  needed to get both classification and localization. Figures:
  `figures/stage0_v2_dashboard.png`, `figures/heatmap_v2_examples.png`,
  `figures/error_gallery_v2.png`. Raw: `results/metrics_v2.json`.
  Runtime 1,386 s end to end on this VM (caches reused).
- Limitations unchanged: lake/shallow-water mannequin != surf swimmer.

## v3 — CNN (Dec 24, 2026, PyTorch approved by Sunil)
PyTorch 2.16.0+cpu installed in `.venv`. SmallCNN (16/32/64 single-conv
blocks, 23,585 params) on 48x48 crops; training set = base train crops +
447 positive sliding windows + 577 hard negatives (same as v2); augmentation
flip/brightness/noise/shift; class-weighted BCE; 30 epochs, early stop on
val AP (best epoch 29, val AP 0.758). Same grouped split seed 42, same test
set, threshold from validation only. Runtime 602 s end to end.
- **Crop classification (test): precision 0.810, recall 0.783, F1 0.797,
  false-alarm rate 1.49%** (TP/FP/FN/TN = 47/11/13/729), ROC AUC **0.983**,
  AP **0.860** — best of v1/v2/v3 on every classification metric.
- **Localization (same 30 held-out human images, center-Gaussian heatmap):**
  peak-inside-GT-box **86.7%** (v1 46.7%, v2 56.7%); median peak-to-center
  **19.3 px** (v1 55.9, v2 30.2); mean 53.9 px (one catastrophic 726 px miss
  among 4 failures). CNN improved classification AND localization together,
  confirming the v2 diagnosis.
- Figures: `figures/stage0_v3_dashboard.png`,
  `figures/heatmap_v3_examples.png`, `figures/error_gallery_v3.png`.
  Raw: `results/metrics_v3.json`, model `results/model_v3.pt`,
  code `src/run_stage0_v3.py`.
- Limitations unchanged: lake/shallow-water mannequin != surf-zone swimmer;
  near-duplicate frames may inflate metrics; 30-image localization sample.
  Next: multi-seed/CV stability, full-frame detector, then Stage 1 pool data
  via AquaEye loaner / lab multibeam.

## Stage 0.5 — multi-seed stability + tracking simulator (Dec 25, 2026)
Fresh reimplementation of the v3-style CNN recipe (base crops + positive
sliding windows + negative windows; note: no mined hard negatives, test
positives not flip-augmented — not identical to v3). 3 grouped-by-image
splits (seeds 42/7/2026), threshold from validation only, ~30 held-out
human images per seed for localization. Runtime 1,018 s.
- **Measured mean±std:** precision 0.683±0.080, recall 0.744±0.051,
  **F1 0.710±0.048**, false-alarm rate 1.39%±0.53%, ROC AUC 0.966±0.001,
  AP 0.740±0.109.
- **Localization:** peak-inside-GT-box **60.0%±15.3%**
  (46.7 / 56.7 / 76.7 by seed), median peak distance 29.3±14.2 px.
- **Honest reading:** v3's single-run 86.7% / F1 0.797 does NOT hold as a
  stable expectation under this reimplementation; seed/split variance is
  large (±15 pp localization) and recipe details (mined hard negatives in
  v3) matter. Treat 86.7% as a best-case single run, ~60% as the current
  reproducible localization level. Next: restore hard-negative mining in
  the multi-seed recipe and/or full-frame detector; report CIs.
- Raw: `results/metrics_stage05_multiseed.json`,
  code `src/run_stage05_multiseed.py`.

### Tracking simulator v1 (SIMULATED — illustrative assumptions)
Synthetic rip field (true center 80±10 m, peak 1.2±0.4 m/s, unknown to
filter), victim drift + diffusion, pods deploy t=20 s, scans every 2 s,
Pd 0.78 close-range decaying with range, bubble-dropout Markov bursts
(Pd×0.15), range noise 1.5 m, bearing noise 3°, pod GPS noise 0.8 m,
false alarms 5%/pod/scan. Particle filter (3,000 particles) fuses
detections into probability cloud + live pin. 40 Monte Carlo runs.
- **3 pods:** median pin error post-deploy **2.1 m**, pin within 10 m
  **94%** of time, search area at 180 s ≈226 m².
- **1 pod:** 7.0 m, 62%, ≈585 m².
- **Surface baseline** (last-seen + nominal drift): 15.2 m, 32%,
  ≈35,968 m².
- These are simulator outputs under stated assumptions anchored loosely
  to v3 detector performance — NOT measured surf performance. Animation:
  `figures/tracking_sim.mp4`; curves `figures/tracking_sim_curves.png`;
  raw `results/metrics_stage05_sim.json`; code `src/tracking_sim.py`.
- Dashboard: `figures/stage05_dashboard.png`.

## Stage 0.6 — hard-negative mining restored, multi-seed (Dec 25, 2026)
Exact v3 recipe across seeds 42/7/2026: grouped-by-image 60/20/20
StratifiedShuffleSplit per seed, base crops (flip-augmented positives),
positive sliding windows IoU>=0.4, hard negatives re-mined per seed from
that seed's TRAIN images only (v2 protocol; used 577/626/753 at
score>0.01), SmallCNN, online augmentation, 30 epochs, early stop on
val AP, threshold from validation only, center-Gaussian heatmap over
30 held-out test human images/seed. Sanity: seed 42 reproduced v3
exactly (447 pos windows, 577 hard negatives, val AP 0.7583,
F1 0.797, peak-inside 86.7%, median 19.3 px). Runtime 2,399 s.

**Measured mean±std (base, no TTA):** precision 0.697±0.098,
recall 0.806±0.025, **F1 0.744±0.046**, false-alarm rate
2.92%±1.25%, ROC AUC 0.976±0.007, AP 0.810±0.049.
**Localization: peak-inside-GT-box 90.0%±3.3%** (86.7/90.0/93.3 by
seed), median peak distance 14.8±4.0 px, mean 38.3±13.6 px.

**Flip-TTA A/B (same trained models):** precision 0.703±0.107,
recall 0.800±0.000, F1 0.746±0.061, FAR 2.83%±1.37%, AP
0.813±0.048 — classification essentially unchanged (+0.001 F1);
peak-inside 87.8%±5.1% (seed 7 dropped 90.0->83.3), median
14.6±4.2 px, mean distance worsened 38.3->44.8 px. **Verdict: TTA
does not help overall; do not adopt.** Likely cause: training already
uses flip augmentation, so flipped views add little independent signal,
and averaging can shift heatmap peaks toward symmetric clutter.

**Honest reading vs stage 0.5 / v3:** restoring mined hard negatives
(+ exact v3 recipe) restored localization: 60.0%±15.3% (0.5) ->
90.0%±3.3% (0.6), median distance 29.3 -> 14.8 px, and F1
0.710±0.048 -> 0.744±0.046. So v3's 86.7% was not a fluke for
localization — it is reproducible when hard negatives are mined.
But classification variance remains: seed 42 precision 0.810/FAR 1.49%
vs seeds 7/2026 precision ~0.64/FAR ~3.6% at val-chosen thresholds;
v3's F1 0.797 is the best seed, not the expectation (mean 0.744).
Caveat: 0.6/v3 test positives are flip-augmented (~60 = ~30 unique
x2); 0.5 test positives were not and its crop/split recipe differed,
so 0.5-vs-0.6 is a recipe-level comparison, not identical-test.
Limitations unchanged: lake/shallow mannequin != surf swimmer;
near-duplicate frames may inflate metrics; 30 loc images/seed.
Next: threshold/calibration stability (precision/FAR variance is now
the weak point), full-frame detector, Stage 1 pool data.
Figures: `figures/stage06_dashboard.png`,
`figures/heatmap_stage06_examples.png`. Raw:
`results/metrics_stage06_multiseed.json`,
code `src/run_stage06_multiseed_hardneg.py`, models
`results/model_stage06_seed{42,7,2026}.pt`.

## Stage 0.7 — threshold stability + calibration (Dec 25, 2026)
Saved stage-0.6 models, no retraining; exact grouped splits reproduced
per seed (42/7/2026); thresholds chosen on validation only.
Test mean±std by policy: val max-F1 (thr 0.514±0.201) P 0.697±0.098
R 0.806±0.025 F1 0.744±0.046 FAR 2.92%±1.25%; val FAR≤1%
P 0.807±0.042 R 0.639±0.077 F1 0.711±0.047 FAR 1.24%±0.42%;
**val FAR≤2% P 0.767±0.046 R 0.761±0.025 F1 0.764±0.029
FAR 1.86%±0.47%**; val FAR≤5% P 0.636±0.053 R 0.883±0.050
F1 0.739±0.040 FAR 4.08%±0.87%; fixed 0.5 P 0.707±0.044
R 0.817±0.073 F1 0.755±0.014 FAR 2.76%±0.84%.
Reading: max-F1 threshold instability (0.39–0.75 across seeds)
manufactures most precision/FAR variance; FAR-cap policy is the
deployable fix. Calibration: test ECE 0.041±0.017, Brier 0.032±0.002,
log-loss 0.115±0.007; temperature scaling (T=0.89±0.26, val-fitted)
ECE 0.035±0.011, Brier 0.031±0.002 — modest gain, T seed-variable,
mid-range bins noisy. Grouped-bootstrap 95% CIs at FAR≤2% wide
(~30 unique test bodies/seed). Recommended operating point:
two-stage — FAR≤2% candidate generation, then heatmap/multi-pod/
temporal confirmation; FAR≤5% recall mode only inside fusion,
never as direct rescuer alarm. Crop FAR != per-scan alarm rate.
Technical report drafted: `report/technical-report.md` + PDF (12 pp,
figures embedded). Figures: `figures/stage07_dashboard.png`,
`figures/calibration_curves.png`. Raw:
`results/metrics_stage07_calibration.json`, code
`src/run_stage07_calibration.py`, `src/make_report_pdf.py`.
Runtime 38.8 s. Limitations unchanged: lake mannequin != surf swimmer.

## Stage 0.8 — per-scan false alarms, target-absent scans (Dec 25, 2026)
Saved Stage 0.6 models, no retraining. FAR≤2% threshold from validation
crops only (thr 0.758/0.551/0.525 by seed), full sliding-window heatmap
(~3,209 windows/scan) on a deterministic random sample of 100 held-out
target-absent test scans/seed (of ~290 available; CPU-bound, ~3 s/scan).
Every pin is false by construction. False pins = NMS-clustered
(IoU>0.3) windows ≥ threshold; scan alarm = heatmap peak ≥ threshold.

**Measured mean±std (3 seeds): clustered false pins/scan 6.58±1.21**
(median-of-seeds 4.17, p95 23.1, max 42.7); **90.3%±5.5% of absent scans
contain ≥1 raw false pin**; but **heatmap-peak scan alarm only
23.3%±12.7%** (9/28/33% by seed). Median max-window prob on absent scans
0.898, median heatmap peak 0.406.
Reading: crop FAR≤2% does NOT translate to a clean per-scan alarm —
with ~3,200 windows/scan, raw candidate pins are guaranteed. Heatmap
fusion cuts scan alarms ~4×, and temporal/multi-pod confirmation must
cut further before any rescuer-facing pin. This validates the two-stage
design and sets the Stage 1 bar: measure false pins/scan in pool/lake
clutter and tune confirmation (peak threshold, persistence, multi-pod
agreement) to <1 false pin per 10 scans. Limits: UATD lake clutter
(tyres/cages/balls/background), not surf/bubbles/rocks; sample 100/seed;
near-duplicate frames may correlate scans; crop threshold applied to
heatmap peak unchanged (peak-specific threshold not yet tuned — tuning
it on these absent scans would need a separate validation set).
Figure: `figures/stage08_dashboard.png`. Raw:
`results/metrics_stage08_perscan_far.json`, code
`src/run_stage08_perscan_far.py`. Runtime 909 s.

## Stage 0.9 — single-scan confirmation policy (Dec 25, 2026)
Saved Stage 0.6 models. Confirmation rule (heatmap-peak threshold +
support windows near peak + peak-margin) grid-searched on VALIDATION
scans only (60 absent sample + 30 present/seed), evaluated once on test
(60 absent + 30 present/seed). Fast vectorized crops (torch bilinear vs
PIL in earlier stages; peak-inside 83.3%±6.7% here vs 90.0%±3.3% Stage
0.6 — pipeline difference noted, comparisons within Stage 0.9 only).

**Result: goal missed, rule rejected.** Test absent-scan alarm
47.8%±18.0% (4.78 false/10 scans, goal <1/10), confirmed-localized
72.2%±15.8%. Validation-tuned rules did not generalize (val alarm
40.6%±31.0%); absent vs present scan features overlap heavily
(heatmap peak ~0.55 vs ~0.64). Single-scan confirmation cannot fix
per-scan false alarms. Next: temporal persistence + multi-pod agreement
(real sequences/Stage 1), scan-level hard-negative mining from absent
scans, better detector. Figure `figures/stage09_dashboard.png`, raw
`results/metrics_stage09_confirmation.json`, code
`src/run_stage09_confirmation.py`. Runtime 1576 s. Lake data, not surf.
