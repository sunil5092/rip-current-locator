# Rip-Current Locator

**Portable multi-pod sonar research to locate a submerged rip-current victim — Stage 0 software proof.**

When a swimmer is pulled out by a rip current and submerges, they become invisible to eyes, cameras, and drones. This project explores a portable system whose only job is to **detect and continuously locate** that submerged person in breaking surf, so human rescuers can go straight to a live GPS pin. Rescue itself stays with humans and existing craft.

Proposed system: 2–3 floating sonar pods deployed near the last-seen point and predicted rip path, sonar heads below the aerated bubble layer, motion-corrected (GPS/compass/IMU/depth), with AI detection fused across pods and time into a probability heatmap and live pin with depth, drift, and confidence.

> Status: research concept + Stage 0 software proof on open lake sonar data. **Not a built or validated rescue product.** No surf-zone performance is claimed.

## Stages at a glance

Full table with scripts/metrics/verdicts: [`docs/STAGES.md`](docs/STAGES.md) ·
CNN architecture + training explained: [`docs/CNN-EXPLAINED.md`](docs/CNN-EXPLAINED.md) ·
Solution-first reliability roadmap (multimodal fusion hypothesis, gates, kill criteria): [`docs/SOLUTION-ROADMAP.md`](docs/SOLUTION-ROADMAP.md)

| Stage | What | Headline result | Verdict |
|---|---|---|---|
| 0 v1 | Gradient-boosting baseline | F1 0.790, heatmap pin missed | Baseline |
| 0 v2 | + hard-negative mining | Pin 56.7% in box, F1 0.552 | Tradeoff found |
| 0 v3 | SmallCNN detector | F1 0.797, pin 86.7% in box | Adopted |
| 0.5 | Multi-seed check + tracking simulator | Pin 60.0%±15.3% w/o hard negatives; sim 3-pod pin error 2.1 m | Stability warning |
| 0.6 | Hard negatives × 3 seeds | **Pin 90.0%±3.3% in box** | Adopted (flip-TTA rejected) |
| 0.7 | Calibration / threshold policy | **F1 0.764±0.029 at FAR ≤ 2%** | Operating point adopted |
| 0.8 | Per-scan false alarms (absent scans) | Raw pins 6.58/scan; heatmap-peak alarm 23.3% | Two-stage confirmation required |
| 0.9 | Single-scan confirmation policy | Absent alarm 47.8%, confirmed-localized 72.2% | **Rejected** — need temporal/multi-pod confirmation |
| 1.0 | Persistence + multi-pod agreement (*simulated*) | False track 2.4–5.3%, true 87.5% if false peaks rarely coincide | Conditionally supported — measure q/rho in Stage 1 |
| 1.1 | False-peak coincidence q proxy (3 seed models, same 98 never-trained absent scans) | **q₉₆ = 0.74** (chance 0.04); 2-of-3 agree false epoch 29.6% | **q≤0.2 assumption fails same-view** — false peaks are clutter-driven; viewpoint decorrelation unproven, better detector critical |
| 1.2 | Scan-level hard negatives + fine-tune (seed 7 pilot) | Absent alarm 48%→0% **but present alarm 83%→0%**; peak-inside 23→25/30 | **Not adopted** — threshold artifact, peak AUC fell 0.64→0.61; tune peak thr on validation scans |
| 1.3 | Validation-tuned heatmap-peak threshold (fair test of 1.2, seed 7) | At 10% val absent cap: test absent alarm 11% baseline vs 7% fine-tuned, but confirmed-localized **0/30 both**; peak AUC val 0.59 vs 0.49 (chance) | **Not adopted** — gate passed vacuously; heatmap peak is too weak a scan score single-scan, support/max-window separate better |
| 1.4 | Composite scan score (logistic on peak/support/max-window/etc, 3 seeds) | Test AUC **0.822** vs heatmap peak 0.670; absent alarm 11.0%±3.0%, confirmed-localized **43.3%±3.3%** vs peak 1.1% | **Gate failed narrowly** (≤10% / ≥50%) — not standalone; candidate input to temporal/multimodal confirmation |
| 1.5 | Temporal persistence on 1.4 composite (bootstrap sequences, correlation stress rho) | Mean-logit over 7 epochs (~14 s): at rho=0.5 test absent-sequence alarm **8.4%±1.0%**, confirmed-localized **81.9%±6.5%** (single-scan 11.0% / 43.3%); at rho=0.7 false rises to 13.9% | **Gate PASSED at rho=0.5** (≤10% / ≥50%) — adopted as confirmation-layer candidate; bootstrap stills, real rho unmeasured, pool trials must measure it |
| 1.6 | EM confirmation feasibility (physics calc, seawater) | Gate failed all 3 checks: no frequency gives <40 dB two-way @10 m **and** ≤3 m resolution; signal at 3 m only 0.027%; body K=-0.43 vs bubble cloud K=-0.50 (inseparable) | **Not adopted** as remote confirmation — EM only as close-range (<~2 m) fixed-geometry gate (1974 Army detector family); see [docs/stage16-em-feasibility.md](docs/stage16-em-feasibility.md) |
| 1.7 | Pressure/hydrophone confirmation feasibility (physics calc, surf) | Gate failed all 3 checks: passive sound absent for silent victim; body pressure disturbance −78 dB vs wave pressure at 3 m (−40 dB only inside ~0.3 m); victim bubbles same mechanism/band as surf bubbles, ~25–1000× less air | **Not adopted** as remote confirmation — hydrophone only as surf-noise gating/environment sensor (hypothesis); see [docs/stage17-pressure-hydrophone-feasibility.md](docs/stage17-pressure-hydrophone-feasibility.md) |
| 1 prep | Pool/lake trial protocol | Protocol ready, trials not yet run | Next step |

## Stage 0 results (measured, held-out)

Dataset: UATD forward-looking sonar (Tritech Gemini, lake/shallow water), 1,600 images, 149 containing a human body. Grouped-by-image splits, thresholds chosen on validation only, 3 seeds for headline numbers.

| Metric | Result |
|---|---|
| Precision | 0.767 ± 0.046 |
| Recall | 0.761 ± 0.025 |
| F1 | **0.764 ± 0.029** (validation false-alarm cap ≤ 2%) |
| False-alarm rate | 1.86% ± 0.47% |
| Heatmap peak inside ground-truth box | **90.0% ± 3.3%** (30 held-out human images/seed) |
| Median peak-to-center distance | 14.8 ± 4.0 px |

Key findings:
- Hard-negative mining is essential: without it, localization fell to 60.0% ± 15.3%; with it, 90.0% ± 3.3%.
- A validation false-alarm cap (≤2%) stabilizes the operating point better than max-F1 thresholding.
- Recommended design is two-stage: sensitive candidate detection → heatmap/multi-pod/temporal confirmation before a high-confidence pin. Never alarm rescuers on a single detection.

Tracking simulator (illustrative assumptions, not ocean measurements): 3 pods → median pin error 2.1 m, within 10 m 94% of the time; 1 pod → 7.0 m; surface-search baseline → 15.2 m with a far larger search area.

Full methods, ablations, and error analysis: [`docs/technical-report.md`](docs/technical-report.md) and [`docs/stage0-results.md`](docs/stage0-results.md). Raw metrics: [`results/`](results/).

## Honest limitations

- Lake/shallow-water mannequin sonar ≠ surf-zone swimmer: no breaking waves, bubble clouds, rip drift, or victim motion in this data.
- Crop classification + heatmap localization ≠ full-frame operational detection; per-scan/track-level false-alarm rate still must be measured.
- Near-duplicate frames may inflate metrics; localization sample is 30 images/seed.
- Simulator outputs depend on stated assumptions (detection probability, bubble dropouts, GPS/bearing noise).

## Roadmap

1. **Stage 0 (done):** detector + heatmap + tracking simulator in software (~$0, open data).
2. **Stage 1 (protocol ready):** pool/lake mannequin trials with borrowed/loaner sonar — detection range, time-to-detect, pin error vs ground truth, per-scan false alarms. See [`docs/stage1-pool-lake-protocol.md`](docs/stage1-pool-lake-protocol.md).
3. **Stage 2:** one motion-corrected pod in waves.
4. **Stage 3:** three pods, controlled surf trials with lifeguard partners.
5. **Stage 4:** custom sonar array only after data shows which frequency/waveform survives bubble clouds.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
curl -L -o data/UATD_Test_1.zip https://ndownloader.figshare.com/files/37857276
curl -L -o data/UATD_Test_2.zip https://ndownloader.figshare.com/files/37857279
.venv/bin/python src/run_stage0.py        # v1 baseline
.venv/bin/python src/run_stage0_v3.py     # CNN detector
.venv/bin/python src/tracking_sim.py      # multi-pod tracking simulator
```

Data: UATD, figshare article 21331143 (https://doi.org/10.6084/m9.figshare.21331143); Xie et al., *Scientific Data* 2022, https://doi.org/10.1038/s41597-022-01854-w. The figshare record lists no explicit dataset license — check before redistribution. Dataset, trained model binaries, and figure/video files are **not** included in this repository; figures regenerate via the scripts in `src/`.

## Author

Sunil Kumar Mekalaboina — independent researcher (MS computer science), Cape Girardeau, Missouri.
Contact: sunilkumarmekalaboina@gmail.com

Seeking: technical feedback, mentorship/collaboration, sonar equipment access for Stage 1 trials, lifeguard trial partners, and paid research roles / funded PhD pathways in sonar, underwater robotics, or coastal sensing.
