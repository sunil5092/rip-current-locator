# Stages — what was done, in order

Every stage below is in this repository as runnable code (`src/`) plus its
measured output (`results/`). Numbers are held-out test results on the UATD
forward-looking sonar dataset (lake/shallow water, grouped-by-image splits,
thresholds chosen on validation only) unless labelled *simulated*.
Lake mannequin data is **not** surf-zone evidence — see limitations in the
[README](../README.md).

| Stage | Goal | Method | Script | Metrics | Headline result | Verdict |
|---|---|---|---|---|---|---|
| **0 v1** | First detector baseline | HistGradientBoosting on 48×48 normalized crops + gradient features, class-weighted | [`src/run_stage0.py`](../src/run_stage0.py) | [`results/metrics.json`](../results/metrics.json) | Precision 0.797, recall 0.783, **F1 0.790**, FAR 1.62%, ROC AUC 0.978; demo heatmap peak **missed** the body box (177 px from center) | Baseline kept; localization too weak |
| **0 v2** | Fix localization | v1 model + hard-negative mining (577 mined negatives), 447 positive sliding windows, context features, center-Gaussian heatmap | [`src/run_stage0_v2.py`](../src/run_stage0_v2.py) | [`results/metrics_v2.json`](../results/metrics_v2.json) | Peak-inside-box 46.7% → **56.7%**, median distance 55.9 → 30.2 px; but F1 fell 0.790 → **0.552** | Tradeoff diagnosed; recipe pieces adopted, model rejected |
| **0 v3** | Improve classification **and** localization together | SmallCNN (PyTorch, 23,585 params — see [CNN-EXPLAINED.md](CNN-EXPLAINED.md)) + same hard negatives/positive windows as v2 | [`src/run_stage0_v3.py`](../src/run_stage0_v3.py) | [`results/metrics_v3.json`](../results/metrics_v3.json) | Precision **0.810**, recall 0.783, **F1 0.797**, FAR 1.49%, ROC AUC 0.983; peak-inside-box **86.7%**, median 19.3 px | **Adopted** — best on every metric (single seed) |
| **0.5 multi-seed** | Was v3 luck? | CNN recipe re-run on 3 grouped splits (seeds 42/7/2026), *without* mined hard negatives | [`src/run_stage05_multiseed.py`](../src/run_stage05_multiseed.py) | [`results/metrics_stage05_multiseed.json`](../results/metrics_stage05_multiseed.json) | F1 0.710 ± 0.048; peak-inside-box **60.0% ± 15.3%** | v3 not yet proven stable; missing hard negatives suspected |
| **0.5 simulator** | Does multi-pod fusion help? (*simulated*) | Synthetic rip drift + 3 virtual pods + 3,000-particle filter, 40 Monte Carlo runs, bubble-dropout bursts | [`src/tracking_sim.py`](../src/tracking_sim.py) | [`results/metrics_stage05_sim.json`](../results/metrics_stage05_sim.json) | *Simulated:* 3 pods median pin error **2.1 m** (within 10 m 94% of time) vs 1 pod 7.0 m vs surface baseline 15.2 m | Design supported in simulation only |
| **0.6 multi-seed** | Restore hard negatives, retest stability | Exact v3 recipe (hard negatives re-mined per seed) × 3 seeds + flip-TTA A/B | [`src/run_stage06_multiseed_hardneg.py`](../src/run_stage06_multiseed_hardneg.py) | [`results/metrics_stage06_multiseed.json`](../results/metrics_stage06_multiseed.json) | Peak-inside-box **90.0% ± 3.3%**, median 14.8 ± 4.0 px, F1 0.744 ± 0.046, recall 0.806 ± 0.025; flip-TTA made localization worse | **Hard negatives adopted**; flip-TTA **rejected** |
| **0.7 calibration** | Stable operating point | Threshold-policy comparison on saved 0.6 models (no retraining): max-F1 vs validation FAR caps | [`src/run_stage07_calibration.py`](../src/run_stage07_calibration.py) | [`results/metrics_stage07_calibration.json`](../results/metrics_stage07_calibration.json) | Validation **FAR ≤ 2%**: precision 0.767 ± 0.046, recall 0.761 ± 0.025, **F1 0.764 ± 0.029**, test FAR 1.86% ± 0.47% | **Adopted** as operating point |
| **0.8 per-scan FAR** | Crop FAR → rescuer alarm rate? | Saved 0.6 models, FAR≤2% thr, sliding-window heatmap on 100 sampled held-out target-absent scans/seed (~3,209 windows/scan) | [`src/run_stage08_perscan_far.py`](../src/run_stage08_perscan_far.py) | [`results/metrics_stage08_perscan_far.json`](../results/metrics_stage08_perscan_far.json) | Raw false pins **6.58 ± 1.21/scan**, 90.3% of absent scans ≥1 pin; heatmap-peak alarm **23.3% ± 12.7%** | **Two-stage confirmation required** — never alarm on raw candidates |
| **0.9 confirmation** | Can single-scan confirmation cut false alarms? | Peak+support+margin rule grid-searched on validation scans only (60 absent+30 present/seed), test once | [`src/run_stage09_confirmation.py`](../src/run_stage09_confirmation.py) | [`results/metrics_stage09_confirmation.json`](../results/metrics_stage09_confirmation.json) | Test absent alarm **47.8%±18.0%** (4.78/10 scans, goal <1/10), confirmed-localized 72.2%±15.8% | **Rejected** — single-scan features overlap; need temporal/multi-pod + scan-level hard negatives |
| **1.0 persistence** | Can time + multi-pod agreement fix 0.9? (*simulated*) | Beta-binomial correlated-confirmation model from measured 0.8/0.9 single-scan rates; 2-of-3 pods agree spatially, 3-of-7 epochs | [`src/run_stage10_persistence.py`](../src/run_stage10_persistence.py) | [`results/metrics_stage10_persistence.json`](../results/metrics_stage10_persistence.json) | *Simulated:* false track **2.4–5.3%** at correlation rho=0.5 (vs 23–48% single-scan), true track **87.5%**, ~14 s latency; single-pod persistence alone fails under correlation (21% false) | **Conditionally supported** — hinges on unmeasured false-peak spatial coincidence q≤~0.2; Stage 1 must measure q and rho |
| **1.1 q proxy** | Is Stage 1.0's assumed q≤~0.2 plausible? | 3 saved 0.6 seed models as proxy pods on the same 98 absent scans none was trained on (val-or-test in all splits); q_R = P(alarming pairs' peaks within R px) | [`src/run_stage11_q_proxy.py`](../src/run_stage11_q_proxy.py) | [`results/metrics_stage11_q_proxy.json`](../results/metrics_stage11_q_proxy.json) | **q₉₆ = 0.74** (45/61 pairs, 95% CI 0.62–0.83; chance 0.04), median pair peak distance 16 px; measured 2-of-3-agree false epoch rate **29.6%** vs 36.4% single-pod mean | **Assumption fails in same-view proxy** — false peaks are clutter-driven and coincide; multi-pod voting only helps if viewpoint change decorrelates clutter. Stage 1 must measure q across angles; scan-level hard negatives / better detector are the critical path |
| **1 prep** | Real-water validation plan | Pool/lake mannequin trial protocol: ~450–550 scans, ground truth, per-scan FAR, kill/pivot gate | — (protocol doc) | — | Protocol ready; no trials run yet | Next step — needs loaner/lab sonar + facility |

## How to read this

- **F1 / precision / recall / FAR** = crop classification on held-out test crops.
- **Peak-inside-box** = fraction of 30 held-out human-body images per seed where
  the heatmap peak (the proposed pin) lands inside the ground-truth body box.
- **FAR** = false-alarm rate on negative crops. Crop FAR is not a per-scan
  rescuer alarm rate — Stage 0.8 measured it: raw pins on 90.3% of absent
  scans, heatmap-peak alarm 23.3%; track-level confirmation still required.
- Recommended system design from these results: two-stage — sensitive
  candidate detection (FAR ≤ 2% policy) → heatmap/multi-pod/temporal
  confirmation before a high-confidence pin. Never alarm on a single crop.

Full narrative: [`docs/stage0-results.md`](stage0-results.md) ·
[`docs/technical-report.md`](technical-report.md) ·
CNN details: [`docs/CNN-EXPLAINED.md`](CNN-EXPLAINED.md)
