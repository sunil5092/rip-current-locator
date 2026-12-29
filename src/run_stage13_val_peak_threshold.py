#!/usr/bin/env python3
"""Stage 1.3: fair heatmap-peak threshold test of the Stage 1.2 fine-tune.

Stage 1.2 was NOT adopted because its absent-alarm 48% -> 0% came with
present alarm 83% -> 0% at each model's FAR<=2% *crop* threshold: the
fine-tune shifted the heatmap-peak scale down, so comparing both models at
crop thresholds was not a fair scan-level comparison. This stage asks the
question Stage 1.2 left open, with the threshold tuned where it should be:

  If each model's heatmap-peak threshold is chosen on VALIDATION scans
  only, does the fine-tuned model beat the baseline on held-out test scans?

Protocol (seed 7 only -- the only seed with a fine-tuned model; extending
mining+fine-tuning to seeds 42/2026 is justified only if this fair test
passes, see gate below):
- Exact Stage 0.6 seed-7 grouped 60/20/20 split.
- Scan features for BOTH models (baseline Stage 0.6 seed 7, fine-tuned
  Stage 1.2 seed 7) on identical scans/crops: validation 100 sampled
  absent + all present; test = the SAME 100 absent + 30 present scans as
  Stage 1.2 (recomputed for richer features; heatmap peaks cross-checked
  against Stage 1.2's stored per-scan values).
- Features: heatmap_peak, peak_margin (peak - heatmap median), support
  (#windows >= model's FAR<=2% crop thr within 96 px of peak),
  max_window_prob, peak_inside, peak_dist_px.
- Policies tuned on VALIDATION only, evaluated once on test:
  PRIMARY: peak threshold per model = smallest threshold capping
    validation absent-scan alarm at <=10% (the <1 false pin / 10 scans
    goal). Sensitivity caps 20% and 30% reported the same way.
  SECONDARY: confirmation rule (peak_thr AND support_min AND margin_min)
    grid-searched on validation to maximize
    confirmed_localized - 2 * absent_alarm (Stage 0.9 objective).
  Score AUCs (present vs absent) on validation and test for peak, margin,
    support, max_window_prob.
- Paired bootstrap (10,000 resamples over test scans, fixed seed) for the
  fine-tuned-minus-baseline deltas at the primary operating point.

Predeclared gate: extend scan-level hard-negative mining to seeds 42/2026
only if, at the primary 10%-cap operating point, fine-tuned test absent
alarm <= baseline test absent alarm AND fine-tuned test confirmed-localized
(alarm AND peak inside body box) >= baseline - 3.3 pp (one of 30 scans).
Otherwise the fine-tune is rejected for good and the next step is a better
detector / full-frame model, not more threshold tuning.

Lake/shallow-water mannequin clutter, not surf/bubbles. Present n=30/split,
so confirmed-localized moves in 3.3 pp steps; near-duplicate frames may
correlate scans. Checkpointed per scan; safe to resume.
"""
import json, sys, time, zipfile
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedShuffleSplit
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage0_v3 as v3
import run_stage08_perscan_far as s08
import run_stage09_confirmation as s09
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
SEED = 7
CAPS = [0.10, 0.20, 0.30]
torch.set_num_threads(4)


def predict_batched(model, X, bs=128):
    return np.concatenate([s08.predict_fast(model, X[i:i + bs])
                           for i in range(0, len(X), bs)])


def scan_features(img, model, crop_thr, gt):
    coords, crops = s09.fast_crops(img)
    probs = predict_batched(model, crops)
    heat, peak = s08.fast_heat(img, coords, probs)
    centers = np.array([[(c[0] + c[2]) / 2, (c[1] + c[3]) / 2] for c in coords])
    dist = np.hypot(centers[:, 0] - peak[0], centers[:, 1] - peak[1])
    return dict(
        heatmap_peak=float(heat.max()),
        peak_margin=float(heat.max() - np.median(heat)),
        support=int(((probs >= crop_thr) & (dist <= 96)).sum()),
        max_window_prob=float(probs.max()),
        peak_xy=[int(peak[0]), int(peak[1])],
        peak_inside=(bool(any(b[0] <= peak[0] <= b[2] and b[1] <= peak[1] <= b[3]
                              for b in gt)) if gt else None),
        peak_dist_px=(float(min(np.hypot(peak[0] - (b[0] + b[2]) / 2,
                                         peak[1] - (b[1] + b[3]) / 2)
                                for b in gt)) if gt else None))


def thr_for_cap(absent_peaks, cap):
    """Smallest threshold with absent alarm (peak >= thr) <= cap."""
    peaks = np.sort(np.asarray(absent_peaks, float))[::-1]  # descending
    k = int(np.floor(cap * len(peaks)))  # max allowed alarms
    if k >= len(peaks):
        return 0.0
    # threshold just above the (k+1)-th largest peak allows <= k alarms
    return float(np.nextafter(peaks[k], np.inf))


def eval_peak_thr(absent, present, thr):
    fa = float(np.mean([f["heatmap_peak"] >= thr for f in absent]))
    det = float(np.mean([f["heatmap_peak"] >= thr for f in present]))
    loc = float(np.mean([f["heatmap_peak"] >= thr and f["peak_inside"]
                         for f in present]))
    return dict(absent_alarm_rate=fa, absent_alarm_k=int(round(fa * len(absent))),
                present_alarm_rate=det, confirmed_localized_rate=loc,
                confirmed_localized_k=int(round(loc * len(present))))


def eval_rule(absent, present, rule):
    def conf(f):
        return (f["heatmap_peak"] >= rule["peak_thr"]
                and f["support"] >= rule["support_min"]
                and f["peak_margin"] >= rule["margin_min"])
    fa = float(np.mean([conf(f) for f in absent]))
    loc = float(np.mean([conf(f) and f["peak_inside"] for f in present]))
    det = float(np.mean([conf(f) for f in present]))
    return dict(absent_alarm_rate=fa, present_alarm_rate=det,
                confirmed_localized_rate=loc)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, c - h)), float(min(1, c + h))]


def main():
    t0 = time.time()
    records = v3.load_annotations()
    zcache = {z: zipfile.ZipFile(DATA / z)
              for z in ["UATD_Test_1.zip", "UATD_Test_2.zip"]}
    lab = np.array([1 if any(n == "human body" for n, _ in r["objects"]) else 0
                    for r in records])
    sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=SEED)
    trval, test = next(sss.split(np.zeros(len(records)), lab))
    sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=SEED)
    tr_rel, val_rel = next(sss2.split(np.zeros(len(trval)), lab[trval]))
    val_imgs, test_imgs = set(trval[val_rel]), set(test)
    d = np.load(RES / "cache_base_crops.npz", allow_pickle=True)
    y, groups = d["y"], d["groups"]
    X = np.load(RES / "cache_base_crop_images.npy")
    va = np.array([g in val_imgs for g in groups])

    models, crop_thr = {}, {}
    for name, fname in [("baseline_stage06", f"model_stage06_seed{SEED}.pt"),
                        ("finetuned_stage12", f"model_stage12_seed{SEED}.pt")]:
        m = v3.SmallCNN()
        m.load_state_dict(torch.load(RES / fname, weights_only=True))
        m.eval(); m = m.to(memory_format=torch.channels_last)
        models[name] = m
        crop_thr[name] = s08.thr_far_cap(y[va], predict_batched(m, X[va]), 0.02)
    print("crop thr", crop_thr, flush=True)

    def sample_absent(imgs, rng_seed, n=100):
        absent_all = [i for i in sorted(imgs) if lab[i] == 0]
        return sorted(np.random.default_rng(rng_seed).choice(
            absent_all, size=min(n, len(absent_all)), replace=False).tolist())

    plan = {  # test absent sample identical to Stage 1.2 (rng seed = SEED)
        "val_absent": sample_absent(val_imgs, SEED + 1301),
        "val_present": [i for i in sorted(val_imgs) if lab[i] == 1],
        "test_absent": sample_absent(test_imgs, SEED),
        "test_present": [i for i in sorted(test_imgs) if lab[i] == 1],
    }
    print({k: len(v) for k, v in plan.items()}, flush=True)

    ckpt_path = RES / "stage13_checkpoint.json"
    feats = (json.loads(ckpt_path.read_text()) if ckpt_path.exists()
             else {name: {k: [] for k in plan} for name in models})
    done = {(k, f["image"]) for k in plan
            for f in feats["baseline_stage06"][k]}
    print(f"resume: {len(done)} scans done", flush=True)
    total = sum(len(v) for v in plan.values())
    n_done = len(done)
    for split, idxs in plan.items():
        for i in idxs:
            rec = records[i]
            if (split, rec["image"]) in done:
                continue
            img = v3.read_image(rec, zcache)
            gt = [b for nm, b in rec["objects"] if nm == "human body"]
            for name, m in models.items():
                f = scan_features(img, m, crop_thr[name], gt)
                f["image"] = rec["image"]
                feats[name][split].append(f)
            n_done += 1
            if n_done % 10 == 0:
                ckpt_path.write_text(json.dumps(feats))
                print(f"{n_done}/{total} t={time.time()-t0:.0f}s", flush=True)
    ckpt_path.write_text(json.dumps(feats))

    # sanity: recomputed test heatmap peaks vs Stage 1.2 stored values
    s12 = json.loads((RES / "metrics_stage12_scan_hardneg.json").read_text())
    cross = {}
    for name in models:
        stored = {s["image"]: s["heatmap_peak"]
                  for s in s12["per_scan"][name]}
        diffs = [abs(f["heatmap_peak"] - stored[f["image"]])
                 for split in ["test_absent", "test_present"]
                 for f in feats[name][split] if f["image"] in stored]
        cross[name] = dict(n_compared=len(diffs),
                           max_abs_diff=float(max(diffs)) if diffs else None)
    print("cross-check vs stage12", cross, flush=True)

    results = {}
    for name in models:
        va_, vp = feats[name]["val_absent"], feats[name]["val_present"]
        ta, tp = feats[name]["test_absent"], feats[name]["test_present"]
        entry = dict(crop_thr_far2=float(crop_thr[name]),
                     n=dict(val_absent=len(va_), val_present=len(vp),
                            test_absent=len(ta), test_present=len(tp)),
                     peak_inside_rate_test=float(np.mean(
                         [f["peak_inside"] for f in tp])),
                     median_peak_dist_px_test=float(np.median(
                         [f["peak_dist_px"] for f in tp])),
                     auc={}, caps={})
        for score in ["heatmap_peak", "peak_margin", "support",
                      "max_window_prob"]:
            entry["auc"][score] = dict(
                val=float(roc_auc_score([0] * len(va_) + [1] * len(vp),
                                        [f[score] for f in va_ + vp])),
                test=float(roc_auc_score([0] * len(ta) + [1] * len(tp),
                                         [f[score] for f in ta + tp])))
        for cap in CAPS:
            thr = thr_for_cap([f["heatmap_peak"] for f in va_], cap)
            entry["caps"][f"cap_{int(cap*100)}pct"] = dict(
                peak_thr=float(thr),
                val=eval_peak_thr(va_, vp, thr),
                test=eval_peak_thr(ta, tp, thr))
        # secondary confirmation rule, validation grid search (Stage 0.9 obj)
        best = None
        for peak_thr in np.arange(0.05, 0.951, 0.05):
            for sup in [0, 1, 2, 3, 5, 8, 12, 20]:
                for marg in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]:
                    rule = dict(peak_thr=float(round(peak_thr, 2)),
                                support_min=int(sup), margin_min=float(marg))
                    e = eval_rule(va_, vp, rule)
                    score = (e["confirmed_localized_rate"]
                             - 2 * e["absent_alarm_rate"],
                             -e["absent_alarm_rate"],
                             e["confirmed_localized_rate"])
                    if best is None or score > best[0]:
                        best = (score, rule, e)
        _, rule, val_e = best
        entry["confirmation_rule"] = dict(
            rule=rule, val=val_e, test=eval_rule(ta, tp, rule))
        results[name] = entry
        print(name, json.dumps({k: entry[k] for k in
                                ["auc", "caps", "confirmation_rule"]},
                               indent=1), flush=True)

    b = results["baseline_stage06"]["caps"]["cap_10pct"]
    f_ = results["finetuned_stage12"]["caps"]["cap_10pct"]
    # paired bootstrap over test scans at primary operating point
    rng = np.random.default_rng(1307)
    ta_b = feats["baseline_stage06"]["test_absent"]
    ta_f = feats["finetuned_stage12"]["test_absent"]
    tp_b = feats["baseline_stage06"]["test_present"]
    tp_f = feats["finetuned_stage12"]["test_present"]
    assert [s["image"] for s in ta_b] == [s["image"] for s in ta_f]
    assert [s["image"] for s in tp_b] == [s["image"] for s in tp_f]
    d_abs, d_loc = [], []
    for _ in range(10000):
        ia = rng.integers(0, len(ta_b), len(ta_b))
        ip = rng.integers(0, len(tp_b), len(tp_b))
        d_abs.append(np.mean([ta_f[j]["heatmap_peak"] >= f_["peak_thr"]
                              for j in ia])
                     - np.mean([ta_b[j]["heatmap_peak"] >= b["peak_thr"]
                                for j in ia]))
        d_loc.append(np.mean([tp_f[j]["heatmap_peak"] >= f_["peak_thr"]
                              and tp_f[j]["peak_inside"] for j in ip])
                     - np.mean([tp_b[j]["heatmap_peak"] >= b["peak_thr"]
                                and tp_b[j]["peak_inside"] for j in ip]))
    boot = dict(
        delta_absent_alarm_pp=dict(
            point=round(100 * (f_["test"]["absent_alarm_rate"]
                               - b["test"]["absent_alarm_rate"]), 2),
            ci95_pp=[round(100 * float(np.percentile(d_abs, q)), 2)
                     for q in (2.5, 97.5)]),
        delta_confirmed_localized_pp=dict(
            point=round(100 * (f_["test"]["confirmed_localized_rate"]
                               - b["test"]["confirmed_localized_rate"]), 2),
            ci95_pp=[round(100 * float(np.percentile(d_loc, q)), 2)
                     for q in (2.5, 97.5)]))
    gate = bool(f_["test"]["absent_alarm_rate"] <= b["test"]["absent_alarm_rate"]
                and f_["test"]["confirmed_localized_rate"]
                >= b["test"]["confirmed_localized_rate"] - 1 / 30)
    degenerate = (b["test"]["confirmed_localized_rate"] == 0
                  and f_["test"]["confirmed_localized_rate"] == 0)
    verdict = (
        "Gate passed VACUOUSLY and is inadequate (same failure mode as "
        "Stage 1.2's gate): at the 10% validation absent cap BOTH models "
        "confirm-localize 0/30 test present scans, so 'no worse than "
        "baseline' carries no information. NOT adopted, do not extend "
        "mining on this evidence. Real finding: heatmap peak is a weak "
        "scan-level score (validation AUC near chance for the fine-tune) "
        "and cannot meet <1 false pin/10 scans while detecting anyone "
        "single-scan; support/max-window scores separate better. Next: "
        "better scan score / detector, not peak-threshold tuning."
        if degenerate else
        "Gate PASSED: at validation-tuned peak thresholds (10% val absent "
        "cap) the fine-tune is no worse on test absent alarm and keeps "
        "confirmed-localized within one scan of baseline; extend mining to "
        "seeds 42/2026 next." if gate else
        "Gate FAILED: at validation-tuned peak thresholds (10% val absent "
        "cap) the Stage 1.2 fine-tune does not beat the baseline on held-out "
        "test scans, so its Stage 1.2 absent-alarm drop was a threshold "
        "artifact. Do not extend mining to other seeds; next is a better "
        "detector (full-frame / stronger backbone), not threshold tuning.")
    out = dict(
        stage="1.3 validation-tuned heatmap-peak threshold: fair test of "
              "Stage 1.2 fine-tune (seed 7)",
        method=("Baseline Stage 0.6 seed-7 vs fine-tuned Stage 1.2 seed-7, "
                "identical scans/crops. Peak threshold per model chosen on "
                "validation scans only (100 absent sampled + all present) "
                "capping val absent alarm at 10% (primary; 20/30% "
                "sensitivity); test once on Stage 1.2's 100 absent + 30 "
                "present scans. Secondary confirmation rule grid-searched "
                "on validation (Stage 0.9 objective). Paired bootstrap "
                "10k over test scans."),
        limits=("Seed 7 only (only fine-tuned model exists); present n=30 "
                "per split (3.3pp steps); lake clutter, not surf/bubbles; "
                "near-duplicate frames may correlate scans; validation "
                "scans also used for early stopping/crop threshold."),
        gate=("extend mining to seeds 42/2026 iff at 10% cap fine-tuned "
              "test absent alarm <= baseline AND confirmed-localized "
              ">= baseline - 3.3pp"),
        gate_passed=gate, degenerate_primary=bool(degenerate),
        adopted=False, seed=SEED,
        cross_check_vs_stage12=cross,
        primary_cap_10pct=dict(baseline=b, finetuned=f_,
                               bootstrap_delta_finetuned_minus_baseline=boot,
                               wilson95=dict(
                                   baseline_absent=wilson(
                                       b["test"]["absent_alarm_k"],
                                       len(ta_b)),
                                   finetuned_absent=wilson(
                                       f_["test"]["absent_alarm_k"],
                                       len(ta_f)),
                                   baseline_localized=wilson(
                                       b["test"]["confirmed_localized_k"],
                                       len(tp_b)),
                                   finetuned_localized=wilson(
                                       f_["test"]["confirmed_localized_k"],
                                       len(tp_f)))),
        models=results, per_scan=feats,
        verdict=verdict, runtime_s=round(time.time() - t0, 1),
        runtime_note="full scan-feature computation took 772s on first run; "
                     "runtime_s is the checkpoint-resumed rerun that added "
                     "the degeneracy check to the verdict")
    (RES / "metrics_stage13_val_peak_threshold.json").write_text(
        json.dumps(out, indent=2))
    print(json.dumps(dict(gate_passed=gate, primary=out["primary_cap_10pct"],
                          verdict=verdict), indent=1), flush=True)

    # ---- dashboard (visual-first) ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    labels = ["baseline\nStage 0.6", "fine-tuned\nStage 1.2"]
    colors = ["#c0392b", "#2471a3"]
    panels = [("Test absent-scan alarm %\n(val-tuned thr, 10% cap; lower better)",
               [100 * b["test"]["absent_alarm_rate"],
                100 * f_["test"]["absent_alarm_rate"]], 10),
              ("Test confirmed-localized %\n(alarm + peak in box; higher better)",
               [100 * b["test"]["confirmed_localized_rate"],
                100 * f_["test"]["confirmed_localized_rate"]], None)]
    for ax, (title, vals, goal) in zip(axes[:2], panels):
        bars = ax.bar(labels, vals, color=colors)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.0f}%",
                    ha="center", va="bottom", fontweight="bold")
        if goal is not None:
            ax.axhline(goal, color="green", ls="--", label="goal <10%")
            ax.legend(fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.3 + 5 if goal is not None else 105)
    ax = axes[2]
    for name, color in zip(models, colors):
        ta, tp = feats[name]["test_absent"], feats[name]["test_present"]
        yy = [0] * len(ta) + [1] * len(tp)
        ss = [s["heatmap_peak"] for s in ta + tp]
        fpr, tpr, _ = roc_curve(yy, ss)
        auc = results[name]["auc"]["heatmap_peak"]["test"]
        ax.plot(100 * fpr, 100 * tpr, color=color,
                label=f"{name} AUC {auc:.2f}")
    ax.plot([0, 100], [0, 100], color="gray", ls=":")
    ax.set_xlabel("test absent alarm %")
    ax.set_ylabel("test present alarm %")
    ax.set_title("Heatmap-peak ROC (test, descriptive)", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("Stage 1.3 — validation-tuned peak threshold, seed 7 "
                 "(lake clutter, not surf)\n"
                 f"gate {'passed VACUOUSLY (both 0% localized) — NOT adopted' if degenerate else ('PASSED' if gate else 'FAILED')}: absent alarm "
                 f"{boot['delta_absent_alarm_pp']['point']:+.0f}pp, "
                 f"confirmed-localized "
                 f"{boot['delta_confirmed_localized_pp']['point']:+.0f}pp "
                 "(fine-tuned minus baseline)")
    fig.tight_layout()
    fig.savefig(FIG / "stage13_dashboard.png", dpi=130)
    print("dashboard saved; DONE", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
