#!/usr/bin/env python3
"""Stage 0.7: threshold stability + calibration of saved stage-0.6 models.

No retraining. For each seed (42/7/2026) the exact stage-0.6 grouped
60/20/20 split is reproduced, the saved model is loaded, and val/test
logits are recomputed on base crops. Analyses:
- operating points chosen on VALIDATION only: max-F1, FAR<=1%/2%/5%
  (lowest threshold meeting the cap = max recall under cap), fixed 0.5;
  each applied unchanged to test.
- calibration: reliability bins (10 equal-width), ECE, MCE, Brier,
  log-loss on val and test; temperature scaling fitted on val logits
  (scalar T, NLL), applied to test.
- grouped bootstrap (resample test images) 95% CIs at the recommended
  operating point.
Outputs: results/metrics_stage07_calibration.json,
figures/stage07_dashboard.png, figures/calibration_curves.png
"""
import json, sys, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve)
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage0_v3 as v3
import torch

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
SEEDS = [42, 7, 2026]
torch.set_num_threads(4)
EPS = 1e-7


@torch.no_grad()
def logits_of(model, X):
    model.eval(); outs = []
    for i in range(0, len(X), 512):
        xb = torch.from_numpy(X[i:i + 512, None].astype(np.float32))
        outs.append(model(xb).numpy())
    return np.concatenate(outs)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def thr_far_cap(y, p, cap):
    """Lowest threshold whose val FAR <= cap (max recall under cap)."""
    neg = np.sort(p[y == 0])
    k = int(np.floor(cap * len(neg)))          # allowed FPs
    if k >= len(neg):
        return 0.0
    # threshold just above the (k+1)-th largest negative score
    return float(np.nextafter(neg[len(neg) - 1 - k], 1.0))


def calib(y, p, n_bins=10):
    p = np.clip(p, EPS, 1 - EPS)
    bins = []
    ece = 0.0; mce = 0.0
    edges = np.linspace(0, 1, n_bins + 1)
    for b in range(n_bins):
        m = (p >= edges[b]) & (p < edges[b + 1] if b < n_bins - 1
                               else p <= edges[b + 1])
        if m.sum() == 0:
            bins.append(dict(lo=float(edges[b]), hi=float(edges[b + 1]),
                             n=0, mean_pred=None, frac_pos=None))
            continue
        mp, fp = float(p[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(mp - fp)
        mce = max(mce, abs(mp - fp))
        bins.append(dict(lo=float(edges[b]), hi=float(edges[b + 1]),
                         n=int(m.sum()), mean_pred=mp, frac_pos=fp))
    return dict(ece=float(ece), mce=float(mce),
                brier=float(np.mean((p - y) ** 2)),
                logloss=float(-np.mean(y * np.log(p) +
                                       (1 - y) * np.log(1 - p))),
                bins=bins)


def fit_temperature(z, y):
    """Scalar T>0 minimizing NLL of sigmoid(z/T) on validation."""
    zt = torch.tensor(z, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            zt / logT.exp(), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp().detach())


def grouped_bootstrap(y, p, thr, groups, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    stats = {k: [] for k in ["precision", "recall", "f1",
                             "false_alarm_rate"]}
    for _ in range(n_boot):
        gs = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs])
        m = v3.metrics_at(y[idx], p[idx], thr)
        for k in stats:
            stats[k].append(m[k])
    return {k: dict(mean=float(np.mean(v)),
                    ci95=[float(np.percentile(v, 2.5)),
                          float(np.percentile(v, 97.5))])
            for k, v in stats.items()}


def agg(vals):
    v = np.array(vals, float)
    return dict(mean=float(v.mean()),
                std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                values=v.tolist())


def main():
    t0 = time.time()
    records = v3.load_annotations()
    img_label = np.array([1 if any(n == "human body" for n, _ in r["objects"])
                          else 0 for r in records])
    d = np.load(RES / "cache_base_crops.npz", allow_pickle=True)
    y, groups = d["y"], d["groups"]
    X = np.load(RES / "cache_base_crop_images.npy")
    print(f"crops={len(y)} pos={int(y.sum())}", flush=True)

    policies = ["val_max_f1", "val_far_le_1pct", "val_far_le_2pct",
                "val_far_le_5pct", "fixed_0p5"]
    runs = []
    for seed in SEEDS:
        sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=seed)
        trval_idx, test_idx = next(sss.split(np.zeros(len(records)),
                                             img_label))
        sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=seed)
        tr_rel, val_rel = next(sss2.split(np.zeros(len(trval_idx)),
                                          img_label[trval_idx]))
        val_imgs = set(trval_idx[val_rel]); test_imgs = set(test_idx)
        va = np.array([g in val_imgs for g in groups])
        te = np.array([g in test_imgs for g in groups])

        model = v3.SmallCNN()
        model.load_state_dict(torch.load(
            RES / f"model_stage06_seed{seed}.pt", weights_only=True))
        z_val, z_test = logits_of(model, X[va]), logits_of(model, X[te])
        p_val, p_test = sigmoid(z_val), sigmoid(z_test)
        yv, yt = y[va], y[te]

        thrs = dict(
            val_max_f1=v3.val_threshold(yv, p_val),
            val_far_le_1pct=thr_far_cap(yv, p_val, 0.01),
            val_far_le_2pct=thr_far_cap(yv, p_val, 0.02),
            val_far_le_5pct=thr_far_cap(yv, p_val, 0.05),
            fixed_0p5=0.5)
        ops = {}
        for name, thr in thrs.items():
            ops[name] = dict(
                val=v3.metrics_at(yv, p_val, thr),
                test=v3.metrics_at(yt, p_test, thr))
        # oracle reference only (threshold picked on test; NOT deployable)
        oracle_thr = v3.val_threshold(yt, p_test)
        ops["oracle_test_max_f1"] = dict(
            val=None, test=v3.metrics_at(yt, p_test, oracle_thr))

        T = fit_temperature(z_val, yv)
        p_val_T, p_test_T = sigmoid(z_val / T), sigmoid(z_test / T)
        # threshold equivalence: max-F1 thr on calibrated val probs
        thr_T = v3.val_threshold(yv, p_val_T)
        run = dict(
            seed=seed, n_val=int(va.sum()), n_val_pos=int(yv.sum()),
            n_test=int(te.sum()), n_test_pos=int(yt.sum()),
            roc_auc_test=float(roc_auc_score(yt, p_test)),
            ap_test=float(average_precision_score(yt, p_test)),
            operating_points=ops,
            calibration=dict(
                val=calib(yv, p_val), test=calib(yt, p_test),
                temperature=T,
                val_temp_scaled=calib(yv, p_val_T),
                test_temp_scaled=calib(yt, p_test_T),
                max_f1_thr_temp_scaled=float(thr_T),
                test_at_temp_scaled_thr=v3.metrics_at(yt, p_test_T, thr_T)),
            bootstrap_far2pct=grouped_bootstrap(
                yt, p_test, thrs["val_far_le_2pct"], groups[te],
                seed=seed))
        runs.append(run)
        for name in policies:
            m = ops[name]["test"]
            print(f"seed {seed} {name}: thr={thrs[name]:.3f} "
                  f"P={m['precision']:.3f} R={m['recall']:.3f} "
                  f"F1={m['f1']:.3f} FAR={m['false_alarm_rate']*100:.2f}% "
                  f"FP={m['fp']} FN={m['fn']}", flush=True)
        c = run["calibration"]
        print(f"seed {seed} calib test ECE={c['test']['ece']:.3f} "
              f"Brier={c['test']['brier']:.3f} T={T:.2f} "
              f"ECE_T={c['test_temp_scaled']['ece']:.3f} "
              f"Brier_T={c['test_temp_scaled']['brier']:.3f}", flush=True)

    summary = {}
    for name in policies + ["oracle_test_max_f1"]:
        summary[name] = {k: agg([r["operating_points"][name]["test"][k]
                                 for r in runs])
                         for k in ["threshold", "precision", "recall",
                                   "f1", "false_alarm_rate"]}
    summary["calibration"] = {
        split: {k: agg([r["calibration"][split][k] for r in runs])
                for k in ["ece", "mce", "brier", "logloss"]}
        for split in ["val", "test", "val_temp_scaled",
                      "test_temp_scaled"]}
    summary["temperature"] = agg([r["calibration"]["temperature"]
                                  for r in runs])
    summary["roc_auc_test"] = agg([r["roc_auc_test"] for r in runs])
    summary["ap_test"] = agg([r["ap_test"] for r in runs])

    out = dict(
        stage="0.7 calibration + threshold stability (saved 0.6 models, "
              "no retraining)",
        seeds=SEEDS, runs=runs, summary=summary,
        method="Exact stage-0.6 grouped splits reproduced per seed; "
               "thresholds chosen on validation only (max-F1; FAR caps "
               "1/2/5% = lowest thr meeting cap on val; fixed 0.5); "
               "temperature scaling fitted on val logits; grouped "
               "bootstrap over test images (2000 resamples) at FAR<=2% "
               "operating point. Oracle row picks thr on test — "
               "reference only, not deployable.",
        runtime_s=round(time.time() - t0, 1))
    (RES / "metrics_stage07_calibration.json").write_text(
        json.dumps(out, indent=2))
    make_figures(out, runs)
    print(json.dumps({k: summary[k] for k in policies}, indent=1))
    print("DONE", out["runtime_s"], "s", flush=True)


def make_figures(out, runs):
    policies = ["val_max_f1", "val_far_le_1pct", "val_far_le_2pct",
                "val_far_le_5pct", "fixed_0p5"]
    labels = ["val\nmax-F1", "val\nFAR≤1%", "val\nFAR≤2%", "val\nFAR≤5%",
              "fixed\n0.5"]
    colors = ["#facc15", "#38bdf8", "#34d399", "#fb923c", "#94a3b8"]
    s = out["summary"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 6))
    fig.patch.set_facecolor("#0b1220")
    for ax in axes:
        ax.set_facecolor("#0b1220"); ax.tick_params(colors="white",
                                                   labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")
    # P/R/F1 grouped
    ax = axes[0]; x = np.arange(len(policies)); w = 0.26
    for j, (k, c) in enumerate([("precision", "#34d399"),
                                ("recall", "#38bdf8"), ("f1", "#facc15")]):
        vals = [s[p][k]["mean"] for p in policies]
        errs = [s[p][k]["std"] for p in policies]
        ax.bar(x + (j - 1) * w, vals, w, yerr=errs, capsize=3, color=c,
               label=k, error_kw=dict(ecolor="white"))
    ax.set_xticks(x, labels, color="white"); ax.set_ylim(0, 1.08)
    ax.set_title("Test P / R / F1 by threshold policy\n(mean±std, 3 seeds)",
                 color="white", fontsize=12)
    ax.legend(facecolor="#0b1220", labelcolor="white", fontsize=9)
    # FAR
    ax = axes[1]
    vals = [s[p]["false_alarm_rate"]["mean"] * 100 for p in policies]
    errs = [s[p]["false_alarm_rate"]["std"] * 100 for p in policies]
    bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=colors,
                  error_kw=dict(ecolor="white"))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.15, f"{v:.2f}%",
                ha="center", color="white", fontsize=10)
    ax.set_title("Test false-alarm rate % (lower=better)", color="white",
                 fontsize=12)
    ax.set_ylim(0, max(v + e for v, e in zip(vals, errs)) * 1.3)
    # threshold spread per seed
    ax = axes[2]
    for i, r in enumerate(runs):
        thrs = [r["operating_points"][p]["test"]["threshold"]
                for p in policies]
        ax.plot(labels, thrs, "o-", label=f"seed {r['seed']}",
                color=["#facc15", "#38bdf8", "#f472b6"][i])
    ax.set_title("Chosen threshold per seed\n(spread = instability)",
                 color="white", fontsize=12)
    ax.set_ylim(0, 1.02)
    ax.legend(facecolor="#0b1220", labelcolor="white", fontsize=9)
    # ECE raw vs temp-scaled
    ax = axes[3]
    cal = s["calibration"]
    cats = ["val", "test", "val\ntemp-scaled", "test\ntemp-scaled"]
    vals = [cal[k]["ece"]["mean"] for k in
            ["val", "test", "val_temp_scaled", "test_temp_scaled"]]
    errs = [cal[k]["ece"]["std"] for k in
            ["val", "test", "val_temp_scaled", "test_temp_scaled"]]
    bars = ax.bar(cats, vals, yerr=errs, capsize=4,
                  color=["#94a3b8", "#fb923c", "#38bdf8", "#34d399"],
                  error_kw=dict(ecolor="white"))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.008, f"{v:.3f}",
                ha="center", color="white", fontsize=10)
    ax.set_title(f"Calibration ECE (lower=better)\n"
                 f"T={s['temperature']['mean']:.2f}±"
                 f"{s['temperature']['std']:.2f}", color="white",
                 fontsize=12)
    ax.set_ylim(0, max(v + e for v, e in zip(vals, errs)) * 1.35)
    fig.suptitle("Stage 0.7 — threshold policy decides precision/FAR "
                 "stability (saved 0.6 models, no retraining)",
                 color="white", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.01, "Thresholds chosen on validation only; test crops "
                        "flip-augmented positives. Lake mannequin sonar, "
                        "not surf.", ha="center", color="#94a3b8",
             fontsize=10)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(FIG / "stage07_dashboard.png", dpi=130,
                facecolor=fig.get_facecolor())
    plt.close(fig)

    # reliability curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    fig.patch.set_facecolor("#0b1220")
    for ax, split, title in [
            (axes[0], "test", "Test reliability — raw"),
            (axes[1], "test_temp_scaled",
             "Test reliability — temperature-scaled (T from val)")]:
        ax.set_facecolor("#0b1220"); ax.tick_params(colors="white")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.plot([0, 1], [0, 1], "--", color="#64748b", label="perfect")
        for i, r in enumerate(runs):
            bins = [b for b in r["calibration"][split]["bins"]
                    if b["n"] >= 10]
            ax.plot([b["mean_pred"] for b in bins],
                    [b["frac_pos"] for b in bins], "o-",
                    color=["#facc15", "#38bdf8", "#f472b6"][i],
                    label=f"seed {r['seed']} "
                          f"(ECE {r['calibration'][split]['ece']:.3f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("mean predicted probability", color="white")
        ax.set_title(title, color="white", fontsize=12)
        ax.legend(facecolor="#0b1220", labelcolor="white", fontsize=9)
    axes[0].set_ylabel("observed fraction positive", color="white")
    fig.suptitle("Stage 0.7 calibration curves (bins with n≥10)",
                 color="white", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "calibration_curves.png", dpi=130,
                facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
