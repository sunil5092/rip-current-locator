#!/usr/bin/env python3
"""Stage 0.8: per-scan false-alarm evaluation (target-absent images).

Saved Stage 0.6 models, no retraining. For each seed (42/7/2026) reproduce
the exact grouped 60/20/20 split, choose the FAR<=2% threshold on VALIDATION
crops only (Stage 0.7 policy), then run the full sliding-window + center-
Gaussian heatmap pipeline on held-out TEST images containing NO human body.

Per target-absent scan we record:
- n_windows, raw windows >= threshold
- clustered false pins: greedy NMS (IoU>0.3) over windows >= threshold
- heatmap peak value; scan alarm if peak >= threshold
- max window probability
This converts crop-level FAR into the operationally relevant unit:
false pins per scan. Target-present scans are NOT re-scored here
(localization already measured in Stage 0.6); a scan with no body should
produce zero pins, so every pin/alarm below is false by construction.

Limits: UATD lake/shallow-water clutter (tyres, cages, planes, ROVs,
background), not surf/bubbles/rocks/seaweed; near-duplicate frames may
correlate scans; threshold tuned on crops, applied to heatmap peak as-is.
"""
import json, sys, time, zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage0_v3 as v3
import run_stage06_multiseed_hardneg as s06
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
SEEDS = [42, 7, 2026]
MAX_SCANS_PER_SEED = 100  # deterministic random sample of absent test scans (CPU-bound: ~2.5k windows/scan)
torch.set_num_threads(4)


def thr_far_cap(y, p, cap=0.02):
    neg = np.sort(p[y == 0])
    k = int(np.floor(cap * len(neg)))
    if k >= len(neg):
        return 0.0
    return float(np.nextafter(neg[len(neg) - 1 - k], 1.0))


@torch.no_grad()
def predict_fast(model, X):
    """Same SmallCNN, channels-last layout for CPU speed (probs unchanged
    up to float rounding; validated against v3.predict)."""
    model.eval()
    xb = torch.from_numpy(X[:, None].astype(np.float32)).to(
        memory_format=torch.channels_last)
    return torch.sigmoid(model(xb)).numpy()


def clustered_pins(coords, probs, thr, iou_thr=0.3):
    idx = [j for j in range(len(coords)) if probs[j] >= thr]
    idx.sort(key=lambda j: -probs[j])
    kept = []
    for j in idx:
        if any(v3.iou(coords[j], coords[k]) > iou_thr for k in kept):
            continue
        kept.append(j)
    return kept


def fast_heat(img, coords, probs):
    """Vectorized equivalent of s06.heatmap center-Gaussian splat.

    Same windows/probs/grid (8px cells); Gaussian splat done by FFT
    convolution per scale instead of per-window Python loops, normalized
    by the convolved splat count exactly as s06.heatmap does.
    """
    from scipy.signal import fftconvolve
    H, W = img.height // 8, img.width // 8
    heat = np.zeros((H, W), np.float64)
    count = np.zeros((H, W), np.float64)
    by_scale = {}
    for c, p in zip(coords, probs):
        by_scale.setdefault((c[2] - c[0], c[3] - c[1]), []).append((c, p))
    for (w, h), items in by_scale.items():
        sig = max(w, h) / 32.0
        r = int(sig * 2) + 1
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        kern = np.exp(-(xx ** 2 + yy ** 2) / (2 * sig * sig))
        grid_p = np.zeros((H, W)); grid_c = np.zeros((H, W))
        for c, p in items:
            cx, cy = int((c[0] + c[2]) / 16.0), int((c[1] + c[3]) / 16.0)
            if 0 <= cy < H and 0 <= cx < W:
                grid_p[cy, cx] += p; grid_c[cy, cx] += 1
        heat += fftconvolve(grid_p, kern, mode="same")
        count += fftconvolve(grid_c, kern, mode="same")
    heat = (heat / np.maximum(count, 1e-6)).astype(np.float32)
    peak = np.unravel_index(np.argmax(heat), heat.shape)
    return heat, (peak[1] * 8 + 4, peak[0] * 8 + 4)


def scan_image(img, model, thr):
    coords = v3.windows_for(img)
    crops, ok = [], []
    for j, c in enumerate(coords):
        a = v3.crop_img(img, c)
        if a is not None:
            crops.append(a); ok.append(j)
    probs = predict_fast(model, np.array(crops))
    ok_coords = [coords[j] for j in ok]
    heat, peak = fast_heat(img, ok_coords, probs)
    pins = clustered_pins(ok_coords, probs, thr)
    return dict(
        n_windows=int(len(ok_coords)),
        raw_windows_over_thr=int((probs >= thr).sum()),
        false_pins=int(len(pins)),
        pin_probs=[round(float(probs[j]), 4) for j in pins],
        pin_boxes=[list(map(int, ok_coords[j])) for j in pins],
        max_window_prob=float(probs.max()) if len(probs) else 0.0,
        heatmap_peak=float(heat.max()),
        heatmap_peak_xy=[int(peak[0]), int(peak[1])],
        scan_alarm_peak_ge_thr=bool(heat.max() >= thr),
        scan_alarm_any_pin=bool(len(pins) > 0),
        _heat=heat,
    )


def dist(vals):
    v = np.array(vals, float)
    return dict(mean=float(v.mean()), median=float(np.median(v)),
                p90=float(np.percentile(v, 90)), p95=float(np.percentile(v, 95)),
                max=float(v.max()), min=float(v.min()),
                frac_zero=float((v == 0).mean()))


def main():
    t0 = time.time()
    records = v3.load_annotations()
    zcache = {z: zipfile.ZipFile(DATA / z)
              for z in ["UATD_Test_1.zip", "UATD_Test_2.zip"]}
    img_label = np.array([1 if any(n == "human body" for n, _ in r["objects"])
                          else 0 for r in records])
    d = np.load(RES / "cache_base_crops.npz", allow_pickle=True)
    y, groups = d["y"], d["groups"]
    X = np.load(RES / "cache_base_crop_images.npy")
    print(f"records={len(records)} human={int(img_label.sum())} "
          f"absent={int((img_label==0).sum())}", flush=True)

    runs, examples = [], []
    for seed in SEEDS:
        sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=seed)
        trval_idx, test_idx = next(sss.split(np.zeros(len(records)), img_label))
        sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=seed)
        tr_rel, val_rel = next(sss2.split(np.zeros(len(trval_idx)),
                                          img_label[trval_idx]))
        val_imgs = set(trval_idx[val_rel]); test_imgs = set(test_idx)
        va = np.array([g in val_imgs for g in groups])
        model = v3.SmallCNN()
        model.load_state_dict(torch.load(
            RES / f"model_stage06_seed{seed}.pt", weights_only=True))
        model.eval()
        model = model.to(memory_format=torch.channels_last)
        thr = thr_far_cap(y[va], predict_fast(model, X[va]), 0.02)
        absent_all = [i for i in sorted(test_imgs) if img_label[i] == 0]
        rng = np.random.default_rng(seed)
        absent_test = sorted(rng.choice(
            absent_all, size=min(MAX_SCANS_PER_SEED, len(absent_all)),
            replace=False).tolist())
        print(f"seed {seed}: thr_far2={thr:.4f} absent_test_scans="
              f"{len(absent_test)}", flush=True)
        scans = []
        for n, i in enumerate(absent_test):
            rec = records[i]; img = v3.read_image(rec, zcache)
            s = scan_image(img, model, thr)
            s["image"] = rec["image"]
            s["objects"] = [name for name, _ in rec["objects"]]
            scans.append(s)
            if seed == 42 and s["false_pins"] > 0 and len(examples) < 6:
                examples.append((rec, img, s["_heat"],
                                 tuple(s["heatmap_peak_xy"]), s))
            s.pop("_heat", None)
            if (n + 1) % 50 == 0:
                print(f"  {n+1}/{len(absent_test)} t={time.time()-t0:.0f}s",
                      flush=True)
        fp = [s["false_pins"] for s in scans]
        run = dict(
            seed=seed, threshold_far_le_2pct=float(thr),
            n_absent_test_scans=len(scans),
            n_absent_test_available=len(absent_all),
            sampling="deterministic random sample (rng seed=split seed), "
                     f"max {MAX_SCANS_PER_SEED}/seed, CPU-bound",
            total_windows=int(sum(s["n_windows"] for s in scans)),
            mean_windows_per_scan=float(np.mean([s["n_windows"] for s in scans])),
            false_pins_per_scan=dist(fp),
            total_false_pins=int(sum(fp)),
            scans_with_any_false_pin=int(sum(1 for v in fp if v > 0)),
            frac_scans_with_any_false_pin=float(np.mean([v > 0 for v in fp])),
            scan_alarm_heatmap_peak_ge_thr=dict(
                n=int(sum(s["scan_alarm_peak_ge_thr"] for s in scans)),
                frac=float(np.mean([s["scan_alarm_peak_ge_thr"] for s in scans]))),
            raw_windows_over_thr_per_scan=dist(
                [s["raw_windows_over_thr"] for s in scans]),
            max_window_prob_per_scan=dist(
                [s["max_window_prob"] for s in scans]),
            heatmap_peak_per_scan=dist([s["heatmap_peak"] for s in scans]),
            false_pin_count_histogram={str(k): int(fp.count(k))
                                       for k in sorted(set(fp))},
            per_scan=scans)
        runs.append(run)
        print(f"seed {seed}: false_pins/scan mean={np.mean(fp):.3f} "
              f"median={np.median(fp):.0f} max={max(fp)} "
              f"scans_with_pin={run['frac_scans_with_any_false_pin']*100:.1f}% "
              f"peak_alarm={run['scan_alarm_heatmap_peak_ge_thr']['frac']*100:.1f}% "
              f"t={time.time()-t0:.0f}s", flush=True)

    def agg(key, sub=None):
        vals = np.array([(r[key][sub] if sub else r[key]) for r in runs], float)
        return dict(mean=float(vals.mean()),
                    std=float(vals.std(ddof=1)), values=vals.tolist())

    summary = dict(
        threshold=agg("threshold_far_le_2pct"),
        n_absent_test_scans=agg("n_absent_test_scans"),
        false_pins_per_scan_mean=agg("false_pins_per_scan", "mean"),
        false_pins_per_scan_median=agg("false_pins_per_scan", "median"),
        false_pins_per_scan_p95=agg("false_pins_per_scan", "p95"),
        false_pins_per_scan_max=agg("false_pins_per_scan", "max"),
        frac_scans_with_any_false_pin=agg("frac_scans_with_any_false_pin"),
        frac_scan_alarm_heatmap_peak_ge_thr=dict(
            mean=float(np.mean([r["scan_alarm_heatmap_peak_ge_thr"]["frac"]
                                for r in runs])),
            std=float(np.std([r["scan_alarm_heatmap_peak_ge_thr"]["frac"]
                              for r in runs], ddof=1)),
            values=[r["scan_alarm_heatmap_peak_ge_thr"]["frac"] for r in runs]),
        mean_windows_per_scan=agg("mean_windows_per_scan"),
        max_window_prob_median=agg("max_window_prob_per_scan", "median"),
        heatmap_peak_median=agg("heatmap_peak_per_scan", "median"))
    out = dict(
        stage="0.8 per-scan false-alarm evaluation",
        method=("Saved Stage 0.6 models; FAR<=2% threshold from validation "
                "crops only; sliding-window heatmap (Stage 0.6 recipe) on "
                "held-out target-absent test images; false pins = NMS-"
                "clustered (IoU>0.3) windows >= threshold; scan alarm = "
                "heatmap peak >= threshold."),
        limits=("UATD lake/shallow clutter, not surf/bubbles; near-duplicate "
                "frames may correlate scans; crop threshold applied to "
                "heatmap peak unchanged; target-present detection not "
                "re-scored here."),
        seeds=SEEDS, summary=summary, runs=runs,
        runtime_s=round(time.time() - t0, 1))
    (RES / "metrics_stage08_perscan_far.json").write_text(
        json.dumps(out, indent=2))
    make_dashboard(runs, summary, examples)
    print(json.dumps(summary, indent=2))
    print(f"done {time.time()-t0:.0f}s")


def make_dashboard(runs, summary, examples):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Stage 0.8 — Per-scan false alarms on target-absent UATD scans\n"
                 "FAR≤2% crop threshold · every pin shown is false by construction",
                 fontsize=14, fontweight="bold")
    ax = axes[0, 0]
    for r in runs:
        fp = [s["false_pins"] for s in r["per_scan"]]
        bins = np.arange(0, max(fp) + 2) - 0.5
        ax.hist(fp, bins=bins, alpha=0.55, label=f"seed {r['seed']}")
    ax.set_xlabel("clustered false pins per scan"); ax.set_ylabel("scans")
    ax.set_title("False-pin count distribution"); ax.legend()
    ax = axes[0, 1]
    labels = ["any false pin\n(window NMS)", "heatmap peak\n≥ threshold"]
    vals = [summary["frac_scans_with_any_false_pin"]["mean"] * 100,
            summary["frac_scan_alarm_heatmap_peak_ge_thr"]["mean"] * 100]
    errs = [summary["frac_scans_with_any_false_pin"]["std"] * 100,
            summary["frac_scan_alarm_heatmap_peak_ge_thr"]["std"] * 100]
    ax.bar(labels, vals, yerr=errs, capsize=6, color=["#fb923c", "#0ea5e9"])
    ax.set_ylabel("% of target-absent scans"); ax.set_ylim(0, 105)
    ax.set_title("Scan-level alarm rate (mean±std, 3 seeds)")
    for i, v in enumerate(vals):
        ax.text(i, v + 3, f"{v:.1f}%", ha="center", fontweight="bold")
    ax = axes[0, 2]
    for r in runs:
        peaks = sorted(s["heatmap_peak"] for s in r["per_scan"])
        ax.plot(np.linspace(0, 100, len(peaks)), peaks,
                label=f"seed {r['seed']} thr={r['threshold_far_le_2pct']:.2f}")
    ax.set_xlabel("percentile of absent scans"); ax.set_ylabel("heatmap peak")
    ax.set_title("Heatmap peak on absent scans"); ax.legend(fontsize=8)
    # example false-pin scans
    for k in range(3):
        ax = axes[1, k]
        if k < len(examples):
            rec, img, heat, peak, s = examples[k]
            ax.imshow(img, cmap="gray")
            ax.imshow(np.ma.masked_where(heat < heat.max() * 0.5, heat),
                      cmap="hot", alpha=0.55,
                      extent=[0, img.width, img.height, 0])
            for box in s["pin_boxes"]:
                ax.add_patch(plt.Rectangle((box[0], box[1]), box[2]-box[0],
                                           box[3]-box[1], fill=False,
                                           edgecolor="red", lw=2))
            ax.plot(peak[0], peak[1], "x", color="cyan", ms=12, mew=3)
            ax.set_title(f"false pin example: {s['objects'] or ['background']}\n"
                         f"pins={s['false_pins']} peak={s['heatmap_peak']:.2f}",
                         fontsize=10)
        ax.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG / "stage08_dashboard.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
