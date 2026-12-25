#!/usr/bin/env python3
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ms = json.loads((ROOT/"results/metrics_stage05_multiseed.json").read_text())
sim = json.loads((ROOT/"results/metrics_stage05_sim.json").read_text())
s, r = ms["summary"], sim["results"]

fig = plt.figure(figsize=(13, 7.5), dpi=130)
gs = fig.add_gridspec(2, 3)
fig.suptitle("Stage 0.5 — stability + tracking simulator\n"
             "Measured: UATD sonar CNN (3 seeds)   •   Simulated: illustrative, not ocean data",
             fontsize=14, weight="bold")

ax = fig.add_subplot(gs[0, 0])
keys = ["precision", "recall", "f1"]
vals = [s[k]["mean"] for k in keys]; errs = [s[k]["std"] for k in keys]
ax.bar(keys, vals, yerr=errs, capsize=6, color=["#38bdf8", "#34d399", "#f59e0b"])
for i, k in enumerate(keys):
    ax.scatter([i]*3, s[k]["values"], color="black", zorder=5)
ax.set_ylim(0, 1); ax.set_title("Crop metrics mean±std (dots = seeds)"); ax.grid(axis="y", alpha=.3)

ax = fig.add_subplot(gs[0, 1])
vals = [v*100 for v in s["peak_inside_box_rate"]["values"]]
ax.bar([f"seed {run['seed']}" for run in ms["runs"]], vals, color="#fb923c")
ax.axhline(86.7, ls="--", c="crimson", label="v3 single run 86.7%")
ax.axhline(np.mean(vals), ls=":", c="black", label=f"mean {np.mean(vals):.1f}%")
ax.set_ylim(0, 100); ax.set_ylabel("%"); ax.set_title("Heatmap peak inside GT box\n(~30 human imgs/seed)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)

ax = fig.add_subplot(gs[0, 2])
ax.axis("off")
txt = ("STABILITY (measured)\n"
       f"F1 {s['f1']['mean']:.3f} ± {s['f1']['std']:.3f}\n"
       f"Precision {s['precision']['mean']:.3f} ± {s['precision']['std']:.3f}\n"
       f"Recall {s['recall']['mean']:.3f} ± {s['recall']['std']:.3f}\n"
       f"False alarms {s['false_alarm_rate']['mean']*100:.2f}% ± {s['false_alarm_rate']['std']*100:.2f}%\n"
       f"Peak-inside-box {s['peak_inside_box_rate']['mean']*100:.1f}% ± {s['peak_inside_box_rate']['std']*100:.1f}%\n"
       f"Median pin dist {s['median_peak_distance_px']['mean']:.1f} ± {s['median_peak_distance_px']['std']:.1f} px\n\n"
       "Lake mannequin ≠ surf swimmer.\nNear-duplicate frames may\ninflate metrics.")
ax.text(0.02, 0.98, txt, va="top", fontsize=11, family="monospace",
        bbox=dict(boxstyle="round", fc="#fff7ed", ec="#fb923c"))

labels = ["3 pods", "1 pod", "surface\nbaseline"]
keys2 = ["three_pods", "single_pod", "surface_baseline"]
ax = fig.add_subplot(gs[1, 0])
ax.bar(labels, [r[k]["median_err_post_deploy"] for k in keys2],
       color=["#0ea5e9", "#f59e0b", "#94a3b8"])
ax.set_ylabel("m"); ax.set_title("SIM median pin error\n(post-deploy, 40 runs)"); ax.grid(axis="y", alpha=.3)

ax = fig.add_subplot(gs[1, 1])
ax.bar(labels, [r[k]["frac_time_err_lt_10m_post"]*100 for k in keys2],
       color=["#0ea5e9", "#f59e0b", "#94a3b8"])
ax.set_ylim(0, 100); ax.set_ylabel("% of time")
ax.set_title("SIM time pin within 10 m"); ax.grid(axis="y", alpha=.3)

ax = fig.add_subplot(gs[1, 2])
ax.bar(labels, [r[k]["median_area_180s_m2"] for k in keys2],
       color=["#0ea5e9", "#f59e0b", "#94a3b8"])
ax.set_yscale("log"); ax.set_ylabel("m² (log)")
ax.set_title("SIM search area at 180 s"); ax.grid(axis="y", alpha=.3)

fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(ROOT/"figures/stage05_dashboard.png")
print("saved", ROOT/"figures/stage05_dashboard.png")
