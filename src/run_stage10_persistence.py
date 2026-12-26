#!/usr/bin/env python3
"""Stage 1.0 (simulated, assumption-labelled): can temporal persistence +
multi-pod agreement fix Stage 0.9's single-scan false alarms?

Inputs are MEASURED single-scan rates from Stages 0.8/0.9 (UATD lake):
  false alarm/scan: 0.233 (0.8 heatmap-peak) and 0.478 (0.9 rule)
  confirmed-localized/scan: 0.722 (0.9)
Everything downstream is a model, NOT a measurement. The key unknown is
correlation: the same lake clutter / bubble cloud seen again next scan or
from another pod is not an independent coin flip. We therefore report
beta-binomial correlated results (rho = intraclass correlation) alongside
the independence case, which is an optimistic bound only.

Policy: in each epoch, >=m of P pods alarm AND their peaks agree spatially
(false peaks coincide with prob q_false, true peaks with q_true -- both
ASSUMPTIONS to measure in Stage 1); confirm a track when >=k of n epochs
pass. Goal (Stage 0.8 bar): false track <1/10 windows, true >=80%.
"""
import json, math, time
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import betaln, comb

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
EPOCH_S = 2.0  # assumed seconds per scan epoch; latency scales linearly

def bb_tail(n, k, p, rho):
    """P(X>=k), X~BetaBinomial(n,p,rho); rho=0 -> binomial."""
    if rho <= 0:
        return float(sum(comb(n, i) * p**i * (1-p)**(n-i) for i in range(k, n+1)))
    # alpha,beta from mean p and ICC rho: alpha+beta = (1-rho)/rho
    s = (1-rho)/rho; a, b = p*s, (1-p)*s
    tot = 0.0
    for i in range(k, n+1):
        tot += comb(n, i) * math.exp(betaln(i+a, n-i+b) - betaln(a, b))
    return float(tot)

def epoch_rate(p_scan, pods, m, q_spatial, rho_pod):
    """P(>=m pods alarm and agree) approx: bb_tail * q^(m-1) spatial factor."""
    return bb_tail(pods, m, p_scan, rho_pod) * (q_spatial ** (m-1) if m > 1 else 1.0)

def policy(p_false, p_true, n, k, pods, m, rho_f, rho_t, q_f=0.10, q_t=0.90):
    ef = epoch_rate(p_false, pods, m, q_f, rho_f)
    et = epoch_rate(p_true, pods, m, q_t, rho_t)
    return dict(false_track=bb_tail(n, k, ef, rho_f),
                true_track=bb_tail(n, k, et, rho_t),
                epoch_false=ef, epoch_true=et, latency_s=n*EPOCH_S)

def main():
    t0 = time.time()
    scenarios = []
    for label, pf in [("stage08_heatmap_pf0.233", 0.233), ("stage09_rule_pf0.478", 0.478)]:
        for rho_f in [0.0, 0.2, 0.5, 0.8]:
            rows = []
            for pods, m in [(1, 1), (3, 2), (3, 3)]:
                for n, k in [(1, 1), (3, 2), (5, 3), (5, 4), (7, 3), (7, 4), (7, 5), (10, 4), (10, 5), (10, 6)]:
                    r = policy(pf, 0.722, n, k, pods, m, rho_f, rho_t=0.2)
                    rows.append(dict(pods=pods, m=m, n=n, k=k, **{kk: round(vv, 4) for kk, vv in r.items()},
                                     meets_bar=bool(r["false_track"] < 0.10 and r["true_track"] >= 0.80)))
            scenarios.append(dict(scenario=label, p_false_scan=pf, p_true_scan=0.722,
                                  rho_false=rho_f, rho_true=0.2, policies=rows))
    # headline: 3 pods, 2-of-3 agreement, 3-of-7 epochs
    headline = {}
    for sc in scenarios:
        r = [x for x in sc["policies"] if x["pods"] == 3 and x["m"] == 2 and x["n"] == 7 and x["k"] == 3][0]
        headline[f"{sc['scenario']}|rho_f={sc['rho_false']}"] = r
    # sensitivity to spatial coincidence assumption at rho_f=0.5, pf=0.478
    sens = {}
    for q in [0.02, 0.05, 0.10, 0.20, 0.50, 1.00]:
        sens[f"q_false={q}"] = {kk: round(vv, 4) for kk, vv in
                                policy(0.478, 0.722, 7, 3, 3, 2, 0.5, 0.2, q_f=q).items()}
    out = dict(
        stage="1.0 persistence + multi-pod agreement (SIMULATED from measured single-scan rates)",
        measured_inputs=dict(p_false_scan_stage08=0.233, p_false_scan_stage09=0.478,
                             p_true_localized_scan_stage09=0.722, source="UATD lake, Stages 0.8/0.9"),
        assumptions=dict(epoch_s=EPOCH_S, q_false_spatial=0.10, q_true_spatial=0.90,
                         rho_true=0.2, note="q and rho are unmeasured; Stage 1 must measure "
                         "false-peak spatial coincidence and scan-to-scan correlation. "
                         "Independence (rho=0) is an optimistic bound, not a prediction."),
        goal="false track <0.10 per window and true track >=0.80",
        headline_policy="3 pods, >=2 agree per epoch, >=3 of 5 epochs (~10 s at 2 s/epoch)",
        headline=headline, q_sensitivity_rho05_pf0478=sens, scenarios=scenarios,
        runtime_s=round(time.time()-t0, 1))
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    (RES / "metrics_stage10_persistence.json").write_text(json.dumps(out, indent=2))
    # dashboard: false vs true for headline policy across rho, both pf
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, label in zip(axes, ["stage08_heatmap_pf0.233", "stage09_rule_pf0.478"]):
        rhos = [0.0, 0.2, 0.5, 0.8]
        f = [headline[f"{label}|rho_f={r}"]["false_track"] for r in rhos]
        t = [headline[f"{label}|rho_f={r}"]["true_track"] for r in rhos]
        ax.plot(rhos, f, "o-", color="#c0392b", label="false track")
        ax.plot(rhos, t, "s-", color="#2471a3", label="true track")
        ax.axhline(0.10, ls="--", color="#c0392b", alpha=.5); ax.axhline(0.80, ls="--", color="#2471a3", alpha=.5)
        ax.set_title(label.replace("_", " ")); ax.set_xlabel("false-alarm correlation rho"); ax.grid(alpha=.3); ax.legend()
    axes[0].set_ylabel("track rate per window")
    fig.suptitle("Stage 1.0 SIMULATED: 2-of-3 pods agree, 3-of-7 epochs (lake inputs, not surf)")
    fig.tight_layout(); fig.savefig(FIG / "stage10_dashboard.png", dpi=150)
    print(json.dumps(headline, indent=2)); print("q sensitivity:", json.dumps(sens, indent=2))

if __name__ == "__main__":
    main()
