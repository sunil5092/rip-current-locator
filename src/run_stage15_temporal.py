#!/usr/bin/env python3
"""Stage 1.5: temporal persistence on top of the Stage 1.4 composite score.

Stage 1.4 composite (single scan): test absent alarm 11.0%, confirmed-
localized 43.3% -- narrowly failed both gates (<=10%, >=50%). Question:
does watching several consecutive scans fix it? Two mechanisms:
  (a) k-of-n: lower the per-scan threshold (more sensitive), require the
      alarm to repeat in k of n epochs;
  (b) mean-logit: average the composite logit over n epochs, threshold once.
Localized for a sequence = alarm AND at least k epochs (k-of-n) / a majority
of epochs (mean-logit) have peak inside the body box. (Absolute peak
location cannot be compared across bootstrapped stills, so spatial-cluster
confirmation is NOT tested here -- it needs real sequences from Stage 1
pool trials. This is symmetric for absent/present: no spatial term at all.)

Sequences are bootstrap-resampled from the Stage 1.4 checkpoint scan
features (100 absent + 30 present val, same test, per seed; composite
logistic refit on validation exactly as Stage 1.4). Real consecutive scans
of one scene are correlated -- same clutter, same body aspect -- so each
epoch after the first copies the previous scan with probability rho
(persistent-scene stress model). rho=0 is the optimistic independent limit;
Stage 1.1 (q=0.74 false-peak coincidence) warns real clutter is sticky, so
the gate is judged at rho=0.5, with rho in {0,0.3,0.5,0.7} reported.

Policy selection: grid over per-scan val absent caps {10,20,30,40}% x
k-of-n {(2,3),(3,5),(4,7),(3,7),(2,5)} and mean-logit n {3,5,7} with
sequence threshold capping validation sequence absent alarm <=10% at
rho=0.5. Pick max validation localized (mean over seeds) subject to val
false <=10%; tie-break shorter n, then stricter cap. Test evaluated once
with the selected policy family (per-seed thresholds from validation).

Predeclared gate (non-vacuous): selected policy at rho=0.5 on test, mean
over 3 seeds: absent-sequence alarm <=10% AND confirmed-localized >=50%.
Otherwise NOT adopted. Lake mannequin clutter, not surf/bubbles; bootstrap
sequences of stills are not real temporal data -- rho is a stress model,
not a measurement. Stage 1 pool trials must measure real rho.
"""
import json, time
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
SEEDS = [42, 7, 2026]
RHOS = [0.0, 0.3, 0.5, 0.7]
NSEQ = 20000          # bootstrap sequences per class/split/seed/rho
FEATS = ["heatmap_peak", "peak_margin", "rival_margin", "support",
         "support_soft", "max_window_prob", "top5_mean"]

def design(rows):
    return np.array([[r["heatmap_peak"], r["peak_margin"], r["rival_margin"],
                      np.log1p(r["support"]), np.log1p(r["support_soft"]),
                      r["max_window_prob"], r["top5_mean"]] for r in rows], float)

def thr_for_cap(absent_scores, cap):
    s = np.sort(np.asarray(absent_scores, float))[::-1]
    k = int(np.floor(cap * len(s)))
    return float(np.nextafter(s[k], np.inf)) if k < len(s) else 0.0

def seq_indices(n_items, n_epochs, rho, rng):
    idx = rng.integers(0, n_items, size=(NSEQ, n_epochs))
    if rho > 0:
        for t in range(1, n_epochs):
            copy = rng.random(NSEQ) < rho
            idx[copy, t] = idx[copy, t - 1]
    return idx

def eval_kofn(scores_a, scores_p, inside_p, thr, k, n, rho, rng):
    ia = seq_indices(len(scores_a), n, rho, rng)
    ip = seq_indices(len(scores_p), n, rho, rng)
    false_alarm = float(np.mean((scores_a[ia] >= thr).sum(1) >= k))
    alarms_p = scores_p[ip] >= thr
    localized = float(np.mean((alarms_p & inside_p[ip]).sum(1) >= k))
    present_alarm = float(np.mean(alarms_p.sum(1) >= k))
    return false_alarm, present_alarm, localized

def eval_meanlogit(logits_a, logits_p, inside_p, thr_seq, n, rho, rng):
    ia = seq_indices(len(logits_a), n, rho, rng)
    ip = seq_indices(len(logits_p), n, rho, rng)
    false_alarm = float(np.mean(logits_a[ia].mean(1) >= thr_seq))
    present_alarm = float(np.mean(logits_p[ip].mean(1) >= thr_seq))
    # localized: sequence alarms and majority of epochs peak-inside
    loc = (logits_p[ip].mean(1) >= thr_seq) & (inside_p[ip].sum(1) > n / 2)
    return false_alarm, present_alarm, float(np.mean(loc))

def main():
    t0 = time.time()
    ckpt = json.loads((RES / "stage14_checkpoint.json").read_text())
    per_seed_data = {}
    for seed in SEEDS:
        f = ckpt[str(seed)]
        va, vp, ta, tp = f["val_absent"], f["val_present"], f["test_absent"], f["test_present"]
        Xv = np.vstack([design(va), design(vp)])
        yv = np.array([0] * len(va) + [1] * len(vp))
        scaler = StandardScaler().fit(Xv)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(
            scaler.transform(Xv), yv)
        def prob(rows): return clf.predict_proba(scaler.transform(design(rows)))[:, 1]
        d = {}
        for name, rows in [("va", va), ("vp", vp), ("ta", ta), ("tp", tp)]:
            p = np.clip(prob(rows), 1e-9, 1 - 1e-9)
            d[name] = p
            d[name + "_logit"] = np.log(p / (1 - p))
        d["vp_inside"] = np.array([r["peak_inside"] for r in vp], bool)
        d["tp_inside"] = np.array([r["peak_inside"] for r in tp], bool)
        per_seed_data[seed] = d
        # sanity: reproduce Stage 1.4 single-scan test numbers at cap10
        thr = thr_for_cap(d["va"], 0.10)
        print(seed, "single-scan test absent", round(float(np.mean(d["ta"] >= thr)), 3),
              "localized", round(float(np.mean((d["tp"] >= thr) & d["tp_inside"])), 3), flush=True)

    # ---- policy grid on validation, rho=0.5 ----
    policies = []
    for cap in [0.10, 0.20, 0.30, 0.40]:
        for k, n in [(2, 3), (3, 5), (4, 7), (3, 7), (2, 5)]:
            policies.append(dict(kind="kofn", cap=cap, k=k, n=n))
    for n in [3, 5, 7]:
        policies.append(dict(kind="meanlogit", cap=None, k=None, n=n))

    def run_policy(pol, split, rho, rng_seed):
        """split 'val' or 'test'; returns per-seed (false, present, localized)."""
        out = []
        for seed in SEEDS:
            d = per_seed_data[seed]
            rng = np.random.default_rng(rng_seed + seed)
            if split == "val":
                sa, sp, ins = d["va"], d["vp"], d["vp_inside"]
                la, lp = d["va_logit"], d["vp_logit"]
            else:
                sa, sp, ins = d["ta"], d["tp"], d["tp_inside"]
                la, lp = d["ta_logit"], d["tp_logit"]
            if pol["kind"] == "kofn":
                thr = thr_for_cap(d["va"], pol["cap"])
                out.append(eval_kofn(sa, sp, ins, thr, pol["k"], pol["n"], rho, rng))
            else:
                # sequence threshold from validation sequences at rho=0.5, cap 10%
                rng_thr = np.random.default_rng(999 + seed)
                ia = seq_indices(len(d["va_logit"]), pol["n"], 0.5, rng_thr)
                thr_seq = thr_for_cap(d["va_logit"][ia].mean(1), 0.10)
                out.append(eval_meanlogit(la, lp, ins, thr_seq, pol["n"], rho, rng))
        return out

    grid = []
    for pol in policies:
        res = run_policy(pol, "val", 0.5, 1500)
        grid.append(dict(policy=pol,
                         val_false_mean=float(np.mean([r[0] for r in res])),
                         val_localized_mean=float(np.mean([r[2] for r in res]))))
        print(pol, "val@rho.5 false", round(grid[-1]["val_false_mean"], 3),
              "loc", round(grid[-1]["val_localized_mean"], 3), flush=True)

    eligible = [g for g in grid if g["val_false_mean"] <= 0.10]
    eligible.sort(key=lambda g: (-g["val_localized_mean"], g["policy"]["n"],
                                 g["policy"]["cap"] if g["policy"]["cap"] is not None else 0))
    selected = eligible[0]["policy"] if eligible else None
    print("SELECTED", selected, flush=True)

    # ---- test once, all rho, selected + single-scan baseline ----
    def summarize(res):
        return dict(false_mean=float(np.mean([r[0] for r in res])),
                    false_sd=float(np.std([r[0] for r in res], ddof=1)),
                    present_alarm_mean=float(np.mean([r[1] for r in res])),
                    localized_mean=float(np.mean([r[2] for r in res])),
                    localized_sd=float(np.std([r[2] for r in res], ddof=1)),
                    per_seed=[dict(false=r[0], present_alarm=r[1], localized=r[2]) for r in res])

    test_by_rho, val_by_rho = {}, {}
    for rho in RHOS:
        test_by_rho[str(rho)] = summarize(run_policy(selected, "test", rho, 2500))
        val_by_rho[str(rho)] = summarize(run_policy(selected, "val", rho, 3500))
        print("rho", rho, "test false", round(test_by_rho[str(rho)]["false_mean"], 3),
              "loc", round(test_by_rho[str(rho)]["localized_mean"], 3), flush=True)

    baseline = {}
    for seed in SEEDS:
        d = per_seed_data[seed]
        thr = thr_for_cap(d["va"], 0.10)
        baseline[str(seed)] = dict(
            test_false=float(np.mean(d["ta"] >= thr)),
            test_localized=float(np.mean((d["tp"] >= thr) & d["tp_inside"])))

    gate_res = test_by_rho["0.5"]
    gate = bool(gate_res["false_mean"] <= 0.10 and gate_res["localized_mean"] >= 0.50)
    verdict = (f"Gate {'PASSED' if gate else 'FAILED'} at rho=0.5: selected policy {selected} "
               f"test absent-sequence alarm {gate_res['false_mean']:.1%}±{gate_res['false_sd']:.1%} "
               f"(goal <=10%), confirmed-localized {gate_res['localized_mean']:.1%}±"
               f"{gate_res['localized_sd']:.1%} (goal >=50%). "
               + ("Temporal persistence adopted as confirmation layer candidate; still lake "
                  "bootstrap, real rho unmeasured -- Stage 1 pool trials must measure it."
                  if gate else
                  "NOT adopted. Temporal persistence on the composite score does not clear "
                  "both gates under realistic clutter correlation; confirmation must come "
                  "from viewpoint diversity / multimodal sensors / a better detector, and "
                  "real rho must be measured in Stage 1 pool trials."))
    out = dict(
        stage="1.5 temporal persistence on Stage 1.4 composite score",
        method=("Bootstrap sequences (20k/class/split/seed) from Stage 1.4 checkpoint scan "
                "features, 3 seeds; composite logistic refit on validation as in 1.4; policy "
                "grid (k-of-n at per-scan val caps 10-40%, mean-logit n=3/5/7) selected on "
                "validation sequences at rho=0.5 (max localized s.t. val false <=10%); test "
                "once at rho in {0,0.3,0.5,0.7}. Epoch copy probability rho = persistent-"
                "scene correlation stress model. Assumed 2 s/epoch: n=7 -> ~14 s, inside "
                "the 60 s time-to-pin gate."),
        limits=("Lake mannequin clutter not surf/bubbles; bootstrap stills are not real "
                "temporal sequences (rho modelled, not measured; no spatial-cluster term "
                "possible across stills); present n=30/seed/split so bootstrap understates "
                "scene diversity; validation also used in training early-stopping (as 1.4)."),
        gate="selected policy test at rho=0.5: mean absent-sequence alarm <=10% AND mean confirmed-localized >=50%",
        gate_passed=gate, adopted=gate,
        selected_policy=selected,
        single_scan_baseline_cap10=baseline,
        validation_grid_rho05=grid,
        val_by_rho=val_by_rho, test_by_rho=test_by_rho,
        verdict=verdict, runtime_s=round(time.time() - t0, 1))
    (RES / "metrics_stage15_temporal.json").write_text(json.dumps(out, indent=2))
    print(verdict, flush=True)

    # dashboard
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    x = [str(r) for r in RHOS]
    for ax, key, title, goal in [
            (axes[0], "false", "Test absent-sequence alarm % (lower better)", 10),
            (axes[1], "localized", "Test confirmed-localized % (higher better)", 50)]:
        vals = [100 * test_by_rho[str(r)][key + "_mean"] for r in RHOS]
        sds = [100 * test_by_rho[str(r)][key + "_sd"] for r in RHOS]
        bars = ax.bar(x, vals, yerr=sds, capsize=4,
                      color=["#a9cce3", "#5dade2", "#2471a3", "#154360"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontweight="bold")
        ax.axhline(goal, color="green", ls="--", label=f"gate {goal}%")
        base = 100 * np.mean([baseline[str(s)]["test_" + ("false" if key == "false" else "localized")]
                              for s in SEEDS])
        ax.axhline(base, color="#c0392b", ls=":", label=f"single-scan 1.4 ({base:.0f}%)")
        ax.legend(fontsize=8); ax.set_title(title, fontsize=10); ax.set_ylim(0, 105)
        ax.set_xlabel("clutter correlation rho (epoch copy prob.)")
    fig.suptitle(f"Stage 1.5 — temporal persistence, policy {selected} (lake bootstrap, not surf)\n"
                 f"Gate at rho=0.5: {'PASSED' if gate else 'FAILED'} — false "
                 f"{100*gate_res['false_mean']:.0f}% (goal <=10%), localized "
                 f"{100*gate_res['localized_mean']:.0f}% (goal >=50%)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "stage15_dashboard.png", dpi=130)
    print("dashboard saved DONE", round(time.time() - t0), "s", flush=True)

if __name__ == "__main__":
    main()
