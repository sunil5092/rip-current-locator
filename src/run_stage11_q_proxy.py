#!/usr/bin/env python3
"""Stage 1.1: measure a proxy for q_false, the false-peak spatial
coincidence probability Stage 1.0 had to ASSUME (q<=~0.2 needed).

Proxy pods = the 3 saved Stage 0.6 seed models (42/7/2026), all run on the
SAME target-absent UATD scans: the 98 absent images that were in NO model's
training set (validation-or-test in all 3 grouped splits; validation was
used for early stopping / threshold choice, so this is never-trained-on,
not a pristine test set). Same image, same viewpoint for every proxy pod
makes coincidence MORE likely than for real pods at different angles, so
q_proxy is a pessimistic (conservative) stand-in for multi-pod q -- and it
is still lake clutter, not surf/bubbles. Real q and rho must be measured
in Stage 1 pool trials; this only checks whether q<=0.2 is plausible.

Alarm per proxy pod: heatmap peak >= that seed's Stage 0.8 FAR<=2%
threshold (also reported: Stage 0.9 confirmation rule per seed).
q_R = P(two alarming pods' peaks within R px | both alarm), pooled pairs.
Chance baseline: peaks shuffled across scans. Also the directly measured
2-of-3-agree epoch false rate, vs Stage 1.0's model prediction.
"""
import itertools, json, math, sys, time, zipfile
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage0_v3 as v3
import run_stage08_perscan_far as s08
import run_stage09_confirmation as s09
import torch
ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT/"data", ROOT/"figures", ROOT/"results"
SEEDS = [42, 7, 2026]; RADII = [64, 96, 128, 192]
torch.set_num_threads(4)

def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [round(max(0, c-h), 4), round(min(1, c+h), 4)]

def main():
    t0 = time.time()
    records = v3.load_annotations()
    zcache = {z: zipfile.ZipFile(DATA/z) for z in ["UATD_Test_1.zip", "UATD_Test_2.zip"]}
    lab = np.array([1 if any(n == "human body" for n, _ in r["objects"]) else 0
                    for r in records])
    splits = {}
    for seed in SEEDS:
        sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=seed)
        trval, test = next(sss.split(np.zeros(len(records)), lab))
        sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=seed)
        tr, val = next(sss2.split(np.zeros(len(trval)), lab[trval]))
        splits[seed] = (set(trval[tr]), set(trval[val]), set(test))
    never_trained = sorted(set.intersection(
        *[splits[s][1] | splits[s][2] for s in SEEDS]))
    absent = [i for i in never_trained if lab[i] == 0]
    present = [i for i in never_trained if lab[i] == 1]
    print(f"never-trained: absent={len(absent)} present={len(present)}", flush=True)

    m08 = json.loads((RES/"metrics_stage08_perscan_far.json").read_text())
    thr = {r["seed"]: r["threshold_far_le_2pct"] for r in m08["runs"]}
    m09 = json.loads((RES/"metrics_stage09_confirmation.json").read_text())
    rule = {r["seed"]: r["rule"] for r in m09["runs"]}
    models = {}
    for seed in SEEDS:
        m = v3.SmallCNN()
        m.load_state_dict(torch.load(RES/f"model_stage06_seed{seed}.pt",
                                     weights_only=True))
        m.eval(); models[seed] = m.to(memory_format=torch.channels_last)

    scans = []
    for n, i in enumerate(absent + present):
        rec = records[i]; img = v3.read_image(rec, zcache)
        coords, crops = s09.fast_crops(img)  # crops shared across proxy pods
        centers = np.array([[(c[0]+c[2])/2, (c[1]+c[3])/2] for c in coords])
        gt = [b for name, b in rec["objects"] if name == "human body"]
        per = {}
        for seed in SEEDS:
            probs = s08.predict_fast(models[seed], crops)
            heat, peak = s08.fast_heat(img, coords, probs)
            dist = np.hypot(centers[:, 0]-peak[0], centers[:, 1]-peak[1])
            f = dict(heatmap_peak=float(heat.max()),
                     heatmap_median=float(np.median(heat)),
                     peak_margin=float(heat.max()-np.median(heat)),
                     support=int(((probs >= thr[seed]) & (dist <= 96)).sum()),
                     peak_xy=[int(peak[0]), int(peak[1])],
                     alarm_peak=bool(heat.max() >= thr[seed]))
            f["alarm_rule09"] = bool(s09.confirmed(f, rule[seed]))
            f["peak_inside"] = (any(b[0] <= peak[0] <= b[2] and
                                    b[1] <= peak[1] <= b[3] for b in gt)
                                if gt else None)
            per[str(seed)] = f
        scans.append(dict(image=rec["image"], present=bool(gt),
                          objects=[nm for nm, _ in rec["objects"]], per_seed=per))
        if (n+1) % 20 == 0:
            print(f"{n+1}/{len(absent)+len(present)} t={time.time()-t0:.0f}s", flush=True)

    ab = [s for s in scans if not s["present"]]
    pr = [s for s in scans if s["present"]]
    out = dict(
        stage="1.1 q_false proxy: cross-model false-peak coincidence on shared never-trained-on absent scans",
        method="3 saved Stage 0.6 seed models as proxy pods on identical UATD absent scans (val-or-test in all splits, in no training set); alarm = heatmap peak >= seed FAR<=2% thr (Stage 0.8), variant = Stage 0.9 rule; q_R pooled over alarming pairs",
        limits="Same image/viewpoint for all proxy pods -> coincidence more likely than real pods at different angles (pessimistic q). Validation scans included (early stopping/thresholds saw them; weights never trained on them). Lake clutter, not surf/bubbles. Present n tiny. Real q/rho still require Stage 1 pool trials.",
        n_absent=len(ab), n_present=len(pr), thresholds=thr, rules09=rule)
    for alarm_key in ["alarm_peak", "alarm_rule09"]:
        res = dict(per_seed_alarm_rate={
            str(s): round(float(np.mean([x["per_seed"][str(s)][alarm_key]
                                         for x in ab])), 4) for s in SEEDS})
        pair_d, both = [], 0
        for x in ab:
            for a, b in itertools.combinations(SEEDS, 2):
                fa, fb = x["per_seed"][str(a)], x["per_seed"][str(b)]
                if fa[alarm_key] and fb[alarm_key]:
                    both += 1
                    pair_d.append(float(np.hypot(fa["peak_xy"][0]-fb["peak_xy"][0],
                                                 fa["peak_xy"][1]-fb["peak_xy"][1])))
        res["both_alarm_pairs"] = both
        res["pair_peak_dist_px"] = (dict(median=round(float(np.median(pair_d)), 1),
            p25=round(float(np.percentile(pair_d, 25)), 1),
            p75=round(float(np.percentile(pair_d, 75)), 1)) if pair_d else None)
        res["q_by_radius"] = {}
        for R in RADII:
            k = int(sum(d <= R for d in pair_d))
            res["q_by_radius"][str(R)] = dict(k=k, n=both,
                q=round(k/both, 4) if both else None, wilson95=wilson(k, both))
        # chance baseline: shuffle each seed's alarming peaks across scans
        rng = np.random.default_rng(0); chance = {R: [] for R in RADII}
        peaks = {s: [x["per_seed"][str(s)]["peak_xy"] for x in ab
                     if x["per_seed"][str(s)][alarm_key]] for s in SEEDS}
        for _ in range(2000):
            ds = []
            for a, b in itertools.combinations(SEEDS, 2):
                if peaks[a] and peaks[b]:
                    pa = peaks[a][rng.integers(len(peaks[a]))]
                    pb = peaks[b][rng.integers(len(peaks[b]))]
                    ds.append(np.hypot(pa[0]-pb[0], pa[1]-pb[1]))
            for R in RADII:
                chance[R].append(np.mean([d <= R for d in ds]))
        res["q_chance_shuffled"] = {str(R): round(float(np.mean(chance[R])), 4)
                                    for R in RADII}
        # directly measured 2-of-3 agree epoch rate (R=96)
        agree = 0
        for x in ab:
            ok = False
            for a, b in itertools.combinations(SEEDS, 2):
                fa, fb = x["per_seed"][str(a)], x["per_seed"][str(b)]
                if fa[alarm_key] and fb[alarm_key] and np.hypot(
                        fa["peak_xy"][0]-fb["peak_xy"][0],
                        fa["peak_xy"][1]-fb["peak_xy"][1]) <= 96:
                    ok = True
            agree += ok
        res["epoch_2of3_agree_R96"] = dict(k=int(agree), n=len(ab),
            rate=round(agree/len(ab), 4), wilson95=wilson(agree, len(ab)))
        out[alarm_key] = res
    out["present_peak_inside_rate"] = {
        str(s): (round(float(np.mean([x["per_seed"][str(s)]["peak_inside"]
                                      for x in pr])), 4) if pr else None)
        for s in SEEDS}
    out["per_scan"] = scans
    out["runtime_s"] = round(time.time()-t0, 1)
    (RES/"metrics_stage11_q_proxy.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_scan"},
                     indent=2), flush=True)

    # dashboard
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key, title in [(axes[0], "alarm_peak", "Stage 0.8 peak alarm"),
                           (axes[1], "alarm_rule09", "Stage 0.9 rule alarm")]:
        r = out[key]; xs = RADII
        ax.plot(xs, [r["q_by_radius"][str(R)]["q"] for R in xs], "o-", label="q proxy (measured)")
        ax.plot(xs, [r["q_chance_shuffled"][str(R)] for R in xs], "s--", label="chance (shuffled)")
        ax.axhline(0.2, color="r", ls=":", label="Stage 1.0 needs q<=~0.2")
        ax.set_xlabel("agreement radius R (px)"); ax.set_ylabel("q = P(peaks within R | both alarm)")
        ax.set_title(f"{title}\nboth-alarm pairs n={r['both_alarm_pairs']}"); ax.legend(fontsize=8)
        ax.set_ylim(0, 1)
    ax = axes[2]
    labels = ["single pod\n(0.8 alarm)", "2-of-3 agree\nR=96 (measured)"]
    vals = [np.mean(list(out["alarm_peak"]["per_seed_alarm_rate"].values())),
            out["alarm_peak"]["epoch_2of3_agree_R96"]["rate"]]
    ax.bar(labels, [v*100 for v in vals], color=["#c0392b", "#2471a3"])
    for i, v in enumerate(vals): ax.text(i, v*100+1, f"{v*100:.1f}%", ha="center")
    ax.set_ylabel("% of absent scans"); ax.set_ylim(0, max(vals)*130)
    ax.set_title("False epoch rate: 1 pod vs 2-of-3 agree\n(same-view proxy, lake clutter)")
    fig.suptitle("Stage 1.1 — q_false proxy from 3 seed models on 98 shared never-trained absent UATD scans (lake, not surf)")
    fig.tight_layout(); fig.savefig(FIG/"stage11_dashboard.png", dpi=130)
    print("dashboard saved", flush=True)

if __name__ == "__main__":
    main()
