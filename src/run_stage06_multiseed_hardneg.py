#!/usr/bin/env python3
"""Stage 0.6: exact v3 CNN recipe across 3 seeds + flip-TTA A/B.

Per seed (42/7/2026): grouped-by-image 60/20/20 StratifiedShuffleSplit
(v3 split method), base crops (flip-augmented positives, as v1/v3),
positive sliding windows IoU>=0.4, and hard negatives re-mined for that
seed's TRAIN images only with a v1-recipe HGB (v2 mining protocol:
train human images + 30 sampled non-human, stride 48, exclude IoU>=0.2,
cap 12/image, dedupe IoU>0.5, max 1500, keep score>0.01).
SmallCNN + augmentation + class-weighted BCE + 30 epochs + cosine +
early stop on val AP, exactly as run_stage0_v3.py. Threshold from
validation only. Localization: center-Gaussian heatmap over all held-out
test human images.

Improvement A/B: flip test-time augmentation (average sigmoid of crop
and horizontally flipped crop) applied to the SAME trained models;
threshold re-chosen on validation TTA probs. No extra training.
"""
import copy, json, random, sys, time, zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage0_v3 as v3  # helpers: crops, windows, SmallCNN, CropDS...

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
SEEDS = [42, 7, 2026]
EPOCHS = 30
BATCH = 64
torch.set_num_threads(4)


def predict(model, X, tta=False):
    p = v3.predict(model, X)
    if tta:
        p = 0.5 * (p + v3.predict(model, X[:, :, ::-1].copy()))
    return p


def heatmap(img, model, tta=False):
    coords = v3.windows_for(img)
    crops, ok = [], []
    for j, c in enumerate(coords):
        a = v3.crop_img(img, c)
        if a is not None:
            crops.append(a); ok.append(j)
    probs = predict(model, np.array(crops), tta=tta)
    H, W = img.height // 8, img.width // 8
    heat = np.zeros((H, W), np.float32); count = np.zeros((H, W), np.float32)
    for j, i in enumerate(ok):
        x0, y0, x1, y1 = coords[i]; p = float(probs[j])
        cx, cy = (x0 + x1) / 16.0, (y0 + y1) / 16.0
        sig = max((x1 - x0), (y1 - y0)) / 32.0
        r = int(sig * 2) + 1
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                yy, xx = int(cy) + dy, int(cx) + dx
                if 0 <= yy < H and 0 <= xx < W:
                    wgt = np.exp(-(dx * dx + dy * dy) / (2 * sig * sig))
                    heat[yy, xx] += p * wgt
                    count[yy, xx] += wgt
    heat = heat / np.maximum(count, 1e-6)
    peak = np.unravel_index(np.argmax(heat), heat.shape)
    return heat, (peak[1] * 8 + 4, peak[0] * 8 + 4)


def mine_hard_negatives(seed, records, zcache, img_label, train_imgs, X1, y, tr):
    """v2 mining protocol, re-run per seed on that seed's train images."""
    w = np.where(y[tr] == 1, (1 - y[tr]).sum() / max(y[tr].sum(), 1), 1.0)
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                         max_depth=None, min_samples_leaf=10,
                                         random_state=seed)
    hgb.fit(X1[tr], y[tr], sample_weight=w)
    rng = random.Random(seed + 1)
    train_list = sorted(train_imgs)
    mine_imgs = [i for i in train_list if img_label[i] == 1] + \
        rng.sample([i for i in train_list if img_label[i] == 0], 30)
    hard = []
    for i in mine_imgs:
        rec = records[i]; img = v3.read_image(rec, zcache)
        gt = [b for n, b in rec["objects"] if n == "human body"]
        coords = v3.windows_for(img, stride=48)
        feats = [v3.feature_v1(img, c) for c in coords]
        ok = [j for j, f in enumerate(feats) if f is not None]
        probs = hgb.predict_proba(np.array([feats[j] for j in ok]))[:, 1]
        for j, p in zip(ok, probs):
            if gt and max(v3.iou(coords[j], g) for g in gt) >= 0.2:
                continue
            hard.append((float(p), i, coords[j]))
    hard.sort(reverse=True)
    hard_sel, per_img = [], {}
    for p, i, box in hard:
        if per_img.get(i, 0) >= 12:
            continue
        if any(i == i2 and v3.iou(box, b2) > 0.5 for _, i2, b2 in hard_sel):
            continue
        hard_sel.append((p, i, box)); per_img[i] = per_img.get(i, 0) + 1
        if len(hard_sel) >= 1500:
            break
    return [h for h in hard_sel if h[0] > 0.01], len(hard_sel)


def run_seed(seed, records, zcache, img_label, X, X1, y, groups):
    t0 = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    v3.SEED = seed  # CropDS augmentation RNG
    sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=seed)
    trval_idx, test_idx = next(sss.split(np.zeros(len(records)), img_label))
    sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=seed)
    tr_rel, val_rel = next(sss2.split(np.zeros(len(trval_idx)),
                                      img_label[trval_idx]))
    train_imgs = set(trval_idx[tr_rel]); val_imgs = set(trval_idx[val_rel])
    test_imgs = set(test_idx)
    test_human = [i for i in sorted(test_imgs) if img_label[i] == 1]
    tr = np.array([g in train_imgs for g in groups])
    va = np.array([g in val_imgs for g in groups])
    te = np.array([g in test_imgs for g in groups])
    print(f"seed {seed}: train_imgs={len(train_imgs)} val={len(val_imgs)} "
          f"test={len(test_imgs)} test_human={len(test_human)}", flush=True)

    # positive sliding windows (v3: IoU>=0.4, stride 32, train human imgs)
    extra_X, extra_y = [], []
    for i in sorted(train_imgs):
        if img_label[i] != 1:
            continue
        rec = records[i]; img = v3.read_image(rec, zcache)
        gt = [b for n, b in rec["objects"] if n == "human body"]
        for c in v3.windows_for(img, stride=32):
            if max(v3.iou(c, g) for g in gt) >= 0.4:
                a = v3.crop_img(img, c)
                if a is not None:
                    extra_X.append(a); extra_y.append(1)
    n_pos_win = len(extra_y)

    hard_sel, n_mined = mine_hard_negatives(seed, records, zcache, img_label,
                                            train_imgs, X1, y, tr)
    for p, i, box in hard_sel:
        img = v3.read_image(records[i], zcache)
        a = v3.crop_img(img, box)
        if a is not None:
            extra_X.append(a); extra_y.append(0)
    n_hard = len(extra_y) - n_pos_win
    print(f"seed {seed}: pos_windows={n_pos_win} hard_mined={n_mined} "
          f"hard_used(score>0.01)={n_hard} t={time.time()-t0:.0f}s", flush=True)

    X_train = np.vstack([X[tr], np.array(extra_X, dtype=np.float32)])
    y_train = np.concatenate([y[tr], np.array(extra_y)])

    # train CNN exactly as v3
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = v3.SmallCNN()
    pos_w = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)],
                         dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loader = DataLoader(v3.CropDS(X_train, y_train, augment=True),
                        batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best_ap, best_state, best_epoch = -1, None, -1
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb.float())
            loss.backward(); opt.step()
        sched.step()
        ap = average_precision_score(y[va], predict(model, X[va]))
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), RES / f"model_stage06_seed{seed}.pt")
    print(f"seed {seed}: best_epoch={best_epoch} valAP={best_ap:.4f} "
          f"t={time.time()-t0:.0f}s", flush=True)

    out = dict(seed=seed, train_crops=int(len(y_train)),
               train_positives=int(y_train.sum()),
               positive_windows=int(n_pos_win), hard_negatives=int(n_hard),
               hard_mined_total=int(n_mined),
               test_crops=int(te.sum()), test_positives=int(y[te].sum()),
               best_epoch=int(best_epoch), best_val_ap=float(best_ap))
    examples = []
    for tag, tta in [("base", False), ("tta", True)]:
        p_val = predict(model, X[va], tta=tta)
        thr = v3.val_threshold(y[va], p_val)
        p_test = predict(model, X[te], tta=tta)
        m = v3.metrics_at(y[te], p_test, thr)
        m["roc_auc"] = float(roc_auc_score(y[te], p_test))
        m["ap"] = float(average_precision_score(y[te], p_test))
        loc = []
        for i in test_human:
            rec = records[i]; img = v3.read_image(rec, zcache)
            gt = [b for n, b in rec["objects"] if n == "human body"][0]
            cx, cy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
            heat, peak = heatmap(img, model, tta=tta)
            inside = gt[0] <= peak[0] <= gt[2] and gt[1] <= peak[1] <= gt[3]
            dist = float(np.hypot(peak[0] - cx, peak[1] - cy))
            loc.append(dict(image=rec["image"], inside=bool(inside),
                            dist_px=dist, peak=[int(peak[0]), int(peak[1])]))
            if seed == 42 and tag == "tta":
                examples.append((rec, img, gt, heat, peak, inside, dist))
        m["localization"] = dict(
            n=len(loc),
            peak_inside_rate=float(np.mean([r["inside"] for r in loc])),
            median_dist_px=float(np.median([r["dist_px"] for r in loc])),
            mean_dist_px=float(np.mean([r["dist_px"] for r in loc])),
            per_image=loc)
        out[tag] = m
        print(f"seed {seed} {tag}: P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} FAR={m['false_alarm_rate']*100:.2f}% "
              f"inside={m['localization']['peak_inside_rate']*100:.1f}% "
              f"med={m['localization']['median_dist_px']:.1f}px "
              f"t={time.time()-t0:.0f}s", flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    return out, examples


def agg(runs, tag, key, sub=None):
    vals = np.array([(r[tag][sub][key] if sub else r[tag][key])
                     for r in runs], float)
    return dict(mean=float(vals.mean()),
                std=float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                values=vals.tolist())


def main():
    t0 = time.time()
    print("torch", torch.__version__, flush=True)
    records = v3.load_annotations()
    zcache = {z: zipfile.ZipFile(DATA / z)
              for z in ["UATD_Test_1.zip", "UATD_Test_2.zip"]}
    img_label = np.array([1 if any(n == "human body" for n, _ in r["objects"])
                          else 0 for r in records])
    d = np.load(RES / "cache_base_crops.npz", allow_pickle=True)
    X1, y, groups = d["X"], d["y"], d["groups"]
    X = np.load(RES / "cache_base_crop_images.npy")
    print(f"base crops X={X.shape} X1={X1.shape} pos={int(y.sum())}", flush=True)

    runs, examples = [], []
    for seed in SEEDS:
        run, ex = run_seed(seed, records, zcache, img_label, X, X1, y, groups)
        runs.append(run)
        if ex:
            examples = ex

    summary = {}
    for tag in ["base", "tta"]:
        summary[tag] = {k: agg(runs, tag, k) for k in
                        ["precision", "recall", "f1", "false_alarm_rate",
                         "roc_auc", "ap"]}
        summary[tag]["peak_inside_rate"] = agg(runs, tag, "peak_inside_rate",
                                               "localization")
        summary[tag]["median_dist_px"] = agg(runs, tag, "median_dist_px",
                                             "localization")
        summary[tag]["mean_dist_px"] = agg(runs, tag, "mean_dist_px",
                                           "localization")

    v3m = json.loads((RES / "metrics_v3.json").read_text())
    s05 = json.loads((RES / "metrics_stage05_multiseed.json").read_text())
    out = dict(
        stage="0.6 multi-seed exact-v3 recipe + flip-TTA A/B",
        seeds=SEEDS, runs=runs, summary=summary,
        recipe="v3 exactly: base crops (flip positives) + positive windows "
               "IoU>=0.4 + hard negatives re-mined per seed (v2 protocol, "
               "train images only, score>0.01); SmallCNN GAP head; online "
               "augmentation; 30 epochs cosine; early stop val AP; "
               "threshold from validation only; center-Gaussian heatmap.",
        tta="flip test-time augmentation on same trained models; threshold "
            "re-chosen on validation TTA probs",
        comparison=dict(
            v3_single=dict(f1=v3m["v3"]["metrics"]["f1"],
                           precision=v3m["v3"]["metrics"]["precision"],
                           recall=v3m["v3"]["metrics"]["recall"],
                           false_alarm_rate=v3m["v3"]["metrics"]["false_alarm_rate"],
                           peak_inside_rate=v3m["localization"]["v3_cnn"]["peak_inside_rate"],
                           median_dist_px=v3m["localization"]["v3_cnn"]["median_dist_px"]),
            stage05_summary=s05["summary"]),
        comparability_note="Stage 0.6/v3 test positives are flip-augmented "
                           "(~60 = ~30 unique x2); stage 0.5 test positives "
                           "were not (30) and its crop/split recipe differed. "
                           "Compare 0.6 vs 0.5 as recipe-level, not identical-test.",
        runtime_s=round(time.time() - t0, 1))
    (RES / "metrics_stage06_multiseed.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    make_dashboard(out)
    make_heatmap_examples(examples)
    print("DONE", out["runtime_s"], "s", flush=True)


def make_heatmap_examples(examples):
    if not examples:
        return
    succ = [e for e in examples if e[5]][:2]
    fail = sorted([e for e in examples if not e[5]], key=lambda e: e[6])[:2]
    show = succ + fail
    fig, axes = plt.subplots(len(show), 2, figsize=(13, 5.2 * len(show)))
    if len(show) == 1:
        axes = axes[None, :]
    for row, (rec, img, gt, heat, peak, inside, dist) in enumerate(show):
        for col in range(2):
            ax = axes[row][col]
            ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
            if col == 1:
                ax.imshow(np.kron(heat, np.ones((8, 8))), cmap="inferno",
                          alpha=0.55, vmin=0, vmax=max(heat.max(), 1e-6))
            ax.add_patch(plt.Rectangle((gt[0], gt[1]), gt[2] - gt[0],
                                       gt[3] - gt[1], fill=False,
                                       edgecolor="lime", lw=2))
            ax.plot(peak[0], peak[1], "x", color="cyan", ms=14, mew=3)
            ax.set_title(f"{rec['image']} {'SUCCESS' if inside else 'FAIL'} "
                         f"dist={dist:.0f}px", fontsize=10)
            ax.axis("off")
    fig.suptitle("Stage 0.6 seed42 +TTA heatmap examples (green=GT, cyan x=peak)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG / "heatmap_stage06_examples.png", dpi=120)
    plt.close(fig)


def make_dashboard(out):
    s = out["summary"]; comp = out["comparison"]
    labels = ["v3\nsingle\nseed42", "Stage 0.5\nno hard neg\n3 seeds",
              "Stage 0.6\nhard neg\n3 seeds", "Stage 0.6\n+ flip TTA\n3 seeds"]
    colors = ["#facc15", "#fb923c", "#34d399", "#38bdf8"]
    def ms(d, scale=1.0):
        return d["mean"] * scale, d["std"] * scale
    panels = [
        ("Crop F1 (test)", [comp["v3_single"]["f1"],
                            comp["stage05_summary"]["f1"]["mean"],
                            s["base"]["f1"]["mean"], s["tta"]["f1"]["mean"]],
         [0, comp["stage05_summary"]["f1"]["std"], s["base"]["f1"]["std"],
          s["tta"]["f1"]["std"]], "{:.3f}", 1.05),
        ("Peak inside GT box %", [comp["v3_single"]["peak_inside_rate"] * 100,
                                  comp["stage05_summary"]["peak_inside_box_rate"]["mean"] * 100,
                                  s["base"]["peak_inside_rate"]["mean"] * 100,
                                  s["tta"]["peak_inside_rate"]["mean"] * 100],
         [0, comp["stage05_summary"]["peak_inside_box_rate"]["std"] * 100,
          s["base"]["peak_inside_rate"]["std"] * 100,
          s["tta"]["peak_inside_rate"]["std"] * 100], "{:.1f}%", 105),
        ("Precision / Recall", None, None, None, 1.05),
        ("False-alarm % (lower=better)",
         [comp["v3_single"]["false_alarm_rate"] * 100,
          comp["stage05_summary"]["false_alarm_rate"]["mean"] * 100,
          s["base"]["false_alarm_rate"]["mean"] * 100,
          s["tta"]["false_alarm_rate"]["mean"] * 100],
         [0, comp["stage05_summary"]["false_alarm_rate"]["std"] * 100,
          s["base"]["false_alarm_rate"]["std"] * 100,
          s["tta"]["false_alarm_rate"]["std"] * 100], "{:.2f}%", None),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(19, 6))
    fig.patch.set_facecolor("#0b1220")
    for ax in axes:
        ax.set_facecolor("#0b1220"); ax.tick_params(colors="white", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")
    for ax, (title, vals, errs, fmt, ymax) in zip(axes, panels):
        ax.set_title(title, color="white", fontsize=12)
        if vals is None:
            prec = [comp["v3_single"]["precision"],
                    comp["stage05_summary"]["precision"]["mean"],
                    s["base"]["precision"]["mean"], s["tta"]["precision"]["mean"]]
            rec = [comp["v3_single"]["recall"],
                   comp["stage05_summary"]["recall"]["mean"],
                   s["base"]["recall"]["mean"], s["tta"]["recall"]["mean"]]
            perr = [0, comp["stage05_summary"]["precision"]["std"],
                    s["base"]["precision"]["std"], s["tta"]["precision"]["std"]]
            rerr = [0, comp["stage05_summary"]["recall"]["std"],
                    s["base"]["recall"]["std"], s["tta"]["recall"]["std"]]
            x = np.arange(4); w = 0.36
            ax.bar(x - w / 2, prec, w, yerr=perr, capsize=3, color="#34d399",
                   label="precision", error_kw=dict(ecolor="white"))
            ax.bar(x + w / 2, rec, w, yerr=rerr, capsize=3, color="#38bdf8",
                   label="recall", error_kw=dict(ecolor="white"))
            for xi, v in zip(x - w / 2, prec):
                ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", color="white", fontsize=9)
            for xi, v in zip(x + w / 2, rec):
                ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", color="white", fontsize=9)
            ax.set_xticks(x, labels, color="white")
            ax.set_ylim(0, 1.08)
            ax.legend(facecolor="#0b1220", labelcolor="white", fontsize=9)
            continue
        bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=colors,
                      error_kw=dict(ecolor="white"))
        top = ymax if ymax else max(v + e for v, e in zip(vals, errs)) * 1.25
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + top * 0.015,
                    fmt.format(v), ha="center", color="white", fontsize=10)
        ax.set_ylim(0, top)
    # median distance annotation under peak panel
    med = [comp["v3_single"]["median_dist_px"],
           comp["stage05_summary"]["median_peak_distance_px"]["mean"],
           s["base"]["median_dist_px"]["mean"],
           s["tta"]["median_dist_px"]["mean"]]
    axes[1].set_xlabel("median peak dist: " +
                       " / ".join(f"{m:.0f}px" for m in med),
                       color="#cbd5e1", fontsize=9)
    fig.suptitle("Stage 0.6 — hard-negative mining restored, 3 seeds "
                 "(error bars = ±1 std; v3 single run has none)",
                 color="white", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.01, "Note: 0.6/v3 test positives flip-augmented; 0.5 not — "
                        "recipe-level comparison. Lake mannequin sonar, not surf.",
             ha="center", color="#94a3b8", fontsize=10)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(FIG / "stage06_dashboard.png", dpi=130,
                facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
