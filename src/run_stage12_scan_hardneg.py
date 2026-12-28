#!/usr/bin/env python3
"""Stage 1.2 pilot: scan-level hard-negative mining + fine-tune (seed 7).

Stage 1.1 showed false peaks are clutter-driven and coincide across models
(q96=0.74 same-view), so voting cannot rescue a weak detector; scan-level
hard negatives / a better detector are the critical path. This pilot tests
the cheapest version of that fix on the WORST seed (7: 51.0% absent-scan
peak alarm in Stage 1.1's shared set, vs 11.2% seed 42).

Protocol (no test leakage):
- Exact Stage 0.6 seed-7 grouped 60/20/20 split.
- Mine with the saved Stage 0.6 seed-7 model on TRAIN images only:
  120 sampled train target-absent scans + all train human scans
  (windows with IoU>=0.2 vs a human box excluded). Per scan keep up to 4
  NMS-deduped (IoU>0.5) highest-probability windows with prob>=0.10;
  cap 800 overall by probability. These are windows the full scan
  pipeline actually fires on -- unlike Stage 0.6's HGB-mined crop negatives.
- Fine-tune the saved model (lr 3e-4, 12 epochs, cosine, early stop on
  validation-crop AP) on mined negatives + replay (all train base-crop
  positives + equal-count sampled train base negatives) to limit forgetting.
- Paired evaluation, baseline vs fine-tuned, sharing identical crops:
  threshold = validation FAR<=2% cap per model (Stage 0.7 policy);
  crop metrics on test crops; per-scan alarm / false pins on the SAME
  100 held-out absent test scans Stage 0.8 sampled for seed 7;
  peak-inside-box on all 30 held-out test human scans.

Predeclared gate: adopt only if absent-scan peak alarm falls >=10 points
AND peak-inside rate falls <=10 points (<=3 of 30 images). Anything else
is reported as mixed/rejected. Single-seed pilot, lake clutter, not surf.
"""
import copy, json, os, random, sys, time, zipfile
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_stage0_v3 as v3
import run_stage08_perscan_far as s08
import run_stage09_confirmation as s09
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
SEED = 7
MINE_ABSENT, PER_SCAN, CAP, MIN_PROB = 120, 4, 800, 0.10
EPOCHS, LR = 12, 3e-4
torch.set_num_threads(4)


def predict_batched(model, X, bs=128):
    return np.concatenate([s08.predict_fast(model, X[i:i + bs])
                           for i in range(0, len(X), bs)])


def scan_probs(img, model):
    coords, crops = s09.fast_crops(img)
    return coords, crops, predict_batched(model, crops)


def main():
    t0 = time.time()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    v3.SEED = SEED
    records = v3.load_annotations()
    zcache = {z: zipfile.ZipFile(DATA / z)
              for z in ["UATD_Test_1.zip", "UATD_Test_2.zip"]}
    lab = np.array([1 if any(n == "human body" for n, _ in r["objects"]) else 0
                    for r in records])
    sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=SEED)
    trval, test = next(sss.split(np.zeros(len(records)), lab))
    sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=SEED)
    tr_rel, val_rel = next(sss2.split(np.zeros(len(trval)), lab[trval]))
    train_imgs, val_imgs, test_imgs = (set(trval[tr_rel]), set(trval[val_rel]),
                                       set(test))
    d = np.load(RES / "cache_base_crops.npz", allow_pickle=True)
    y, groups = d["y"], d["groups"]
    X = np.load(RES / "cache_base_crop_images.npy")
    tr = np.array([g in train_imgs for g in groups])
    va = np.array([g in val_imgs for g in groups])
    te = np.array([g in test_imgs for g in groups])
    print(f"train={len(train_imgs)} val={len(val_imgs)} test={len(test_imgs)}",
          flush=True)

    base = v3.SmallCNN()
    base.load_state_dict(torch.load(RES / f"model_stage06_seed{SEED}.pt",
                                    weights_only=True))
    base.eval(); base = base.to(memory_format=torch.channels_last)

    eval_only = os.environ.get('STAGE12_EVAL_ONLY') == '1'
    ckpt_path = RES / 'stage12_checkpoint.json'
    if eval_only:
        ckpt = json.loads(ckpt_path.read_text())
        mining_info, finetune_info = ckpt['mining'], ckpt['finetune']
        model = v3.SmallCNN()
        model.load_state_dict(torch.load(RES / f'model_stage12_seed{SEED}.pt', weights_only=True))
        model.eval(); model = model.to(memory_format=torch.channels_last)
        print('eval-only: loaded checkpoint', ckpt, flush=True)
    else:
        # ---- mine scan-level hard negatives on TRAIN scans only ----
        rng = np.random.default_rng(7001)
        train_absent = sorted(i for i in train_imgs if lab[i] == 0)
        train_human = sorted(i for i in train_imgs if lab[i] == 1)
        mine_absent = sorted(rng.choice(train_absent, MINE_ABSENT,
                                        replace=False).tolist())
        mined = []  # (prob, crop, image_idx, box, source)
        for n, i in enumerate(mine_absent + train_human):
            rec = records[i]; img = v3.read_image(rec, zcache)
            gt = [b for nm, b in rec["objects"] if nm == "human body"]
            coords, crops, probs = scan_probs(img, base)
            order = np.argsort(-probs)
            kept = []
            for j in order:
                if probs[j] < MIN_PROB or len(kept) >= PER_SCAN:
                    break
                if gt and max(v3.iou(coords[j], g) for g in gt) >= 0.2:
                    continue
                if any(v3.iou(coords[j], coords[k]) > 0.5 for k in kept):
                    continue
                kept.append(j)
            for j in kept:
                mined.append((float(probs[j]), crops[j].copy(), int(i),
                              [int(v) for v in coords[j]],
                              "absent" if not gt else "human_bg"))
            if (n + 1) % 50 == 0:
                print(f"mine {n+1}/{len(mine_absent)+len(train_human)} "
                      f"kept={len(mined)} t={time.time()-t0:.0f}s", flush=True)
        mined.sort(key=lambda m: -m[0])
        mined = mined[:CAP]
        mine_probs = np.array([m[0] for m in mined])
        print(f"mined={len(mined)} prob median={np.median(mine_probs):.3f} "
              f"p90={np.percentile(mine_probs,90):.3f} "
              f"from_absent={sum(m[4]=='absent' for m in mined)}", flush=True)

        # ---- fine-tune with replay ----
        pos_idx = np.where(tr & (y == 1))[0]
        neg_idx = np.where(tr & (y == 0))[0]
        replay_neg = rng.choice(neg_idx, min(len(neg_idx), len(mined)),
                                replace=False)
        X_ft = np.vstack([np.array([m[1] for m in mined], dtype=np.float32),
                          X[pos_idx], X[replay_neg]])
        y_ft = np.concatenate([np.zeros(len(mined), int),
                               np.ones(len(pos_idx), int),
                               np.zeros(len(replay_neg), int)])
        print(f"ft set={len(y_ft)} pos={int(y_ft.sum())} neg={int((y_ft==0).sum())}",
              flush=True)

        model = v3.SmallCNN()
        model.load_state_dict(torch.load(RES / f"model_stage06_seed{SEED}.pt",
                                         weights_only=True))
        pos_w = torch.tensor([(y_ft == 0).sum() / max((y_ft == 1).sum(), 1)],
                             dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        loader = DataLoader(v3.CropDS(X_ft, y_ft, augment=True), batch_size=64,
                            shuffle=True,
                            generator=torch.Generator().manual_seed(SEED))
        best_ap, best_state, best_epoch = -1, None, -1
        for epoch in range(EPOCHS):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb.float())
                loss.backward(); opt.step()
            sched.step()
            ap = average_precision_score(y[va], v3.predict(model, X[va]))
            print(f"epoch {epoch} valAP={ap:.4f}", flush=True)
            if ap > best_ap:
                best_ap, best_epoch = ap, epoch
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        torch.save(model.state_dict(), RES / f"model_stage12_seed{SEED}.pt")
        model.eval(); model = model.to(memory_format=torch.channels_last)
        print(f"best_epoch={best_epoch} valAP={best_ap:.4f} t={time.time()-t0:.0f}s",
              flush=True)

        mining_info = dict(n_scans=len(mine_absent) + len(train_human),
                           n_absent_scans=len(mine_absent),
                           n_human_scans=len(train_human), n_mined=len(mined),
                           from_absent=int(sum(m[4] == 'absent' for m in mined)),
                           prob_median=float(np.median(mine_probs)),
                           prob_p90=float(np.percentile(mine_probs, 90)),
                           prob_max=float(mine_probs.max()))
        finetune_info = dict(n=int(len(y_ft)), positives=int(y_ft.sum()),
                             best_epoch=int(best_epoch), best_val_ap=float(best_ap))
        ckpt_path.write_text(json.dumps(dict(mining=mining_info, finetune=finetune_info), indent=2))
    # ---- paired evaluation ----
    models = {"baseline_stage06": base, "finetuned_stage12": model}
    thr, crop_metrics = {}, {}
    for name, m in models.items():
        thr[name] = s08.thr_far_cap(y[va], predict_batched(m, X[va]), 0.02)
        p_te = predict_batched(m, X[te])
        cm = v3.metrics_at(y[te], p_te, thr[name])
        cm["roc_auc"] = float(roc_auc_score(y[te], p_te))
        cm["ap"] = float(average_precision_score(y[te], p_te))
        crop_metrics[name] = cm
        print(name, "thr", round(thr[name], 4), cm, flush=True)

    absent_all = [i for i in sorted(test_imgs) if lab[i] == 0]
    absent_test = sorted(np.random.default_rng(SEED).choice(
        absent_all, size=min(100, len(absent_all)), replace=False).tolist())
    human_test = [i for i in sorted(test_imgs) if lab[i] == 1]
    partial_path = RES / 'stage12_eval_partial.json'
    per_scan = (json.loads(partial_path.read_text())
                if partial_path.exists() else {name: [] for name in models})
    done = {s['image'] for s in per_scan['baseline_stage06']}
    print(f'eval resume: {len(done)} scans already done', flush=True)
    for n, i in enumerate(absent_test + human_test):
        if records[i]['image'] in done:
            continue
        rec = records[i]; img = v3.read_image(rec, zcache)
        gt = [b for nm, b in rec["objects"] if nm == "human body"]
        coords, crops = s09.fast_crops(img)
        for name, m in models.items():
            probs = predict_batched(m, crops)
            heat, peak = s08.fast_heat(img, coords, probs)
            pins = s08.clustered_pins(coords, probs, thr[name])
            per_scan[name].append(dict(
                image=rec["image"], present=bool(gt),
                heatmap_peak=float(heat.max()),
                alarm=bool(heat.max() >= thr[name]),
                false_pins=int(len(pins)) if not gt else None,
                peak_xy=[int(peak[0]), int(peak[1])],
                peak_inside=(any(b[0] <= peak[0] <= b[2] and
                                 b[1] <= peak[1] <= b[3] for b in gt)
                             if gt else None),
                peak_dist_px=(float(min(np.hypot(
                    peak[0] - (b[0] + b[2]) / 2,
                    peak[1] - (b[1] + b[3]) / 2) for b in gt)) if gt else None)))
        if (n + 1) % 10 == 0:
            partial_path.write_text(json.dumps(per_scan))
            print(f"eval {n+1}/{len(absent_test)+len(human_test)} "
                  f"t={time.time()-t0:.0f}s", flush=True)

    summary = {}
    for name in models:
        ab = [s for s in per_scan[name] if not s["present"]]
        pr = [s for s in per_scan[name] if s["present"]]
        summary[name] = dict(
            threshold_far_le_2pct=float(thr[name]),
            crop_test=crop_metrics[name],
            absent_n=len(ab),
            absent_alarm_rate=float(np.mean([s["alarm"] for s in ab])),
            absent_alarm_k=int(sum(s["alarm"] for s in ab)),
            false_pins_per_scan=float(np.mean([s["false_pins"] for s in ab])),
            frac_any_false_pin=float(np.mean([s["false_pins"] > 0 for s in ab])),
            human_n=len(pr),
            peak_inside_rate=float(np.mean([s["peak_inside"] for s in pr])),
            peak_inside_k=int(sum(s["peak_inside"] for s in pr)),
            median_peak_dist_px=float(np.median([s["peak_dist_px"] for s in pr])),
            present_alarm_rate=float(np.mean([s["alarm"] for s in pr])),
            present_alarm_and_inside_rate=float(np.mean(
                [s["alarm"] and s["peak_inside"] for s in pr])),
            heatmap_peak_median_absent=float(np.median(
                [s["heatmap_peak"] for s in ab])),
            heatmap_peak_median_present=float(np.median(
                [s["heatmap_peak"] for s in pr])),
            heatmap_peak_auc_present_vs_absent=float(roc_auc_score(
                [0] * len(ab) + [1] * len(pr),
                [s["heatmap_peak"] for s in ab + pr])))
    b, f = summary["baseline_stage06"], summary["finetuned_stage12"]
    delta = dict(
        absent_alarm_pp=round(100 * (f["absent_alarm_rate"] - b["absent_alarm_rate"]), 2),
        false_pins_per_scan=round(f["false_pins_per_scan"] - b["false_pins_per_scan"], 3),
        peak_inside_pp=round(100 * (f["peak_inside_rate"] - b["peak_inside_rate"]), 2),
        crop_f1=round(f["crop_test"]["f1"] - b["crop_test"]["f1"], 4),
        crop_recall=round(f["crop_test"]["recall"] - b["crop_test"]["recall"], 4))
    gate = bool(delta["absent_alarm_pp"] <= -10 and delta["peak_inside_pp"] >= -10)
    out = dict(
        stage="1.2 scan-level hard-negative mining + fine-tune pilot (seed 7, worst seed)",
        method=("Mine top scan-pipeline false windows on train scans only "
                "(120 absent + all human, IoU>=0.2 vs human excluded, "
                "NMS IoU>0.5, <=4/scan, prob>=0.10, cap 800); fine-tune "
                "Stage 0.6 seed-7 model lr3e-4 x12 epochs with replay "
                "(all train base positives + equal sampled base negatives), "
                "early stop val AP; paired eval vs baseline on identical "
                "crops, FAR<=2% val threshold per model, same 100 absent "
                "test scans as Stage 0.8 seed 7 + all 30 test human scans."),
        limits=("Single-seed pilot (worst seed chosen deliberately); "
                "fine-tune not full retrain; replay has no positive sliding "
                "windows; lake clutter, not surf/bubbles; near-duplicate "
                "frames may correlate scans."),
        gate="adopt iff absent alarm -10pp or more AND peak-inside drop <=10pp",
        gate_passed=gate, seed=SEED,
        mining=mining_info, finetune=finetune_info,
        summary=summary, delta_finetuned_minus_baseline=delta,
        per_scan=per_scan, runtime_s=round(time.time() - t0, 1))
    (RES / "metrics_stage12_scan_hardneg.json").write_text(
        json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in
                      ["gate_passed", "mining", "summary", "delta_finetuned_minus_baseline"]},
                     indent=2), flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    labels = ["baseline\nStage 0.6", "fine-tuned\nStage 1.2"]
    panels = [("Absent-scan peak alarm %\n(100 held-out, lower better)",
               [100 * b["absent_alarm_rate"], 100 * f["absent_alarm_rate"]]),
              ("False pins / absent scan\n(lower better)",
               [b["false_pins_per_scan"], f["false_pins_per_scan"]]),
              ("Peak inside body box %\n(30 held-out human, higher better)",
               [100 * b["peak_inside_rate"], 100 * f["peak_inside_rate"]])]
    for ax, (title, vals) in zip(axes, panels):
        bars = ax.bar(labels, vals, color=["#c0392b", "#2471a3"])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}",
                    ha="center", va="bottom", fontweight="bold")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.25 + 1)
    fig.suptitle("Stage 1.2 — scan-level hard negatives, seed 7 pilot "
                 "(paired, lake clutter not surf)\n"
                 f"predeclared gate {'passed' if gate else 'NOT passed'} BUT present alarm "
                 f"{100*f['present_alarm_rate']:.0f}% (thr artifact) — do not adopt: alarm "
                 f"{delta['absent_alarm_pp']:+.1f}pp, peak-inside "
                 f"{delta['peak_inside_pp']:+.1f}pp")
    fig.tight_layout()
    fig.savefig(FIG / "stage12_dashboard.png", dpi=130)
    print("dashboard saved; DONE", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
