#!/usr/bin/env python3
"""Stage 0 baseline: human-body crop classification on UATD forward-looking sonar.

Bath sidescan archive (DOI 10.15125/BATH-01467, CC BY 4.0) is a 6.16 GB zip and
its README states the full labelled set was lost (only some 'target' example
subdirectories remain), so this baseline uses the labelled UATD fallback
(figshare 21331143; Xie et al., Sci Data 2022). Honest scope: crop classifier
component of a detector, not a surf-zone system.
"""
import io, json, pickle, random, time, zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score)
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED)
CROP = 48

def load_annotations():
    """Return list of dicts: zip, image name, objects, sonar metadata."""
    records = []
    for zname in ["UATD_Test_1.zip", "UATD_Test_2.zip"]:
        with zipfile.ZipFile(DATA / zname) as z:
            for n in z.namelist():
                if not n.endswith(".xml"):
                    continue
                root = ET.fromstring(z.read(n))
                objs = []
                for o in root.findall(".//object"):
                    bb = o.find("bndbox")
                    objs.append((o.findtext("name"),
                                 tuple(int(bb.findtext(k)) for k in
                                       ("xmin", "ymin", "xmax", "ymax"))))
                img = n.replace("annotations/", "images/").replace(".xml", ".bmp")
                records.append(dict(zip=zname, image=img, objects=objs,
                                    freq=root.findtext(".//frequency"),
                                    range_m=float(root.findtext(".//range"))))
    return records

def read_image(rec, zcache):
    z = zcache[rec["zip"]]
    return Image.open(io.BytesIO(z.read(rec["image"]))).convert("L")

def crop_feature(img, box):
    """Resize crop to CROPxCROP, percentile-normalize, add gradient channel."""
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.width, x1), min(img.height, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    c = img.crop((x0, y0, x1, y1)).resize((CROP, CROP), Image.BILINEAR)
    a = np.asarray(c, dtype=np.float32)
    lo, hi = np.percentile(a, [2, 98])
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    gx = np.gradient(a, axis=1); gy = np.gradient(a, axis=0)
    grad = np.sqrt(gx**2 + gy**2)
    small = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((24, 24)),
                       dtype=np.float32) / 255.0
    return np.concatenate([a.ravel(), grad.ravel(), small.ravel()])

def build_crops(records, zcache):
    """Positive = human body boxes. Negative = other objects + 1 background/image."""
    X, y, groups, meta = [], [], [], []
    rng = random.Random(SEED)
    for i, rec in enumerate(records):
        img = read_image(rec, zcache)
        for name, box in rec["objects"]:
            f = crop_feature(img, box)
            if f is None:
                continue
            X.append(f); y.append(1 if name == "human body" else 0)
            groups.append(i); meta.append((rec["image"], name, box))
            if name == "human body":  # flip augmentation for rare positives
                flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
                fb = (img.width - box[2], box[1], img.width - box[0], box[3])
                X.append(crop_feature(flipped, fb)); y.append(1)
                groups.append(i); meta.append((rec["image"], name + " (flip)", fb))
        # one background crop avoiding all boxes
        for _ in range(20):
            w = rng.randint(80, 200); h = rng.randint(50, 140)
            x = rng.randint(0, img.width - w); yy = rng.randint(0, img.height - h)
            if any(not (x + w < b[0] or x > b[2] or yy + h < b[1] or yy > b[3])
                   for _, b in rec["objects"]):
                continue
            f = crop_feature(img, (x, yy, x + w, yy + h))
            if f is not None:
                X.append(f); y.append(0); groups.append(i)
                meta.append((rec["image"], "background", (x, yy, x + w, yy + h)))
            break
    return np.array(X), np.array(y), np.array(groups), meta

def sample_grid(records, zcache):
    human = [r for r in records if any(n == "human body" for n, _ in r["objects"])][:6]
    other = [r for r in records if not any(n == "human body" for n, _ in r["objects"])][:6]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for ax, rec in zip(axes.ravel(), human + other):
        img = read_image(rec, zcache).resize((384, 386))
        ax.imshow(img, cmap="gray")
        sx, sy = 384 / 1024, 386 / 1028
        for name, b in rec["objects"]:
            col = "red" if name == "human body" else "cyan"
            ax.add_patch(plt.Rectangle((b[0]*sx, b[1]*sy), (b[2]-b[0])*sx,
                                       (b[3]-b[1])*sy, fill=False, edgecolor=col, lw=1.5))
            ax.text(b[0]*sx, b[1]*sy - 4, name, color=col, fontsize=7)
        ax.set_title(f"{rec['zip'][5:-4]} {Path(rec['image']).stem} {rec['freq']} {rec['range_m']:.0f}m",
                     fontsize=8)
        ax.axis("off")
    fig.suptitle("UATD forward-looking sonar samples (red = human body)", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "sample_grid.png", dpi=130); plt.close(fig)

def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(threshold=float(thr), precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                false_alarm_rate=float(fp / max(fp + tn, 1)),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))

def error_gallery(meta_test, y_test, p_test, thr, records_by_image, zcache):
    idx = np.arange(len(y_test))
    fps = idx[(y_test == 0) & (p_test >= thr)]
    fns = idx[(y_test == 1) & (p_test < thr)]
    fps = fps[np.argsort(-p_test[fps])][:6]; fns = fns[np.argsort(p_test[fns])][:6]
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    items = [("FALSE POSITIVE", i) for i in fps] + [("FALSE NEGATIVE", i) for i in fns]
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (label, i) in zip(axes.ravel(), items):
        img_name, cls, box = meta_test[i]
        rec = records_by_image[img_name]
        img = read_image(rec, zcache)
        pad = 30
        crop = img.crop((max(0, box[0]-pad), max(0, box[1]-pad),
                         min(img.width, box[2]+pad), min(img.height, box[3]+pad)))
        ax.imshow(crop, cmap="gray"); ax.axis("off")
        ax.set_title(f"{label}\ntrue={cls} p(human)={p_test[i]:.2f}", fontsize=9,
                     color="darkred" if label.startswith("FALSE P") else "darkorange")
    fig.suptitle("Error gallery (test crops)", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "error_gallery.png", dpi=130); plt.close(fig)
    return len(fps), len(fns)

def heatmap_proof(model, records, zcache, thr):
    """Sliding-window ensemble on one held-out-style human image -> heatmap."""
    cand = [r for r in records if any(n == "human body" for n, _ in r["objects"])]
    rec = cand[len(cand) // 2]
    img = read_image(rec, zcache)
    gt = [b for n, b in rec["objects"] if n == "human body"][0]
    heat = np.zeros((img.height // 8, img.width // 8), dtype=np.float32)
    count = np.zeros_like(heat)
    feats, coords = [], []
    for (w, h) in [(140, 70), (180, 90), (120, 110)]:
        for yy in range(0, img.height - h, 32):
            for x in range(0, img.width - w, 32):
                f = crop_feature(img, (x, yy, x + w, yy + h))
                if f is not None:
                    feats.append(f); coords.append((x, yy, w, h))
    probs = model.predict_proba(np.array(feats))[:, 1]
    for (x, yy, w, h), p in zip(coords, probs):
        heat[yy//8:(yy+h)//8, x//8:(x+w)//8] += p
        count[yy//8:(yy+h)//8, x//8:(x+w)//8] += 1
    heat = heat / np.maximum(count, 1)
    # smooth
    k = np.ones((9, 9), np.float32) / 81
    padded = np.pad(heat, 4, mode="edge")
    smooth = np.zeros_like(heat)
    for dy in range(9):
        for dx in range(9):
            smooth += padded[dy:dy+heat.shape[0], dx:dx+heat.shape[1]] * k[dy, dx]
    peak = np.unravel_index(np.argmax(smooth), smooth.shape)
    peak_xy = (peak[1] * 8, peak[0] * 8)
    inside = gt[0] <= peak_xy[0] <= gt[2] and gt[1] <= peak_xy[1] <= gt[3]
    cx, cy = (gt[0]+gt[2])/2, (gt[1]+gt[3])/2
    dist_px = float(np.hypot(peak_xy[0]-cx, peak_xy[1]-cy))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    axes[0].imshow(img, cmap="gray"); axes[0].set_title("Sonar image + ground truth")
    axes[0].add_patch(plt.Rectangle((gt[0], gt[1]), gt[2]-gt[0], gt[3]-gt[1],
                                    fill=False, edgecolor="red", lw=2))
    im = axes[1].imshow(smooth, cmap="inferno", vmin=0, vmax=max(smooth.max(), 1e-6))
    axes[1].set_title("Ensemble probability heatmap (simulated coords)")
    axes[1].plot(peak[1], peak[0], "c+", ms=16, mew=2)
    fig.colorbar(im, ax=axes[1], shrink=0.85)
    axes[2].imshow(img, cmap="gray")
    axes[2].imshow(np.ma.masked_where(smooth < thr, smooth), cmap="inferno",
                   alpha=0.65, extent=(0, img.width, img.height, 0),
                   vmin=0, vmax=max(smooth.max(), 1e-6))
    axes[2].add_patch(plt.Rectangle((gt[0], gt[1]), gt[2]-gt[0], gt[3]-gt[1],
                                    fill=False, edgecolor="cyan", lw=2))
    axes[2].plot(peak_xy[0], peak_xy[1], "c+", ms=16, mew=2)
    axes[2].set_title(f"Overlay: peak {'INSIDE' if inside else 'outside'} GT box")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "heatmap_proof.png", dpi=130); plt.close(fig)
    return dict(image=rec["image"], peak_inside_gt=bool(inside),
                peak_to_gt_center_px=dist_px, windows=int(len(coords)))

def main():
    t0 = time.time()
    records = load_annotations()
    zcache = {z: zipfile.ZipFile(DATA / z) for z in ["UATD_Test_1.zip", "UATD_Test_2.zip"]}
    class_counts = Counter(n for r in records for n, _ in r["objects"])
    human_imgs = sum(any(n == "human body" for n, _ in r["objects"]) for r in records)
    print(f"images={len(records)} human_images={human_imgs} classes={dict(class_counts)}")
    sample_grid(records, zcache)

    X, y, groups, meta = build_crops(records, zcache)
    print(f"crops={len(y)} pos={y.sum()} neg={(1-y).sum()} feat_dim={X.shape[1]}")
    # grouped split by image, stratified on image-level human presence
    img_label = np.array([1 if any(n == "human body" for n, _ in r["objects"]) else 0
                          for r in records])
    sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=SEED)
    trval_idx, test_idx = next(sss.split(np.zeros(len(records)), img_label))
    sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=SEED)
    tr_rel, val_rel = next(sss2.split(np.zeros(len(trval_idx)), img_label[trval_idx]))
    train_imgs, val_imgs = set(trval_idx[tr_rel]), set(trval_idx[val_rel])
    test_imgs = set(test_idx)
    tr = np.array([g in train_imgs for g in groups])
    va = np.array([g in val_imgs for g in groups])
    te = np.array([g in test_imgs for g in groups])
    print(f"split crops train={tr.sum()} val={va.sum()} test={te.sum()} "
          f"test_pos={y[te].sum()}")

    w = np.where(y[tr] == 1, (1 - y[tr]).sum() / max(y[tr].sum(), 1), 1.0)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                           max_depth=None, min_samples_leaf=10,
                                           random_state=SEED)
    model.fit(X[tr], y[tr], sample_weight=w)
    p_val = model.predict_proba(X[va])[:, 1]
    p_test = model.predict_proba(X[te])[:, 1]
    # threshold from validation F1 only
    prec, rec, thrs = precision_recall_curve(y[va], p_val)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    thr = float(thrs[np.argmax(f1s[:-1])]) if len(thrs) else 0.5
    m_thr = metrics_at(y[te], p_test, thr)
    m_05 = metrics_at(y[te], p_test, 0.5)
    auc = float(roc_auc_score(y[te], p_test))
    ap = float(average_precision_score(y[te], p_test))
    print("val-threshold", m_thr); print("0.5", m_05); print(f"AUC={auc:.3f} AP={ap:.3f}")

    # curves + confusion
    fpr, tpr, _ = roc_curve(y[te], p_test)
    p_prec, p_rec, _ = precision_recall_curve(y[te], p_test)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].plot(fpr, tpr); axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_title(f"ROC (AUC={auc:.3f})"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[1].plot(p_rec, p_prec); axes[1].set_title(f"Precision-Recall (AP={ap:.3f})")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    cm = confusion_matrix(y[te], (p_test >= thr).astype(int))
    axes[2].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        axes[2].text(j, i, str(v), ha="center", va="center", fontsize=14)
    axes[2].set_xticks([0, 1], ["pred other", "pred human"])
    axes[2].set_yticks([0, 1], ["true other", "true human"])
    axes[2].set_title(f"Confusion @ thr={thr:.2f} (val-chosen)")
    fig.tight_layout(); fig.savefig(FIG / "curves_confusion.png", dpi=130); plt.close(fig)

    meta_test = [meta[i] for i in np.where(te)[0]]
    by_image = {r["image"]: r for r in records}
    nfp, nfn = error_gallery(meta_test, y[te], p_test, thr, by_image, zcache)
    with open(RES / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    heat = heatmap_proof(model, records, zcache, thr)
    print("heatmap", heat)

    results = dict(
        dataset="UATD Test_1+Test_2 (figshare 21331143)",
        bath_note="Bath archive 6.16GB zip, CC BY 4.0, full labels lost per README; not downloaded",
        images=len(records), human_images=int(human_imgs),
        class_object_counts=dict(class_counts),
        crops=int(len(y)), positive_crops=int(y.sum()),
        split="grouped by image, stratified on human presence; 60/20/20 train/val/test",
        test_crops=int(te.sum()), test_positive_crops=int(y[te].sum()),
        model="HistGradientBoosting on 48x48 normalized crop + gradient features, class-weighted, flip-augmented positives",
        metrics_val_threshold=m_thr, metrics_0p5=m_05,
        roc_auc=auc, average_precision=ap, heatmap=heat,
        runtime_s=round(time.time() - t0, 1))
    (RES / "metrics.json").write_text(json.dumps(results, indent=2))
    np.savez(RES / "test_predictions.npz", y=y[te], p=p_test)
    dashboard(results, class_counts)
    print(json.dumps(results, indent=2))

def dashboard(r, class_counts):
    m = r["metrics_val_threshold"]
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#0b1d2a")
    fig.text(0.5, 0.96, "Stage 0 — Can software spot a human body in sonar?",
             ha="center", fontsize=22, color="white", weight="bold")
    fig.text(0.5, 0.925, "UATD forward-looking sonar · crop classifier baseline · honest first proof",
             ha="center", fontsize=13, color="#9fd8ef")
    cards = [(f"{r['images']:,}", "sonar images"),
             (f"{r['human_images']}", "with human body"),
             (f"{m['recall']:.0%}", "recall (test)"),
             (f"{m['precision']:.0%}", "precision (test)"),
             (f"{m['false_alarm_rate']:.1%}", "false-alarm rate"),
             (f"{r['roc_auc']:.2f}", "ROC AUC")]
    for i, (v, label) in enumerate(cards):
        x = 0.04 + i * 0.157
        fig.patches.append(plt.Rectangle((x, 0.80), 0.14, 0.09, transform=fig.transFigure,
                                         facecolor="#123a52", edgecolor="#2e7ea6", lw=1.5,
                                         figure=fig))
        fig.text(x + 0.07, 0.855, v, ha="center", fontsize=20, color="white", weight="bold")
        fig.text(x + 0.07, 0.82, label, ha="center", fontsize=10, color="#9fd8ef")
    for path, rect, title in [
            (FIG / "sample_grid.png", [0.03, 0.30, 0.46, 0.46], "Real sonar samples"),
            (FIG / "heatmap_proof.png", [0.51, 0.30, 0.46, 0.46], "Heatmap localization proof"),
            (FIG / "curves_confusion.png", [0.03, 0.06, 0.46, 0.20], "ROC / PR / confusion"),
            (FIG / "error_gallery.png", [0.51, 0.06, 0.46, 0.20], "Errors we must fix")]:
        ax = fig.add_axes(rect); ax.imshow(Image.open(path)); ax.axis("off")
        ax.set_title(title, color="white", fontsize=12)
    fig.text(0.5, 0.015,
             "Limit: lake/shallow-water mannequin sonar ≠ surf-zone swimmer. Next: tracking + simulator, then pool trials.",
             ha="center", fontsize=11, color="#ffd479")
    fig.savefig(FIG / "stage0_dashboard.png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

if __name__ == "__main__":
    main()
