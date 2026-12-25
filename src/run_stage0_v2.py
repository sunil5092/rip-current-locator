#!/usr/bin/env python3
"""Stage 0 v2: fix heatmap localization.

PyTorch CPU install was attempted 2026-12-24 and failed (download read
timeouts from download-r2.pytorch.org; approval timed out), so v2 uses the
documented fallback: HistGradientBoosting with (a) hard-negative mining from
v1 sliding-window false positives on TRAIN images only, (b) jittered positive
boxes, (c) box/context features, and (d) center-Gaussian heatmap aggregation
instead of v1's area-averaged smear. Same grouped split (seed 42) as v1.
Localization metric: heatmap peak-inside-GT-box rate + median peak-to-center
distance over all held-out test human images, v1 vs v2 on identical images.
"""
import io, json, pickle, random, time, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, precision_recall_curve,
                             roc_auc_score, average_precision_score)
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
SEED = 42
random.seed(SEED); np.random.seed(SEED)
CROP = 48
SCALES = [(140, 70), (180, 90), (120, 110)]
STRIDE = 32

def load_annotations():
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
                records.append(dict(zip=zname, image=img, objects=objs))
    return records

def read_image(rec, zcache):
    return Image.open(io.BytesIO(zcache[rec["zip"]].read(rec["image"]))).convert("L")

def crop_array(img, box):
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.width, x1), min(img.height, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    c = img.crop((x0, y0, x1, y1)).resize((CROP, CROP), Image.BILINEAR)
    a = np.asarray(c, dtype=np.float32)
    lo, hi = np.percentile(a, [2, 98])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1), (x1 - x0, y1 - y0)

def feature_v1(img, box):
    r = crop_array(img, box)
    if r is None:
        return None
    a, _ = r
    gx = np.gradient(a, axis=1); gy = np.gradient(a, axis=0)
    grad = np.sqrt(gx**2 + gy**2)
    small = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((24, 24)),
                       dtype=np.float32) / 255.0
    return np.concatenate([a.ravel(), grad.ravel(), small.ravel()])

def feature_v2(img, box):
    """v1 features + box geometry + bright-blob/shadow context stats."""
    r = crop_array(img, box)
    if r is None:
        return None
    a, (w, h) = r
    gx = np.gradient(a, axis=1); gy = np.gradient(a, axis=0)
    grad = np.sqrt(gx**2 + gy**2)
    small = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((24, 24)),
                       dtype=np.float32) / 255.0
    base = np.concatenate([a.ravel(), grad.ravel(), small.ravel()])
    bright = a > 0.7
    ys, xs = np.nonzero(bright)
    if len(xs):
        cx, cy = xs.mean() / CROP, ys.mean() / CROP
        spread_x, spread_y = xs.std() / CROP, ys.std() / CROP
    else:
        cx = cy = 0.5; spread_x = spread_y = 0.0
    extra = np.array([
        a.mean(), a.max(), bright.mean(),
        a[:CROP//2].mean(), a[CROP//2:].mean(),          # top vs bottom (shadow)
        a[CROP//2:].mean() - a[:CROP//2].mean(),
        cx, cy, spread_x, spread_y,
        a[:, :CROP//2].mean(), a[:, CROP//2:].mean(),
    ], dtype=np.float32)
    return np.concatenate([base, extra])

def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(union, 1)

def build_base_crops(records, zcache):
    """Identical crop set to v1 (same RNG sequence)."""
    X, y, groups, meta = [], [], [], []
    rng = random.Random(SEED)
    for i, rec in enumerate(records):
        img = read_image(rec, zcache)
        for name, box in rec["objects"]:
            f = feature_v1(img, box)
            if f is None:
                continue
            X.append(f); y.append(1 if name == "human body" else 0)
            groups.append(i); meta.append((rec["image"], name, box))
            if name == "human body":
                flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
                fb = (img.width - box[2], box[1], img.width - box[0], box[3])
                X.append(feature_v1(flipped, fb)); y.append(1)
                groups.append(i); meta.append((rec["image"], name + " (flip)", fb))
        for _ in range(20):
            w = rng.randint(80, 200); h = rng.randint(50, 140)
            x = rng.randint(0, img.width - w); yy = rng.randint(0, img.height - h)
            if any(not (x + w < b[0] or x > b[2] or yy + h < b[1] or yy > b[3])
                   for _, b in rec["objects"]):
                continue
            f = feature_v1(img, (x, yy, x + w, yy + h))
            if f is not None:
                X.append(f); y.append(0); groups.append(i)
                meta.append((rec["image"], "background", (x, yy, x + w, yy + h)))
            break
    return np.array(X), np.array(y), np.array(groups), meta

def windows_for(img, stride=STRIDE):
    coords = []
    for (w, h) in SCALES:
        for yy in range(0, img.height - h, stride):
            for x in range(0, img.width - w, stride):
                coords.append((x, yy, x + w, yy + h))
    return coords

def heatmap(img, model, feat_fn, mode):
    coords = windows_for(img)
    feats = [feat_fn(img, c) for c in coords]
    ok = [i for i, f in enumerate(feats) if f is not None]
    probs = model.predict_proba(np.array([feats[i] for i in ok]))[:, 1]
    H, W = img.height // 8, img.width // 8
    heat = np.zeros((H, W), np.float32); count = np.zeros((H, W), np.float32)
    for j, i in enumerate(ok):
        x0, y0, x1, y1 = coords[i]; p = float(probs[j])
        if mode == "area":  # v1 aggregation
            heat[y0//8:y1//8, x0//8:x1//8] += p
            count[y0//8:y1//8, x0//8:x1//8] += 1
        else:  # center-Gaussian, log-odds weight
            cx, cy = (x0 + x1) / 16.0, (y0 + y1) / 16.0
            sig = max((x1 - x0), (y1 - y0)) / 32.0
            r = int(sig * 2) + 1
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    yy, xx = int(cy) + dy, int(cx) + dx
                    if 0 <= yy < H and 0 <= xx < W:
                        wgt = np.exp(-(dx*dx + dy*dy) / (2 * sig * sig))
                        heat[yy, xx] += p * wgt
                        count[yy, xx] += wgt
    heat = heat / np.maximum(count, 1e-6)
    if mode == "area":
        k = np.ones((9, 9), np.float32) / 81
        padded = np.pad(heat, 4, mode="edge")
        smooth = np.zeros_like(heat)
        for dy in range(9):
            for dx in range(9):
                smooth += padded[dy:dy+H, dx:dx+W] * k[dy, dx]
        heat = smooth
    peak = np.unravel_index(np.argmax(heat), heat.shape)
    return heat, (peak[1] * 8 + 4, peak[0] * 8 + 4)

def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(threshold=float(thr),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                false_alarm_rate=float(fp / max(fp + tn, 1)),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))

def val_threshold(y, p):
    prec, rec, thrs = precision_recall_curve(y, p)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(thrs[np.argmax(f1s[:-1])]) if len(thrs) else 0.5

def train_hgb(X, y):
    w = np.where(y == 1, (1 - y).sum() / max(y.sum(), 1), 1.0)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                       min_samples_leaf=10, random_state=SEED)
    m.fit(X, y, sample_weight=w)
    return m

def main():
    t0 = time.time()
    records = load_annotations()
    zcache = {z: zipfile.ZipFile(DATA / z) for z in ["UATD_Test_1.zip", "UATD_Test_2.zip"]}
    img_label = np.array([1 if any(n == "human body" for n, _ in r["objects"]) else 0
                          for r in records])
    sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=SEED)
    trval_idx, test_idx = next(sss.split(np.zeros(len(records)), img_label))
    sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=SEED)
    tr_rel, val_rel = next(sss2.split(np.zeros(len(trval_idx)), img_label[trval_idx]))
    train_imgs, val_imgs, test_imgs = set(trval_idx[tr_rel]), set(trval_idx[val_rel]), set(test_idx)
    test_human = [i for i in sorted(test_imgs) if img_label[i] == 1]
    print(f"images={len(records)} train={len(train_imgs)} val={len(val_imgs)} "
          f"test={len(test_imgs)} test_human={len(test_human)}", flush=True)

    cache = RES / "cache_base_crops.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        X1, y, groups = d["X"], d["y"], d["groups"]
        meta = [tuple(m) if not isinstance(m[2], tuple) else m for m in d["meta"].tolist()]
        meta = [(m[0], m[1], tuple(m[2])) for m in meta]
        print("loaded cached base crops", X1.shape, flush=True)
    else:
        X1, y, groups, meta = build_base_crops(records, zcache)
        np.savez_compressed(cache, X=X1, y=y, groups=groups,
                            meta=np.array(meta, dtype=object))
    tr = np.array([g in train_imgs for g in groups])
    va = np.array([g in val_imgs for g in groups])
    te = np.array([g in test_imgs for g in groups])
    print(f"crops={len(y)} train={tr.sum()} val={va.sum()} test={te.sum()}", flush=True)

    # --- v1 model retrained on train split (identical protocol) ---
    with open(RES / "model.pkl", "rb") as fh:
        v1 = pickle.load(fh)  # exact v1 model saved by run_stage0.py
    thr1 = val_threshold(y[va], v1.predict_proba(X1[va])[:, 1])
    p1_test = v1.predict_proba(X1[te])[:, 1]
    m1 = metrics_at(y[te], p1_test, thr1)
    print("v1", m1, "auc", roc_auc_score(y[te], p1_test), flush=True)

    # --- hard-negative mining on TRAIN images with v1 sliding windows ---
    rng = random.Random(SEED + 1)
    train_list = sorted(train_imgs)
    hard_cache = RES / "hard_negatives.json"
    if hard_cache.exists():
        by_img_idx = {r["image"]: i for i, r in enumerate(records)}
        hard_sel = [(d["score"], by_img_idx[d["image"]], tuple(d["box"]))
                    for d in json.loads(hard_cache.read_text())]
        print(f"loaded cached hard negatives={len(hard_sel)}", flush=True)
        mine_imgs = []
    else:
        mine_imgs = [i for i in train_list if img_label[i] == 1] + \
                    rng.sample([i for i in train_list if img_label[i] == 0], 30)
    hard = []  # (score, image_idx, box)
    for i in mine_imgs:
        rec = records[i]; img = read_image(rec, zcache)
        gt = [b for n, b in rec["objects"] if n == "human body"]
        coords = windows_for(img, stride=48)
        feats = [feature_v1(img, c) for c in coords]
        ok = [j for j, f in enumerate(feats) if f is not None]
        probs = v1.predict_proba(np.array([feats[j] for j in ok]))[:, 1]
        for j, p in zip(ok, probs):
            if gt and max(iou(coords[j], g) for g in gt) >= 0.2:
                continue
            hard.append((float(p), i, coords[j]))
    hard.sort(reverse=True)
    # cap per image to avoid near-duplicates dominating
    per_img = {}
    if mine_imgs:
        hard_sel = []
    for p, i, box in hard:
        if per_img.get(i, 0) >= 12:
            continue
        if any(i == i2 and iou(box, b2) > 0.5 for _, i2, b2 in hard_sel):
            continue
        hard_sel.append((p, i, box)); per_img[i] = per_img.get(i, 0) + 1
        if len(hard_sel) >= 1500:
            break
    print(f"mined hard negatives={len(hard_sel)} score range "
          f"{hard_sel[-1][0]:.3f}-{hard_sel[0][0]:.3f}", flush=True)
    (RES / "hard_negatives.json").write_text(json.dumps(
        [dict(score=p_, image=records[i]["image"], box=list(b)) for p_, i, b in hard_sel]))

    # --- v2 training set: base crops (v2 features) + jittered positives + hard negs ---
    by_image = {r["image"]: r for r in records}
    # base crops recomputed with v2 features from meta (same boxes/order)
    X2_list = []
    img_cache = {}
    for img_name, cls, box in meta:
        if img_name not in img_cache:
            img_cache = {img_name: read_image(by_image[img_name], zcache)}
        X2_list.append(feature_v2(img_cache[img_name], box))
    X2 = np.array(X2_list)
    extra_X, extra_y = [], []
    # positive sliding windows from train human images (IoU>=0.4 with GT):
    # same window scales as hard negatives, prevents scale-shortcut learning
    pos_cache = RES / "positive_windows.npz"
    if pos_cache.exists():
        d = np.load(pos_cache)
        extra_X = list(d["X"]); extra_y = [1] * len(extra_X)
        print(f"loaded cached positive windows={len(extra_X)}", flush=True)
    else:
        for i in train_list:
            if img_label[i] != 1:
                continue
            rec = records[i]; img = read_image(rec, zcache)
            gt = [b for n, b in rec["objects"] if n == "human body"]
            for c in windows_for(img, stride=32):
                if max(iou(c, g) for g in gt) >= 0.4:
                    f = feature_v2(img, c)
                    if f is not None:
                        extra_X.append(f); extra_y.append(1)
        np.savez_compressed(pos_cache, X=np.array(extra_X))
        print(f"positive windows mined={len(extra_X)}", flush=True)
    n_jitter = len(extra_y)
    hard_sel = [h for h in hard_sel if h[0] > 0.01]
    print(f"hard negatives after score>0.01 filter={len(hard_sel)}", flush=True)
    for p, i, box in hard_sel:
        img = read_image(records[i], zcache)
        f = feature_v2(img, box)
        if f is not None:
            extra_X.append(f); extra_y.append(0)
    print(f"positive windows={n_jitter} hard negatives added={len(extra_y)-n_jitter}", flush=True)
    X2_train = np.vstack([X2[tr], np.array(extra_X)])
    y2_train = np.concatenate([y[tr], np.array(extra_y)])
    v2 = train_hgb(X2_train, y2_train)
    thr2 = val_threshold(y[va], v2.predict_proba(X2[va])[:, 1])
    p2_test = v2.predict_proba(X2[te])[:, 1]
    m2 = metrics_at(y[te], p2_test, thr2)
    print("v2", m2, "auc", roc_auc_score(y[te], p2_test), flush=True)

    # --- localization eval on held-out test human images ---
    loc = {"v1_area": [], "v2_center": []}
    examples = []
    for i in test_human:
        rec = records[i]; img = read_image(rec, zcache)
        gt = [b for n, b in rec["objects"] if n == "human body"][0]
        cx, cy = (gt[0]+gt[2])/2, (gt[1]+gt[3])/2
        for key, model, fn, mode in [("v1_area", v1, feature_v1, "area"),
                                     ("v2_center", v2, feature_v2, "center")]:
            heat, peak = heatmap(img, model, fn, mode)
            inside = gt[0] <= peak[0] <= gt[2] and gt[1] <= peak[1] <= gt[3]
            dist = float(np.hypot(peak[0]-cx, peak[1]-cy))
            loc[key].append(dict(image=rec["image"], inside=bool(inside),
                                 dist_px=dist, peak=peak, gt=gt))
            if key == "v2_center":
                examples.append((rec, img, gt, heat, peak, inside, dist))
        print(f"loc {rec['image']} v1_in={loc['v1_area'][-1]['inside']} "
              f"v2c_in={loc['v2_center'][-1]['inside']} "
              f"d1={loc['v1_area'][-1]['dist_px']:.0f} d2={loc['v2_center'][-1]['dist_px']:.0f}",
              flush=True)

    def loc_summary(rows):
        return dict(n=len(rows),
                    peak_inside_rate=float(np.mean([r["inside"] for r in rows])),
                    median_dist_px=float(np.median([r["dist_px"] for r in rows])),
                    mean_dist_px=float(np.mean([r["dist_px"] for r in rows])))
    loc_sum = {k: loc_summary(v) for k, v in loc.items()}
    print(json.dumps(loc_sum, indent=2), flush=True)

    results = dict(
        version="v2",
        torch_note="PyTorch CPU install attempted 2026-12-24, failed: download "
                   "read timeouts (download-r2.pytorch.org), approval timed out; "
                   "fallback = HGB + hard-negative mining + context features",
        split="same grouped-by-image 60/20/20, seed 42 as v1",
        hard_negatives_used_score_gt_0.01=len(hard_sel), positive_windows_iou_ge_0.4=int(n_jitter),
        v1=dict(metrics=m1, roc_auc=float(roc_auc_score(y[te], p1_test)),
                ap=float(average_precision_score(y[te], p1_test))),
        v2=dict(metrics=m2, roc_auc=float(roc_auc_score(y[te], p2_test)),
                ap=float(average_precision_score(y[te], p2_test)),
                metrics_0p5=metrics_at(y[te], p2_test, 0.5)),
        localization=loc_sum,
        localization_per_image={k: [{kk: vv for kk, vv in r.items() if kk != "gt"}
                                    for r in v] for k, v in loc.items()},
        runtime_s=round(time.time() - t0, 1))
    (RES / "metrics_v2.json").write_text(json.dumps(results, indent=2, default=str))
    with open(RES / "model_v2.pkl", "wb") as fh:
        pickle.dump(v2, fh)
    np.savez(RES / "test_predictions_v2.npz", y=y[te], p_v1=p1_test, p_v2=p2_test)

    make_figures(results, examples, meta, te, y, p2_test, thr2, by_image, zcache)
    print("DONE", results["runtime_s"], "s")

def make_figures(results, examples, meta, te, y, p2_test, thr2, by_image, zcache):
    # heatmap examples: 2 success + 2 failure (or closest available)
    succ = [e for e in examples if e[5]][:2]
    fail = sorted([e for e in examples if not e[5]], key=lambda e: e[6])[:2]
    show = succ + fail
    fig, axes = plt.subplots(len(show), 2, figsize=(13, 5.2 * len(show)))
    if len(show) == 1:
        axes = axes[None, :]
    for row, (rec, img, gt, heat, peak, inside, dist) in enumerate(show):
        axes[row][0].imshow(img, cmap="gray")
        axes[row][0].add_patch(plt.Rectangle((gt[0], gt[1]), gt[2]-gt[0], gt[3]-gt[1],
                                            fill=False, edgecolor="red", lw=2))
        axes[row][0].plot(peak[0], peak[1], "c+", ms=18, mew=2.5)
        axes[row][0].set_title(f"{Path(rec['image']).stem}: peak "
                               f"{'INSIDE' if inside else 'outside'} GT, {dist:.0f}px to center")
        axes[row][1].imshow(img, cmap="gray")
        hn = (heat - heat.min()) / max(heat.max() - heat.min(), 1e-6)
        axes[row][1].imshow(np.ma.masked_where(hn < 0.45, hn), cmap="inferno",
                            alpha=0.7, extent=(0, img.width, img.height, 0))
        axes[row][1].add_patch(plt.Rectangle((gt[0], gt[1]), gt[2]-gt[0], gt[3]-gt[1],
                                            fill=False, edgecolor="cyan", lw=2))
        axes[row][1].plot(peak[0], peak[1], "c+", ms=18, mew=2.5)
        axes[row][1].set_title("v2 heatmap overlay")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("Stage 0 v2 heatmap localization — held-out test images", fontsize=14)
    fig.tight_layout(); fig.savefig(FIG / "heatmap_v2_examples.png", dpi=130); plt.close(fig)

    # error gallery v2
    meta_test = [meta[i] for i in np.where(te)[0]]
    y_test = y[te]
    idx = np.arange(len(y_test))
    fps = idx[(y_test == 0) & (p2_test >= thr2)]; fps = fps[np.argsort(-p2_test[fps])][:6]
    fns = idx[(y_test == 1) & (p2_test < thr2)]; fns = fns[np.argsort(p2_test[fns])][:6]
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    items = [("FALSE POSITIVE", i) for i in fps] + [("FALSE NEGATIVE", i) for i in fns]
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (label, i) in zip(axes.ravel(), items):
        img_name, cls, box = meta_test[i]
        img = read_image(by_image[img_name], zcache)
        pad = 30
        crop = img.crop((max(0, box[0]-pad), max(0, box[1]-pad),
                         min(img.width, box[2]+pad), min(img.height, box[3]+pad)))
        ax.imshow(crop, cmap="gray"); ax.axis("off")
        ax.set_title(f"{label}\ntrue={cls} p={p2_test[i]:.2f}", fontsize=9,
                     color="darkred" if label.startswith("FALSE P") else "darkorange")
    fig.suptitle("Stage 0 v2 error gallery (test crops)", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "error_gallery_v2.png", dpi=130); plt.close(fig)

    # dashboard v1 vs v2
    m1, m2 = results["v1"]["metrics"], results["v2"]["metrics"]
    l1, l2 = results["localization"]["v1_area"], results["localization"]["v2_center"]
    fig = plt.figure(figsize=(16, 9)); fig.patch.set_facecolor("#0b1d2a")
    fig.text(0.5, 0.96, "Stage 0 v2 — Fixing localization", ha="center",
             fontsize=22, color="white", weight="bold")
    fig.text(0.5, 0.925, "Hard-negative mining + context features + center-Gaussian heatmap · same split as v1",
             ha="center", fontsize=13, color="#9fd8ef")
    cards = [(f"{l1['peak_inside_rate']:.0%} → {l2['peak_inside_rate']:.0%}",
              f"peak inside GT box (n={l2['n']})"),
             (f"{l1['median_dist_px']:.0f} → {l2['median_dist_px']:.0f}px",
              "median peak-to-center"),
             (f"{m1['f1']:.2f} → {m2['f1']:.2f}", "crop F1 (test)"),
             (f"{m1['recall']:.0%} → {m2['recall']:.0%}", "recall"),
             (f"{m1['precision']:.0%} → {m2['precision']:.0%}", "precision"),
             (f"{results['v2']['roc_auc']:.2f}", "ROC AUC v2")]
    for i, (v, label) in enumerate(cards):
        x = 0.04 + i * 0.157
        fig.patches.append(plt.Rectangle((x, 0.80), 0.14, 0.09, transform=fig.transFigure,
                                         facecolor="#123a52", edgecolor="#2e7ea6", lw=1.5, figure=fig))
        fig.text(x + 0.07, 0.855, v, ha="center", fontsize=15, color="white", weight="bold")
        fig.text(x + 0.07, 0.82, label, ha="center", fontsize=9.5, color="#9fd8ef")
    for path, rect, title in [
            (FIG / "heatmap_v2_examples.png", [0.03, 0.08, 0.60, 0.68], "Heatmap examples (held-out)"),
            (FIG / "error_gallery_v2.png", [0.65, 0.08, 0.32, 0.68], "v2 errors")]:
        ax = fig.add_axes(rect); ax.imshow(Image.open(path)); ax.axis("off")
        ax.set_title(title, color="white", fontsize=12)
    fig.text(0.5, 0.015,
             "Limit unchanged: lake/shallow-water mannequin sonar ≠ surf-zone swimmer. Next: CNN detector (torch) + pool data.",
             ha="center", fontsize=11, color="#ffd479")
    fig.savefig(FIG / "stage0_v2_dashboard.png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

if __name__ == "__main__":
    main()
