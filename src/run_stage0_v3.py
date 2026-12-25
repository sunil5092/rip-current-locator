#!/usr/bin/env python3
"""Stage 0 v3: small CNN crop classifier (PyTorch CPU).

Same grouped-by-image 60/20/20 split (seed 42), same base crops, same
hard negatives (v2, score>0.01) and positive sliding windows (IoU>=0.4)
as v2. Goal: improve crop classification AND heatmap localization together.
Threshold chosen on validation only. Localization: center-Gaussian heatmap
(same as v2) over the same 30 held-out test human images.
"""
import copy, io, json, random, sys, time, zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score)
from sklearn.model_selection import StratifiedShuffleSplit

# --- helpers copied from run_stage0_v2.py (same split/crops/windows) ---
import xml.etree.ElementTree as ET
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, precision_recall_curve)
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

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(4)
CROP = 48
EPOCHS = 30
BATCH = 64

# ---------------- data ----------------
def crop_img(img, box):
    r = crop_array(img, box)
    return None if r is None else r[0]  # 48x48 float in [0,1]

class CropDS(Dataset):
    def __init__(self, X, y, augment=False):
        self.X, self.y, self.augment = X, y, augment
        self.rng = np.random.default_rng(SEED)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        a = self.X[i].copy()
        if self.augment:
            if self.rng.random() < 0.5:
                a = a[:, ::-1].copy()
            if self.rng.random() < 0.5:  # brightness/contrast jitter
                a = np.clip(a * self.rng.uniform(0.75, 1.3) +
                            self.rng.uniform(-0.08, 0.08), 0, 1)
            if self.rng.random() < 0.4:  # noise
                a = np.clip(a + self.rng.normal(0, 0.05, a.shape), 0, 1)
            if self.rng.random() < 0.4:  # small shift
                a = np.roll(a, (int(self.rng.integers(-3, 4)),
                                int(self.rng.integers(-3, 4))), axis=(0, 1))
        return torch.from_numpy(a[None].astype(np.float32)), int(self.y[i])

# ---------------- model ----------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(64, 1))
    def forward(self, x):
        f = self.features(x)               # 96 x 6 x 6
        f = f.mean(dim=(2, 3))             # global average pool
        return self.head(f).squeeze(1)

@torch.no_grad()
def predict(model, X):
    model.eval()
    outs = []
    for i in range(0, len(X), 512):
        xb = torch.from_numpy(X[i:i+512, None].astype(np.float32))
        outs.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(outs)

def heatmap_cnn(img, model):
    coords = windows_for(img)
    crops, ok = [], []
    for j, c in enumerate(coords):
        a = crop_img(img, c)
        if a is not None:
            crops.append(a); ok.append(j)
    probs = predict(model, np.array(crops))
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
                    wgt = np.exp(-(dx*dx + dy*dy) / (2 * sig * sig))
                    heat[yy, xx] += p * wgt
                    count[yy, xx] += wgt
    heat = heat / np.maximum(count, 1e-6)
    peak = np.unravel_index(np.argmax(heat), heat.shape)
    return heat, (peak[1] * 8 + 4, peak[0] * 8 + 4)

# ---------------- main ----------------
def main():
    t0 = time.time()
    print("torch", torch.__version__, flush=True)
    records = load_annotations()
    zcache = {z: zipfile.ZipFile(DATA / z)
              for z in ["UATD_Test_1.zip", "UATD_Test_2.zip"]}
    by_image = {r["image"]: r for r in records}
    img_label = np.array([1 if any(n == "human body" for n, _ in r["objects"])
                          else 0 for r in records])
    sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=SEED)
    trval_idx, test_idx = next(sss.split(np.zeros(len(records)), img_label))
    sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=SEED)
    tr_rel, val_rel = next(sss2.split(np.zeros(len(trval_idx)),
                                      img_label[trval_idx]))
    train_imgs = set(trval_idx[tr_rel]); val_imgs = set(trval_idx[val_rel])
    test_imgs = set(test_idx)
    test_human = [i for i in sorted(test_imgs) if img_label[i] == 1]
    print(f"train={len(train_imgs)} val={len(val_imgs)} test={len(test_imgs)} "
          f"test_human={len(test_human)}", flush=True)

    # base crops (same boxes/order as v1/v2 via cache meta)
    d = np.load(RES / "cache_base_crops.npz", allow_pickle=True)
    y, groups = d["y"], d["groups"]
    meta = [(m[0], m[1], tuple(m[2])) for m in d["meta"].tolist()]
    cache_file = RES / "cache_base_crop_images.npy"
    if cache_file.exists():
        X = np.load(cache_file)
        print("loaded cached crop images", X.shape, flush=True)
    else:
        imgs, cur = [], {}
        for img_name, cls, box in meta:
            if img_name not in cur:
                cur = {img_name: read_image(by_image[img_name], zcache)}
            img = cur[img_name]
            if cls.endswith("(flip)"):
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            imgs.append(crop_img(img, box))
        X = np.array(imgs, dtype=np.float32)
        np.save(cache_file, X)
        print("built crop images", X.shape, flush=True)
    tr = np.array([g in train_imgs for g in groups])
    va = np.array([g in val_imgs for g in groups])
    te = np.array([g in test_imgs for g in groups])

    # extra training windows: v2 hard negatives + positive windows
    extra_X, extra_y = [], []
    for i in sorted(train_imgs):
        if img_label[i] != 1:
            continue
        rec = records[i]; img = read_image(rec, zcache)
        gt = [b for n, b in rec["objects"] if n == "human body"]
        for c in windows_for(img, stride=32):
            if max(iou(c, g) for g in gt) >= 0.4:
                a = crop_img(img, c)
                if a is not None:
                    extra_X.append(a); extra_y.append(1)
    n_pos_win = len(extra_y)
    hard = [h for h in json.loads((RES / "hard_negatives.json").read_text())
            if h["score"] > 0.01]
    for h in hard:
        img = read_image(by_image[h["image"]], zcache)
        a = crop_img(img, tuple(h["box"]))
        if a is not None:
            extra_X.append(a); extra_y.append(0)
    print(f"positive windows={n_pos_win} hard negatives={len(extra_y)-n_pos_win}",
          flush=True)
    X_train = np.vstack([X[tr], np.array(extra_X, dtype=np.float32)])
    y_train = np.concatenate([y[tr], np.array(extra_y)])
    print(f"train crops={len(y_train)} pos={y_train.sum()} "
          f"val={va.sum()} test={te.sum()}", flush=True)

    # train CNN, early-stop on val AP
    model = SmallCNN()
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    pos_w = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)],
                         dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loader = DataLoader(CropDS(X_train, y_train, augment=True),
                        batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    best_ap, best_state, best_epoch = -1, None, -1
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb.float())
            loss.backward(); opt.step()
        sched.step()
        p_val = predict(model, X[va])
        ap = average_precision_score(y[va], p_val)
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            print(f"epoch {epoch} valAP={ap:.4f} best={best_ap:.4f}@{best_epoch} "
                  f"t={time.time()-t0:.0f}s", flush=True)
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), RES / "model_v3.pt")

    p_val = predict(model, X[va])
    thr = val_threshold(y[va], p_val)
    p_test = predict(model, X[te])
    m3 = metrics_at(y[te], p_test, thr)
    auc3 = float(roc_auc_score(y[te], p_test))
    ap3 = float(average_precision_score(y[te], p_test))
    print("v3", m3, "auc", auc3, "ap", ap3, flush=True)

    # localization on same 30 test human images
    loc, examples = [], []
    for i in test_human:
        rec = records[i]; img = read_image(rec, zcache)
        gt = [b for n, b in rec["objects"] if n == "human body"][0]
        cx, cy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
        heat, peak = heatmap_cnn(img, model)
        inside = gt[0] <= peak[0] <= gt[2] and gt[1] <= peak[1] <= gt[3]
        dist = float(np.hypot(peak[0] - cx, peak[1] - cy))
        loc.append(dict(image=rec["image"], inside=bool(inside),
                        dist_px=dist, peak=[int(peak[0]), int(peak[1])]))
        examples.append((rec, img, gt, heat, peak, inside, dist))
        print(f"loc {rec['image']} inside={inside} dist={dist:.0f}", flush=True)
    loc_sum = dict(n=len(loc),
                   peak_inside_rate=float(np.mean([r["inside"] for r in loc])),
                   median_dist_px=float(np.median([r["dist_px"] for r in loc])),
                   mean_dist_px=float(np.mean([r["dist_px"] for r in loc])))
    print(json.dumps(loc_sum, indent=2), flush=True)

    v2 = json.loads((RES / "metrics_v2.json").read_text())
    results = dict(
        version="v3",
        torch_version=torch.__version__,
        model="SmallCNN 16/32/64 single-conv blocks (CPU-feasible), 48x48 crops, augmentation flip/brightness/"
              "noise/shift, class-weighted BCE, early stop on val AP",
        best_epoch=int(best_epoch), best_val_ap=float(best_ap),
        split="same grouped-by-image 60/20/20, seed 42 as v1/v2",
        train_crops=int(len(y_train)), positive_windows=int(n_pos_win),
        hard_negatives=int(len(extra_y) - n_pos_win),
        v1=v2["v1"], v2=dict(metrics=v2["v2"]["metrics"],
                             roc_auc=v2["v2"]["roc_auc"], ap=v2["v2"]["ap"]),
        v3=dict(metrics=m3, roc_auc=auc3, ap=ap3,
                metrics_0p5=metrics_at(y[te], p_test, 0.5)),
        localization=dict(v1_area=v2["localization"]["v1_area"],
                          v2_center=v2["localization"]["v2_center"],
                          v3_cnn=loc_sum),
        localization_per_image_v3=loc,
        runtime_s=round(time.time() - t0, 1))
    (RES / "metrics_v3.json").write_text(json.dumps(results, indent=2))
    np.savez(RES / "test_predictions_v3.npz", y=y[te], p_v3=p_test)
    make_figures(results, examples, X, y, te, p_test, thr)
    print("DONE", results["runtime_s"], "s")

def make_figures(results, examples, X, y, te, p_test, thr):
    # heatmap examples: 2 success + 2 failure
    succ = [e for e in examples if e[5]][:2]
    fail = sorted([e for e in examples if not e[5]], key=lambda e: e[6])[:2]
    show = succ + fail
    fig, axes = plt.subplots(len(show), 2, figsize=(13, 5.2 * len(show)))
    for row, (rec, img, gt, heat, peak, inside, dist) in enumerate(show):
        for col in range(2):
            ax = axes[row][col]
            ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255)
            if col == 1:
                ax.imshow(np.kron(heat, np.ones((8, 8))), cmap="inferno",
                          alpha=0.55, vmin=0, vmax=max(heat.max(), 1e-6))
            ax.add_patch(plt.Rectangle((gt[0], gt[1]), gt[2]-gt[0], gt[3]-gt[1],
                                       fill=False, edgecolor="lime", lw=2))
            ax.plot(peak[0], peak[1], "x", color="cyan", ms=14, mew=3)
            ax.set_title(f"{rec['image']} {'SUCCESS' if inside else 'FAIL'} "
                         f"dist={dist:.0f}px", fontsize=10)
            ax.axis("off")
    fig.suptitle("Stage 0 v3 CNN heatmap examples (green=GT body, cyan x=peak)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "heatmap_v3_examples.png", dpi=120)
    plt.close(fig)

    # error gallery
    y_te = y[te]; X_te = X[te]
    pred = (p_test >= thr).astype(int)
    fp = np.where((pred == 1) & (y_te == 0))[0]
    fn = np.where((pred == 0) & (y_te == 1))[0]
    fp = fp[np.argsort(-p_test[fp])][:6]; fn = fn[np.argsort(p_test[fn])][:6]
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
    for ax, idx, tag in [(axes[0][j], fp[j] if j < len(fp) else None, "FP")
                         for j in range(6)] + \
                        [(axes[1][j], fn[j] if j < len(fn) else None, "FN")
                         for j in range(6)]:
        if idx is None:
            ax.axis("off"); continue
        ax.imshow(X_te[idx], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{tag} p={p_test[idx]:.2f}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Stage 0 v3 errors — top false positives / false negatives",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "error_gallery_v3.png", dpi=120)
    plt.close(fig)

    # dashboard v1 vs v2 vs v3
    vers = ["v1\nHGB", "v2\nHGB+windows", "v3\nCNN"]
    mets = [results["v1"]["metrics"], results["v2"]["metrics"],
            results["v3"]["metrics"]]
    locs = [results["localization"]["v1_area"],
            results["localization"]["v2_center"],
            results["localization"]["v3_cnn"]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.patch.set_facecolor("#0b1220")
    for ax in axes:
        ax.set_facecolor("#0b1220"); ax.tick_params(colors="white")
        for s in ax.spines.values():
            s.set_color("#334155")
    keys = ["precision", "recall", "f1"]
    x = np.arange(len(keys)); w = 0.25
    for j, (m, c) in enumerate(zip(mets, ["#38bdf8", "#fb923c", "#34d399"])):
        bars = axes[0].bar(x + (j - 1) * w, [m[k] for k in keys], w,
                           label=vers[j].replace("\n", " "), color=c)
        for b in bars:
            axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
                         f"{b.get_height():.2f}", ha="center", color="white",
                         fontsize=9)
    axes[0].set_xticks(x, keys, color="white"); axes[0].set_ylim(0, 1.12)
    axes[0].set_title("Crop classification (test)", color="white")
    axes[0].legend(facecolor="#0b1220", labelcolor="white", fontsize=9)
    far = [m["false_alarm_rate"] * 100 for m in mets]
    bars = axes[1].bar(vers, far, color=["#38bdf8", "#fb923c", "#34d399"])
    for b, v in zip(bars, far):
        axes[1].text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.2f}%",
                     ha="center", color="white", fontsize=10)
    axes[1].set_title("False-alarm rate (lower=better)", color="white")
    axes[1].set_ylim(0, max(far) * 1.3)
    inside = [l["peak_inside_rate"] * 100 for l in locs]
    bars = axes[2].bar(vers, inside, color=["#38bdf8", "#fb923c", "#34d399"])
    for b, l in zip(bars, locs):
        axes[2].text(b.get_x() + b.get_width()/2,
                     l["peak_inside_rate"] * 100 + 1.5,
                     f"{l['peak_inside_rate']*100:.1f}%\nmed {l['median_dist_px']:.0f}px",
                     ha="center", color="white", fontsize=10)
    axes[2].set_title("Heatmap peak inside GT box (30 imgs)", color="white")
    axes[2].set_ylim(0, 100)
    fig.suptitle("Stage 0 v3 — CNN vs v1/v2 (same split, same test set)",
                 color="white", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "stage0_v3_dashboard.png", dpi=130,
                facecolor=fig.get_facecolor())
    plt.close(fig)

if __name__ == "__main__":
    main()
