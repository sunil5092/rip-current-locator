#!/usr/bin/env python3
"""Stage 0.5 multi-seed stability for the UATD human-body sonar CNN.

Fresh implementation: parses cached UATD zips (BMP + VOC XML only),
builds 48x48 crops, trains a small CNN under 3 grouped-by-image splits,
and evaluates crop metrics + sliding-window heatmap localization.
"""
import io, json, math, os, random, time, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = RESULTS / "stage05_cache.npz"
CROP = 48
SEEDS = [42, 7, 2026]
EPOCHS = 28


def load_dataset():
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return (z["images"], z["boxes"], z["labels"], z["img_id"],
                z["human_img_ids"], z["all_img_ids"], z["gt_boxes"])
    images, boxes, labels, img_id = [], [], [], []
    human_ids, all_ids, gt = [], [], {}
    idx = 0
    for zname in ["UATD_Test_1.zip", "UATD_Test_2.zip"]:
        with zipfile.ZipFile(DATA / zname) as zf:
            names = zf.namelist()
            xmls = {Path(n).stem: n for n in names if n.lower().endswith(".xml")}
            bmps = {Path(n).stem: n for n in names
                    if n.lower().endswith((".bmp", ".jpg", ".png"))}
            for stem in sorted(set(xmls) & set(bmps)):
                root = ET.fromstring(zf.read(xmls[stem]))
                objs = []
                for o in root.findall("object"):
                    name = o.findtext("name", "").strip()
                    b = o.find("bndbox")
                    if b is None:
                        continue
                    box = [float(b.findtext(k)) for k in
                           ("xmin", "ymin", "xmax", "ymax")]
                    objs.append((name, box))
                if not objs:
                    continue
                img = Image.open(io.BytesIO(zf.read(bmps[stem]))).convert("L")
                ow, oh = img.size
                img = img.resize((1024, 1028), Image.BILINEAR)
                arr = np.asarray(img)
                objs = [(n, [b[0]*1024/ow, b[1]*1028/oh,
                             b[2]*1024/ow, b[3]*1028/oh]) for n, b in objs]
                all_ids.append(idx)
                has_human = False
                for name, box in objs:
                    images.append(arr)
                    boxes.append(box)
                    labels.append(1 if name == "human body" else 0)
                    img_id.append(idx)
                    if name == "human body":
                        has_human = True
                        gt[idx] = box
                if has_human:
                    human_ids.append(idx)
                idx += 1
    # unique images only (objects share image arrays)
    uniq, seen = [], {}
    remap = {}
    for i, a in zip(img_id, images):
        if i not in seen:
            seen[i] = len(uniq)
            uniq.append(a)
        remap[i] = seen[i]
    images_u = np.stack(uniq)
    img_id = np.array([remap[i] for i in img_id])
    human_ids = np.array([remap[i] for i in human_ids])
    all_ids = np.array([remap[i] for i in all_ids])
    gt_boxes = np.array([gt[orig] for orig in sorted(gt, key=lambda k: remap[k])])
    # gt order must align with sorted human_ids
    order = np.argsort(human_ids)
    human_ids, gt_boxes = human_ids[order], gt_boxes[order]
    np.savez_compressed(CACHE, images=images_u, boxes=np.array(boxes),
                        labels=np.array(labels), img_id=img_id,
                        human_img_ids=human_ids, all_img_ids=all_ids,
                        gt_boxes=gt_boxes)
    return (images_u, np.array(boxes), np.array(labels), img_id,
            human_ids, all_ids, gt_boxes)


def crop_norm(img, box):
    h, w = img.shape
    x0, y0, x1, y1 = box
    pad = 0.15 * max(x1 - x0, y1 - y0)
    x0 = int(max(0, x0 - pad)); y0 = int(max(0, y0 - pad))
    x1 = int(min(w, x1 + pad)); y1 = int(min(h, y1 + pad))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    c = Image.fromarray(img[y0:y1, x0:x1]).resize((CROP, CROP), Image.BILINEAR)
    a = np.asarray(c, dtype=np.float32)
    lo, hi = np.percentile(a, [2, 98])
    return np.clip((a - lo) / max(hi - lo, 1.0), 0, 1)


def build_crops(images, boxes, labels, img_id, rng):
    X, y, gid = [], [], []
    for box, lab, gi in zip(boxes, labels, img_id):
        c = crop_norm(images[gi], box)
        if c is not None:
            X.append(c); y.append(lab); gid.append(gi)
    # one random background crop per image
    for gi in range(len(images)):
        img = images[gi]; h, w = img.shape
        s = int(rng.integers(70, 200))
        x = int(rng.integers(0, max(1, w - s))); yy = int(rng.integers(0, max(1, h - s)))
        c = crop_norm(img, [x, yy, x + s, yy + s])
        if c is not None:
            X.append(c); y.append(0); gid.append(gi)
    return np.stack(X), np.array(y), np.array(gid)



def build_window_crops(images, human_ids, gt_boxes, train_ids, rng):
    """Positive sliding windows around GT + far/random negative windows.
    Mirrors v3 recipe: model must recognize body inside a search window,
    not only in tight centered crops."""
    gt_map = {int(i): b for i, b in zip(human_ids, gt_boxes)}
    X, y = [], []
    train_human = [i for i in train_ids if int(i) in gt_map]
    for gi in train_human:
        img = images[gi]; x0,y0,x1,y1 = gt_map[int(gi)]
        cx, cy = (x0+x1)/2, (y0+y1)/2
        for _ in range(6):
            s_ = float(rng.choice([96,144,192]))
            ccx = cx + rng.normal(0,25); ccy = cy + rng.normal(0,25)
            c = crop_norm(img,[ccx-s_/2,ccy-s_/2,ccx+s_/2,ccy+s_/2])
            if c is not None: X.append(c); y.append(1)
        made=0; tries=0
        while made<8 and tries<60:
            tries+=1; s_=float(rng.choice([96,144,192]))
            ccx=rng.uniform(s_/2,1024-s_/2); ccy=rng.uniform(s_/2,1028-s_/2)
            if abs(ccx-cx)<170 and abs(ccy-cy)<170: continue
            c=crop_norm(img,[ccx-s_/2,ccy-s_/2,ccx+s_/2,ccy+s_/2])
            if c is not None: X.append(c); y.append(0); made+=1
    nonhuman=[i for i in train_ids if int(i) not in gt_map]
    for gi in rng.choice(nonhuman, size=min(500,len(nonhuman)), replace=False):
        img=images[gi]; s_=float(rng.choice([96,144,192]))
        ccx=rng.uniform(s_/2,1024-s_/2); ccy=rng.uniform(s_/2,1028-s_/2)
        c=crop_norm(img,[ccx-s_/2,ccy-s_/2,ccx+s_/2,ccy+s_/2])
        if c is not None: X.append(c); y.append(0)
    return np.stack(X).astype(np.float32), np.array(y)

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64 * 6 * 6, 1))

    def forward(self, x):
        return self.head(self.features(x).flatten(1)).squeeze(1)


def split_ids(human_ids, all_ids, seed):
    rng = np.random.default_rng(seed)
    human = rng.permutation(human_ids)
    other = rng.permutation(np.setdiff1d(all_ids, human_ids))
    def cut(a):
        n = len(a); return a[:int(.6*n)], a[int(.6*n):int(.8*n)], a[int(.8*n):]
    htr, hva, hte = cut(human); otr, ova, ote = cut(other)
    return (np.concatenate([htr, otr]), np.concatenate([hva, ova]),
            np.concatenate([hte, ote]), hte)


def augment(X, y, rng):
    """Flip + jittered copies of positives; flip some negatives."""
    out_x, out_y = [X], [y]
    pos = X[y == 1]
    out_x.append(pos[:, :, ::-1].copy()); out_y.append(np.ones(len(pos), int))
    bright = np.clip(pos * rng.uniform(0.8, 1.2, (len(pos), 1, 1)) +
                     rng.normal(0, 0.03, pos.shape), 0, 1).astype(np.float32)
    out_x.append(bright); out_y.append(np.ones(len(pos), int))
    return np.concatenate(out_x).astype(np.float32), np.concatenate(out_y)


def predict(model, X, bs=512):
    model.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i+bs].astype(np.float32)).unsqueeze(1)
            outs.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(outs)


def metrics(y, p, thr):
    pred = p >= thr
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(precision=prec, recall=rec, f1=f1,
                false_alarm_rate=fp / max(fp + tn, 1),
                tp=tp, fp=fp, fn=fn, tn=tn, threshold=float(thr))


def best_thr(y, p):
    ths = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200)))
    return max(ths, key=lambda t: metrics(y, p, t)["f1"])


def heatmap_localize(model, images, human_test_ids, human_ids, gt_boxes):
    gt_map = {int(i): b for i, b in zip(human_ids, gt_boxes)}
    inside, dists = 0, []
    for gi in human_test_ids:
        img = images[gi]; h, w = img.shape
        heat = np.zeros((h // 4, w // 4), np.float32)
        weight = np.zeros_like(heat)
        crops, centers, sigmas = [], [], []
        for s in (96, 144, 192):
            for yy in range(0, h - s + 1, 32):
                for xx in range(0, w - s + 1, 32):
                    c = crop_norm(img, [xx, yy, xx + s, yy + s])
                    if c is None:
                        continue
                    crops.append(c); centers.append((xx + s/2, yy + s/2))
                    sigmas.append(s / 4)
        probs = predict(model, np.stack(crops))
        yy_g, xx_g = np.mgrid[0:heat.shape[0], 0:heat.shape[1]]
        for p, (cx, cy), sg in zip(probs, centers, sigmas):
            if p < 0.05:
                continue
            cx4, cy4, sg4 = cx / 4, cy / 4, sg / 4
            r = int(sg4 * 2)
            x0, x1 = max(0, int(cx4-r)), min(heat.shape[1], int(cx4+r))
            y0, y1 = max(0, int(cy4-r)), min(heat.shape[0], int(cy4+r))
            g = np.exp(-(((xx_g[y0:y1, x0:x1]-cx4)**2 +
                          (yy_g[y0:y1, x0:x1]-cy4)**2) / (2*sg4**2)))
            heat[y0:y1, x0:x1] += p * g
            weight[y0:y1, x0:x1] += g
        heat = heat / np.maximum(weight, 1e-6)
        py, px = np.unravel_index(np.argmax(heat), heat.shape)
        px, py = px * 4, py * 4
        x0, y0, x1, y1 = gt_map[int(gi)]
        inside += int(x0 <= px <= x1 and y0 <= py <= y1)
        dists.append(math.hypot(px - (x0+x1)/2, py - (y0+y1)/2))
    return dict(n_images=int(len(human_test_ids)),
                peak_inside_box_rate=inside / len(human_test_ids),
                median_peak_distance_px=float(np.median(dists)),
                mean_peak_distance_px=float(np.mean(dists)))


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    images, boxes, labels, img_id, human_ids, all_ids, gt_boxes = load_dataset()
    print(f"images={len(images)} objects={len(labels)} human_imgs={len(human_ids)}", flush=True)
    rng = np.random.default_rng(0)
    X, y, gid = build_crops(images, boxes, labels, img_id, rng)
    X = X.astype(np.float32)
    print(f"crops={len(X)} pos={int(y.sum())}", flush=True)

    runs = []
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        tr_ids, va_ids, te_ids, human_te = split_ids(human_ids, all_ids, seed)
        tr = np.isin(gid, tr_ids); va = np.isin(gid, va_ids); te = np.isin(gid, te_ids)
        Xtr, ytr = augment(X[tr], y[tr], np.random.default_rng(seed))
        Xw, yw = build_window_crops(images, human_ids, gt_boxes, tr_ids,
                                    np.random.default_rng(seed+999))
        Xtr = np.concatenate([Xtr, Xw]); ytr = np.concatenate([ytr, yw])
        print(f"  window crops {len(Xw)} pos {int(yw.sum())}", flush=True)
        # jittered positive windows for localization robustness
        print(f"seed {seed}: train {len(Xtr)} val {va.sum()} test {te.sum()} "
              f"human_test_imgs {len(human_te)}", flush=True)
        ds = TensorDataset(torch.from_numpy(Xtr).unsqueeze(1),
                           torch.from_numpy(ytr.astype(np.float32)))
        dl = DataLoader(ds, batch_size=64, shuffle=True)
        model = SmallCNN()
        pos_w = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)],
                             dtype=torch.float32)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_ap, best_state = -1, None
        from sklearn.metrics import average_precision_score
        for ep in range(EPOCHS):
            model.train()
            for xb, yb in dl:
                # light noise augmentation
                xb = torch.clamp(xb + torch.randn_like(xb) * 0.02, 0, 1)
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward(); opt.step()
            pv = predict(model, X[va])
            ap = average_precision_score(y[va], pv)
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        pv = predict(model, X[va]); pt = predict(model, X[te])
        thr = best_thr(y[va], pv)
        m = metrics(y[te], pt, thr)
        m["roc_auc"] = float(__import__("sklearn.metrics", fromlist=["roc_auc_score"])
                             .roc_auc_score(y[te], pt))
        m["ap"] = float(average_precision_score(y[te], pt))
        loc = heatmap_localize(model, images, human_te, human_ids, gt_boxes)
        run = dict(seed=seed, test_crops=int(te.sum()),
                   test_positives=int(y[te].sum()), val_ap=float(best_ap),
                   **m, localization=loc)
        runs.append(run)
        print(json.dumps(run, indent=1), flush=True)
        torch.save(model.state_dict(), RESULTS / f"model_stage05_seed{seed}.pt")

    def agg(key, sub=None):
        vals = np.array([(r[sub][key] if sub else r[key]) for r in runs], float)
        return dict(mean=float(vals.mean()), std=float(vals.std(ddof=1)),
                    values=vals.tolist())
    summary = {k: agg(k) for k in
               ["precision", "recall", "f1", "false_alarm_rate", "roc_auc", "ap"]}
    summary["peak_inside_box_rate"] = agg("peak_inside_box_rate", "localization")
    summary["median_peak_distance_px"] = agg("median_peak_distance_px", "localization")
    out = dict(stage="0.5 multi-seed stability", seeds=SEEDS, runs=runs,
               summary=summary, runtime_s=time.time() - t0,
               note="Grouped-by-image splits; threshold from validation only; "
                    "test positives not flip-augmented (differs from v3).")
    (RESULTS / "metrics_stage05_multiseed.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"runtime {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
