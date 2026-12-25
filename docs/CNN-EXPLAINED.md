# The CNN, explained

Our detector is **SmallCNN** — a deliberately tiny convolutional neural
network (23,585 parameters) that answers one question about a small sonar
image patch: *"does this 48×48 crop contain a human body?"* It outputs a
probability. Sliding it across a full sonar image and fusing the votes into
a heatmap turns those probabilities into a location pin.

Code: [`src/run_stage0_v3.py`](../src/run_stage0_v3.py) (definition in
`class SmallCNN`), multi-seed version in
[`src/run_stage06_multiseed_hardneg.py`](../src/run_stage06_multiseed_hardneg.py).
Results: [`results/metrics_v3.json`](../results/metrics_v3.json),
[`results/metrics_stage06_multiseed.json`](../results/metrics_stage06_multiseed.json).
Stage history: [`docs/STAGES.md`](STAGES.md).

## Architecture, layer by layer

Input: one grayscale sonar crop, **1 × 48 × 48**, pixel values scaled to [0, 1].

| # | Layer | Output shape | What it learns |
|---|---|---|---|
| 1 | Conv 3×3, 1→16 channels, padding 1 + BatchNorm + ReLU | 16 × 48 × 48 | Edges, bright returns, shadow boundaries |
| 2 | MaxPool 2×2 | 16 × 24 × 24 | Keeps strongest responses, halves size |
| 3 | Conv 3×3, 16→32 + BatchNorm + ReLU | 32 × 24 × 24 | Texture/part patterns (limb-like arcs, shadow shapes) |
| 4 | MaxPool 2×2 | 32 × 12 × 12 | |
| 5 | Conv 3×3, 32→64 + BatchNorm + ReLU | 64 × 12 × 12 | Body-scale shape combinations |
| 6 | MaxPool 2×2 | 64 × 6 × 6 | |
| 7 | Global average pooling (mean over 6×6) | 64 | One summary number per feature channel |
| 8 | Dropout 0.35 (training only) | 64 | Regularization — prevents memorizing training crops |
| 9 | Linear 64→1 + sigmoid | 1 probability | "Body in this crop?" |

Parameter count: 160 + 32 (conv1+BN) + 4,640 + 64 (conv2+BN) +
18,496 + 128 (conv3+BN) + 65 (head) = **23,585**. Small on purpose: it
trains on CPU in minutes and could later run on a pod's edge computer.

```python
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
        f = self.features(x)        # 64 x 6 x 6 for 48x48 input
        f = f.mean(dim=(2, 3))      # global average pool -> 64
        return self.head(f).squeeze(1)
```

## Training recipe

- **Data:** UATD forward-looking sonar crops (48×48). Positives = human-body
  boxes + 447 positive sliding windows (IoU ≥ 0.4 with a body box).
  Negatives = other objects/background + **577 mined hard negatives** —
  non-body crops the earlier model wrongly scored as body-like (bright
  seabed/shadow returns), explicitly labelled "not body". Hard-negative
  mining is the single most important ingredient: without it heatmap
  localization fell to 60.0% ± 15.3%; with it, 90.0% ± 3.3%.
- **Splits:** grouped by image (a scene never appears in both train and
  test), 60/20/20 train/val/test; headline numbers over 3 seeds.
- **Augmentation (train only):** horizontal flip (p=0.5),
  brightness/contrast jitter (p=0.5), Gaussian noise σ=0.05 (p=0.4),
  small roll shift ±3 px (p=0.4).
- **Loss:** class-weighted binary cross-entropy
  (`BCEWithLogitsLoss`, `pos_weight = negatives/positives`) so rare body
  crops are not drowned out.
- **Optimizer:** AdamW, lr 1e-3, weight decay 1e-4, cosine LR schedule,
  batch size 64, up to 30 epochs.
- **Early stopping:** keep the checkpoint with best validation average
  precision (v3: epoch 29, val AP 0.758). Test set is never used for
  model or threshold selection.
- **Threshold:** chosen on validation with a **false-alarm cap ≤ 2%**
  (Stage 0.7) instead of max-F1 — more stable across seeds:
  precision 0.767 ± 0.046, recall 0.761 ± 0.025, F1 0.764 ± 0.029.

## Inference: from crops to a pin

1. Slide windows (3 scales, stride 32 px) across the full sonar image.
2. Resize each window to 48×48, run SmallCNN → body probability.
3. Each window votes into a heatmap as a center-Gaussian blob weighted by
   its probability; overlapping votes accumulate, normalized by coverage.
4. The heatmap **peak** is the proposed pin. Measured: peak inside the
   ground-truth body box in **90.0% ± 3.3%** of held-out human images
   (30/seed), median distance to box center 14.8 ± 4.0 px.
5. In the full system design, pins from 2–3 pods over time feed a particle
   filter (see `src/tracking_sim.py`) — a single crop never alarms rescuers.

Flip test-time augmentation was A/B-tested and **rejected**: it lowered
peak-inside-box (90.0% → 87.8%) because training already flip-augments.

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
curl -L -o data/UATD_Test_1.zip https://ndownloader.figshare.com/files/37857276
curl -L -o data/UATD_Test_2.zip https://ndownloader.figshare.com/files/37857279
.venv/bin/python src/run_stage0.py                    # v1 baseline (+ hard negatives file)
.venv/bin/python src/run_stage0_v2.py                 # v2 hard-negative mining
.venv/bin/python src/run_stage0_v3.py                 # SmallCNN (this doc)
.venv/bin/python src/run_stage06_multiseed_hardneg.py # 3-seed stability
.venv/bin/python src/run_stage07_calibration.py       # FAR<=2% operating point
```

Notes: trained model binaries are not committed (regenerate by running the
scripts). UATD: figshare article 21331143,
https://doi.org/10.6084/m9.figshare.21331143 — check the record's license
terms before redistribution. Lake mannequin sonar ≠ surf-zone swimmer;
these results prove the software pipeline, not ocean performance.
