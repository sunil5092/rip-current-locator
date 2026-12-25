#!/usr/bin/env python3
"""Render report/technical-report.pdf from the same content as the .md
(matplotlib PdfPages; no extra dependencies)."""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parents[1]
FIG, REP = ROOT / "figures", ROOT / "report"
W, H = 8.27, 11.69  # A4 inches


def page(pdf, title=None):
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 100); ax.set_ylim(0, 141)
    y = 136
    if title:
        ax.text(8, y, title, fontsize=15, fontweight="bold", va="top",
                wrap=True)
        y -= 7
    return fig, ax, y


def text(ax, y, s, size=10.5, bold=False, italic=False, gap=1.2):
    for para in s.strip().split("\n\n"):
        width = max(30, int(92 * 10.5 / size))
        lines = textwrap.wrap(para.replace("\n", " "), width=width)
        for ln in lines:
            ax.text(8, y, ln, fontsize=size, va="top",
                    fontweight="bold" if bold else "normal",
                    style="italic" if italic else "normal")
            y -= size * 0.42
        y -= gap
    return y


def bullets(ax, y, items, size=10.5):
    for it in items:
        lines = textwrap.wrap(it, width=88)
        for i, ln in enumerate(lines):
            ax.text(8 if i == 0 else 11, y, ("• " + ln) if i == 0 else ln,
                    fontsize=size, va="top")
            y -= size * 0.42
        y -= 0.6
    return y


def table(ax, y, header, rows, colx, size=8.2):
    for x, h in zip(colx, header):
        ax.text(x, y, h, fontsize=size, fontweight="bold", va="top")
    y -= 2.2
    ax.plot([8, 92], [y + 1.2, y + 1.2], color="#94a3b8", lw=0.7)
    for row in rows:
        for x, c in zip(colx, row):
            ax.text(x, y, str(c), fontsize=size, va="top")
        y -= 3.4
    return y - 1.5


def figure(pdf, img, caption, title=None):
    fig, ax, y = page(pdf, title)
    im = mpimg.imread(FIG / img)
    h = 84 * im.shape[0] / im.shape[1] * (141 / 100) * (100 / 141)
    h = min(h, y - 18)
    ax.imshow(im, extent=[8, 92, y - h, y], aspect="auto", zorder=1)
    y -= h + 3
    y = text(ax, y, caption, size=9.5, italic=True)
    pdf.savefig(fig); plt.close(fig)
    return y


def main():
    REP.mkdir(exist_ok=True)
    with PdfPages(REP / "technical-report.pdf") as pdf:
        # p1 title + abstract
        fig, ax, y = page(pdf)
        y = text(ax, y, "Locating a Submerged Person in the Surf Zone:\n"
                        "Stage 0 Software Proof", size=19, bold=True)
        y = text(ax, y, "Portable multi-pod imaging-sonar locator — detector, "
                        "heatmap localization, tracking simulation, and "
                        "threshold/calibration analysis", size=12)
        y = text(ax, y, "Sunil Kumar Mekalaboina · Independent researcher · "
                        "December 25, 2026\n"
                        "sunilkumarmekalaboina@gmail.com", size=10.5)
        y = text(ax, y, "SCOPE AND HONESTY STATEMENT. This report documents a "
                        "software proof of concept on open lake/shallow-water "
                        "sonar data. It does not validate a surf-zone rescue "
                        "system: no breaking waves, bubble clouds, rip drift, "
                        "or wave motion are present in the data. All "
                        "performance figures are measured on held-out data; "
                        "simulator outputs are labelled and rest on stated "
                        "assumptions. Nothing here claims operational rescue "
                        "performance.", size=10, italic=True)
        y = text(ax, y, "Abstract", size=13, bold=True)
        y = text(ax, y, "Rip currents carry swimmers seaward; once a victim "
                        "submerges in breaking surf they are invisible to "
                        "eyes, cameras, and drones, and the search area grows "
                        "with drift. We propose 2–3 floating sonar pods "
                        "deployed near the last-seen point, sensing below the "
                        "aerated surface layer, fusing detections into a "
                        "continuously updated GPS pin for human rescuers. The "
                        "system locates; humans rescue.")
        y = text(ax, y, "Stage 0 (zero hardware) asks whether software can "
                        "detect a human body in real forward-looking sonar "
                        "imagery and fuse repeated detections into a "
                        "localization heatmap. On UATD (1,600 images, 149 with "
                        "a human body), a small CNN (23.6k params) with mined "
                        "hard negatives achieves across three grouped splits: "
                        "crop F1 0.744 ± 0.046 and heatmap peak-inside-box "
                        "90.0% ± 3.3%. A threshold-policy study shows choosing "
                        "the threshold on validation under a 2% false-alarm "
                        "cap yields precision 0.767 ± 0.046, recall "
                        "0.761 ± 0.025, F1 0.764 ± 0.029, test FAR "
                        "1.86% ± 0.47% — better and more stable than max-F1 "
                        "thresholding. A tracking simulator (illustrative) "
                        "suggests three pods could hold ~2.1 m median pin "
                        "error vs ~15.2 m surface baseline. Next: pool/lake "
                        "mannequin data with a borrowed sensor, then "
                        "controlled surf trials with lifeguard partners.")
        pdf.savefig(fig); plt.close(fig)

        # p2 problem + data
        fig, ax, y = page(pdf, "1. Problem and proposed system")
        y = text(ax, y, "Existing rescue tech delivers flotation to a visible "
                        "swimmer well and finds a submerged one poorly. "
                        "Handheld sonar proves body detection in calm water "
                        "but is limited in aerated moving water, where bubble "
                        "clouds scatter and attenuate sound. A shore scanner "
                        "must look through that layer — the worst geometry. "
                        "Instead, place close-range viewpoints inside the "
                        "search area:")
        y = bullets(ax, y, [
            "Deploy 2–3 pods by drone/jet ski/boat/lifeguard near the "
            "last-seen point and predicted rip path; pods drift with victim.",
            "Sense with sonar heads 0.5–1 m below the hull, under the "
            "aerated layer; IMU/GPS/compass/depth correct pod motion.",
            "Identify human-like targets with edge AI; reject rock/debris.",
            "Locate via multi-pod probability heatmap + live GPS pin "
            "(depth, drift, confidence). Guide human rescuers; humans rescue."])
        y = text(ax, y, "2. Data", size=13, bold=True)
        y = text(ax, y, "Bath sidescan archive — checked, not usable: 6.16 GB "
                        "zip, README states the full labelled set was lost "
                        "(DOI 10.15125/BATH-01467). UATD — used: figshare "
                        "21331143, Xie et al. 2022; 1,600 Tritech Gemini "
                        "multibeam images (720/1200 kHz, lake/shallow), 2,332 "
                        "objects, human body in 149 images (9.3%). No "
                        "session metadata; splits grouped by image, "
                        "stratified, 60/20/20. Crops: 298 positive (flip-"
                        "augmented), 3,778 negative; test 800 crops / 60 "
                        "positives (~30 unique bodies ×2).")
        pdf.savefig(fig); plt.close(fig)
        figure(pdf, "sample_grid.png",
               "Figure 1 — UATD sample sonar images across classes.",
               "Data samples")

        # p3 methods + results table
        fig, ax, y = page(pdf, "3. Methods (summary)")
        y = bullets(ax, y, [
            "v1: HistGradientBoosting on crop+gradient features. v2: + hard-"
            "negative mining, positive windows, center-Gaussian heatmap.",
            "v3/0.6: SmallCNN (23,585 params), base crops + positive windows "
            "+ mined hard negatives, augmentation, class-weighted BCE, "
            "early stop on val AP. Thresholds from validation only.",
            "Localization: sliding-window scores fused into heatmap; metric "
            "= peak inside GT box (30 held-out human images/seed).",
            "Multi-seed (42/7/2026) independent grouped splits; 0.5 = no "
            "hard negatives (ablation); flip-TTA A/B on same models.",
            "Simulator: rip field, drift+diffusion, Pd 0.78 close range, "
            "bubble dropouts, particle filter, 40 runs — illustrative.",
            "Stage 0.7: saved 0.6 models; threshold policies (max-F1, FAR "
            "caps 1/2/5%, fixed 0.5) from validation; ECE/Brier/log-loss; "
            "temperature scaling from validation; grouped bootstrap CIs."])
        y = text(ax, y, "4.1 Detector and localization progression",
                 size=13, bold=True)
        y = table(ax, y,
                  ["Stage", "Prec.", "Rec.", "F1", "FAR", "Peak-in", "Med."],
                  [["v1 HGB", "0.797", "0.783", "0.790", "1.62%", "46.7%",
                    "55.9px"],
                   ["v2 HGB+hard", "0.644", "0.483", "0.552", "2.16%",
                    "56.7%", "30.2px"],
                   ["v3 CNN s42", "0.810", "0.783", "0.797", "1.49%",
                    "86.7%", "19.3px"],
                   ["0.5 no-hard", "0.683±.080", "0.744±.051", "0.710±.048",
                    "1.39%", "60.0±15.3%", "29.3px"],
                   ["0.6 hard", "0.697±.098", "0.806±.025", "0.744±.046",
                    "2.92%", "90.0±3.3%", "14.8px"],
                   ["0.6+TTA", "0.703±.107", "0.800", "0.746±.061",
                    "2.83%", "87.8±5.1%", "14.6px"]],
                  [8, 30, 43, 56, 68, 78, 88], size=8.4)
        y = text(ax, y, "Hard negatives are the localization key (60% → 90%); "
                        "CNN improves classification and localization "
                        "together; v3 single run was a best seed for F1; "
                        "flip-TTA not adopted. ROC AUC 0.976±0.007, AP "
                        "0.810±0.049 (0.6).")
        pdf.savefig(fig); plt.close(fig)
        figure(pdf, "stage06_dashboard.png",
               "Figure 2 — Stage 0.6 multi-seed results (±1 std).")
        figure(pdf, "heatmap_stage06_examples.png",
               "Figure 3 — Heatmap examples (green = GT, cyan × = peak).")

        # simulator
        fig, ax, y = page(pdf, "4.2 Tracking simulation (illustrative)")
        y = table(ax, y, ["Config", "Median pin err", "Within 10 m",
                          "Area @180 s"],
                  [["3 pods", "2.1 m", "94%", "~226 m²"],
                   ["1 pod", "7.0 m", "62%", "~585 m²"],
                   ["Surface baseline", "15.2 m", "32%", "~35,968 m²"]],
                  [8, 38, 62, 80], size=9.5)
        y = text(ax, y, "Assumptions in §3 of the markdown report; animation "
                        "figures/tracking_sim.mp4. Simulator output is not "
                        "measured surf performance.", italic=True)
        pdf.savefig(fig); plt.close(fig)
        figure(pdf, "tracking_sim_curves.png",
               "Figure 4 — Simulator pin error / search area over time.")

        # stage 0.7
        fig, ax, y = page(pdf, "4.3 Threshold policy and calibration (0.7)")
        y = table(ax, y,
                  ["Policy (val-chosen)", "Thr", "Prec.", "Rec.", "F1",
                   "Test FAR"],
                  [["max-F1", "0.514±.201", "0.697±.098", "0.806±.025",
                    "0.744±.046", "2.92±1.25%"],
                   ["FAR ≤1%", "0.762±.114", "0.807±.042", "0.639±.077",
                    "0.711±.047", "1.24±0.42%"],
                   ["FAR ≤2% ★", "0.611±.128", "0.767±.046", "0.761±.025",
                    "0.764±.029", "1.86±0.47%"],
                   ["FAR ≤5%", "0.390±.157", "0.636±.053", "0.883±.050",
                    "0.739±.040", "4.08±0.87%"],
                   ["fixed 0.5", "0.500", "0.707±.044", "0.817±.073",
                    "0.755±.014", "2.76±0.84%"]],
                  [8, 38, 52, 65, 77, 88], size=8.4)
        y = text(ax, y, "Max-F1 thresholds are unstable across seeds "
                        "(0.39–0.75) and manufacture most precision/FAR "
                        "variance. Validation FAR≤2% improves F1, halves "
                        "precision std, cuts FAR std ~2.7×, for ~4.5 pts "
                        "recall. FAR≤1% misses too many bodies (recall "
                        "0.639); FAR≤5% (recall 0.883, precision 0.636) is "
                        "only defensible inside fusion, never as a direct "
                        "rescuer alarm. Bootstrap CIs are wide (~30 unique "
                        "test bodies/seed).")
        y = text(ax, y, "Calibration: test ECE 0.041±0.017, Brier "
                        "0.032±0.002. Temperature scaling (T=0.89±0.26 from "
                        "validation) → ECE 0.035±0.011, Brier 0.031±0.002; "
                        "T varies by seed, mid-range bins noisy. Treat "
                        "probabilities as ranking scores until recalibrated "
                        "in-domain.")
        y = text(ax, y, "Recommended operating point: two-stage — candidate "
                        "generation at validation FAR cap ~2%, then heatmap "
                        "+ multi-pod + temporal confirmation before a "
                        "high-confidence pin. Crop FAR ≠ alarm rate (thousands "
                        "of windows/scan); per-scan FAR must be measured at "
                        "track level in Stage 1.", bold=False)
        pdf.savefig(fig); plt.close(fig)
        figure(pdf, "stage07_dashboard.png",
               "Figure 5 — Threshold-policy comparison and ECE.")
        figure(pdf, "calibration_curves.png",
               "Figure 6 — Reliability curves, raw vs temperature-scaled.")

        # limitations + next
        fig, ax, y = page(pdf, "5. Limitations")
        y = bullets(ax, y, [
            "Domain gap (largest): lake controlled targets; no surf, "
            "bubbles, drift, clothing/pose variety, wave motion.",
            "Crop classification ≠ detection; full-frame detector untested.",
            "Possible near-duplicate UATD frames; metrics may be optimistic.",
            "Small sample: ~30 unique test bodies/seed; wide CIs.",
            "Simulator assumptions illustrative, not evidence.",
            "Calibration approximate/seed-variable; recalibrate in-domain."])
        y = text(ax, y, "6. Next steps", size=13, bold=True)
        y = bullets(ax, y, [
            "Stage 1 pool/lake mannequin data with borrowed sensor (AquaEye "
            "loaner / lab multibeam): range, time-to-detect, pin error vs "
            "RTK, per-scan FAR, motion-correction proof.",
            "Full-frame detector; joint peak-inside + per-scan FAR evaluation "
            "under FAR≤2% policy.",
            "Three-pod controlled trials with lifeguards (mannequin, safety "
            "protocol), timed drills vs surface baseline.",
            "Frequency/waveform study for bubble penetration; custom array "
            "only after data justifies it.",
            "Collaboration sought: sonar mentorship, equipment access, "
            "surf-zone science, lifeguard partners. Author seeks paid "
            "research-staff role (OPT from Feb 2027) and/or funded PhD."])
        y = text(ax, y, "References", size=13, bold=True)
        y = bullets(ax, y, [
            "Xie et al. 2022, Scientific Data, DOI 10.1038/s41597-022-01854-w; "
            "data figshare 21331143.",
            "Nga et al. 2024, Remote Sensing 16(21):4036; Bath archive DOI "
            "10.15125/BATH-01467.",
            "Nguyen, Lee & Lee 2019, Sensors 20(1):94.",
            "Leighton et al. 2010, Proc. R. Soc. A 466:3453–3478 (TWIPS)."],
            size=9.5)
        y = text(ax, y, "Reproducibility: code/metrics/figures in Stage 0 "
                        "folder (src/run_stage0*.py, tracking_sim.py, "
                        "run_stage06/07); Python 3.12, PyTorch 2.16.0+cpu, "
                        "scikit-learn 1.5.2. Repo not public pending "
                        "dataset-license check.", size=9.5, italic=True)
        pdf.savefig(fig); plt.close(fig)
    print("wrote", REP / "technical-report.pdf")


if __name__ == "__main__":
    main()
