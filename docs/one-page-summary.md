# Portable Multi-Pod Imaging Sonar for Locating Submerged Rip-Current Victims
### Research outreach summary v2 — now with measured Stage 0 results

**Sunil Kumar Mekalaboina** · Independent researcher · sunilkumarmekalaboina@gmail.com
*December 25, 2026 · v2 supersedes Dec 22 summary (targets only) with measured software results*

## The problem
When a rip current sweeps a swimmer seaward and they submerge beneath breaking waves, the person becomes invisible to eyes, cameras, and drones. Rescuers may reach the area quickly yet lack the one thing retrieval depends on: a continuously updated underwater location. The search area grows with drift while the rescue window closes.

## The idea: location only, humans rescue
Two or three portable floating sonar pods are deployed by drone, jet ski, boat, or lifeguard near the last-seen point and predicted rip path. Each pod holds imaging sonar 0.5–1 m below the aerated surface layer, fixes its position/orientation with GPS/compass/IMU/depth, and runs edge AI to distinguish a human-sized target from rock, debris, and seaweed. Multi-pod fusion produces a live map pin — direction, distance, depth, drift, confidence — for the rescuers who perform retrieval.

**Deploy → Scan below the foam → Fuse → Locate → Guide**

## Why it may work where current tools struggle
Breaking-wave bubble clouds scatter and attenuate sound, so a single shore-based scanner looks *through* the worst layer. Handheld AI sonar (e.g. AquaEye Pro) proves portable detection is wanted, but is rated only average in ocean waves and poor in fast, aerated water. Several close-range viewpoints *inside* the search area, beneath the worst aeration, give independent angles: if bubbles block one view, another pod may still see the person.

## Stage 0 measured results (software proof, lake data)
Open UATD forward-looking sonar (1,600 images, 149 human-body; Tritech Gemini, lake/shallow water). Small CNN (23.6k params) + mined hard negatives, grouped splits, 3 seeds, thresholds chosen on validation only:

- **Detector:** precision **0.767 ± 0.046**, recall **0.761 ± 0.025**, **F1 0.764 ± 0.029** at a validation false-alarm cap of 2% (test FAR 1.86% ± 0.47%)
- **Localization:** heatmap peak inside the true body box in **90.0% ± 3.3%** of held-out human images (30/seed); median peak-to-center 14.8 px
- **Key findings:** hard-negative mining is what fixes localization (60% → 90%); false-alarm-capped thresholding beats max-F1 on stability; probabilities are ranking scores until recalibrated in-domain
- **Simulator (illustrative assumptions):** 3-pod particle-filter tracking held ~2.1 m median pin error vs ~15.2 m surface-search baseline

**Honest limits:** lake mannequin data — no surf, bubbles, drift, clothing/pose variety, or wave motion. Crop classification ≠ full-frame detection. These numbers prove the software pipeline, **not** ocean performance.

## Next: Stage 1 pool/lake trials (protocol ready)
Borrowed sensor (AquaEye loaner / lab multibeam), mannequin-only, lifeguard-supervised: Pd vs range, per-scan false alarms, time-to-detect, pin error vs measured ground truth, motion-correction on a floating pod. Pre-registered threshold, kill/pivot gate, full error gallery. Then multi-pod controlled trials with lifeguard partners; custom sonar only after data justifies it.

## What I'm seeking
- **Mentorship/collaboration** in sonar, ocean acoustics, estimation/tracking, or surf-zone science
- **Equipment access** (loaner/lab multibeam) and pool/lake trial partners
- A **paid research-staff role** (OPT from Feb 6, 2027) and/or **funded PhD path** (Fall 2028 entry) in this area — no unpaid research, no self-funded second MS

Full 9-page proposal, Stage 0 technical report, and Stage 1 protocol available on request.
