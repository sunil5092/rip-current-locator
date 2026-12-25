# Stage 1 Pool/Lake Experiment Protocol
## Portable multi-pod imaging-sonar locator for submerged rip-current victims

**Author:** Sunil Kumar Mekalaboina · Independent researcher · sunilkumarmekalaboina@gmail.com
**Version:** 1.0 · December 25, 2026 · Status: preparation pack — no trials run, no outreach sent, no purchases made
**Predecessor:** Stage 0 software proof (UATD lake sonar): at a validation false-alarm cap of 2%, crop-classification precision 0.767 ± 0.046, recall 0.761 ± 0.025, F1 0.764 ± 0.029, test FAR 1.86% ± 0.47%; heatmap peak-inside-box 90.0% ± 3.3% (3 seeds). Lake/shallow-water data — **not** surf performance.

> **Mission boundary.** The system locates a submerged person and guides human rescuers to a live pin. It does not lift, tow, or replace lifeguards. All Stage 1 trials use a mannequin only. No human subjects underwater, ever, in this protocol.

---

## 1. Objectives and hypotheses

Stage 0 proved software can detect a human body in real forward-looking sonar imagery and fuse repeated detections into a localization heatmap. Stage 1 answers the questions open data cannot:

| # | Question | Hypothesis (to be tested, not assumed) | Primary metric |
|---|---|---|---|
| Q1 | At what range does detection of a submerged mannequin become unreliable? | Pd ≥ 0.8 out to ≥ 20 m in calm pool/lake water with a borrowed sensor | Pd vs range curve |
| Q2 | How often does the system cry wolf per scan? | ≤ 1 false pin per 20 target-absent scans at the FAR ≤ 2% operating point | Per-scan false-alarm rate |
| Q3 | How fast is first detection after deployment? | Median time-to-first-detection ≤ 60 s from sensor-in-water | Time-to-detect distribution |
| Q4 | How accurate is the pin? | Median pin error ≤ 3 m vs ground truth in calm water | Pin error (m) |
| Q5 | Does motion correction hold the pin steady on a bobbing pod? | Pin-error degradation ≤ 50% between fixed mount and free-floating pod in small waves/wake | Pin error, fixed vs floating |
| Q6 | What breaks detection? (depth, orientation, clothing, clutter, aeration) | Orientation (side-on vs head-on) and aeration are the largest degraders | Pd by condition |

**Kill/pivot gate.** If Pd < 0.5 at 15 m in calm water with the best available borrowed sensor, or per-scan false alarms cannot be brought under 1 per 10 scans by threshold/fusion tuning, stop and reassess sensor choice/frequency before any surf work. A negative result here is a publishable, decision-grade result — it is not a failure to hide.

**Explicitly out of scope for Stage 1:** breaking surf, rip-current drift tracking, multi-pod fusion in waves, custom sonar hardware, any claim of operational rescue performance. Those are Stage 2–3, gated on Stage 1 data.

## 2. Test article: mannequin specification

| Property | Specification | Rationale |
|---|---|---|
| Type | Water-rescue training manikin (e.g. Ruth Lee / equivalent), adult size | Standard lifeguard training proxy; agencies already own them — ask to borrow before buying |
| Length / mass | 1.6–1.85 m; ballasted to near-neutral buoyancy, slow sink | Matches adult body size; submerged victim is typically near-neutral/slowly sinking, not floating |
| Buoyancy trim | Adjustable ballast so it holds set depth ±0.3 m for ≥ 60 s, or rests on bottom in shallow trials | Repeatable depth conditions |
| Clothing | Trial sets: (a) swimwear, (b) t-shirt + shorts, (c) wetsuit | Clothing changes acoustic return; Stage 0 data had no clothing variety |
| Marking | High-visibility surface float on a measured tether for ground truth/recovery; **no** reflective/metal additions on the body itself | Ground truth without changing the acoustic target |
| Handling | Two-person lift; rinse/dry after salt/brackish use | Safety and equipment care |

Record manikin make/model, ballast configuration, and clothing set for every trial. If a borrowed agency manikin differs from spec, record actuals — do not silently substitute.

## 3. Sensor options (borrow first, buy last)

Prices below are December 2026 checks from project research; re-verify before any spend. **No purchase without Sunil's explicit approval.**

| Option | What it is | Strengths | Limits | Cost route |
|---|---|---|---|---|
| **A. AquaEye Pro loaner (VodaSafe)** | Handheld active sonar, 220 kHz, up to 50 m range, built-in AI target detection | Purpose-built for drowning-victim detection; manufacturer reportedly lends units to agencies for trials; lower frequency may penetrate aeration better | Closed system — raw sonar export may be limited (verify); handheld scanning ≠ pod geometry; rated average in ocean waves, poor in fast aerated water | **$0 if loaner granted** (purchase packages were $17,995–$39,995 — not a Stage 1 purchase) |
| **B. University/lab multibeam** | e.g. Tritech Gemini / Teledyne BlueView / Blueprint Oculus class forward-looking imaging sonar via a professor/lab partner | Raw imagery compatible with Stage 0 pipeline; same sensor class as UATD (Gemini); expert supervision | Access depends on collaboration; scheduling around lab priorities | $0 via collaboration; the professor-outreach track exists for this |
| **C. Blue Robotics Ping360** | Mechanical scanning sonar, 750 kHz, 50 m max range | Cheapest ownable sensor ($2,850, Dec 2026 check); open ecosystem, raw data | Full 360° scan at max range ≈ 33 s — too slow to track drift; single-beam image quality below multibeam | Rental if available; purchase **only with approval** and only if A/B fail |
| **D. Oculus M750d-class multibeam** | Dual-frequency 750 kHz / 1.2 MHz imaging sonar | Research-grade imagery; dual-frequency bubble study possible | ~$25,654 on a July 2025 US Navy order — grant/lab money only | Not a personal purchase; Stage 3+ via lab/grant |

**Recommended order:** A and B in parallel (drafts in `outreach-drafts/`), C only as fallback, D only through a lab. Whichever sensor is used, log make/model/firmware/settings (frequency, range, gain) per trial — results are sensor-specific and must never be reported as sensor-agnostic.

**Mounts to test:** (1) fixed tripod/pole mount (baseline), (2) free-floating pod mock-up — hull + sonar head suspended 0.5 m and 1.0 m below surface, IMU/GPS logging — to test Q5 motion correction before building real pods.

## 4. Sites

| Site | Use | Requirements |
|---|---|---|
| Indoor/outdoor pool (SEMO or municipal) | Controlled range/depth/orientation matrix; wave-machine sessions if available | Written facility permission, lifeguard on duty, off-hours lane/section booking, no public swimmers in test area |
| Calm lake (e.g. local reservoir cove) | Longer ranges (to 40 m), natural clutter, bottom types, small wake | Landowner/agency permission, boat/kayak support, weather limits, retrieval plan |
| Wave pool (if accessible) | Aeration/wave-motion degradation (Q6) | Facility permission; wave height logged per trial |

No ocean/surf trials in Stage 1. Site selection must confirm: water depth ≥ 3 m in test area (or record actual), measured grid possible, electrical safety (battery equipment only near water), and insurance/liability requirements of the facility.

## 5. Trial matrix

Full factorial over all factors is infeasible; use a core matrix plus one-factor sweeps. Every cell: ≥ 5 replicate scans unless noted. Randomize trial order within a session; operator scoring detections is blind to mannequin position where practical (second person places the mannequin).

**Core matrix (pool, fixed mount):** range {5, 10, 15, 20, 30 m} × depth {0.5 m below surface, mid-water, on bottom} × orientation {side-on, head-on, feet-on} = 45 cells × 5 = 225 scans. Clothing set (a).

**Sweeps (one factor varied, others at core center: 15 m, mid-water, side-on):**
- Clothing: sets (b), (c) — 2 × 5 scans.
- Clutter: none / rocks / logs-branches / seaweed analogue / mixed debris field — 5 × 5.
- Target-absent: clutter-only scans for per-scan FAR — ≥ 100 scans across clutter types (this is the trust metric; do not skimp).
- Mount/motion: fixed vs floating pod (0.5 m / 1.0 m sonar depth) × calm vs generated wake/wave-machine low/high — 3 × 3 × 5.
- Aeration (wave pool or bubble curtain if available): none / low / high — 3 × 5, with dissolved-air proxy logged (visual grade + wave height).
- Lake extension: range {20, 30, 40 m} × bottom {sand, rock, vegetation} — 9 × 5, plus 30 target-absent scans.

**Session plan:** ~3 pool sessions (core + sweeps), 1–2 lake days. Each scan ≤ 60 s of sonar recording plus setup; a trained 3-person team (operator, mannequin handler, logger/safety) can run ~60–90 scans per 3-hour session. Total ≈ 450–550 scans.

## 6. Ground truth

Pin error is only as good as ground truth. Use the best available, in order:

1. **Measured grid (pool, preferred):** lane-line/tape grid + depth marks; mannequin position read to ±0.1 m; sensor position surveyed from pool edge.
2. **RTK GPS (lake):** RTK rover on mannequin surface float and on sensor/pods; expected ±0.02–0.05 m horizontal. Log fix quality; discard float-only fixes for pin-error analysis.
3. **Total station / laser rangefinder + compass** where RTK is unavailable; document expected error.

Record ground truth in the same coordinate frame as the pin (local ENU meters from a defined origin + lat/lon). Tether float offset from body center must be measured and corrected, not ignored. Time-sync all devices to a common clock (GPS time or NTP) before each session; log sync offset.

## 7. Metrics and definitions

| Metric | Definition | Reported as |
|---|---|---|
| Pd (probability of detection) | Fraction of target-present scans with a confirmed pin within 5 m of ground truth | Pd vs range curve with Wilson 95% CIs, per condition |
| Per-scan FAR | Fraction of target-absent scans producing a confirmed pin anywhere | Rate + count; also false pins per hour |
| Time-to-first-detection | Sensor-in-water (or scan start) → first confirmed pin within 5 m | Median + IQR; censored trials (never detected) counted, not dropped |
| Pin error | Horizontal distance, pin vs ground-truth body center | Median, 90th percentile, by range/mount |
| Depth error | Reported vs measured mannequin depth | Median absolute error (m) |
| Track continuity (floating trials) | Fraction of 2 s epochs with pin within 5 m during 120 s drift/wake trial | % + longest dropout (s) |
| Detector scores | Raw model score at pin and at ground truth | Distributions for threshold re-tuning (FAR ≤ 2% policy from Stage 0.7) |

"Confirmed pin" = heatmap peak passing the pre-registered threshold + persistence rule (e.g. peak inside a 5 m cell in ≥ 3 of 5 consecutive frames). Pre-register threshold and persistence rule before trials; any post-hoc tuning is reported separately as exploratory.

## 8. Data logging schema (Stage 0 compatible)

One folder per session: `stage1-data/YYYY-MM-DD_site/` containing `session.json`, `trials.csv`, raw sonar exports, and `annotations.json`. Field names mirror Stage 0 code conventions (`bbox` as [x_min, y_min, x_max, y_max] in image pixels, class label `human_body`) so Stage 0 training/eval code can ingest Stage 1 frames with a thin adapter.

**trials.csv columns:** `trial_id, session_id, timestamp_utc, site, sensor_make, sensor_model, frequency_khz, range_setting_m, gain, mount_type, sonar_depth_m, target_present, mannequin_depth_m, orientation, clothing_set, clutter_type, wave_height_m, aeration_grade, gt_x_m, gt_y_m, gt_lat, gt_lon, gt_method, pin_x_m, pin_y_m, pin_depth_m, pin_score, time_to_detect_s, detected, false_pin, operator, notes`

**annotations.json (per frame):** `{"image": "frames/trial012_f003.png", "trial_id": "...", "boxes": [{"class": "human_body", "bbox": [x0, y0, x1, y1]}], "sensor_pose": {"x_m": 0, "y_m": 0, "heading_deg": 0, "pitch_deg": 0, "roll_deg": 0}, "timestamp_utc": "..."}`

**session.json:** site, permissions reference, team, weather/water conditions, equipment list with serials, clock-sync method, deviations from protocol.

Raw data is never overwritten; analysis works on copies. Back up same day (two locations). Faces/license plates of bystanders: avoid recording; delete incidental captures.

## 9. Analysis plan

1. **Primary:** Pd vs range (logistic fit + Wilson CIs), per-scan FAR, time-to-detect, pin error — against Q1–Q6 and the kill gate.
2. **Detector transfer:** run the Stage 0 CNN unchanged on Stage 1 frames (zero-shot domain-gap measurement), then fine-tune with session-grouped splits (never random frame splits — near-duplicates leak). Report both; the gap is a result, not an embarrassment.
3. **Threshold policy:** carry the Stage 0.7 FAR ≤ 2% validation-cap policy into Stage 1; re-derive operating point on Stage 1 validation sessions only.
4. **Motion correction:** pin error with vs without IMU correction on floating trials (Q5).
5. **Error gallery:** every false pin and missed detection saved as an image with condition labels — the most useful artifact for professor/lab discussions.
6. **Reporting:** technical report v2 with the same honesty standard as Stage 0: measured vs illustrative labelled, CIs shown, negative results included. No surf claims from pool data.

## 10. Safety and permissions

- Mannequin only; **no person underwater as a target, no exceptions.**
- Written permission from facility/agency before any session; lifeguard or agency safety officer present per facility rules; test area closed to public swimmers.
- Minimum team of 3; designated safety lead with stop authority; weather/lightning limits for lake days (stop on thunder, wind > facility limit).
- Battery-powered equipment near water only; no mains cables across wet decks; GFCI where facility requires.
- Boat/kayak work: PFDs, float plan, retrieval line on mannequin and pods.
- Insurance: confirm facility/agency requirements; university affiliation (if via lab partner) may cover — verify, do not assume.
- Data/privacy: signage at site; no recording of public; follow facility media rules.
- Immigration/status: any paid role arising from partnerships must be checked against OPT rules with the DSO before acceptance. Volunteer trial participation by agency staff is their employer's decision.

## 11. Budget tiers

| Tier | Contents | Cost |
|---|---|---|
| **$0 loaner/collaboration** | AquaEye loaner or lab multibeam, borrowed agency manikin, pool time via partner, existing laptop/phones for logging | $0 (transport/food only) |
| **Low (≤ $500, approval required)** | Ballast/trim kit, tethers, floats, measuring grid/tape, waterproof logging tablet case, printing/signage, pool rental hours if not donated | Planning estimate — get quotes first |
| **Sensor purchase (approval + gate)** | Ping360 $2,850 (Dec 2026 check) only if loaner/lab routes fail after documented attempts | $2,850 + mount/battery |
| **Lab/grant tier** | Oculus-class multibeam, RTK GPS kit, wave-pool rental | Via professor/lab/grant only — not personal funds |

Rule: Stage 1 must be executable at the $0 tier. Spending is a decision Sunil makes with quotes in hand, never a surprise.

## 12. Timeline (relative, from outreach send)

| Weeks | Milestone |
|---|---|
| 0 | Sunil approves drafts; send AquaEye loaner + pool + lifeguard emails (one-tap each) |
| 1–3 | Replies, site visit, permissions, manikin borrow arranged; logging code + session templates ready |
| 4 | Dry-run session (no sensor or borrowed unit): grid, ground truth, team roles, timing |
| 5–7 | Pool sessions 1–3 (core matrix + sweeps) |
| 8 | Lake day(s); floating-pod motion trials |
| 9–10 | Analysis, error gallery, technical report v2, updated one-pager |
| 11–12 | Professor/lab outreach wave with Stage 1 results; Stage 2 (multi-pod) design review |

Calendar note: OPT starts Feb 6, 2027; road trip Jan 2–14, 2027. Realistic first pool session is late Jan–Feb 2027 depending on replies. The 90-day proof plan (Dec 23, 2026–Mar 22, 2027) already reserves Phase 3 for this protocol and outreach.

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No loaner / no lab access | Parallel tracks A+B; Ping360 fallback only with approval; protocol is sensor-agnostic |
| Pool refuses / insurance blocker | Municipal pools, agency training pools, lake-first variant of matrix |
| Mannequin acoustically unlike a person | Clothing sets + ballast trim; report as mannequin results; compare with UATD human-body returns |
| Near-duplicate frames inflate metrics | Session-grouped splits; pre-registered threshold; target-absent FAR emphasis |
| Pin error dominated by ground-truth error | Measured grid/RTK; report GT method and expected error with every pin-error figure |
| Scope creep into surf trials | Stage gates; lifeguard partner + safety protocol required before any open-water wave work |

## Appendix: session checklist (print per session)

Permissions on site · safety lead named · team of 3 · clock sync · grid/RTK verified · manikin trim checked · sensor settings logged · target-absent scans scheduled · backup drive present · weather check · stop conditions briefed.
