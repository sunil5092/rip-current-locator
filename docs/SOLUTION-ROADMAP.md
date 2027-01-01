# Solution roadmap — reliable submerged-person location

> **Status: hypothesis + staged validation plan. Nothing here is proven in
> surf.** Measured results so far are lake/shallow-water mannequin sonar
> (UATD) and labelled simulations — see [STAGES.md](STAGES.md).
> This document defines what "working and reliable" must mean, and the
> evidence required before any operational claim.

## Mission

Detect and **continuously locate** a submerged person near shore (rip
currents, waves, invisible to eyes/cameras) fast enough for human
rescuers to reach them. The system locates; humans and existing craft
retrieve. Solution-first, not sonar-bound: any sensor combination that
meets the gates below is acceptable.

## Reliability definition (targets to validate, not claims)

| Quantity | Target gate | Why |
|---|---|---|
| Time-to-pin | ≤ 60 s from pod deployment to first confirmed pin | Rescue window is minutes |
| Pin error | Median ≤ 3 m, p90 ≤ 10 m vs ground truth | A diver/jet-ski must search a small area |
| False track rate | < 1 false confirmed track per 10 empty deployments (≤10% absent alarm at track level) | A pin that cries wolf gets ignored |
| Confirmed-localized | ≥ 50% of present trials at the false-track gate (non-vacuous: detecting nobody fails) | Prevents threshold-artifact "success" |
| Track continuity | Pin maintained ≥ 80% of epochs over 3 min drift, gaps ≤ 10 s | Victim moves with the rip |
| Sea-state envelope | Measured, stated explicitly (wave height, aeration, current) — performance outside envelope = "do not deploy / degraded" mode | Honest limits save lives; silent failure kills |

Every gate is predeclared before each stage's test set is touched.
Thresholds tune on validation only; test is evaluated once.

## What the evidence says so far (failure-first)

- Crop detection + heatmap pin work on lake data: pin inside body box
  90.0% ± 3.3%, F1 0.764 ± 0.029 (Stage 0.6/0.7).
- **Single-scan alarming fails:** raw false pins on 90% of empty scans
  (0.8); single-scan confirmation rejected (0.9); heatmap-peak score at
  the ≤10% false-alarm goal localizes 0/30 (1.3). Better scan scores
  (support, max-window, composite) are under test (1.4).
- **Multi-pod voting is not magic:** false peaks are clutter-driven and
  coincide same-view (q = 0.74, Stage 1.1). Voting helps only if
  viewpoint change decorrelates clutter — unproven, must be measured
  across angles in real water.
- Sonar's known enemy is bubble clouds from breaking waves
  (attenuation can reach tens of dB/m). Any sonar-only design must
  measure its aeration envelope, not assume it.

## Multimodal fusion hypothesis (unproven)

> **Update Jan 1, 2027:** both proposed confirmation legs have now failed
> predeclared physics gates — EM (Stage 1.6) and pressure/hydrophone
> (Stage 1.7) are ruled out as remote confirmation in surf. Items 2–3
> below are retained as the original hypothesis record; confirmation
> must come from the sonar channel itself (temporal persistence,
> viewpoint change, better detector). A hydrophone may still serve as
> a surf-noise gating/environment sensor (untested hypothesis).

Different sensors fail for different reasons; fuse them so one sensor's
blind spot is another's strength:

1. **Sonar proposes.** Imaging sonar below the aerated layer generates
   candidates + heatmap pin (current detector). Sensitive, high
   false-alarm — never alarms alone.
2. **Electromagnetic conductivity confirms.** Seawater is highly
   conductive; a body (tissue, lungs, clothing, trapped air) is a
   relatively insulating obstacle. Electrode/coil arrays
   (electrical/magnetic induction tomography) could detect that
   "body shadow" through foam and turbidity that blind sonar/cameras.
   Expected range: metres, coarse resolution — a confirmation signal,
   not an image. Unproven for this use; open-boundary reconstruction
   and wave-motion noise are the research risks.
3. **Pressure / lateral-line tracks.** Fish sense nearby objects via
   flow blockage and wake. Differential pressure/flow sensor arrays on
   pods could maintain track between sonar pings and detect the
   hydrodynamic disturbance of a body in current. Wave pressure is
   largely common-mode and may be subtractable; unproven.
4. **Drift model directs.** Rip-current particle filter (last-seen
   point, current estimate, pod GPS drift) maintains the probability
   heatmap; sensors update it; output is pin + confidence + drift,
   never false binary certainty.
5. **Tactile curtain fallback.** If remote sensing cannot meet gates:
   a breakaway sensor-strand curtain deployed across the predicted
   rip path intercepts the drifting person; contact = exact location.
   Entanglement/wildlife/deployment-time risks require safety-first
   testing; last resort, not first choice.

Fusion rule hypothesis: confirmed pin requires agreement of ≥2
independent modalities (or one modality + temporal persistence +
multi-viewpoint agreement), with per-modality false-alarm rates
measured separately so the combined rate is computed, not hoped.

## Staged validation

1. **Software (done/ongoing):** open-data detector, scan scores,
   tracking simulator, EM/pressure forward models in simulation.
2. **Pool:** mannequin, borrowed/loaner sonar, measured ground truth;
   detection vs range, per-scan false alarms, EM/pressure bench tests
   beside sonar on identical trials.
3. **Lake:** range extension, real clutter, drift/track continuity,
   viewpoint-decorrelation (q across angles) measurement.
4. **Controlled surf:** lifeguard partners, mannequin only, graded
   sea states; measure the envelope where gates hold and where they
   break. No human subjects until mannequin gates pass and safety
   review approves.
5. **Operational pilot:** only with lifeguard agency ownership,
   training, and failure-mode drills (degraded mode must announce
   itself).

## Kill / pivot criteria

- Pool detection probability < 0.5 at 15 m calm water, or >1 false
  pin/10 scans after confirmation → sensor approach reassessed.
- Viewpoint q stays > ~0.5 across angles and composite scan score
  cannot meet gates → sonar-only path killed; EM/pressure become
  primary, sonar demoted to candidate generation, or tactile curtain
  promoted.
- EM confirmation shows no body-vs-clutter separation at ≥2 m in pool
  → drop EM, do not carry dead weight.
- Any stage that cannot state its sea-state envelope honestly does
  not advance.

## Open questions that decide the design

- False-peak coincidence q and correlation rho across real viewpoints.
- Sonar frequency/waveform vs bubble attenuation (incl. nonlinear
  bubble-suppression ideas such as twin inverted pulse sonar).
- ~~EM body-shadow signal-to-noise~~ — answered negatively, Stage 1.6.
- ~~Pressure-array wave common-mode rejection~~ — answered negatively, Stage 1.7 (-78 dB at 3 m).
- Does surf-noise gating (hydrophone-timed sonar epochs) cut clutter correlation rho?
- Deployment time by drone/jet-ski/lifeguard vs the 60 s gate.
