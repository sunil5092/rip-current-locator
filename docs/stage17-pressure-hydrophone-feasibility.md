# Stage 1.7 — Pressure / hydrophone confirmation feasibility

**Verdict: NOT adopted as a remote confirmation layer in surf. Gate
failed on all three predeclared checks.** This is a physics calculation,
not a measurement: no hardware was built, no water trial was run.

## Question

After Stage 1.6 ruled out electromagnetic confirmation, the
[solution roadmap](SOLUTION-ROADMAP.md) multimodal hypothesis had one
leg left: can a pressure sensor / hydrophone on a portable pod confirm
a sonar candidate at 3–10 m in surf — "that is a human body, not surf
clutter" — as an independent second channel?

"Pressure" conflates three channels, tested separately:

- **(a) Low-frequency dynamic pressure** — flow blockage / dipole
  disturbance of a body in wave orbital flow (the fish lateral-line idea).
- **(b) Passive acoustic** — sounds the victim makes: exhaled bubbles,
  struggling.
- **(c) Listening to our own sonar echo** is just the sonar receiver,
  with the same bubble clutter — not an independent channel, excluded.

## Method

Order-of-magnitude physics (`src/run_stage17_pressure_hydrophone.py`,
`results/metrics_stage17_pressure_hydrophone.json`):

- Surf base case H = 1.5 m, T = 9 s, depth 3 m, sensor 1 m below the
  surface; sensitivity H = 0.5–2.5 m, T = 6–12 s.
- Body = sphere of 0.07 m³ (a ≈ 0.256 m, as Stage 1.6), held **fixed**
  in the orbital flow — generous, since a near-neutrally buoyant body
  largely drifts *with* the flow and disturbs it less.
- Linear-wave dynamic pressure and orbital velocity; dipole pressure
  disturbance p_body ~ ½·ρ·ω·U·a³/r².

## Gate results (all three had to pass)

| Check | Requirement | Result |
|---|---|---|
| G1 signal existence | Signal present for a submerged, possibly unconscious/silent victim ≥50% of a 60 s window | **Fail.** Passive sound needs exhalation/struggle; for the target state the source is absent (0%). Passive *scuba* detection (regulator hiss + periodic 1–1.3 s exhalation bursts, first detected ~24 m in a harbour) does not transfer — a drowning swimmer has no regulator and no breathing cycle to average over. Sonar is active and interrogates a silent body; a hydrophone cannot confirm a victim who makes no sound. |
| G2 pressure SNR | Body dipole pressure at 3 m within 40 dB of wave dynamic pressure (already grants 40 dB of common-mode cancellation on a bobbing pod) | **Fail by ~38 dB.** Wave pressure ≈ 7,231 Pa vs body disturbance ≈ 0.89 Pa at 3 m = **−78 dB**; −40 dB is reached only inside ~0.33 m. The ratio is independent of wave height (both scale with H: −78 dB at H = 0.5 m and at 2.5 m), so calmer surf does not rescue it. The body signal at 3 m equals the hydrostatic change from a 0.09 mm depth change of the sensor. |
| G3 distinctness | Victim bubble sound separable from breaking-wave bubble sound (a victim-dominated band, or entrained-air volume within 10×) | **Fail.** Same ringing-bubble mechanism, same band (500 Hz–50 kHz, peak ~500–2000 Hz) — no victim-dominated window. One breaker (10 m crest, void fraction 0.01–0.10) entrains ~50–500 L of air, renewed every wave period, vs one victim exhalation of 0.5–2 L, once: ~25–1000× more bubble creation from surf, continuously, surrounding the sensor. A hydrophone confirms "bubbles present" — true with or without a victim. |

## Consequence for the roadmap

With EM (Stage 1.6) and pressure/hydrophone (this stage) both ruled
out as remote confirmation, the multimodal-confirmation hypothesis
loses both proposed legs. Confirmation must come from the sonar
channel itself: temporal persistence (Stage 1.5, gate passed at
rho = 0.5 on bootstrap lake stills), viewpoint change across pods
(q across angles still unmeasured), and a better detector
(full-frame). That is now the critical path, and it makes measuring
real clutter correlation rho and viewpoint q in pool/lake trials the
decisive experiments.

## What a hydrophone may still do (hypothesis, untested)

As an **environment sensor**, not a victim confirmer:

1. **Surf-noise gating** — breaking-wave noise envelope to time sonar
   epochs into lulls between breakers, when bubble clutter is lowest.
   Directly relevant to Stage 1.5's unmeasured rho: if false alarms
   cluster under breakers, gating epochs by noise could cut them.
2. **Sea-state / clutter-level estimate** to adapt the confirmation
   threshold honestly instead of assuming calm.
3. Pressure/depth sensing is already needed for pod motion correction.

Pool trials cannot test (1)–(2) — no breakers. They need wave/lake/surf
noise recordings paired with sonar scans. Quiet-water hydrophone
results must not be read as surf evidence, the same warning as EM in
fresh water (Stage 1.6).

## Prior art

- Passive open-circuit scuba detection: regulator/exhalation bursts
  ~1–1.3 s, first detected ~24 m in San Diego harbour (NRL measurements
  reviewed in Zhang, ICSV14 2007).
- Korenbaum et al., *J. Acoust. Soc. Am.* 146, 4507 (2019): 30–1200 Hz
  respiratory noise localises an open-circuit scuba diver to ~220 m in
  noisy shallow water — breathing apparatus required.
- Deane (1997), La Jolla surf zone: individual bubble resonances
  dominate surf noise 500 Hz–50 kHz. SandyDuck'97: plunging breakers
  5–10 dB above spilling, sharp onsets.
- Plunging-breaker flume acoustics, *Oceanologia* 55(4), 2013: noise
  spectrum broad maximum 500–2000 Hz, peak ~1 kHz; acoustic energy
  10⁻⁹–10⁻⁸ of dissipated wave energy.
