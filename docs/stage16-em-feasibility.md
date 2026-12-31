# Stage 1.6 — Electromagnetic confirmation feasibility

**Verdict: NOT adopted as a remote confirmation layer in seawater. Gate
failed on all three predeclared checks.** This is a physics calculation,
not a measurement: no hardware was built, no water trial was run.

## Question

The [solution roadmap](SOLUTION-ROADMAP.md) hypothesised multimodal
fusion: sonar proposes a candidate, an electromagnetic (EM) channel
confirms "that is a human body, not surf clutter" before rescuers are
sent to the pin. For a portable pod, confirmation must work at roughly
3–10 m in seawater, and must separate a body from bubble clouds/foam —
the dominant surf clutter.

## Method

Order-of-magnitude physics (`src/run_stage16_em_feasibility.py`,
`results/metrics_stage16_em_feasibility.json`):

- Seawater conductivity σ ≈ 4 S/m (typical 3–5); fresh water 0.01 S/m;
  chlorinated pool 0.1 S/m (assumed scenario).
- Effective whole-body σ ≈ 0.4 S/m at ~100 kHz (muscle ≈ 0.36 S/m
  transverse at 100 kHz, fat far lower; sensitivity-checked 0.2–0.8).
- Body = sphere of 0.07 m³, equivalent radius a ≈ 0.255 m.
- Skin depth δ = √(1/(πfμσ)); wavelength in seawater λ = 2πδ;
  quasi-static dipole perturbation |K|(a/r)³ with contrast coefficient
  K = (σ_obj − σ_medium)/(σ_obj + 2σ_medium).

## Gate results (all three had to pass)

| Check | Requirement | Result |
|---|---|---|
| G1 propagation + resolution | <40 dB two-way at 10 m **and** ≤3 m resolution at one frequency | **Fail.** 40 dB needs δ ≥ 4.34 m (f ≤ ~3.4 kHz); 3 m resolution needs δ ≤ 0.95 m (f ≥ ~69 kHz). No frequency does both in seawater. At 400 kHz, skin depth is ~0.40 m. |
| G2 signal size | Dipole perturbation at 3 m > 0.1% | **Fail.** 0.027% at 3 m; the 0.1% level is reached only inside ~1.9 m, 0.01% inside ~4.2 m. Below ~0.1%, pod motion in surf and salinity/bubble drift swamp a portable sensor (stated engineering judgement). |
| G3 distinctness | Body K must differ from air void (K = −0.5) by > 0.2 | **Fail.** K_body in seawater = −0.43 (range −0.46…−0.36 for σ_body 0.2–0.8), K_rock ≈ −0.50. In seawater a body, a bubble cloud and a rock are all just "much less conductive than the medium" — EM cannot separate the victim from the clutter it was meant to reject. |

## What EM *can* do (prior art)

EM swimmer detection is real, but only as a **close-range,
fixed-geometry near-field gate**:

- **1974, US Army Land Warfare Laboratory** (AD0778157): 400 kHz EM
  swimmer detector, three 14 ft (4.3 m) dipole antennas over ~140 sq ft
  (13 m²), detected swimmers up to 7 ft (2.1 m) above the array in a
  salt-water pool (σ ≈ 3 S/m) and in brackish water. That 2.1 m ceiling
  matches the G2 calculation (~1.9 m for a 0.1% perturbation).
- **2025, EPJ Web of Conferences 318, 03005**: grounded-cable electrode
  antennas detecting conductive/non-conductive spheroids (a
  diver-in-wetsuit model) in shallow seawater — same fixed-geometry
  family.

So EM re-enters this project only if the use-case changes to a fixed
sensor fence (pool, pier, guarded rip channel with a calibrated
baseline), where geometry is fixed and the victim must pass within ~2 m.
It does not confirm a sonar candidate from a floating pod in surf.

## Warning: pool results would flatter EM

In fresh water the contrast flips sign and grows: K_body ≈ +0.93
(pool scenario +0.50), because the body is *more* conductive than the
medium and air voids are less — body and bubbles become separable.
Any pool EM demo must not be read as surf evidence. The same caution
applies in reverse to sonar lake data throughout this repository.

## Consequence for the roadmap

The multimodal hypothesis loses its EM leg for the portable-pod design.
Remaining confirmation layers: temporal persistence (Stage 1.5, gate
passed at modelled rho = 0.5, real rho unmeasured), multi-pod viewpoint
decorrelation (Stage 1.1: unproven, same-view q = 0.74), a better
detector (full-frame), and pressure/hydrophone feasibility (next
candidate check). Sonar remains the only remote sensing channel with a
physical path to 10–50 m in seawater.

## Sources

- Skin depth in seawater, σ = 3.5 S/m, δ ≈ 0.27 m at 1 MHz:
  *Scientific Reports* 2023, doi:10.1038/s41598-023-45663-6.
- 1974 EM swimmer detector: US Army Land Warfare Laboratory feasibility
  report, AD0778157.
- Grounded-cable spheroid detection: *EPJ Web of Conferences* 318,
  03005 (2025).
- Muscle conductivity vs frequency (Gabriel model table): PMC4850985;
  fat/muscle estimates: Kangasmaa et al., *Bioelectromagnetics* 2025,
  doi:10.1002/bem.22541.
