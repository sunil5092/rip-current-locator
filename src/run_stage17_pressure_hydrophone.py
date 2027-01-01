"""Stage 1.7 — Pressure / hydrophone confirmation feasibility (physics, not a trial).

Question (from docs/SOLUTION-ROADMAP.md multimodal hypothesis, after Stage
1.6 ruled out EM): can a pressure sensor / hydrophone on a portable pod
*confirm* a sonar candidate — tell a submerged human body from surf
clutter at 3-10 m — as an independent second channel?

"Pressure" conflates three different channels, tested separately:
  (a) Low-frequency dynamic pressure: flow blockage / dipole disturbance
      of a body in wave orbital flow (the fish lateral-line idea).
  (b) Passive acoustic (hydrophone): sounds the victim makes — exhaled
      bubbles, struggling/splashing.
  (c) Listening to our own sonar ping's echo is just the sonar receiver,
      not an independent channel (same bubble clutter), so it is not a
      confirmation layer and is excluded here.

This is an order-of-magnitude physics calculation, not a measurement.
No hardware was built and no water trial was run. Stated assumptions:
  * Surf: wave height H = 1.5 m (sensitivity 0.5-2.5), period T = 9 s
    (6-12), water depth h = 3 m, pod/sensor 1 m below mean surface.
  * Body: sphere volume 0.07 m^3, equivalent radius a = 0.255 m (as 1.6),
    held FIXED in the orbital flow. That is generous: a near-neutrally
    buoyant submerged body largely moves WITH the flow, so the real
    relative flow and dipole disturbance are smaller than computed.
  * Linear wave theory for orbital velocity / dynamic pressure;
    potential-flow dipole pressure p_body ~ 0.5 * rho * omega * U * a^3 / r^2
    (unsteady Bernoulli on the dipole potential; order-unity factors
    omitted, sensitivity is in the (a/r)^2-style scaling, not the factor).

Three checks, predeclared gate for "pressure/hydrophone as a remote
confirmation layer at 3-10 m in surf" — ALL must pass:
  G1 signal existence: the confirmation signal must be present for the
     target state this system exists for — a submerged, possibly
     unconscious/silent person — for at least half of a 60 s window.
     A channel that only confirms a breathing/struggling victim misses
     exactly the victim sonar is needed to find.
  G2 low-frequency pressure SNR: body dipole pressure at r = 3 m must be
     within 40 dB of the wave dynamic pressure at the same sensor
     (i.e. p_body/p_wave > -40 dB). -40 dB already grants a generous
     40 dB of wave common-mode cancellation from depth/IMU referencing
     on a bobbing pod; the raw ratio is also reported.
  G3 passive-acoustic distinctness: victim bubble sound must be
     separable from breaking-wave bubble sound — either a frequency band
     where the victim dominates, or entrained-air volume (the bubble
     creation rate that drives bubble noise) within 10x of a breaker's.
     If both are ringing bubbles in the same band and the breaker makes
     >>10x more of them continuously, a hydrophone confirms "bubbles",
     which surf produces constantly without any victim.

Prior art / literature context (searched Jan 1, 2027):
  * Passive diver detection works for OPEN-CIRCUIT SCUBA: regulator hiss
    plus periodic exhalation bursts (~1-1.3 s), detected at ~24 m in a
    harbour (NRL San Diego measurements, reviewed in Zhang 2007) and
    localised at far longer range in quiet shallow water (Korenbaum et
    al., JASA 2019, 30-1200 Hz respiratory noise). A drowning swimmer
    has no regulator and no periodic breathing cycle to average over.
  * Breaking-wave noise is dominated by ringing bubbles, 500 Hz-50 kHz,
    spectral peak ~500-2000 Hz (Deane 1997 surf-zone measurements;
    plunging-breaker flume work, Oceanologia 2013, acoustic efficiency
    ~1e-9 to 1e-8 of dissipated wave energy). Victim exhalation bubbles
    are the same mechanism in the same band.
  * Surf-generated noise is strong and impulsive in the surf zone
    itself (SandyDuck'97: plunging breakers 5-10 dB above spilling,
    sharp onsets), i.e. the noise source surrounds the sensor.

Outputs: results/metrics_stage17_pressure_hydrophone.json and, when run
from the stage0 tree, figures/stage17_dashboard.png.
"""
import json
import math
import os

RHO = 1025.0          # kg/m^3 seawater
G = 9.81
BODY_VOLUME = 0.07    # m^3
A_BODY = (3 * BODY_VOLUME / (4 * math.pi)) ** (1 / 3)  # ~0.255 m


def wavenumber(omega, h):
    """Solve omega^2 = g k tanh(k h) by bisection."""
    lo, hi = 1e-6, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if G * mid * math.tanh(mid * h) < omega ** 2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def wave_state(H, T, h=3.0, z=-1.0):
    """Linear-wave dynamic pressure amplitude and orbital velocity at depth z."""
    omega = 2 * math.pi / T
    k = wavenumber(omega, h)
    amp = H / 2.0
    kp = math.cosh(k * (z + h)) / math.cosh(k * h)          # pressure factor
    p_wave = RHO * G * amp * kp                              # Pa amplitude
    u_orb = amp * omega * math.cosh(k * (z + h)) / math.sinh(k * h)
    return {"H_m": H, "T_s": T, "omega_rad_s": round(omega, 3),
            "k_rad_m": round(k, 4), "wavelength_m": round(2 * math.pi / k, 1),
            "p_wave_Pa": round(p_wave, 1), "u_orbital_m_s": round(u_orb, 3)}


def p_body(H, T, r, h=3.0, z=-1.0):
    """Dipole pressure disturbance of a fixed body sphere in orbital flow."""
    omega = 2 * math.pi / T
    ws = wave_state(H, T, h, z)
    return 0.5 * RHO * omega * ws["u_orbital_m_s"] * A_BODY ** 3 / r ** 2


def ratio_db(H, T, r):
    return 20 * math.log10(p_body(H, T, r) / wave_state(H, T)["p_wave_Pa"])


def main():
    base = wave_state(1.5, 9.0)
    ranges = [0.5, 1, 1.5, 2, 3, 5, 10]
    pressure = [{
        "range_m": r,
        "p_body_Pa": round(p_body(1.5, 9.0, r), 4),
        "p_wave_Pa": base["p_wave_Pa"],
        "ratio_db": round(ratio_db(1.5, 9.0, r), 1),
    } for r in ranges]
    # Sensitivity: ratio vs H (both pressures scale with H -> ratio ~flat)
    # and vs T, at r = 3 m.
    sens_H = [{"H_m": H, "ratio_db_at_3m": round(ratio_db(H, 9.0, 3), 1)}
              for H in (0.5, 1.0, 1.5, 2.5)]
    sens_T = [{"T_s": T, "ratio_db_at_3m": round(ratio_db(1.5, T, 3), 1)}
              for T in (6, 9, 12)]
    # Range at which ratio reaches -40 dB (gate) in base surf.
    r_gate = 3.0 * 10 ** ((ratio_db(1.5, 9.0, 3) + 40) / 40.0)  # p ~ 1/r^2
    # Hydrostatic equivalent: depth error that equals p_body at 3 m.
    depth_equiv_mm = 1000 * p_body(1.5, 9.0, 3) / (RHO * G)

    # G3 air-volume comparison (stated assumptions, order-of-magnitude).
    # Victim: one exhalation 0.5-2 L of air, transient, then silent.
    # Breaker: crest segment 10 m, bubble-plume cross-section ~0.5 m^2,
    # void fraction 0.01-0.10 -> entrained air per breaker, renewed
    # every wave period for as long as surf runs.
    victim_air_L = (0.5, 2.0)
    breaker_air_L = tuple(10 * 0.5 * vf * 1000 for vf in (0.01, 0.10))
    air_ratio = (breaker_air_L[0] / victim_air_L[1],
                 breaker_air_L[1] / victim_air_L[0])

    gate = {
        "G1_signal_exists_for_silent_victim": False,
        "G1_detail": (
            "Passive-acoustic source = exhalation/struggle. For the target "
            "state (submerged, possibly unconscious) the source is absent: "
            "availability 0% of the window, vs >=50% required. Scuba "
            "passive detection (regulator + periodic 1-1.3 s exhalation "
            "bursts, ~24 m harbour detection) does not transfer: a "
            "drowning swimmer has no regulator and no breathing cycle. "
            "Sonar is active and interrogates a silent body; a hydrophone "
            "cannot confirm a victim who makes no sound."),
        "G2_pressure_ratio_at_3m_above_minus40db": ratio_db(1.5, 9.0, 3) > -40,
        "G2_detail": (
            f"Base surf (H=1.5 m, T=9 s): wave dynamic pressure "
            f"{base['p_wave_Pa']:.0f} Pa vs body dipole disturbance "
            f"{p_body(1.5, 9.0, 3):.2f} Pa at 3 m = "
            f"{ratio_db(1.5, 9.0, 3):.0f} dB. The -40 dB level is reached "
            f"only inside ~{r_gate:.2f} m. Ratio is ~independent of H "
            f"(both scale with wave height: {sens_H[0]['ratio_db_at_3m']} dB "
            f"at H=0.5 m, {sens_H[-1]['ratio_db_at_3m']} dB at H=2.5 m), so "
            f"calmer surf does not rescue it. p_body at 3 m equals the "
            f"hydrostatic change from a {depth_equiv_mm:.2f} mm depth "
            f"change of the sensor — pod bobbing swamps it. Estimate is "
            f"generous (body held fixed; a drifting body disturbs less)."),
        "G3_passive_acoustic_distinct_from_surf_bubbles": False,
        "G3_detail": (
            f"Victim exhalation bubbles and breaking-wave bubbles are the "
            f"same ringing-bubble mechanism in the same band "
            f"(500 Hz-50 kHz, peak ~500-2000 Hz) — no victim-dominated "
            f"frequency window. Entrained air per breaker "
            f"~{breaker_air_L[0]:.0f}-{breaker_air_L[1]:.0f} L (10 m crest, "
            f"void fraction 0.01-0.10, renewed every ~9 s) vs one victim "
            f"exhalation {victim_air_L[0]}-{victim_air_L[1]} L, once: "
            f"~{air_ratio[0]:.0f}-{air_ratio[1]:.0f}x more bubble creation "
            f"from surf, continuously, surrounding the sensor. A "
            f"hydrophone would confirm 'bubbles present', which is true "
            f"with or without a victim."),
    }
    gate["passed"] = all([gate["G1_signal_exists_for_silent_victim"],
                          gate["G2_pressure_ratio_at_3m_above_minus40db"],
                          gate["G3_passive_acoustic_distinct_from_surf_bubbles"]])

    out = {
        "stage": "1.7 pressure/hydrophone confirmation feasibility (physics calculation)",
        "method": ("Order-of-magnitude physics: linear-wave dynamic pressure and "
                   "orbital velocity vs potential-flow dipole pressure of a "
                   "0.07 m^3 body sphere; passive-acoustic source existence and "
                   "entrained-air volume comparison vs breaking waves. "
                   "No hardware, no water trial."),
        "assumptions": {
            "surf_base": {"H_m": 1.5, "T_s": 9, "depth_m": 3, "sensor_z_m": -1},
            "body_volume_m3": BODY_VOLUME,
            "body_equivalent_radius_m": round(A_BODY, 3),
            "body_held_fixed_in_flow": True,
            "victim_exhalation_air_L": list(victim_air_L),
            "breaker_air_L_per_10m_crest": list(breaker_air_L),
        },
        "limits": ("Physics estimate, not a measurement. Linear waves and a "
                   "sphere dipole omit order-unity geometry factors; the "
                   "deciding scalings are p_body ~ a^3/r^2 against a wave "
                   "pressure ~rho*g*H/2, source absence for a silent victim, "
                   "and identical bubble physics. Pool/lake quiet-water "
                   "hydrophone results would not transfer to surf."),
        "wave_state_base": base,
        "pressure_vs_range": pressure,
        "sensitivity_H": sens_H,
        "sensitivity_T": sens_T,
        "range_at_minus40db_m": round(r_gate, 2),
        "depth_change_equivalent_to_p_body_at_3m_mm": round(depth_equiv_mm, 3),
        "air_volume_ratio_breaker_to_victim": [round(air_ratio[0]), round(air_ratio[1])],
        "gate": gate,
        "adopted_as_remote_confirmation": False,
        "verdict": (
            "NOT adopted as a remote (3-10 m) confirmation layer in surf: "
            "all three gate checks fail, for three different reasons — the "
            "passive signal does not exist for a silent victim (G1), the "
            "low-frequency body pressure disturbance is ~78 dB below wave "
            "pressure at 3 m and only reaches -40 dB inside ~0.3 m (G2), "
            "and victim bubble sound is indistinguishable in mechanism, "
            "band and (far smaller) volume from surf bubble noise (G3). "
            "With EM (Stage 1.6) also ruled out, the multimodal-confirmation "
            "hypothesis loses both proposed legs: confirmation must come "
            "from the sonar channel itself (temporal persistence, Stage 1.5, "
            "plus viewpoint change / better detector), not from an "
            "independent EM or pressure channel."),
        "retained_roles_hypothesis": (
            "A hydrophone/pressure sensor may still earn its place as an "
            "ENVIRONMENT sensor, not a victim confirmer (hypothesis, "
            "untested): (1) breaking-wave noise envelope to time sonar "
            "epochs into lulls between breakers, when bubble clutter is "
            "lowest — directly relevant to Stage 1.5's unmeasured clutter "
            "correlation rho; (2) sea-state/clutter-level estimate to adapt "
            "the confirmation threshold; (3) pressure/depth sensing already "
            "needed for pod motion correction. Stage 1 pool trials cannot "
            "test (1)-(2) (no breakers); they need lake/surf noise recordings "
            "paired with sonar scans."),
        "prior_art": [
            "Passive open-circuit scuba detection: regulator/exhalation "
            "bursts ~1-1.3 s, first detected ~24 m in San Diego harbour "
            "(NRL measurements reviewed in Zhang, ICSV14 2007, diver "
            "detection sonars and target strength).",
            "Korenbaum et al., J. Acoust. Soc. Am. 146, 4507 (2019): "
            "30-1200 Hz respiratory noise localises an open-circuit scuba "
            "diver to ~220 m in noisy shallow water — breathing apparatus "
            "required, quiet-water context.",
            "Deane (1997) surf-zone measurements, La Jolla: individual "
            "bubble resonances dominate surf noise 500 Hz-50 kHz; "
            "SandyDuck'97 surf-noise array: plunging breakers 5-10 dB "
            "above spilling, sharp onsets (JASA, PubMed 12186029).",
            "Plunging-breaker flume acoustics, Oceanologia 55(4), 2013: "
            "noise spectrum broad maximum 500-2000 Hz, peak ~1 kHz; "
            "acoustic energy 1e-9 to 1e-8 of dissipated wave energy.",
        ],
        "next": ("Return to the sonar channel: full-frame detector, or "
                 "viewpoint-decorrelation test for multi-pod voting. "
                 "Hydrophone re-enters only as a surf-noise gating sensor "
                 "paired with real sonar scans in waves."),
    }

    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.normpath(os.path.join(
        here, "../results/metrics_stage17_pressure_hydrophone.json"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", path)
    print(json.dumps({"gate_passed": gate["passed"],
                      "ratio_db_at_3m": round(ratio_db(1.5, 9.0, 3), 1),
                      "range_at_minus40db_m": round(r_gate, 2),
                      "air_ratio": [round(air_ratio[0]), round(air_ratio[1])]},
                     indent=2))
    make_dashboard(out)


def make_dashboard(out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable, dashboard skipped")
        return
    here = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.normpath(os.path.join(here, "..", "figures"))
    if not os.path.isdir(fig_dir):
        print("no figures/ dir next to src/, dashboard skipped (repo copy)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Stage 1.7 — Pressure/hydrophone confirmation feasibility (physics calc, surf H=1.5 m, T=9 s)\n"
                 "Gate FAILED on all 3 checks: no independent pressure confirmation in surf",
                 fontsize=12, fontweight="bold")

    pr = out["pressure_vs_range"]
    r = [p["range_m"] for p in pr]
    axes[0].plot(r, [p["ratio_db"] for p in pr], "o-", label="body dipole / wave pressure")
    axes[0].axhline(-40, color="r", ls="--", label="-40 dB gate (generous)")
    axes[0].axvspan(3, 10, color="gray", alpha=0.15, label="pod range 3-10 m")
    axes[0].set_xlabel("range (m)"); axes[0].set_ylabel("ratio (dB)")
    axes[0].set_title("G2 pressure SNR: -78 dB at 3 m\n(-40 dB only inside ~0.3 m)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    labels = ["scuba diver\n(regulator +\nperiodic exhale)", "struggling\nvictim\n(transient)", "silent /\nunconscious\nvictim (target)"]
    avail = [100, 10, 0]  # illustrative availability, labelled as such
    axes[1].bar(labels, avail, color=["seagreen", "darkorange", "firebrick"])
    axes[1].axhline(50, color="r", ls="--", label="50% gate")
    axes[1].set_ylabel("signal availability in 60 s window (%)\n(illustrative, see doc)")
    axes[1].set_title("G1 signal existence:\npassive sound needs breathing")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y")
    axes[1].tick_params(labelsize=8)

    cats = ["one victim\nexhalation", "one breaker\n(10 m crest,\nrenewed ~9 s)"]
    lo = [0.5, 50]; hi = [2, 500]
    axes[2].bar(cats, hi, color=["steelblue", "firebrick"], alpha=0.35)
    axes[2].bar(cats, lo, color=["steelblue", "firebrick"])
    axes[2].set_yscale("log"); axes[2].set_ylabel("entrained air (L, log scale)")
    axes[2].set_title("G3 bubble volume: surf makes\n~25-1000x more, same band/mechanism")
    axes[2].grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.88])
    path = os.path.join(fig_dir, "stage17_dashboard.png")
    fig.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    main()
