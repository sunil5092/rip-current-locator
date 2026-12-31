"""Stage 1.6 — Electromagnetic confirmation feasibility (physics, not a trial).

Question (from docs/SOLUTION-ROADMAP.md multimodal hypothesis): can an
electromagnetic (EM) channel *confirm* a sonar candidate — i.e. tell a
submerged human body from surf clutter (bubble clouds, foam, rocks) at the
ranges a portable pod would need (candidate pin 3-10 m away, seawater)?

This is an order-of-magnitude physics calculation, not a measurement.
No hardware was built and no water trial was run. Every input is a stated
assumption with a source or a sensitivity range:

  * Seawater conductivity sigma ~ 4 S/m (typical 3-5 S/m).
  * Fresh water sigma ~ 0.01 S/m; chlorinated pool water higher (~0.1 S/m
    assumed here as a scenario, not a measurement).
  * Effective whole-body conductivity sigma_body ~ 0.4 S/m at ~100 kHz
    (muscle ~0.36 S/m transverse at 100 kHz, fat much lower; whole-body
    effective value is an assumption, sensitivity-checked 0.2-0.8 S/m).
  * Body modelled as a sphere of volume 0.07 m^3 (70 kg person),
    equivalent radius a = 0.255 m. Elongation changes factors of order
    unity, not the (a/r)^3 near-field scaling that decides this stage.

Three independent checks, predeclared gate for "EM as a remote confirmation
layer at 3-10 m in seawater" — ALL must pass:
  G1 propagation: two-way field attenuation at R = 10 m < 40 dB at some
     frequency that also gives spatial resolution <= ~3 m
     (wavelength in seawater lambda = 2*pi*delta, resolution ~ lambda/2).
  G2 signal size: quasi-static dipole perturbation of the primary field
     at r = 3 m, |K|*(a/r)^3, > 0.1% (1e-3) — below that, pod motion in
     surf, salinity/temperature drift and bubble noise swamp the signal
     for a portable (non-fixed-geometry) sensor. This threshold is a
     stated engineering judgement, sensitivity-checked in the output.
  G3 distinctness: conductivity-contrast dipole coefficient
     K = (sigma_obj - sigma_medium) / (sigma_obj + 2*sigma_medium)
     for a body must differ from an air void (bubble cloud / foam,
     sigma ~ 0, K = -0.5 in any medium) by > 0.2, otherwise EM confirms
     "something less conductive than seawater", which surf produces
     constantly without any victim.

Prior art found in literature search (Dec 31, 2026), for context:
  * 1974 US Army Land Warfare Laboratory EM swimmer detector: 400 kHz,
    three 14 ft (4.3 m) dipole antennas over ~140 sq ft (13 m^2),
    detected swimmers up to 7 ft (2.1 m) above the array in a salt-water
    pool (sigma ~ 3 S/m) and brackish water. Near-field gate with fixed
    geometry — not remote confirmation of a sonar candidate.
  * 2025 EPJ Web of Conferences grounded-cable method: conductive /
    non-conductive spheroids (diver-in-wetsuit model) in shallow seawater
    via electrode antennas. Same near-field, fixed-geometry family.

Outputs: results/metrics_stage16_em_feasibility.json and, when run from
the stage0 tree, figures/stage16_dashboard.png.
"""
import json
import math
import os

MU0 = 4 * math.pi * 1e-7

SIGMA_SEA = 4.0        # S/m, typical seawater 3-5
SIGMA_POOL = 0.1       # S/m, assumed chlorinated-pool scenario
SIGMA_FRESH = 0.01     # S/m, fresh water scenario
SIGMA_BODY = 0.4       # S/m, effective whole-body assumption (~100 kHz)
BODY_VOLUME = 0.07     # m^3
A_BODY = (3 * BODY_VOLUME / (4 * math.pi)) ** (1 / 3)  # ~0.255 m


def skin_depth(f_hz, sigma):
    """delta = sqrt(1 / (pi f mu sigma)) for a good conductor."""
    return math.sqrt(1.0 / (math.pi * f_hz * MU0 * sigma))


def two_way_attenuation_db(f_hz, sigma, range_m):
    """Field attenuation there-and-back: 20*log10(exp(-2R/delta))."""
    return -20 * (2 * range_m / skin_depth(f_hz, sigma)) / math.log(10)


def dipole_K(sigma_obj, sigma_medium):
    return (sigma_obj - sigma_medium) / (sigma_obj + 2 * sigma_medium)


def perturbation(sigma_obj, sigma_medium, r_m):
    """Secondary/primary field ratio, quasi-static sphere dipole."""
    return abs(dipole_K(sigma_obj, sigma_medium)) * (A_BODY / r_m) ** 3


def main():
    freqs = [100, 1_000, 10_000, 100_000, 400_000, 1_000_000, 10_000_000]
    propagation = []
    for f in freqs:
        d = skin_depth(f, SIGMA_SEA)
        propagation.append({
            "f_hz": f,
            "skin_depth_seawater_m": round(d, 4),
            "wavelength_seawater_m": round(2 * math.pi * d, 3),
            "resolution_lambda_over_2_m": round(math.pi * d, 3),
            "two_way_attenuation_db_at_3m": round(two_way_attenuation_db(f, SIGMA_SEA, 3), 1),
            "two_way_attenuation_db_at_10m": round(two_way_attenuation_db(f, SIGMA_SEA, 10), 1),
            "skin_depth_freshwater_m": round(skin_depth(f, SIGMA_FRESH), 3),
        })

    # G1: any frequency with <40 dB two-way at 10 m AND resolution <= 3 m?
    # Scan finely instead of only the table frequencies.
    g1_ok_freqs = []
    f = 10.0
    while f <= 1e8:
        if (two_way_attenuation_db(f, SIGMA_SEA, 10) > -40
                and math.pi * skin_depth(f, SIGMA_SEA) <= 3.0):
            g1_ok_freqs.append(f)
        f *= 1.02
    # Boundary frequencies for the report.
    # attenuation: delta >= 2*10*20/(40*ln10) ; resolution: delta <= 3/pi
    delta_min_atten = 2 * 10 * 20 / (40 * math.log(10))
    delta_max_resol = 3.0 / math.pi
    f_max_atten = 1.0 / (math.pi * MU0 * SIGMA_SEA * delta_min_atten ** 2)
    f_min_resol = 1.0 / (math.pi * MU0 * SIGMA_SEA * delta_max_resol ** 2)

    ranges = [1, 1.5, 2, 2.1, 3, 5, 10]
    signal = [{
        "range_m": r,
        "perturbation_pct_seawater": round(100 * perturbation(SIGMA_BODY, SIGMA_SEA, r), 5),
        "perturbation_pct_pool": round(100 * perturbation(SIGMA_BODY, SIGMA_POOL, r), 5),
        "perturbation_pct_freshwater": round(100 * perturbation(SIGMA_BODY, SIGMA_FRESH, r), 5),
    } for r in ranges]
    # Range at which seawater perturbation falls to 0.1% and 0.01%.
    k_sea = abs(dipole_K(SIGMA_BODY, SIGMA_SEA))
    r_at_0p1pct = A_BODY * (k_sea / 1e-3) ** (1 / 3)
    r_at_0p01pct = A_BODY * (k_sea / 1e-4) ** (1 / 3)

    contrast = {
        "K_body_in_seawater": round(dipole_K(SIGMA_BODY, SIGMA_SEA), 3),
        "K_body_in_pool": round(dipole_K(SIGMA_BODY, SIGMA_POOL), 3),
        "K_body_in_freshwater": round(dipole_K(SIGMA_BODY, SIGMA_FRESH), 3),
        "K_air_void_any_medium": -0.5,
        "K_rock_sigma0p01_in_seawater": round(dipole_K(0.01, SIGMA_SEA), 3),
        "body_vs_air_gap_seawater": round(abs(dipole_K(SIGMA_BODY, SIGMA_SEA) - (-0.5)), 3),
        "sensitivity_sigma_body_0p2_to_0p8_K_seawater": [
            round(dipole_K(s, SIGMA_SEA), 3) for s in (0.2, 0.8)],
    }

    gate = {
        "G1_propagation_and_resolution_at_10m": len(g1_ok_freqs) > 0,
        "G1_detail": (
            f"40 dB two-way at 10 m needs delta >= {delta_min_atten:.2f} m "
            f"(f <= {f_max_atten:.0f} Hz); 3 m resolution needs "
            f"delta <= {delta_max_resol:.2f} m (f >= {f_min_resol:.0f} Hz). "
            "No frequency satisfies both in seawater."),
        "G2_signal_at_3m_above_0p1pct": perturbation(SIGMA_BODY, SIGMA_SEA, 3) > 1e-3,
        "G2_detail": (
            f"Perturbation at 3 m in seawater = "
            f"{100 * perturbation(SIGMA_BODY, SIGMA_SEA, 3):.4f}%; "
            f"0.1% level reached only inside {r_at_0p1pct:.2f} m, "
            f"0.01% inside {r_at_0p01pct:.2f} m."),
        "G3_distinct_from_air_void_gap_above_0p2":
            contrast["body_vs_air_gap_seawater"] > 0.2,
        "G3_detail": (
            f"K_body(sea) = {contrast['K_body_in_seawater']} vs "
            f"K_air = -0.5, K_rock = {contrast['K_rock_sigma0p01_in_seawater']}: "
            "in seawater a body, a bubble cloud and a rock are all simply "
            "'much less conductive than the medium' — EM cannot separate them."),
    }
    gate["passed"] = all([gate["G1_propagation_and_resolution_at_10m"],
                          gate["G2_signal_at_3m_above_0p1pct"],
                          gate["G3_distinct_from_air_void_gap_above_0p2"]])

    out = {
        "stage": "1.6 electromagnetic confirmation feasibility (physics calculation)",
        "method": ("Order-of-magnitude physics: skin depth / two-way attenuation / "
                   "wavelength in seawater, quasi-static dipole perturbation "
                   "|K|(a/r)^3 for a 0.07 m^3 body sphere, conductivity-contrast "
                   "coefficient K vs air void and rock. No hardware, no water trial."),
        "assumptions": {
            "sigma_seawater_S_per_m": SIGMA_SEA,
            "sigma_pool_S_per_m_assumed": SIGMA_POOL,
            "sigma_freshwater_S_per_m": SIGMA_FRESH,
            "sigma_body_effective_S_per_m_assumed": SIGMA_BODY,
            "body_volume_m3": BODY_VOLUME,
            "body_equivalent_radius_m": round(A_BODY, 3),
        },
        "limits": ("Physics estimate, not a measurement. Sphere model, uniform-field "
                   "dipole approximation, good-conductor skin depth; elongation, "
                   "electrode geometry and lock-in detection change factors of "
                   "order unity, not the (a/r)^3 scaling or the K-value overlap. "
                   "Freshwater/pool numbers do not transfer to surf."),
        "propagation_seawater": propagation,
        "signal_perturbation": signal,
        "range_at_0p1pct_perturbation_seawater_m": round(r_at_0p1pct, 2),
        "range_at_0p01pct_perturbation_seawater_m": round(r_at_0p01pct, 2),
        "contrast": contrast,
        "gate": gate,
        "adopted_as_remote_confirmation": False,
        "verdict": (
            "NOT adopted as a remote (3-10 m) confirmation layer in seawater: "
            "all three gate checks fail. EM remains plausible only as a "
            "close-range (<~2 m), fixed-geometry near-field gate — the family "
            "the 1974 Army swimmer detector (400 kHz, 4.3 m dipoles, detection "
            "to 2.1 m above a fixed array) and the 2025 grounded-cable "
            "spheroid work belong to — e.g. a pool/pier sensor fence, not a "
            "portable pod confirming a sonar candidate in surf. In freshwater "
            "the contrast flips sign and grows (K ~ +0.93), so pool results "
            "would flatter EM and must not be read as surf evidence."),
        "prior_art": [
            "US Army Land Warfare Laboratory, Feasibility Study for an "
            "Underwater Detection System, Apr 1974 (AD0778157): 400 kHz EM "
            "swimmer detector, three 14 ft dipoles over ~140 sq ft, swimmers "
            "detected to 7 ft above the array, salt-water pool sigma ~3 S/m "
            "and brackish water.",
            "EPJ Web of Conferences 318, 03005 (2025): grounded-cable "
            "electrode antennas detecting conductive/non-conductive spheroids "
            "(diver-in-wetsuit model) in shallow seawater.",
            "Seawater sigma 3-5 S/m; skin depth at 1 MHz ~0.27 m "
            "(sigma=3.5 S/m), Scientific Reports 2023, "
            "doi:10.1038/s41598-023-45663-6.",
            "Muscle conductivity ~0.36 S/m transverse at 100 kHz rising to "
            "~0.50 S/m at 1 MHz (Gabriel-model table, PMC4850985); fat "
            "~0.02-0.2 S/m (Kangasmaa et al., Bioelectromagnetics 2025).",
        ],
        "next": ("Pressure/hydrophone confirmation feasibility next, or return "
                 "to detector improvement (full-frame). EM only re-enters as a "
                 "fixed-geometry close-range gate if a guarded-beach fence "
                 "use-case is chosen."),
    }

    here = os.path.dirname(os.path.abspath(__file__))
    for rel in ("../results/metrics_stage16_em_feasibility.json",):
        path = os.path.normpath(os.path.join(here, rel))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(out, fh, indent=2)
        print("wrote", path)
    print(json.dumps({"gate": gate, "contrast": contrast,
                      "range_at_0p1pct_m": round(r_at_0p1pct, 2)}, indent=2))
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
    fig.suptitle("Stage 1.6 — EM confirmation feasibility (physics calc, seawater sigma=4 S/m)\n"
                 "Gate FAILED on all 3 checks: EM is not a remote confirmation layer in surf",
                 fontsize=12, fontweight="bold")

    prop = out["propagation_seawater"]
    f = [p["f_hz"] for p in prop]
    axes[0].plot(f, [p["two_way_attenuation_db_at_10m"] for p in prop], "o-", label="two-way atten. @10 m (dB)")
    axes[0].axhline(-40, color="r", ls="--", label="-40 dB gate")
    axes[0].set_xscale("log"); axes[0].set_xlabel("frequency (Hz)")
    axes[0].set_title("G1a propagation: dies fast\nabove ~2 kHz at 10 m")
    axes[0].set_ylim(-320, 30)
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    axes[1].plot(f, [p["resolution_lambda_over_2_m"] for p in prop], "o-", color="darkorange")
    axes[1].axhline(3, color="r", ls="--", label="3 m gate")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("frequency (Hz)"); axes[1].set_ylabel("resolution lambda/2 (m)")
    axes[1].set_title("G1b resolution: needs\nf >= ~70 kHz for 3 m")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    sig = out["signal_perturbation"]
    r = [s["range_m"] for s in sig]
    axes[2].plot(r, [s["perturbation_pct_seawater"] for s in sig], "o-", label="seawater")
    axes[2].plot(r, [s["perturbation_pct_freshwater"] for s in sig], "s-", label="freshwater")
    axes[2].axhline(0.1, color="r", ls="--", label="0.1% gate")
    axes[2].axvline(2.1, color="gray", ls=":", label="1974 detector max 2.1 m")
    axes[2].set_yscale("log"); axes[2].set_xlabel("range (m)")
    axes[2].set_ylabel("field perturbation (%)")
    axes[2].set_title("G2 signal size |K|(a/r)^3\nbody vs air K: -0.43 vs -0.50 (G3 fail)")
    axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.88])
    path = os.path.join(fig_dir, "stage16_dashboard.png")
    fig.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    main()
