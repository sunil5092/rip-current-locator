#!/usr/bin/env python3
"""Stage 0.5 tracking simulator v1 (ILLUSTRATIVE assumptions, not ocean data).

Synthetic rip-current drift, 3 virtual pods, detector-like detections
(Pd / false alarms / bubble-dropout bursts), particle-filter fusion into a
probability heatmap + live pin. Compared with single-pod PF and a
surface-search baseline (last-seen + predicted drift, growing uncertainty).
"""
import json, math, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGS = ROOT / "results", ROOT / "figures"
T, DT = 180, 1.0
DEPLOY_T = 20
ASSUMPTIONS = dict(
    duration_s=T, deploy_t_s=DEPLOY_T, scan_interval_s=2,
    detection_prob_at_close_range=0.78, sonar_range_m=45,
    range_noise_m=1.5, bearing_noise_deg=3.0, pod_gps_noise_m=0.8,
    false_alarm_prob_per_pod_scan=0.05,
    bubble_dropout="Markov burst per pod: enter 3%/scan, exit 25%/scan; Pd x0.15 in burst",
    rip_speed_m_s="peak 1.2±0.4 m/s, center 80±10 m (true, unknown to filter), width 18 m",
    note="Simulator assumptions are illustrative, anchored loosely to v3 "
         "detector recall/FAR; NOT measured surf performance.")


def rip_velocity(pos, center=80.0, peak=1.2):
    """pos (...,2): x offshore, y alongshore. Returns velocity."""
    x, y = pos[..., 0], pos[..., 1]
    channel = np.exp(-((y - center) ** 2) / (2 * 18 ** 2))
    decay = np.exp(-np.maximum(x - 60, 0) / 90)
    vx = peak * channel * decay + 0.08
    vy = 0.25 * np.sin(x / 45) * channel - 0.002 * (y - center)
    return np.stack([vx, vy], axis=-1)


def simulate(seed, n_pods=3, record=False):
    rng = np.random.default_rng(seed)
    true_center, true_peak = 80 + rng.normal(0, 10), max(0.5, 1.2 + rng.normal(0, 0.4))
    victim = np.array([35.0, true_center]) + rng.normal(0, 3, 2)
    last_seen = victim.copy()
    # pod anchors: triangle around last-seen + predicted path
    anchors = np.array([[55, 55], [55, 105], [85, 80]], float)[:n_pods]
    anchors += rng.normal(0, 4, anchors.shape)
    pods = anchors.copy()
    in_burst = np.zeros(n_pods, bool)
    # particle filter
    N = 3000
    particles = last_seen + rng.normal(0, 12, (N, 2))
    weights = np.full(N, 1 / N)
    errors, areas, frames = [], [], []
    for t in range(T + 1):
        # victim motion
        if t > 0:
            victim = victim + rip_velocity(victim, true_center, true_peak) * DT + rng.normal(0, 0.5, 2)
            victim[0] = np.clip(victim[0], 5, 195); victim[1] = np.clip(victim[1], 5, 155)
            # pods drift partly with current, thrusters pull to anchor
            pods = pods + 0.55 * rip_velocity(pods, true_center, true_peak) * DT + 0.03 * (anchors - pods) \
                + rng.normal(0, 0.25, pods.shape)
            # particles propagate with rip field + diffusion
            particles = particles + rip_velocity(particles) * DT \
                + rng.normal(0, 0.9, particles.shape)
            particles[:, 0] = np.clip(particles[:, 0], 0, 200)
            particles[:, 1] = np.clip(particles[:, 1], 0, 160)
        detections = []
        if t >= DEPLOY_T and t % 2 == 0:
            for i in range(n_pods):
                # bubble dropout Markov burst
                if in_burst[i]:
                    if rng.random() < 0.25: in_burst[i] = False
                elif rng.random() < 0.03:
                    in_burst[i] = True
                d = victim - pods[i]; dist = np.hypot(*d)
                pd = 0.78 * math.exp(-max(dist - 25, 0) / 30) if dist < 45 else 0.0
                if in_burst[i]: pd *= 0.15
                if rng.random() < pd:
                    bearing = math.atan2(d[1], d[0]) + rng.normal(0, math.radians(3))
                    rng_meas = dist + rng.normal(0, 1.5)
                    pod_gps = pods[i] + rng.normal(0, 0.8, 2)
                    detections.append(pod_gps + rng_meas *
                                      np.array([math.cos(bearing), math.sin(bearing)]))
                if rng.random() < 0.05:  # false alarm in pod disc
                    ang, rr = rng.uniform(0, 2*np.pi), 45*np.sqrt(rng.random())
                    detections.append(pods[i] + rr*np.array([math.cos(ang), math.sin(ang)]))
            # PF update: mixture likelihood per detection + weak miss info
            if detections:
                logw = np.zeros(N)
                for det in detections:
                    d2 = ((particles - det) ** 2).sum(1)
                    like = 0.92 * np.exp(-d2 / (2 * 5.0**2)) / (2*np.pi*25) \
                        + 0.08 / (200*160)
                    logw += np.log(like)
                logw -= logw.max()
                weights = weights * np.exp(logw)
                weights /= weights.sum()
                # resample if degenerate
                if 1 / (weights**2).sum() < N / 2:
                    idx = rng.choice(N, N, p=weights)
                    particles = particles[idx] + rng.normal(0, 0.7, (N, 2))
                    weights = np.full(N, 1 / N)
        pin = (particles * weights[:, None]).sum(0)
        cov = np.cov(particles.T, aweights=weights)
        area = math.pi * 2.3 * math.sqrt(max(np.linalg.det(cov), 1e-6))  # ~90% ellipse
        errors.append(float(np.hypot(*(pin - victim))))
        areas.append(float(area))
        if record and t % 2 == 0:
            frames.append(dict(t=t, victim=victim.copy(), pods=pods.copy(),
                               pin=pin.copy(), particles=particles[::6].copy(),
                               detections=[d.copy() for d in detections],
                               err=errors[-1], area=area))
    return np.array(errors), np.array(areas), frames


def baseline(seed):
    """Surface search: pin = last seen + predicted mean drift; area grows."""
    rng = np.random.default_rng(seed)
    true_center, true_peak = 80 + rng.normal(0, 10), max(0.5, 1.2 + rng.normal(0, 0.4))
    victim = np.array([35.0, true_center]) + rng.normal(0, 3, 2)
    pin = victim.copy(); errors, areas = [], []
    for t in range(T + 1):
        if t > 0:
            victim = victim + rip_velocity(victim, true_center, true_peak) * DT + rng.normal(0, 0.5, 2)
            victim[0] = np.clip(victim[0], 5, 195); victim[1] = np.clip(victim[1], 5, 155)
            pin = pin + rip_velocity(pin) * DT  # perfect mean-field prediction
        # uncertainty radius grows ~ diffusion + model error (illustrative)
        r = 8 + 0.55 * t
        errors.append(float(np.hypot(*(pin - victim))))
        areas.append(math.pi * r * r)
    return np.array(errors), np.array(areas)


def summarize(errs, areas):
    def at(t): return float(np.median(errs[:, t]))
    return dict(median_err_60s=at(60), median_err_120s=at(120),
                median_err_180s=at(180),
                median_err_post_deploy=float(np.median(errs[:, DEPLOY_T:])),
                frac_time_err_lt_10m_post=float((errs[:, DEPLOY_T:] < 10).mean()),
                frac_time_err_lt_5m_post=float((errs[:, DEPLOY_T:] < 5).mean()),
                median_area_120s_m2=float(np.median(areas[:, 120])),
                median_area_180s_m2=float(np.median(areas[:, 180])))


def animate(frames, path):
    fig, ax = plt.subplots(figsize=(9.6, 7.2), dpi=120)
    gx, gy = np.mgrid[0:200:4, 0:160:4]
    rip = np.exp(-((gy - 80) ** 2) / (2 * 18**2)) * np.exp(-np.maximum(gx-60, 0)/90)
    def draw(fr):
        ax.clear()
        ax.imshow(rip.T, origin="lower", extent=[0, 200, 0, 160],
                  cmap="Blues", alpha=0.55, aspect="auto")
        ax.axvspan(0, 12, color="sandybrown", alpha=0.8)
        ax.text(6, 150, "BEACH", ha="center", fontsize=9, weight="bold")
        p = fr["particles"]
        ax.scatter(p[:, 0], p[:, 1], s=3, c="orange", alpha=0.35,
                   label="probability cloud")
        if fr["t"] >= DEPLOY_T:
            for pod in fr["pods"]:
                circ = plt.Circle(pod, 45, fill=False, ls="--", color="teal", alpha=0.5)
                ax.add_patch(circ)
            ax.scatter(fr["pods"][:, 0], fr["pods"][:, 1], s=110, marker="s",
                       c="teal", label="sonar pods", zorder=5)
            for d in fr["detections"]:
                ax.scatter([d[0]], [d[1]], s=60, marker="x", c="red")
        ax.scatter([fr["victim"][0]], [fr["victim"][1]], s=160, marker="*",
                   c="crimson", label="victim (true)", zorder=6)
        ax.scatter([fr["pin"][0]], [fr["pin"][1]], s=140, marker="P",
                   c="darkorange", edgecolors="black", label="live pin", zorder=6)
        ax.plot([fr["pin"][0], fr["victim"][0]], [fr["pin"][1], fr["victim"][1]],
                color="darkorange", ls=":")
        ax.set_xlim(0, 200); ax.set_ylim(0, 160)
        ax.set_xlabel("offshore (m)"); ax.set_ylabel("alongshore (m)")
        state = "deploying pods…" if fr["t"] < DEPLOY_T else "tracking"
        ax.set_title(f"Rip-current locator — tracking simulator (illustrative)\n"
                     f"t={fr['t']}s  {state}  pin error={fr['err']:.1f} m  "
                     f"search area≈{fr['area']:.0f} m²", fontsize=11)
        ax.legend(loc="upper right", fontsize=8)
    anim = FuncAnimation(fig, draw, frames=frames, interval=120)
    anim.save(path, writer=FFMpegWriter(fps=8, bitrate=1800))
    plt.close(fig)


def main():
    t0 = time.time(); runs = 40
    out = {}
    curves = {}
    for name, fn in [("three_pods", lambda s: simulate(s, 3)[:2]),
                     ("single_pod", lambda s: simulate(s, 1)[:2]),
                     ("surface_baseline", baseline)]:
        errs, areas = [], []
        for s in range(runs):
            e, a = fn(1000 + s); errs.append(e); areas.append(a)
        errs, areas = np.stack(errs), np.stack(areas)
        out[name] = summarize(errs, areas)
        curves[name] = (np.median(errs, 0), np.median(areas, 0),
                        np.percentile(errs, 25, 0), np.percentile(errs, 75, 0))
        print(name, json.dumps(out[name]), flush=True)
    _, _, frames = simulate(1007, 3, record=True)
    animate(frames, FIGS / "tracking_sim.mp4")
    # curves figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    t = np.arange(T + 1)
    for name, (med, area, q1, q3) in curves.items():
        axes[0].plot(t, med, label=name); axes[0].fill_between(t, q1, q3, alpha=0.2)
        axes[1].plot(t, area, label=name)
    axes[0].axvline(DEPLOY_T, ls="--", c="gray"); axes[1].axvline(DEPLOY_T, ls="--", c="gray")
    axes[0].set(title="Median pin error (40 sim runs, IQR shaded)",
                xlabel="time (s)", ylabel="error (m)"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].set(title="Median search area", xlabel="time (s)", ylabel="area (m²)",
                yscale="log"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.suptitle("Tracking simulator v1 — ILLUSTRATIVE assumptions, not ocean measurements")
    fig.tight_layout(); fig.savefig(FIGS / "tracking_sim_curves.png"); plt.close(fig)
    res = dict(stage="0.5 tracking simulator v1", runs=runs,
               assumptions=ASSUMPTIONS, results=out, runtime_s=time.time()-t0)
    (RESULTS / "metrics_stage05_sim.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
