"""Generate all 7 experimental figures (pure matplotlib, zero LaTeX)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geometry_figures import BLUE, INK, MUTED, ORANGE, TEAL, save
from research.faulkner_data import recordings
from voi_osr_visuals import draw_frustum_geometry, draw_voi_architecture

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.75,
})

UNSEEN_DAY2 = ("day2-S2", "day2-S3", "day2-S4")
CRIMSON = "#9e2a2b"
SLATE = "#3d5a80"
GOLD = "#b5651d"
GRAY_DARK = "#5c6773"


def index_rows(path: Path, keys: tuple[str, ...]) -> dict:
    if len(keys) == 1:
        k = keys[0]
        return {r[k]: r for r in load_csv(path)}
    return {tuple(r[k] for k in keys): r for r in load_csv(path)}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_verified_artifacts(dataset: Path, runs: Path, audit_dir: Path | None = None, ogkf_dir: Path | None = None) -> dict:
    study_dir = runs / "voi-osr-v5" / "results"
    audit_dir = (runs / "voi-osr-v6-audit") if audit_dir is None else audit_dir
    return {
        "dataset": dataset,
        "study_dir": study_dir,
        "audit_dir": audit_dir,
        "pareto": index_rows(study_dir / "pareto.csv", ("condition", "phy", "scope", "method")),
        "fov": index_rows(study_dir / "fov_transitions.csv", ("scope", "method", "stratum")),
        "vacant_pod": load_csv(study_dir / "vacant_pod.csv"),
        "ack_stress": load_csv(study_dir / "ack_stress.csv"),
        "compute_energy": index_rows(study_dir / "compute_energy.csv", ("variant",)),
        "frontier_export": index_rows(audit_dir / "frontier_export.csv", ("phy", "method")),
    }



def draw_fig2_pareto(data: dict, out_path: Path):
    p = data["pareto"]
    lams = ["0.04", "0.02", "0.01", "0.005", "0.002", "0.001", "0"]
    ages = ["20", "10", "5", "3", "2", "1"]
    deltas = ["4", "2.5", "1.5", "1", "0.5"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.72), sharey=True, layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.05)

    for ax, phy, title in zip(axes, ("uncoded", "fec"),
                              ("(a) Uncoded QPSK + 1-Retry ARQ", "(b) Terminated K=7 Soft-Viterbi FEC + ARQ"),
                              strict=True):
        def pt(method):
            m = p[("N0-N3-pooled", phy, "unseen", method)]
            return float(m["airtime_us"]), 100.0 * float(m["within_0p5m"])

        vx, vy = zip(*[pt("Periodic-SVU6-OGKF" if l == "0" else f"VoI-OSR(lam={l})") for l in lams])
        ax.plot(vx, vy, color=TEAL, lw=1.8, marker="o", ms=3.8, label=r"VoI-OSR ($p_w=1$, $\lambda$)")

        x2, y2 = pt("VoI-OSR(lam=0.005)")
        ax.plot(x2, y2, marker="*", ms=9.5, color=ORANGE, markeredgecolor=INK, markeredgewidth=0.6, zorder=6,
                label=r"VoI-OSR ($\lambda=0.005$)")
        ax.annotate(rf"({x2:.2f} $\mu$s, {y2:.1f}%)", xy=(x2, y2), xytext=(x2 + 6.5, y2 - 5.8),
                    fontsize=6.4, color=INK, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))

        ax_pts = [pt(f"AoI-OGKF(T={t})") for t in ages]
        ax.plot(*zip(*ax_pts), color=SLATE, lw=1.2, ls="--", marker="s", ms=3.2, label="AoI-OGKF ($T$)")

        ex, ey = zip(*[pt(f"ET-KF(d={d})") for d in deltas])
        ax.plot(ex, ey, color=CRIMSON, lw=1.2, ls=":", marker="^", ms=3.4, label=r"ET-KF ($\delta$)")

        xf, yf = pt("FULL64-interp-OGKF")
        ax.scatter([xf], [yf], color=BLUE, marker="D", s=34, zorder=5, label="FULL64-interp-OGKF")
        xcv, ycv = pt("XY2-CVKF")
        ax.scatter([xcv], [ycv], color=GOLD, marker="P", s=40, zorder=5, label="XY2-CVKF")
        xh, yh = pt("XY2-hold")
        ax.scatter([xh], [yh], color=GRAY_DARK, marker="v", s=34, zorder=5, label="XY2-hold")
        xd, yd = pt("dPCA6-OGKF")
        ax.scatter([xd], [yd], color="#7b2cbf", marker="X", s=36, zorder=5, label="dPCA6-OGKF")
        xc12, yc12 = pt("cPCA12-OGKF")
        ax.scatter([xc12], [yc12], color="#9d4edd", marker="d", s=34, zorder=5, label="cPCA12-OGKF")

        ax.set_title(title, fontsize=8.0, pad=5)
        ax.set_xlabel(r"Mean Retry-Inclusive Airtime ($\mu\mathrm{s}$/capture)", fontsize=7.6)
        ax.set_xlim(-2, 78)
        ax.set_ylim(0, 50)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel(r"Continuous Tracking $\leq$ 0.5 m (%)", fontsize=7.6)
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="#d0d7de", fontsize=5.9, ncol=1)
    save(fig, out_path)


def draw_fig3_fov_transitions(data: dict, out_path: Path):
    fv = data["fov"]
    vp_rows = data["vacant_pod"]
    strata = [("core", "Core\nFOV"), ("rim", "Frustum\nRim"), ("exit_0_1s", "Exit\n0–1 s"),
              ("exit_1_2s", "Exit\n1–2 s"), ("exit_2_4s", "Exit\n2–4 s"), ("outside", "All\nOutside")]
    methods = [
        ("XY2-CVKF", "XY2-CVKF", GOLD),
        ("ET-KF(d=1)", r"ET-KF ($\delta$=1, CNN)", CRIMSON),
        ("Periodic-SVU6-OGKF", r"Zero-Penalty VoI-OSR ($\lambda=0$)", BLUE),
        ("VoI-OSR(lam=0.005)", r"VoI-OSR ($\lambda=0.005$)", TEAL),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.05)

    x = np.arange(len(strata))
    w = 0.20
    for idx, (mkey, mlabel, col) in enumerate(methods):
        offs = (idx - 1.5) * w
        vals = [float(fv[("unseen", mkey, st)]["rmse_m"]) for st, _ in strata]
        axes[0].bar(x + offs, vals, width=w, color=col, edgecolor="white", linewidth=0.4, label=mlabel)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in strata], fontsize=6.7)
    axes[0].set_ylabel("Trajectory RMSE (m)", fontsize=7.6)
    axes[0].set_title("(a) RMSE Across Frustum Regimes & Exit Windows", fontsize=8.0, pad=5)
    axes[0].set_ylim(0, 2.75)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=6.1, loc="upper left")

    strata_b = strata + [("vacant_pod", "Vacant\nPod")]
    xb = np.arange(len(strata_b))
    vp_map = {}
    for mkey in ("Periodic-XY2", "ET-KF-CNN(d=1)", "VoI-OSR(lam=0.005)"):
        sub = [float(r["tx_rate"]) for r in vp_rows if r["method"] == mkey]
        vp_map[mkey] = float(np.mean(sub))

    methods_b = [
        ("XY2-CVKF", "Periodic XY2", GOLD),
        ("ET-KF(d=1)", r"ET-KF ($\delta$=1, CNN)", CRIMSON),
        ("Periodic-SVU6-OGKF", r"Zero-Penalty VoI-OSR ($\lambda=0$)", BLUE),
        ("VoI-OSR(lam=0.005)", r"VoI-OSR ($\lambda=0.005$)", TEAL),
    ]
    for idx, (mkey, _, col) in enumerate(methods_b):
        offs = (idx - 1.5) * w
        vals = []
        for st, _ in strata_b:
            if st == "vacant_pod":
                if mkey == "XY2-CVKF":
                    vals.append(100.0 * vp_map["Periodic-XY2"])
                elif mkey == "ET-KF(d=1)":
                    vals.append(100.0 * vp_map["ET-KF-CNN(d=1)"])
                elif mkey == "Periodic-SVU6-OGKF":
                    vals.append(np.nan)
                else:
                    vals.append(100.0 * vp_map[mkey])
            else:
                vals.append(100.0 * float(fv[("unseen", mkey, st)]["tx_rate"]))
        axes[1].bar(xb + offs, vals, width=w, color=col, edgecolor="white", linewidth=0.4)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([lbl for _, lbl in strata_b], fontsize=6.5)
    axes[1].set_ylabel("Transmission Duty Cycle (%)", fontsize=7.6)
    axes[1].set_title("(b) Link Activity & Observability Suppression", fontsize=8.0, pad=5)
    axes[1].set_ylim(0, 112)
    axes[1].set_xlim(-0.5, 6.68)
    axes[1].grid(axis="y", alpha=0.25)
    vp_pct = 100.0 * vp_map["VoI-OSR(lam=0.005)"]
    et_pct = 100.0 * vp_map["ET-KF-CNN(d=1)"]
    axes[1].annotate(f"{vp_pct:.1f}% TX\n(empty)", xy=(6 + 1.5 * w, vp_pct + 0.8), xytext=(6.22, 48), ha="center",
                     fontsize=6.0, color=TEAL, fontweight="bold",
                     arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.8))
    axes[1].text(6 - 0.5 * w, 2.2, f"{et_pct:.1f}%", ha="center", va="bottom", fontsize=5.0, color=CRIMSON, rotation=90)
    axes[1].text(6 + 0.5 * w, 2.2, "n/a", ha="center", va="bottom", fontsize=5.0, color=BLUE, rotation=90)
    save(fig, out_path)


def draw_fig4_snr_and_cdf(data: dict, out_path: Path):
    recs = recordings(data["dataset"])
    truth = np.concatenate([recs[r].xy for r in UNSEEN_DAY2])

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.05)

    grid_x = np.linspace(0.0, 4.5, 450)
    with np.load(data["study_dir"] / "primary_trajectories.npz") as traj:
        for mkey, label, col, ls in (
            ("VoI-OSR(lam=0.005)", r"VoI-OSR ($p_w=1, \lambda=0.005$)", TEAL, "-"),
            ("FULL64-interp-OGKF", "FULL64-interp-OGKF", BLUE, "--"),
            ("XY2-CVKF", "XY2-CVKF", GOLD, "-."),
            ("XY2-hold", "XY2-hold", GRAY_DARK, ":"),
        ):
            errs = []
            for p_id in ("N0", "N1", "N2", "N3"):
                rx = np.concatenate([traj[f"uncoded|{p_id}|{mkey}|{r}|rx"] for r in UNSEEN_DAY2])
                errs.append(np.linalg.norm(rx - truth, axis=1))
            ec = np.concatenate(errs)
            cdf = np.array([np.mean(ec <= t) for t in grid_x]) * 100.0
            axes[0].plot(grid_x, cdf, color=col, lw=1.55, ls=ls, label=label)
    axes[0].axvline(0.5, color=CRIMSON, lw=0.85, ls="--")
    axes[0].text(0.56, 12, "0.5 m threshold", fontsize=6.5, color=CRIMSON)
    axes[0].set_xlabel("Continuous Position Error (m)", fontsize=7.6)
    axes[0].set_ylabel("Empirical CDF (%)", fontsize=7.6)
    axes[0].set_title("(a) Unconditional CDF (Unseen S2–S4, N0–N3)", fontsize=8.0, pad=5)
    axes[0].set_xlim(0.0, 4.5)
    axes[0].set_ylim(0, 102)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=6.2, loc="lower right")

    p = data["pareto"]
    snrs = [2, 4, 6, 8, 10, 12, 14, 20]
    ax2 = axes[1].twinx()
    ax2.spines["top"].set_visible(False)
    for mkey, label, col in (
        ("VoI-OSR(lam=0.005)", r"VoI-OSR ($p_w=1, \lambda=0.005$)", TEAL),
        ("FULL64-interp-OGKF", "FULL64-interp-OGKF", BLUE),
        ("XY2-CVKF", "XY2-CVKF", GOLD),
    ):
        pts_acc, pts_air, valid_snr = [], [], []
        for s in snrs:
            k = (f"S{s:02d}", "fec", "unseen", mkey)
            if k in p:
                valid_snr.append(s)
                pts_acc.append(100.0 * float(p[k]["within_0p5m"]))
                pts_air.append(float(p[k]["airtime_us"]))
        axes[1].plot(valid_snr, pts_acc, color=col, lw=1.5, marker="o", ms=3.3, label=label)
        ax2.plot(valid_snr, pts_air, color=col, lw=1.1, ls="--", marker="x", ms=3.5)

    axes[1].set_xlabel("Nominal SNR (dB, Terminated K=7 FEC)", fontsize=7.6)
    axes[1].set_ylabel("Solid: Within 0.5 m (%)", fontsize=7.6)
    ax2.set_ylabel(r"Dashed: Airtime ($\mu\mathrm{s}$)", fontsize=7.6, color=MUTED)
    axes[1].set_title("(b) Accuracy & Airtime vs. Coded SNR", fontsize=8.0, pad=5)
    axes[1].set_xticks(snrs)
    axes[1].set_ylim(18, 49)
    ax2.set_ylim(0, 128)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=True, framealpha=0.95, edgecolor="#d0d7de",
                   fontsize=6.0, loc="center right", bbox_to_anchor=(0.98, 0.43))
    save(fig, out_path)


def draw_fig5_ack_and_energy(data: dict, out_path: Path):
    ack = [r for r in data["ack_stress"] if float(r["erasure_persistence"]) == 0.35]
    ack = sorted(ack, key=lambda r: float(r["p_ack"]))
    packs = [float(r["p_ack"]) for r in ack]
    rmses = [float(r["rmse_m"]) for r in ack]
    desync = [float(r["mirror_desync_rmse_m"]) for r in ack]
    airs = [float(r["airtime_us"]) for r in ack]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.52), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.05)

    ax_r = axes[0].twinx()
    ax_r.spines["top"].set_visible(False)
    l1 = axes[0].plot(packs, rmses, color=TEAL, lw=1.6, marker="o", ms=4, label="Rx RMSE (m)")
    l2 = axes[0].plot(packs, desync, color=ORANGE, lw=1.5, marker="s", ms=3.8, label="Mirror Desync (m)")
    l3 = ax_r.plot(packs, airs, color=BLUE, lw=1.4, ls="--", marker="^", ms=4, label=r"Airtime ($\mu\mathrm{s}$)")
    axes[0].invert_xaxis()
    axes[0].set_xlabel(r"Reverse-Link ACK Success Probability $p_{\mathrm{ack}}$", fontsize=7.5)
    axes[0].set_ylabel("Error / Desync RMSE (m)", fontsize=7.5)
    ax_r.set_ylabel(r"Airtime ($\mu\mathrm{s}$/capture)", fontsize=7.5, color=BLUE)
    axes[0].set_title("(a) Reverse-Link ACK Loss Resilience (N2)", fontsize=8.0, pad=5)
    axes[0].set_ylim(0, 2.15)
    ax_r.set_ylim(4.5, 10.5)
    axes[0].grid(alpha=0.25)
    lines = l1 + l2 + l3
    axes[0].legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=6.2, loc="center left")

    ce = data["compute_energy"]
    keys = [
        ("OFDM-20MSps(Pmcu=15.0mW,t=2.0ms,Ptx=300.0mW)", "802.11 OFDM\n(20 MS/s, 300 mW)"),
        ("BLE-1M-1Mbps(Ptx=30mW,Pmcu=15mW,t=2ms)", "BLE 1M\n(1 Mbps, 30 mW)"),
        ("IEEE-802.15.4-250kbps(Ptx=50mW,Pmcu=15mW,t=2ms)", "802.15.4\n(250 kbps, 50 mW)"),
        ("IEEE-802.15.4-250kbps(Ptx=100mW,Pmcu=15mW,t=2ms)", "802.15.4\n(250 kbps, 100 mW)"),
    ]
    labels = [lbl for _, lbl in keys]
    rf_sav = [float(ce[k]["rf_saved_uj"]) for k, _ in keys]
    comp = [float(ce[k]["compute_energy_uj"]) for k, _ in keys]
    net = [float(ce[k]["net_node_saved_uj"]) for k, _ in keys]
    yb = np.arange(len(keys))
    bar_colors = [TEAL if v > 0 else CRIMSON for v in net]
    axes[1].barh(yb + 0.16, rf_sav, height=0.30, color=BLUE, label="RF TX Energy Saved")
    axes[1].barh(yb - 0.16, net, height=0.30, color=bar_colors, label=r"Net Saved ($E_{\mathrm{RF}} - E_{\mathrm{MCU}}$)")
    axes[1].axvline(comp[0], color=GOLD, lw=1.1, ls="--", label=r"MCU Inference ($30\,\mu\mathrm{J}$)")
    axes[1].axvline(0.0, color=INK, lw=0.7)
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels(labels, fontsize=6.6)
    axes[1].set_xlabel(r"Energy per Capture ($\mu\mathrm{J}$ vs. FULL64)", fontsize=7.5)
    axes[1].set_title(r"(b) Parametric Node Energy Break-Even ($t_{\mathrm{mcu}}=2\;\mathrm{ms}$)", fontsize=8.0, pad=5)
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=6.0, loc="lower right")
    save(fig, out_path)


def draw_fig6_matched_schedulers(data: dict, out_path: Path):
    """E8 figure: Matched-budget conventional VoI Pareto isolation & parametric mixed-occupancy projection."""
    fe = data["frontier_export"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.02), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.04)

    def mpt(method, phy="uncoded"):
        r = fe[(phy, method)]
        return float(r["airtime_us"]), 100.0 * float(r["in_fov_within_0p5m"])

    # Curves on Panel (a): Verified directly against frontier_export.csv / matched_schedulers.csv
    curves = [
        ("Periodic-SVU6", ("Periodic-SVU6(T=10)", "Periodic-SVU6(T=6)", "Periodic-SVU6(T=3)"), GRAY_DARK, ":", "s"),
        (r"ObsGate-PosDiff ($\hat{\gamma}\!\geq\!0.5$)", ("ObsGate-PosDiff(0.5,0.28)", "ObsGate-PosDiff(0.5,0.18)", "ObsGate-PosDiff(0.5,0.10)"), "#e07a5f", "-", "d"),
        (r"VoI-Trace (cov only)", ("VoI-Trace(lam=0.025)", "VoI-Trace(lam=0.015)", "VoI-Trace(lam=0.01)", "VoI-Trace(lam=0.005)"), "#8c564b", "--", "v"),
        (r"VoI-MSE+Trace", ("VoI-MSE+Trace(lam=0.06)", "VoI-MSE+Trace(lam=0.04)", "VoI-MSE+Trace(lam=0.025)", "VoI-MSE+Trace(lam=0.015)"), GOLD, ":", "D"),
        (r"VoI-GaussKL-2D", ("VoI-GaussKL-2D(lam=0.08)", "VoI-GaussKL-2D(lam=0.06)", "VoI-GaussKL-2D(lam=0.05)", "VoI-GaussKL-2D(lam=0.04)"), "#6b4c9a", "-.", "X"),
        (r"VoI-NoOG (filter alt.)", ("VoI-NoOG(pw=0,lam=0.04)", "VoI-NoOG(pw=0,lam=0.02)", "VoI-NoOG(pw=0,lam=0.01)"), CRIMSON, "-.", "^"),
        (r"VoI-1Step ($p_w=0,K=1$)", ("VoI-1Step(pw=0,K=1,lam=0.005)", "VoI-1Step(pw=0,K=1,lam=0.003)", "VoI-1Step(pw=0,K=1,lam=0.002)", "VoI-1Step(pw=0,K=1,lam=0.001)"), SLATE, "--", "P"),
        (r"VoI-Unw ($p_w=0,K=5$)", ("VoI-Unw(pw=0,lam=0.03)", "VoI-Unw(pw=0,lam=0.02)", "VoI-Unw(pw=0,lam=0.015)", "VoI-Unw(pw=0,lam=0.01)", "VoI-Unw(pw=0,lam=0.008)", "VoI-Unw(pw=0,lam=0.005)"), BLUE, "-", "s"),
        (r"VoI-Sub ($p_w=0.5$)", ("VoI-Sub(pw=0.5,lam=0.015)", "VoI-Sub(pw=0.5,lam=0.01)", "VoI-Sub(pw=0.5,lam=0.007)", "VoI-Sub(pw=0.5,lam=0.005)", "VoI-Sub(pw=0.5,lam=0.003)"), "#2a9d8f", "--", "p"),
        (r"VoI-OSR ($p_w=1$)", ("VoI-OSR(pw=1,lam=0.015)", "VoI-OSR(pw=1,lam=0.01)", "VoI-OSR(pw=1,lam=0.007)", "VoI-OSR(pw=1,lam=0.005)", "VoI-OSR(pw=1,lam=0.0035)", "VoI-OSR(pw=1,lam=0.002)"), TEAL, "-", "o"),
    ]
    for lbl, keys, col, ls, mk in curves:
        xs, ys = zip(*[mpt(k) for k in keys])
        axes[0].plot(xs, ys, color=col, ls=ls, marker=mk, ms=3.4, lw=1.25, label=lbl)

    xp, yp = mpt("VoI-OSR(pw=1,lam=0.005)")
    axes[0].plot(xp, yp, marker="*", ms=9.0, color=ORANGE, markeredgecolor=INK, markeredgewidth=0.6, zorder=6,
                 ls="none", label=r"Selected VoI-OSR ($\lambda\!=\!0.005$)")

    axes[0].set_title("(a) Matched-Budget Conventional VoI", fontsize=7.6, pad=5)
    axes[0].set_xlabel(r"Mean Forward Airtime ($\mu\mathrm{s}$/capture, Uncoded)", fontsize=7.4)
    axes[0].set_ylabel(r"In-FOV $\leq 0.5\;\mathrm{m}$ Accuracy (%, higher better)", fontsize=7.4)
    axes[0].set_xlim(2.3, 6.4)
    axes[0].set_ylim(53, 81)
    axes[0].grid(alpha=0.25)
    axes[0].legend(
        frameon=True, framealpha=0.96, edgecolor="#d0d7de", fontsize=4.8,
        loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2,
        columnspacing=0.9, handlelength=1.8, labelspacing=0.28,
    )

    # Panel (b): Unobservable TX leakage & parametric mixed-occupancy airtime (pi_occ = 0.25) across ~4.1 us rules
    comps = [
        ("Periodic-SVU6(T=6)", "Per.\nT=6"),
        ("VoI-Trace(lam=0.01)", "Trace\nVoI"),
        ("VoI-MSE+Trace(lam=0.025)", "MSE+\nTrace"),
        ("VoI-GaussKL-2D(lam=0.05)", "Gauss\nKL-2D"),
        ("VoI-NoOG(pw=0,lam=0.02)", "NoOG\n(alt.)"),
        ("VoI-1Step(pw=0,K=1,lam=0.002)", "1-Step\npw=0"),
        ("VoI-Unw(pw=0,lam=0.01)", "Unw.\npw=0"),
        ("VoI-Sub(pw=0.5,lam=0.007)", "Sub.\npw=0.5"),
        ("VoI-OSR(pw=1,lam=0.005)", "OSR\npw=1"),
    ]
    xb = np.arange(len(comps))
    w = 0.34
    out_tx = [100.0 * float(fe[("uncoded", k)]["out_fov_tx_rate"]) for k, _ in comps]
    pod_tx = [100.0 * float(fe[("uncoded", k)]["vacant_pod_tx_rate"]) for k, _ in comps]
    mix_25 = [float(fe[("uncoded", k)]["mixed_airtime_pi025_us"]) for k, _ in comps]

    ax_mix = axes[1].twinx()
    ax_mix.spines["top"].set_visible(False)
    axes[1].bar(xb - 0.5 * w, out_tx, width=w, color=BLUE, label="Out-of-FOV TX (%)")
    axes[1].bar(xb + 0.5 * w, pod_tx, width=w, color=ORANGE, label="Vacant Pod TX (%)")
    ax_mix.plot(xb, mix_25, color=CRIMSON, linestyle="none", marker="o", ms=4.2, label=r"Projected Airtime ($\pi_{\mathrm{occ}}=0.25$)")

    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([lbl for _, lbl in comps], fontsize=5.3)
    axes[1].set_ylabel("Unobservable TX Duty (%)", fontsize=7.4)
    ax_mix.set_ylabel(r"Projected Mean Airtime ($\mu\mathrm{s}$/cap., $\pi_{\mathrm{occ}}=0.25$)", fontsize=6.6, color=CRIMSON)
    axes[1].set_title(r"(b) Unobservable TX & Projected Airtime (incl. Per. $6.0\;\mu\mathrm{s}$ ref.)", fontsize=6.8, pad=5)
    axes[1].set_ylim(0, 22.5)
    ax_mix.set_ylim(0, 7.2)
    axes[1].grid(axis="y", alpha=0.25)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax_mix.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, frameon=True, framealpha=0.94, edgecolor="#d0d7de", fontsize=5.1, loc="upper right")
    save(fig, out_path)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data" / "open-thermopile-dataset")
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "revision" / "runs")
    parser.add_argument("--audit-dir", type=Path, default=None)
    parser.add_argument("--ogkf-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "figures")
    args = parser.parse_args()

    audit_dir = args.audit_dir or (args.runs / "voi-osr-v6-audit")
    ogkf_dir = args.ogkf_dir or (args.runs / "voi-osr-v7-ogkf")
    data = load_verified_artifacts(args.dataset, args.runs, audit_dir, ogkf_dir)

    args.out.mkdir(parents=True, exist_ok=True)
    draw_frustum_geometry(args.out / "fig_frustum_geometry.pdf")
    draw_voi_architecture(args.out / "fig1_architecture.pdf")
    draw_fig2_pareto(data, args.out / "fig2_pareto_frontier.pdf")
    draw_fig3_fov_transitions(data, args.out / "fig3_fov_transitions.pdf")
    draw_fig4_snr_and_cdf(data, args.out / "fig4_snr_sweep_and_cdf.pdf")
    draw_fig5_ack_and_energy(data, args.out / "fig5_ack_and_energy.pdf")
    draw_fig6_matched_schedulers(data, args.out / "fig6_matched_schedulers.pdf")
    print(f"Generated all 7 figures in {args.out}")


if __name__ == "__main__":
    main()
