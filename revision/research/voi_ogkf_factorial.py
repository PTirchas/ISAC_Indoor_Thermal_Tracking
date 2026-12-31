"""Deterministic 2x3 OG-KF filter-gating factorial & 4-fold LOSO scheduler audit (v7).

Preserves all frozen upstream artifacts (voi-osr-v1, voi-osr-v5, voi-osr-v6-audit)
and writes only to the specified output directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from checks.io_utils import load_json
from jispin.io import csv_file, json_file, new_stage, sha256
from jispin.phy import route_link
from research.faulkner_benchmark import DAY2
from research.faulkner_data import SENSOR_XY, recordings
from research.faulkner_hybrid_transport import PROFILES, flat_channel
from research.voi_audit import _channel_slice
from research.voi_baselines import conv_fec_route, run_cov_voi
from research.voi_hoc import Calibration, decode
from research.voi_study import (
    GAMMA_MIN,
    UNSEEN_DAY2,
    nominal_expected_costs,
    paired_physical_block_contrast,
)
from research.voi_tracker import (
    prepare_voi_bundle,
    simulate_voi_osr,
    workspace_reversion_rate,
)


def _eval_unseen_config(
    rec_info: dict,
    unseen_links: dict,
    nom_costs: dict,
    pod_bundle,
    pod_mu,
    pod_cov,
    pod_gam,
    pod_t,
    pod_starts,
    pod_links: dict,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
    phy_m: str,
    gating_on: bool,
    kind: str,
    lam: float,
    pw: float = 0.0,
    label: str = "",
):
    rx_l, tx_l, air_l, tr_l, fv_l = [], [], [], [], []
    by_rp: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    tx_by_rp: dict[str, list[np.ndarray]] = {}
    bkey = "b_on" if gating_on else "b_off"
    for rname in UNSEEN_DAY2:
        info = rec_info[rname]
        rec = info["rec"]
        bun = info[bkey]
        gam_sched = info["gamma"] if (gating_on or pw > 0.0) else np.ones_like(info["gamma"])
        rp_list, tx_list = [], []
        for prof in PROFILES:
            pid = prof["id"]
            lnk = unseen_links[(phy_m, rname, pid)]
            if kind == "kl2d":
                rx_xy, tx_s, air_s = run_cov_voi(
                    bun, info["starts"], beta_v, sigma_a, beta_r,
                    lnk[6], nom_costs[(phy_m, pid)][6], lam, mode="gauss_kl_2d",
                )
            else:
                res = simulate_voi_osr(
                    info["mu"], info["cov"], gam_sched,
                    rec.time, info["starts"], beta_v, sigma_a, lnk, nom_costs[(phy_m, pid)],
                    beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw,
                    formats=(4, 6), lam=lam, precomputed=bun,
                )
                rx_xy, tx_s, air_s = res.rx_states[:, :2], res.transmitted, res.airtime_us
            rp_list.append((rx_xy, air_s))
            tx_list.append(tx_s)
            rx_l.append(rx_xy)
            tx_l.append(tx_s)
            air_l.append(air_s)
            tr_l.append(rec.xy)
            fv_l.append(rec.in_fov)
        by_rp[rname] = rp_list
        tx_by_rp[rname] = tx_list

    rx_all = np.vstack(rx_l)
    tr_all = np.vstack(tr_l)
    tx_all = np.concatenate(tx_l)
    air_all = np.concatenate(air_l)
    fv_all = np.concatenate(fv_l)
    err = np.linalg.norm(rx_all - tr_all, axis=1)
    d_inf = np.max(np.abs(tr_all - SENSOR_XY), axis=1)
    core_m = d_inf <= 0.81
    rim_m = (d_inf > 0.81) & (d_inf <= 1.443376)

    # Vacant Study Pod (separate installation, 2,413 post-warmup frames)
    ptx, pair = [], []
    pod_gam_sched = pod_gam if (gating_on or pw > 0.0) else np.ones_like(pod_gam)
    for prof in PROFILES:
        pid = prof["id"]
        plnk = pod_links[(phy_m, pid)]
        if kind == "kl2d":
            _, txp, airp = run_cov_voi(
                pod_bundle, pod_starts, beta_v, sigma_a, beta_r,
                plnk[6], nom_costs[(phy_m, pid)][6], lam, mode="gauss_kl_2d",
            )
        else:
            resp = simulate_voi_osr(
                pod_mu, pod_cov, pod_gam_sched,
                pod_t, pod_starts, beta_v, sigma_a, plnk, nom_costs[(phy_m, pid)],
                beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw,
                formats=(4, 6), lam=lam, precomputed=pod_bundle,
            )
            txp, airp = resp.transmitted, resp.airtime_us
        ptx.append(float(txp.mean()))
        pair.append(float(airp.mean()))

    occ_air = float(air_all.mean())
    pod_air = float(np.mean(pair))
    rmse_m = float(np.sqrt(np.mean(err ** 2)))
    row = {
        "phy": phy_m,
        "gating": "ON" if gating_on else "OFF",
        "method": label,
        "lam": lam,
        "pw": pw if kind == "voi" else "",
        "occ_airtime_us": occ_air,
        "tx_rate": float(tx_all.mean()),
        "pod_tx_rate": float(np.mean(ptx)),
        "pod_airtime_us": pod_air,
        "mix25_us": 0.25 * occ_air + 0.75 * pod_air,
        "mix10_us": 0.10 * occ_air + 0.90 * pod_air,
        "rmse_m": rmse_m,
        "median_m": float(np.median(err)),
        "in_fov_rmse_m": float(np.sqrt(np.mean(err[fv_all] ** 2))),
        "core_rmse_m": float(np.sqrt(np.mean(err[core_m] ** 2))),
        "rim_rmse_m": float(np.sqrt(np.mean(err[rim_m] ** 2))),
        "in_fov_within_0p5m": float(np.mean(err[fv_all] <= 0.5)),
        "out_fov_tx_rate": float(tx_all[~fv_all].mean()),
        "lagrangian_005": rmse_m ** 2 + 0.005 * occ_air,
    }
    return row, by_rp, tx_by_rp


def _make_links(radio, p_idx: int, phy_m: str):
    ch1 = _channel_slice(radio, p_idx)
    if phy_m == "fec":
        d4, s4, _ = conv_fec_route(ch1, 4, retry=True)
        d6, s6, _ = conv_fec_route(ch1, 6, retry=True)
        return {4: (d4[:, 0], s4[:, 0] / 20.0), 6: (d6[:, 0], s6[:, 0] / 20.0)}
    r4, r6 = route_link(ch1, 4, retry=True), route_link(ch1, 6, retry=True)
    return {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
            6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("hoc_dir", type=Path)
    parser.add_argument("loso_dir", type=Path)
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    hoc_man = load_json(args.hoc_dir / "manifest.json")
    loso_man = load_json(args.loso_dir / "manifest.json")
    study_man = load_json(args.study_dir / "manifest.json")
    cal = Calibration(
        tau_gamma=float(study_man["calibration"]["tau_gamma"]),
        tau_sigma=float(study_man["calibration"]["tau_sigma"]),
    )
    beta_v = float(study_man["singer"]["beta_v"])
    sigma_a = float(study_man["singer"]["sigma_a"])
    beta_r = float(study_man["beta_r"])
    assert abs(beta_r - workspace_reversion_rate(beta_v, sigma_a)) < 1e-12

    data = recordings(args.dataset)

    # 1) Unseen S2-S4 setup (exact CRN seeds matching voi_audit.py / voi_study.py)
    rec_info, truth_by_rec, fov_by_rec, starts_by_rec = {}, {}, {}, {}
    for ordinal, rname in enumerate(DAY2, 1):
        if rname not in UNSEEN_DAY2:
            continue
        rec = data[rname]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > 0.5) | (np.diff(rec.index) != 1)])
        with np.load(args.hoc_dir / f"{rname}-raw.npz") as raw_arc:
            mu_h, cov_h, gam_h = decode(raw_arc["raw"], cal)
        radio = flat_channel(len(rec.xy), starts, 12000 + ordinal)
        b_on = prepare_voi_bundle(mu_h, cov_h, gam_h, rec.time, starts, beta_v, sigma_a,
                                  beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
        b_off = prepare_voi_bundle(mu_h, cov_h, np.ones_like(gam_h), rec.time, starts, beta_v, sigma_a,
                                   beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
        rec_info[rname] = {"rec": rec, "starts": starts, "mu": mu_h, "cov": cov_h, "gamma": gam_h,
                           "radio": radio, "b_on": b_on, "b_off": b_off}
        truth_by_rec[rname] = rec.xy
        fov_by_rec[rname] = rec.in_fov
        starts_by_rec[rname] = starts

    with np.load(args.hoc_dir / "vacant-pod-raw.npz") as parc:
        mu_p, cov_p, gam_p = decode(parc["raw"], cal)
        t_p = parc["time"]
    pod_starts = np.flatnonzero(np.r_[True, np.diff(t_p) > 0.5])
    pod_on = prepare_voi_bundle(mu_p, cov_p, gam_p, t_p, pod_starts, beta_v, sigma_a,
                                beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
    pod_off = prepare_voi_bundle(mu_p, cov_p, np.ones_like(gam_p), t_p, pod_starts, beta_v, sigma_a,
                                 beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
    pod_radio = flat_channel(len(t_p), pod_starts, 12006)

    nom_costs, unseen_links, pod_links = {}, {}, {}
    for phy_m in ("uncoded", "fec"):
        fec = (phy_m == "fec")
        for p_idx, prof in enumerate(PROFILES):
            pid = prof["id"]
            nom_costs[(phy_m, pid)] = nominal_expected_costs(prof["snr_db"], prof["jitter_db"], prof["erasure"], (4, 6), fec=fec)
            for rname in UNSEEN_DAY2:
                unseen_links[(phy_m, rname, pid)] = _make_links(rec_info[rname]["radio"], p_idx, phy_m)
            pod_links[(phy_m, pid)] = _make_links(pod_radio, p_idx, phy_m)

    fact_rows = []
    # Local filter upper bounds
    for gating_on, bkey, lbl in ((True, "b_on", "Local-OGKF"), (False, "b_off", "Local-NoOGKF")):
        e_l, fv_l, cm_l, rm_l = [], [], [], []
        for rname in UNSEEN_DAY2:
            info = rec_info[rname]
            rec = info["rec"]
            e = np.linalg.norm(info[bkey].s_loc[:, :2] - rec.xy, axis=1)
            d_inf = np.max(np.abs(rec.xy - SENSOR_XY), axis=1)
            e_l.append(e)
            fv_l.append(rec.in_fov)
            cm_l.append(d_inf <= 0.81)
            rm_l.append((d_inf > 0.81) & (d_inf <= 1.443376))
        e_all = np.concatenate(e_l)
        fv_all = np.concatenate(fv_l)
        cm_all = np.concatenate(cm_l)
        rm_all = np.concatenate(rm_l)
        fact_rows.append({
            "phy": "local",
            "gating": "ON" if gating_on else "OFF",
            "method": lbl,
            "lam": "",
            "pw": "",
            "occ_airtime_us": 0.0,
            "tx_rate": 0.0,
            "pod_tx_rate": 0.0,
            "pod_airtime_us": 0.0,
            "mix25_us": 0.0,
            "mix10_us": 0.0,
            "rmse_m": float(np.sqrt(np.mean(e_all ** 2))),
            "median_m": float(np.median(e_all)),
            "in_fov_rmse_m": float(np.sqrt(np.mean(e_all[fv_all] ** 2))),
            "core_rmse_m": float(np.sqrt(np.mean(e_all[cm_all] ** 2))),
            "rim_rmse_m": float(np.sqrt(np.mean(e_all[rm_all] ** 2))),
            "in_fov_within_0p5m": float(np.mean(e_all[fv_all] <= 0.5)),
            "out_fov_tx_rate": 0.0,
            "lagrangian_005": float(np.mean(e_all ** 2)),
        })

    specs_common = [
        (True,  "voi",  0.01,  0.0, "VoI-Unw(lam=0.01)"),
        (True,  "voi",  0.005, 1.0, "VoI-OSR(pw=1,lam=0.005)"),
        (True,  "kl2d", 0.02,  0.0, "VoI-GaussKL-2D(lam=0.02)"),
        (True,  "kl2d", 0.04,  0.0, "VoI-GaussKL-2D(lam=0.04)"),
        (True,  "kl2d", 0.05,  0.0, "VoI-GaussKL-2D(lam=0.05)"),
        (True,  "kl2d", 0.06,  0.0, "VoI-GaussKL-2D(lam=0.06)"),
        (False, "voi",  0.02,  0.0, "VoI-Unw(lam=0.02)"),
        (False, "voi",  0.005, 1.0, "VoI-OSR(pw=1,lam=0.005)"),
        (False, "voi",  0.01,  1.0, "VoI-OSR(pw=1,lam=0.01)"),
        (False, "kl2d", 0.04,  0.0, "VoI-GaussKL-2D(lam=0.04)"),
        (False, "kl2d", 0.05,  0.0, "VoI-GaussKL-2D(lam=0.05)"),
        (False, "kl2d", 0.065, 0.0, "VoI-GaussKL-2D(lam=0.065)"),
        (False, "kl2d", 0.07,  0.0, "VoI-GaussKL-2D(lam=0.07)"),
        (False, "kl2d", 0.075, 0.0, "VoI-GaussKL-2D(lam=0.075)"),
        (False, "kl2d", 0.08,  0.0, "VoI-GaussKL-2D(lam=0.08)"),
        (False, "kl2d", 0.09,  0.0, "VoI-GaussKL-2D(lam=0.09)"),
        (False, "kl2d", 0.10,  0.0, "VoI-GaussKL-2D(lam=0.10)"),
    ]

    stored_rp: dict[tuple[str, str, str], tuple[dict, dict]] = {}
    for phy_m in ("uncoded", "fec"):
        for gating_on, kind, lam, pw, label in specs_common:
            pbun = pod_on if gating_on else pod_off
            row, by_rp, tx_by_rp = _eval_unseen_config(
                rec_info, unseen_links, nom_costs,
                pbun, mu_p, cov_p, gam_p, t_p, pod_starts, pod_links,
                beta_v, sigma_a, beta_r, phy_m, gating_on, kind, lam, pw=pw, label=label,
            )
            fact_rows.append(row)
            stored_rp[(phy_m, "ON" if gating_on else "OFF", label)] = (by_rp, tx_by_rp)

    # Paired 144-physical-block contrasts for key ON vs OFF and ON+KL2D vs ON+VoI-OSR comparisons
    contrast_pairs = [
        ("ON",  "VoI-Unw(lam=0.01)",        "OFF", "VoI-Unw(lam=0.02)",        "occ_matched"),
        ("ON",  "VoI-OSR(pw=1,lam=0.005)",  "OFF", "VoI-OSR(pw=1,lam=0.005)",  "same_lam"),
        ("ON",  "VoI-OSR(pw=1,lam=0.005)",  "OFF", "VoI-OSR(pw=1,lam=0.01)",   "mix25_matched"),
        ("ON",  "VoI-GaussKL-2D(lam=0.05)", "OFF", "VoI-GaussKL-2D(lam=0.07)", "occ_matched"),
        ("ON",  "VoI-GaussKL-2D(lam=0.05)", "OFF", "VoI-GaussKL-2D(lam=0.09)", "mix25_matched"),
        ("ON",  "VoI-GaussKL-2D(lam=0.04)", "OFF", "VoI-GaussKL-2D(lam=0.08)", "mix25_matched"),
        ("ON",  "VoI-GaussKL-2D(lam=0.05)", "ON",  "VoI-OSR(pw=1,lam=0.005)",  "occ_matched"),
        ("ON",  "VoI-GaussKL-2D(lam=0.02)", "ON",  "VoI-OSR(pw=1,lam=0.005)",  "mix10_matched"),
        ("ON",  "VoI-GaussKL-2D(lam=0.04)", "ON",  "VoI-OSR(pw=1,lam=0.005)",  "mix25_check"),
    ]
    contrast_rows = []
    for phy_m in ("uncoded", "fec"):
        for g_a, m_a, g_b, m_b, match_tag in contrast_pairs:
            rp_a, tx_a = stored_rp[(phy_m, g_a, m_a)]
            rp_b, tx_b = stored_rp[(phy_m, g_b, m_b)]
            ct = paired_physical_block_contrast(
                rp_a, rp_b, UNSEEN_DAY2, truth_by_rec, fov_by_rec, starts_by_rec,
                tx_by_rec_prof_a=tx_a, tx_by_rec_prof_b=tx_b,
            )
            contrast_rows.append({
                "phy": phy_m,
                "match_tag": match_tag,
                "method_a": f"{g_a}+{m_a}",
                "method_b": f"{g_b}+{m_b}",
                **ct,
            })

    # 2) 4-Fold LOSO Matched-Scheduler Evaluation (all 4 subjects, 19,120 frames x N0-N3 uncoded)
    loso_rows = []
    loso_truth, loso_fov, loso_starts = {}, {}, {}
    loso_rp: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = {}
    loso_tx_rp: dict[str, dict[str, list[np.ndarray]]] = {}
    loso_specs = [
        (True,  "voi",  0.01,  0.0, "VoI-Unw(lam=0.01)"),
        (True,  "voi",  0.005, 1.0, "VoI-OSR(pw=1,lam=0.005)"),
        (True,  "kl2d", 0.05,  0.0, "VoI-GaussKL-2D(lam=0.05)"),
        (True,  "kl2d", 0.04,  0.0, "VoI-GaussKL-2D(lam=0.04)"),
        (False, "voi",  0.02,  0.0, "VoI-Unw(lam=0.02)"),
        (False, "voi",  0.01,  1.0, "VoI-OSR(pw=1,lam=0.01)"),
        (False, "kl2d", 0.07,  0.0, "VoI-GaussKL-2D(lam=0.07)"),
        (False, "kl2d", 0.09,  0.0, "VoI-GaussKL-2D(lam=0.09)"),
    ]
    for g_on, _, _, _, lbl in loso_specs:
        key = f"{'ON' if g_on else 'OFF'}+{lbl}"
        loso_rp[key] = {}
        loso_tx_rp[key] = {}

    pool_local = {"ON": ([], []), "OFF": ([], [])}
    pool_sched = {f"{'ON' if g_on else 'OFF'}+{lbl}": ([], [], [], [], []) for g_on, _, _, _, lbl in loso_specs}

    for ordinal, rname in enumerate(DAY2, 1):
        rec = data[rname]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > 0.5) | (np.diff(rec.index) != 1)])
        loso_truth[rname] = rec.xy
        loso_fov[rname] = rec.in_fov
        loso_starts[rname] = starts

        l_cal_d = load_json(args.loso_dir / f"{rname}-calibration.json")
        l_sin_d = load_json(args.loso_dir / f"{rname}-singer.json")
        l_cal = Calibration(tau_gamma=float(l_cal_d["tau_gamma"]), tau_sigma=float(l_cal_d["tau_sigma"]))
        l_bv = float(l_sin_d["beta_v"])
        l_sa = float(l_sin_d["sigma_a"])
        l_br = workspace_reversion_rate(l_bv, l_sa)

        with np.load(args.loso_dir / f"{rname}-raw.npz") as raw_arc:
            mu_l, cov_l, gam_l = decode(raw_arc["raw"], l_cal)

        b_on = prepare_voi_bundle(mu_l, cov_l, gam_l, rec.time, starts, l_bv, l_sa,
                                  beta_r=l_br, gamma_min=GAMMA_MIN, formats=(4, 6))
        b_off = prepare_voi_bundle(mu_l, cov_l, np.ones_like(gam_l), rec.time, starts, l_bv, l_sa,
                                   beta_r=l_br, gamma_min=GAMMA_MIN, formats=(4, 6))

        for g_tag, bun in (("ON", b_on), ("OFF", b_off)):
            el = np.linalg.norm(bun.s_loc[:, :2] - rec.xy, axis=1)
            pool_local[g_tag][0].append(el)
            pool_local[g_tag][1].append(rec.in_fov)
            loso_rows.append({
                "fold": rname, "gating": g_tag, "method": f"Local-{'OGKF' if g_tag == 'ON' else 'NoOGKF'}",
                "rows": int(len(el)), "rmse_m": float(np.sqrt(np.mean(el ** 2))),
                "median_m": float(np.median(el)),
                "in_fov_rmse_m": float(np.sqrt(np.mean(el[rec.in_fov] ** 2))),
                "in_fov_within_0p5m": float(np.mean(el[rec.in_fov] <= 0.5)),
                "out_fov_tx_rate": 0.0, "tx_rate": 0.0, "airtime_us": 0.0,
            })

        radio = flat_channel(len(rec.xy), starts, 22000 + ordinal)
        links = {prof["id"]: _make_links(radio, p_idx, "uncoded") for p_idx, prof in enumerate(PROFILES)}

        for g_on, kind, lam, pw, lbl in loso_specs:
            g_tag = "ON" if g_on else "OFF"
            skey = f"{g_tag}+{lbl}"
            bun = b_on if g_on else b_off
            gam_sched = gam_l if (g_on or pw > 0.0) else np.ones_like(gam_l)
            rx_l, tx_l, air_l, tr_l, fv_l = [], [], [], [], []
            rp_list, tx_list = [], []
            for prof in PROFILES:
                pid = prof["id"]
                lnk = links[pid]
                if kind == "kl2d":
                    rx_xy, tx_s, air_s = run_cov_voi(
                        bun, starts, l_bv, l_sa, l_br,
                        lnk[6], nom_costs[("uncoded", pid)][6], lam, mode="gauss_kl_2d",
                    )
                else:
                    res = simulate_voi_osr(
                        mu_l, cov_l, gam_sched, rec.time, starts, l_bv, l_sa,
                        lnk, nom_costs[("uncoded", pid)],
                        beta_r=l_br, gamma_min=GAMMA_MIN, voi_gamma_power=pw,
                        formats=(4, 6), lam=lam, precomputed=bun,
                    )
                    rx_xy, tx_s, air_s = res.rx_states[:, :2], res.transmitted, res.airtime_us
                rp_list.append((rx_xy, air_s))
                tx_list.append(tx_s)
                rx_l.append(rx_xy); tx_l.append(tx_s); air_l.append(air_s)
                tr_l.append(rec.xy); fv_l.append(rec.in_fov)
            loso_rp[skey][rname] = rp_list
            loso_tx_rp[skey][rname] = tx_list
            err_f = np.linalg.norm(np.vstack(rx_l) - np.vstack(tr_l), axis=1)
            tx_f = np.concatenate(tx_l); air_f = np.concatenate(air_l); fv_f = np.concatenate(fv_l)
            loso_rows.append({
                "fold": rname, "gating": g_tag, "method": lbl,
                "rows": int(len(err_f)), "rmse_m": float(np.sqrt(np.mean(err_f ** 2))),
                "median_m": float(np.median(err_f)),
                "in_fov_rmse_m": float(np.sqrt(np.mean(err_f[fv_f] ** 2))),
                "in_fov_within_0p5m": float(np.mean(err_f[fv_f] <= 0.5)),
                "out_fov_tx_rate": float(tx_f[~fv_f].mean()),
                "tx_rate": float(tx_f.mean()), "airtime_us": float(air_f.mean()),
            })
            pool_sched[skey][0].append(err_f)
            pool_sched[skey][1].append(tx_f)
            pool_sched[skey][2].append(air_f)
            pool_sched[skey][3].append(fv_f)
            pool_sched[skey][4].append(len(err_f))

    # Pooled 4-fold LOSO rows
    for g_tag in ("ON", "OFF"):
        el_p = np.concatenate(pool_local[g_tag][0])
        fv_p = np.concatenate(pool_local[g_tag][1])
        loso_rows.append({
            "fold": "POOLED-4FOLD", "gating": g_tag, "method": f"Local-{'OGKF' if g_tag == 'ON' else 'NoOGKF'}",
            "rows": int(len(el_p)), "rmse_m": float(np.sqrt(np.mean(el_p ** 2))),
            "median_m": float(np.median(el_p)),
            "in_fov_rmse_m": float(np.sqrt(np.mean(el_p[fv_p] ** 2))),
            "in_fov_within_0p5m": float(np.mean(el_p[fv_p] <= 0.5)),
            "out_fov_tx_rate": 0.0, "tx_rate": 0.0, "airtime_us": 0.0,
        })
    for g_on, _, _, _, lbl in loso_specs:
        g_tag = "ON" if g_on else "OFF"
        skey = f"{g_tag}+{lbl}"
        e_p = np.concatenate(pool_sched[skey][0])
        tx_p = np.concatenate(pool_sched[skey][1])
        air_p = np.concatenate(pool_sched[skey][2])
        fv_p = np.concatenate(pool_sched[skey][3])
        loso_rows.append({
            "fold": "POOLED-4FOLD", "gating": g_tag, "method": lbl,
            "rows": int(len(e_p)), "rmse_m": float(np.sqrt(np.mean(e_p ** 2))),
            "median_m": float(np.median(e_p)),
            "in_fov_rmse_m": float(np.sqrt(np.mean(e_p[fv_p] ** 2))),
            "in_fov_within_0p5m": float(np.mean(e_p[fv_p] <= 0.5)),
            "out_fov_tx_rate": float(tx_p[~fv_p].mean()),
            "tx_rate": float(tx_p.mean()), "airtime_us": float(air_p.mean()),
        })

    loso_contrast_pairs = [
        ("ON+VoI-Unw(lam=0.01)",        "OFF+VoI-Unw(lam=0.02)",        "occ_matched"),
        ("ON+VoI-OSR(pw=1,lam=0.005)",  "OFF+VoI-OSR(pw=1,lam=0.01)",   "budget_check"),
        ("ON+VoI-GaussKL-2D(lam=0.05)", "OFF+VoI-GaussKL-2D(lam=0.07)", "occ_matched"),
        ("ON+VoI-GaussKL-2D(lam=0.05)", "OFF+VoI-GaussKL-2D(lam=0.09)", "tight_budget"),
        ("ON+VoI-GaussKL-2D(lam=0.05)", "ON+VoI-OSR(pw=1,lam=0.005)",   "occ_matched"),
        ("ON+VoI-OSR(pw=1,lam=0.005)",  "ON+VoI-Unw(lam=0.01)",         "occ_matched"),
    ]
    loso_contrast_rows = []
    for ka, kb, tag in loso_contrast_pairs:
        ct = paired_physical_block_contrast(
            loso_rp[ka], loso_rp[kb], DAY2, loso_truth, loso_fov, loso_starts,
            tx_by_rec_prof_a=loso_tx_rp[ka], tx_by_rec_prof_b=loso_tx_rp[kb],
        )
        loso_contrast_rows.append({"match_tag": tag, "method_a": ka, "method_b": kb, **ct})

    with new_stage(args.output) as stage:
        csv_file(stage / "ogkf_factorial_unseen.csv", fact_rows)
        csv_file(stage / "ogkf_factorial_contrasts.csv", contrast_rows)
        csv_file(stage / "loso_schedulers.csv", loso_rows)
        csv_file(stage / "loso_contrasts.csv", loso_contrast_rows)
        out_files = {
            name: sha256(stage / name)
            for name in (
                "ogkf_factorial_unseen.csv",
                "ogkf_factorial_contrasts.csv",
                "loso_schedulers.csv",
                "loso_contrasts.csv",
            )
        }
        json_file(stage / "manifest.json", {
            "version": "voi-osr-v7-ogkf",
            "script_sha256": sha256(Path(__file__)),
            "inputs": {
                "hoc_manifest": sha256(args.hoc_dir / "manifest.json"),
                "loso_manifest": sha256(args.loso_dir / "manifest.json"),
                "study_manifest": sha256(args.study_dir / "manifest.json"),
            },
            "outputs": out_files,
        })
    print(f"Wrote verified OG-KF factorial & LOSO audit to {args.output}", flush=True)


if __name__ == "__main__":
    main()
