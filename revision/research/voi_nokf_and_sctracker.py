"""Additive control experiment (v9): No-Kalman-Filter ZOH baselines and true multiplicative SCTracker gate.

Preserves all frozen upstream artifacts (v1, v5, v6-audit, v7-ogkf, v8-gates-loso,
v8-multiseed) and writes only to the specified output directory.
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
from research.faulkner_hybrid_transport import PROFILES, coordinate_bytes, coordinates, flat_channel
from research.voi_audit import _channel_slice
from research.voi_baselines import run_cov_voi
from research.voi_hoc import Calibration, decode
from research.voi_study import (
    GAMMA_MIN,
    UNSEEN_DAY2,
    nominal_expected_costs,
    paired_physical_block_contrast,
)
from research.voi_tracker import (
    VoIBundle,
    fast_predict,
    og_kf_update,
    pack_svu6,
    pack_uxy4,
    precompute_singer_sequence,
    serialize,
    simulate_voi_osr,
    stationary_covariance,
    unpack_svu6,
    unpack_uxy4,
    workspace_reversion_rate,
)

RIM_HALF_WIDTH = 1.443376
CORE_HALF_WIDTH = 0.81
TARGET_AIRTIME_US = 4.05


def _make_links(radio, p_idx: int):
    ch1 = _channel_slice(radio, p_idx)
    r2 = route_link(ch1, 2, retry=True)
    r4 = route_link(ch1, 4, retry=True)
    r6 = route_link(ch1, 6, retry=True)
    return {
        2: (r2.delivered[:, 0], r2.tx_samples[:, 0] / 20.0),
        4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
        6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0),
    }


def _run_sctracker_mult_kf(
    mu: np.ndarray,
    cov: np.ndarray,
    gamma: np.ndarray,
    time: np.ndarray,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
    eps_floor: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """True multiplicative SCTracker rule (Mao et al., 2024): R_c = max(1 - g^2, eps) * Sigma_hat."""
    n = len(mu)
    F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r)
    states = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([SENSOR_XY[0], SENSOR_XY[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=1.8)
    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
        else:
            s_pred, P_pred = fast_predict(states[k - 1], Ps[k - 1], F_all[k], Q_all[k], r0=SENSOR_XY)
        g = float(np.clip(gamma[k], 0.0, 1.0))
        R_eff = max(1.0 - g * g, eps_floor) * cov[k]
        states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], R_eff, 1.0)
    return states, Ps, F_all, Q_all


def _run_ogkf_local(
    mu: np.ndarray,
    cov: np.ndarray,
    gamma: np.ndarray,
    time: np.ndarray,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(mu)
    F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r)
    states = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([SENSOR_XY[0], SENSOR_XY[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=1.8)
    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
        else:
            s_pred, P_pred = fast_predict(states[k - 1], Ps[k - 1], F_all[k], Q_all[k], r0=SENSOR_XY)
        g = float(np.clip(gamma[k], 0.0, 1.0))
        states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], cov[k], g, gamma_min=GAMMA_MIN)
    return states, Ps, F_all, Q_all


def _build_bundle(mu, cov, gamma, time, starts, beta_v, sigma_a, beta_r, kind: str) -> VoIBundle:
    if kind == "OG-KF":
        s_loc, P_loc, F_all, Q_all = _run_ogkf_local(mu, cov, gamma, time, starts, beta_v, sigma_a, beta_r)
    elif kind == "SCTracker-Mult":
        s_loc, P_loc, F_all, Q_all = _run_sctracker_mult_kf(mu, cov, gamma, time, starts, beta_v, sigma_a, beta_r)
    else:
        raise ValueError(f"Unknown bundle kind: {kind}")
    p4 = pack_uxy4(mu, cov, gamma)
    _, w4 = serialize(p4, time, node=1, mode=4)
    wire4 = unpack_uxy4(w4)
    p6 = pack_svu6(s_loc, P_loc, gamma)
    _, w6 = serialize(p6, time, node=1, mode=6)
    wire6 = unpack_svu6(w6)
    return VoIBundle(s_loc, P_loc, wire4, wire6, F_all, Q_all)


def _sim_zoh_xy2(
    mu: np.ndarray,
    gamma: np.ndarray,
    xy_q: np.ndarray,
    starts: np.ndarray,
    delivered: np.ndarray,
    tx_us: np.ndarray,
    gamma_th: float,
    tau_m: float,
    always_tx: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """No-Kalman-filter wireless XY2 Zero-Order Hold with ACK-synced mirror (eta=1)."""
    n = len(mu)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    rx = np.empty((n, 2), dtype=np.float64)
    tx = np.zeros(n, dtype=bool)
    air = np.zeros(n, dtype=np.float64)
    rx_cur = SENSOR_XY.copy()
    mir_cur = SENSOR_XY.copy()
    for k in range(n):
        if k == 0 or start_mask[k]:
            rx_cur = SENSOR_XY.copy()
            mir_cur = SENSOR_XY.copy()
        if always_tx:
            send = True
        else:
            dx = mu[k, 0] - mir_cur[0]
            dy = mu[k, 1] - mir_cur[1]
            send = (gamma[k] >= gamma_th) and (dx * dx + dy * dy > tau_m * tau_m)
        if send:
            tx[k] = True
            air[k] = tx_us[k]
            if delivered[k]:
                rx_cur = xy_q[k].copy()
                mir_cur = xy_q[k].copy()
        rx[k] = rx_cur
    return rx, tx, air


def _eval_zoh(rec_info: dict, pod_info: dict, gamma_th: float, tau_m: float, always_tx: bool = False):
    by_rp, tx_by_rp = {}, {}
    errs, txs, airs, fvs, cms, rms = [], [], [], [], [], []
    for rname in UNSEEN_DAY2:
        info = rec_info[rname]
        xy_q = info["xy_q"]
        rp_list, tx_list = [], []
        for prof in PROFILES:
            pid = prof["id"]
            deliv, tx_us = info["links"][pid][2]
            rx_xy, tx_s, air_s = _sim_zoh_xy2(
                info["mu"], info["gamma"], xy_q, info["starts"], deliv, tx_us,
                gamma_th=gamma_th, tau_m=tau_m, always_tx=always_tx,
            )
            rp_list.append((rx_xy, air_s))
            tx_list.append(tx_s)
            d_inf = np.max(np.abs(info["rec"].xy - SENSOR_XY), axis=1)
            errs.append(np.linalg.norm(rx_xy - info["rec"].xy, axis=1))
            txs.append(tx_s)
            airs.append(air_s)
            fvs.append(info["rec"].in_fov)
            cms.append(d_inf <= CORE_HALF_WIDTH)
            rms.append((d_inf > CORE_HALF_WIDTH) & (d_inf <= RIM_HALF_WIDTH))
        by_rp[rname] = rp_list
        tx_by_rp[rname] = tx_list

    ptx, pair = [], []
    for prof in PROFILES:
        pid = prof["id"]
        deliv_p, tx_us_p = pod_info["links"][pid][2]
        _, txp, airp = _sim_zoh_xy2(
            pod_info["mu"], pod_info["gamma"], pod_info["xy_q"], pod_info["starts"], deliv_p, tx_us_p,
            gamma_th=gamma_th, tau_m=tau_m, always_tx=always_tx,
        )
        ptx.append(float(txp.mean()))
        pair.append(float(airp.mean()))

    e_all = np.concatenate(errs)
    tx_all = np.concatenate(txs)
    air_all = np.concatenate(airs)
    fv_all = np.concatenate(fvs)
    cm_all = np.concatenate(cms)
    rm_all = np.concatenate(rms)
    occ_air = float(air_all.mean())
    pod_air = float(np.mean(pair))
    metrics = {
        "param_name": "always" if always_tx else "tau_m",
        "param_val": 0.0 if always_tx else float(tau_m),
        "airtime_us": occ_air,
        "tx_rate": float(tx_all.mean()),
        "pod_tx_rate": float(np.mean(ptx)),
        "pod_airtime_us": pod_air,
        "proj_mix25_us": 0.25 * occ_air + 0.75 * pod_air,
        "proj_mix10_us": 0.10 * occ_air + 0.90 * pod_air,
        "rmse_m": float(np.sqrt(np.mean(e_all ** 2))),
        "in_fov_rmse_m": float(np.sqrt(np.mean(e_all[fv_all] ** 2))),
        "core_rmse_m": float(np.sqrt(np.mean(e_all[cm_all] ** 2))),
        "rim_rmse_m": float(np.sqrt(np.mean(e_all[rm_all] ** 2))),
        "in_fov_within_0p5m": float(np.mean(e_all[fv_all] <= 0.5)),
        "out_fov_tx_rate": float(tx_all[~fv_all].mean()),
    }
    return metrics, by_rp, tx_by_rp


def _eval_filter_sched(
    rec_info: dict, pod_info: dict, nom_costs: dict,
    beta_v: float, sigma_a: float, beta_r: float,
    gate: str, kind: str, lam: float, pw: float,
):
    by_rp, tx_by_rp = {}, {}
    errs, txs, airs, fvs, cms, rms = [], [], [], [], [], []
    for rname in UNSEEN_DAY2:
        info = rec_info[rname]
        bun = info["bundles"][gate]
        rp_list, tx_list = [], []
        for prof in PROFILES:
            pid = prof["id"]
            lnk = {4: info["links"][pid][4], 6: info["links"][pid][6]}
            if kind == "kl2d":
                rx_xy, tx_s, air_s = run_cov_voi(
                    bun, info["starts"], beta_v, sigma_a, beta_r,
                    lnk[6], nom_costs[pid][6], lam, mode="gauss_kl_2d",
                )
            else:
                res = simulate_voi_osr(
                    info["mu"], info["cov"], info["gamma"], info["rec"].time, info["starts"],
                    beta_v, sigma_a, lnk, nom_costs[pid],
                    beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw,
                    formats=(4, 6), lam=lam, precomputed=bun,
                )
                rx_xy, tx_s, air_s = res.rx_states[:, :2], res.transmitted, res.airtime_us
            rp_list.append((rx_xy, air_s))
            tx_list.append(tx_s)
            d_inf = np.max(np.abs(info["rec"].xy - SENSOR_XY), axis=1)
            errs.append(np.linalg.norm(rx_xy - info["rec"].xy, axis=1))
            txs.append(tx_s)
            airs.append(air_s)
            fvs.append(info["rec"].in_fov)
            cms.append(d_inf <= CORE_HALF_WIDTH)
            rms.append((d_inf > CORE_HALF_WIDTH) & (d_inf <= RIM_HALF_WIDTH))
        by_rp[rname] = rp_list
        tx_by_rp[rname] = tx_list

    pbun = pod_info["bundles"][gate]
    ptx, pair = [], []
    for prof in PROFILES:
        pid = prof["id"]
        plnk = {4: pod_info["links"][pid][4], 6: pod_info["links"][pid][6]}
        if kind == "kl2d":
            _, txp, airp = run_cov_voi(
                pbun, pod_info["starts"], beta_v, sigma_a, beta_r,
                plnk[6], nom_costs[pid][6], lam, mode="gauss_kl_2d",
            )
        else:
            resp = simulate_voi_osr(
                pod_info["mu"], pod_info["cov"], pod_info["gamma"], pod_info["time"], pod_info["starts"],
                beta_v, sigma_a, plnk, nom_costs[pid],
                beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw,
                formats=(4, 6), lam=lam, precomputed=pbun,
            )
            txp, airp = resp.transmitted, resp.airtime_us
        ptx.append(float(txp.mean()))
        pair.append(float(airp.mean()))

    e_all = np.concatenate(errs)
    tx_all = np.concatenate(txs)
    air_all = np.concatenate(airs)
    fv_all = np.concatenate(fvs)
    cm_all = np.concatenate(cms)
    rm_all = np.concatenate(rms)
    occ_air = float(air_all.mean())
    pod_air = float(np.mean(pair))
    metrics = {
        "param_name": "lam",
        "param_val": float(lam),
        "airtime_us": occ_air,
        "tx_rate": float(tx_all.mean()),
        "pod_tx_rate": float(np.mean(ptx)),
        "pod_airtime_us": pod_air,
        "proj_mix25_us": 0.25 * occ_air + 0.75 * pod_air,
        "proj_mix10_us": 0.10 * occ_air + 0.90 * pod_air,
        "rmse_m": float(np.sqrt(np.mean(e_all ** 2))),
        "in_fov_rmse_m": float(np.sqrt(np.mean(e_all[fv_all] ** 2))),
        "core_rmse_m": float(np.sqrt(np.mean(e_all[cm_all] ** 2))),
        "rim_rmse_m": float(np.sqrt(np.mean(e_all[rm_all] ** 2))),
        "in_fov_within_0p5m": float(np.mean(e_all[fv_all] <= 0.5)),
        "out_fov_tx_rate": float(tx_all[~fv_all].mean()),
    }
    return metrics, by_rp, tx_by_rp


def _bisect_monotone_dec(eval_fn, target: float, lo: float, hi: float, tol: float = 0.04, max_it: int = 14):
    best = None
    for _ in range(max_it):
        mid = 0.5 * (lo + hi)
        m, rp, tx = eval_fn(mid)
        err = abs(m["airtime_us"] - target)
        if best is None or err < best[0]:
            best = (err, m, rp, tx)
        if err <= tol:
            break
        if m["airtime_us"] > target:
            lo = mid
        else:
            hi = mid
    return best[1], best[2], best[3]


def _local_stats(rec_info: dict, get_xy_fn) -> dict:
    el, fvl, cml, rml = [], [], [], []
    for rname in UNSEEN_DAY2:
        info = rec_info[rname]
        xy = get_xy_fn(info)
        e = np.linalg.norm(xy - info["rec"].xy, axis=1)
        d_inf = np.max(np.abs(info["rec"].xy - SENSOR_XY), axis=1)
        el.append(e)
        fvl.append(info["rec"].in_fov)
        cml.append(d_inf <= CORE_HALF_WIDTH)
        rml.append((d_inf > CORE_HALF_WIDTH) & (d_inf <= RIM_HALF_WIDTH))
    ea, fa, ca, ra = np.concatenate(el), np.concatenate(fvl), np.concatenate(cml), np.concatenate(rml)
    return {
        "param_name": "",
        "param_val": 0.0,
        "airtime_us": 0.0,
        "tx_rate": 0.0,
        "pod_tx_rate": 0.0,
        "pod_airtime_us": 0.0,
        "proj_mix25_us": 0.0,
        "proj_mix10_us": 0.0,
        "rmse_m": float(np.sqrt(np.mean(ea ** 2))),
        "in_fov_rmse_m": float(np.sqrt(np.mean(ea[fa] ** 2))),
        "core_rmse_m": float(np.sqrt(np.mean(ea[ca] ** 2))),
        "rim_rmse_m": float(np.sqrt(np.mean(ea[ra] ** 2))),
        "in_fov_within_0p5m": float(np.mean(ea[fa] <= 0.5)),
        "out_fov_tx_rate": 0.0,
    }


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

    nom_costs = {
        prof["id"]: nominal_expected_costs(prof["snr_db"], prof["jitter_db"], prof["erasure"], (4, 6), fec=False)
        for prof in PROFILES
    }
    data = recordings(args.dataset)

    rec_info, truth_by_rec, fov_by_rec, starts_by_rec = {}, {}, {}, {}
    for ordinal, rname in enumerate(DAY2, 1):
        if rname not in UNSEEN_DAY2:
            continue
        rec = data[rname]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > 0.5) | (np.diff(rec.index) != 1)])
        with np.load(args.hoc_dir / f"{rname}-raw.npz") as raw_arc:
            mu_h, cov_h, gam_h = decode(raw_arc["raw"], cal)
        xy_q = coordinates(coordinate_bytes(mu_h, 2))
        radio = flat_channel(len(rec.xy), starts, 12000 + ordinal)
        links = {prof["id"]: _make_links(radio, p_idx) for p_idx, prof in enumerate(PROFILES)}
        bundles = {
            g: _build_bundle(mu_h, cov_h, gam_h, rec.time, starts, beta_v, sigma_a, beta_r, g)
            for g in ("OG-KF", "SCTracker-Mult")
        }
        rec_info[rname] = {
            "rec": rec, "starts": starts, "mu": mu_h, "cov": cov_h, "gamma": gam_h,
            "xy_q": xy_q, "links": links, "bundles": bundles,
        }
        truth_by_rec[rname] = rec.xy
        fov_by_rec[rname] = rec.in_fov
        starts_by_rec[rname] = starts

    with np.load(args.hoc_dir / "vacant-pod-raw.npz") as parc:
        mu_p, cov_p, gam_p = decode(parc["raw"], cal)
        t_p = parc["time"]
    pod_starts = np.flatnonzero(np.r_[True, np.diff(t_p) > 0.5])
    pod_xy_q = coordinates(coordinate_bytes(mu_p, 2))
    pod_radio = flat_channel(len(t_p), pod_starts, 12006)
    pod_info = {
        "time": t_p, "starts": pod_starts, "mu": mu_p, "cov": cov_p, "gamma": gam_p,
        "xy_q": pod_xy_q,
        "links": {prof["id"]: _make_links(pod_radio, p_idx) for p_idx, prof in enumerate(PROFILES)},
        "bundles": {
            g: _build_bundle(mu_p, cov_p, gam_p, t_p, pod_starts, beta_v, sigma_a, beta_r, g)
            for g in ("OG-KF", "SCTracker-Mult")
        },
    }

    rows = []
    store = {}

    # 1. Local (no wireless link) reference points
    for gate, sched, fn in (
        ("Raw-HOC",        "Local", lambda inf: inf["mu"]),
        ("SCTracker-Mult", "Local", lambda inf: inf["bundles"]["SCTracker-Mult"].s_loc[:, :2]),
        ("OG-KF",          "Local", lambda inf: inf["bundles"]["OG-KF"].s_loc[:, :2]),
    ):
        m = _local_stats(rec_info, fn)
        rows.append({"gate": gate, "scheduler": sched, **m})
        print(f"  {gate:16s} {sched:18s}: rmse={m['rmse_m']:.3f} inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}%", flush=True)

    # 2. No-Kalman-Filter wireless XY2 ZOH baselines
    m_all, rp_all, tx_all = _eval_zoh(rec_info, pod_info, gamma_th=0.0, tau_m=0.0, always_tx=True)
    rows.append({"gate": "Raw-HOC+ZOH", "scheduler": "All-TX-XY2", **m_all})
    store[("Raw-HOC+ZOH", "All-TX-XY2")] = (rp_all, tx_all)
    print(f"  {'Raw-HOC+ZOH':16s} {'All-TX-XY2':18s}: occ={m_all['airtime_us']:.2f} podTX={m_all['pod_tx_rate']*100:.2f}% "
          f"rmse={m_all['rmse_m']:.3f} inR={m_all['in_fov_rmse_m']:.3f} hit={m_all['in_fov_within_0p5m']*100:.2f}% "
          f"outTX={m_all['out_fov_tx_rate']*100:.2f}%", flush=True)

    for sched, g_th, lo, hi in (
        ("PosDiff-XY2",       0.0, 0.25, 2.50),
        ("ObsGate(0.3)-XY2",  0.3, 0.05, 1.00),
        ("ObsGate(0.5)-XY2",  0.5, 0.05, 1.00),
    ):
        m, rp, tx = _bisect_monotone_dec(
            lambda tval, _g=g_th: _eval_zoh(rec_info, pod_info, gamma_th=_g, tau_m=tval),
            TARGET_AIRTIME_US, lo, hi, tol=0.04, max_it=16,
        )
        rows.append({"gate": "Raw-HOC+ZOH", "scheduler": sched, **m})
        store[("Raw-HOC+ZOH", sched)] = (rp, tx)
        print(f"  {'Raw-HOC+ZOH':16s} {sched:18s}: tau={m['param_val']:.3f} occ={m['airtime_us']:.2f} "
              f"podTX={m['pod_tx_rate']*100:.2f}% m25={m['proj_mix25_us']:.2f} rmse={m['rmse_m']:.3f} "
              f"inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}% outTX={m['out_fov_tx_rate']*100:.2f}%", flush=True)

    # 3. True multiplicative SCTracker-Mult at matched ~4.05 us occupied airtime
    for sched, kind, pw, lo, hi in (
        ("VoI-OSR",        "voi",  1.0, 0.002, 0.020),
        ("VoI-GaussKL-2D", "kl2d", 0.0, 0.015, 0.140),
    ):
        m, rp, tx = _bisect_monotone_dec(
            lambda lval, _k=kind, _p=pw: _eval_filter_sched(
                rec_info, pod_info, nom_costs, beta_v, sigma_a, beta_r, "SCTracker-Mult", _k, lval, _p
            ),
            TARGET_AIRTIME_US, lo, hi, tol=0.04, max_it=16,
        )
        rows.append({"gate": "SCTracker-Mult", "scheduler": sched, **m})
        store[("SCTracker-Mult", sched)] = (rp, tx)
        print(f"  {'SCTracker-Mult':16s} {sched:18s}: lam={m['param_val']:.5f} occ={m['airtime_us']:.2f} "
              f"podTX={m['pod_tx_rate']*100:.2f}% m25={m['proj_mix25_us']:.2f} rmse={m['rmse_m']:.3f} "
              f"inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}% outTX={m['out_fov_tx_rate']*100:.2f}%", flush=True)

    # 4. Reference OG-KF anchors on identical CRN links
    for sched, kind, pw, lam_fix in (
        ("VoI-OSR",        "voi",  1.0, 0.005),
        ("VoI-GaussKL-2D", "kl2d", 0.0, 0.050),
    ):
        m, rp, tx = _eval_filter_sched(
            rec_info, pod_info, nom_costs, beta_v, sigma_a, beta_r, "OG-KF", kind, lam_fix, pw
        )
        rows.append({"gate": "OG-KF", "scheduler": sched, **m})
        store[("OG-KF", sched)] = (rp, tx)
        print(f"  {'OG-KF':16s} {sched:18s}: lam={m['param_val']:.5f} occ={m['airtime_us']:.2f} "
              f"podTX={m['pod_tx_rate']*100:.2f}% m25={m['proj_mix25_us']:.2f} rmse={m['rmse_m']:.3f} "
              f"inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}% outTX={m['out_fov_tx_rate']*100:.2f}%", flush=True)

    # 5. Paired 144-block contrasts (Method A minus Method B)
    contrast_pairs = [
        (("OG-KF", "VoI-OSR"),        ("Raw-HOC+ZOH", "PosDiff-XY2")),
        (("OG-KF", "VoI-OSR"),        ("Raw-HOC+ZOH", "ObsGate(0.3)-XY2")),
        (("OG-KF", "VoI-OSR"),        ("Raw-HOC+ZOH", "ObsGate(0.5)-XY2")),
        (("OG-KF", "VoI-OSR"),        ("SCTracker-Mult", "VoI-OSR")),
        (("OG-KF", "VoI-GaussKL-2D"), ("Raw-HOC+ZOH", "ObsGate(0.5)-XY2")),
        (("OG-KF", "VoI-GaussKL-2D"), ("SCTracker-Mult", "VoI-GaussKL-2D")),
    ]
    contrasts = []
    for ka, kb in contrast_pairs:
        rpa, txa = store[ka]
        rpb, txb = store[kb]
        ct = paired_physical_block_contrast(
            rpa, rpb, UNSEEN_DAY2, truth_by_rec, fov_by_rec, starts_by_rec,
            tx_by_rec_prof_a=txa, tx_by_rec_prof_b=txb,
        )
        contrasts.append({
            "method_a": f"{ka[0]}+{ka[1]}",
            "method_b": f"{kb[0]}+{kb[1]}",
            **ct,
        })

    # 6. Verify 4-fold LOSO Raw-HOC vs Local OG-KF in-FOV accuracy drop
    loso_raw_rows = []
    all_raw_e, all_kf_e, all_fv = [], [], []
    for rname in DAY2:
        rec = data[rname]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > 0.5) | (np.diff(rec.index) != 1)])
        l_cal_d = load_json(args.loso_dir / f"{rname}-calibration.json")
        l_sin_d = load_json(args.loso_dir / f"{rname}-singer.json")
        l_cal = Calibration(tau_gamma=float(l_cal_d["tau_gamma"]), tau_sigma=float(l_cal_d["tau_sigma"]))
        l_bv, l_sa = float(l_sin_d["beta_v"]), float(l_sin_d["sigma_a"])
        l_br = workspace_reversion_rate(l_bv, l_sa)
        with np.load(args.loso_dir / f"{rname}-raw.npz") as raw_arc:
            mu_l, cov_l, gam_l = decode(raw_arc["raw"], l_cal)
        s_loc, _, _, _ = _run_ogkf_local(mu_l, cov_l, gam_l, rec.time, starts, l_bv, l_sa, l_br)
        e_raw = np.linalg.norm(mu_l - rec.xy, axis=1)
        e_kf = np.linalg.norm(s_loc[:, :2] - rec.xy, axis=1)
        fv = rec.in_fov
        all_raw_e.append(e_raw)
        all_kf_e.append(e_kf)
        all_fv.append(fv)
        loso_raw_rows.append({
            "fold": rname,
            "in_fov_rows": int(fv.sum()),
            "raw_in_fov_rmse_m": float(np.sqrt(np.mean(e_raw[fv] ** 2))),
            "raw_in_fov_hit05": float(np.mean(e_raw[fv] <= 0.5)),
            "ogkf_in_fov_rmse_m": float(np.sqrt(np.mean(e_kf[fv] ** 2))),
            "ogkf_in_fov_hit05": float(np.mean(e_kf[fv] <= 0.5)),
            "raw_global_rmse_m": float(np.sqrt(np.mean(e_raw ** 2))),
            "ogkf_global_rmse_m": float(np.sqrt(np.mean(e_kf ** 2))),
        })
    er_a, ek_a, fv_a = np.concatenate(all_raw_e), np.concatenate(all_kf_e), np.concatenate(all_fv)
    loso_raw_rows.append({
        "fold": "POOLED-4FOLD",
        "in_fov_rows": int(fv_a.sum()),
        "raw_in_fov_rmse_m": float(np.sqrt(np.mean(er_a[fv_a] ** 2))),
        "raw_in_fov_hit05": float(np.mean(er_a[fv_a] <= 0.5)),
        "ogkf_in_fov_rmse_m": float(np.sqrt(np.mean(ek_a[fv_a] ** 2))),
        "ogkf_in_fov_hit05": float(np.mean(ek_a[fv_a] <= 0.5)),
        "raw_global_rmse_m": float(np.sqrt(np.mean(er_a ** 2))),
        "ogkf_global_rmse_m": float(np.sqrt(np.mean(ek_a ** 2))),
    })
    print(f"  LOSO POOLED Raw-HOC vs OG-KF in-FOV <=0.5m: {np.mean(er_a[fv_a]<=0.5)*100:.2f}% -> {np.mean(ek_a[fv_a]<=0.5)*100:.2f}% "
          f"(in-FOV RMSE: {np.sqrt(np.mean(er_a[fv_a]**2)):.3f} -> {np.sqrt(np.mean(ek_a[fv_a]**2)):.3f} m; "
          f"global RMSE: {np.sqrt(np.mean(er_a**2)):.3f} -> {np.sqrt(np.mean(ek_a**2)):.3f} m)", flush=True)

    with new_stage(args.output) as stage:
        csv_file(stage / "nokf_and_sctracker.csv", rows)
        csv_file(stage / "nokf_and_sctracker_contrasts.csv", contrasts)
        csv_file(stage / "loso_raw_vs_ogkf.csv", loso_raw_rows)
        json_file(stage / "manifest.json", {
            "version": "voi-osr-v9-controls",
            "script_sha256": sha256(Path(__file__)),
            "target_airtime_us": TARGET_AIRTIME_US,
            "sctracker_formula": "R_c = max(1 - gamma_hat^2, 0.01) * Sigma_hat",
            "zoh_payload_bytes": 2,
            "outputs": {
                n: sha256(stage / n)
                for n in (
                    "nokf_and_sctracker.csv",
                    "nokf_and_sctracker_contrasts.csv",
                    "loso_raw_vs_ogkf.csv",
                )
            },
        })
    print(f"Wrote verified v9 controls to {args.output}", flush=True)


if __name__ == "__main__":
    main()
