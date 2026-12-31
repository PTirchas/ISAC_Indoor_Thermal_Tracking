"""Equal-airtime 4-fold LOSO and alternative filter-gating benchmark (v8-final).

Preserves all frozen upstream artifacts (v1, v5, v6-audit, v7-ogkf) and writes
only to the specified output directory.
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
    clamp_workspace,
    fast_predict,
    og_kf_update,
    pack_svu6,
    pack_uxy4,
    precompute_singer_sequence,
    prepare_voi_bundle,
    serialize,
    simulate_voi_osr,
    stationary_covariance,
    unpack_svu6,
    unpack_uxy4,
    workspace_reversion_rate,
)

CHI2_2D_95 = 5.991464547107979
WORKSPACE_VAR = 3.0


def _run_gated_local_kf(
    mu: np.ndarray,
    cov: np.ndarray,
    gamma: np.ndarray,
    time: np.ndarray,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
    gate: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run causal Workspace-OU local filter with one of six gating rules."""
    n = len(mu)
    F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r)
    states = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([SENSOR_XY[0], SENSOR_XY[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=1.8)
    I2 = np.eye(2, dtype=np.float64)

    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
        else:
            s_pred, P_pred = fast_predict(states[k - 1], Ps[k - 1], F_all[k], Q_all[k], r0=SENSOR_XY)
        g = float(np.clip(gamma[k], 0.0, 1.0))
        Rk = cov[k]
        if gate == "OG-KF":
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], Rk, g, gamma_min=GAMMA_MIN)
        elif gate == "NoGate":
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], Rk, 1.0)
        elif gate == "HardGate":
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], Rk, 1.0 if g >= 0.5 else 0.0)
        elif gate == "NoiseScale-Inv":
            R_eff = Rk / max(g * g, 1e-3)
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], R_eff, 1.0)
        elif gate == "NoiseScale-SC":
            R_eff = Rk + (1.0 - g * g) * WORKSPACE_VAR * I2
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], R_eff, 1.0)
        elif gate == "InnovGate":
            nu = mu[k] - s_pred[:2]
            S = P_pred[:2, :2] + Rk
            d2 = float(nu @ np.linalg.solve(S, nu))
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], Rk, 1.0 if d2 <= CHI2_2D_95 else 0.0)
        else:
            raise ValueError(f"Unknown gate: {gate}")
    return states, Ps, F_all, Q_all


def _build_gate_bundle(
    mu: np.ndarray,
    cov: np.ndarray,
    gamma: np.ndarray,
    time: np.ndarray,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
    gate: str,
) -> VoIBundle:
    s_loc, P_loc, F_all, Q_all = _run_gated_local_kf(
        mu, cov, gamma, time, starts, beta_v, sigma_a, beta_r, gate,
    )
    p4 = pack_uxy4(mu, cov, gamma)
    _, w4 = serialize(p4, time, node=1, mode=4)
    wire4 = unpack_uxy4(w4)
    p6 = pack_svu6(s_loc, P_loc, gamma)
    _, w6 = serialize(p6, time, node=1, mode=6)
    wire6 = unpack_svu6(w6)
    return VoIBundle(s_loc, P_loc, wire4, wire6, F_all, Q_all)


def _make_uncoded_links(radio, p_idx: int):
    ch1 = _channel_slice(radio, p_idx)
    r4, r6 = route_link(ch1, 4, retry=True), route_link(ch1, 6, retry=True)
    return {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
            6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)}


def _eval_loso_lam(folds: list[dict], nom_costs: dict, g_on: bool, kind: str, lam: float, pw: float):
    by_rp, tx_by_rp = {}, {}
    errs, txs, airs, fvs = [], [], [], []
    for fd in folds:
        rname = fd["name"]
        bun = fd["b_on"] if g_on else fd["b_off"]
        gam_sched = fd["gamma"] if (g_on or pw > 0.0) else np.ones_like(fd["gamma"])
        rp_list, tx_list = [], []
        for prof in PROFILES:
            pid = prof["id"]
            lnk = fd["links"][pid]
            if kind == "kl2d":
                rx_xy, tx_s, air_s = run_cov_voi(
                    bun, fd["starts"], fd["bv"], fd["sa"], fd["br"],
                    lnk[6], nom_costs[pid][6], lam, mode="gauss_kl_2d",
                )
            else:
                res = simulate_voi_osr(
                    fd["mu"], fd["cov"], gam_sched, fd["rec"].time, fd["starts"],
                    fd["bv"], fd["sa"], lnk, nom_costs[pid],
                    beta_r=fd["br"], gamma_min=GAMMA_MIN, voi_gamma_power=pw,
                    formats=(4, 6), lam=lam, precomputed=bun,
                )
                rx_xy, tx_s, air_s = res.rx_states[:, :2], res.transmitted, res.airtime_us
            rp_list.append((rx_xy, air_s))
            tx_list.append(tx_s)
            errs.append(np.linalg.norm(rx_xy - fd["rec"].xy, axis=1))
            txs.append(tx_s)
            airs.append(air_s)
            fvs.append(fd["rec"].in_fov)
        by_rp[rname] = rp_list
        tx_by_rp[rname] = tx_list
    e_all = np.concatenate(errs)
    tx_all = np.concatenate(txs)
    air_all = np.concatenate(airs)
    fv_all = np.concatenate(fvs)
    metrics = {
        "lam": float(lam),
        "airtime_us": float(air_all.mean()),
        "tx_rate": float(tx_all.mean()),
        "rmse_m": float(np.sqrt(np.mean(e_all ** 2))),
        "median_m": float(np.median(e_all)),
        "in_fov_rmse_m": float(np.sqrt(np.mean(e_all[fv_all] ** 2))),
        "in_fov_within_0p5m": float(np.mean(e_all[fv_all] <= 0.5)),
        "out_fov_tx_rate": float(tx_all[~fv_all].mean()),
    }
    return metrics, by_rp, tx_by_rp


def _bisect_lambda(eval_fn, target_air: float, lo: float, hi: float, tol: float = 0.04, max_it: int = 12):
    """Airtime decreases monotonically with lambda; return closest operating point."""
    best = None
    for _ in range(max_it):
        mid = 0.5 * (lo + hi)
        m, rp, tx = eval_fn(mid)
        err = abs(m["airtime_us"] - target_air)
        if best is None or err < best[0]:
            best = (err, m, rp, tx)
        if err <= tol:
            break
        if m["airtime_us"] > target_air:
            lo = mid
        else:
            hi = mid
    return best[1], best[2], best[3]


def _eval_unseen_gate(rec_info: dict, pod_info: dict, nom_costs: dict, beta_v: float, sigma_a: float,
                      beta_r: float, gate: str, kind: str, lam: float, pw: float):
    by_rp, tx_by_rp = {}, {}
    errs, txs, airs, fvs, cms, rms = [], [], [], [], [], []
    for rname in UNSEEN_DAY2:
        info = rec_info[rname]
        bun = info["bundles"][gate]
        # For VoI-OSR scheduler we always pass true gamma_hat to the scheduler; for NoGate local filter has gamma_kf=1.
        rp_list, tx_list = [], []
        for prof in PROFILES:
            pid = prof["id"]
            lnk = info["links"][pid]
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
            cms.append(d_inf <= 0.81)
            rms.append((d_inf > 0.81) & (d_inf <= 1.443376))
        by_rp[rname] = rp_list
        tx_by_rp[rname] = tx_list

    # Vacant Study Pod (~4 min, single recording)
    pbun = pod_info["bundles"][gate]
    ptx, pair = [], []
    for prof in PROFILES:
        pid = prof["id"]
        plnk = pod_info["links"][pid]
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
        "lam": float(lam),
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

    # --- PART 1: Equal-Airtime 4-Fold LOSO (195 physical 10 s blocks) ---
    print("Part 1: Equal-airtime 4-fold LOSO...", flush=True)
    folds = []
    loso_truth, loso_fov, loso_starts = {}, {}, {}
    for ordinal, rname in enumerate(DAY2, 1):
        rec = data[rname]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > 0.5) | (np.diff(rec.index) != 1)])
        loso_truth[rname] = rec.xy
        loso_fov[rname] = rec.in_fov
        loso_starts[rname] = starts
        l_cal_d = load_json(args.loso_dir / f"{rname}-calibration.json")
        l_sin_d = load_json(args.loso_dir / f"{rname}-singer.json")
        l_cal = Calibration(tau_gamma=float(l_cal_d["tau_gamma"]), tau_sigma=float(l_cal_d["tau_sigma"]))
        l_bv, l_sa = float(l_sin_d["beta_v"]), float(l_sin_d["sigma_a"])
        l_br = workspace_reversion_rate(l_bv, l_sa)
        with np.load(args.loso_dir / f"{rname}-raw.npz") as raw_arc:
            mu_l, cov_l, gam_l = decode(raw_arc["raw"], l_cal)
        b_on = prepare_voi_bundle(mu_l, cov_l, gam_l, rec.time, starts, l_bv, l_sa,
                                  beta_r=l_br, gamma_min=GAMMA_MIN, formats=(4, 6))
        b_off = prepare_voi_bundle(mu_l, cov_l, np.ones_like(gam_l), rec.time, starts, l_bv, l_sa,
                                   beta_r=l_br, gamma_min=GAMMA_MIN, formats=(4, 6))
        radio = flat_channel(len(rec.xy), starts, 22000 + ordinal)
        links = {prof["id"]: _make_uncoded_links(radio, p_idx) for p_idx, prof in enumerate(PROFILES)}
        folds.append({"name": rname, "rec": rec, "starts": starts, "mu": mu_l, "cov": cov_l, "gamma": gam_l,
                      "bv": l_bv, "sa": l_sa, "br": l_br, "b_on": b_on, "b_off": b_off, "links": links})

    loso_eq_specs = [
        ("4.0us", True,  "voi",  0.0, "ON+VoI-Unw",        0.004, 0.030),
        ("4.0us", False, "voi",  0.0, "OFF+VoI-Unw",       0.005, 0.040),
        ("4.0us", True,  "voi",  1.0, "ON+VoI-OSR",        0.002, 0.020),
        ("4.0us", False, "voi",  1.0, "OFF+VoI-OSR",       0.002, 0.020),
        ("4.0us", True,  "kl2d", 0.0, "ON+VoI-GaussKL-2D", 0.008, 0.060),
        ("4.0us", False, "kl2d", 0.0, "OFF+VoI-GaussKL-2D", 0.010, 0.080),
        ("2.4us", True,  "kl2d", 0.0, "ON+VoI-GaussKL-2D", 0.025, 0.080),
        ("2.4us", False, "kl2d", 0.0, "OFF+VoI-GaussKL-2D", 0.030, 0.120),
        ("2.4us", True,  "voi",  1.0, "ON+VoI-OSR",        0.010, 0.050),
    ]
    loso_eq_rows = []
    loso_eq_store = {}
    for target_lbl, g_on, kind, pw, lbl, lo, hi in loso_eq_specs:
        target_val = 4.0 if target_lbl == "4.0us" else 2.38
        m, rp, tx = _bisect_lambda(
            lambda lval, _g=g_on, _k=kind, _p=pw: _eval_loso_lam(folds, nom_costs, _g, _k, lval, _p),
            target_val, lo, hi, tol=0.03, max_it=12,
        )
        print(f"  LOSO {target_lbl} {lbl:20s}: lam={m['lam']:.5f} air={m['airtime_us']:.3f}us "
              f"rmse={m['rmse_m']:.3f} inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}% "
              f"outTX={m['out_fov_tx_rate']*100:.2f}%", flush=True)
        loso_eq_rows.append({"target": target_lbl, "gating": "ON" if g_on else "OFF", "method": lbl, **m})
        loso_eq_store[(target_lbl, lbl)] = (rp, tx)

    loso_eq_pairs = [
        ("4.0us", "ON+VoI-Unw",        "OFF+VoI-Unw"),
        ("4.0us", "ON+VoI-OSR",        "OFF+VoI-OSR"),
        ("4.0us", "ON+VoI-GaussKL-2D", "OFF+VoI-GaussKL-2D"),
        ("4.0us", "ON+VoI-OSR",        "ON+VoI-Unw"),
        ("4.0us", "ON+VoI-GaussKL-2D", "ON+VoI-OSR"),
        ("2.4us", "ON+VoI-GaussKL-2D", "OFF+VoI-GaussKL-2D"),
        ("2.4us", "ON+VoI-GaussKL-2D", "ON+VoI-OSR"),
    ]
    loso_eq_contrasts = []
    for t_lbl, ma, mb in loso_eq_pairs:
        rpa, txa = loso_eq_store[(t_lbl, ma)]
        rpb, txb = loso_eq_store[(t_lbl, mb)]
        ct = paired_physical_block_contrast(
            rpa, rpb, DAY2, loso_truth, loso_fov, loso_starts,
            tx_by_rec_prof_a=txa, tx_by_rec_prof_b=txb,
        )
        loso_eq_contrasts.append({"target": t_lbl, "method_a": ma, "method_b": mb, **ct})

    # --- PART 2: Alternative Filter-Gating Comparison (S2-S4, 144 blocks + vacant Pod) ---
    print("Part 2: Alternative filter-gating mechanisms...", flush=True)
    gates = ("NoGate", "OG-KF", "HardGate", "NoiseScale-Inv", "NoiseScale-SC", "InnovGate")
    rec_info, truth_by_rec, fov_by_rec, starts_by_rec = {}, {}, {}, {}
    for ordinal, rname in enumerate(DAY2, 1):
        if rname not in UNSEEN_DAY2:
            continue
        rec = data[rname]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > 0.5) | (np.diff(rec.index) != 1)])
        with np.load(args.hoc_dir / f"{rname}-raw.npz") as raw_arc:
            mu_h, cov_h, gam_h = decode(raw_arc["raw"], cal)
        radio = flat_channel(len(rec.xy), starts, 12000 + ordinal)
        links = {prof["id"]: _make_uncoded_links(radio, p_idx) for p_idx, prof in enumerate(PROFILES)}
        bundles = {g: _build_gate_bundle(mu_h, cov_h, gam_h, rec.time, starts, beta_v, sigma_a, beta_r, g) for g in gates}
        rec_info[rname] = {"rec": rec, "starts": starts, "mu": mu_h, "cov": cov_h, "gamma": gam_h,
                           "links": links, "bundles": bundles}
        truth_by_rec[rname] = rec.xy
        fov_by_rec[rname] = rec.in_fov
        starts_by_rec[rname] = starts

    with np.load(args.hoc_dir / "vacant-pod-raw.npz") as parc:
        mu_p, cov_p, gam_p = decode(parc["raw"], cal)
        t_p = parc["time"]
    pod_starts = np.flatnonzero(np.r_[True, np.diff(t_p) > 0.5])
    pod_radio = flat_channel(len(t_p), pod_starts, 12006)
    pod_info = {
        "time": t_p, "starts": pod_starts, "mu": mu_p, "cov": cov_p, "gamma": gam_p,
        "links": {prof["id"]: _make_uncoded_links(pod_radio, p_idx) for p_idx, prof in enumerate(PROFILES)},
        "bundles": {g: _build_gate_bundle(mu_p, cov_p, gam_p, t_p, pod_starts, beta_v, sigma_a, beta_r, g) for g in gates},
    }

    gate_rows = []
    gate_store = {}
    for g in gates:
        # Local upper bound
        el, fvl, cml, rml = [], [], [], []
        for rname in UNSEEN_DAY2:
            info = rec_info[rname]
            e = np.linalg.norm(info["bundles"][g].s_loc[:, :2] - info["rec"].xy, axis=1)
            d_inf = np.max(np.abs(info["rec"].xy - SENSOR_XY), axis=1)
            el.append(e); fvl.append(info["rec"].in_fov)
            cml.append(d_inf <= 0.81); rml.append((d_inf > 0.81) & (d_inf <= 1.443376))
        ea, fa, ca, ra = np.concatenate(el), np.concatenate(fvl), np.concatenate(cml), np.concatenate(rml)
        gate_rows.append({
            "gate": g, "scheduler": "Local", "lam": "",
            "airtime_us": 0.0, "tx_rate": 0.0, "pod_tx_rate": 0.0, "pod_airtime_us": 0.0,
            "proj_mix25_us": 0.0, "proj_mix10_us": 0.0,
            "rmse_m": float(np.sqrt(np.mean(ea ** 2))),
            "in_fov_rmse_m": float(np.sqrt(np.mean(ea[fa] ** 2))),
            "core_rmse_m": float(np.sqrt(np.mean(ea[ca] ** 2))),
            "rim_rmse_m": float(np.sqrt(np.mean(ea[ra] ** 2))),
            "in_fov_within_0p5m": float(np.mean(ea[fa] <= 0.5)),
            "out_fov_tx_rate": 0.0,
        })
        print(f"  GATE {g:14s} Local             : rmse={np.sqrt(np.mean(ea**2)):.3f} inR={np.sqrt(np.mean(ea[fa]**2)):.3f} hit={np.mean(ea[fa]<=0.5)*100:.2f}%", flush=True)

        # Matched ~4.05 us occupied airtime for VoI-OSR(pw=1) and VoI-GaussKL-2D
        for sched, kind, pw, lo, hi in (
            ("VoI-OSR",        "voi",  1.0, 0.002, 0.015),
            ("VoI-GaussKL-2D", "kl2d", 0.0, 0.020, 0.140),
        ):
            m, rp, tx = _bisect_lambda(
                lambda lval, _g=g, _k=kind, _p=pw: _eval_unseen_gate(
                    rec_info, pod_info, nom_costs, beta_v, sigma_a, beta_r, _g, _k, lval, _p
                ),
                4.05, lo, hi, tol=0.05, max_it=12,
            )
            print(f"  GATE {g:14s} {sched:14s}: lam={m['lam']:.5f} occ={m['airtime_us']:.2f} "
                  f"podTX={m['pod_tx_rate']*100:.2f}% m25={m['proj_mix25_us']:.2f} "
                  f"rmse={m['rmse_m']:.3f} inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}%", flush=True)
            gate_rows.append({"gate": g, "scheduler": sched, **m})
            gate_store[(g, sched)] = (rp, tx)

    gate_contrasts = []
    for sched in ("VoI-OSR", "VoI-GaussKL-2D"):
        rpa, txa = gate_store[("OG-KF", sched)]
        for g in gates:
            if g == "OG-KF":
                continue
            rpb, txb = gate_store[(g, sched)]
            ct = paired_physical_block_contrast(
                rpa, rpb, UNSEEN_DAY2, truth_by_rec, fov_by_rec, starts_by_rec,
                tx_by_rec_prof_a=txa, tx_by_rec_prof_b=txb,
            )
            gate_contrasts.append({"scheduler": sched, "gate_a": "OG-KF", "gate_b": g, **ct})

    with new_stage(args.output) as stage:
        csv_file(stage / "loso_equal_airtime.csv", loso_eq_rows)
        csv_file(stage / "loso_equal_airtime_contrasts.csv", loso_eq_contrasts)
        csv_file(stage / "gate_alternatives.csv", gate_rows)
        csv_file(stage / "gate_alternatives_contrasts.csv", gate_contrasts)
        json_file(stage / "manifest.json", {
            "version": "voi-osr-v8-gates-loso",
            "script_sha256": sha256(Path(__file__)),
            "outputs": {
                n: sha256(stage / n)
                for n in ("loso_equal_airtime.csv", "loso_equal_airtime_contrasts.csv",
                          "gate_alternatives.csv", "gate_alternatives_contrasts.csv")
            },
        })
    print(f"Wrote verified equal-airtime LOSO & gate comparison to {args.output}", flush=True)


if __name__ == "__main__":
    main()
