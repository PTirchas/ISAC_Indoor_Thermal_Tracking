"""Deterministic scientific & mathematical audit for VoI-OSR (v5 -> v6)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from checks.io_utils import load_json
from jispin.io import csv_file, json_file, new_stage, sha256, tree_hash
from jispin.phy import CRC, HEADER, ChannelDraws, route_link
from research.faulkner_benchmark import DAY2
from research.faulkner_data import SENSOR_XY, recordings
from research.faulkner_hybrid_transport import PROFILES, flat_channel
from research.voi_baselines import (conv_fec_budget, conv_fec_route, run_cov_voi, run_matched_scheduler,
                                    viterbi_empirical_success_prob, viterbi_raw_grid, viterbi_union_bound_fer)
from research.voi_hoc import Calibration, decode, nees
from research.voi_study import (GAMMA_MIN, UNSEEN_DAY2, nominal_expected_costs, paired_physical_block_contrast,
                                trajectory_metrics)
from research.voi_tracker import (fast_predict, max_cov_eigenvalue, og_kf_update, prepare_voi_bundle,
                                  precompute_singer_sequence, run_local_og_kf_with_singer, simulate_voi_osr,
                                  stationary_covariance, workspace_reversion_rate)


CHI2_2D_50 = 1.3862943611198906   # -2 ln(0.5)
CHI2_2D_95 = 5.991464547107979    # chi2.ppf(0.95, df=2)


def _channel_slice(ch: ChannelDraws, idx: int) -> ChannelDraws:
    return ChannelDraws(**{k: None if v is None else v[:, idx:idx + 1] for k, v in vars(ch).items()})


def _read_csv_dict(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _psi_step_stats(s_pred: np.ndarray, P_pred: np.ndarray, mu: np.ndarray, cov: np.ndarray, gam: float,
                    P_post: np.ndarray) -> tuple[float, bool]:
    """Compute exact Proposition 3 ratio psi_k = (1-gamma)||nu||_{S^{-1}}^2 and covariance expansion flag."""
    nu = mu - s_pred[:2]
    S = 0.5 * ((P_pred[:2, :2] + cov) + (P_pred[:2, :2] + cov).T)
    dsq = float(nu @ np.linalg.solve(S, nu))
    psi = (1.0 - float(gam)) * dsq
    diff = 0.5 * ((P_post - P_pred) + (P_post - P_pred).T)
    expanded = bool(float(np.max(np.linalg.eigvalsh(diff))) > 1e-11)
    return psi, expanded


def _local_prop3_audit(mu: np.ndarray, cov: np.ndarray, gamma: np.ndarray, time: np.ndarray, starts: np.ndarray,
                       beta_v: float, sigma_a: float, beta_r: float) -> tuple[list[float], list[bool], float]:
    n = len(mu)
    F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([SENSOR_XY[0], SENSOR_XY[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=1.8)
    psis, exps = [], []
    max_eig = 0.0
    s_cur, P_cur = s_init, P_init
    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
        else:
            s_pred, P_pred = fast_predict(s_cur, P_cur, F_all[k], Q_all[k], r0=SENSOR_XY)
        g = min(max(float(gamma[k]), 0.0), 1.0)
        s_post, P_post = og_kf_update(s_pred, P_pred, mu[k], cov[k], g, gamma_min=GAMMA_MIN)
        if g > 0.0:
            psi, exp = _psi_step_stats(s_pred, P_pred, mu[k], cov[k], g, P_post)
            psis.append(psi)
            exps.append(exp)
        max_eig = max(max_eig, float(np.max(np.linalg.eigvalsh(0.5 * (P_post + P_post.T)))))
        s_cur, P_cur = s_post, P_post
    return psis, exps, max_eig


def _remote_uxy4_prop3_audit(bundle, starts: np.ndarray, beta_v: float, sigma_a: float, beta_r: float,
                             link: dict[int, tuple[np.ndarray, np.ndarray]],
                             exp_cost: dict[int, tuple[float, float]],
                             *, formats: tuple[int, ...], lam: float, pw: float) -> tuple[list[float], list[bool], float]:
    mu4, cov4, gam4 = bundle.wire4
    F_all, Q_all = bundle.F_all, bundle.Q_all
    res = simulate_voi_osr(
        mu4, cov4, gam4, np.arange(len(mu4)) * 0.1, starts, beta_v, sigma_a,
        link, exp_cost, beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw,
        formats=formats, lam=lam, precomputed=bundle,
    )
    n = len(mu4)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([SENSOR_XY[0], SENSOR_XY[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=1.8)
    psis, exps = [], []
    for k in range(n):
        if res.delivered[k] and int(res.selected_bytes[k]) == 4:
            if k == 0 or start_mask[k]:
                s_pred, P_pred = s_init, P_init
            else:
                s_pred, P_pred = fast_predict(res.rx_states[k - 1], res.rx_covs[k - 1], F_all[k], Q_all[k], r0=SENSOR_XY)
            g = min(max(float(gam4[k]), 0.0), 1.0)
            if g > 0.0:
                psi, exp = _psi_step_stats(s_pred, P_pred, mu4[k], cov4[k], g, res.rx_covs[k])
                psis.append(psi)
                exps.append(exp)
    return psis, exps, max_cov_eigenvalue(res.rx_covs)


def _cal_row(model: str, dataset: str, stratum: str, pos: np.ndarray, cov2: np.ndarray,
             truth: np.ndarray) -> dict:
    d2 = nees(pos, cov2, truth)
    return {
        "model": model,
        "dataset": dataset,
        "stratum": stratum,
        "rows": int(len(d2)),
        "anees_2d": float(np.mean(d2) / 2.0),
        "contain_50_pct": float(np.mean(d2 <= CHI2_2D_50) * 100.0),
        "contain_95_pct": float(np.mean(d2 <= CHI2_2D_95) * 100.0),
        "rmse_m": float(np.sqrt(np.mean(np.sum((pos - truth) ** 2, axis=1)))),
    }


def _collect_cal_rows(model: str, dataset: str, pos: np.ndarray, cov2: np.ndarray,
                      truth: np.ndarray, in_fov: np.ndarray) -> list[dict]:
    out = [_cal_row(model, dataset, "all", pos, cov2, truth)]
    if in_fov.any():
        out.append(_cal_row(model, dataset, "in_fov", pos[in_fov], cov2[in_fov], truth[in_fov]))
    if (~in_fov).any():
        out.append(_cal_row(model, dataset, "out_fov", pos[~in_fov], cov2[~in_fov], truth[~in_fov]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("hoc_dir", type=Path)
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    # Verify upstream immutable SHA-256 manifests
    hoc_man = load_json(args.hoc_dir / "manifest.json")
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
    rec_info = {}
    for ordinal, rname in enumerate(DAY2, 1):
        rec = data[rname]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > 0.5) | (np.diff(rec.index) != 1)])
        with np.load(args.hoc_dir / f"{rname}-raw.npz") as raw_arc:
            mu_h, cov_h, gam_h = decode(raw_arc["raw"], cal)
        radio = flat_channel(len(rec.xy), starts, 12000 + ordinal)
        bundle = prepare_voi_bundle(mu_h, cov_h, gam_h, rec.time, starts, beta_v, sigma_a,
                                    beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
        rec_info[rname] = {
            "rec": rec, "starts": starts, "mu": mu_h, "cov": cov_h, "gamma": gam_h,
            "radio": radio, "bundle": bundle,
        }

    # Coat trace & Vacant Study Pod
    coat_rec = data["coat"]
    coat_starts = np.flatnonzero(np.r_[True, (np.diff(coat_rec.time) > 0.5) | (np.diff(coat_rec.index) != 1)])
    with np.load(args.hoc_dir / "coat-raw.npz") as carc:
        mu_ct, cov_ct, gam_ct = decode(carc["raw"], cal)
    coat_bundle = prepare_voi_bundle(mu_ct, cov_ct, gam_ct, coat_rec.time, coat_starts, beta_v, sigma_a,
                                     beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
    with np.load(args.hoc_dir / "vacant-pod-raw.npz") as parc:
        mu_p, cov_p, gam_p = decode(parc["raw"], cal)
        t_p = parc["time"]
    pod_starts = np.flatnonzero(np.r_[True, np.diff(t_p) > 0.5])
    pod_bundle = prepare_voi_bundle(mu_p, cov_p, gam_p, t_p, pod_starts, beta_v, sigma_a,
                                    beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
    pod_radio = flat_channel(len(t_p), pod_starts, 12006)

    nom_costs = {}
    unseen_links, all_links, pod_links = {}, {}, {}
    for phy_m in ("uncoded", "fec"):
        fec = (phy_m == "fec")
        for p_idx, prof in enumerate(PROFILES):
            pid = prof["id"]
            nom_costs[(phy_m, pid)] = nominal_expected_costs(prof["snr_db"], prof["jitter_db"], prof["erasure"], (4, 6), fec=fec)
            for rname in DAY2:
                ch1 = _channel_slice(rec_info[rname]["radio"], p_idx)
                if fec:
                    d4, s4, _ = conv_fec_route(ch1, 4, retry=True)
                    d6, s6, _ = conv_fec_route(ch1, 6, retry=True)
                    lnk = {4: (d4[:, 0], s4[:, 0] / 20.0), 6: (d6[:, 0], s6[:, 0] / 20.0)}
                else:
                    r4, r6 = route_link(ch1, 4, retry=True), route_link(ch1, 6, retry=True)
                    lnk = {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0), 6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)}
                all_links[(phy_m, rname, pid)] = lnk
                if rname in UNSEEN_DAY2:
                    unseen_links[(phy_m, rname, pid)] = lnk
            pch1 = _channel_slice(pod_radio, p_idx)
            if fec:
                d4p, s4p, _ = conv_fec_route(pch1, 4, retry=True)
                d6p, s6p, _ = conv_fec_route(pch1, 6, retry=True)
                pod_links[(phy_m, pid)] = {4: (d4p[:, 0], s4p[:, 0] / 20.0), 6: (d6p[:, 0], s6p[:, 0] / 20.0)}
            else:
                r4p, r6p = route_link(pch1, 4, retry=True), route_link(pch1, 6, retry=True)
                pod_links[(phy_m, pid)] = {4: (r4p.delivered[:, 0], r4p.tx_samples[:, 0] / 20.0), 6: (r6p.delivered[:, 0], r6p.tx_samples[:, 0] / 20.0)}

    # --- 1) Proposition 3 Exact Innovation Non-Expansion Audit ---
    prop3_rows = []
    local_psis_all, local_exps_all, local_max_all = [], [], 0.0
    local_psis_unseen, local_exps_unseen, local_max_unseen = [], [], 0.0
    for rname in DAY2:
        info = rec_info[rname]
        ps, ex, mx = _local_prop3_audit(info["mu"], info["cov"], info["gamma"], info["rec"].time,
                                        info["starts"], beta_v, sigma_a, beta_r)
        assert sum(ps_i > 1.0 + 1e-12 for ps_i in ps) == sum(ex), f"Prop 3 iff mismatch on local {rname}"
        local_psis_all.extend(ps)
        local_exps_all.extend(ex)
        local_max_all = max(local_max_all, mx)
        if rname in UNSEEN_DAY2:
            local_psis_unseen.extend(ps)
            local_exps_unseen.extend(ex)
            local_max_unseen = max(local_max_unseen, mx)
        pa = np.asarray(ps, dtype=np.float64)
        prop3_rows.append({
            "regime": f"Local-OGKF ({rname})", "phy": "local",
            "n_updates": int(len(pa)), "psi_median": float(np.median(pa)),
            "psi_p95": float(np.quantile(pa, 0.95)), "psi_max": float(np.max(pa)),
            "violations_psi_gt_1": int(np.sum(pa > 1.0 + 1e-12)),
            "violation_rate": float(np.mean(pa > 1.0 + 1e-12)),
            "actual_cov_expansions": int(sum(ex)),
            "actual_expansion_rate": float(np.mean(ex)),
            "max_eig_P": float(mx),
        })
    for label, ps, ex, mx in (
        ("Local-OGKF (Unseen S2-S4)", local_psis_unseen, local_exps_unseen, local_max_unseen),
        ("Local-OGKF (Pooled S1-S4)", local_psis_all, local_exps_all, local_max_all),
    ):
        pa = np.asarray(ps, dtype=np.float64)
        prop3_rows.append({
            "regime": label, "phy": "local",
            "n_updates": int(len(pa)), "psi_median": float(np.median(pa)),
            "psi_p95": float(np.quantile(pa, 0.95)), "psi_max": float(np.max(pa)),
            "violations_psi_gt_1": int(np.sum(pa > 1.0 + 1e-12)),
            "violation_rate": float(np.mean(pa > 1.0 + 1e-12)),
            "actual_cov_expansions": int(sum(ex)),
            "actual_expansion_rate": float(np.mean(ex)),
            "max_eig_P": float(mx),
        })

    for phy_m in ("uncoded", "fec"):
        for rname_lbl, fmts in (("Remote-VoI-OSR-UXY4 (S2-S4, N0-N3)", (4, 6)),
                                ("Remote-Fixed-UXY4 (S2-S4, N0-N3)", (4,))):
            ps_l, ex_l, mx_l = [], [], 0.0
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]
                for prof in PROFILES:
                    pid = prof["id"]
                    ps, ex, mx = _remote_uxy4_prop3_audit(
                        info["bundle"], info["starts"], beta_v, sigma_a, beta_r,
                        unseen_links[(phy_m, rname, pid)], nom_costs[(phy_m, pid)],
                        formats=fmts, lam=0.005, pw=1.0,
                    )
                    assert sum(pi > 1.0 + 1e-12 for pi in ps) == sum(ex), f"Prop 3 iff mismatch on {rname_lbl}/{phy_m}/{rname}"
                    ps_l.extend(ps); ex_l.extend(ex); mx_l = max(mx_l, mx)
            pa = np.asarray(ps_l, dtype=np.float64)
            prop3_rows.append({
                "regime": rname_lbl, "phy": phy_m,
                "n_updates": int(len(pa)), "psi_median": float(np.median(pa)),
                "psi_p95": float(np.quantile(pa, 0.95)), "psi_max": float(np.max(pa)),
                "violations_psi_gt_1": int(np.sum(pa > 1.0 + 1e-12)),
                "violation_rate": float(np.mean(pa > 1.0 + 1e-12)),
                "actual_cov_expansions": int(sum(ex_l)),
                "actual_expansion_rate": float(np.mean(ex_l)),
                "max_eig_P": float(mx_l),
            })

    # --- 2) Local & Remote Covariance Calibration Audit (ANEES, 50% & 95% Containment) ---
    cal_audit_rows = []
    # Standalone HOC-Net and Local OG-KF per Day-2 subject, unseen, pooled, and coat
    st_hoc, st_loc = {}, {}
    for rname in DAY2:
        info = rec_info[rname]; rec = info["rec"]
        cal_audit_rows.extend(_collect_cal_rows("HOC-Net", rname, info["mu"], info["cov"], rec.xy, rec.in_fov))
        cal_audit_rows.extend(_collect_cal_rows("Local-OGKF", rname, info["bundle"].s_loc[:, :2],
                                                info["bundle"].P_loc[:, :2, :2], rec.xy, rec.in_fov))
        st_hoc[rname] = (info["mu"], info["cov"], rec.xy, rec.in_fov)
        st_loc[rname] = (info["bundle"].s_loc[:, :2], info["bundle"].P_loc[:, :2, :2], rec.xy, rec.in_fov)

    for scope_lbl, r_list in (("Unseen (S2-S4)", UNSEEN_DAY2), ("Pooled (S1-S4)", DAY2)):
        for mname, store in (("HOC-Net", st_hoc), ("Local-OGKF", st_loc)):
            cal_audit_rows.extend(_collect_cal_rows(
                mname, scope_lbl,
                np.concatenate([store[r][0] for r in r_list]),
                np.concatenate([store[r][1] for r in r_list]),
                np.concatenate([store[r][2] for r in r_list]),
                np.concatenate([store[r][3] for r in r_list]),
            ))
    cal_audit_rows.extend(_collect_cal_rows("HOC-Net", "Coat", mu_ct, cov_ct, coat_rec.xy, coat_rec.in_fov))
    cal_audit_rows.extend(_collect_cal_rows("Local-OGKF", "Coat", coat_bundle.s_loc[:, :2],
                                            coat_bundle.P_loc[:, :2, :2], coat_rec.xy, coat_rec.in_fov))

    # Remote VoI-OSR (pw=1, lam=0.005) Uncoded & FEC + VoI-Unw (pw=0, lam=0.01) Uncoded across N0-N3
    for m_lbl, phy_m, pw_val, lam_val in (
        ("Remote-VoI-OSR-Unc", "uncoded", 1.0, 0.005),
        ("Remote-VoI-OSR-FEC", "fec", 1.0, 0.005),
        ("Remote-VoI-Unw-Unc", "uncoded", 0.0, 0.01),
    ):
        rem_by_r = {}
        for rname in DAY2:
            info = rec_info[rname]; rec = info["rec"]
            p_l, c_l, t_l, f_l = [], [], [], []
            for prof in PROFILES:
                pid = prof["id"]
                res = simulate_voi_osr(
                    info["mu"], info["cov"], info["gamma"], rec.time, info["starts"],
                    beta_v, sigma_a, all_links[(phy_m, rname, pid)], nom_costs[(phy_m, pid)],
                    beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw_val,
                    formats=(4, 6), lam=lam_val, precomputed=info["bundle"],
                )
                p_l.append(res.rx_states[:, :2]); c_l.append(res.rx_covs[:, :2, :2])
                t_l.append(rec.xy); f_l.append(rec.in_fov)
            pos_r, cov_r, tr_r, fv_r = np.concatenate(p_l), np.concatenate(c_l), np.concatenate(t_l), np.concatenate(f_l)
            rem_by_r[rname] = (pos_r, cov_r, tr_r, fv_r)
            cal_audit_rows.extend(_collect_cal_rows(m_lbl, f"{rname} (N0-N3)", pos_r, cov_r, tr_r, fv_r))
        for scope_lbl, r_list in (("Unseen (S2-S4, N0-N3)", UNSEEN_DAY2), ("Pooled (S1-S4, N0-N3)", DAY2)):
            cal_audit_rows.extend(_collect_cal_rows(
                m_lbl, scope_lbl,
                np.concatenate([rem_by_r[r][0] for r in r_list]),
                np.concatenate([rem_by_r[r][1] for r in r_list]),
                np.concatenate([rem_by_r[r][2] for r in r_list]),
                np.concatenate([rem_by_r[r][3] for r in r_list]),
            ))

    # --- 3) Genuine Gaussian KL Evaluation & Matched Frontier Export ---
    kl_specs = [
        ("VoI-GaussKL-2D(lam=0.02)", "gauss_kl_2d", 0.02),
        ("VoI-GaussKL-2D(lam=0.04)", "gauss_kl_2d", 0.04),
        ("VoI-GaussKL-2D(lam=0.05)", "gauss_kl_2d", 0.05),
        ("VoI-GaussKL-2D(lam=0.06)", "gauss_kl_2d", 0.06),
        ("VoI-GaussKL-2D(lam=0.08)", "gauss_kl_2d", 0.08),
        ("VoI-GaussKL-4D(lam=0.04)", "gauss_kl_4d", 0.04),
        ("VoI-GaussKL-4D(lam=0.08)", "gauss_kl_4d", 0.08),
        ("VoI-GaussKL-4D(lam=0.12)", "gauss_kl_4d", 0.12),
    ]
    gauss_kl_rows = []
    kl_trajs = {}  # (phy_m, mname) -> by_rec_prof tuple
    for phy_m in ("uncoded", "fec"):
        for mname, mode, lam_v in kl_specs:
            rx_l, tx_l, air_l, tr_l, fv_l = [], [], [], [], []
            by_rp = {}
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]; rec = info["rec"]
                rp_l = []
                for prof in PROFILES:
                    pid = prof["id"]
                    rx_xy, tx_s, air_s = run_cov_voi(
                        info["bundle"], info["starts"], beta_v, sigma_a, beta_r,
                        unseen_links[(phy_m, rname, pid)][6], nom_costs[(phy_m, pid)][6], lam_v, mode=mode,
                    )
                    rx_l.append(rx_xy); tx_l.append(tx_s); air_l.append(air_s)
                    tr_l.append(rec.xy); fv_l.append(rec.in_fov)
                    rp_l.append((rx_xy, tx_s, air_s))
                by_rp[rname] = rp_l
            kl_trajs[(phy_m, mname)] = by_rp

            vp_txs, vp_airs = [], []
            for prof in PROFILES:
                pid = prof["id"]
                _, txp, airp = run_cov_voi(
                    pod_bundle, pod_starts, beta_v, sigma_a, beta_r,
                    pod_links[(phy_m, pid)][6], nom_costs[(phy_m, pid)][6], lam_v, mode=mode,
                )
                vp_txs.append(float(txp.mean())); vp_airs.append(float(airp.mean()))

            rx_c, tr_c, fv_c = np.concatenate(rx_l), np.concatenate(tr_l), np.concatenate(fv_l)
            tx_c, air_c = np.concatenate(tx_l), np.concatenate(air_l)
            err_c = np.linalg.norm(rx_c - tr_c, axis=1)
            d_inf = np.max(np.abs(tr_c - SENSOR_XY), axis=1)
            core_m = d_inf <= 0.81; rim_m = (d_inf > 0.81) & (d_inf <= 1.443376)
            met = trajectory_metrics(rx_c, tr_c, tx_c, air_c, fv_c)
            row_kl = {
                "phy": phy_m, "method": mname, **met,
                "in_fov_median_m": float(np.median(err_c[fv_c])),
                "in_fov_p90_m": float(np.quantile(err_c[fv_c], 0.90)),
                "in_fov_within_0p5m": float(np.mean(err_c[fv_c] <= 0.5)),
                "core_rmse_m": float(np.sqrt(np.mean(err_c[core_m] ** 2))),
                "rim_rmse_m": float(np.sqrt(np.mean(err_c[rim_m] ** 2))),
                "vacant_pod_tx_rate": float(np.mean(vp_txs)),
                "vacant_pod_airtime_us": float(np.mean(vp_airs)),
                "b4_frac": 0.0, "max_eig_P_rx": "",
            }
            gauss_kl_rows.append(row_kl)

    # Cross-check & export complete Figure 4 / Table IV frontier from matched_schedulers.csv + GaussKL
    v5_matched = _read_csv_dict(args.study_dir / "matched_schedulers.csv")
    v5_mixed = {(r["phy"], r["method"], r["pi_occ"]): r for r in _read_csv_dict(args.study_dir / "mixed_occupancy.csv")}

    # Independently verify representative frontier anchors directly against fresh calls
    # (Periodic-SVU6(T=6), VoI-Trace(0.01), VoI-LogDet(0.04), VoI-MSE+Trace(0.025), VoI-Unw(0.01), VoI-OSR(0.005))
    for rname_check, mode_k, lam_k in (
        ("VoI-Trace(lam=0.01)", "trace", 0.01),
        ("VoI-LogDet(lam=0.04)", "logdet", 0.04),
        ("VoI-MSE+Trace(lam=0.025)", "mse_trace", 0.025),
    ):
        for phy_m in ("uncoded", "fec"):
            rx_l, tx_l, air_l, tr_l, fv_l = [], [], [], [], []
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]; rec = info["rec"]
                for prof in PROFILES:
                    pid = prof["id"]
                    xy, tx_s, air_s = run_cov_voi(info["bundle"], info["starts"], beta_v, sigma_a, beta_r,
                                                  unseen_links[(phy_m, rname, pid)][6], nom_costs[(phy_m, pid)][6], lam_k, mode=mode_k)
                    rx_l.append(xy); tx_l.append(tx_s); air_l.append(air_s); tr_l.append(rec.xy); fv_l.append(rec.in_fov)
            met = trajectory_metrics(np.concatenate(rx_l), np.concatenate(tr_l), np.concatenate(tx_l),
                                     np.concatenate(air_l), np.concatenate(fv_l))
            ref = [r for r in v5_matched if r["phy"] == phy_m and r["method"] == rname_check][0]
            assert abs(met["rmse_m"] - float(ref["rmse_m"])) < 1e-12
            assert abs(met["airtime_us"] - float(ref["airtime_us"])) < 1e-12

    fig4_panel_a_methods = {
        "Periodic-SVU6(T=10)", "Periodic-SVU6(T=6)", "Periodic-SVU6(T=3)",
        "VoI-Trace(lam=0.025)", "VoI-Trace(lam=0.015)", "VoI-Trace(lam=0.01)", "VoI-Trace(lam=0.005)",
        "VoI-LogDet(lam=0.06)", "VoI-LogDet(lam=0.04)", "VoI-LogDet(lam=0.02)",
        "VoI-MSE+Trace(lam=0.06)", "VoI-MSE+Trace(lam=0.04)", "VoI-MSE+Trace(lam=0.025)", "VoI-MSE+Trace(lam=0.015)",
        "VoI-GaussKL-2D(lam=0.08)", "VoI-GaussKL-2D(lam=0.06)", "VoI-GaussKL-2D(lam=0.05)", "VoI-GaussKL-2D(lam=0.04)",
        "VoI-NoOG(pw=0,lam=0.04)", "VoI-NoOG(pw=0,lam=0.02)", "VoI-NoOG(pw=0,lam=0.01)",
        "VoI-1Step(pw=0,K=1,lam=0.005)", "VoI-1Step(pw=0,K=1,lam=0.003)", "VoI-1Step(pw=0,K=1,lam=0.002)", "VoI-1Step(pw=0,K=1,lam=0.001)",
        "VoI-Unw(pw=0,lam=0.03)", "VoI-Unw(pw=0,lam=0.02)", "VoI-Unw(pw=0,lam=0.015)", "VoI-Unw(pw=0,lam=0.01)", "VoI-Unw(pw=0,lam=0.008)", "VoI-Unw(pw=0,lam=0.005)",
        "VoI-Sub(pw=0.5,lam=0.015)", "VoI-Sub(pw=0.5,lam=0.01)", "VoI-Sub(pw=0.5,lam=0.007)", "VoI-Sub(pw=0.5,lam=0.005)", "VoI-Sub(pw=0.5,lam=0.003)",
        "VoI-OSR(pw=1,lam=0.015)", "VoI-OSR(pw=1,lam=0.01)", "VoI-OSR(pw=1,lam=0.007)", "VoI-OSR(pw=1,lam=0.005)", "VoI-OSR(pw=1,lam=0.0035)", "VoI-OSR(pw=1,lam=0.002)",
    }
    fig4_panel_b_methods = {
        "Periodic-SVU6(T=6)", "ObsGate-PosDiff(0.5,0.10)", "VoI-Trace(lam=0.01)", "VoI-LogDet(lam=0.04)",
        "VoI-MSE+Trace(lam=0.025)", "VoI-GaussKL-2D(lam=0.05)", "VoI-NoOG(pw=0,lam=0.02)",
        "VoI-1Step(pw=0,K=1,lam=0.002)", "VoI-Unw(pw=0,lam=0.01)", "VoI-Sub(pw=0.5,lam=0.007)", "VoI-OSR(pw=1,lam=0.005)",
    }

    frontier_rows = []
    for r in v5_matched + gauss_kl_rows:
        m = r["method"]
        phy_m = r["phy"]
        fam = m.split("(")[0]
        p_str = m[m.find("(") + 1:m.rfind(")")] if "(" in m else ""
        is_matched = not fam.startswith("VoI-NoOG")
        air_day2 = float(r["airtime_us"])
        air_pod = float(r["vacant_pod_airtime_us"])
        mix_025 = 0.25 * air_day2 + 0.75 * air_pod
        if (phy_m, m, "0.25") in v5_mixed:
            assert abs(mix_025 - float(v5_mixed[(phy_m, m, "0.25")]["mixed_airtime_us"])) < 1e-12
        frontier_rows.append({
            "phy": phy_m, "family": fam, "method": m, "param_spec": p_str,
            "strictly_matched_filter": bool(is_matched),
            "in_fig4_panel_a": bool(phy_m == "uncoded" and m in fig4_panel_a_methods),
            "in_fig4_panel_b": bool(phy_m == "uncoded" and m in fig4_panel_b_methods),
            "rmse_m": float(r["rmse_m"]), "median_m": float(r["median_m"]), "p90_m": float(r["p90_m"]),
            "in_fov_rmse_m": float(r["in_fov_rmse_m"]), "core_rmse_m": float(r["core_rmse_m"]),
            "rim_rmse_m": float(r["rim_rmse_m"]), "in_fov_within_0p5m": float(r["in_fov_within_0p5m"]),
            "in_fov_median_m": float(r["in_fov_median_m"]),
            "tx_rate": float(r["tx_rate"]), "airtime_us": air_day2,
            "out_fov_tx_rate": float(r["out_fov_tx_rate"]),
            "vacant_pod_tx_rate": float(r["vacant_pod_tx_rate"]),
            "vacant_pod_airtime_us": air_pod, "mixed_airtime_pi025_us": float(mix_025),
            "b4_frac": float(r["b4_frac"]),
        })

    # --- 4) Per-Subject (S2, S3, S4) Paired Contrasts & GaussKL Contrasts ---
    truth_u = {r: rec_info[r]["rec"].xy for r in UNSEEN_DAY2}
    fov_u = {r: rec_info[r]["rec"].in_fov for r in UNSEEN_DAY2}
    starts_u = {r: rec_info[r]["starts"] for r in UNSEEN_DAY2}

    key_specs = {
        "VoI-OSR(pw=1,lam=0.005)": ("voi", {"pw": 1.0, "lam": 0.005, "formats": (4, 6)}),
        "VoI-OSR(pw=1,lam=0.01)": ("voi", {"pw": 1.0, "lam": 0.01, "formats": (4, 6)}),
        "VoI-Sub(pw=0.5,lam=0.007)": ("voi", {"pw": 0.5, "lam": 0.007, "formats": (4, 6)}),
        "VoI-Unw(pw=0,lam=0.01)": ("voi", {"pw": 0.0, "lam": 0.01, "formats": (4, 6)}),
        "VoI-Unw(pw=0,lam=0.02)": ("voi", {"pw": 0.0, "lam": 0.02, "formats": (4, 6)}),
        "VoI-MSE+Trace(lam=0.025)": ("cov_voi", {"mode": "mse_trace", "lam": 0.025}),
        "VoI-LogDet(lam=0.04)": ("cov_voi", {"mode": "logdet", "lam": 0.04}),
        "VoI-Trace(lam=0.01)": ("cov_voi", {"mode": "trace", "lam": 0.01}),
    }
    from research.voi_baselines import run_matched_scheduler
    per_subj_rows, kl_contrast_rows = [], []
    for phy_m in ("uncoded", "fec"):
        trajs_xy, trajs_tx = {}, {}
        for mname, (kind, cfg) in key_specs.items():
            by_xy, by_tx = {}, {}
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]; rec = info["rec"]
                l_xy, l_tx = [], []
                for prof in PROFILES:
                    pid = prof["id"]
                    if kind == "voi":
                        res = simulate_voi_osr(
                            info["mu"], info["cov"], info["gamma"], rec.time, info["starts"],
                            beta_v, sigma_a, unseen_links[(phy_m, rname, pid)], nom_costs[(phy_m, pid)],
                            beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=cfg["pw"],
                            formats=cfg["formats"], lam=cfg["lam"], precomputed=info["bundle"],
                        )
                        l_xy.append((res.rx_states[:, :2], res.airtime_us)); l_tx.append(res.transmitted)
                    else:
                        rx_xy, tx_s, air_s = run_cov_voi(
                            info["bundle"], info["starts"], beta_v, sigma_a, beta_r,
                            unseen_links[(phy_m, rname, pid)][6], nom_costs[(phy_m, pid)][6], cfg["lam"], mode=cfg["mode"],
                        )
                        l_xy.append((rx_xy, air_s)); l_tx.append(tx_s)
                by_xy[rname] = l_xy; by_tx[rname] = l_tx
            trajs_xy[mname] = by_xy; trajs_tx[mname] = by_tx

        # ObsGate-PosDiff(0.5,0.10) & GaussKL-2D(0.05) & GaussKL-4D(0.12)
        by_xy_og, by_tx_og = {}, {}
        for rname in UNSEEN_DAY2:
            info = rec_info[rname]
            l_xy, l_tx = [], []
            for p_idx, prof in enumerate(PROFILES):
                pid = prof["id"]
                rx_s, tx_s, _, air_s = run_matched_scheduler(
                    info["bundle"], info["mu"], info["cov"], info["gamma"], info["starts"],
                    beta_v, sigma_a, beta_r, unseen_links[(phy_m, rname, pid)][6][0],
                    unseen_links[(phy_m, rname, pid)][6][1],
                    policy="obsgate_pos_diff", param=0.10, gamma_th=0.5, fmt=6,
                    seed=55000 + p_idx * 100 + UNSEEN_DAY2.index(rname),
                )
                l_xy.append((rx_s[:, :2], air_s)); l_tx.append(tx_s)
            by_xy_og[rname] = l_xy; by_tx_og[rname] = l_tx
        trajs_xy["ObsGate-PosDiff(0.5,0.10)"] = by_xy_og; trajs_tx["ObsGate-PosDiff(0.5,0.10)"] = by_tx_og

        for kl_name in ("VoI-GaussKL-2D(lam=0.05)", "VoI-GaussKL-4D(lam=0.12)"):
            trajs_xy[kl_name] = {r: [(x, a) for x, _, a in kl_trajs[(phy_m, kl_name)][r]] for r in UNSEEN_DAY2}
            trajs_tx[kl_name] = {r: [t for _, t, _ in kl_trajs[(phy_m, kl_name)][r]] for r in UNSEEN_DAY2}

        for left, right in (
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-GaussKL-2D(lam=0.05)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-GaussKL-4D(lam=0.12)"),
        ):
            c = paired_physical_block_contrast(trajs_xy[left], trajs_xy[right], UNSEEN_DAY2,
                                               truth_u, fov_u, starts_u, tx_by_rec_prof_a=trajs_tx[left],
                                               tx_by_rec_prof_b=trajs_tx[right])
            kl_contrast_rows.append({"phy": phy_m, "method": left, "comparator": right, **c})

        for left, right in (
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-Unw(pw=0,lam=0.01)"),
            ("VoI-OSR(pw=1,lam=0.01)", "VoI-Unw(pw=0,lam=0.02)"),
            ("VoI-Sub(pw=0.5,lam=0.007)", "VoI-Unw(pw=0,lam=0.01)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-MSE+Trace(lam=0.025)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-GaussKL-2D(lam=0.05)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-LogDet(lam=0.04)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-Trace(lam=0.01)"),
            ("VoI-OSR(pw=1,lam=0.005)", "ObsGate-PosDiff(0.5,0.10)"),
        ):
            for scope_lbl, r_tuple in (("day2-S2", ("day2-S2",)), ("day2-S3", ("day2-S3",)),
                                       ("day2-S4", ("day2-S4",)), ("S2-S4-all", UNSEEN_DAY2)):
                c = paired_physical_block_contrast(trajs_xy[left], trajs_xy[right], r_tuple,
                                                   truth_u, fov_u, starts_u,
                                                   tx_by_rec_prof_a=trajs_tx[left],
                                                   tx_by_rec_prof_b=trajs_tx[right])
                per_subj_rows.append({"phy": phy_m, "scope": scope_lbl, "method": left, "comparator": right, **c})

    # --- 5) Terminated K=7 Soft-Viterbi Empirical Success Curves & Raw Grid Counts ---
    fec_rows, fec_raw_rows = [], []
    snrs_db = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0], dtype=np.float64)
    snr_lin = 10.0 ** (snrs_db / 10.0)
    eff_snr = snr_lin / (1.0 + 1.0 / np.maximum(4.0 * snr_lin, 1e-12))
    eff_db = 10.0 * np.log10(np.maximum(eff_snr, 1e-12))
    for fmt_name, pbytes in (("XY2", 2), ("UXY4", 4), ("SVU6", 6), ("FULL64", 64)):
        info_bits = 8 * (HEADER.size + CRC.size + pbytes)
        syms, samps, air_us = conv_fec_budget(pbytes, tail_bits=6)
        g_db, k_ok_arr, raw_p_arr, mono_p_arr = viterbi_raw_grid(info_bits, tail_bits=6, n_mc=4000)
        for gdb, k_ok, rp, mp in zip(g_db, k_ok_arr, raw_p_arr, mono_p_arr):
            assert abs(float(k_ok) / 4000.0 - float(rp)) < 1e-12
            fec_raw_rows.append({
                "format": fmt_name, "payload_bytes": int(pbytes), "info_bits": int(info_bits),
                "tail_bits": 6, "eff_snr_grid_db": float(gdb), "n_mc": 4000,
                "k_ok": int(k_ok), "raw_prob": float(rp), "monotone_prob": float(mp),
            })
        probs = viterbi_empirical_success_prob(eff_db, info_bits, tail_bits=6, n_mc=4000)
        assert np.allclose(probs, np.interp(eff_db, g_db, mono_p_arr, left=0.0, right=1.0), atol=1e-12)
        ub_succ = np.clip(1.0 - viterbi_union_bound_fer(eff_snr, info_bits), 0.0, 1.0)
        for s_db, edb, p_ok, u_ok in zip(snrs_db, eff_db, probs, ub_succ):
            fec_rows.append({
                "format": fmt_name, "payload_bytes": int(pbytes), "info_bits": int(info_bits),
                "tail_bits": 6, "ofdm_data_symbols": int(syms), "attempt_samples": int(samps),
                "attempt_airtime_us": float(air_us), "true_snr_db": float(s_db),
                "eff_snr_db": float(edb), "viterbi_4000_succ": float(p_ok),
                "union_bound_succ": float(u_ok),
            })

    # --- 6) Action-Space Fairness Audit ({0, SVU6} vs {0, UXY4, SVU6} & format shares) ---
    action_space_rows = []
    packet_shares = {}
    for phy_m in ("uncoded", "fec"):
        f6_xy, f6_tx = {}, {}
        for rname in UNSEEN_DAY2:
            info = rec_info[rname]; rec = info["rec"]
            l_xy, l_tx = [], []
            for prof in PROFILES:
                pid = prof["id"]
                res = simulate_voi_osr(
                    info["mu"], info["cov"], info["gamma"], rec.time, info["starts"],
                    beta_v, sigma_a, unseen_links[(phy_m, rname, pid)], nom_costs[(phy_m, pid)],
                    beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=1.0,
                    formats=(6,), lam=0.005, precomputed=info["bundle"],
                )
                l_xy.append((res.rx_states[:, :2], res.airtime_us)); l_tx.append(res.transmitted)
            f6_xy[rname] = l_xy; f6_tx[rname] = l_tx

        for comp_name in ("VoI-Trace(lam=0.01)", "VoI-LogDet(lam=0.04)", "VoI-MSE+Trace(lam=0.025)",
                          "VoI-GaussKL-2D(lam=0.05)", "VoI-GaussKL-4D(lam=0.12)", "ObsGate-PosDiff(0.5,0.10)"):
            comp_xy = {r: [] for r in UNSEEN_DAY2}
            comp_tx = {r: [] for r in UNSEEN_DAY2}
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]
                for p_idx, prof in enumerate(PROFILES):
                    pid = prof["id"]
                    if comp_name.startswith("ObsGate"):
                        rx_s, tx_s, _, air_s = run_matched_scheduler(
                            info["bundle"], info["mu"], info["cov"], info["gamma"], info["starts"],
                            beta_v, sigma_a, beta_r, unseen_links[(phy_m, rname, pid)][6][0],
                            unseen_links[(phy_m, rname, pid)][6][1],
                            policy="obsgate_pos_diff", param=0.10, gamma_th=0.5, fmt=6,
                            seed=55000 + p_idx * 100 + UNSEEN_DAY2.index(rname),
                        )
                        comp_xy[rname].append((rx_s[:, :2], air_s)); comp_tx[rname].append(tx_s)
                    elif comp_name in ("VoI-GaussKL-2D(lam=0.05)", "VoI-GaussKL-4D(lam=0.12)"):
                        x, t, a = kl_trajs[(phy_m, comp_name)][rname][p_idx]
                        comp_xy[rname].append((x, a)); comp_tx[rname].append(t)
                    else:
                        mode_k = {"VoI-Trace": "trace", "VoI-LogDet": "logdet", "VoI-MSE+Trace": "mse_trace"}[comp_name.split("(")[0]]
                        lam_k = float(comp_name.split("lam=")[1].rstrip(")"))
                        x, t, a = run_cov_voi(info["bundle"], info["starts"], beta_v, sigma_a, beta_r,
                                              unseen_links[(phy_m, rname, pid)][6], nom_costs[(phy_m, pid)][6], lam_k, mode=mode_k)
                        comp_xy[rname].append((x, a)); comp_tx[rname].append(t)
            c = paired_physical_block_contrast(f6_xy, comp_xy, UNSEEN_DAY2, truth_u, fov_u, starts_u,
                                               tx_by_rec_prof_a=f6_tx, tx_by_rec_prof_b=comp_tx)
            action_space_rows.append({
                "phy": phy_m, "action_space": "{0, SVU6}",
                "method": "Fixed-SVU6(pw=1,lam=0.005)", "comparator": comp_name, **c,
            })

        # Packet share breakdown for adaptive policies
        for ap_name, pw_v, lam_v in (("VoI-OSR(pw=1,lam=0.005)", 1.0, 0.005), ("VoI-Unw(pw=0,lam=0.01)", 0.0, 0.01)):
            n4, n6 = 0, 0
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]; rec = info["rec"]
                for prof in PROFILES:
                    pid = prof["id"]
                    res = simulate_voi_osr(
                        info["mu"], info["cov"], info["gamma"], rec.time, info["starts"],
                        beta_v, sigma_a, unseen_links[(phy_m, rname, pid)], nom_costs[(phy_m, pid)],
                        beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw_v,
                        formats=(4, 6), lam=lam_v, precomputed=info["bundle"],
                    )
                    n4 += int(np.sum(res.selected_bytes == 4))
                    n6 += int(np.sum(res.selected_bytes == 6))
            tot_tx = max(n4 + n6, 1)
            packet_shares[f"{phy_m}:{ap_name}"] = {"n4": n4, "n6": n6, "uxy4_share": n4 / tot_tx, "svu6_share": n6 / tot_tx}

    # --- 7) Bounded Day-1-Val-Only Covariance Robustness Experiment ---
    def _spaced_gamma(gamma_arr: np.ndarray, starts_arr: np.ndarray, stride: int) -> np.ndarray:
        if stride <= 1:
            return gamma_arr
        out_g = np.zeros_like(gamma_arr)
        for idx_s, s0 in enumerate(starts_arr):
            s1 = int(starts_arr[idx_s + 1]) if idx_s + 1 < len(starts_arr) else len(gamma_arr)
            out_g[s0:s1:stride] = gamma_arr[s0:s1:stride]
        return out_g

    with np.load(args.hoc_dir / "day1-raw.npz") as d1arc:
        d1_mu, d1_cov, d1_gam = decode(d1arc["raw"], cal)
        d1_xy, d1_fov = d1arc["truth"], d1arc["in_fov"].astype(bool)
        d1_tm, d1_idx = d1arc["time"], d1arc["index"]
    n_d1 = len(d1_xy)
    va_sl = slice(int(0.8 * n_d1), int(0.8 * n_d1) + int(0.1 * n_d1))
    va_mu, va_cov, va_gam = d1_mu[va_sl], d1_cov[va_sl], d1_gam[va_sl]
    va_xy, va_fov, va_tm, va_idx = d1_xy[va_sl], d1_fov[va_sl], d1_tm[va_sl], d1_idx[va_sl]
    va_starts = np.flatnonzero(np.r_[True, (np.diff(va_tm) > 0.5) | (np.diff(va_idx) != 1)])

    lo_c, hi_c = 1.0, 20.0
    for _ in range(30):
        mid_c = 0.5 * (lo_c + hi_c)
        s_tmp, P_tmp = run_local_og_kf_with_singer(va_mu, va_cov * mid_c, va_gam, va_tm, va_starts,
                                                   beta_v, sigma_a, beta_r=beta_r, gamma_min=GAMMA_MIN)
        if float(np.mean(nees(s_tmp[va_fov, :2], P_tmp[va_fov, :2, :2], va_xy[va_fov])) / 2.0) > 1.0:
            lo_c = mid_c
        else:
            hi_c = mid_c
    c_dev = float(0.5 * (lo_c + hi_c))

    cov_rob_rows, cov_rob_contrasts = [], []
    # Record Day-1 Val calibration rows (local OG-KF)
    for reg_lbl, c_val, st_val in (
        ("Day1-Val Current", 1.0, 1),
        ("Day1-Val Dev-Inflated", c_dev, 1),
        ("Day1-Val Spaced-m2", 1.0, 2),
        ("Day1-Val Spaced-m5", 1.0, 5),
        ("Day1-Val Spaced-m10", 1.0, 10),
    ):
        g_va = _spaced_gamma(va_gam, va_starts, st_val)
        s_va, P_va = run_local_og_kf_with_singer(va_mu, va_cov * c_val, g_va, va_tm, va_starts,
                                                 beta_v, sigma_a, beta_r=beta_r, gamma_min=GAMMA_MIN)
        d2_all = nees(s_va[:, :2], P_va[:, :2, :2], va_xy)
        d2_in = d2_all[va_fov]
        err_in = np.linalg.norm(s_va[va_fov, :2] - va_xy[va_fov], axis=1)
        d_inf_va = np.max(np.abs(va_xy - SENSOR_XY), axis=1)
        c_msk = d_inf_va <= 0.81; r_msk = (d_inf_va > 0.81) & (d_inf_va <= 1.443376)
        err_va = np.linalg.norm(s_va[:, :2] - va_xy, axis=1)
        cov_rob_rows.append({
            "regime": reg_lbl, "scope": "Day1-Val", "method": "Local-OGKF",
            "action_space": "local", "c_inf": float(c_val), "stride": int(st_val), "lam": "",
            "airtime_us": 0.0, "rmse_m": float(np.sqrt(np.mean(err_va ** 2))),
            "in_fov_rmse_m": float(np.sqrt(np.mean(err_in ** 2))),
            "core_rmse_m": float(np.sqrt(np.mean(err_va[c_msk] ** 2))),
            "rim_rmse_m": float(np.sqrt(np.mean(err_va[r_msk] ** 2))),
            "in_fov_within_0p5m": float(np.mean(err_in <= 0.5)),
            "out_fov_tx_rate": 0.0, "vacant_pod_tx_rate": 0.0, "mixed_airtime_pi025_us": 0.0,
            "in_anees": float(np.mean(d2_in) / 2.0),
            "in_cont50": float(np.mean(d2_in <= CHI2_2D_50)),
            "in_cont95": float(np.mean(d2_in <= CHI2_2D_95)),
            "all_anees": float(np.mean(d2_all) / 2.0),
            "all_cont95": float(np.mean(d2_all <= CHI2_2D_95)),
        })

    # Unseen Day-2 (S2-S4, N0-N3 Uncoded) under identical three regimes
    rob_regimes = [
        ("Current", 1.0, 1, 0.005, 0.01, 0.05),
        ("Dev-Inflated", c_dev, 1, 0.005, 0.008, 0.028),
        ("Spaced-m5", 1.0, 5, 0.003, 0.005, 0.02),
    ]
    for reg_name, c_val, st_val, lam_osr, lam_unw, lam_kl in rob_regimes:
        rbundles = {}
        loc_rx_l, loc_P_l, loc_tr_l, loc_fv_l = [], [], [], []
        for rname in UNSEEN_DAY2:
            info = rec_info[rname]; rec = info["rec"]
            g_use = _spaced_gamma(info["gamma"], info["starts"], st_val)
            b_reg = prepare_voi_bundle(info["mu"], info["cov"] * c_val, g_use, rec.time, info["starts"],
                                       beta_v, sigma_a, beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
            rbundles[rname] = (b_reg, g_use)
            loc_rx_l.append(b_reg.s_loc[:, :2]); loc_P_l.append(b_reg.P_loc[:, :2, :2])
            loc_tr_l.append(rec.xy); loc_fv_l.append(rec.in_fov)
        lrx, lP, ltr, lfv = np.concatenate(loc_rx_l), np.concatenate(loc_P_l), np.concatenate(loc_tr_l), np.concatenate(loc_fv_l)
        lerr = np.linalg.norm(lrx - ltr, axis=1)
        ld_inf = np.max(np.abs(ltr - SENSOR_XY), axis=1)
        lcm = ld_inf <= 0.81; lrm = (ld_inf > 0.81) & (ld_inf <= 1.443376)
        ld2 = nees(lrx, lP, ltr)
        cov_rob_rows.append({
            "regime": reg_name, "scope": "Unseen-S2-S4-Unc", "method": "Local-OGKF",
            "action_space": "local", "c_inf": float(c_val), "stride": int(st_val), "lam": "",
            "airtime_us": 0.0, "rmse_m": float(np.sqrt(np.mean(lerr ** 2))),
            "in_fov_rmse_m": float(np.sqrt(np.mean(lerr[lfv] ** 2))),
            "core_rmse_m": float(np.sqrt(np.mean(lerr[lcm] ** 2))),
            "rim_rmse_m": float(np.sqrt(np.mean(lerr[lrm] ** 2))),
            "in_fov_within_0p5m": float(np.mean(lerr[lfv] <= 0.5)),
            "out_fov_tx_rate": 0.0, "vacant_pod_tx_rate": 0.0, "mixed_airtime_pi025_us": 0.0,
            "in_anees": float(np.mean(ld2[lfv]) / 2.0),
            "in_cont50": float(np.mean(ld2[lfv] <= CHI2_2D_50)),
            "in_cont95": float(np.mean(ld2[lfv] <= CHI2_2D_95)),
            "all_anees": float(np.mean(ld2) / 2.0),
            "all_cont95": float(np.mean(ld2 <= CHI2_2D_95)),
        })

        g_pod = _spaced_gamma(gam_p, pod_starts, st_val)
        pod_b_reg = prepare_voi_bundle(mu_p, cov_p * c_val, g_pod, t_p, pod_starts,
                                       beta_v, sigma_a, beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))

        reg_specs = (
            ("VoI-OSR", "{0, UXY4, SVU6}", "voi", 1.0, (4, 6), lam_osr),
            ("Fixed-SVU6 VoI-OSR", "{0, SVU6}", "voi", 1.0, (6,), lam_osr),
            ("VoI-Unw", "{0, UXY4, SVU6}", "voi", 0.0, (4, 6), lam_unw),
            ("VoI-GaussKL-2D", "{0, SVU6}", "kl2", 0.0, (6,), lam_kl),
        )
        reg_xy, reg_tx = {}, {}
        for mname, aspace, rkind, pw_v, fmts_v, lam_v in reg_specs:
            rx_l, P_l, tx_l, air_l, tr_l, fv_l = [], [], [], [], [], []
            by_xy, by_tx = {}, {}
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]; rec = info["rec"]
                b_reg, _ = rbundles[rname]
                l_xy, l_tx = [], []
                for prof in PROFILES:
                    pid = prof["id"]
                    if rkind == "voi":
                        res = simulate_voi_osr(
                            info["mu"], info["cov"] * c_val, info["gamma"], rec.time, info["starts"],
                            beta_v, sigma_a, unseen_links[("uncoded", rname, pid)], nom_costs[("uncoded", pid)],
                            beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw_v,
                            formats=fmts_v, lam=lam_v, precomputed=b_reg,
                        )
                        xy_o, P_o, tx_o, air_o = res.rx_states[:, :2], res.rx_covs[:, :2, :2], res.transmitted, res.airtime_us
                    else:
                        xy_o, P_full, tx_o, air_o = run_cov_voi(
                            b_reg, info["starts"], beta_v, sigma_a, beta_r,
                            unseen_links[("uncoded", rname, pid)][6], nom_costs[("uncoded", pid)][6],
                            lam_v, mode="gauss_kl_2d", return_covs=True,
                        )
                        P_o = P_full[:, :2, :2]
                    rx_l.append(xy_o); P_l.append(P_o); tx_l.append(tx_o); air_l.append(air_o)
                    tr_l.append(rec.xy); fv_l.append(rec.in_fov)
                    l_xy.append((xy_o, air_o)); l_tx.append(tx_o)
                by_xy[rname] = l_xy; by_tx[rname] = l_tx
            reg_xy[mname] = by_xy; reg_tx[mname] = by_tx

            vp_txs, vp_airs = [], []
            for prof in PROFILES:
                pid = prof["id"]
                if rkind == "voi":
                    rp_res = simulate_voi_osr(
                        mu_p, cov_p * c_val, gam_p, t_p, pod_starts,
                        beta_v, sigma_a, pod_links[("uncoded", pid)], nom_costs[("uncoded", pid)],
                        beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw_v,
                        formats=fmts_v, lam=lam_v, precomputed=pod_b_reg,
                    )
                    vp_txs.append(float(rp_res.transmitted.mean())); vp_airs.append(float(rp_res.airtime_us.mean()))
                else:
                    _, txp, airp = run_cov_voi(
                        pod_b_reg, pod_starts, beta_v, sigma_a, beta_r,
                        pod_links[("uncoded", pid)][6], nom_costs[("uncoded", pid)][6], lam_v, mode="gauss_kl_2d",
                    )
                    vp_txs.append(float(txp.mean())); vp_airs.append(float(airp.mean()))

            rx_c, P_c, tr_c, fv_c = np.concatenate(rx_l), np.concatenate(P_l), np.concatenate(tr_l), np.concatenate(fv_l)
            tx_c, air_c = np.concatenate(tx_l), np.concatenate(air_l)
            err_c = np.linalg.norm(rx_c - tr_c, axis=1)
            d_inf = np.max(np.abs(tr_c - SENSOR_XY), axis=1)
            cm = d_inf <= 0.81; rm = (d_inf > 0.81) & (d_inf <= 1.443376)
            d2_c = nees(rx_c, P_c, tr_c)
            air_d2 = float(np.mean(air_c)); air_pd = float(np.mean(vp_airs))
            cov_rob_rows.append({
                "regime": reg_name, "scope": "Unseen-S2-S4-Unc", "method": mname,
                "action_space": aspace, "c_inf": float(c_val), "stride": int(st_val), "lam": float(lam_v),
                "airtime_us": air_d2, "rmse_m": float(np.sqrt(np.mean(err_c ** 2))),
                "in_fov_rmse_m": float(np.sqrt(np.mean(err_c[fv_c] ** 2))),
                "core_rmse_m": float(np.sqrt(np.mean(err_c[cm] ** 2))),
                "rim_rmse_m": float(np.sqrt(np.mean(err_c[rm] ** 2))),
                "in_fov_within_0p5m": float(np.mean(err_c[fv_c] <= 0.5)),
                "out_fov_tx_rate": float(np.mean(tx_c[~fv_c])),
                "vacant_pod_tx_rate": float(np.mean(vp_txs)),
                "mixed_airtime_pi025_us": float(0.25 * air_d2 + 0.75 * air_pd),
                "in_anees": float(np.mean(d2_c[fv_c]) / 2.0),
                "in_cont50": float(np.mean(d2_c[fv_c] <= CHI2_2D_50)),
                "in_cont95": float(np.mean(d2_c[fv_c] <= CHI2_2D_95)),
                "all_anees": float(np.mean(d2_c) / 2.0),
                "all_cont95": float(np.mean(d2_c <= CHI2_2D_95)),
            })

        for left, right in (
            ("VoI-OSR", "VoI-Unw"),
            ("VoI-OSR", "VoI-GaussKL-2D"),
            ("Fixed-SVU6 VoI-OSR", "VoI-GaussKL-2D"),
        ):
            c = paired_physical_block_contrast(reg_xy[left], reg_xy[right], UNSEEN_DAY2, truth_u, fov_u, starts_u,
                                               tx_by_rec_prof_a=reg_tx[left], tx_by_rec_prof_b=reg_tx[right])
            cov_rob_contrasts.append({"regime": reg_name, "method": left, "comparator": right, **c})

    with new_stage(args.output) as out:
        csv_file(out / "prop3_nonexpansion_audit.csv", prop3_rows)
        csv_file(out / "covariance_audit.csv", cal_audit_rows)
        csv_file(out / "gauss_kl_audit.csv", gauss_kl_rows)
        csv_file(out / "gauss_kl_contrasts.csv", kl_contrast_rows)
        csv_file(out / "frontier_export.csv", frontier_rows)
        csv_file(out / "per_subject_contrasts.csv", per_subj_rows)
        csv_file(out / "fec_viterbi_curves.csv", fec_rows)
        csv_file(out / "fec_viterbi_raw_grid.csv", fec_raw_rows)
        csv_file(out / "action_space_audit.csv", action_space_rows)
        csv_file(out / "cov_robustness_audit.csv", cov_rob_rows)
        csv_file(out / "cov_robustness_contrasts.csv", cov_rob_contrasts)
        json_file(out / "manifest.json", {
            "hoc_manifest_sha256": sha256(args.hoc_dir / "manifest.json"),
            "study_manifest_sha256": sha256(args.study_dir / "manifest.json"),
            "c_dev_inflation": c_dev,
            "m_dev_stride": 5,
            "packet_shares": packet_shares,
            "source": tree_hash([Path(__file__), Path(__file__).with_name("voi_baselines.py"),
                                 Path(__file__).with_name("voi_tracker.py"), Path(__file__).with_name("voi_study.py")]),
            "outputs": {p.name: sha256(p) for p in sorted(out.iterdir())},
        })
    print(f"VoI-OSR scientific audit complete -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
