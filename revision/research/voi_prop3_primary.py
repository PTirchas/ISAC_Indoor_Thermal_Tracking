"""Primary-policy Proposition 3 innovation non-expansion audit (v11).

Matches voi_study.py exactly: passes the local neural (mu, cov, gamma) into
simulate_voi_osr() for scheduling decisions while evaluating the receiver-side
non-expansion criterion psi_k = (1 - gam4) * ||nu||^2_{S^{-1}} on the decoded
UXY4 wire payload (mu4, cov4, gam4) = bundle.wire4.

Preserves all frozen upstream artifacts (v1, v5, v6-audit, v7-ogkf,
v8-gates-loso, v8-multiseed, v9-controls, v10-matched-gates).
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
from research.voi_audit import _channel_slice, _local_prop3_audit, _psi_step_stats
from research.voi_baselines import conv_fec_route
from research.voi_hoc import Calibration, decode
from research.voi_study import GAMMA_MIN, UNSEEN_DAY2, nominal_expected_costs
from research.voi_tracker import (
    fast_predict,
    prepare_voi_bundle,
    simulate_voi_osr,
    stationary_covariance,
    workspace_reversion_rate,
)


def _remote_uxy4_primary_audit(
    mu: np.ndarray,
    cov: np.ndarray,
    gamma: np.ndarray,
    time: np.ndarray,
    bundle,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
    link: dict[int, tuple[np.ndarray, np.ndarray]],
    exp_cost: dict[int, tuple[float, float]],
    *,
    formats: tuple[int, ...],
    lam: float,
    pw: float,
) -> tuple[list[float], list[bool], float]:
    # Scheduling uses primary local neural (mu, cov, gamma), matching voi_study.py
    res = simulate_voi_osr(
        mu, cov, gamma, time, starts, beta_v, sigma_a,
        link, exp_cost, beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=pw,
        formats=formats, lam=lam, precomputed=bundle,
    )
    mu4, cov4, gam4 = bundle.wire4
    F_all, Q_all = bundle.F_all, bundle.Q_all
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
                s_pred, P_pred = fast_predict(
                    res.rx_states[k - 1], res.rx_covs[k - 1], F_all[k], Q_all[k], r0=SENSOR_XY,
                )
            g = min(max(float(gam4[k]), 0.0), 1.0)
            if g > 0.0:
                psi, exp = _psi_step_stats(s_pred, P_pred, mu4[k], cov4[k], g, res.rx_covs[k])
                psis.append(psi)
                exps.append(exp)
    max_eig = max(float(np.max(np.linalg.eigvalsh(0.5 * (P + P.T)))) for P in res.rx_covs)
    return psis, exps, max_eig


def _summarize(regime: str, phy: str, ps: list[float], ex: list[bool], mx: float) -> dict:
    pa = np.asarray(ps, dtype=np.float64)
    return {
        "regime": regime,
        "phy": phy,
        "n_updates": int(len(pa)),
        "psi_median": float(np.median(pa)),
        "psi_p95": float(np.quantile(pa, 0.95)),
        "psi_max": float(np.max(pa)),
        "violations_psi_gt_1": int(np.sum(pa > 1.0 + 1e-12)),
        "violation_rate": float(np.mean(pa > 1.0 + 1e-12)),
        "actual_cov_expansions": int(sum(ex)),
        "actual_expansion_rate": float(np.mean(ex)),
        "max_eig_P": float(mx),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("hoc_dir", type=Path)
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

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
        bundle = prepare_voi_bundle(
            mu_h, cov_h, gam_h, rec.time, starts, beta_v, sigma_a,
            beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6),
        )
        rec_info[rname] = {
            "rec": rec, "starts": starts, "mu": mu_h, "cov": cov_h, "gamma": gam_h,
            "radio": radio, "bundle": bundle,
        }

    nom_costs, unseen_links = {}, {}
    for phy_m in ("uncoded", "fec"):
        fec = (phy_m == "fec")
        for p_idx, prof in enumerate(PROFILES):
            pid = prof["id"]
            nom_costs[(phy_m, pid)] = nominal_expected_costs(prof["snr_db"], prof["jitter_db"], prof["erasure"], (4, 6), fec=fec)
            for rname in UNSEEN_DAY2:
                ch1 = _channel_slice(rec_info[rname]["radio"], p_idx)
                if fec:
                    d4, s4, _ = conv_fec_route(ch1, 4, retry=True)
                    d6, s6, _ = conv_fec_route(ch1, 6, retry=True)
                    unseen_links[(phy_m, rname, pid)] = {4: (d4[:, 0], s4[:, 0] / 20.0), 6: (d6[:, 0], s6[:, 0] / 20.0)}
                else:
                    r4, r6 = route_link(ch1, 4, retry=True), route_link(ch1, 6, retry=True)
                    unseen_links[(phy_m, rname, pid)] = {
                        4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                        6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0),
                    }

    prop3_rows = []
    local_all_ps, local_all_ex, local_all_mx = [], [], 0.0
    local_un_ps, local_un_ex, local_un_mx = [], [], 0.0
    for rname in DAY2:
        info = rec_info[rname]
        ps, ex, mx = _local_prop3_audit(
            info["mu"], info["cov"], info["gamma"], info["rec"].time,
            info["starts"], beta_v, sigma_a, beta_r,
        )
        assert sum(p > 1.0 + 1e-12 for p in ps) == sum(ex)
        prop3_rows.append(_summarize(f"Local-OGKF ({rname})", "local", ps, ex, mx))
        local_all_ps.extend(ps); local_all_ex.extend(ex); local_all_mx = max(local_all_mx, mx)
        if rname in UNSEEN_DAY2:
            local_un_ps.extend(ps); local_un_ex.extend(ex); local_un_mx = max(local_un_mx, mx)
    prop3_rows.append(_summarize("Local-OGKF (Unseen S2-S4)", "local", local_un_ps, local_un_ex, local_un_mx))
    prop3_rows.append(_summarize("Local-OGKF (Pooled S1-S4)", "local", local_all_ps, local_all_ex, local_all_mx))

    for phy_m in ("uncoded", "fec"):
        for rname_lbl, fmts in (
            ("Remote-VoI-OSR-UXY4 (S2-S4, N0-N3)", (4, 6)),
            ("Remote-Fixed-UXY4 (S2-S4, N0-N3)", (4,)),
        ):
            ps_l, ex_l, mx_l = [], [], 0.0
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]
                for prof in PROFILES:
                    pid = prof["id"]
                    ps, ex, mx = _remote_uxy4_primary_audit(
                        info["mu"], info["cov"], info["gamma"], info["rec"].time,
                        info["bundle"], info["starts"], beta_v, sigma_a, beta_r,
                        unseen_links[(phy_m, rname, pid)], nom_costs[(phy_m, pid)],
                        formats=fmts, lam=0.005, pw=1.0,
                    )
                    assert sum(p > 1.0 + 1e-12 for p in ps) == sum(ex), f"iff mismatch: {rname_lbl}/{phy_m}/{rname}"
                    ps_l.extend(ps); ex_l.extend(ex); mx_l = max(mx_l, mx)
            row = _summarize(rname_lbl, phy_m, ps_l, ex_l, mx_l)
            prop3_rows.append(row)
            print(f"  {rname_lbl:36s} {phy_m:7s}: {row['violations_psi_gt_1']}/{row['n_updates']} "
                  f"({row['violation_rate']*100:.2f}%) max_psi={row['psi_max']:.2f} max_eig={row['max_eig_P']:.3f}")

    with new_stage(args.output) as stage:
        csv_file(stage / "prop3_nonexpansion_audit.csv", prop3_rows)
        json_file(stage / "manifest.json", {
            "version": "voi-osr-v11-prop3-primary",
            "script_sha256": sha256(Path(__file__)),
            "note": "Primary-policy Prop. 3 audit: local neural (mu, cov, gamma) into simulate_voi_osr; decoded wire4 into psi_k",
            "outputs": {"prop3_nonexpansion_audit.csv": sha256(stage / "prop3_nonexpansion_audit.csv")},
        })
    print(f"Wrote verified v11 primary Prop. 3 audit to {args.output}")


if __name__ == "__main__":
    main()
