"""Matched remote+local gate audit, diagnostic scalars, and pilot-loss audit (v10).

Eliminates the Table VI remote-UXY4 gating confound by matching packed UXY4
payloads to each local gate rule, compares all rows against the unified v5
OG-KF anchors (VoI-OSR lam=0.005, VoI-GaussKL-2D lam=0.05), traces exact
constant-center out-of-FOV RMSE and Day-1/Day-2 walking speeds, and records a
fixed-seed 200,000-trial 4-pilot LS Gray QPSK effective-SNR penalty audit.

Preserves all frozen upstream artifacts (v1, v5, v6-audit, v7-ogkf,
v8-gates-loso, v8-multiseed, v9-controls) and writes only to args.output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import norm

from checks.io_utils import load_json
from jispin.io import csv_file, json_file, new_stage, sha256
from jispin.phy import complex_normal, route_link
from research.faulkner_benchmark import DAY2
from research.faulkner_data import SENSOR_XY, recordings
from research.faulkner_hybrid_transport import PROFILES, coordinate_bytes, coordinates, flat_channel
from research.voi_audit import _channel_slice
from research.voi_baselines import run_cov_voi
from research.voi_hoc import Calibration, decode
from research.voi_nokf_and_sctracker import _eval_zoh
from research.voi_study import (
    GAMMA_MIN,
    UNSEEN_DAY2,
    nominal_expected_costs,
    paired_physical_block_contrast,
)
from research.voi_tracker import (
    COV_SIGMA_MAX,
    COV_SIGMA_MIN,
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

CHI2_2D_95 = 5.991464547107979
CORE_HALF_WIDTH = 0.81
RIM_HALF_WIDTH = 1.443376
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


def _cov_clip_fraction(covs: np.ndarray) -> float:
    sym = 0.5 * (covs + np.swapaxes(covs, -1, -2))
    vals = np.linalg.eigvalsh(sym)
    stds = np.sqrt(np.maximum(vals, 0.0))
    clipped = np.any((stds < COV_SIGMA_MIN) | (stds > COV_SIGMA_MAX), axis=1)
    return float(clipped.mean())


def _build_matched_bundle(
    mu: np.ndarray,
    cov: np.ndarray,
    gamma: np.ndarray,
    time: np.ndarray,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
    gate: str,
) -> tuple[VoIBundle, float]:
    """Run local filter AND construct matched remote UXY4 payload."""
    n = len(mu)
    F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r)
    states = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    cov_wire = cov.copy()
    gam_wire = np.clip(gamma, 0.0, 1.0).copy()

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
        Rk = cov[k]
        if gate == "OG-KF":
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], Rk, g, gamma_min=GAMMA_MIN)
            cov_wire[k] = Rk
            gam_wire[k] = g
        elif gate == "NoGate":
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], Rk, 1.0)
            cov_wire[k] = Rk
            gam_wire[k] = 1.0
        elif gate == "HardGate":
            gw = 1.0 if g >= 0.5 else 0.0
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], Rk, gw)
            cov_wire[k] = Rk
            gam_wire[k] = gw
        elif gate == "NoiseScale-Inv":
            R_eff = Rk / max(g * g, 1e-3)
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], R_eff, 1.0)
            cov_wire[k] = R_eff
            gam_wire[k] = 1.0
        elif gate == "SCTracker-Mult":
            R_eff = max(1.0 - g * g, 1e-2) * Rk
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], R_eff, 1.0)
            cov_wire[k] = R_eff
            gam_wire[k] = 1.0
        elif gate == "InnovGate":
            nu = mu[k] - s_pred[:2]
            S = P_pred[:2, :2] + Rk
            d2 = float(nu @ np.linalg.solve(S, nu))
            gw = 1.0 if d2 <= CHI2_2D_95 else 0.0
            states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], Rk, gw)
            cov_wire[k] = Rk
            gam_wire[k] = gw
        else:
            raise ValueError(f"Unknown gate: {gate}")

    clip_frac = _cov_clip_fraction(cov_wire)
    p4 = pack_uxy4(mu, cov_wire, gam_wire)
    _, w4 = serialize(p4, time, node=1, mode=4)
    wire4 = unpack_uxy4(w4)
    p6 = pack_svu6(states, Ps, gamma)
    _, w6 = serialize(p6, time, node=1, mode=6)
    wire6 = unpack_svu6(w6)
    return VoIBundle(states, Ps, wire4, wire6, F_all, Q_all), clip_frac


def _eval_gate(
    rec_info: dict, pod_info: dict, nom_costs: dict,
    beta_v: float, sigma_a: float, beta_r: float,
    gate: str, kind: str, lam: float, pw: float,
):
    by_rp, tx_by_rp = {}, {}
    errs, txs, airs, fvs, cms, rms = [], [], [], [], [], []
    uxy4_cnt, total_tx = 0, 0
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
                uxy4_cnt += int(np.sum(res.selected_bytes == 4))
                total_tx += int(np.sum(tx_s))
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
    uxy4_frac = (uxy4_cnt / total_tx) if total_tx > 0 else 0.0
    metrics = {
        "param_name": "lam",
        "param_val": float(lam),
        "airtime_us": occ_air,
        "tx_rate": float(tx_all.mean()),
        "uxy4_tx_frac": float(uxy4_frac),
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


def _pooled_median_bootstrap_ci(
    rpa, rpb, rec_names, truth_by_rec, fov_by_rec, starts_by_rec,
    n_boot: int = 4000, seed: int = 202604,
) -> tuple[float, float, float]:
    """Paired physical 10 s block bootstrap CI for the difference of capture-pooled in-FOV medians."""
    ea_blocks: list[np.ndarray] = []
    eb_blocks: list[np.ndarray] = []
    block_med_diffs: list[float] = []
    for rname in rec_names:
        truth = truth_by_rec[rname]
        fov = fov_by_rec[rname]
        st = starts_by_rec[rname]
        n_rec = len(truth)
        errs_a = [np.linalg.norm(rx - truth, axis=1) for rx, _ in rpa[rname]]
        errs_b = [np.linalg.norm(rx - truth, axis=1) for rx, _ in rpb[rname]]
        for s_idx, e_idx in zip(st, np.r_[st[1:], n_rec], strict=True):
            for i in range(s_idx, e_idx, 100):
                sl = slice(i, min(i + 100, e_idx))
                fov_sl = fov[sl]
                if fov_sl.any():
                    ba = np.concatenate([ea[sl][fov_sl] for ea in errs_a])
                    bb = np.concatenate([eb[sl][fov_sl] for eb in errs_b])
                    ea_blocks.append(ba)
                    eb_blocks.append(bb)
                    block_med_diffs.append(float(np.median(ba) - np.median(bb)))
    rng = np.random.default_rng(seed)
    n_blk = len(ea_blocks)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_blk, size=n_blk)
        pa = np.concatenate([ea_blocks[i] for i in idx])
        pb = np.concatenate([eb_blocks[i] for i in idx])
        boots[b] = float(np.median(pa) - np.median(pb))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(lo), float(hi), float(np.mean(block_med_diffs))


def _bisect_monotone_dec(eval_fn, target: float, lo: float, hi: float, tol: float = 0.04, max_it: int = 16):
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


def _run_pilot_loss_audit(n_trials: int = 200_000, seed: int = 202604) -> list[dict]:
    """Fixed-seed AWGN 4-pilot LS Gray QPSK effective-SNR audit vs eta/(1 + 1/(4*eta))."""
    rng = np.random.default_rng(seed)
    rows = []
    for snr_db in (2.0, 4.0, 6.0, 10.0):
        eta = 10.0 ** (snr_db / 10.0)
        sigma2 = 1.0 / eta
        # Unit-gain AWGN channel h = 1 (matching the AWGN Viterbi lookup curve), 4-pilot LS estimate h_hat = 1 + w_p
        h = np.ones(n_trials, dtype=np.complex128)
        w_p = complex_normal(rng, (n_trials,)) * np.sqrt(sigma2 / 4.0)
        h_hat = h + w_p
        unit = np.conj(h_hat) / np.maximum(np.abs(h_hat), 1e-30)
        proj = (h * unit) / np.sqrt(sigma2)
        # Exact Gray QPSK bit error probability matching phy.py qpsk_pair_log_success
        ber = float(0.5 * (norm.sf(proj.real - proj.imag) + norm.sf(proj.real + proj.imag)).mean())
        # Ideal AWGN QPSK BER is Q(sqrt(eta_eff)) -> eta_eff = (norm.isf(ber))^2
        eta_eff_mc_lin = float(norm.isf(ber) ** 2)
        eta_eff_mc_db = float(10.0 * np.log10(eta_eff_mc_lin))
        eta_eff_proxy_lin = eta / (1.0 + 1.0 / (4.0 * eta))
        eta_eff_proxy_db = float(10.0 * np.log10(eta_eff_proxy_lin))
        rows.append({
            "nominal_snr_db": snr_db,
            "n_trials": n_trials,
            "seed": seed,
            "avg_ber_4pilot_ls": ber,
            "eta_eff_mc_db": eta_eff_mc_db,
            "eta_eff_proxy_db": eta_eff_proxy_db,
            "proxy_minus_mc_db": eta_eff_proxy_db - eta_eff_mc_db,
        })
    return rows


def _compute_diagnostic_scalars(data: dict, clip_fracs: dict) -> list[dict]:
    """Trace previously unlogged scalars cited in main text."""
    rows = []
    # Constant workspace-center (0, 2.5) m out-of-FOV RMSE on S2-S4 (7,659 frames)
    out_sq = []
    for rname in UNSEEN_DAY2:
        rec = data[rname]
        mask = ~rec.in_fov
        d = np.linalg.norm(rec.xy[mask] - SENSOR_XY, axis=1)
        out_sq.append(d ** 2)
    out_sq_all = np.concatenate(out_sq)
    rows.append({
        "metric": "const_center_out_fov_rmse_m",
        "scope": "S2-S4_out_fov",
        "n_frames": int(len(out_sq_all)),
        "value": float(np.sqrt(np.mean(out_sq_all))),
        "notes": "Always predicting SENSOR_XY=(0, 2.5) m on out-of-FOV frames",
    })

    # Mean & median 2D walking speed on Day-1 vs Day-2 S4 (contiguous steps with 0 < dt <= 0.5 s)
    for rname in ("day1", "day2-S1", "day2-S2", "day2-S3", "day2-S4"):
        rec = data[rname]
        dt = np.diff(rec.time)
        idx_ok = (dt > 0.0) & (dt <= 0.5) & (np.diff(rec.index) == 1)
        spd = np.linalg.norm(np.diff(rec.xy, axis=0)[idx_ok], axis=1) / dt[idx_ok]
        rows.append({
            "metric": "mean_speed_mps",
            "scope": rname,
            "n_frames": int(len(spd)),
            "value": float(np.mean(spd)),
            "notes": f"median={np.median(spd):.4f} m/s",
        })

    # pack_cov1 clipping fractions across S2-S4
    for gate, frac in clip_fracs.items():
        rows.append({
            "metric": "pack_cov1_clip_frac",
            "scope": f"S2-S4_{gate}",
            "n_frames": 14116,
            "value": float(frac),
            "notes": f"std bounds [{COV_SIGMA_MIN}, {COV_SIGMA_MAX}] m",
        })
    return rows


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

    nom_costs = {
        prof["id"]: nominal_expected_costs(prof["snr_db"], prof["jitter_db"], prof["erasure"], (4, 6), fec=False)
        for prof in PROFILES
    }
    data = recordings(args.dataset)
    gates = ("NoGate", "OG-KF", "HardGate", "NoiseScale-Inv", "SCTracker-Mult", "InnovGate")

    rec_info, truth_by_rec, fov_by_rec, starts_by_rec = {}, {}, {}, {}
    clip_accum: dict[str, list[tuple[int, float]]] = {g: [] for g in gates}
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
        bundles = {}
        for g in gates:
            bun, cf = _build_matched_bundle(mu_h, cov_h, gam_h, rec.time, starts, beta_v, sigma_a, beta_r, g)
            bundles[g] = bun
            clip_accum[g].append((len(rec.xy), cf))
        rec_info[rname] = {
            "rec": rec, "starts": starts, "mu": mu_h, "cov": cov_h, "gamma": gam_h,
            "xy_q": xy_q, "links": links, "bundles": bundles,
        }
        truth_by_rec[rname] = rec.xy
        fov_by_rec[rname] = rec.in_fov
        starts_by_rec[rname] = starts

    clip_fracs = {
        g: sum(n * cf for n, cf in vals) / sum(n for n, _ in vals)
        for g, vals in clip_accum.items()
    }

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
            g: _build_matched_bundle(mu_p, cov_p, gam_p, t_p, pod_starts, beta_v, sigma_a, beta_r, g)[0]
            for g in gates
        },
    }

    rows = []
    store = {}

    # 1. Unified v5 OG-KF reference anchors (lam=0.005 for VoI-OSR, lam=0.05 for KL-2D)
    print("Evaluating unified v5 OG-KF anchors and matched remote+local gates...", flush=True)
    for sched, kind, pw, lam_fix in (
        ("VoI-OSR",        "voi",  1.0, 0.005),
        ("VoI-GaussKL-2D", "kl2d", 0.0, 0.050),
    ):
        m, rp, tx = _eval_gate(rec_info, pod_info, nom_costs, beta_v, sigma_a, beta_r, "OG-KF", kind, lam_fix, pw)
        rows.append({"gate": "OG-KF", "scheduler": sched, "anchor": "v5-fixed-lam", **m})
        store[("OG-KF", sched)] = (rp, tx)
        print(f"  OG-KF          {sched:16s}: lam={m['param_val']:.5f} occ={m['airtime_us']:.2f} "
              f"uxy4={m['uxy4_tx_frac']*100:.1f}% podTX={m['pod_tx_rate']*100:.2f}% m25={m['proj_mix25_us']:.2f} "
              f"rmse={m['rmse_m']:.3f} inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}% "
              f"outTX={m['out_fov_tx_rate']*100:.2f}%", flush=True)

    # 2. All other gates with MATCHED remote UXY4 payload, bisected to ~4.05 us
    for g in ("NoGate", "HardGate", "NoiseScale-Inv", "SCTracker-Mult", "InnovGate"):
        for sched, kind, pw, lo, hi in (
            ("VoI-OSR",        "voi",  1.0, 0.001, 0.025),
            ("VoI-GaussKL-2D", "kl2d", 0.0, 0.015, 0.140),
        ):
            m, rp, tx = _bisect_monotone_dec(
                lambda lval, _g=g, _k=kind, _p=pw: _eval_gate(
                    rec_info, pod_info, nom_costs, beta_v, sigma_a, beta_r, _g, _k, lval, _p
                ),
                TARGET_AIRTIME_US, lo, hi, tol=0.04, max_it=16,
            )
            rows.append({"gate": g, "scheduler": sched, "anchor": "matched-remote", **m})
            store[(g, sched)] = (rp, tx)
            print(f"  {g:14s} {sched:16s}: lam={m['param_val']:.5f} occ={m['airtime_us']:.2f} "
                  f"uxy4={m['uxy4_tx_frac']*100:.1f}% podTX={m['pod_tx_rate']*100:.2f}% m25={m['proj_mix25_us']:.2f} "
                  f"rmse={m['rmse_m']:.3f} inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}% "
                  f"outTX={m['out_fov_tx_rate']*100:.2f}%", flush=True)

    # 3. No-KF Raw-HOC+ZOH (XY2, 2 B) controls on identical CRN links
    for sched, g_th, lo, hi in (
        ("PosDiff-XY2",       0.0, 0.25, 2.50),
        ("ObsGate(0.3)-XY2",  0.3, 0.05, 1.00),
        ("ObsGate(0.5)-XY2",  0.5, 0.05, 1.00),
    ):
        m, rp, tx = _bisect_monotone_dec(
            lambda tval, _g=g_th: _eval_zoh(rec_info, pod_info, gamma_th=_g, tau_m=tval),
            TARGET_AIRTIME_US, lo, hi, tol=0.04, max_it=16,
        )
        rows.append({"gate": "Raw-HOC+ZOH", "scheduler": sched, "anchor": "no-kf-xy2", "uxy4_tx_frac": 0.0, **m})
        store[("Raw-HOC+ZOH", sched)] = (rp, tx)
        print(f"  {'Raw-HOC+ZOH':14s} {sched:16s}: tau={m['param_val']:.3f} occ={m['airtime_us']:.2f} "
              f"podTX={m['pod_tx_rate']*100:.2f}% m25={m['proj_mix25_us']:.2f} rmse={m['rmse_m']:.3f} "
              f"inR={m['in_fov_rmse_m']:.3f} hit={m['in_fov_within_0p5m']*100:.2f}% "
              f"outTX={m['out_fov_tx_rate']*100:.2f}%", flush=True)

    # 4. Paired 144-block (106 in-FOV) contrasts vs unified v5 OG-KF anchors
    contrasts = []
    for sched in ("VoI-OSR", "VoI-GaussKL-2D"):
        rpa, txa = store[("OG-KF", sched)]
        for g in ("NoGate", "HardGate", "NoiseScale-Inv", "SCTracker-Mult", "InnovGate"):
            rpb, txb = store[(g, sched)]
            ct = paired_physical_block_contrast(
                rpa, rpb, UNSEEN_DAY2, truth_by_rec, fov_by_rec, starts_by_rec,
                tx_by_rec_prof_a=txa, tx_by_rec_prof_b=txb,
            )
            mlo, mhi, bmed_mean = _pooled_median_bootstrap_ci(
                rpa, rpb, UNSEEN_DAY2, truth_by_rec, fov_by_rec, starts_by_rec,
            )
            ct["in_fov_med_ci_lo"] = mlo
            ct["in_fov_med_ci_hi"] = mhi
            ct["in_fov_block_med_diff_mean"] = bmed_mean
            contrasts.append({"scheduler": sched, "gate_a": "OG-KF", "gate_b": g, **ct})
    for ka, kb in (
        (("OG-KF", "VoI-OSR"),        ("Raw-HOC+ZOH", "PosDiff-XY2")),
        (("OG-KF", "VoI-OSR"),        ("Raw-HOC+ZOH", "ObsGate(0.3)-XY2")),
        (("OG-KF", "VoI-OSR"),        ("Raw-HOC+ZOH", "ObsGate(0.5)-XY2")),
        (("OG-KF", "VoI-GaussKL-2D"), ("Raw-HOC+ZOH", "ObsGate(0.5)-XY2")),
    ):
        rpa, txa = store[ka]
        rpb, txb = store[kb]
        ct = paired_physical_block_contrast(
            rpa, rpb, UNSEEN_DAY2, truth_by_rec, fov_by_rec, starts_by_rec,
            tx_by_rec_prof_a=txa, tx_by_rec_prof_b=txb,
        )
        mlo, mhi, bmed_mean = _pooled_median_bootstrap_ci(
            rpa, rpb, UNSEEN_DAY2, truth_by_rec, fov_by_rec, starts_by_rec,
        )
        ct["in_fov_med_ci_lo"] = mlo
        ct["in_fov_med_ci_hi"] = mhi
        ct["in_fov_block_med_diff_mean"] = bmed_mean
        contrasts.append({"scheduler": ka[1], "gate_a": ka[0], "gate_b": kb[1], **ct})

    # 5. Diagnostic scalars & fixed-seed pilot-loss audit
    diag_rows = _compute_diagnostic_scalars(data, clip_fracs)
    pilot_rows = _run_pilot_loss_audit(n_trials=200_000, seed=202604)
    print("Diagnostic scalars:", flush=True)
    for dr in diag_rows:
        print(f"  {dr['metric']:28s} {dr['scope']:22s} = {dr['value']:.6f} ({dr['notes']})", flush=True)
    print("Pilot-loss audit (seed=202604, N=200,000):", flush=True)
    for pr in pilot_rows:
        print(f"  {pr['nominal_snr_db']:4.1f} dB: proxy={pr['eta_eff_proxy_db']:.3f} mc={pr['eta_eff_mc_db']:.3f} diff={pr['proxy_minus_mc_db']:.3f} dB", flush=True)

    with new_stage(args.output) as stage:
        csv_file(stage / "matched_remote_gates.csv", rows)
        csv_file(stage / "matched_remote_gates_contrasts.csv", contrasts)
        csv_file(stage / "diagnostic_scalars.csv", diag_rows)
        csv_file(stage / "pilot_loss_audit.csv", pilot_rows)
        json_file(stage / "manifest.json", {
            "version": "voi-osr-v10-matched-gates",
            "script_sha256": sha256(Path(__file__)),
            "target_airtime_us": TARGET_AIRTIME_US,
            "ogkf_anchor": "v5-fixed-lam (VoI-OSR lam=0.005, KL-2D lam=0.05)",
            "pilot_audit_seed": 202604,
            "pilot_audit_trials": 200000,
            "outputs": {
                n: sha256(stage / n)
                for n in (
                    "matched_remote_gates.csv",
                    "matched_remote_gates_contrasts.csv",
                    "diagnostic_scalars.csv",
                    "pilot_loss_audit.csv",
                )
            },
        })
    print(f"Wrote verified v10 matched-remote-gate & diagnostic audit to {args.output}", flush=True)


if __name__ == "__main__":
    main()
