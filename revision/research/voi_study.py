"""Run Experiments E1-E7 for VoI-OSR and fair continuous-tracking baselines."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.stats import wilcoxon

from checks.io_utils import load_json
from jispin.io import ROOT, csv_file, json_file, new_stage, npz_file, sha256, tree_hash
from jispin.phy import PHY, ChannelDraws, autoregressive, complex_normal, paired_erasure, pilot_estimates, qpsk_pair_log_success, retry_residual, route_link, synchronization_probability
from research.faulkner_benchmark import DAY2, CausalCNNLSTM
from research.faulkner_data import CausalPreprocess, SENSOR_XY, axis_zone, blocked_split, recordings, temporal_indices
from research.faulkner_hybrid import infer_lstm
from research.faulkner_hybrid_transport import PROFILES, coordinate_bytes, coordinates, flat_channel
from research.faulkner_link_sensitivity import GRID, JITTER_DB, paired_grid
from research.voi_baselines import (CenteredDiffCodec, conv_fec_budget, conv_fec_route, full64_causal_interp_raw,
                                    hold_position_after_delivery, residual_from_relative, run_aoi_og_kf, run_cov_voi,
                                    run_cv_kf, run_et_kf, run_matched_scheduler)
from research.voi_fit import load_vacant_pod
from research.voi_hoc import Calibration, CausalAdaptivePreprocess, HOCNet, contiguous_split, contrast_features, decode, nees, raw_outputs
from research.voi_tracker import (I2, WORKSPACE_VAR, max_cov_eigenvalue, prepare_local_conditional_states,
                                  prepare_voi_bundle, precompute_singer_sequence,
                                  run_remote_og_kf_on_observations, simulate_voi_osr,
                                  workspace_reversion_rate)


UNSEEN_DAY2 = ("day2-S2", "day2-S3", "day2-S4")
GAMMA_MIN = 0.0
VOI_GAMMA_POWER = 1.0
LAMBDAS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04)
ET_DELTAS = (0.5, 1.0, 1.5, 2.5, 4.0)
AOI_AGES = (1, 2, 3, 5, 10, 20)
EXT_SNR_SWEEP = (2, 4, 6, 8, 10, 12, 14, 16, 20)


def trajectory_metrics(rx_xy: np.ndarray, truth: np.ndarray, transmitted: np.ndarray,
                       airtime_us: np.ndarray, in_fov: np.ndarray) -> dict:
    err = np.linalg.norm(rx_xy - truth, axis=-1)
    pred_zone = axis_zone(rx_xy)
    true_zone = axis_zone(truth)
    return {
        "rows": int(len(err)),
        "rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "median_m": float(np.median(err)),
        "p90_m": float(np.quantile(err, 0.90)),
        "p95_m": float(np.quantile(err, 0.95)),
        "within_0p5m": float(np.mean(err <= 0.5)),
        "within_1m": float(np.mean(err <= 1.0)),
        "zone_accuracy": float(np.mean(pred_zone == true_zone)),
        "tx_rate": float(np.mean(transmitted)),
        "airtime_us": float(np.mean(airtime_us)),
        "in_fov_rmse_m": float(np.sqrt(np.mean(err[in_fov] ** 2))) if in_fov.any() else np.nan,
        "out_fov_rmse_m": float(np.sqrt(np.mean(err[~in_fov] ** 2))) if (~in_fov).any() else np.nan,
        "in_fov_tx_rate": float(np.mean(transmitted[in_fov])) if in_fov.any() else np.nan,
        "out_fov_tx_rate": float(np.mean(transmitted[~in_fov])) if (~in_fov).any() else np.nan,
    }


def nominal_expected_costs(snr_db: float, jitter_db: float, erasure: float,
                           payloads: tuple[int, ...], *, fec: bool = False) -> dict[int, tuple[float, float]]:
    """Causal lookup of (E[delivered], E[airtime_us]) using nominal profile statistics only."""
    rng = np.random.default_rng(10101 + int(round(10 * snr_db + 1000 * erasure)))
    m = 1500
    slow = rng.standard_normal((m, 1))
    res = retry_residual(rng.standard_normal((m, 1)), rng.standard_normal((m, 1)), 0.65)
    snr = snr_db + jitter_db * (0.7 * slow[..., None] + np.sqrt(1.0 - 0.7 ** 2) * res)
    noise = 10.0 ** (-snr / 10.0)
    resp = np.ones(noise.shape + (52,), dtype=complex)
    est = pilot_estimates(resp, noise, complex_normal(rng, noise.shape + (4, 52))).mean(axis=-2)
    ch = ChannelDraws(
        synchronized=rng.random(snr.shape) < synchronization_probability(snr),
        erased=paired_erasure(rng.random((m, 1, 3)), np.array([erasure]), 0.35),
        csi_features=None,
        quality_db=10.0 * np.log10(np.mean(np.abs(est) ** 2, axis=-1) / noise),
        true_snr_db=snr,
        residual_db=res,
        pair_log_success=qpsk_pair_log_success(resp, est, noise),
        decoder_uniform=rng.random(snr.shape),
        estimator_available=np.ones(snr.shape, dtype=bool),
    )
    out = {}
    for b in payloads:
        if fec:
            d, samp, _ = conv_fec_route(ch, b, retry=True)
            out[b] = (float(d.mean()), float(samp.mean() / 20.0))
        else:
            r = route_link(ch, b, retry=True)
            out[b] = (float(r.delivered.mean()), float(r.tx_samples.mean() / 20.0))
    return out


def paired_physical_block_contrast(
    by_rec_prof_a: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    by_rec_prof_b: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    rec_list: tuple[str, ...],
    truth_by_rec: dict[str, np.ndarray],
    fov_by_rec: dict[str, np.ndarray],
    starts_by_rec: dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 945215,
    tx_by_rec_prof_a: dict[str, list[np.ndarray]] | None = None,
    tx_by_rec_prof_b: dict[str, list[np.ndarray]] | None = None,
) -> dict:
    """Cluster-bootstrap paired contrasts over distinct physical 10 s blocks (no channel-replica inflation)."""
    rng = np.random.default_rng(seed)
    blocks_sq_a, blocks_sq_b, blocks_h_a, blocks_h_b = [], [], [], []
    blocks_air_d, blocks_air_b, blocks_n = [], [], []
    in_sq_a, in_sq_b, in_h_a, in_h_b, in_n, in_med_d = [], [], [], [], [], []
    core_sq_a, core_sq_b, core_n = [], [], []
    out_tx_a, out_tx_b, out_n = [], [], []
    has_tx = (tx_by_rec_prof_a is not None) and (tx_by_rec_prof_b is not None)

    for rname in rec_list:
        truth = truth_by_rec[rname]
        fov = fov_by_rec[rname]
        core = np.max(np.abs(truth - SENSOR_XY), axis=1) <= 0.81
        st = starts_by_rec[rname]
        n_rec = len(truth)
        pairs_a = by_rec_prof_a[rname]
        pairs_b = by_rec_prof_b[rname]
        errs_a = [np.linalg.norm(rx - truth, axis=1) for rx, _ in pairs_a]
        errs_b = [np.linalg.norm(rx - truth, axis=1) for rx, _ in pairs_b]
        airs_a = [air for _, air in pairs_a]
        airs_b = [air for _, air in pairs_b]
        txs_a = tx_by_rec_prof_a[rname] if has_tx else None
        txs_b = tx_by_rec_prof_b[rname] if has_tx else None
        n_prof = len(pairs_a)

        for s_idx, e_idx in zip(st, np.r_[st[1:], n_rec], strict=True):
            for i in range(s_idx, e_idx, 100):
                sl = slice(i, min(i + 100, e_idx))
                w = sl.stop - sl.start
                blocks_sq_a.append(sum(float(np.sum(ea[sl] ** 2)) for ea in errs_a))
                blocks_sq_b.append(sum(float(np.sum(eb[sl] ** 2)) for eb in errs_b))
                blocks_h_a.append(sum(float(np.sum(ea[sl] <= 0.5)) for ea in errs_a))
                blocks_h_b.append(sum(float(np.sum(eb[sl] <= 0.5)) for eb in errs_b))
                blocks_air_d.append(sum(float(np.sum(aa[sl] - ab[sl])) for aa, ab in zip(airs_a, airs_b, strict=True)))
                blocks_air_b.append(sum(float(np.sum(ab[sl])) for ab in airs_b))
                blocks_n.append(n_prof * w)
                fov_sl = fov[sl]
                if fov_sl.any():
                    in_sq_a.append(sum(float(np.sum(ea[sl][fov_sl] ** 2)) for ea in errs_a))
                    in_sq_b.append(sum(float(np.sum(eb[sl][fov_sl] ** 2)) for eb in errs_b))
                    in_h_a.append(sum(float(np.sum(ea[sl][fov_sl] <= 0.5)) for ea in errs_a))
                    in_h_b.append(sum(float(np.sum(eb[sl][fov_sl] <= 0.5)) for eb in errs_b))
                    in_n.append(n_prof * int(fov_sl.sum()))
                    in_med_d.append(float(np.median(np.concatenate([ea[sl][fov_sl] for ea in errs_a])))
                                    - float(np.median(np.concatenate([eb[sl][fov_sl] for eb in errs_b]))))
                core_sl = core[sl]
                if core_sl.any():
                    core_sq_a.append(sum(float(np.sum(ea[sl][core_sl] ** 2)) for ea in errs_a))
                    core_sq_b.append(sum(float(np.sum(eb[sl][core_sl] ** 2)) for eb in errs_b))
                    core_n.append(n_prof * int(core_sl.sum()))
                out_sl = ~fov_sl
                if has_tx and out_sl.any():
                    out_tx_a.append(sum(float(np.sum(ta[sl][out_sl])) for ta in txs_a))
                    out_tx_b.append(sum(float(np.sum(tb[sl][out_sl])) for tb in txs_b))
                    out_n.append(n_prof * int(out_sl.sum()))

    sq_a, sq_b = np.array(blocks_sq_a), np.array(blocks_sq_b)
    ha, hb = np.array(blocks_h_a), np.array(blocks_h_b)
    ad, ab_arr = np.array(blocks_air_d), np.array(blocks_air_b)
    bn = np.array(blocks_n)
    tot_n = bn.sum()
    rmse_diff = float(np.sqrt(sq_a.sum() / tot_n) - np.sqrt(sq_b.sum() / tot_n))
    hit_diff = float((ha.sum() - hb.sum()) / tot_n)
    air_diff = float(ad.sum() / tot_n)
    air_sav = float(-ad.sum() / max(ab_arr.sum(), 1e-12))

    idx = rng.integers(0, len(bn), size=(n_boot, len(bn)))
    dn = bn[idx].sum(axis=1)
    b_rmse = np.sqrt(sq_a[idx].sum(axis=1) / dn) - np.sqrt(sq_b[idx].sum(axis=1) / dn)
    b_hit = (ha[idx].sum(axis=1) - hb[idx].sum(axis=1)) / dn
    b_air = ad[idx].sum(axis=1) / dn
    b_sav = -ad[idx].sum(axis=1) / np.maximum(ab_arr[idx].sum(axis=1), 1e-12)

    blk_rmse_d = np.sqrt(sq_a / bn) - np.sqrt(sq_b / bn)
    dz = float(np.mean(blk_rmse_d) / max(np.std(blk_rmse_d, ddof=1), 1e-12))
    try:
        pval = float(wilcoxon(blk_rmse_d).pvalue)
    except ValueError:
        pval = 1.0

    def _safe_wilcox(arr: np.ndarray) -> float:
        if arr.size == 0 or np.allclose(arr, 0.0):
            return 1.0
        try:
            return float(wilcoxon(arr).pvalue)
        except ValueError:
            return 1.0

    ia, ib, iha, ihb, inn = np.array(in_sq_a), np.array(in_sq_b), np.array(in_h_a), np.array(in_h_b), np.array(in_n)
    in_tot = inn.sum()
    in_rmse_diff = float(np.sqrt(ia.sum() / in_tot) - np.sqrt(ib.sum() / in_tot))
    in_hit_diff = float((iha.sum() - ihb.sum()) / in_tot)
    idx_in = rng.integers(0, len(inn), size=(n_boot, len(inn)))
    dn_in = inn[idx_in].sum(axis=1)
    b_in_rmse = np.sqrt(ia[idx_in].sum(axis=1) / dn_in) - np.sqrt(ib[idx_in].sum(axis=1) / dn_in)
    b_in_hit = (iha[idx_in].sum(axis=1) - ihb[idx_in].sum(axis=1)) / dn_in
    blk_in_d = np.sqrt(ia / inn) - np.sqrt(ib / inn)
    blk_in_h = (iha - ihb) / inn
    in_dz = float(np.mean(blk_in_d) / max(np.std(blk_in_d, ddof=1), 1e-12))
    in_pval = _safe_wilcox(blk_in_d)
    in_hit_pval = _safe_wilcox(blk_in_h)

    med_arr = np.array(in_med_d)
    all_in_ea = np.concatenate([np.linalg.norm(rx - truth_by_rec[r], axis=1)[fov_by_rec[r]]
                              for r in rec_list for rx, _ in by_rec_prof_a[r]])
    all_in_eb = np.concatenate([np.linalg.norm(rx - truth_by_rec[r], axis=1)[fov_by_rec[r]]
                              for r in rec_list for rx, _ in by_rec_prof_b[r]])
    in_med_diff = float(np.median(all_in_ea) - np.median(all_in_eb))
    b_med_m = np.mean(med_arr[idx_in], axis=1)

    if core_n:
        ca, cb, cn = np.array(core_sq_a), np.array(core_sq_b), np.array(core_n)
        core_tot = cn.sum()
        core_rmse_diff = float(np.sqrt(ca.sum() / core_tot) - np.sqrt(cb.sum() / core_tot))
        idx_core = rng.integers(0, len(cn), size=(n_boot, len(cn)))
        dn_core = cn[idx_core].sum(axis=1)
        b_core_rmse = np.sqrt(ca[idx_core].sum(axis=1) / dn_core) - np.sqrt(cb[idx_core].sum(axis=1) / dn_core)
        core_ci_lo = float(np.quantile(b_core_rmse, 0.025))
        core_ci_hi = float(np.quantile(b_core_rmse, 0.975))
        core_pval = _safe_wilcox(np.sqrt(ca / cn) - np.sqrt(cb / cn))
    else:
        core_rmse_diff = core_ci_lo = core_ci_hi = float("nan")
        core_pval = 1.0

    out_d = {}
    if has_tx and out_n:
        ota, otb, on = np.array(out_tx_a), np.array(out_tx_b), np.array(out_n)
        idx_out = rng.integers(0, len(on), size=(n_boot, len(on)))
        b_out = (ota[idx_out].sum(axis=1) - otb[idx_out].sum(axis=1)) / on[idx_out].sum(axis=1)
        out_d = {
            "out_tx_diff": float((ota.sum() - otb.sum()) / on.sum()),
            "out_tx_ci_lo": float(np.quantile(b_out, 0.025)),
            "out_tx_ci_hi": float(np.quantile(b_out, 0.975)),
            "out_tx_wilcoxon_p": _safe_wilcox((ota - otb) / on),
        }

    return {
        "rmse_diff_m": rmse_diff,
        "rmse_ci_lo": float(np.quantile(b_rmse, 0.025)),
        "rmse_ci_hi": float(np.quantile(b_rmse, 0.975)),
        "in_fov_rmse_diff_m": in_rmse_diff,
        "in_fov_ci_lo": float(np.quantile(b_in_rmse, 0.025)),
        "in_fov_ci_hi": float(np.quantile(b_in_rmse, 0.975)),
        "in_fov_cohens_dz": in_dz,
        "in_fov_wilcoxon_p": in_pval,
        "in_fov_hit_diff": in_hit_diff,
        "in_fov_hit_ci_lo": float(np.quantile(b_in_hit, 0.025)),
        "in_fov_hit_ci_hi": float(np.quantile(b_in_hit, 0.975)),
        "in_fov_hit_wilcoxon_p": in_hit_pval,
        "in_fov_med_diff": in_med_diff,
        "in_fov_med_ci_lo": float(np.quantile(b_med_m, 0.025)),
        "in_fov_med_ci_hi": float(np.quantile(b_med_m, 0.975)),
        "core_rmse_diff_m": core_rmse_diff,
        "core_ci_lo": core_ci_lo,
        "core_ci_hi": core_ci_hi,
        "core_wilcoxon_p": core_pval,
        **out_d,
        "within_0p5m_diff": hit_diff,
        "hit_ci_lo": float(np.quantile(b_hit, 0.025)),
        "hit_ci_hi": float(np.quantile(b_hit, 0.975)),
        "airtime_diff_us": air_diff,
        "air_ci_lo": float(np.quantile(b_air, 0.025)),
        "air_ci_hi": float(np.quantile(b_air, 0.975)),
        "airtime_savings_frac": air_sav,
        "sav_ci_lo": float(np.quantile(b_sav, 0.025)),
        "sav_ci_hi": float(np.quantile(b_sav, 0.975)),
        "block_cohens_dz": dz,
        "block_wilcoxon_p": pval,
        "n_physical_blocks": int(len(bn)),
        "n_in_fov_blocks": int(len(inn)),
    }


def extended_paired_grid(count: int, starts: np.ndarray, seed: int) -> tuple[ChannelDraws, tuple[tuple[str, float, float], ...]]:
    """Extended SNR sweep (2..20 dB) sharing identical innovation structure with paired_grid."""
    grid = tuple((f"S{snr:02}", float(snr), 0.035) for snr in EXT_SNR_SWEEP)
    rng = np.random.default_rng(seed)
    slow = rng.standard_normal(count)
    for first, last in zip(starts, np.r_[starts[1:], count], strict=True):
        slow[first:last] = autoregressive(slow[first:last], 0.82)
    residual = retry_residual(rng.standard_normal(count), rng.standard_normal(count), 0.65)
    mean = np.array([x[1] for x in grid])
    drop = np.array([x[2] for x in grid])
    snr = mean[None, :, None] + JITTER_DB * (0.7 * slow[:, None, None] + np.sqrt(1.0 - 0.7 ** 2) * residual[:, None])
    synchronized = rng.random((count, 1, 2)) < synchronization_probability(snr)
    erased = paired_erasure(rng.random((count, 1, 3)), drop, 0.35)
    uniform = np.broadcast_to(rng.random((count, 1, 2)), snr.shape)
    noise = 10.0 ** (-snr / 10.0)
    quality, pair_log = [], []
    for first in range(0, count, 256):
        scale = noise[first:first + 256]
        response = np.ones(scale.shape + (52,), dtype=complex)
        innovations = complex_normal(rng, (len(scale), 1, 2, PHY.preamble_symbols, 52))
        estimate = pilot_estimates(response, scale, innovations).mean(axis=-2)
        quality.append(10.0 * np.log10(np.mean(np.abs(estimate) ** 2, axis=-1) / scale))
        pair_log.append(qpsk_pair_log_success(response, estimate, scale))
    return ChannelDraws(synchronized, erased, None, np.concatenate(quality), snr,
                        np.broadcast_to(residual[:, None], snr.shape),
                        np.concatenate(pair_log), uniform, np.ones(snr.shape, dtype=bool)), grid


def load_hoc_bundle(hoc_dir: Path):
    cal_d = load_json(hoc_dir / "calibration.json")
    cal = Calibration(float(cal_d["tau_gamma"]), float(cal_d["tau_sigma"]))
    singer = load_json(hoc_dir / "singer.json")
    prep_npz = np.load(hoc_dir / "preprocess.npz")
    prep = CausalAdaptivePreprocess(float(prep_npz["scale"]), float(prep_npz["alpha_neg"]),
                                    float(prep_npz["alpha_pos"]), float(prep_npz["clip_pos"]))
    model = HOCNet()
    model.load_state_dict(torch.load(hoc_dir / "hoc.pt", weights_only=True))
    model.eval()
    return model, prep, cal, singer


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs <= bins[i + 1] if i == n_bins - 1 else probs < bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(probs)) * abs(float(labels[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("hybrid", type=Path)
    parser.add_argument("hoc_dir", type=Path)
    parser.add_argument("loso_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vacant-pod", type=Path, default=Path("archive/public-datasets/thermal-occupancy-monitor"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    data = recordings(args.dataset)
    hoc_model, hoc_prep, cal, singer = load_hoc_bundle(args.hoc_dir)
    beta_v, sigma_a = float(singer["beta_v"]), float(singer["sigma_a"])
    beta_r = workspace_reversion_rate(beta_v, sigma_a)

    # Load frozen baseline CNN-LSTM from benchmark and compute Day-1 validation sigma_in for XY2-CVKF / ET-KF
    day1 = data["day1"]
    b_split = blocked_split(day1)
    with np.load(args.benchmark / "causal_transform.npz") as f:
        orig_prep = CausalPreprocess(f["offset"], float(f["scale"]))
    orig_lstm = CausalCNNLSTM()
    orig_lstm.load_state_dict(torch.load(args.benchmark / "CNN-LSTM-causal.pt", weights_only=True))
    orig_lstm.eval()
    d1_hist = temporal_indices(day1, 10)
    d1_val = b_split["validation"]
    d1_hist_val = d1_hist.copy()
    d1_hist_val[d1_val] = np.maximum(d1_hist_val[d1_val], d1_val[0])
    d1_val_pred = infer_lstm(orig_lstm, orig_prep.apply(day1.frames), d1_hist_val,
                             np.isin(np.arange(len(day1.xy)), d1_val))[d1_val]
    sigma_xy2_val = float(np.sqrt(0.5 * np.mean(np.sum((d1_val_pred - day1.xy[d1_val]) ** 2, axis=1))))

    # Fit centered & differential PCA codecs strictly on Day-1 contiguous training split
    d1_full_split = contiguous_split(day1)
    d1_tr_end = int(d1_full_split["train"][-1]) + 1
    d1_starts = np.flatnonzero(np.r_[True, (np.diff(day1.time) > .5) | (np.diff(day1.index) != 1)])
    cpca_codec = CenteredDiffCodec.fit(day1.frames[:d1_tr_end], d1_starts[d1_starts < d1_tr_end], mode="cPCA", n_comp=12)
    dpca_codec = CenteredDiffCodec.fit(day1.frames[:d1_tr_end], d1_starts[d1_starts < d1_tr_end], mode="dPCA", n_comp=12, rho=0.9)
    init_frame_day1 = np.rint(4 * np.median(day1.frames[:d1_tr_end], axis=0)) / 4

    # Prepare Day-2 decoded HOC-Net outputs + original hybrid shard predictions + exact paired ChannelDraws
    rec_info = {}
    for ordinal, name in enumerate(DAY2, 1):
        rec = data[name]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > .5) | (np.diff(rec.index) != 1)])
        with np.load(args.hoc_dir / f"{name}-raw.npz") as raw_arc:
            raw_arr = raw_arc["raw"]
            hoc_hist = raw_arc["history"]
        mu_h, cov_h, gam_h = decode(raw_arr, cal)
        with np.load(args.hybrid / f"{name}.npz") as sh:
            local_xy = sh["LOCAL-LSTM|xy"]
            xy2_ideal = sh["XY2|ideal_xy"]
            ch_snr = sh["channel_snr_db"]
        radio = flat_channel(len(rec.xy), starts, 12000 + ordinal)
        np.testing.assert_allclose(radio.true_snr_db, ch_snr, atol=1e-12)
        ext_radio, ext_grid = extended_paired_grid(len(rec.xy), starts, 207600 + ordinal)
        fq_singer = precompute_singer_sequence(rec.time, beta_v, sigma_a, beta_r=0.0)
        bundle = prepare_voi_bundle(mu_h, cov_h, gam_h, rec.time, starts, beta_v, sigma_a,
                                    beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
        bundle_noog = (
            prepare_voi_bundle(mu_h, cov_h, np.ones_like(gam_h), rec.time, starts, beta_v, sigma_a,
                               beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
            if name in UNSEEN_DAY2 else None
        )
        s_loc1 = prepare_local_conditional_states(mu_h, cov_h, gam_h, bundle.s_loc, bundle.P_loc,
                                                bundle.F_all, bundle.Q_all, starts, beta_v, sigma_a, beta_r)
        rec_info[name] = {
            "rec": rec, "starts": starts, "mu": mu_h, "cov": cov_h, "gamma": gam_h,
            "hoc_hist": hoc_hist, "local_xy2_src": local_xy, "xy2_ideal": xy2_ideal,
            "radio": radio, "ext_radio": ext_radio, "bundle": bundle, "bundle_noog": bundle_noog,
            "s_loc1": s_loc1, "fq": (bundle.F_all, bundle.Q_all), "fq_singer": fq_singer,
        }

    # Precompute causal expected delivery/airtime tables for N0..N3 and SNR sweep
    nom_costs = {("uncoded", p["id"]): nominal_expected_costs(p["snr_db"], p["jitter_db"], p["erasure"], (4, 6), fec=False)
                 for p in PROFILES}
    nom_costs.update({("fec", p["id"]): nominal_expected_costs(p["snr_db"], p["jitter_db"], p["erasure"], (4, 6), fec=True)
                      for p in PROFILES})
    for name_g, snr_g, er_g in ext_grid:
        nom_costs[("uncoded", name_g)] = nominal_expected_costs(snr_g, JITTER_DB, er_g, (4, 6), fec=False)
        nom_costs[("fec", name_g)] = nominal_expected_costs(snr_g, JITTER_DB, er_g, (4, 6), fec=True)

    pareto_rows, contrast_rows, fov_rows, ablation_rows = [], [], [], []

    def channel_slice(ch: ChannelDraws, idx: int) -> ChannelDraws:
        return ChannelDraws(**{k: None if v is None else v[:, idx:idx + 1] for k, v in vars(ch).items()})

    # Helper to evaluate one condition (e.g., N0..N3 or S08) across all Day-2 subjects
    def eval_condition(cond_label: str, phy_mode: str, get_ch_and_idx, full_baselines: bool = True):
        fec = (phy_mode == "fec")
        # Store per-method concatenated arrays for Unseen (S2-S4) and Pooled (S1-S4)
        method_store = {}

        def add_rec(mname, rname, rx_xy, tx, air):
            d = method_store.setdefault(mname, {})
            d[rname] = (rx_xy, tx, air)

        for rname in DAY2:
            info = rec_info[rname]
            rec, starts = info["rec"], info["starts"]
            mu, cov, gamma = info["mu"], info["cov"], info["gamma"]
            ch, idx = get_ch_and_idx(info)
            ch_1 = channel_slice(ch, idx)

            def get_link(b_bytes: int):
                if fec:
                    d, samp, _ = conv_fec_route(ch_1, b_bytes, retry=True)
                    return d[:, 0], samp[:, 0] / 20.0
                r = route_link(ch_1, b_bytes, retry=True)
                return r.delivered[:, 0], r.tx_samples[:, 0] / 20.0

            d2, a2 = get_link(2)
            d4, a4 = get_link(4)
            d6, a6 = get_link(6)

            # 1. XY2-hold and XY2-CVKF (standard Singer baseline)
            add_rec("XY2-hold", rname, hold_position_after_delivery(info["xy2_ideal"], d2), np.ones(len(d2), bool), a2)
            st_cv = run_cv_kf(info["xy2_ideal"], sigma_xy2_val, d2, rec.time, starts, beta_v, sigma_a, fq=info["fq_singer"])
            add_rec("XY2-CVKF", rname, st_cv[:, :2], np.ones(len(d2), bool), a2)

            # 2. Periodic HOC-Net + UXY4/SVU6 and VoI-OSR sweep (Workspace-OU + Bayes gate)
            exp_c = nom_costs[(phy_mode, cond_label)]
            res_uxy4 = simulate_voi_osr(mu, cov, gamma, rec.time, starts, beta_v, sigma_a,
                                        {4: (d4, a4)}, {4: exp_c[4]}, beta_r=beta_r, gamma_min=GAMMA_MIN,
                                        voi_gamma_power=VOI_GAMMA_POWER, formats=(4,), lam=0.0,
                                        precomputed=info["bundle"])
            add_rec("Periodic-UXY4-OGKF", rname, res_uxy4.rx_states[:, :2], res_uxy4.transmitted, res_uxy4.airtime_us)

            lams_here = LAMBDAS if full_baselines else (0.0, 0.005, 0.01)
            for lam in lams_here:
                res_v = simulate_voi_osr(mu, cov, gamma, rec.time, starts, beta_v, sigma_a,
                                         {4: (d4, a4), 6: (d6, a6)}, exp_c, beta_r=beta_r, gamma_min=GAMMA_MIN,
                                         voi_gamma_power=VOI_GAMMA_POWER, formats=(4, 6), lam=lam,
                                         precomputed=info["bundle"])
                tag = f"VoI-OSR(lam={lam:g})" if lam > 0 else "Periodic-SVU6-OGKF"
                add_rec(tag, rname, res_v.rx_states[:, :2], res_v.transmitted, res_v.airtime_us)

            if full_baselines:
                d64, a64 = get_link(64)
                # 3. ET-KF (Wu et al. 2013, standard Singer baseline)
                for delta in ET_DELTAS:
                    st_et, tx_et, _, air_et = run_et_kf(info["local_xy2_src"], sigma_xy2_val, rec.time, starts,
                                                        beta_v, sigma_a, d2, a2, delta,
                                                        mu_wire=info["xy2_ideal"], fq=info["fq_singer"])
                    add_rec(f"ET-KF(d={delta:g})", rname, st_et[:, :2], tx_et, air_et)

                # 4. AoI-OGKF
                for age in AOI_AGES:
                    st_aoi, tx_aoi, _, air_aoi = run_aoi_og_kf(mu, cov, gamma, rec.time, starts,
                                                               beta_v, sigma_a, d6, a6, age,
                                                               beta_r=beta_r, gamma_min=GAMMA_MIN,
                                                               precomputed=info["bundle"])
                    add_rec(f"AoI-OGKF(T={age})", rname, st_aoi[:, :2], tx_aoi, air_aoi)

                # 5. FULL64-interp-OGKF (same frozen HOC-Net + Workspace-OU OG-KF at receiver)
                f_mu, f_cov, f_gam = full64_causal_interp_raw(rec.frames, d64, init_frame_day1, starts,
                                                              info["hoc_hist"], hoc_model, hoc_prep, cal)
                st_full, _ = run_remote_og_kf_on_observations(f_mu, f_cov, f_gam, d64, rec.time, starts,
                                                              beta_v, sigma_a, beta_r=beta_r, gamma_min=GAMMA_MIN,
                                                              fq=info["fq"])
                add_rec("FULL64-interp-OGKF", rname, st_full[:, :2], np.ones(len(d64), bool), a64)

                # 6. Fair centered & differential PCA codecs + HOC-Net + Workspace-OU OG-KF
                for cname, codec, csize in (("cPCA2-OGKF", cpca_codec, 2), ("cPCA6-OGKF", cpca_codec, 6),
                                            ("cPCA12-OGKF", cpca_codec, 12), ("dPCA6-OGKF", dpca_codec, 6)):
                    d_c, a_c = get_link(csize)
                    rel_hat = codec.reconstruct_sequence(rec.frames, d_c, starts, rec.time, csize)
                    feat_c = residual_from_relative(rel_hat, hoc_prep)
                    aux_c = contrast_features(feat_c)
                    raw_c = raw_outputs(hoc_model, feat_c, aux_c, info["hoc_hist"])
                    mu_c, cov_c, gam_c = decode(raw_c, cal)
                    st_c, _ = run_remote_og_kf_on_observations(mu_c, cov_c, gam_c, d_c, rec.time, starts,
                                                               beta_v, sigma_a, beta_r=beta_r, gamma_min=GAMMA_MIN,
                                                               fq=info["fq"])
                    add_rec(cname, rname, st_c[:, :2], np.ones(len(d_c), bool), a_c)

        # Aggregate across scopes
        for scope_name, r_list in (("unseen", UNSEEN_DAY2), ("pooled", DAY2)):
            truth_cat = np.concatenate([rec_info[r]["rec"].xy for r in r_list])
            fov_cat = np.concatenate([rec_info[r]["rec"].in_fov for r in r_list])
            starts_l = [rec_info[r]["starts"] for r in r_list]
            lens_l = [len(rec_info[r]["rec"].xy) for r in r_list]
            agg = {}
            for mname, by_rec in method_store.items():
                rx_cat = np.concatenate([by_rec[r][0] for r in r_list])
                tx_cat = np.concatenate([by_rec[r][1] for r in r_list])
                air_cat = np.concatenate([by_rec[r][2] for r in r_list])
                agg[mname] = (np.linalg.norm(rx_cat - truth_cat, axis=1), air_cat, rx_cat, tx_cat)
                m = trajectory_metrics(rx_cat, truth_cat, tx_cat, air_cat, fov_cat)
                pareto_rows.append({"condition": cond_label, "phy": phy_mode, "scope": scope_name, "method": mname, **m})
            if full_baselines:
                truth_d = {r: rec_info[r]["rec"].xy for r in r_list}
                fov_d = {r: rec_info[r]["rec"].in_fov for r in r_list}
                starts_d = {r: rec_info[r]["starts"] for r in r_list}
                pairs = [
                    ("VoI-OSR(lam=0.005)", "FULL64-interp-OGKF"),
                    ("VoI-OSR(lam=0.005)", "XY2-CVKF"),
                    ("VoI-OSR(lam=0.005)", "XY2-hold"),
                    ("VoI-OSR(lam=0.005)", "ET-KF(d=1)"),
                    ("VoI-OSR(lam=0.005)", "AoI-OGKF(T=3)"),
                    ("VoI-OSR(lam=0.005)", "cPCA6-OGKF"),
                    ("VoI-OSR(lam=0.002)", "FULL64-interp-OGKF"),
                    ("VoI-OSR(lam=0.002)", "XY2-CVKF"),
                    ("Periodic-SVU6-OGKF", "Periodic-UXY4-OGKF"),
                    ("Periodic-SVU6-OGKF", "XY2-CVKF"),
                ]
                for left, right in pairs:
                    if left in method_store and right in method_store:
                        map_a = {r: [(method_store[left][r][0], method_store[left][r][2])] for r in r_list}
                        map_b = {r: [(method_store[right][r][0], method_store[right][r][2])] for r in r_list}
                        c = paired_physical_block_contrast(map_a, map_b, r_list, truth_d, fov_d, starts_d)
                        contrast_rows.append({"condition": cond_label, "phy": phy_mode, "scope": scope_name,
                                              "method": left, "comparator": right, **c})
        return method_store

    # --- E1: Primary N0..N3 (Uncoded & FEC) + Extended SNR Sweep ---
    print("Running E1: N0..N3 (uncoded & FEC)...", flush=True)
    n_stores = {}
    for p_idx, prof in enumerate(PROFILES):
        pid = prof["id"]
        print(f"  Profile {pid} (uncoded & fec)...", flush=True)
        n_stores[("uncoded", pid)] = eval_condition(pid, "uncoded", lambda info, i=p_idx: (info["radio"], i), full_baselines=True)
        n_stores[("fec", pid)] = eval_condition(pid, "fec", lambda info, i=p_idx: (info["radio"], i), full_baselines=True)

    # Pooled N0..N3 summary across all 4 profiles equally weighted (bootstrapped over distinct physical blocks)
    for phy_mode in ("uncoded", "fec"):
        for scope_name, r_list in (("unseen", UNSEEN_DAY2), ("pooled", DAY2)):
            truth_all = np.concatenate([rec_info[r]["rec"].xy for r in r_list for _ in PROFILES])
            fov_all = np.concatenate([rec_info[r]["rec"].in_fov for r in r_list for _ in PROFILES])
            truth_d = {r: rec_info[r]["rec"].xy for r in r_list}
            fov_d = {r: rec_info[r]["rec"].in_fov for r in r_list}
            starts_d = {r: rec_info[r]["starts"] for r in r_list}
            methods_here = sorted(n_stores[(phy_mode, PROFILES[0]["id"])].keys())
            for mname in methods_here:
                rx_cat = np.concatenate([n_stores[(phy_mode, p["id"])][mname][r][0] for r in r_list for p in PROFILES])
                tx_cat = np.concatenate([n_stores[(phy_mode, p["id"])][mname][r][1] for r in r_list for p in PROFILES])
                air_cat = np.concatenate([n_stores[(phy_mode, p["id"])][mname][r][2] for r in r_list for p in PROFILES])
                m = trajectory_metrics(rx_cat, truth_all, tx_cat, air_cat, fov_all)
                pareto_rows.append({"condition": "N0-N3-pooled", "phy": phy_mode, "scope": scope_name, "method": mname, **m})
            for left, right in (("VoI-OSR(lam=0.005)", "FULL64-interp-OGKF"),
                                ("VoI-OSR(lam=0.005)", "XY2-CVKF"),
                                ("VoI-OSR(lam=0.005)", "XY2-hold"),
                                ("VoI-OSR(lam=0.005)", "ET-KF(d=1)"),
                                ("VoI-OSR(lam=0.005)", "AoI-OGKF(T=3)"),
                                ("VoI-OSR(lam=0.005)", "dPCA6-OGKF"),
                                ("VoI-OSR(lam=0.002)", "FULL64-interp-OGKF"),
                                ("VoI-OSR(lam=0.002)", "XY2-CVKF"),
                                ("VoI-OSR(lam=0.01)", "FULL64-interp-OGKF"),
                                ("Periodic-SVU6-OGKF", "Periodic-UXY4-OGKF")):
                map_a = {r: [(n_stores[(phy_mode, p["id"])][left][r][0], n_stores[(phy_mode, p["id"])][left][r][2]) for p in PROFILES] for r in r_list}
                map_b = {r: [(n_stores[(phy_mode, p["id"])][right][r][0], n_stores[(phy_mode, p["id"])][right][r][2]) for p in PROFILES] for r in r_list}
                c = paired_physical_block_contrast(map_a, map_b, r_list, truth_d, fov_d, starts_d)
                contrast_rows.append({"condition": "N0-N3-pooled", "phy": phy_mode, "scope": scope_name,
                                      "method": left, "comparator": right, **c})

    print("Running E1 SNR sweep (2..20 dB, uncoded & FEC)...", flush=True)
    for g_idx, (gname, _, _) in enumerate(ext_grid):
        for phy_mode in ("uncoded", "fec"):
            if (phy_mode == "uncoded" and gname in ("S02", "S04", "S06")) or (phy_mode == "fec" and gname in ("S16",)):
                continue
            eval_condition(gname, phy_mode, lambda info, i=g_idx: (info["ext_radio"], i), full_baselines=False)
            # Also evaluate FULL64-interp-OGKF at key SNR points (8, 10, 14, 20 uncoded; 2, 4, 8, 10, 14, 20 FEC)
            if (phy_mode == "uncoded" and gname in ("S08", "S10", "S14", "S20")) or (phy_mode == "fec" and gname in ("S02", "S04", "S08", "S10", "S14", "S20")):
                for scope_name, r_list in (("unseen", UNSEEN_DAY2), ("pooled", DAY2)):
                    rx_l, air_l, tr_l, fv_l = [], [], [], []
                    for rname in r_list:
                        info = rec_info[rname]
                        ch_1 = channel_slice(info["ext_radio"], g_idx)
                        if phy_mode == "fec":
                            d64, s64, _ = conv_fec_route(ch_1, 64, retry=True)
                            d64, a64 = d64[:, 0], s64[:, 0] / 20.0
                        else:
                            r64 = route_link(ch_1, 64, retry=True)
                            d64, a64 = r64.delivered[:, 0], r64.tx_samples[:, 0] / 20.0
                        f_mu, f_cov, f_gam = full64_causal_interp_raw(info["rec"].frames, d64, init_frame_day1,
                                                                      info["starts"], info["hoc_hist"], hoc_model, hoc_prep, cal)
                        st_full, _ = run_remote_og_kf_on_observations(f_mu, f_cov, f_gam, d64, info["rec"].time, info["starts"],
                                                                      beta_v, sigma_a, beta_r=beta_r, gamma_min=GAMMA_MIN, fq=info["fq"])
                        rx_l.append(st_full[:, :2]); air_l.append(a64); tr_l.append(info["rec"].xy); fv_l.append(info["rec"].in_fov)
                    m = trajectory_metrics(np.concatenate(rx_l), np.concatenate(tr_l),
                                           np.ones(sum(len(x) for x in air_l), bool), np.concatenate(air_l), np.concatenate(fv_l))
                    pareto_rows.append({"condition": gname, "phy": phy_mode, "scope": scope_name, "method": "FULL64-interp-OGKF", **m})

    # --- E2: FOV-Boundary Transitions & Regime Duty Cycle (N0-N3 Uncoded) ---
    print("Running E2: FOV-boundary transitions...", flush=True)
    for scope_name, r_list in (("unseen", UNSEEN_DAY2), ("pooled", DAY2)):
        for mname in ("XY2-CVKF", "ET-KF(d=1)", "Periodic-SVU6-OGKF", "VoI-OSR(lam=0.005)", "VoI-OSR(lam=0.01)"):
            rx_cat = np.concatenate([n_stores[("uncoded", p["id"])][mname][r][0] for r in r_list for p in PROFILES])
            tx_cat = np.concatenate([n_stores[("uncoded", p["id"])][mname][r][1] for r in r_list for p in PROFILES])
            tr_cat = np.concatenate([rec_info[r]["rec"].xy for r in r_list for _ in PROFILES])
            d_inf = np.max(np.abs(tr_cat - SENSOR_XY), axis=1)
            err = np.linalg.norm(rx_cat - tr_cat, axis=1)
            # 1) Spatial strata: core <= 0.81, rim (0.81, 1.443], outside > 1.443
            for reg_name, mask in (("core", d_inf <= 0.81), ("rim", (d_inf > 0.81) & (d_inf <= 1.443376)), ("outside", d_inf > 1.443376)):
                fov_rows.append({"scope": scope_name, "method": mname, "stratum": reg_name, "rows": int(mask.sum()),
                                 "rmse_m": float(np.sqrt(np.mean(err[mask] ** 2))),
                                 "median_m": float(np.median(err[mask])),
                                 "tx_rate": float(np.mean(tx_cat[mask]))})
            # 2) Post-exit time windows [0, 1s], (1s, 2s], (2s, 4s] after crossing out of FOV
            exit_errs, exit_txs = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}
            for r in r_list:
                rec = rec_info[r]["rec"]
                exits = np.flatnonzero(rec.in_fov[:-1] & ~rec.in_fov[1:]) + 1
                for p in PROFILES:
                    rx_p, tx_p, _ = n_stores[("uncoded", p["id"])][mname][r]
                    ep = np.linalg.norm(rx_p - rec.xy, axis=1)
                    for ex in exits:
                        t0 = rec.time[ex]
                        for k_bin, (lo_s, hi_s) in enumerate(((0.0, 1.0), (1.0, 2.0), (2.0, 4.0))):
                            sub = np.arange(ex, min(len(rec.xy), ex + 50))
                            sub = sub[(rec.time[sub] - t0 >= lo_s) & (rec.time[sub] - t0 < hi_s) & ~rec.in_fov[sub]]
                            if sub.size:
                                exit_errs[k_bin].append(ep[sub])
                                exit_txs[k_bin].append(tx_p[sub])
            for k_bin, label in ((0, "exit_0_1s"), (1, "exit_1_2s"), (2, "exit_2_4s")):
                ec = np.concatenate(exit_errs[k_bin])
                tc = np.concatenate(exit_txs[k_bin])
                fov_rows.append({"scope": scope_name, "method": mname, "stratum": label, "rows": int(len(ec)),
                                 "rmse_m": float(np.sqrt(np.mean(ec ** 2))),
                                 "median_m": float(np.median(ec)),
                                 "tx_rate": float(np.mean(tc))})

    # --- E3: Calibration Evaluation & 6-Stage Ablation ---
    print("Running E3: calibration & ablation...", flush=True)
    cal_rows = []
    for scope_name, r_list in (("unseen", UNSEEN_DAY2), ("pooled", DAY2), ("coat", ("coat",))):
        if scope_name == "coat":
            with np.load(args.hoc_dir / "coat-raw.npz") as raw_arc:
                mu_c, cov_c, gam_c = decode(raw_arc["raw"], cal)
                tr_c, fv_c = raw_arc["truth"], raw_arc["in_fov"]
        else:
            mu_c = np.concatenate([rec_info[r]["mu"] for r in r_list])
            cov_c = np.concatenate([rec_info[r]["cov"] for r in r_list])
            gam_c = np.concatenate([rec_info[r]["gamma"] for r in r_list])
            tr_c = np.concatenate([rec_info[r]["rec"].xy for r in r_list])
            fv_c = np.concatenate([rec_info[r]["rec"].in_fov for r in r_list])
        anees_in = float(np.mean(nees(mu_c[fv_c], cov_c[fv_c], tr_c[fv_c])) / 2.0)
        cal_rows.append({"scope": scope_name, "rows": int(len(tr_c)), "anees_inside": anees_in,
                         "ece_gamma": ece_score(gam_c, fv_c), "gamma_in": float(gam_c[fv_c].mean()),
                         "gamma_out": float(gam_c[~fv_c].mean())})
    # Also evaluate HOC-Net mu + CVKF (A2) and Pure-Singer Soft-Gated SVU6 (A3) on N0-N3
    pure_bundles = {
        rname: prepare_voi_bundle(rec_info[rname]["mu"], rec_info[rname]["cov"], rec_info[rname]["gamma"],
                                  rec_info[rname]["rec"].time, rec_info[rname]["starts"], beta_v, sigma_a,
                                  beta_r=0.0, gamma_min=0.0, formats=(4, 6))
        for rname in DAY2
    }
    for scope_name, r_list in (("unseen", UNSEEN_DAY2), ("pooled", DAY2)):
        rx_a2, air_a2, tr_a2, fv_a2 = [], [], [], []
        rx_a3, tx_a3, air_a3 = [], [], []
        for rname in r_list:
            info = rec_info[rname]
            rec, starts = info["rec"], info["starts"]
            for p_idx, prof in enumerate(PROFILES):
                ch_1 = channel_slice(info["radio"], p_idx)
                r2 = route_link(ch_1, 2, retry=True)
                st_a2 = run_cv_kf(info["mu"], sigma_xy2_val, r2.delivered[:, 0], rec.time, starts,
                                  beta_v, sigma_a, fq=info["fq_singer"])
                rx_a2.append(st_a2[:, :2]); air_a2.append(r2.tx_samples[:, 0] / 20.0)
                tr_a2.append(rec.xy); fv_a2.append(rec.in_fov)

                r4, r6 = route_link(ch_1, 4, retry=True), route_link(ch_1, 6, retry=True)
                res_a3 = simulate_voi_osr(info["mu"], info["cov"], info["gamma"], rec.time, starts,
                                          beta_v, sigma_a,
                                          {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                                           6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)},
                                          nom_costs[("uncoded", prof["id"])], beta_r=0.0, gamma_min=0.0,
                                          formats=(4, 6), lam=0.0, precomputed=pure_bundles[rname])
                rx_a3.append(res_a3.rx_states[:, :2]); tx_a3.append(res_a3.transmitted); air_a3.append(res_a3.airtime_us)
        tr_cat, fv_cat = np.concatenate(tr_a2), np.concatenate(fv_a2)
        m_a2 = trajectory_metrics(np.concatenate(rx_a2), tr_cat,
                                  np.ones(sum(len(x) for x in air_a2), bool), np.concatenate(air_a2), fv_cat)
        ablation_rows.append({"stage": "A2-HOCmu-CVKF", "scope": scope_name, **m_a2})
        m_a3 = trajectory_metrics(np.concatenate(rx_a3), tr_cat,
                                  np.concatenate(tx_a3), np.concatenate(air_a3), fv_cat)
        ablation_rows.append({"stage": "A3-PureSinger-SVU6", "scope": scope_name, **m_a3})
    for stage_lbl, m_key in (("A0-XY2-hold", "XY2-hold"), ("A1-XY2-CVKF", "XY2-CVKF"),
                             ("A4-Confined-UXY4", "Periodic-UXY4-OGKF"),
                             ("A5-Confined-SVU6", "Periodic-SVU6-OGKF"),
                             ("A6-VoI-OSR-0.005", "VoI-OSR(lam=0.005)"),
                             ("A7-VoI-OSR-0.01", "VoI-OSR(lam=0.01)")):
        row_match = [r for r in pareto_rows if r["condition"] == "N0-N3-pooled" and r["phy"] == "uncoded" and r["method"] == m_key]
        for rm in row_match:
            ablation_rows.append({"stage": stage_lbl, **{k: v for k, v in rm.items() if k not in ("condition", "phy", "method")}})

    # --- E4: LOSO, Winter Coat, and Vacant Study Pod ---
    print("Running E4: LOSO, Coat & Vacant Study Pod...", flush=True)
    loso_rows, coat_rows, pod_rows = [], [], []
    for ordinal, name in enumerate(DAY2, 1):
        rec = data[name]
        starts = rec_info[name]["starts"]
        with np.load(args.loso_dir / f"{name}-raw.npz") as larc:
            l_raw = larc["raw"]
        l_cal_d = load_json(args.loso_dir / f"{name}-calibration.json")
        l_cal = Calibration(float(l_cal_d["tau_gamma"]), float(l_cal_d["tau_sigma"]))
        l_sin = load_json(args.loso_dir / f"{name}-singer.json")
        mu_l, cov_l, gam_l = decode(l_raw, l_cal)
        bv_l, sa_l = float(l_sin["beta_v"]), float(l_sin["sigma_a"])
        br_l = workspace_reversion_rate(bv_l, sa_l)
        l_bundle = prepare_voi_bundle(mu_l, cov_l, gam_l, rec.time, starts, bv_l, sa_l,
                                      beta_r=br_l, gamma_min=GAMMA_MIN, formats=(4, 6))
        radio = rec_info[name]["radio"]
        for p_idx, prof in enumerate(PROFILES):
            pid = prof["id"]
            ch_1 = channel_slice(radio, p_idx)
            r4 = route_link(ch_1, 4, retry=True)
            r6 = route_link(ch_1, 6, retry=True)
            d4, a4 = r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0
            d6, a6 = r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0
            exp_c = nom_costs[("uncoded", pid)]
            for lam in (0.0, 0.005, 0.01):
                res_l = simulate_voi_osr(mu_l, cov_l, gam_l, rec.time, starts, bv_l, sa_l,
                                         {4: (d4, a4), 6: (d6, a6)}, exp_c, beta_r=br_l, gamma_min=GAMMA_MIN,
                                         voi_gamma_power=VOI_GAMMA_POWER, formats=(4, 6), lam=lam,
                                         precomputed=l_bundle)
                m_l = trajectory_metrics(res_l.rx_states[:, :2], rec.xy, res_l.transmitted, res_l.airtime_us, rec.in_fov)
                loso_rows.append({"held_out": name, "profile": pid, "lam": lam, **m_l})

    # Coat trace (7,708 rows)
    coat_rec = data["coat"]
    coat_starts = np.flatnonzero(np.r_[True, (np.diff(coat_rec.time) > .5) | (np.diff(coat_rec.index) != 1)])
    with np.load(args.hoc_dir / "coat-raw.npz") as carc:
        mu_ct, cov_ct, gam_ct = decode(carc["raw"], cal)
    coat_fq_singer = precompute_singer_sequence(coat_rec.time, beta_v, sigma_a, beta_r=0.0)
    coat_bundle = prepare_voi_bundle(mu_ct, cov_ct, gam_ct, coat_rec.time, coat_starts, beta_v, sigma_a,
                                     beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
    coat_radio = flat_channel(len(coat_rec.xy), coat_starts, 12005)
    # Also compute frozen original CNN-LSTM on coat for XY2-CVKF
    coat_lstm_xy = infer_lstm(orig_lstm, orig_prep.apply(coat_rec.frames), temporal_indices(coat_rec, 10))
    coat_xy2_ideal = coordinates(coordinate_bytes(coat_lstm_xy, 2))
    for p_idx, prof in enumerate(PROFILES):
        pid = prof["id"]
        ch_1 = channel_slice(coat_radio, p_idx)
        r2, r4, r6 = (route_link(ch_1, b, retry=True) for b in (2, 4, 6))
        st_cv = run_cv_kf(coat_xy2_ideal, sigma_xy2_val, r2.delivered[:, 0], coat_rec.time, coat_starts, beta_v, sigma_a,
                          fq=coat_fq_singer)
        coat_rows.append({"profile": pid, "method": "XY2-CVKF",
                          **trajectory_metrics(st_cv[:, :2], coat_rec.xy, np.ones(len(coat_rec.xy), bool), r2.tx_samples[:, 0] / 20.0, coat_rec.in_fov)})
        for lam in (0.0, 0.005, 0.01):
            res_ct = simulate_voi_osr(mu_ct, cov_ct, gam_ct, coat_rec.time, coat_starts, beta_v, sigma_a,
                                      {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                                       6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)},
                                      nom_costs[("uncoded", pid)], beta_r=beta_r, gamma_min=GAMMA_MIN,
                                      voi_gamma_power=VOI_GAMMA_POWER, formats=(4, 6), lam=lam,
                                      precomputed=coat_bundle)
            coat_rows.append({"profile": pid, "method": f"VoI-OSR(lam={lam:g})",
                              **trajectory_metrics(res_ct.rx_states[:, :2], coat_rec.xy, res_ct.transmitted, res_ct.airtime_us, coat_rec.in_fov)})

    # Vacant Study Pod (2,413 empty frames)
    with np.load(args.hoc_dir / "vacant-pod-raw.npz") as parc:
        mu_p, cov_p, gam_p = decode(parc["raw"], cal)
        t_p = parc["time"]
    pod_starts = np.flatnonzero(np.r_[True, np.diff(t_p) > 0.5])
    pod_fq_singer = precompute_singer_sequence(t_p, beta_v, sigma_a, beta_r=0.0)
    pod_bundle = prepare_voi_bundle(mu_p, cov_p, gam_p, t_p, pod_starts, beta_v, sigma_a,
                                    beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
    pod_radio = flat_channel(len(t_p), pod_starts, 12006)
    pod_cnn_xy = None
    if args.vacant_pod is not None and args.vacant_pod.exists():
        _, p_frames_full, p_times_full, p_idx_full = load_vacant_pod(args.vacant_pod)
        from types import SimpleNamespace
        p_hist_cnn = temporal_indices(SimpleNamespace(time=p_times_full, index=p_idx_full), 10)
        p_hist_cnn[32:] = np.maximum(p_hist_cnn[32:], 32)
        pod_cnn_xy = infer_lstm(orig_lstm, orig_prep.apply(p_frames_full), p_hist_cnn)[32:]
    for p_idx, prof in enumerate(PROFILES):
        pid = prof["id"]
        ch_1 = channel_slice(pod_radio, p_idx)
        r2, r4, r6 = (route_link(ch_1, b, retry=True) for b in (2, 4, 6))
        _, tx_et, _, air_et = run_et_kf(mu_p, sigma_xy2_val, t_p, pod_starts, beta_v, sigma_a,
                                        r2.delivered[:, 0], r2.tx_samples[:, 0] / 20.0, 1.0,
                                        fq=pod_fq_singer)
        pod_rows.append({"profile": pid, "method": "ET-KF-HOC(d=1)", "frames": len(t_p),
                         "tx_rate": float(tx_et.mean()), "airtime_us": float(air_et.mean())})
        if pod_cnn_xy is not None:
            _, tx_etc, _, air_etc = run_et_kf(pod_cnn_xy, sigma_xy2_val, t_p, pod_starts, beta_v, sigma_a,
                                              r2.delivered[:, 0], r2.tx_samples[:, 0] / 20.0, 1.0,
                                              fq=pod_fq_singer)
            pod_rows.append({"profile": pid, "method": "ET-KF-CNN(d=1)", "frames": len(t_p),
                             "tx_rate": float(tx_etc.mean()), "airtime_us": float(air_etc.mean())})
        pod_rows.append({"profile": pid, "method": "Periodic-XY2", "frames": len(t_p),
                         "tx_rate": 1.0, "airtime_us": float(r2.tx_samples[:, 0].mean() / 20.0)})
        for pw_p, lam in ((1.0, 0.002), (1.0, 0.005), (1.0, 0.01), (2.0, 0.002)):
            res_p = simulate_voi_osr(mu_p, cov_p, gam_p, t_p, pod_starts, beta_v, sigma_a,
                                     {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                                      6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)},
                                     nom_costs[("uncoded", pid)], beta_r=beta_r, gamma_min=GAMMA_MIN,
                                     voi_gamma_power=pw_p, formats=(4, 6), lam=lam,
                                     precomputed=pod_bundle)
            tag_p = f"VoI-OSR(lam={lam:g})" if pw_p == 1.0 else f"VoI-OSR-q(lam={lam:g})"
            pod_rows.append({"profile": pid, "method": tag_p, "frames": len(t_p),
                             "tx_rate": float(res_p.transmitted.mean()), "airtime_us": float(res_p.airtime_us.mean())})

    # --- E5: Reverse-Link Imperfect ACK & Burst Erasure Stress (N2 Profile, Unseen S2-S4) ---
    print("Running E5: ACK loss & burst erasure stress...", flush=True)
    ack_rows = []
    for p_ack in (1.0, 0.9, 0.7, 0.5):
        for persist in (0.35, 0.75, 0.90):
            if p_ack < 1.0 and persist != 0.35:
                continue
            rx_l, tx_l, air_l, tr_l, fv_l, mir_l = [], [], [], [], [], []
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]
                rec, starts = info["rec"], info["starts"]
                if persist == 0.35:
                    ch_1 = channel_slice(info["radio"], 2)  # N2
                else:
                    # Override erasure persistence on N2
                    rng_e = np.random.default_rng(33000 + DAY2.index(rname))
                    er_new = paired_erasure(rng_e.random((len(rec.xy), 1, 3)), np.array([0.10]), persist)
                    r_base = channel_slice(info["radio"], 2)
                    ch_1 = ChannelDraws(r_base.synchronized, er_new, None, r_base.quality_db, r_base.true_snr_db,
                                        r_base.residual_db, r_base.pair_log_success, r_base.decoder_uniform, r_base.estimator_available)
                r4, r6 = route_link(ch_1, 4, retry=True), route_link(ch_1, 6, retry=True)
                res_e5 = simulate_voi_osr(info["mu"], info["cov"], info["gamma"], rec.time, starts, beta_v, sigma_a,
                                          {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                                           6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)},
                                          nom_costs[("uncoded", "N2")], beta_r=beta_r, gamma_min=GAMMA_MIN,
                                          voi_gamma_power=VOI_GAMMA_POWER, formats=(4, 6), lam=0.005, p_ack=p_ack,
                                          precomputed=info["bundle"])
                rx_l.append(res_e5.rx_states[:, :2]); tx_l.append(res_e5.transmitted); air_l.append(res_e5.airtime_us)
                tr_l.append(rec.xy); fv_l.append(rec.in_fov); mir_l.append(res_e5.mirror_states[:, :2])
            m5 = trajectory_metrics(np.concatenate(rx_l), np.concatenate(tr_l), np.concatenate(tx_l),
                                    np.concatenate(air_l), np.concatenate(fv_l))
            desync = float(np.sqrt(np.mean(np.sum((np.concatenate(rx_l) - np.concatenate(mir_l)) ** 2, axis=1))))
            ack_rows.append({"profile": "N2", "p_ack": p_ack, "erasure_persistence": persist,
                             "mirror_desync_rmse_m": desync, **m5})

    # --- E6: Singer & Horizon Sensitivity (Pooled N0-N3, Unseen S2-S4) ---
    print("Running E6: sensitivity grid...", flush=True)
    sens_rows = []
    for bv_scale in (0.7, 1.0, 1.3):
        for sa_scale in (0.7, 1.0, 1.3):
            if bv_scale != 1.0 and sa_scale != 1.0:
                continue
            bv_s, sa_s = beta_v * bv_scale, sigma_a * sa_scale
            br_s = workspace_reversion_rate(bv_s, sa_s)
            sens_bundles = {
                rname: prepare_voi_bundle(rec_info[rname]["mu"], rec_info[rname]["cov"], rec_info[rname]["gamma"],
                                          rec_info[rname]["rec"].time, rec_info[rname]["starts"],
                                          bv_s, sa_s, beta_r=br_s, gamma_min=GAMMA_MIN, formats=(4, 6))
                for rname in UNSEEN_DAY2
            }
            for h_k in ((1, 3, 5, 10) if bv_scale == 1.0 and sa_scale == 1.0 else (5,)):
                rx_l, tx_l, air_l, tr_l, fv_l = [], [], [], [], []
                for rname in UNSEEN_DAY2:
                    info = rec_info[rname]
                    rec, starts = info["rec"], info["starts"]
                    for p_idx, prof in enumerate(PROFILES):
                        ch_1 = channel_slice(info["radio"], p_idx)
                        r4, r6 = route_link(ch_1, 4, retry=True), route_link(ch_1, 6, retry=True)
                        res_s = simulate_voi_osr(info["mu"], info["cov"], info["gamma"], rec.time, starts,
                                                 bv_s, sa_s,
                                                 {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                                                  6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)},
                                                 nom_costs[("uncoded", prof["id"])], beta_r=br_s, gamma_min=GAMMA_MIN,
                                                 voi_gamma_power=VOI_GAMMA_POWER, formats=(4, 6), lam=0.005,
                                                 horizon=h_k, precomputed=sens_bundles[rname])
                        rx_l.append(res_s.rx_states[:, :2]); tx_l.append(res_s.transmitted); air_l.append(res_s.airtime_us)
                        tr_l.append(rec.xy); fv_l.append(rec.in_fov)
                m6 = trajectory_metrics(np.concatenate(rx_l), np.concatenate(tr_l), np.concatenate(tx_l),
                                        np.concatenate(air_l), np.concatenate(fv_l))
                sens_rows.append({"beta_scale": bv_scale, "sigma_a_scale": sa_scale, "horizon_K": h_k, **m6})

    # --- E7: INT8 Quantization & Compute/Energy Audit ---
    print("Running E7: INT8 quantization & energy proxy...", flush=True)
    q_model = torch.ao.quantization.quantize_dynamic(hoc_model, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8).eval()
    fp32_bytes = sum(p.numel() * p.element_size() for p in hoc_model.state_dict().values())
    args.output.mkdir(parents=True, exist_ok=True)
    s2 = data["day2-S2"]
    s2_feat = hoc_prep.apply(s2.frames)
    s2_aux = contrast_features(s2_feat)
    s2_hist = rec_info["day2-S2"]["hoc_hist"]
    raw_q = raw_outputs(q_model, s2_feat, s2_aux, s2_hist)
    mu_q, cov_q, gam_q = decode(raw_q, cal)
    q_bundle = prepare_voi_bundle(mu_q, cov_q, gam_q, s2.time, rec_info["day2-S2"]["starts"],
                                  beta_v, sigma_a, beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
    rx_fp_l, tx_fp_l, air_fp_l = [], [], []
    rx_q_l, tx_q_l, air_q_l = [], [], []
    for p_idx, prof in enumerate(PROFILES):
        ch_1 = channel_slice(rec_info["day2-S2"]["radio"], p_idx)
        r4, r6 = route_link(ch_1, 4, retry=True), route_link(ch_1, 6, retry=True)
        rfp = simulate_voi_osr(rec_info["day2-S2"]["mu"], rec_info["day2-S2"]["cov"], rec_info["day2-S2"]["gamma"],
                               s2.time, rec_info["day2-S2"]["starts"], beta_v, sigma_a,
                               {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                                6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)},
                               nom_costs[("uncoded", prof["id"])], beta_r=beta_r, gamma_min=GAMMA_MIN,
                               voi_gamma_power=VOI_GAMMA_POWER, formats=(4, 6), lam=0.005,
                               precomputed=rec_info["day2-S2"]["bundle"])
        rx_fp_l.append(rfp.rx_states[:, :2]); tx_fp_l.append(rfp.transmitted); air_fp_l.append(rfp.airtime_us)
        rq = simulate_voi_osr(mu_q, cov_q, gam_q, s2.time, rec_info["day2-S2"]["starts"], beta_v, sigma_a,
                              {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                               6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)},
                              nom_costs[("uncoded", prof["id"])], beta_r=beta_r, gamma_min=GAMMA_MIN,
                              voi_gamma_power=VOI_GAMMA_POWER, formats=(4, 6), lam=0.005,
                              precomputed=q_bundle)
        rx_q_l.append(rq.rx_states[:, :2]); tx_q_l.append(rq.transmitted); air_q_l.append(rq.airtime_us)
    m_fp = trajectory_metrics(np.concatenate(rx_fp_l), np.tile(s2.xy, (4, 1)),
                              np.concatenate(tx_fp_l), np.concatenate(air_fp_l), np.tile(s2.in_fov, 4))
    m_q = trajectory_metrics(np.concatenate(rx_q_l), np.tile(s2.xy, (4, 1)),
                             np.concatenate(tx_q_l), np.concatenate(air_q_l), np.tile(s2.in_fov, 4))
    # Host batch-one inference timing
    x_t, a_t = torch.from_numpy(s2_feat), torch.from_numpy(s2_aux)
    timings = {}
    for label, net in (("HOCNet-FP32", hoc_model), ("HOCNet-INT8", q_model)):
        with torch.inference_mode():
            for idx in range(50, 82):
                net(x_t[s2_hist[idx:idx + 1]], a_t[idx:idx + 1])
            el = []
            for idx in range(82, 322):
                t0 = perf_counter_ns()
                net(x_t[s2_hist[idx:idx + 1]], a_t[idx:idx + 1])
                el.append((perf_counter_ns() - t0) / 1e6)
        timings[label] = (float(np.median(el)), float(np.quantile(el, 0.95)))

    # --- E8: Matched Scheduler Controls, Risk-Derived Ablations, Format Isolation & Autocorrelation ---
    print("Running E8: matched schedulers, strata & temporal autocorrelation...", flush=True)
    matched_rows, matched_strata_rows, matched_contrast_rows, autocorr_rows = [], [], [], []
    # 1) Temporal autocorrelation + empirical cov bound audit
    for rname in ("day1", *DAY2):
        rec = data[rname]
        with np.load(args.hoc_dir / f"{rname}-raw.npz") as z:
            mu_a, cov_a, _ = decode(z["raw"], cal)
        err_a = rec.xy - mu_a
        L_a = np.linalg.cholesky(cov_a)
        w_a = np.linalg.solve(L_a, err_a[..., None])[..., 0]
        fv_a = rec.in_fov
        dt_ok = np.r_[False, (np.diff(rec.time) <= 0.5) & (np.diff(rec.index) == 1)]
        seg = np.cumsum(~dt_ok)
        lag_d = {}
        for lag in (1, 2, 5, 10, 20):
            ok = fv_a[lag:] & fv_a[:-lag] & (seg[lag:] == seg[:-lag])
            lag_d[f"r_raw_L{lag}"] = float(np.corrcoef(err_a[:-lag][ok].ravel(), err_a[lag:][ok].ravel())[0, 1])
            lag_d[f"r_white_L{lag}"] = float(np.corrcoef(w_a[:-lag][ok].ravel(), w_a[lag:][ok].ravel())[0, 1])
        anees_a = float(np.mean(nees(mu_a[fv_a], cov_a[fv_a], rec.xy[fv_a])) / 2.0)
        autocorr_rows.append({"recording": rname, "in_fov_rows": int(fv_a.sum()), "anees_inside": anees_a, **lag_d})

    # Precompute Unseen Day-2 & Vacant Pod links for both Uncoded and FEC
    pod_links = {}
    for phy_m in ("uncoded", "fec"):
        for p_idx, p in enumerate(PROFILES):
            ch1 = channel_slice(pod_radio, p_idx)
            if phy_m == "fec":
                d4, s4, _ = conv_fec_route(ch1, 4, retry=True)
                d6, s6, _ = conv_fec_route(ch1, 6, retry=True)
                pod_links[(phy_m, p["id"])] = {4: (d4[:, 0], s4[:, 0] / 20.0), 6: (d6[:, 0], s6[:, 0] / 20.0)}
            else:
                r4, r6 = route_link(ch1, 4, retry=True), route_link(ch1, 6, retry=True)
                pod_links[(phy_m, p["id"])] = {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                                               6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)}

    unseen_links = {}
    for phy_m in ("uncoded", "fec"):
        for rname in UNSEEN_DAY2:
            info = rec_info[rname]
            for p_idx, p in enumerate(PROFILES):
                ch1 = channel_slice(info["radio"], p_idx)
                if phy_m == "fec":
                    d4, s4, _ = conv_fec_route(ch1, 4, retry=True)
                    d6, s6, _ = conv_fec_route(ch1, 6, retry=True)
                    unseen_links[(phy_m, rname, p["id"])] = {4: (d4[:, 0], s4[:, 0] / 20.0), 6: (d6[:, 0], s6[:, 0] / 20.0)}
                else:
                    r4, r6 = route_link(ch1, 4, retry=True), route_link(ch1, 6, retry=True)
                    unseen_links[(phy_m, rname, p["id"])] = {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
                                                             6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)}

    truth_u = {r: rec_info[r]["rec"].xy for r in UNSEEN_DAY2}
    fov_u = {r: rec_info[r]["rec"].in_fov for r in UNSEEN_DAY2}
    starts_u = {r: rec_info[r]["starts"] for r in UNSEEN_DAY2}

    matched_specs = [
        ("Periodic-SVU6(T=1)", "simple", {"policy": "periodic", "param": 1, "fmt": 6}),
        ("Periodic-SVU6(T=3)", "simple", {"policy": "periodic", "param": 3, "fmt": 6}),
        ("Periodic-SVU6(T=6)", "simple", {"policy": "periodic", "param": 6, "fmt": 6}),
        ("Periodic-SVU6(T=10)", "simple", {"policy": "periodic", "param": 10, "fmt": 6}),
        ("Random-SVU6(p=0.162)", "simple", {"policy": "random", "param": 0.162, "fmt": 6}),
        ("Random-SVU6(p=0.132)", "simple", {"policy": "random", "param": 0.132, "fmt": 6}),
        ("Random-SVU6(p=0.105)", "simple", {"policy": "random", "param": 0.105, "fmt": 6}),
        ("StatePosDiff(tau=0.15)", "simple", {"policy": "state_pos_diff", "param": 0.15, "fmt": 6}),
        ("StatePosDiff(tau=0.25)", "simple", {"policy": "state_pos_diff", "param": 0.25, "fmt": 6}),
        ("StatePosDiff(tau=0.35)", "simple", {"policy": "state_pos_diff", "param": 0.35, "fmt": 6}),
        ("HOC-Innov(d=0.5)", "simple", {"policy": "hoc_innov", "param": 0.5, "fmt": 6}),
        ("HOC-Innov(d=0.7)", "simple", {"policy": "hoc_innov", "param": 0.7, "fmt": 6}),
        ("HOC-Innov(d=1.5)", "simple", {"policy": "hoc_innov", "param": 1.5, "fmt": 6}),
        ("ObsGate-PosDiff(0.5,0.10)", "simple", {"policy": "obsgate_pos_diff", "gamma_th": 0.5, "param": 0.10, "fmt": 6}),
        ("ObsGate-PosDiff(0.5,0.18)", "simple", {"policy": "obsgate_pos_diff", "gamma_th": 0.5, "param": 0.18, "fmt": 6}),
        ("ObsGate-PosDiff(0.5,0.28)", "simple", {"policy": "obsgate_pos_diff", "gamma_th": 0.5, "param": 0.28, "fmt": 6}),
        ("ObsGate-PosDiff(0.3,0.20)", "simple", {"policy": "obsgate_pos_diff", "gamma_th": 0.3, "param": 0.20, "fmt": 6}),
        ("ObsGate-Innov(0.5,0.7)", "simple", {"policy": "obsgate_innov", "gamma_th": 0.5, "param": 0.7, "fmt": 6}),
        ("ObsGate-Innov(0.5,0.9)", "simple", {"policy": "obsgate_innov", "gamma_th": 0.5, "param": 0.9, "fmt": 6}),
        ("VoI-NoOG(pw=0,lam=0.01)", "voi_noog", {"pw": 0.0, "lam": 0.01, "formats": (4, 6)}),
        ("VoI-NoOG(pw=0,lam=0.02)", "voi_noog", {"pw": 0.0, "lam": 0.02, "formats": (4, 6)}),
        ("VoI-NoOG(pw=0,lam=0.04)", "voi_noog", {"pw": 0.0, "lam": 0.04, "formats": (4, 6)}),
        ("VoI-Trace(lam=0.005)", "cov_voi", {"mode": "trace", "lam": 0.005}),
        ("VoI-Trace(lam=0.01)", "cov_voi", {"mode": "trace", "lam": 0.01}),
        ("VoI-Trace(lam=0.015)", "cov_voi", {"mode": "trace", "lam": 0.015}),
        ("VoI-Trace(lam=0.025)", "cov_voi", {"mode": "trace", "lam": 0.025}),
        ("VoI-LogDet(lam=0.02)", "cov_voi", {"mode": "logdet", "lam": 0.02}),
        ("VoI-LogDet(lam=0.04)", "cov_voi", {"mode": "logdet", "lam": 0.04}),
        ("VoI-LogDet(lam=0.06)", "cov_voi", {"mode": "logdet", "lam": 0.06}),
        ("VoI-MSE+Trace(lam=0.015)", "cov_voi", {"mode": "mse_trace", "lam": 0.015}),
        ("VoI-MSE+Trace(lam=0.025)", "cov_voi", {"mode": "mse_trace", "lam": 0.025}),
        ("VoI-MSE+Trace(lam=0.04)", "cov_voi", {"mode": "mse_trace", "lam": 0.04}),
        ("VoI-MSE+Trace(lam=0.06)", "cov_voi", {"mode": "mse_trace", "lam": 0.06}),
        ("VoI-1Step(pw=0,K=1,lam=0.001)", "voi", {"pw": 0.0, "lam": 0.001, "formats": (4, 6), "cond_ref": False, "horizon": 1}),
        ("VoI-1Step(pw=0,K=1,lam=0.002)", "voi", {"pw": 0.0, "lam": 0.002, "formats": (4, 6), "cond_ref": False, "horizon": 1}),
        ("VoI-1Step(pw=0,K=1,lam=0.003)", "voi", {"pw": 0.0, "lam": 0.003, "formats": (4, 6), "cond_ref": False, "horizon": 1}),
        ("VoI-1Step(pw=0,K=1,lam=0.005)", "voi", {"pw": 0.0, "lam": 0.005, "formats": (4, 6), "cond_ref": False, "horizon": 1}),
        ("VoI-Unw(pw=0,lam=0.005)", "voi", {"pw": 0.0, "lam": 0.005, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Unw(pw=0,lam=0.008)", "voi", {"pw": 0.0, "lam": 0.008, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Unw(pw=0,lam=0.01)", "voi", {"pw": 0.0, "lam": 0.01, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Unw(pw=0,lam=0.015)", "voi", {"pw": 0.0, "lam": 0.015, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Unw(pw=0,lam=0.02)", "voi", {"pw": 0.0, "lam": 0.02, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Unw(pw=0,lam=0.03)", "voi", {"pw": 0.0, "lam": 0.03, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Sub(pw=0.5,lam=0.003)", "voi", {"pw": 0.5, "lam": 0.003, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Sub(pw=0.5,lam=0.005)", "voi", {"pw": 0.5, "lam": 0.005, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Sub(pw=0.5,lam=0.007)", "voi", {"pw": 0.5, "lam": 0.007, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Sub(pw=0.5,lam=0.01)", "voi", {"pw": 0.5, "lam": 0.01, "formats": (4, 6), "cond_ref": False}),
        ("VoI-Sub(pw=0.5,lam=0.015)", "voi", {"pw": 0.5, "lam": 0.015, "formats": (4, 6), "cond_ref": False}),
        ("ExactCondRisk(lam=0.005)", "voi", {"pw": 1.0, "lam": 0.005, "formats": (4, 6), "cond_ref": True}),
        ("ExactCondRisk(lam=0.007)", "voi", {"pw": 1.0, "lam": 0.007, "formats": (4, 6), "cond_ref": True}),
        ("ExactCondRisk(lam=0.01)", "voi", {"pw": 1.0, "lam": 0.01, "formats": (4, 6), "cond_ref": True}),
        ("ExactCondRisk(lam=0.015)", "voi", {"pw": 1.0, "lam": 0.015, "formats": (4, 6), "cond_ref": True}),
        ("VoI-OSR(pw=1,lam=0.002)", "voi", {"pw": 1.0, "lam": 0.002, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=1,lam=0.0035)", "voi", {"pw": 1.0, "lam": 0.0035, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=1,lam=0.005)", "voi", {"pw": 1.0, "lam": 0.005, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=1,lam=0.007)", "voi", {"pw": 1.0, "lam": 0.007, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=1,lam=0.01)", "voi", {"pw": 1.0, "lam": 0.01, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=1,lam=0.015)", "voi", {"pw": 1.0, "lam": 0.015, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=2,lam=0.001)", "voi", {"pw": 2.0, "lam": 0.001, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=2,lam=0.002)", "voi", {"pw": 2.0, "lam": 0.002, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=2,lam=0.003)", "voi", {"pw": 2.0, "lam": 0.003, "formats": (4, 6), "cond_ref": False}),
        ("VoI-OSR(pw=2,lam=0.004)", "voi", {"pw": 2.0, "lam": 0.004, "formats": (4, 6), "cond_ref": False}),
        ("Fixed-UXY4(pw=1,lam=0.005)", "voi", {"pw": 1.0, "lam": 0.005, "formats": (4,), "cond_ref": False}),
        ("Fixed-SVU6(pw=1,lam=0.005)", "voi", {"pw": 1.0, "lam": 0.005, "formats": (6,), "cond_ref": False}),
        ("Fixed-UXY4(pw=2,lam=0.002)", "voi", {"pw": 2.0, "lam": 0.002, "formats": (4,), "cond_ref": False}),
        ("Fixed-SVU6(pw=2,lam=0.002)", "voi", {"pw": 2.0, "lam": 0.002, "formats": (6,), "cond_ref": False}),
    ]
    strata_keep = {
        "Periodic-SVU6(T=6)", "Random-SVU6(p=0.132)", "StatePosDiff(tau=0.25)",
        "ObsGate-PosDiff(0.5,0.10)", "ObsGate-PosDiff(0.3,0.20)",
        "VoI-Trace(lam=0.01)", "VoI-LogDet(lam=0.04)", "VoI-MSE+Trace(lam=0.025)",
        "VoI-NoOG(pw=0,lam=0.02)", "VoI-1Step(pw=0,K=1,lam=0.002)",
        "VoI-Unw(pw=0,lam=0.01)", "VoI-Sub(pw=0.5,lam=0.007)",
        "ExactCondRisk(lam=0.005)", "VoI-OSR(pw=1,lam=0.005)", "VoI-OSR(pw=2,lam=0.002)",
    }

    pod_bundle_noog = prepare_voi_bundle(mu_p, cov_p, np.ones_like(gam_p), t_p, pod_starts, beta_v, sigma_a,
                                         beta_r=beta_r, gamma_min=GAMMA_MIN, formats=(4, 6))
    pod_s_loc1 = prepare_local_conditional_states(mu_p, cov_p, gam_p, pod_bundle.s_loc, pod_bundle.P_loc,
                                                  pod_bundle.F_all, pod_bundle.Q_all, pod_starts, beta_v, sigma_a, beta_r)
    for phy_m in ("uncoded", "fec"):
        m_trajs = {}
        for mname, kind, cfg in matched_specs:
            by_rp = {}
            rx_l, tx_l, air_l, tr_l, fv_l = [], [], [], [], []
            b4_cnt = b6_cnt = 0
            max_eig_p = 0.0
            for rname in UNSEEN_DAY2:
                info = rec_info[rname]; rec = info["rec"]
                rp_list = []
                for p_idx, prof in enumerate(PROFILES):
                    pid = prof["id"]
                    lnk = unseen_links[(phy_m, rname, pid)]
                    if kind == "simple":
                        rx_s, tx_s, _, air_s = run_matched_scheduler(
                            info["bundle"], info["mu"], info["cov"], info["gamma"], info["starts"],
                            beta_v, sigma_a, beta_r, lnk[cfg["fmt"]][0], lnk[cfg["fmt"]][1],
                            policy=cfg["policy"], param=cfg["param"], gamma_th=cfg.get("gamma_th", 0.5),
                            fmt=cfg["fmt"], seed=55000 + p_idx * 100 + UNSEEN_DAY2.index(rname),
                        )
                        rx_xy = rx_s[:, :2]
                        if cfg["fmt"] == 6:
                            b6_cnt += int(tx_s.sum())
                        else:
                            b4_cnt += int(tx_s.sum())
                    elif kind == "cov_voi":
                        rx_xy, tx_s, air_s = run_cov_voi(
                            info["bundle"], info["starts"], beta_v, sigma_a, beta_r,
                            lnk[6], nom_costs[(phy_m, pid)][6], cfg["lam"], mode=cfg["mode"],
                        )
                        b6_cnt += int(tx_s.sum())
                    elif kind == "voi_noog":
                        gam_ones = np.ones_like(info["gamma"])
                        res_m = simulate_voi_osr(
                            info["mu"], info["cov"], gam_ones, rec.time, info["starts"],
                            beta_v, sigma_a, lnk, nom_costs[(phy_m, pid)],
                            beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=0.0,
                            formats=cfg["formats"], lam=cfg["lam"], precomputed=info["bundle_noog"],
                        )
                        rx_xy, tx_s, air_s = res_m.rx_states[:, :2], res_m.transmitted, res_m.airtime_us
                        b4_cnt += int((res_m.selected_bytes == 4).sum())
                        b6_cnt += int((res_m.selected_bytes == 6).sum())
                        max_eig_p = max(max_eig_p, max_cov_eigenvalue(res_m.rx_covs))
                    else:
                        ref_st = info["s_loc1"] if cfg["cond_ref"] else None
                        res_m = simulate_voi_osr(
                            info["mu"], info["cov"], info["gamma"], rec.time, info["starts"],
                            beta_v, sigma_a, lnk, nom_costs[(phy_m, pid)],
                            beta_r=beta_r, gamma_min=GAMMA_MIN, voi_gamma_power=cfg["pw"],
                            formats=cfg["formats"], lam=cfg["lam"], horizon=cfg.get("horizon", 5),
                            precomputed=info["bundle"], reference_states=ref_st,
                        )
                        rx_xy, tx_s, air_s = res_m.rx_states[:, :2], res_m.transmitted, res_m.airtime_us
                        b4_cnt += int((res_m.selected_bytes == 4).sum())
                        b6_cnt += int((res_m.selected_bytes == 6).sum())
                        max_eig_p = max(max_eig_p, max_cov_eigenvalue(res_m.rx_covs))
                    rp_list.append((rx_xy, tx_s, air_s))
                    rx_l.append(rx_xy); tx_l.append(tx_s); air_l.append(air_s)
                    tr_l.append(rec.xy); fv_l.append(rec.in_fov)
                by_rp[rname] = rp_list
            m_trajs[mname] = by_rp

            # Vacant pod TX rate and airtime for this exact matched scheduler
            vp_txs, vp_airs = [], []
            for p_idx, prof in enumerate(PROFILES):
                pid = prof["id"]
                plnk = pod_links[(phy_m, pid)]
                if kind == "simple":
                    _, txp, _, airp = run_matched_scheduler(
                        pod_bundle, mu_p, cov_p, gam_p, pod_starts, beta_v, sigma_a, beta_r,
                        plnk[cfg["fmt"]][0], plnk[cfg["fmt"]][1], policy=cfg["policy"], param=cfg["param"],
                        gamma_th=cfg.get("gamma_th", 0.5), fmt=cfg["fmt"], seed=88000 + p_idx,
                    )
                    vp_txs.append(float(txp.mean()))
                    vp_airs.append(float(airp.mean()))
                elif kind == "cov_voi":
                    _, txp, airp = run_cov_voi(
                        pod_bundle, pod_starts, beta_v, sigma_a, beta_r,
                        plnk[6], nom_costs[(phy_m, pid)][6], cfg["lam"], mode=cfg["mode"],
                    )
                    vp_txs.append(float(txp.mean()))
                    vp_airs.append(float(airp.mean()))
                elif kind == "voi_noog":
                    res_mp = simulate_voi_osr(
                        mu_p, cov_p, np.ones_like(gam_p), t_p, pod_starts, beta_v, sigma_a,
                        plnk, nom_costs[(phy_m, pid)], beta_r=beta_r, gamma_min=GAMMA_MIN,
                        voi_gamma_power=0.0, formats=cfg["formats"], lam=cfg["lam"],
                        precomputed=pod_bundle_noog,
                    )
                    vp_txs.append(float(res_mp.transmitted.mean()))
                    vp_airs.append(float(res_mp.airtime_us.mean()))
                else:
                    ref_p = pod_s_loc1 if cfg["cond_ref"] else None
                    res_mp = simulate_voi_osr(
                        mu_p, cov_p, gam_p, t_p, pod_starts, beta_v, sigma_a,
                        plnk, nom_costs[(phy_m, pid)], beta_r=beta_r, gamma_min=GAMMA_MIN,
                        voi_gamma_power=cfg["pw"], formats=cfg["formats"], lam=cfg["lam"],
                        horizon=cfg.get("horizon", 5), precomputed=pod_bundle, reference_states=ref_p,
                    )
                    vp_txs.append(float(res_mp.transmitted.mean()))
                    vp_airs.append(float(res_mp.airtime_us.mean()))

            rx_cat_m = np.concatenate(rx_l)
            tr_cat_m = np.concatenate(tr_l)
            fv_cat_m = np.concatenate(fv_l)
            err_cat_m = np.linalg.norm(rx_cat_m - tr_cat_m, axis=1)
            d_inf_m = np.max(np.abs(tr_cat_m - SENSOR_XY), axis=1)
            core_msk = d_inf_m <= 0.81
            rim_msk = (d_inf_m > 0.81) & (d_inf_m <= 1.443376)
            met = trajectory_metrics(rx_cat_m, tr_cat_m, np.concatenate(tx_l), np.concatenate(air_l), fv_cat_m)
            matched_rows.append({
                "phy": phy_m, "method": mname, **met,
                "in_fov_median_m": float(np.median(err_cat_m[fv_cat_m])),
                "in_fov_p90_m": float(np.quantile(err_cat_m[fv_cat_m], 0.90)),
                "in_fov_within_0p5m": float(np.mean(err_cat_m[fv_cat_m] <= 0.5)),
                "core_rmse_m": float(np.sqrt(np.mean(err_cat_m[core_msk] ** 2))),
                "rim_rmse_m": float(np.sqrt(np.mean(err_cat_m[rim_msk] ** 2))),
                "vacant_pod_tx_rate": float(np.mean(vp_txs)),
                "vacant_pod_airtime_us": float(np.mean(vp_airs)),
                "b4_frac": float(b4_cnt / max(b4_cnt + b6_cnt, 1)),
                "max_eig_P_rx": max_eig_p if max_eig_p > 0.0 else "",
            })

            if mname in strata_keep:
                tr_cat = np.concatenate([rec_info[r]["rec"].xy for r in UNSEEN_DAY2 for _ in PROFILES])
                rx_cat = np.concatenate([by_rp[r][pi][0] for r in UNSEEN_DAY2 for pi in range(len(PROFILES))])
                tx_cat = np.concatenate([by_rp[r][pi][1] for r in UNSEEN_DAY2 for pi in range(len(PROFILES))])
                d_inf = np.max(np.abs(tr_cat - SENSOR_XY), axis=1)
                err = np.linalg.norm(rx_cat - tr_cat, axis=1)
                for rn, msk in (("core", d_inf <= 0.81), ("rim", (d_inf > 0.81) & (d_inf <= 1.443376)), ("outside", d_inf > 1.443376)):
                    matched_strata_rows.append({
                        "phy": phy_m, "method": mname, "stratum": rn, "rows": int(msk.sum()),
                        "rmse_m": float(np.sqrt(np.mean(err[msk] ** 2))),
                        "median_m": float(np.median(err[msk])), "tx_rate": float(np.mean(tx_cat[msk])),
                    })
                ex_e, ex_t = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}
                for r in UNSEEN_DAY2:
                    rec = rec_info[r]["rec"]
                    exits = np.flatnonzero(rec.in_fov[:-1] & ~rec.in_fov[1:]) + 1
                    for pi in range(len(PROFILES)):
                        ep = np.linalg.norm(by_rp[r][pi][0] - rec.xy, axis=1)
                        tp = by_rp[r][pi][1]
                        for ex in exits:
                            t0 = rec.time[ex]
                            sub = np.arange(ex, min(len(rec.xy), ex + 50))
                            for kb, (lo_s, hi_s) in enumerate(((0.0, 1.0), (1.0, 2.0), (2.0, 4.0))):
                                ss = sub[(rec.time[sub] - t0 >= lo_s) & (rec.time[sub] - t0 < hi_s) & ~rec.in_fov[sub]]
                                if ss.size:
                                    ex_e[kb].append(ep[ss]); ex_t[kb].append(tp[ss])
                for kb, lbl in ((0, "exit_0_1s"), (1, "exit_1_2s"), (2, "exit_2_4s")):
                    ec, tc = np.concatenate(ex_e[kb]), np.concatenate(ex_t[kb])
                    matched_strata_rows.append({
                        "phy": phy_m, "method": mname, "stratum": lbl, "rows": int(len(ec)),
                        "rmse_m": float(np.sqrt(np.mean(ec ** 2))),
                        "median_m": float(np.median(ec)), "tx_rate": float(np.mean(tc)),
                    })

        for left, right in (
            ("VoI-OSR(pw=1,lam=0.005)", "Periodic-SVU6(T=6)"),
            ("VoI-OSR(pw=1,lam=0.005)", "Random-SVU6(p=0.132)"),
            ("VoI-OSR(pw=1,lam=0.005)", "StatePosDiff(tau=0.25)"),
            ("VoI-OSR(pw=1,lam=0.005)", "ObsGate-PosDiff(0.5,0.10)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-Unw(pw=0,lam=0.01)"),
            ("VoI-OSR(pw=1,lam=0.01)", "VoI-Unw(pw=0,lam=0.02)"),
            ("VoI-Sub(pw=0.5,lam=0.007)", "VoI-Unw(pw=0,lam=0.01)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-1Step(pw=0,K=1,lam=0.002)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-Trace(lam=0.01)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-LogDet(lam=0.04)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-MSE+Trace(lam=0.025)"),
            ("VoI-OSR(pw=1,lam=0.005)", "VoI-NoOG(pw=0,lam=0.02)"),
            ("VoI-OSR(pw=1,lam=0.005)", "ExactCondRisk(lam=0.005)"),
            ("VoI-OSR(pw=1,lam=0.005)", "Fixed-UXY4(pw=1,lam=0.005)"),
            ("VoI-OSR(pw=1,lam=0.005)", "Fixed-SVU6(pw=1,lam=0.005)"),
            ("VoI-OSR(pw=2,lam=0.002)", "ObsGate-PosDiff(0.5,0.10)"),
            ("VoI-OSR(pw=2,lam=0.002)", "Periodic-SVU6(T=6)"),
        ):
            ma = {r: [(x, a) for x, _, a in m_trajs[left][r]] for r in UNSEEN_DAY2}
            mb = {r: [(x, a) for x, _, a in m_trajs[right][r]] for r in UNSEEN_DAY2}
            tx_a = {r: [t for _, t, _ in m_trajs[left][r]] for r in UNSEEN_DAY2}
            tx_b = {r: [t for _, t, _ in m_trajs[right][r]] for r in UNSEEN_DAY2}
            c = paired_physical_block_contrast(ma, mb, UNSEEN_DAY2, truth_u, fov_u, starts_u,
                                               tx_by_rec_prof_a=tx_a, tx_by_rec_prof_b=tx_b)
            matched_contrast_rows.append({"phy": phy_m, "method": left, "comparator": right, **c})

    mixed_occ_rows = []
    mixed_keep = (
        "Periodic-SVU6(T=6)", "StatePosDiff(tau=0.25)", "ObsGate-PosDiff(0.5,0.10)",
        "VoI-Trace(lam=0.01)", "VoI-LogDet(lam=0.04)", "VoI-MSE+Trace(lam=0.025)",
        "VoI-NoOG(pw=0,lam=0.02)", "VoI-1Step(pw=0,K=1,lam=0.002)",
        "VoI-Unw(pw=0,lam=0.01)", "VoI-Sub(pw=0.5,lam=0.007)",
        "VoI-OSR(pw=1,lam=0.005)", "VoI-OSR(pw=1,lam=0.01)", "VoI-OSR(pw=2,lam=0.002)",
    )
    matched_lookup = {(r["phy"], r["method"]): r for r in matched_rows}
    for phy_m in ("uncoded", "fec"):
        base_unw = matched_lookup[(phy_m, "VoI-Unw(pw=0,lam=0.01)")]
        for mname in mixed_keep:
            row_m = matched_lookup[(phy_m, mname)]
            for pi_occ in (1.0, 0.5, 0.25, 0.10):
                air_mix = pi_occ * float(row_m["airtime_us"]) + (1.0 - pi_occ) * float(row_m["vacant_pod_airtime_us"])
                air_unw = pi_occ * float(base_unw["airtime_us"]) + (1.0 - pi_occ) * float(base_unw["vacant_pod_airtime_us"])
                mixed_occ_rows.append({
                    "phy": phy_m,
                    "method": mname,
                    "pi_occ": pi_occ,
                    "day2_airtime_us": float(row_m["airtime_us"]),
                    "pod_airtime_us": float(row_m["vacant_pod_airtime_us"]),
                    "mixed_airtime_us": air_mix,
                    "savings_vs_unw_frac": float((air_unw - air_mix) / max(air_unw, 1e-12)),
                })

    with new_stage(args.output / "results") as out:
        torch.save(q_model.state_dict(), out / "hoc_int8.pt")
        int8_bytes = (out / "hoc_int8.pt").stat().st_size
        energy_rows = [
            {"variant": "HOCNet-FP32", "state_bytes": fp32_bytes, "host_median_ms": timings["HOCNet-FP32"][0],
             "host_p95_ms": timings["HOCNet-FP32"][1], "s2_rmse_m": m_fp["rmse_m"], "s2_airtime_us": m_fp["airtime_us"],
             "s2_tx_rate": m_fp["tx_rate"], "notes": "FP32 baseline evaluated on day2-S2 N0-N3"},
            {"variant": "HOCNet-INT8", "state_bytes": int8_bytes, "host_median_ms": timings["HOCNet-INT8"][0],
             "host_p95_ms": timings["HOCNet-INT8"][1], "s2_rmse_m": m_q["rmse_m"], "s2_airtime_us": m_q["airtime_us"],
             "s2_tx_rate": m_q["tx_rate"], "notes": "Dynamic INT8 quantized LSTM+Linear evaluated on day2-S2 N0-N3"},
        ]
        # Parametric MCU-compute vs RF-TX energy breakeven: E_node = P_mcu * t_inf + P_tx * airtime_tx
        row_voi = [r for r in pareto_rows if r["condition"] == "N0-N3-pooled" and r["phy"] == "uncoded" and r["scope"] == "unseen" and r["method"] == "VoI-OSR(lam=0.005)"][0]
        row_full = [r for r in pareto_rows if r["condition"] == "N0-N3-pooled" and r["phy"] == "uncoded" and r["scope"] == "unseen" and r["method"] == "FULL64-interp-OGKF"][0]
        delta_air_s = (row_full["airtime_us"] - row_voi["airtime_us"]) * 1e-6
        for p_mcu_mw, t_mcu_ms, p_tx_mw in ((15.0, 2.0, 300.0), (15.0, 5.0, 300.0), (40.0, 1.5, 450.0), (15.0, 15.0, 300.0)):
            e_compute_uj = p_mcu_mw * t_mcu_ms
            e_rf_saved_uj = p_tx_mw * delta_air_s * 1e3
            energy_rows.append({
                "variant": f"OFDM-20MSps(Pmcu={p_mcu_mw}mW,t={t_mcu_ms}ms,Ptx={p_tx_mw}mW)",
                "compute_energy_uj": e_compute_uj, "rf_saved_uj": e_rf_saved_uj,
                "net_node_saved_uj": e_rf_saved_uj - e_compute_uj,
                "notes": "20 MS/s 802.11 OFDM PHY: high spectral rate means RF airtime savings (<60 us) rarely offset MCU inference energy"
            })
        voi_tx_rate = float(row_voi["tx_rate"])
        for phy_label, rate_bps, p_mcu_mw, t_mcu_ms, p_tx_mw in (
            ("IEEE-802.15.4-250kbps(Ptx=50mW,Pmcu=15mW,t=2ms)", 250e3, 15.0, 2.0, 50.0),
            ("IEEE-802.15.4-250kbps(Ptx=100mW,Pmcu=15mW,t=2ms)", 250e3, 15.0, 2.0, 100.0),
            ("BLE-1M-1Mbps(Ptx=30mW,Pmcu=15mW,t=2ms)", 1e6, 15.0, 2.0, 30.0),
        ):
            e_compute_uj = p_mcu_mw * t_mcu_ms
            delta_air_iot_s = ((76.0 - voi_tx_rate * 18.0) * 8.0) / rate_bps
            e_rf_saved_uj = p_tx_mw * delta_air_iot_s * 1e3
            energy_rows.append({
                "variant": phy_label,
                "compute_energy_uj": e_compute_uj, "rf_saved_uj": e_rf_saved_uj,
                "net_node_saved_uj": e_rf_saved_uj - e_compute_uj,
                "notes": "Low-rate IoT PHY comparison (76 B FULL64 vs tx_rate*18 B VoI-OSR): shows positive net node energy break-even"
            })
        csv_file(out / "pareto.csv", pareto_rows)
        csv_file(out / "contrasts.csv", contrast_rows)
        csv_file(out / "fov_transitions.csv", fov_rows)
        csv_file(out / "ablation.csv", ablation_rows)
        csv_file(out / "calibration_eval.csv", cal_rows)
        csv_file(out / "loso_metrics.csv", loso_rows)
        csv_file(out / "coat_metrics.csv", coat_rows)
        csv_file(out / "vacant_pod.csv", pod_rows)
        csv_file(out / "ack_stress.csv", ack_rows)
        csv_file(out / "sensitivity.csv", sens_rows)
        csv_file(out / "compute_energy.csv", energy_rows)
        csv_file(out / "matched_schedulers.csv", matched_rows)
        csv_file(out / "matched_strata.csv", matched_strata_rows)
        csv_file(out / "matched_contrasts.csv", matched_contrast_rows)
        csv_file(out / "mixed_occupancy.csv", mixed_occ_rows)
        csv_file(out / "temporal_autocorr.csv", autocorr_rows)

        # Save raw trajectories for primary N0-N3 Uncoded & FEC so replay can independently verify everything
        replay_dump = {}
        for phy_mode in ("uncoded", "fec"):
            for p in PROFILES:
                pid = p["id"]
                for mname in ("XY2-hold", "XY2-CVKF", "FULL64-interp-OGKF", "VoI-OSR(lam=0.005)", "VoI-OSR(lam=0.01)"):
                    if mname in n_stores[(phy_mode, pid)]:
                        for rname in DAY2:
                            rx_a, tx_a, air_a = n_stores[(phy_mode, pid)][mname][rname]
                            replay_dump[f"{phy_mode}|{pid}|{mname}|{rname}|rx"] = rx_a.astype(np.float32)
                            replay_dump[f"{phy_mode}|{pid}|{mname}|{rname}|tx"] = tx_a
                            replay_dump[f"{phy_mode}|{pid}|{mname}|{rname}|air"] = air_a.astype(np.float32)
        npz_file(out / "primary_trajectories.npz", replay_dump)

        json_file(out / "manifest.json", {
            "hoc_manifest_sha256": sha256(args.hoc_dir / "manifest.json"),
            "loso_manifest_sha256": sha256(args.loso_dir / "manifest.json"),
            "hybrid_manifest_sha256": sha256(args.hybrid / "manifest.json"),
            "benchmark_manifest_sha256": sha256(args.benchmark / "manifest.json"),
            "sigma_xy2_val": sigma_xy2_val,
            "beta_r": beta_r,
            "workspace_var_m2": WORKSPACE_VAR,
            "gamma_min": GAMMA_MIN,
            "voi_gamma_power": VOI_GAMMA_POWER,
            "singer": singer,
            "calibration": {"tau_gamma": cal.tau_gamma, "tau_sigma": cal.tau_sigma},
            "source": tree_hash([Path(__file__), Path(__file__).with_name("voi_hoc.py"),
                                 Path(__file__).with_name("voi_tracker.py"), Path(__file__).with_name("voi_baselines.py")]),
            "outputs": {p.name: sha256(p) for p in sorted(out.iterdir())},
        })
    print("All E1-E7 experiments complete!", flush=True)


if __name__ == "__main__":
    main()
