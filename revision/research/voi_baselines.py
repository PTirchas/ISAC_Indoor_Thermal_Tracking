"""Fair continuous-tracking baselines, centered/differential source codecs, and soft-FEC link."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr
from sklearn.decomposition import PCA

from jispin.phy import CRC, DATA, HEADER, PHY, ChannelDraws, pack_frame, route_attempts, unpack_frame
from research.faulkner_data import SENSOR_XY, CausalPreprocess
from research.faulkner_hybrid_transport import coordinate_bytes, coordinates, hold_observations, serialize
from research.faulkner_link_sensitivity import interpolated_history
from research.voi_hoc import CausalAdaptivePreprocess, contrast_features, decode, raw_outputs
from research.voi_tracker import (I2, VEL_QUANT_VAR, VoIBundle, clamp_workspace_batch, fast_predict, og_kf_update,
                                  pack_svu6, precompute_singer_sequence, run_local_og_kf_with_singer,
                                  stationary_covariance, unpack_svu6, voi_weight_matrix)


# IEEE 802.11 rate-1/2, K=7 ([133, 171]_8, d_free=10) convolutional FEC
VITERBI_EVENT_SPECTRUM = ((10, 11.0), (12, 38.0), (14, 193.0), (16, 1331.0))
_G0, _G1 = 0o133, 0o171
_N_STATES = 64


def _build_trellis():
    ns_tbl = np.zeros((_N_STATES, 2), dtype=np.int32)
    out_tbl = np.zeros((_N_STATES, 2, 2), dtype=np.float64)
    ps_tbl = np.zeros((_N_STATES, 2), dtype=np.int32)
    pb_tbl = np.zeros((_N_STATES, 2), dtype=np.int32)
    po_tbl = np.zeros((_N_STATES, 2, 2), dtype=np.float64)
    cnt = np.zeros(_N_STATES, dtype=np.int32)
    for s in range(_N_STATES):
        for b in (0, 1):
            reg = (b << 6) | s
            ns = reg >> 1
            c0 = bin(reg & _G0).count("1") & 1
            c1 = bin(reg & _G1).count("1") & 1
            symb = (1.0 - 2.0 * c0, 1.0 - 2.0 * c1)
            ns_tbl[s, b] = ns
            out_tbl[s, b] = symb
            c = cnt[ns]
            ps_tbl[ns, c] = s
            pb_tbl[ns, c] = b
            po_tbl[ns, c] = symb
            cnt[ns] += 1
    return ns_tbl, out_tbl, ps_tbl, pb_tbl, po_tbl


_NS_TBL, _OUT_TBL, _PS_TBL, _PB_TBL, _PO_TBL = _build_trellis()


def viterbi_encode(info_bits: np.ndarray, *, tail_bits: int = 6) -> np.ndarray:
    """Encode 1-D {0,1} info bits with K=7 [133,171]_8 + zero tail into (+1/-1) QPSK pairs."""
    bits = np.asarray(info_bits, dtype=np.int32).ravel()
    total = len(bits) + int(tail_bits)
    out = np.empty((total, 2), dtype=np.float64)
    state = 0
    for t in range(total):
        b = int(bits[t]) if t < len(bits) else 0
        out[t] = _OUT_TBL[state, b]
        state = int(_NS_TBL[state, b])
    return out


def viterbi_decode_soft(rx_symbols: np.ndarray, info_len: int, *, tail_bits: int = 6) -> np.ndarray:
    """Exact hard/soft-decision K=7 Viterbi decoder (+1 for 0, -1 for 1) with zero-tail termination."""
    rx = np.asarray(rx_symbols, dtype=np.float64)
    total = len(rx)
    pm = np.full(_N_STATES, -1e12, dtype=np.float64)
    pm[0] = 0.0
    back_s = np.zeros((total, _N_STATES), dtype=np.int32)
    back_b = np.zeros((total, _N_STATES), dtype=np.uint8)
    p0_s, p1_s = _PS_TBL[:, 0], _PS_TBL[:, 1]
    p0_b, p1_b = _PB_TBL[:, 0], _PB_TBL[:, 1]
    p0_o, p1_o = _PO_TBL[:, 0], _PO_TBL[:, 1]
    for t in range(total):
        yt = rx[t]
        m0 = pm[p0_s] + p0_o @ yt
        m1 = pm[p1_s] + p1_o @ yt
        if t >= info_len and tail_bits > 0:
            m0 = np.where(p0_b == 1, -1e12, m0)
            m1 = np.where(p1_b == 1, -1e12, m1)
        ch1 = m1 > m0
        pm = np.where(ch1, m1, m0)
        back_s[t] = np.where(ch1, p1_s, p0_s)
        back_b[t] = np.where(ch1, p1_b, p0_b)
    st = 0 if tail_bits > 0 else int(np.argmax(pm))
    dec = np.empty(total, dtype=np.uint8)
    for t in range(total - 1, -1, -1):
        dec[t] = back_b[t, st]
        st = int(back_s[t, st])
    return dec[:info_len]


def viterbi_frame_success_batch(eff_snr_lin: np.ndarray, info_bits: int, *,
                                tail_bits: int = 6, seed: int = 40401) -> np.ndarray:
    """Exact bit-level K=7 soft-Viterbi decoding over all-zero codeword AWGN symmetry."""
    snr = np.asarray(eff_snr_lin, dtype=np.float64)
    out = np.ones(snr.shape, dtype=bool)
    # Above 6.0 dB effective SNR, K=7 FER (< 1e-7) is negligible; decode directly below 6.0 dB
    active_mask = snr < (10.0 ** (6.0 / 10.0))
    if not active_mask.any():
        return out
    flat_snr = snr.ravel()
    act_idx = np.flatnonzero(active_mask.ravel())
    n_act = len(act_idx)
    sigma = (1.0 / np.sqrt(np.maximum(flat_snr[act_idx], 1e-12))).astype(np.float32)
    L = int(info_bits) + int(tail_bits)
    pm = np.full((n_act, _N_STATES), -1e9, dtype=np.float32)
    pm[:, 0] = 0.0
    nz = np.zeros((n_act, _N_STATES), dtype=bool)
    p0_s, p1_s = _PS_TBL[:, 0], _PS_TBL[:, 1]
    p0_b, p1_b = _PB_TBL[:, 0].astype(bool), _PB_TBL[:, 1].astype(bool)
    p0_oT = _PO_TBL[:, 0].T.astype(np.float32)
    p1_oT = _PO_TBL[:, 1].T.astype(np.float32)
    one = np.float32(1.0)
    rng = np.random.default_rng(seed)
    for t in range(L):
        # Fixed active_mask across payloads keeps rng stream identical for CRN monotonicity
        yt = one + sigma[:, None] * rng.standard_normal((n_act, 2), dtype=np.float32)
        m0 = pm[:, p0_s] + yt @ p0_oT
        m1 = pm[:, p1_s] + yt @ p1_oT
        if t >= info_bits and tail_bits > 0:
            m0[:, p0_b] = -1e9
            m1[:, p1_b] = -1e9
        choose1 = m1 > m0
        pm = np.where(choose1, m1, m0)
        nz = np.where(choose1, nz[:, p1_s] | p1_b[None, :], nz[:, p0_s] | p0_b[None, :])
    win_state = np.zeros(n_act, dtype=bool) if tail_bits > 0 else None
    frame_ok = ~nz[:, 0] if win_state is not None else ~nz[np.arange(n_act), np.argmax(pm, axis=1)]
    out_flat = out.ravel()
    out_flat[act_idx] = frame_ok
    return out


_VITERBI_FER_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def viterbi_raw_grid(info_bits: int, *, tail_bits: int = 6, n_mc: int = 4000,
                     seed: int = 40401) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (grid_db, k_ok, raw_probs, monotone_probs) from 4,000-trial soft-Viterbi draws."""
    key = (int(info_bits), int(tail_bits), int(n_mc))
    if key not in _VITERBI_FER_CACHE:
        grid_db = np.arange(-2.0, 6.5, 0.5, dtype=np.float64)
        grid_snr = np.repeat(10.0 ** (grid_db / 10.0), int(n_mc))
        ok = viterbi_frame_success_batch(grid_snr, int(info_bits), tail_bits=int(tail_bits), seed=seed)
        k_ok = ok.reshape(len(grid_db), int(n_mc)).sum(axis=1).astype(np.int64)
        raw_probs = k_ok.astype(np.float64) / float(n_mc)
        monotone_probs = raw_probs.copy()
        monotone_probs[-1] = 1.0
        monotone_probs = np.maximum.accumulate(monotone_probs)
        _VITERBI_FER_CACHE[key] = (grid_db, k_ok, raw_probs, monotone_probs)
    return _VITERBI_FER_CACHE[key]


def viterbi_empirical_success_prob(eff_snr_db: np.ndarray, info_bits: int, *,
                                   tail_bits: int = 6, n_mc: int = 4000, seed: int = 40401) -> np.ndarray:
    """Interpolate cached exact bit-level K=7 soft-Viterbi success probability over effective SNR."""
    grid_db, _, _, probs = viterbi_raw_grid(info_bits, tail_bits=tail_bits, n_mc=n_mc, seed=seed)
    return np.interp(np.asarray(eff_snr_db, dtype=np.float64), grid_db, probs, left=0.0, right=1.0)


def viterbi_union_bound_fer(eff_snr_lin: np.ndarray, info_bits: int) -> np.ndarray:
    """Analytical truncated 4-term union bound FER (kept for audit comparison vs real Viterbi)."""
    snr = np.asarray(eff_snr_lin, dtype=np.float64)
    pe = np.zeros_like(snr, dtype=np.float64)
    for d, a_d in VITERBI_EVENT_SPECTRUM:
        pe += a_d * np.exp(log_ndtr(-np.sqrt(d * snr)))
    pe = np.clip(pe, 0.0, 0.5)
    return 1.0 - (1.0 - pe) ** int(info_bits)


def conv_fec_budget(payload_bytes: int, *, tail_bits: int = 6) -> tuple[int, int, float]:
    """Return (data_symbols, total_samples, attempt_airtime_us) for rate-1/2 K=7 QPSK OFDM."""
    info_bits = 8 * (HEADER.size + CRC.size + payload_bytes) + int(tail_bits)
    coded_bits = 2 * info_bits
    capacity = 2 * len(DATA)
    symbols = (coded_bits + capacity - 1) // capacity
    samples = PHY.preamble_samples + PHY.guard + symbols * PHY.symbol_samples
    return symbols, samples, samples / 20.0


def conv_fec_route(channel: ChannelDraws, payload_bytes: int, *, retry: bool = True,
                   tail_bits: int = 6):
    """Evaluate rate-1/2 K=7 soft-decision Viterbi packet delivery on ChannelDraws.

    Uses cached 4,000-trial exact bit-level Viterbi success probabilities over effective SNR
    (eff_snr = snr / (1 + 1/(4*snr))) coupled identically to channel.decoder_uniform CRN draws.
    """
    info_bits = 8 * (HEADER.size + CRC.size + payload_bytes)
    snr_lin = 10.0 ** (channel.true_snr_db / 10.0)
    eff_snr = snr_lin / (1.0 + 1.0 / np.maximum(4.0 * snr_lin, 1e-12))
    eff_snr_db = 10.0 * np.log10(np.maximum(eff_snr, 1e-12))
    success_prob = viterbi_empirical_success_prob(eff_snr_db, info_bits, tail_bits=tail_bits)
    outcome = route_attempts(channel, payload_bytes, success_prob, retry=retry)
    _, samples_per_attempt, _ = conv_fec_budget(payload_bytes, tail_bits=tail_bits)
    tx_samples = outcome.used.sum(axis=-1) * samples_per_attempt
    return outcome.delivered, tx_samples, success_prob


def hold_position_after_delivery(xy: np.ndarray, delivered: np.ndarray, *, initial: np.ndarray = SENSOR_XY) -> np.ndarray:
    """Zero-order position hold across packet drops (removes infinite-error NaN artifact)."""
    return hold_observations(xy, delivered, np.asarray(initial, dtype=np.float64))


def run_cv_kf(mu: np.ndarray, sigma_r: float, delivered: np.ndarray, time: np.ndarray, starts: np.ndarray,
              beta_v: float, sigma_a: float, *, r0: np.ndarray = SENSOR_XY, sigma_r0: float = 1.8,
              fq: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Homoscedastic Singer Kalman filter across delivered packets (XY2-CVKF baseline)."""
    n = len(mu)
    F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a) if fq is None else fq
    R = (float(sigma_r) ** 2) * I2
    sigma_v0 = sigma_a / np.sqrt(2.0 * max(beta_v, 1e-4))
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    states = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    s_init = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    P_init = np.diag([sigma_r0 ** 2, sigma_r0 ** 2, sigma_v0 ** 2, sigma_v0 ** 2])
    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
        else:
            s_pred, P_pred = fast_predict(states[k - 1], Ps[k - 1], F_all[k], Q_all[k])
        states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], R, 1.0 if delivered[k] else 0.0)
    return states


def run_et_kf(mu_local: np.ndarray, sigma_r: float, time: np.ndarray, starts: np.ndarray,
              beta_v: float, sigma_a: float, link_del: np.ndarray, link_cost: np.ndarray,
              delta: float, *, r0: np.ndarray = SENSOR_XY, sigma_r0: float = 1.8,
              mu_wire: np.ndarray | None = None, fq: tuple[np.ndarray, np.ndarray] | None = None):
    """Observability-blind innovation-triggered KF baseline (Wu et al., IEEE TAC 2013)."""
    n = len(mu_local)
    F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a) if fq is None else fq
    R = (float(sigma_r) ** 2) * I2
    sigma_v0 = sigma_a / np.sqrt(2.0 * max(beta_v, 1e-4))
    if mu_wire is None:
        _, wire = serialize(coordinate_bytes(mu_local, 2), time, node=1, mode=2)
        mu_wire = coordinates(wire)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    states = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    transmitted = np.zeros(n, dtype=bool)
    delivered = np.zeros(n, dtype=bool)
    airtime_us = np.zeros(n, dtype=np.float64)
    s_init = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    P_init = np.diag([sigma_r0 ** 2, sigma_r0 ** 2, sigma_v0 ** 2, sigma_v0 ** 2])

    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
            trig = True
        else:
            s_pred, P_pred = fast_predict(states[k - 1], Ps[k - 1], F_all[k], Q_all[k])
            nu0 = mu_wire[k, 0] - s_pred[0]
            nu1 = mu_wire[k, 1] - s_pred[1]
            s00 = P_pred[0, 0] + R[0, 0]
            s01 = P_pred[0, 1]
            s11 = P_pred[1, 1] + R[1, 1]
            inv_det = 1.0 / (s00 * s11 - s01 * s01)
            d_sq = (s11 * nu0 * nu0 - 2.0 * s01 * nu0 * nu1 + s00 * nu1 * nu1) * inv_det
            trig = d_sq > (delta * delta)
        if trig:
            transmitted[k] = True
            airtime_us[k] = float(link_cost[k])
            if link_del[k]:
                delivered[k] = True
                states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu_wire[k], R, 1.0)
            else:
                states[k], Ps[k] = s_pred, P_pred
        else:
            states[k], Ps[k] = s_pred, P_pred
    return states, transmitted, delivered, airtime_us


def run_matched_scheduler(
    bundle: VoIBundle,
    mu: np.ndarray,
    cov: np.ndarray,
    gamma: np.ndarray,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
    link_del: np.ndarray,
    link_cost: np.ndarray,
    *,
    policy: str,
    param: float = 0.0,
    gamma_th: float = 0.5,
    fmt: int = 6,
    seed: int = 55001,
    r0: np.ndarray = SENSOR_XY,
    sigma_r0: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run matched scheduler controls sharing identical HOC-Net, Workspace-OU OG-KF, codecs, and link draws."""
    n = len(mu)
    s_loc, F_all, Q_all = bundle.s_loc, bundle.F_all, bundle.Q_all
    sigma_v_stat = sigma_a / np.sqrt(2.0 * max(beta_v, 1e-4))
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=sigma_r0)
    rng = np.random.default_rng(seed)

    if fmt == 6:
        pos6, vel6, cov6, _ = bundle.wire6
        s6_all = clamp_workspace_batch(np.hstack((pos6, vel6)))
    elif fmt == 4:
        mu4, cov4, gam4 = bundle.wire4
    else:
        raise ValueError(f"Unsupported matched format {fmt}")

    rx = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    tx = np.zeros(n, dtype=bool)
    delivered = np.zeros(n, dtype=bool)
    air = np.zeros(n, dtype=np.float64)
    age = int(param) if policy == "periodic" else 100

    for k in range(n):
        is_start = (k == 0 or bool(start_mask[k]))
        if is_start:
            s_pred, P_pred = s_init, P_init
            age = int(param) if policy == "periodic" else 100
        else:
            s_pred, P_pred = fast_predict(rx[k - 1], Ps[k - 1], F_all[k], Q_all[k], r0=r0)

        if policy == "periodic":
            trig = is_start or (age >= int(param))
        elif policy == "random":
            trig = is_start or (rng.random() < float(param))
        elif policy == "state_pos_diff":
            trig = float(np.linalg.norm(s_loc[k, :2] - s_pred[:2])) > float(param)
        elif policy == "obsgate_pos_diff":
            trig = (float(gamma[k]) >= gamma_th) and (float(np.linalg.norm(s_loc[k, :2] - s_pred[:2])) > float(param))
        elif policy in ("hoc_innov", "obsgate_innov"):
            if is_start:
                trig = (policy == "hoc_innov") or (float(gamma[k]) >= gamma_th)
            else:
                nu = mu[k] - s_pred[:2]
                S = P_pred[:2, :2] + cov[k]
                dsq = float(nu @ np.linalg.solve(S, nu))
                trig = dsq > (float(param) ** 2)
                if policy == "obsgate_innov":
                    trig = trig and (float(gamma[k]) >= gamma_th)
        else:
            raise ValueError(f"Unknown matched scheduler policy: {policy}")

        if trig:
            tx[k] = True
            air[k] = float(link_cost[k])
            if link_del[k]:
                delivered[k] = True
                if fmt == 6:
                    P_p = np.zeros((4, 4), dtype=np.float64)
                    P_p[:2, :2] = cov6[k]
                    P_p[2, 2] = min(P_pred[2, 2], sigma_v_stat ** 2) + VEL_QUANT_VAR
                    P_p[3, 3] = min(P_pred[3, 3], sigma_v_stat ** 2) + VEL_QUANT_VAR
                    rx[k], Ps[k] = s6_all[k], P_p
                else:
                    rx[k], Ps[k] = og_kf_update(s_pred, P_pred, mu4[k], cov4[k], float(gam4[k]))
                age = 1
            else:
                rx[k], Ps[k] = s_pred, P_pred
                age += 1
        else:
            rx[k], Ps[k] = s_pred, P_pred
            age += 1
    return rx, tx, delivered, air


def run_cov_voi(
    bundle: VoIBundle,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    beta_r: float,
    link6: tuple[np.ndarray, np.ndarray],
    cost6: tuple[float, float],
    lam: float,
    *,
    mode: str = "trace",
    horizon: int = 5,
    alpha: float = 0.9,
    r0: np.ndarray = SENSOR_XY,
    sigma_r0: float = 1.8,
    return_covs: bool = False,
):
    """Run classical covariance-trace, log-det entropy, quadratic MSE+trace, or genuine Gaussian KL VoI over identical OG-KF and SVU6."""
    n = len(bundle.s_loc)
    F_all, Q_all = bundle.F_all, bundle.Q_all
    M_K = voi_weight_matrix(beta_v, dt0=0.1, horizon=horizon, alpha=alpha, beta_r=beta_r)
    sigma_v_stat = sigma_a / np.sqrt(2.0 * max(beta_v, 1e-4))
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=sigma_r0)
    pos6, vel6, cov6, _ = bundle.wire6
    s6_all = clamp_workspace_batch(np.hstack((pos6, vel6)))
    p_del6, a_bar6 = cost6
    deliv6, air6 = link6

    rx = np.empty((n, 4), dtype=np.float64)
    rx_covs = np.empty((n, 4, 4), dtype=np.float64) if return_covs else None
    tx = np.zeros(n, dtype=bool)
    air = np.zeros(n, dtype=np.float64)
    s_mir, P_mir = s_init, P_init
    s_rx, P_rx = s_init, P_init
    for k in range(n):
        if k == 0 or start_mask[k]:
            s_mir, P_mir = s_init, P_init
            s_rx, P_rx = s_init, P_init
        else:
            s_mir, P_mir = fast_predict(s_mir, P_mir, F_all[k], Q_all[k], r0=r0)
            s_rx, P_rx = fast_predict(s_rx, P_rx, F_all[k], Q_all[k], r0=r0)

        P6 = np.zeros((4, 4), dtype=np.float64)
        P6[:2, :2] = cov6[k]
        P6[2, 2] = min(P_mir[2, 2], sigma_v_stat ** 2) + VEL_QUANT_VAR
        P6[3, 3] = min(P_mir[3, 3], sigma_v_stat ** 2) + VEL_QUANT_VAR

        if mode == "trace":
            gain = float(np.trace(M_K @ (P_mir - P6)))
        elif mode == "logdet":
            _, ld_pre = np.linalg.slogdet(P_mir[:2, :2])
            _, ld_post = np.linalg.slogdet(P6[:2, :2])
            gain = 0.5 * float(ld_pre - ld_post)
        elif mode == "mse_trace":
            diff = bundle.s_loc[k] - s_mir
            gain = float(diff @ M_K @ diff + np.trace(M_K @ (P_mir - P6)))
        elif mode in ("gauss_kl_2d", "gauss_kl_4d"):
            dim = 2 if mode == "gauss_kl_2d" else 4
            P0 = P_mir[:dim, :dim]
            P1 = P6[:dim, :dim]
            dm = bundle.s_loc[k, :dim] - s_mir[:dim]
            _, ld0 = np.linalg.slogdet(P0)
            _, ld1 = np.linalg.slogdet(P1)
            gain = 0.5 * float(np.trace(np.linalg.solve(P0, P1)) + dm @ np.linalg.solve(P0, dm) - dim + (ld0 - ld1))
        else:
            raise ValueError(f"Unknown conventional VoI mode: {mode}")

        if p_del6 * gain > float(lam) * a_bar6:
            tx[k] = True
            air[k] = float(air6[k])
            if deliv6[k]:
                P_rx6 = P6.copy()
                P_rx6[2, 2] = min(P_rx[2, 2], sigma_v_stat ** 2) + VEL_QUANT_VAR
                P_rx6[3, 3] = min(P_rx[3, 3], sigma_v_stat ** 2) + VEL_QUANT_VAR
                s_rx, P_rx = s6_all[k], P_rx6
                s_mir, P_mir = s6_all[k], P6
        rx[k] = s_rx
        if rx_covs is not None:
            rx_covs[k] = P_rx
    if return_covs:
        return rx[:, :2], rx_covs, tx, air
    return rx[:, :2], tx, air


def run_aoi_og_kf(mu: np.ndarray, cov: np.ndarray, gamma: np.ndarray, time: np.ndarray, starts: np.ndarray,
                  beta_v: float, sigma_a: float, link_del: np.ndarray, link_cost: np.ndarray,
                  max_age: int, *, beta_r: float = 0.0, gamma_min: float = 0.0,
                  r0: np.ndarray = SENSOR_XY, sigma_r0: float = 1.8,
                  precomputed: VoIBundle | None = None):
    """Age-of-Information periodic/threshold SVU6 baseline with Singer/Workspace-OU OG-KF receiver."""
    n = len(mu)
    if precomputed is None:
        F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r)
        s_loc, P_loc = run_local_og_kf_with_singer(mu, cov, gamma, time, starts, beta_v, sigma_a,
                                                   beta_r=beta_r, gamma_min=gamma_min,
                                                   r0=r0, sigma_r0=sigma_r0, fq=(F_all, Q_all))
        _, wire6 = serialize(pack_svu6(s_loc, P_loc, gamma), time, node=1, mode=6)
        pos_d, vel_d, cov_d, _ = unpack_svu6(wire6)
    else:
        F_all, Q_all = precomputed.F_all, precomputed.Q_all
        pos_d, vel_d, cov_d, _ = precomputed.wire6
    s6_all = clamp_workspace_batch(np.hstack((pos_d, vel_d)))
    sigma_v_stat = sigma_a / np.sqrt(2.0 * max(beta_v, 1e-4))
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True

    states = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    transmitted = np.zeros(n, dtype=bool)
    delivered = np.zeros(n, dtype=bool)
    airtime_us = np.zeros(n, dtype=np.float64)
    age = max_age
    s_init = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=sigma_r0)

    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
            trig = True
        else:
            s_pred, P_pred = fast_predict(states[k - 1], Ps[k - 1], F_all[k], Q_all[k], r0=r0)
            trig = age >= max_age
        if trig:
            transmitted[k] = True
            airtime_us[k] = float(link_cost[k])
            if link_del[k]:
                delivered[k] = True
                states[k] = s6_all[k]
                P_post = np.zeros((4, 4), dtype=np.float64)
                P_post[:2, :2] = cov_d[k]
                P_post[2, 2] = min(P_pred[2, 2], sigma_v_stat ** 2) + VEL_QUANT_VAR
                P_post[3, 3] = min(P_pred[3, 3], sigma_v_stat ** 2) + VEL_QUANT_VAR
                Ps[k] = P_post
                age = 1
            else:
                states[k], Ps[k] = s_pred, P_pred
                age += 1
        else:
            states[k], Ps[k] = s_pred, P_pred
            age += 1
    return states, transmitted, delivered, airtime_us


def full64_causal_interp_raw(frames: np.ndarray, delivered: np.ndarray, initial_frame: np.ndarray,
                             starts: np.ndarray, history: np.ndarray,
                             hoc_model, preprocess: CausalAdaptivePreprocess, calibration):
    """Strictly causal FULL64-interp inference evaluated only at delivered captures.

    Because every missing index j <= k on a delivered row k has bracketing
    received anchor ahead[j] <= k, the interpolated sequence up to k uses zero
    frames after k, preserving strict causality in CausalAdaptivePreprocess too.
    """
    n = len(frames)
    seg_start = np.zeros(n, dtype=bool)
    seg_start[starts] = True
    reconstructed, _ = interpolated_history(frames, delivered, initial_frame, seg_start)
    features = preprocess.apply(reconstructed)
    aux = contrast_features(features)
    rows = np.flatnonzero(delivered)
    raw = raw_outputs(hoc_model, features, aux, history, rows)
    mu = np.zeros((n, 2), dtype=np.float64)
    cov = np.broadcast_to(I2, (n, 2, 2)).copy()
    gamma = np.zeros(n, dtype=np.float64)
    if rows.size:
        m_d, c_d, g_d = decode(raw[rows], calibration)
        mu[rows], cov[rows], gamma[rows] = m_d, c_d, g_d
    return mu, cov, gamma


@dataclass(frozen=True)
class CenteredDiffCodec:
    """PCA codec fitted on spatial-common-mode-removed frames (cPCA) or leaky diffs (dPCA)."""
    mode: str
    lo: np.ndarray
    hi: np.ndarray
    mean: np.ndarray
    axes: np.ndarray
    rho: float = 0.9

    @classmethod
    def fit(cls, frames: np.ndarray, starts: np.ndarray, *, mode: str = "cPCA", n_comp: int = 12, rho: float = 0.9):
        rel = CausalPreprocess.common_relative(frames).reshape(-1, 64)
        if mode == "cPCA":
            mat = rel
        elif mode == "dPCA":
            seg = np.zeros(len(rel), dtype=bool)
            seg[starts] = True
            prev = np.vstack((np.zeros((1, 64)), rel[:-1]))
            prev[seg] = 0.0
            mat = rel - rho * prev
        else:
            raise ValueError(f"Unknown codec mode {mode}")
        pca = PCA(n_components=n_comp, svd_solver="full").fit(mat)
        coeff = (mat - pca.mean_) @ pca.components_.T
        lo = np.quantile(coeff, 0.005, axis=0)
        hi = np.maximum(np.quantile(coeff, 0.995, axis=0), lo + 1e-6)
        return cls(mode, lo, hi, pca.mean_, pca.components_, rho)

    def _quantize(self, mat: np.ndarray, size: int) -> np.ndarray:
        coeff = (mat - self.mean) @ self.axes[:size].T
        level = (coeff - self.lo[:size]) / (self.hi[:size] - self.lo[:size])
        return np.rint(255.0 * np.clip(level, 0.0, 1.0)).astype(np.uint8)

    def _dequantize(self, payload: np.ndarray) -> np.ndarray:
        size = payload.shape[1]
        val = (payload.astype(np.float64) / 255.0) * (self.hi[:size] - self.lo[:size]) + self.lo[:size]
        return (val @ self.axes[:size] + self.mean).reshape(-1, 8, 8)

    def reconstruct_sequence(self, frames: np.ndarray, delivered: np.ndarray, starts: np.ndarray,
                             time: np.ndarray, size: int) -> np.ndarray:
        """Encode, CRC-roundtrip on wire, and reconstruct common-relative frames at receiver."""
        rel = CausalPreprocess.common_relative(frames)
        n = len(rel)
        seg = np.zeros(n, dtype=bool)
        seg[starts] = True
        if self.mode == "cPCA":
            payload = self._quantize(rel.reshape(-1, 64), size)
            _, wire = serialize(payload, time, node=2, mode=size)
            dec = self._dequantize(wire)
            return hold_observations(dec, delivered, np.zeros((8, 8), dtype=np.float64))

        # Leaky predictive dPCA with receiver-matched prediction state
        out = np.empty((n, 8, 8), dtype=np.float64)
        pred = np.zeros((8, 8), dtype=np.float64)
        axes_t = self.axes[:size].T
        axes_s = self.axes[:size]
        span = self.hi[:size] - self.lo[:size]
        lo_s = self.lo[:size]
        payloads = np.empty((n, size), dtype=np.uint8)
        for k in range(n):
            pred = np.zeros((8, 8), dtype=np.float64) if seg[k] else self.rho * pred
            coeff = (rel[k].reshape(-1) - pred.reshape(-1) - self.mean) @ axes_t
            q_k = np.rint(255.0 * np.clip((coeff - lo_s) / span, 0.0, 1.0)).astype(np.uint8)
            payloads[k] = q_k
            if delivered[k]:
                val = (q_k.astype(np.float64) / 255.0) * span + lo_s
                pred = np.clip(pred + (val @ axes_s + self.mean).reshape(8, 8), -16.0, 16.0)
            out[k] = pred
        # Batch CRC-16 wire verification across all payloads
        serialize(payloads, time, node=2, mode=size)
        return out


def residual_from_relative(rel_frames: np.ndarray, preprocess: CausalAdaptivePreprocess) -> np.ndarray:
    """Apply causal adaptive background tracker directly on common-relative frames."""
    bg = np.zeros((8, 8), dtype=np.float64)
    res = np.empty_like(rel_frames, dtype=np.float64)
    for t in range(len(rel_frames)):
        diff = rel_frames[t] - bg
        res[t] = diff
        step = np.where(diff < 0.0, preprocess.alpha_neg * diff,
                        preprocess.alpha_pos * np.minimum(diff, preprocess.clip_pos))
        bg = bg + step
    return (res / preprocess.scale).astype(np.float32)
