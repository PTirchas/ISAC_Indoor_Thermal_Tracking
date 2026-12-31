"""Observability-gated Singer Kalman filter, plateau codecs, and VoI scheduler.

Implements:
  - Damped Ornstein-Uhlenbeck (Singer) 4-state human kinematics
  - Exact two-regime PDAF / Gaussian moment-matching update (OG-KF) in Joseph form
  - Byte-exact 4-byte (UXY4) and 6-byte (SVU6) 2-OFDM-symbol plateau wire codecs
  - ACK-synchronized mirror predictor and closed-form K-step VoI scheduler
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.faulkner_data import SENSOR_XY
from research.faulkner_hybrid_transport import HALF_RANGE_M, coordinate_bytes, coordinates, serialize


H_MAT = np.array([[1.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
I4 = np.eye(4, dtype=np.float64)
I2 = np.eye(2, dtype=np.float64)

COV_SIGMA_MIN = 0.05
COV_SIGMA_MAX = 2.50
COV_ANGLES = np.array([0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], dtype=np.float64)
VEL_HALF_RANGE = 2.50   # m/s: covers human indoor walking speeds comfortably
DELTA_2 = 2.0 * HALF_RANGE_M / 256.0
POS_QUANT_VAR = (DELTA_2 ** 2) / 12.0
VEL_STEP = 2.0 * VEL_HALF_RANGE / 256.0
VEL_QUANT_VAR = (VEL_STEP ** 2) / 12.0
_LO_XY = SENSOR_XY - HALF_RANGE_M + 1e-4
_HI_XY = SENSOR_XY + HALF_RANGE_M - 1e-4
WORKSPACE_VAR = ((2.0 * HALF_RANGE_M) ** 2) / 12.0


def workspace_reversion_rate(beta_v: float, sigma_a: float, workspace_var: float = WORKSPACE_VAR) -> float:
    """Return unique spatial reversion rate beta_r matching stationary variance workspace_var."""
    bv = max(float(beta_v), 1e-4)
    sa = float(sigma_a)
    if sa <= 0.0 or workspace_var <= 0.0:
        return 0.0
    v_var = (sa ** 2) / (2.0 * bv)
    return float(0.5 * (-bv + np.sqrt(bv * bv + 4.0 * v_var / float(workspace_var))))


def stationary_covariance(beta_v: float, sigma_a: float, beta_r: float = 0.0, *,
                          sigma_r0: float = 1.8) -> np.ndarray:
    """Exact 4x4 stationary covariance for Workspace-OU (beta_r > 0) or prior init (beta_r = 0)."""
    bv = max(float(beta_v), 1e-4)
    v_var = (float(sigma_a) ** 2) / (2.0 * bv)
    br = float(beta_r)
    if br > 1e-8 and sigma_a > 0.0:
        p_rv = v_var / (br + bv)
        p_rr = p_rv / br
        return np.array([
            [p_rr, 0.0, p_rv, 0.0],
            [0.0, p_rr, 0.0, p_rv],
            [p_rv, 0.0, v_var, 0.0],
            [0.0, p_rv, 0.0, v_var],
        ], dtype=np.float64)
    return np.diag([sigma_r0 ** 2, sigma_r0 ** 2, v_var, v_var])


def lyapunov_matrix(beta_v: float, beta_r: float) -> np.ndarray:
    """Exact 4x4 PD solution P_L to A^T P_L + P_L A = -I_4 for Workspace-OU contraction."""
    bv = max(float(beta_v), 1e-4)
    br = max(float(beta_r), 1e-8)
    p11 = 1.0 / (2.0 * br)
    p12 = 1.0 / (2.0 * br * (br + bv))
    p22 = (1.0 + 2.0 * p12) / (2.0 * bv)
    return np.array([
        [p11, 0.0, p12, 0.0],
        [0.0, p11, 0.0, p12],
        [p12, 0.0, p22, 0.0],
        [0.0, p12, 0.0, p22],
    ], dtype=np.float64)


def singer_matrices(dt: float, beta_v: float, sigma_a: float,
                    beta_r: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact discrete-time transition F(dt) and Q(dt) for Singer (beta_r=0) or Workspace-OU."""
    dt = float(np.clip(dt, 0.02, 0.50))
    beta = max(float(beta_v), 1e-4)
    br = float(beta_r)
    if br > 1e-8:
        er = np.exp(-br * dt)
        ev = np.exp(-beta * dt)
        frv = dt * ev if abs(beta - br) < 1e-7 else (er - ev) / (beta - br)
        F = np.array([
            [er, 0.0, frv, 0.0],
            [0.0, er, 0.0, frv],
            [0.0, 0.0, ev, 0.0],
            [0.0, 0.0, 0.0, ev],
        ], dtype=np.float64)
        if sigma_a <= 0.0:
            return F, np.zeros((4, 4), dtype=np.float64)
        p_vv = (float(sigma_a) ** 2) / (2.0 * beta)
        p_rv = p_vv / (br + beta)
        p_rr = p_rv / br
        q_rr = max(0.0, p_rr - (er * er * p_rr + 2.0 * er * frv * p_rv + frv * frv * p_vv))
        q_rv = p_rv - (er * ev * p_rv + frv * ev * p_vv)
        q_vv = max(0.0, p_vv * (1.0 - ev * ev))
        Q = np.array([
            [q_rr, 0.0, q_rv, 0.0],
            [0.0, q_rr, 0.0, q_rv],
            [q_rv, 0.0, q_vv, 0.0],
            [0.0, q_rv, 0.0, q_vv],
        ], dtype=np.float64)
        return F, Q

    x = beta * dt
    if x < 1e-3:
        pos_vel = dt * (1.0 - 0.5 * x + (x ** 2) / 6.0)
        vel_vel = 1.0 - x + 0.5 * (x ** 2)
        q11 = (dt ** 3) / 3.0
        q12 = (dt ** 2) / 2.0
        q22 = dt
    else:
        e1 = np.exp(-x)
        e2 = e1 * e1
        pos_vel = (1.0 - e1) / beta
        vel_vel = e1
        q22 = (1.0 - e2) / (2.0 * beta)
        q12 = ((1.0 - e1) ** 2) / (2.0 * beta * beta)
        q11 = (2.0 * x - 3.0 + 4.0 * e1 - e2) / (2.0 * (beta ** 3))
    F = np.array([
        [1.0, 0.0, pos_vel, 0.0],
        [0.0, 1.0, 0.0, pos_vel],
        [0.0, 0.0, vel_vel, 0.0],
        [0.0, 0.0, 0.0, vel_vel],
    ], dtype=np.float64)
    sa2 = float(sigma_a) ** 2
    Q = sa2 * np.array([
        [q11, 0.0, q12, 0.0],
        [0.0, q11, 0.0, q12],
        [q12, 0.0, q22, 0.0],
        [0.0, q12, 0.0, q22],
    ], dtype=np.float64)
    return F, Q


def precompute_singer_sequence(time: np.ndarray, beta_v: float, sigma_a: float,
                               beta_r: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized (n, 4, 4) F_all and Q_all indexed by k (step from k-1 to k)."""
    n = len(time)
    dts = np.empty(n, dtype=np.float64)
    dts[0] = 0.1
    if n > 1:
        dts[1:] = np.clip(np.diff(time), 0.02, 0.50)
    beta = max(float(beta_v), 1e-4)
    br = float(beta_r)
    if br > 1e-8:
        er = np.exp(-br * dts)
        ev = np.exp(-beta * dts)
        frv = dts * ev if abs(beta - br) < 1e-7 else (er - ev) / (beta - br)
        F_all = np.zeros((n, 4, 4), dtype=np.float64)
        F_all[:, 0, 0] = F_all[:, 1, 1] = er
        F_all[:, 0, 2] = F_all[:, 1, 3] = frv
        F_all[:, 2, 2] = F_all[:, 3, 3] = ev
        Q_all = np.zeros((n, 4, 4), dtype=np.float64)
        if sigma_a > 0.0:
            p_vv = (float(sigma_a) ** 2) / (2.0 * beta)
            p_rv = p_vv / (br + beta)
            p_rr = p_rv / br
            q_rr = np.maximum(0.0, p_rr - (er * er * p_rr + 2.0 * er * frv * p_rv + frv * frv * p_vv))
            q_rv = p_rv - (er * ev * p_rv + frv * ev * p_vv)
            q_vv = np.maximum(0.0, p_vv * (1.0 - ev * ev))
            Q_all[:, 0, 0] = Q_all[:, 1, 1] = q_rr
            Q_all[:, 0, 2] = Q_all[:, 2, 0] = Q_all[:, 1, 3] = Q_all[:, 3, 1] = q_rv
            Q_all[:, 2, 2] = Q_all[:, 3, 3] = q_vv
        return F_all, Q_all

    x = beta * dts
    small = x < 1e-3
    e1 = np.exp(-x)
    e2 = e1 * e1
    pos_vel = np.where(small, dts * (1.0 - 0.5 * x + (x ** 2) / 6.0), (1.0 - e1) / beta)
    vel_vel = np.where(small, 1.0 - x + 0.5 * (x ** 2), e1)
    q22 = np.where(small, dts, (1.0 - e2) / (2.0 * beta))
    q12 = np.where(small, 0.5 * (dts ** 2), ((1.0 - e1) ** 2) / (2.0 * beta * beta))
    q11 = np.where(small, (dts ** 3) / 3.0, (2.0 * x - 3.0 + 4.0 * e1 - e2) / (2.0 * (beta ** 3)))

    F_all = np.zeros((n, 4, 4), dtype=np.float64)
    F_all[:, 0, 0] = F_all[:, 1, 1] = 1.0
    F_all[:, 0, 2] = F_all[:, 1, 3] = pos_vel
    F_all[:, 2, 2] = F_all[:, 3, 3] = vel_vel

    sa2 = float(sigma_a) ** 2
    Q_all = np.zeros((n, 4, 4), dtype=np.float64)
    Q_all[:, 0, 0] = Q_all[:, 1, 1] = sa2 * q11
    Q_all[:, 0, 2] = Q_all[:, 2, 0] = Q_all[:, 1, 3] = Q_all[:, 3, 1] = sa2 * q12
    Q_all[:, 2, 2] = Q_all[:, 3, 3] = sa2 * q22
    return F_all, Q_all


def clamp_workspace(state: np.ndarray) -> np.ndarray:
    """Keep predicted state within the 6 m x 6 m surveyed square and velocity cap."""
    out = state.copy()
    for ax in range(2):
        if out[ax] < _LO_XY[ax]:
            out[ax] = _LO_XY[ax]
            if out[ax + 2] < 0.0:
                out[ax + 2] = 0.0
        elif out[ax] > _HI_XY[ax]:
            out[ax] = _HI_XY[ax]
            if out[ax + 2] > 0.0:
                out[ax + 2] = 0.0
    if out[2] < -VEL_HALF_RANGE:
        out[2] = -VEL_HALF_RANGE
    elif out[2] > VEL_HALF_RANGE:
        out[2] = VEL_HALF_RANGE
    if out[3] < -VEL_HALF_RANGE:
        out[3] = -VEL_HALF_RANGE
    elif out[3] > VEL_HALF_RANGE:
        out[3] = VEL_HALF_RANGE
    return out


def singer_predict(state: np.ndarray, P: np.ndarray, dt: float, beta_v: float, sigma_a: float,
                   *, beta_r: float = 0.0, r0: np.ndarray = SENSOR_XY) -> tuple[np.ndarray, np.ndarray]:
    F, Q = singer_matrices(dt, beta_v, sigma_a, beta_r=beta_r)
    return fast_predict(state, P, F, Q, r0=r0)


def fast_predict(state: np.ndarray, P: np.ndarray, F: np.ndarray, Q: np.ndarray,
                 *, r0: np.ndarray = SENSOR_XY) -> tuple[np.ndarray, np.ndarray]:
    s_c = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    s_pred = clamp_workspace(s_c + F @ (state - s_c))
    P_pred = F @ P @ F.T + Q
    P_pred = 0.5 * (P_pred + P_pred.T)
    return s_pred, P_pred


def og_kf_update(s_pred: np.ndarray, P_pred: np.ndarray, mu: np.ndarray,
                 cov: np.ndarray, gamma: float, *, gamma_min: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact two-regime PDAF / minimum-KL Gaussian projection update in Joseph form."""
    if gamma < gamma_min or gamma <= 1e-9:
        return s_pred, P_pred
    if gamma > 1.0:
        gamma = 1.0
    nu0 = mu[0] - s_pred[0]
    nu1 = mu[1] - s_pred[1]
    s00 = P_pred[0, 0] + cov[0, 0]
    s01 = 0.5 * (P_pred[0, 1] + P_pred[1, 0] + cov[0, 1] + cov[1, 0])
    s11 = P_pred[1, 1] + cov[1, 1]
    inv_det = 1.0 / (s00 * s11 - s01 * s01)
    # S_inv = [[s11, -s01], [-s01, s00]] * inv_det
    si00 = s11 * inv_det
    si01 = -s01 * inv_det
    si11 = s00 * inv_det
    P12 = P_pred[:, :2]
    K = np.empty((4, 2), dtype=np.float64)
    K[:, 0] = P12[:, 0] * si00 + P12[:, 1] * si01
    K[:, 1] = P12[:, 0] * si01 + P12[:, 1] * si11

    K_nu = K[:, 0] * nu0 + K[:, 1] * nu1
    A = I4 - K @ H_MAT
    P1 = A @ P_pred @ A.T + K @ cov @ K.T
    s_post = clamp_workspace(s_pred + gamma * K_nu)
    P_post = (1.0 - gamma) * P_pred + gamma * P1 + (gamma * (1.0 - gamma)) * np.outer(K_nu, K_nu)
    P_post = 0.5 * (P_post + P_post.T)
    return s_post, P_post


def pack_cov1(covs: np.ndarray) -> np.ndarray:
    """Quantize (N, 2, 2) SPD covariance matrices into 1 byte each (3b s1, 3b s2, 2b angle)."""
    covs = np.asarray(covs, dtype=np.float64)
    single = covs.ndim == 2
    if single:
        covs = covs[None]
    log_lo, log_hi = np.log(COV_SIGMA_MIN), np.log(COV_SIGMA_MAX)
    step = (log_hi - log_lo) / 7.0
    C_sym = 0.5 * (covs + np.swapaxes(covs, -1, -2))
    vals, vecs = np.linalg.eigh(C_sym)
    vals = np.maximum(vals, COV_SIGMA_MIN ** 2)
    s1 = np.sqrt(vals[:, 1])
    s2 = np.sqrt(vals[:, 0])
    theta = np.arctan2(vecs[:, 1, 1], vecs[:, 0, 1]) % np.pi
    q_th = np.rint(4.0 * theta / np.pi).astype(np.int32) % 4
    q_s1 = np.clip(np.rint((np.log(s1) - log_lo) / step), 0, 7).astype(np.int32)
    q_s2 = np.clip(np.rint((np.log(s2) - log_lo) / step), 0, 7).astype(np.int32)
    out = ((q_s1 << 5) | (q_s2 << 2) | q_th).astype(np.uint8)
    return out[0] if single else out


def unpack_cov1(bytes_arr: np.ndarray, *, add_pos_quant: bool = True) -> np.ndarray:
    """Reconstruct (N, 2, 2) SPD covariance matrices from 1-byte representation."""
    arr = np.asarray(bytes_arr, dtype=np.uint8)
    single = arr.ndim == 0
    if single:
        arr = arr[None]
    log_lo, log_hi = np.log(COV_SIGMA_MIN), np.log(COV_SIGMA_MAX)
    step = (log_hi - log_lo) / 7.0
    q_s1 = (arr >> 5) & 7
    q_s2 = (arr >> 2) & 7
    q_th = arr & 3
    s1 = np.exp(log_lo + q_s1 * step)
    s2 = np.exp(log_lo + q_s2 * step)
    th = COV_ANGLES[q_th]
    c, s = np.cos(th), np.sin(th)
    l1, l2 = s1 ** 2, s2 ** 2
    cov = np.empty((len(arr), 2, 2), dtype=np.float64)
    cov[:, 0, 0] = l1 * (c ** 2) + l2 * (s ** 2)
    cov[:, 0, 1] = cov[:, 1, 0] = (l1 - l2) * c * s
    cov[:, 1, 1] = l1 * (s ** 2) + l2 * (c ** 2)
    if add_pos_quant:
        cov[:, 0, 0] += POS_QUANT_VAR
        cov[:, 1, 1] += POS_QUANT_VAR
    return cov[0] if single else cov


def pack_uxy4(mu: np.ndarray, cov: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Pack (mu [N,2], cov [N,2,2], gamma [N]) into 4 application bytes."""
    pos_b = coordinate_bytes(mu, 2)
    cov_b = pack_cov1(cov)[:, None]
    gam_b = np.rint(255.0 * np.clip(gamma, 0.0, 1.0)).astype(np.uint8)[:, None]
    return np.hstack((pos_b, cov_b, gam_b))


def unpack_uxy4(payload: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if payload.shape[-1] != 4:
        raise ValueError("UXY4 requires 4 payload bytes")
    mu = coordinates(payload[:, :2])
    cov = unpack_cov1(payload[:, 2], add_pos_quant=True)
    gamma = payload[:, 3].astype(np.float64) / 255.0
    return mu, cov, gamma


def pack_svu6(states: np.ndarray, P_all: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Pack local filtered state (x,y,vx,vy), pos covariance, and gamma into 6 bytes."""
    pos_b = coordinate_bytes(states[:, :2], 2)
    vel_norm = (states[:, 2:4] + VEL_HALF_RANGE) / (2.0 * VEL_HALF_RANGE)
    vel_b = np.clip(np.floor(vel_norm * 256.0), 0, 255).astype(np.uint8)
    cov_b = pack_cov1(P_all[:, :2, :2])[:, None]
    gam_b = np.rint(255.0 * np.clip(gamma, 0.0, 1.0)).astype(np.uint8)[:, None]
    return np.hstack((pos_b, vel_b, cov_b, gam_b))


def unpack_svu6(payload: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if payload.shape[-1] != 6:
        raise ValueError("SVU6 requires 6 payload bytes")
    pos = coordinates(payload[:, :2])
    vel = (payload[:, 2:4].astype(np.float64) + 0.5) * VEL_STEP - VEL_HALF_RANGE
    cov = unpack_cov1(payload[:, 4], add_pos_quant=True)
    gamma = payload[:, 5].astype(np.float64) / 255.0
    return pos, vel, cov, gamma


def voi_weight_matrix(beta_v: float, *, dt0: float = 0.1, horizon: int = 5, alpha: float = 0.9,
                      beta_r: float = 0.0) -> np.ndarray:
    """Exact discounted horizon weight matrix M_K = sum_{tau=0}^{K-1} alpha^tau F^T H^T H F."""
    M = np.zeros((4, 4), dtype=np.float64)
    for tau in range(horizon):
        if tau == 0:
            F_tau = I4
        else:
            F_tau, _ = singer_matrices(tau * dt0, beta_v, 0.0, beta_r=beta_r)
        C_tau = H_MAT @ F_tau
        M += (alpha ** tau) * (C_tau.T @ C_tau)
    return 0.5 * (M + M.T)


def run_local_og_kf_with_singer(mu: np.ndarray, cov: np.ndarray, gamma: np.ndarray,
                                time: np.ndarray, starts: np.ndarray,
                                beta_v: float, sigma_a: float,
                                *, beta_r: float = 0.0, gamma_min: float = 0.0,
                                r0: np.ndarray = SENSOR_XY, sigma_r0: float = 1.8,
                                fq: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Run causal Singer/Workspace-OU OG-KF locally over a sequence of HOC-Net outputs."""
    n = len(mu)
    F_all, Q_all = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r) if fq is None else fq
    states = np.empty((n, 4), dtype=np.float64)
    Ps = np.empty((n, 4, 4), dtype=np.float64)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=sigma_r0)
    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
        else:
            s_pred, P_pred = fast_predict(states[k - 1], Ps[k - 1], F_all[k], Q_all[k], r0=r0)
        states[k], Ps[k] = og_kf_update(s_pred, P_pred, mu[k], cov[k], float(gamma[k]), gamma_min=gamma_min)
    return states, Ps


def run_remote_og_kf_on_observations(mu: np.ndarray, cov: np.ndarray, gamma: np.ndarray,
                                     delivered: np.ndarray, time: np.ndarray, starts: np.ndarray,
                                     beta_v: float, sigma_a: float,
                                     *, beta_r: float = 0.0, gamma_min: float = 0.0,
                                     r0: np.ndarray = SENSOR_XY, sigma_r0: float = 1.8,
                                     fq: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Remote receiver running OG-KF on decoded measurements (coasts when delivered==False)."""
    eff_gamma = np.where(delivered, gamma, 0.0)
    return run_local_og_kf_with_singer(mu, cov, eff_gamma, time, starts, beta_v, sigma_a,
                                       beta_r=beta_r, gamma_min=gamma_min, r0=r0, sigma_r0=sigma_r0, fq=fq)


def prepare_local_conditional_states(mu: np.ndarray, cov: np.ndarray, gamma: np.ndarray,
                                     s_loc: np.ndarray, P_loc: np.ndarray,
                                     F_all: np.ndarray, Q_all: np.ndarray, starts: np.ndarray,
                                     beta_v: float, sigma_a: float, beta_r: float,
                                     *, r0: np.ndarray = SENSOR_XY, sigma_r0: float = 1.8) -> np.ndarray:
    """Compute exact conditional in-FOV branch state E[s_k | I_k^loc, O_k = 1] at every step."""
    n = len(mu)
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    s_init = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=sigma_r0)
    s_loc1 = np.empty((n, 4), dtype=np.float64)
    for k in range(n):
        if k == 0 or start_mask[k]:
            s_pred, P_pred = s_init, P_init
        else:
            s_pred, P_pred = fast_predict(s_loc[k - 1], P_loc[k - 1], F_all[k], Q_all[k], r0=r0)
        s_loc1[k], _ = og_kf_update(s_pred, P_pred, mu[k], cov[k], 1.0)
    return s_loc1


def max_cov_eigenvalue(covs: np.ndarray) -> float:
    """Return the maximum symmetric eigenvalue across a (N, D, D) covariance sequence."""
    c = np.asarray(covs, dtype=np.float64)
    return float(np.max(np.linalg.eigvalsh(0.5 * (c + np.swapaxes(c, -1, -2)))))


@dataclass(frozen=True)
class VoIBundle:
    s_loc: np.ndarray
    P_loc: np.ndarray
    wire4: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    wire6: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    F_all: np.ndarray
    Q_all: np.ndarray


def prepare_voi_bundle(mu: np.ndarray, cov: np.ndarray, gamma: np.ndarray,
                       time: np.ndarray, starts: np.ndarray,
                       beta_v: float, sigma_a: float,
                       *, beta_r: float = 0.0, gamma_min: float = 0.0,
                       formats: tuple[int, ...] = (4, 6),
                       r0: np.ndarray = SENSOR_XY, sigma_r0: float = 1.8) -> VoIBundle:
    """Precompute local OG-KF trajectory, CRC-verified wire packets, and dynamic matrices once per recording."""
    fq = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r)
    s_loc, P_loc = run_local_og_kf_with_singer(mu, cov, gamma, time, starts, beta_v, sigma_a,
                                               beta_r=beta_r, gamma_min=gamma_min,
                                               r0=r0, sigma_r0=sigma_r0, fq=fq)
    wire4 = None
    if 4 in formats:
        p4 = pack_uxy4(mu, cov, gamma)
        _, w4 = serialize(p4, time, node=1, mode=4)
        wire4 = unpack_uxy4(w4)
    wire6 = None
    if 6 in formats:
        p6 = pack_svu6(s_loc, P_loc, gamma)
        _, w6 = serialize(p6, time, node=1, mode=6)
        wire6 = unpack_svu6(w6)
    return VoIBundle(s_loc, P_loc, wire4, wire6, fq[0], fq[1])


@dataclass(frozen=True)
class VoIResult:
    rx_states: np.ndarray
    rx_covs: np.ndarray
    mirror_states: np.ndarray
    selected_bytes: np.ndarray
    transmitted: np.ndarray
    delivered: np.ndarray
    airtime_us: np.ndarray


def simulate_voi_osr(
    mu: np.ndarray,
    cov: np.ndarray,
    gamma: np.ndarray,
    time: np.ndarray,
    starts: np.ndarray,
    beta_v: float,
    sigma_a: float,
    link_by_bytes: dict[int, tuple[np.ndarray, np.ndarray]],
    expected_cost_by_bytes: dict[int, tuple[float, float]],
    *,
    beta_r: float = 0.0,
    gamma_min: float = 0.0,
    voi_gamma_power: float = 0.0,
    formats: tuple[int, ...] = (4, 6),
    lam: float = 0.0,
    horizon: int = 5,
    alpha: float = 0.9,
    p_ack: float = 1.0,
    ack_seed: int = 77001,
    heartbeat_max: int = 0,
    r0: np.ndarray = SENSOR_XY,
    sigma_r0: float = 1.8,
    precomputed: VoIBundle | None = None,
    reference_states: np.ndarray | None = None,
) -> VoIResult:
    """Run Algorithm 2 (closed-loop mirror VoI-OSR) over a paired link realization."""
    n = len(mu)
    if precomputed is None:
        precomputed = prepare_voi_bundle(mu, cov, gamma, time, starts, beta_v, sigma_a,
                                         beta_r=beta_r, gamma_min=gamma_min,
                                         formats=formats, r0=r0, sigma_r0=sigma_r0)
    s_ref = precomputed.s_loc if reference_states is None else np.asarray(reference_states, dtype=np.float64)
    F_all, Q_all = precomputed.F_all, precomputed.Q_all
    M_K = voi_weight_matrix(beta_v, dt0=0.1, horizon=horizon, alpha=alpha, beta_r=beta_r)
    sigma_v_stat = sigma_a / np.sqrt(2.0 * max(beta_v, 1e-4))
    sv2_plus_q = sigma_v_stat ** 2 + VEL_QUANT_VAR
    start_mask = np.zeros(n, dtype=bool)
    start_mask[starts] = True
    ack_draws = np.random.default_rng(ack_seed).random(n) < p_ack

    rx_states = np.empty((n, 4), dtype=np.float64)
    rx_covs = np.empty((n, 4, 4), dtype=np.float64)
    mir_states = np.empty((n, 4), dtype=np.float64)
    selected_bytes = np.zeros(n, dtype=np.int16)
    transmitted = np.zeros(n, dtype=bool)
    delivered = np.zeros(n, dtype=bool)
    airtime_us = np.zeros(n, dtype=np.float64)

    has4 = 4 in formats
    has6 = 6 in formats
    if has4:
        mu4, cov4, gam4 = precomputed.wire4
        p_del4, a_bar4 = expected_cost_by_bytes[4]
        deliv4, cost4 = link_by_bytes[4]
    if has6:
        pos6, vel6, cov6, _ = precomputed.wire6
        s6_all = clamp_workspace_batch(np.hstack((pos6, vel6)))
        p_del6, a_bar6 = expected_cost_by_bytes[6]
        deliv6, cost6 = link_by_bytes[6]

    s_init = np.array([r0[0], r0[1], 0.0, 0.0], dtype=np.float64)
    P_init = stationary_covariance(beta_v, sigma_a, beta_r, sigma_r0=sigma_r0)

    def apply6(k: int, P_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P_plus = np.zeros((4, 4), dtype=np.float64)
        P_plus[:2, :2] = cov6[k]
        P_plus[2, 2] = min(P_pred[2, 2], sigma_v_stat ** 2) + VEL_QUANT_VAR
        P_plus[3, 3] = min(P_pred[3, 3], sigma_v_stat ** 2) + VEL_QUANT_VAR
        return s6_all[k], P_plus

    silent_steps = 0
    s_mir = s_init
    P_mir = P_init
    for k in range(n):
        if k == 0 or start_mask[k]:
            s_mir_pred, P_mir_pred = s_init, P_init
            s_rx_pred, P_rx_pred = s_init, P_init
            silent_steps = 0
        else:
            Fk, Qk = F_all[k], Q_all[k]
            s_mir_pred, P_mir_pred = fast_predict(s_mir, P_mir, Fk, Qk, r0=r0)
            s_rx_pred, P_rx_pred = fast_predict(rx_states[k - 1], rx_covs[k - 1], Fk, Qk, r0=r0)

        best_B = 0
        best_util = 0.0
        best_mir_plus = None
        diff_prior = s_ref[k] - s_mir_pred
        prior_cost = float(diff_prior @ M_K @ diff_prior)
        w_k = 1.0 if voi_gamma_power <= 0.0 else float(gamma[k]) ** voi_gamma_power

        if has4:
            s4_p, P4_p = og_kf_update(s_mir_pred, P_mir_pred, mu4[k], cov4[k], float(gam4[k]), gamma_min=gamma_min)
            d4 = s_ref[k] - s4_p
            u4 = w_k * p_del4 * (prior_cost - float(d4 @ M_K @ d4)) - lam * a_bar4
            if u4 > best_util:
                best_util, best_B, best_mir_plus = u4, 4, (s4_p, P4_p)

        if has6:
            s6_p, P6_p = apply6(k, P_mir_pred)
            d6 = s_ref[k] - s6_p
            u6 = w_k * p_del6 * (prior_cost - float(d6 @ M_K @ d6)) - lam * a_bar6
            if u6 > best_util:
                best_util, best_B, best_mir_plus = u6, 6, (s6_p, P6_p)

        if best_B == 0 and heartbeat_max > 0 and silent_steps >= heartbeat_max and gamma[k] >= max(0.5, gamma_min):
            best_B = formats[-1]
            best_mir_plus = (
                apply6(k, P_mir_pred)
                if best_B == 6
                else og_kf_update(s_mir_pred, P_mir_pred, mu4[k], cov4[k], float(gam4[k]), gamma_min=gamma_min)
            )

        if best_B == 0:
            s_mir, P_mir = s_mir_pred, P_mir_pred
            rx_states[k], rx_covs[k] = s_rx_pred, P_rx_pred
            silent_steps += 1
        else:
            selected_bytes[k] = best_B
            transmitted[k] = True
            is_del = bool(deliv6[k] if best_B == 6 else deliv4[k])
            delivered[k] = is_del
            airtime_us[k] = float(cost6[k] if best_B == 6 else cost4[k])
            if is_del:
                if best_B == 6:
                    rx_states[k], rx_covs[k] = apply6(k, P_rx_pred)
                else:
                    rx_states[k], rx_covs[k] = og_kf_update(s_rx_pred, P_rx_pred, mu4[k], cov4[k],
                                                            float(gam4[k]), gamma_min=gamma_min)
                if ack_draws[k]:
                    s_mir, P_mir = best_mir_plus
                    silent_steps = 0
                else:
                    s_mir, P_mir = s_mir_pred, P_mir_pred
                    silent_steps += 1
            else:
                rx_states[k], rx_covs[k] = s_rx_pred, P_rx_pred
                s_mir, P_mir = s_mir_pred, P_mir_pred
                silent_steps += 1
        mir_states[k] = s_mir

    return VoIResult(rx_states, rx_covs, mir_states, selected_bytes, transmitted, delivered, airtime_us)


def clamp_workspace_batch(states: np.ndarray) -> np.ndarray:
    out = states.copy()
    for ax in range(2):
        lo_m = out[:, ax] < _LO_XY[ax]
        out[lo_m, ax] = _LO_XY[ax]
        out[lo_m, ax + 2] = np.maximum(out[lo_m, ax + 2], 0.0)
        hi_m = out[:, ax] > _HI_XY[ax]
        out[hi_m, ax] = _HI_XY[ax]
        out[hi_m, ax + 2] = np.minimum(out[hi_m, ax + 2], 0.0)
    out[:, 2:4] = np.clip(out[:, 2:4], -VEL_HALF_RANGE, VEL_HALF_RANGE)
    return out
