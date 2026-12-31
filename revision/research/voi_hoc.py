"""Observability-decoupled heteroscedastic causal thermal estimator (HOC-Net).

Uses a strictly causal asymmetric per-pixel background tracker to remove
cross-day spatial background shifts without future frames or empty-room
commissioning, followed by the benchmark's causal CNN-LSTM backbone with a
6-output heteroscedastic Gaussian + observability head:

    nll = -O log g - (1-O) log(1-g) + O/2 [ (r-mu)' S^-1 (r-mu) + log det S ]

Training uses contiguous trajectories including out-of-FOV excursions; only
in-FOV frames supervise spatial position and covariance, while all frames
supervise frustum observability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch import nn

from research.faulkner_benchmark import blocks
from research.faulkner_data import (HEIGHT, REFERENCE_HEIGHT, CausalPreprocess, local_coords, survey_to_world,
                                    temporal_indices)


SIGMA_FLOOR_LOCAL = .05 / (HEIGHT - REFERENCE_HEIGHT)   # 5 cm floor in survey units
WORLD_SCALE = HEIGHT - REFERENCE_HEIGHT
SEED = 52911


def contiguous_split(recording, fractions=(.8, .9)):
    """Chronological split over every row, retaining out-of-FOV excursions."""
    n = len(recording.xy)
    t, v = int(fractions[0] * n), int(fractions[1] * n)
    index = np.arange(n)
    return dict(train=index[:t], validation=index[t:v], test=index[v:])


@dataclass(frozen=True)
class CausalAdaptivePreprocess:
    """Strictly causal asymmetric per-pixel thermal background tracker + Day-1 scale.

    For each spatial-median-removed frame rel[t], outputs residual = rel[t] - bg[t]
    BEFORE updating bg[t+1]. Because human bodies are warmer than indoor floor/wall
    backgrounds, negative residuals update faster than clipped positive residuals,
    tracking cross-day spatial background gradients without absorbing a person in
    the field of view.
    """
    scale: float
    alpha_neg: float = .04
    alpha_pos: float = .004
    clip_pos: float = .25

    @classmethod
    def residual_sequence(cls, frames, *, alpha_neg=.04, alpha_pos=.004, clip_pos=.25):
        rel = CausalPreprocess.common_relative(frames)
        bg = np.zeros((8, 8), dtype=np.float64)
        res = np.empty_like(rel, dtype=np.float64)
        for t in range(len(rel)):
            diff = rel[t] - bg
            res[t] = diff
            step = np.where(diff < 0.0, alpha_neg * diff, alpha_pos * np.minimum(diff, clip_pos))
            bg = bg + step
        return res

    @classmethod
    def fit(cls, frames, *, alpha_neg=.04, alpha_pos=.004, clip_pos=.25):
        res = cls.residual_sequence(frames, alpha_neg=alpha_neg, alpha_pos=alpha_pos, clip_pos=clip_pos)
        scale = max(float(np.quantile(np.abs(res), .95)), .25)
        return cls(scale, alpha_neg, alpha_pos, clip_pos)

    def apply(self, frames):
        res = self.residual_sequence(frames, alpha_neg=self.alpha_neg, alpha_pos=self.alpha_pos, clip_pos=self.clip_pos)
        return (res / self.scale).astype(np.float32)


def contrast_features(normalized_frames):
    """Per-frame causal physical SNR descriptors (peak, q95, temporal RMS diff)."""
    peak = normalized_frames.max(axis=(1, 2))
    q95 = np.quantile(normalized_frames, .95, axis=(1, 2))
    diff = np.zeros(len(normalized_frames), dtype=np.float32)
    if len(normalized_frames) > 1:
        diff[1:] = np.sqrt(np.mean((normalized_frames[1:] - normalized_frames[:-1]) ** 2, axis=(1, 2)))
    return np.stack((peak, q95, diff), axis=1).astype(np.float32)


class HOCNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = blocks(1, 8, 2)
        self.first = nn.LSTM(8 * 64, 64, batch_first=True)
        self.second = nn.LSTM(64, 16, batch_first=True)
        self.readout = nn.Linear(16 + 3, 6)

    def forward(self, image, aux):
        batch, time, rows, columns = image.shape
        features = self.body(image.reshape(-1, 1, rows, columns)).reshape(batch, time, -1)
        past, _ = self.first(features)
        latent, _ = self.second(past)
        return self.readout(torch.cat((latent[:, -1], aux), dim=1))


def unpack(raw):
    """Readout to (mean, Cholesky factor, observability logit) in survey units."""
    mu = raw[:, :2]
    l11 = torch.exp(raw[:, 2].clamp(-4.0, 3.0)) + SIGMA_FLOOR_LOCAL
    l22 = torch.exp(raw[:, 3].clamp(-4.0, 3.0)) + SIGMA_FLOOR_LOCAL
    l21 = raw[:, 4].clamp(-10.0, 10.0)
    return mu, l11, l21, l22, raw[:, 5]


def hoc_loss(raw, target, observed, *, spatial_only=False):
    mu, l11, l21, l22, logit = unpack(raw)
    residual = target - mu
    z1 = residual[:, 0] / l11
    z2 = (residual[:, 1] - l21 * z1) / l22
    nees_val = z1 ** 2 + z2 ** 2
    logdet = 2 * (torch.log(l11) + torch.log(l22))
    weight = observed.float()
    if spatial_only:
        spatial = (weight * (residual ** 2).sum(dim=1)).sum() / weight.sum().clamp_min(1)
    else:
        spatial = (weight * .5 * (nees_val + logdet)).sum() / weight.sum().clamp_min(1)
    visibility = nn.functional.binary_cross_entropy_with_logits(logit, weight)
    return spatial + visibility


def _centers(history, subset):
    return np.maximum(history[subset], subset[0])


def train_arrays(features, aux, target, observed, history, train_rows, valid_rows, path,
                 *, warmup=6, epochs=24, patience=6, seed=SEED, log=print):
    """Train HOCNet on explicit index arrays (supports both Day-1 split and LOSO)."""
    torch.manual_seed(seed)
    model = HOCNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x = torch.from_numpy(features)
    c = torch.from_numpy(aux)
    y = torch.as_tensor(target, dtype=torch.float32)
    o = torch.as_tensor(observed, dtype=torch.float32)
    train_history = _centers(history, train_rows)
    valid_history = _centers(history, valid_rows)
    trace, best, wait = [], np.inf, 0
    for epoch in range(warmup + epochs):
        stage_one = epoch < warmup
        model.train()
        for choose in torch.randperm(len(train_rows)).split(96):
            idx = choose.numpy()
            rows = train_rows[idx]
            batch_x = x[train_history[idx]]
            if epoch > 0:
                jitter = 0.08 * torch.randn((batch_x.shape[0], 1, 8, 8), dtype=batch_x.dtype)
                batch_x = batch_x + jitter
            loss = hoc_loss(model(batch_x, c[rows]), y[rows], o[rows], spatial_only=stage_one)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            chunks = np.array_split(np.arange(len(valid_rows)), max(1, len(valid_rows) // 256))
            raw = torch.cat([model(x[valid_history[q]], c[valid_rows[q]]) for q in chunks])
            score = float(hoc_loss(raw, y[valid_rows], o[valid_rows]))
        trace.append({"epoch": epoch + 1, "stage": "warmup" if stage_one else "joint", "validation_nll": score})
        log(f"HOC epoch {epoch + 1} {'warmup' if stage_one else 'joint'} val {score:.4f}")
        if stage_one:
            continue
        if score < best - 1e-5:
            best, wait = score, 0
            torch.save(model.state_dict(), path)
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval(), trace


def train(features, aux, target, observed, history, split, path, *, warmup=6, epochs=24, patience=6, log=print):
    return train_arrays(features, aux, target, observed, history, split["train"], split["validation"],
                        path, warmup=warmup, epochs=epochs, patience=patience, log=log)


@torch.inference_mode()
def raw_outputs(model, features, aux, history, rows=None):
    """Return raw readouts for the requested rows using per-frame convolution caching."""
    rows = np.arange(len(history)) if rows is None else np.asarray(rows)
    result = np.full((len(history), 6), np.nan, dtype=np.float64)
    if rows.size == 0:
        return result
    values = torch.from_numpy(features)
    aux_t = torch.from_numpy(aux)
    conv = torch.cat([model.body(v[:, None]).flatten(1) for v in values.split(512)])
    for chunk in np.array_split(rows, max(1, (len(rows) + 255) // 256)):
        if chunk.size:
            first, _ = model.first(conv[history[chunk]])
            second, _ = model.second(first)
            result[chunk] = model.readout(torch.cat((second[:, -1], aux_t[chunk]), dim=1)).double().numpy()
    return result


@dataclass(frozen=True)
class Calibration:
    tau_gamma: float
    tau_sigma: float


def decode(raw, calibration: Calibration):
    """World-frame mean (m), covariance (m^2) and calibrated observability."""
    mu = survey_to_world(raw[:, :2])
    l11 = np.exp(np.clip(raw[:, 2], -4.0, 3.0)) + SIGMA_FLOOR_LOCAL
    l22 = np.exp(np.clip(raw[:, 3], -4.0, 3.0)) + SIGMA_FLOOR_LOCAL
    l21 = np.clip(raw[:, 4], -10.0, 10.0)
    cov = np.empty((len(raw), 2, 2))
    cov[:, 0, 0] = l11 ** 2
    cov[:, 0, 1] = cov[:, 1, 0] = l11 * l21
    cov[:, 1, 1] = l21 ** 2 + l22 ** 2
    cov *= calibration.tau_sigma * WORLD_SCALE ** 2
    gamma = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 5] / calibration.tau_gamma, -30.0, 30.0)))
    return mu, cov, gamma


def nees(mu, cov, truth):
    e = truth - mu
    return np.einsum("ni,nij,nj->n", e, np.linalg.inv(cov), e)


def calibrate(raw, truth, observed):
    """Scalar temperature for observability and scalar covariance inflation on validation."""
    logit = raw[:, 5]
    target = observed.astype(float)

    def bce(log_tau):
        p = np.clip(1.0 / (1.0 + np.exp(-np.clip(logit / np.exp(log_tau), -30.0, 30.0))), 1e-9, 1 - 1e-9)
        return -np.mean(target * np.log(p) + (1 - target) * np.log(1 - p))

    tau_gamma = float(np.exp(minimize_scalar(bce, bounds=(-3, 3), method="bounded").x))
    unit = Calibration(1.0, 1.0)
    mu, cov, _ = decode(raw[observed], unit)
    tau_sigma = float(np.clip(np.mean(nees(mu, cov, truth[observed])) / 2.0, 0.25, 25.0))
    return Calibration(tau_gamma, tau_sigma)


def fit_singer(xy, time, starts, *, horizon_lags=(5, 10, 20, 30), max_gap=.5):
    """Multi-lag Ornstein-Uhlenbeck (Singer) indoor velocity fit on training coordinates."""
    dt = np.diff(time)
    keep = (dt > .02) & (dt < max_gap)
    keep &= ~np.isin(np.arange(1, len(time)), starts)
    velocity = np.where(keep[:, None], np.diff(xy, axis=0) / np.where(keep, dt, 1.0)[:, None], np.nan)
    seg = np.cumsum(np.isin(np.arange(len(time)), starts))
    step_seg = seg[1:]
    betas, lags_info = [], {}
    for lag in horizon_lags:
        if lag >= len(velocity):
            continue
        valid = (np.isfinite(velocity[:-lag]).all(axis=1) & np.isfinite(velocity[lag:]).all(axis=1)
                 & (step_seg[:-lag] == step_seg[lag:]))
        if valid.sum() < 50:
            continue
        prev, curr = velocity[:-lag][valid], velocity[lag:][valid]
        corr = float(np.sum(prev * curr) / np.sum(prev ** 2))
        lag_dt = float(np.median(time[lag + 1:][valid] - time[1:-lag][valid]))
        if corr > 0.05:
            beta_lag = float(-np.log(min(corr, 0.9999)) / lag_dt)
            betas.append(beta_lag)
            lags_info[str(lag)] = {"dt_s": lag_dt, "corr": corr, "beta_v": beta_lag}
    beta_v = float(np.median(betas)) if betas else 0.5
    v_var = float(np.nanvar(velocity))
    sigma_a = float(np.sqrt(2.0 * beta_v * v_var))
    return {"beta_v": beta_v, "sigma_a": sigma_a, "velocity_rms_mps": float(np.sqrt(np.nanmean(velocity ** 2))),
            "lags": lags_info}


def prepare(records, train_rows):
    """Fit causal adaptive preprocessing on Day-1 training prefix and apply to every recording."""
    end = int(train_rows[-1]) + 1
    preprocess = CausalAdaptivePreprocess.fit(records["day1"].frames[:end])
    features = {name: preprocess.apply(r.frames) for name, r in records.items()}
    aux = {name: contrast_features(feat) for name, feat in features.items()}
    histories = {name: temporal_indices(r, 10) for name, r in records.items()}
    return preprocess, features, aux, histories


def targets(recording):
    return local_coords(recording.xy).astype(np.float32), recording.in_fov
