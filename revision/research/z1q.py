"""One-byte reports and confidence policies for the frozen development design."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import logit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from jispin.evaluate import decide
from jispin.models import to_tensor
from jispin.radio import CSI_FEATURES
from jispin.scenes import PIXELS, view_axes
from research.sensing_data import wire_roundtrip


@dataclass(frozen=True)
class Estimate:
    decision: np.ndarray
    xy: np.ndarray
    features: np.ndarray


def estimate(frames, masks, room):
    """Use the archived geometric rule and observe its thermal support."""
    medians = np.zeros(len(frames))
    mad = np.zeros(len(frames))
    for i, (frame, mask) in enumerate(zip(frames, masks, strict=True)):
        if mask.any():
            medians[i] = np.median(frame[mask])
            mad[i] = np.median(np.abs(frame[mask] - medians[i]))
    relative = frames - medians[:, None, None]
    threshold = np.maximum(.8, 2.5 * np.maximum(.15, 1.4826 * mad))
    excess = np.where(masks, relative - threshold[:, None, None], 0.)
    weights = np.maximum(excess, 0.)
    total = weights.sum(axis=(1, 2))
    center = (weights[..., None] * PIXELS).sum(axis=(1, 2)) / np.maximum(total[:, None], 1e-12)
    tangent = np.tan(np.deg2rad(room.fov_deg) / 2)
    rays = np.column_stack(((center - 3.5) * tangent / 4, np.ones(len(center)))) @ view_axes(room)
    xy = (np.asarray(room.camera[:2]) + (1.10 - room.camera[2]) / rays[:, 2, None] * rays[:, :2]) / room.dimensions[:2]
    occupied = total > 0
    invalid = ~masks.any(axis=(1, 2)) | (occupied & ((xy < 0) | (xy > 1)).any(axis=1))
    quadrant = 1 + (xy[:, 0] >= .5) + 2 * (xy[:, 1] >= .5)
    decision = np.where(invalid, -1, np.where(occupied, quadrant, 0)).astype(np.int8)
    peak = np.where(masks, relative, -np.inf).max(axis=(1, 2)) - threshold
    features = np.column_stack((np.where(np.isfinite(peak), peak, 0.), np.log1p(total),
                                (weights > 0).mean(axis=(1, 2)), masks.mean(axis=(1, 2)),
                                np.where(occupied & ~invalid, np.abs(xy - .5).min(axis=1), 0.),
                                decision[:, None] == np.arange(5)))
    return Estimate(decision, xy, features)


def local_view(sensor, transform):
    raw = wire_roundtrip(transform.pack_full(sensor.frames, sensor.masks), 72)
    frames, masks = transform.unpack_full(raw)
    windows = [estimate(f, m, s.room) for f, m, s in zip(frames, masks, sensor.sessions, strict=True)]
    return Estimate(*(np.stack([getattr(window, key) for window in windows]) for key in Estimate.__dataclass_fields__))


def encode_q(decision, confidence):
    if not np.isin(decision, (-1, 0, 1, 2, 3, 4)).all() or not np.isfinite(confidence).all():
        raise ValueError("invalid state or confidence")
    state = np.where(decision < 0, 5, decision).astype(np.uint8)
    confidence_bits = np.where(state == 5, 0, np.rint(31 * np.clip(confidence, 0, 1))).astype(np.uint8)
    return ((state << 5) | confidence_bits)[..., None]


def decode_q(payload):
    if payload.dtype != np.uint8 or payload.shape[-1] != 1:
        raise ValueError("Z1-Q requires exactly one byte")
    value = payload[..., 0]
    state = value >> 5
    return np.where(state < 5, state, -1).astype(np.int8), np.where(state < 5, (value & 31) / 31, 0.)


def encode_xy(estimate):
    """Four bits per metric-normalized axis with exact quadrant boundaries."""
    xy = np.where((estimate.decision > 0)[..., None], estimate.xy, 0.)
    xb, yb = (np.minimum(13, (14 * xy[..., 0]).astype(np.uint8)),
              np.minimum(15, (16 * xy[..., 1]).astype(np.uint8)))
    return np.where(estimate.decision < 0, 240,
                    np.where(estimate.decision == 0, 224, (xb << 4) | yb)).astype(np.uint8)[..., None]


def decode_xy(payload):
    value = payload[..., 0]
    x, y = value >> 4, value & 15
    return np.where(x == 15, -1, np.where(x == 14, 0, 1 + (x >= 7) + 2 * (y >= 8))).astype(np.int8)


@dataclass(frozen=True)
class Correctness:
    predictor: object
    calibrator: object

    @classmethod
    def fit(cls, x, correct, valid, cx, cc, cv):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x[valid], correct[valid])
        adjust = LogisticRegression(C=100., max_iter=1000)
        adjust.fit(model.decision_function(cx[cv])[:, None], cc[cv])
        return cls(model, adjust)

    def predict(self, features, valid):
        result = np.zeros(valid.shape)
        if valid.any():
            score = self.predictor.decision_function(features[valid])[:, None]
            result[valid] = self.calibrator.predict_proba(score)[:, 1]
        return result


@dataclass(frozen=True)
class Wireless:
    decision: np.ndarray
    legacy: np.ndarray
    features: np.ndarray
    available: np.ndarray


@torch.no_grad()
def wireless(link, fitted, calibration):
    score = fitted.rf_networks[5](to_tensor(fitted.normalize_csi(link.csi))).numpy()
    posterior = softmax(score / calibration.shared_rf[5], axis=-1)
    order = np.sort(posterior, axis=-1)
    decision = np.where(link.csi_available, posterior.argmax(axis=-1), -1).astype(np.int8)
    posterior[~link.csi_available] = np.nan
    legacy = decide(posterior, calibration.thresholds["RF"])
    observed = ["estimated_snr_db", "availability_fraction", "age_since_prior_csi_s", "measurement_lag_s"]
    rf_features = link.csi[..., [CSI_FEATURES.index(field) for field in observed]]
    features = np.concatenate((logit(order[..., -1:].clip(1e-6, 1 - 1e-6)),
                               (order[..., -1] - order[..., -2])[..., None], rf_features,
                               decision[..., None] == np.arange(5)), axis=-1)
    return Wireless(decision, legacy, features, link.csi_available)


def policies(heat, thermal_p, received, rf, rf_p, design):
    thermal = received & (heat >= 0)
    trust = rf.available & (rf_p >= design["reliable_rf_floor"])
    # The availability policy always uses available RF as a fallback and lets
    # it override a thermal decision below an even-odds correctness score.
    switch_any = rf.available & (~thermal | (thermal_p < design["available_thermal_floor"]))
    switch_reliable = trust & (~thermal | (rf_p >= thermal_p + design["override_lead"]))
    retained = np.where(thermal, heat, -1)
    reliable = np.where(switch_reliable, rf.decision, retained).astype(np.int8)
    score = np.where(switch_reliable, rf_p, np.where(thermal, thermal_p, 0.))
    return {"Z1-Q-thermal": retained, "Z1-Q-fallback": np.where(thermal, heat, rf.legacy),
            "Z1-Q-available": np.where(switch_any, rf.decision, retained), "Z1-Q-reliable": reliable}, score, switch_reliable
