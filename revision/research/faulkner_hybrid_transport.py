"""Fixed spatial and conventional wire formats, with paired flat-link OFDM draws."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn
from sklearn.decomposition import PCA

from jispin.phy import (ACTIVE, PHY, ChannelDraws, autoregressive, complex_normal, pack_frame,
                        paired_erasure, pilot_estimates, qpsk_pair_log_success, retry_residual,
                        synchronization_probability, unpack_frame)
from jispin.scenes import load_config
from research.faulkner_data import SENSOR_XY


SIZES = (1, 2, 3, 12, 64, 72)
PROFILES = tuple(load_config('study')['profiles'])
HALF_RANGE_M = 3.
SEPARATION_S = .002


def first_attempt_schedule(times):
    """Preserve capture order and leave an exclusive first/retry slot per row."""
    offset = SEPARATION_S * np.arange(len(times))
    return np.maximum.accumulate(times - offset) + offset


def coordinate_bytes(xy, size):
    grid = 1 << (4 * size)
    normalized = (xy - SENSOR_XY + HALF_RANGE_M) / (2 * HALF_RANGE_M)
    cell = np.clip(np.floor(normalized * grid), 0, grid - 1).astype(np.uint32)
    combined = cell[:, 0] * grid + cell[:, 1]
    shift = 8 * np.arange(size - 1, -1, -1, dtype=np.uint32)
    return (combined[:, None] >> shift).astype(np.uint8)


def coordinates(payload):
    size = payload.shape[1]
    grid = 1 << (4 * size)
    shift = 8 * np.arange(size - 1, -1, -1, dtype=np.uint32)
    packed = (payload.astype(np.uint32) << shift).sum(axis=1)
    cells = np.column_stack((packed // grid, packed % grid))
    return (cells + .5) * (2 * HALF_RANGE_M / grid) - HALF_RANGE_M + SENSOR_XY


def full_payload(frames, with_mask):
    flat = frames.reshape(-1, 64)
    code = np.rint(4 * flat)
    if not ((code == 4 * flat).all() and (code >= 0).all() and (code <= 255).all()):
        raise ValueError('Measured benchmark cannot be encoded exactly as quarter-degree raw bytes')
    payload = code.astype(np.uint8)
    if with_mask:
        payload = np.column_stack((payload, np.full((len(payload), 8), 255, dtype=np.uint8)))
    return payload


def decode_full(payload):
    if payload.shape[1] == 72 and not (payload[:, 64:] == 255).all():
        raise ValueError('Faulkner full-observation comparison assumes all recorded pixels valid')
    return payload[:, :64].reshape(-1, 8, 8).astype(float) / 4


@dataclass(frozen=True)
class TransformCodec:
    name: str
    lo: np.ndarray
    hi: np.ndarray
    mean: np.ndarray
    axes: np.ndarray

    @classmethod
    def fit(cls, name, frames):
        flat = frames.reshape(-1, 64)
        if name == 'DCT':
            # Order the 2-D basis by increasing row-plus-column frequency.
            order = sorted(range(64), key=lambda i: (i // 8 + i % 8, i % 8))[:12]
            axes = idctn(np.eye(64).reshape(64, 8, 8), axes=(1, 2), norm='ortho').reshape(64, 64)[order]
            mean = np.zeros(64)
        else:
            model = PCA(n_components=12, svd_solver='full').fit(flat)
            mean, axes = model.mean_, model.components_
        coefficient = (flat - mean) @ axes.T
        lo = coefficient.min(axis=0)
        hi = np.maximum(coefficient.max(axis=0), lo + 1e-8)
        return cls(name, lo, hi, mean, axes)

    def encode(self, frames, size):
        coefficient = (frames.reshape(-1, 64) - self.mean) @ self.axes[:size].T
        level = (coefficient - self.lo[:size]) / (self.hi[:size] - self.lo[:size])
        return np.rint(255 * np.clip(level, 0, 1)).astype(np.uint8)

    def decode(self, payload):
        size = payload.shape[1]
        value = payload / 255 * (self.hi[:size] - self.lo[:size]) + self.lo[:size]
        return (value @ self.axes[:size] + self.mean).reshape(-1, 8, 8)


def serialize(payload, first_times, *, node, mode):
    """Keep exact protected frames. Report type and length are already in the PHY header."""
    ticks = np.rint(first_times * 1000).astype(np.int64)
    frames = [pack_frame(row.tobytes(), node=node, sequence=i, ticks=int(t % 65536), mode=mode)
              for i, (row, t) in enumerate(zip(payload, ticks, strict=True))]
    protected = np.frombuffer(b''.join(frames), dtype=np.uint8).reshape(len(frames), -1)
    decoded = np.frombuffer(b''.join(map(unpack_frame, frames)), dtype=np.uint8).reshape(payload.shape)
    if protected.shape[1] * 8 != PHY.budget(payload.shape[1]).protected_bits:
        raise ValueError('Serialized reports and protected-bit accounting differ')
    return protected, decoded


def hold_observations(values, received, initial):
    previous = np.maximum.accumulate(np.where(received, np.arange(len(values)), -1))
    return np.concatenate((initial[None], values), axis=0)[previous + 1]


def flat_channel(count, start_rows, seed):
    """Use the existing profile, synchronization, decoder and dependent retry laws.

    Samples describe a flat unit-gain link independent of thermal frames and
    coordinates. The slow process starts fresh only after a recording time gap.
    """
    rng = np.random.default_rng(seed)
    nprofiles = len(PROFILES)
    shape = (count, nprofiles, 2)
    mean, jitter, drop = (np.array([p[key] for p in PROFILES]) for key in ('snr_db', 'jitter_db', 'erasure'))
    slow = rng.normal(size=shape[:2])
    for first, last in zip(start_rows, np.r_[start_rows[1:], count], strict=True):
        slow[first:last] = autoregressive(slow[first:last], .82)
    residual = retry_residual(rng.normal(size=shape[:2]), rng.normal(size=shape[:2]), .65)
    snr = mean[None, :, None] + jitter[None, :, None] * (.7 * slow[..., None] + np.sqrt(1 - .7 ** 2) * residual)
    noise = 10 ** (-snr / 10)
    synchronized = rng.random(shape) < synchronization_probability(snr)
    erased = paired_erasure(rng.random(shape[:2] + (3,)), drop, .35)
    decoder_uniform = rng.random(shape)
    quality, pair_logs = [], []
    for start in range(0, count, 256):
        block = noise[start:start + 256]
        response = np.ones(block.shape + (len(ACTIVE),), dtype=complex)
        innovations = complex_normal(rng, block.shape + (PHY.preamble_symbols, len(ACTIVE)))
        estimate = pilot_estimates(response, block, innovations).mean(axis=-2)
        quality.append(10 * np.log10(np.mean(np.abs(estimate)**2, axis=-1) / block))
        pair_logs.append(qpsk_pair_log_success(response, estimate, block))
    return ChannelDraws(synchronized, erased, None, np.concatenate(quality), snr, residual,
                        np.concatenate(pair_logs), decoder_uniform, np.ones(shape, dtype=bool))
