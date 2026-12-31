"""Frequency-domain OFDM reference and the retry/availability layer.

All arrays in the retry layer have a last attempt axis of length two.
The second draw exists for pairing and is observable only if transmitted.
"""

from __future__ import annotations

from binascii import crc_hqx
from dataclasses import dataclass
from struct import Struct

import numpy as np
from scipy.special import expit, log_ndtr

from semantic_iot.presence_rf import ACTIVE_SUBCARRIER_INDICES


HEADER = Struct(">HHHBBH")
CRC = Struct(">H")
ACTIVE = ACTIVE_SUBCARRIER_INDICES.copy()
PILOTS = np.array([-21, -7, 7, 21])
DATA = np.flatnonzero(~np.isin(ACTIVE, PILOTS))
TRAINING = np.where((np.arange(len(ACTIVE)) % 7) < 3, 1.0, -1.0)
for _array in (ACTIVE, PILOTS, DATA, TRAINING):
    _array.setflags(write=False)


@dataclass(frozen=True)
class Phy:
    center_hz: float = 2.45e9
    sample_hz: int = 20_000_000
    fft: int = 64
    cp: int = 16
    preamble_symbols: int = 4
    guard: int = 32
    retry_delay_s: float = 0.001
    sync_center_db: float = 0.0
    sync_scale_db: float = 1.25

    @property
    def spacing_hz(self) -> float:
        return self.sample_hz / self.fft

    @property
    def symbol_samples(self) -> int:
        return self.fft + self.cp

    @property
    def preamble_samples(self) -> int:
        return self.preamble_symbols * self.symbol_samples

    @property
    def frequencies_hz(self) -> np.ndarray:
        return self.center_hz + self.spacing_hz * ACTIVE

    def budget(self, payload_bytes: int) -> Budget:
        if not isinstance(payload_bytes, int) or not 0 <= payload_bytes <= 65535:
            raise ValueError("payload bytes must be an unsigned 16-bit integer")
        protected = 8 * (HEADER.size + CRC.size + payload_bytes)
        capacity = 2 * len(DATA)
        symbols = (protected + capacity - 1) // capacity
        samples = self.preamble_samples + self.guard + symbols * self.symbol_samples
        return Budget(payload_bytes, protected, symbols, capacity * symbols - protected,
                      self.preamble_samples, self.guard, symbols * self.fft,
                      symbols * self.cp, samples, 1000 * samples / self.sample_hz)


@dataclass(frozen=True)
class Budget:
    payload_bytes: int
    protected_bits: int
    symbols: int
    padding_bits: int
    preamble_samples: int
    guard_samples: int
    useful_data_samples: int
    data_cp_samples: int
    samples: int
    airtime_ms: float


PHY = Phy()


def pack_frame(payload: bytes, *, node: int = 0, sequence: int = 0,
               ticks: int = 0, mode: int = 0) -> bytes:
    """Network-order node/sequence/ticks, mode, reserved, length and CRC-16."""
    data = HEADER.pack(node, sequence, ticks, mode, 0, len(payload)) + payload
    return data + CRC.pack(crc_hqx(data, 0xffff))


def unpack_frame(frame: bytes) -> bytes:
    if len(frame) < HEADER.size + CRC.size:
        raise ValueError("truncated frame")
    _, _, _, _, reserved, length = HEADER.unpack_from(frame)
    if len(frame) != HEADER.size + length + CRC.size or reserved != 0:
        raise ValueError("invalid frame header")
    (checksum,) = CRC.unpack(frame[-CRC.size:])
    if crc_hqx(frame[:-CRC.size], 0xffff) != checksum:
        raise ValueError("CRC mismatch")
    return frame[HEADER.size:-CRC.size]


def complex_normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def pilot_estimates(channel: np.ndarray, noise_power: np.ndarray,
                    innovations: np.ndarray) -> np.ndarray:
    """LS estimates after dividing received training tones by their known signs."""
    return channel[..., None, :] + np.sqrt(noise_power[..., None, None]) * innovations * TRAINING


def qpsk_pair_log_success(channel: np.ndarray, estimate: np.ndarray,
                          noise_power: np.ndarray) -> np.ndarray:
    """Exact conditional probability for both Gray QPSK sign decisions.

    H is the simulator's channel and is confined to the delivery calculation.
    The receiver's complex division uses only its training estimate. Noise power
    is the variance of one complex frequency-domain AWGN sample at unit symbol
    energy. CP, preamble, guard, pilots and unprotected pad never enter this law.
    """
    unit = np.conj(estimate) / np.maximum(np.abs(estimate), 1e-30)
    projected = (channel * unit)[..., DATA] / np.sqrt(noise_power[..., None])
    return log_ndtr(projected.real - projected.imag) + log_ndtr(projected.real + projected.imag)


def decoder_probability(pair_log_success: np.ndarray, payload_bytes: int) -> np.ndarray:
    pairs = PHY.budget(payload_bytes).protected_bits // 2
    complete, remainder = divmod(pairs, len(DATA))
    log_probability = (complete * pair_log_success.sum(axis=-1)
                       + pair_log_success[..., :remainder].sum(axis=-1))
    return np.exp(log_probability)


def autoregressive(innovation: np.ndarray, rho: float) -> np.ndarray:
    """Stationary, unit-variance AR(1) over the first axis."""
    if not 0 <= rho < 1:
        raise ValueError("temporal AR coefficient out of bounds")
    result = np.empty_like(innovation)
    result[0] = innovation[0]
    scale = np.sqrt(1 - rho ** 2)
    for t in range(1, len(result)):
        result[t] = rho * result[t - 1] + scale * innovation[t]
    return result


def retry_residual(first: np.ndarray, innovation: np.ndarray, rho: float) -> np.ndarray:
    if not 0 <= rho <= 1:
        raise ValueError("retry correlation out of bounds")
    return np.stack((first, rho * first + np.sqrt(1 - rho ** 2) * innovation), axis=-1)


def paired_erasure(draws: np.ndarray, probability: np.ndarray,
                   persistence: float) -> np.ndarray:
    """Copy the first Bernoulli with probability persistence; otherwise refresh."""
    if not 0 <= persistence <= 1 or np.any((probability < 0) | (probability > 1)):
        raise ValueError("invalid erasure parameters")
    first = draws[..., 0] < probability
    second = np.where(draws[..., 2] < persistence, first, draws[..., 1] < probability)
    return np.stack((first, second), axis=-1)


@dataclass(frozen=True)
class ChannelDraws:
    synchronized: np.ndarray
    erased: np.ndarray
    csi_features: np.ndarray
    quality_db: np.ndarray
    true_snr_db: np.ndarray
    residual_db: np.ndarray
    pair_log_success: np.ndarray
    decoder_uniform: np.ndarray
    estimator_available: np.ndarray
    training_estimates: np.ndarray | None = None


@dataclass(frozen=True)
class LinkOutcome:
    reason: np.ndarray
    used: np.ndarray
    delivered: np.ndarray
    selected_attempt: np.ndarray
    csi_available: np.ndarray
    tx_samples: np.ndarray
    decoder_success_probability: np.ndarray


SUCCESS, ERASURE, SYNC_FAIL, PROTECTED_ERROR = range(4)


def route_link(channel: ChannelDraws, payload_bytes: int, *, retry: bool = True) -> LinkOutcome:
    """Use decoded-attempt CSI when possible; otherwise use observed quality."""
    success_probability = decoder_probability(channel.pair_log_success, payload_bytes)
    return route_attempts(channel, payload_bytes, success_probability, retry=retry)


def route_attempts(channel: ChannelDraws, payload_bytes: int,
                   success_probability: np.ndarray, *, retry: bool) -> LinkOutcome:
    """Apply the forward attempt and CSI policy to explicit decoder probabilities."""
    reason = np.where(channel.erased, ERASURE, np.where(
        ~channel.synchronized, SYNC_FAIL,
        np.where(channel.decoder_uniform < success_probability, SUCCESS, PROTECTED_ERROR)))
    used = np.stack((np.ones_like(reason[..., 0], dtype=bool),
                     (reason[..., 0] != SUCCESS) & retry), axis=-1)
    success = used & (reason == SUCCESS)
    delivered = success.any(axis=-1)
    observable = used & channel.synchronized & ~channel.erased & channel.estimator_available
    quality = np.where(observable, channel.quality_db, -np.inf)
    best = quality.argmax(axis=-1)
    decoded_csi = success & observable
    selected = np.where(decoded_csi.any(axis=-1), decoded_csi.argmax(axis=-1), best)
    available = observable.any(axis=-1)
    selected = np.where(available, selected, -1).astype(np.int8)
    return LinkOutcome(reason, used, delivered, selected, available,
                       used.sum(axis=-1) * PHY.budget(payload_bytes).samples,
                       success_probability)


def synchronization_probability(snr_db: np.ndarray) -> np.ndarray:
    return expit((snr_db - PHY.sync_center_db) / PHY.sync_scale_db)
