"""Fit-only source transforms and byte-level thermal report encoding."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn
from sklearn.decomposition import PCA


def causal_frames(array: np.ndarray, depth: int, fill: float | bool = 0) -> np.ndarray:
    """Session × window × lag × pixel, newest first, with no wraparound."""
    shape = array.shape[:2] + (depth,) + array.shape[2:]
    output = np.full(shape, fill, dtype=array.dtype)
    output[:, :, 0] = array
    for lag in range(1, depth):
        output[:, lag:, lag] = array[:, :-lag]
    return output


@dataclass
class ByteRange:
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "ByteRange":
        low, high = np.percentile(x, [.2, 99.8], axis=0).astype(np.float32)
        return cls(low, np.maximum(high, low + 1e-4))

    def pack(self, x: np.ndarray) -> np.ndarray:
        return np.rint(255 * np.clip((x - self.low) / (self.high - self.low), 0, 1)).astype(np.uint8)

    def unpack(self, x: np.ndarray) -> np.ndarray:
        return self.low + (x.astype(np.float32) / 255) * (self.high - self.low)


@dataclass
class ThermalTransform:
    median: np.ndarray
    scale: np.ndarray
    pixel_bytes: ByteRange

    @classmethod
    def fit(cls, frames: np.ndarray, masks: np.ndarray) -> "ThermalTransform":
        raw = frames.reshape(-1, 64)
        valid = masks.reshape(-1, 64)
        fallback = float(np.median(raw[valid])) if valid.any() else 22.
        center = np.array([np.median(raw[valid[:, i], i]) if valid[:, i].any() else fallback
                           for i in range(64)], dtype=np.float32)
        filled = np.where(valid, raw, center)
        std = np.maximum(filled.std(axis=0), .25)
        return cls(center, std, ByteRange.fit(filled))

    def model_input(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        pixels = frames.reshape(frames.shape[:2] + (64,))
        valid = masks.reshape(masks.shape[:2] + (64,))
        values = (np.where(valid, pixels, self.median) - self.median) / self.scale
        return np.concatenate((values, valid.astype(np.float32)), axis=-1)

    def pack_full(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        size = frames.shape[:2] + (64,)
        valid = masks.reshape(size).astype(bool)
        q = self.pixel_bytes.pack(np.where(valid, frames.reshape(size), self.median))
        return np.concatenate((q, np.packbits(valid, axis=-1, bitorder="big")), axis=-1)

    def unpack_full(self, payload: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if payload.dtype != np.uint8 or payload.shape[-1] != 72:
            raise ValueError("FULL requires exactly 64 pixels and 8 mask bytes")
        shape = payload.shape[:2] + (8, 8)
        return (self.pixel_bytes.unpack(payload[..., :64]).reshape(shape),
                np.unpackbits(payload[..., 64:], axis=-1, bitorder="big").reshape(shape).astype(bool))


def transform_input(transform: ThermalTransform, frames: np.ndarray,
                    masks: np.ndarray, history: int) -> tuple[np.ndarray, np.ndarray]:
    flat = transform.model_input(frames, masks)
    if history > 1:
        flat = causal_frames(flat, history)
    else:
        flat = flat[:, :, None]
    return flat, flat[..., :64]


def dct_coefficients(x: np.ndarray) -> np.ndarray:
    depth = x.shape[2]
    image = x.reshape(x.shape[:2] + (depth, 8, 8))
    transformed = dctn(image, axes=(-3, -2, -1), norm="ortho")
    # DC, then ascending total order. Break ties deterministically by lag,
    # frequency along rows, and frequency along columns.
    order = sorted(np.ndindex(depth, 8, 8), key=lambda k: (sum(k), *k))[:8]
    return np.stack([transformed[(...,) + index] for index in order], axis=-1)


@dataclass
class SourceReport:
    kind: str
    history: int
    pca: PCA | None
    quantizer: ByteRange
    fit_ids: tuple[str, ...]

    @classmethod
    def fit(cls, kind: str, history: int, transform: ThermalTransform, frames: np.ndarray,
            masks: np.ndarray, fit_ids: tuple[str, ...]) -> "SourceReport":
        masked, values = transform_input(transform, frames, masks, history)
        pca = None
        if kind == "PCA":
            pca = PCA(n_components=8, svd_solver="randomized", random_state=91741)
            coeff = pca.fit_transform(masked.reshape(-1, 128 * history))
        elif kind == "DCT":
            coeff = dct_coefficients(values).reshape(-1, 8)
        else:
            raise ValueError("source kind must be PCA or DCT")
        return cls(kind, history, pca, ByteRange.fit(coeff), fit_ids)

    def pack(self, transform: ThermalTransform, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        masked, values = transform_input(transform, frames, masks, self.history)
        if self.pca is not None:
            coeff = self.pca.transform(masked.reshape(-1, 128 * self.history))
            coeff = coeff.reshape(frames.shape[:2] + (8,))
        else:
            coeff = dct_coefficients(values)
        return self.quantizer.pack(coeff)

    def decode_prefix(self, encoded: np.ndarray, size: int) -> np.ndarray:
        if encoded.dtype != np.uint8 or size not in (1, 8) or encoded.shape[-1] != size:
            raise ValueError("invalid coefficient payload")
        return (encoded.astype(np.float32) / 255)
