"""Public Faulkner trace loading, surveyed coordinates and explicit preprocessing scopes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SENSOR_XY = np.array([0., 2.5])
HEIGHT = 2.5
HALF_FOV_DEG = 30.
REFERENCE_HEIGHT = 1.10
FLOOR_HALF_WIDTH = HEIGHT * np.tan(np.deg2rad(HALF_FOV_DEG))


@dataclass(frozen=True)
class Recording:
    name: str
    path: Path
    frames: np.ndarray
    thermistor: np.ndarray
    xy: np.ndarray
    time: np.ndarray
    index: np.ndarray

    @classmethod
    def load(cls, name, path):
        data = pd.read_csv(path)
        frames = data[[f"p{i}" for i in range(64)]].to_numpy(dtype=float).reshape(-1, 8, 8)
        thermistor = data.thermistor.to_numpy(dtype=float)
        xy = data[["x", "y"]].to_numpy(dtype=float)
        time = (pd.to_datetime(data.time) - pd.to_datetime(data.time.iloc[0])).dt.total_seconds().to_numpy()
        index = data["index"].to_numpy(dtype=int)
        if not (np.isfinite(frames).all() and np.isfinite(xy).all() and np.isfinite(time).all() and (np.diff(index) > 0).all()):
            raise ValueError(f"Unreadable observations in {path}")
        return cls(name, path, frames, thermistor, xy, time, index)

    @property
    def in_fov(self):
        return np.all(np.abs(self.xy - SENSOR_XY) < FLOOR_HALF_WIDTH, axis=-1)


def recordings(root):
    data = root / "data"
    return {name: Recording.load(name, data / directory / file)
            for name, directory, file in [("day1", "day1", "subject1.csv"),
                                           *((f"day2-S{i}", "day2", f"subject{i}.csv") for i in range(1, 5)),
                                           ("coat", "day1", "subject1_coat.csv")]}


def axis_zone(xy):
    return 1 + (xy[..., 0] >= SENSOR_XY[0]).astype(np.int8) + 2 * (xy[..., 1] >= SENSOR_XY[1]).astype(np.int8)


def blocked_split(recording):
    inside = np.flatnonzero(recording.in_fov)
    t, v = int(.8 * len(inside)), int(.9 * len(inside))
    return dict(train=inside[:t], validation=inside[t:v], test=inside[v:])


def local_coords(xy, center=SENSOR_XY, height=HEIGHT, basis=None):
    """Tangent-plane coordinates for a downward-looking sensor and a fixed height convention."""
    shifted = np.asarray(xy) - center
    return (shifted if basis is None else shifted @ basis) / (height - REFERENCE_HEIGHT)


def survey_to_world(local, center=SENSOR_XY, height=HEIGHT, basis=None):
    lateral = np.asarray(local) * (height - REFERENCE_HEIGHT)
    return lateral + center if basis is None else lateral @ basis.T + center


def windows(n, offsets):
    return np.clip(np.arange(n)[:, None] + np.asarray(offsets), 0, n - 1)


def median_filter(frames, *, paper):
    offsets = (-2, -1, 0, 1) if paper else (-3, -2, -1, 0)
    return np.median(frames[windows(len(frames), offsets)], axis=1)


def residual_svd(frames):
    matrix = frames.reshape(-1, 64)
    _, _, pixel_axes = np.linalg.svd(matrix, full_matrices=False)
    background = (matrix @ pixel_axes[0])[:, None] * pixel_axes[0]
    return (matrix - background).reshape(frames.shape)


def paper_preprocess(frames, *, mode="svd"):
    """Whole-recording historical diagnostic. Its basis/scale include unlabeled future rows."""
    smoothed = median_filter(frames, paper=True)
    if mode == "median":
        return smoothed.astype(np.float32)
    foreground = residual_svd(smoothed)
    return ((foreground - foreground.min()) / max(foreground.max() - foreground.min(), 1e-8)).astype(np.float32)


@dataclass(frozen=True)
class CausalPreprocess:
    offset: np.ndarray
    scale: float

    @staticmethod
    def common_relative(frames):
        denoised = median_filter(frames, paper=False)
        return denoised - np.median(denoised, axis=(1, 2), keepdims=True)

    @classmethod
    def fit(cls, frames):
        relative = cls.common_relative(frames)
        offset = np.median(relative, axis=0)
        scale = max(float(np.quantile(np.abs(relative - offset), .95)), .25)
        return cls(offset, scale)

    def apply(self, frames):
        return ((self.common_relative(frames) - self.offset) / self.scale).astype(np.float32)


def temporal_indices(recording, width):
    """Use acquisition order; restart history after index discontinuities/time gaps."""
    elapsed = np.diff(recording.time)
    restart = np.r_[True, (np.diff(recording.index) != 1) | (elapsed > .5) | (elapsed < 0)]
    bounds = np.maximum.accumulate(np.where(restart, np.arange(len(restart)), 0))
    history = np.arange(len(restart))[:, None] + np.arange(1 - width, 1)
    return np.maximum(history, bounds[:, None])


def audit(recording):
    steps = np.diff(recording.time)
    return {"recording": recording.name, "rows":len(recording.xy), "floor_fov_rows":int(recording.in_fov.sum()),
            "all_coordinates_finite": bool(np.isfinite(recording.xy).all()),
            "index_gaps":int((np.diff(recording.index) != 1).sum()), "duplicate_timestamps":int((steps == 0).sum()),
            "negative_timestamp_steps":int((steps < 0).sum()), "over_half_second_gaps":int((steps > .5).sum()),
            "positive_timestamp_median_s":float(np.median(steps[steps > 0])),
            "positive_timestamp_p95_s":float(np.quantile(steps[steps > 0], .95)),
            "thermistor_median_c":float(np.median(recording.thermistor))}
