"""Causal thermal foreground inference using only local observations and the survey."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, label, maximum_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression

from jispin.scenes import PIXELS, body_fraction, view_axes, walkable, zone_at


@dataclass(frozen=True)
class Background:
    level: np.ndarray
    scale: np.ndarray
    use: np.ndarray

    @classmethod
    def estimate(cls, frames, valid, *, minimum=8):
        use = valid.sum(axis=0) >= minimum
        level = np.zeros((8, 8))
        scale = np.full((8, 8), .25)
        for y, x in zip(*np.where(use)):
            sample = frames[:, y, x][valid[:, y, x]]
            level[y, x] = np.median(sample)
            scale[y, x] = max(.25, 1.4826 * np.median(np.abs(sample - level[y, x])))
        return cls(level, scale, use)


@dataclass(frozen=True)
class Component:
    support: np.ndarray
    mass: np.ndarray
    features: np.ndarray


def components(residual, strength, foreground, preceding):
    groups, count = label(foreground, structure=np.ones((3, 3), dtype=bool))
    output = []
    for i in range(1, count + 1):
        support = groups == i
        yr, xr = np.where(support)
        heat = residual[support]
        height, width = np.ptp(yr) + 1, np.ptp(xr) + 1
        mass = np.where(support, residual, 0.)
        features = np.array([len(heat), height, width, len(heat) / (height * width), heat.max(), heat.mean(),
                             heat.std(), np.log1p(heat.sum()), strength[support].max(),
                             preceding[support].mean()])
        output.append(Component(support, mass, features))
    return output


def foreground_sequence(frames, masks, background, adaptive):
    """Return component observations before adapting the background for the next window."""
    level = background.level.copy()
    preceding = np.zeros((8, 8), dtype=bool)
    result = []
    for frame, mask in zip(frames, masks, strict=True):
        valid = mask & background.use
        difference = frame - level
        quiet = valid & (np.abs(difference) < 2 * background.scale)
        common = np.clip(np.median(difference[quiet]), -.65, .65) if adaptive and quiet.sum() >= 16 else 0.
        residual = difference - common
        standardized = residual / background.scale
        foreground = valid & (standardized >= 2.5) & (residual >= .65)
        output = components(residual, standardized, foreground, preceding)
        result.append((output, int(valid.sum())))
        if adaptive:
            # Include prior support for one missing/noisy window. Persistent heat protects
            # its own neighbourhood regardless of its movement or classifier output.
            guarded = maximum_filter(foreground | preceding, size=3, mode="constant")
            permitted = valid & ~guarded
            level[permitted] += .12 * np.clip(difference[permitted], -.75, .75)
        preceding = foreground
    return result


@lru_cache(maxsize=256)
def pixel_zone_mass(room):
    """Marginalize the ray over body-centroid heights and subpixel support."""
    origin = np.asarray(room.camera)
    tangent = np.tan(np.deg2rad(room.fov_deg) / 2)
    samples = np.array([(x, y) for x in (-.33, 0, .33) for y in (-.33, 0, .33)])
    image = (PIXELS[..., None, :] + samples - 3.5) * tangent / 4
    rays = np.concatenate((image, np.ones(image.shape[:-1] + (1,))), axis=-1) @ view_axes(room)
    table = np.zeros((8, 8, 4))
    for height in (.9, 1.1, 1.3, 1.5):
        distance = np.divide(height - origin[2], rays[..., 2], out=np.zeros_like(rays[..., 2]), where=rays[..., 2] != 0)
        xy = origin[:2] + distance[..., None] * rays[..., :2]
        legal = (distance > 0) & walkable(room, xy, margin=0.)
        zones = np.zeros(legal.shape, dtype=np.int8)
        zones[legal] = zone_at(xy[legal], room.dimensions)
        table += (zones[..., None] == np.arange(1, 5)).sum(axis=-2)
    return table / 36


def zone_evidence(parts, scores, room):
    table = pixel_zone_mass(room)
    spatial = np.zeros(4)
    for part, score in zip(parts, scores, strict=True):
        blurred = gaussian_filter(part.mass, .5, mode="constant")
        likelihood = np.einsum("yx,yxz->z", blurred / blurred.sum(), table)
        spatial += score * likelihood
    return spatial


def unit_spatial(spatial):
    mass = spatial.sum()
    return spatial / mass if mass > 0 else np.full(4, .25)


def forest(seed, trees=64):
    return ExtraTreesClassifier(n_estimators=trees, min_samples_leaf=6, max_features=.8, random_state=seed, n_jobs=1)


def prepare(view, backgrounds, *, adaptive=True):
    return [foreground_sequence(frames, masks, bg, adaptive)
            for frames, masks, bg in zip(view.frames, view.masks, backgrounds, strict=True)]


def training_components(records, view):
    features, targets = [], []
    for windows, session in zip(records, view.sessions, strict=True):
        for (parts, _), xyz in zip(windows, session.xyz, strict=True):
            body, _ = body_fraction(session.room, xyz)
            for part in parts:
                features.append(part.features)
                targets.append(float(body[part.support].max()) >= .08)
    return features, targets


def window_features(parts, scores, valid):
    if not parts:
        return np.array([valid, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    strongest = parts[int(np.argmax(scores))].features
    return np.array([valid, len(parts), max(scores), np.sum(scores), *strongest[[0, 4, 7, 9]]])


def score_windows(detector, records):
    flat = [part.features for windows in records for parts, _ in windows for part in parts]
    probabilities = iter(detector.predict_proba(flat)[:, 1] if flat else [])
    return [[np.fromiter((next(probabilities) for _ in parts), float, count=len(parts))
             for parts, _ in windows] for windows in records]


def detection_features(records, scores):
    return np.stack([[window_features(parts, prob, valid) for (parts, valid), prob in zip(windows, q, strict=True)]
                     for windows, q in zip(records, scores, strict=True)])


@dataclass
class ForegroundModel:
    candidate: ExtraTreesClassifier
    occupancy: ExtraTreesClassifier
    calibration: IsotonicRegression | None = None

    @classmethod
    def fit(cls, batches):
        x, y = [], []
        for records, view in batches:
            f, z = training_components(records, view)
            x.extend(f)
            y.extend(z)
        detector = forest(713).fit(x, y)
        features = [detection_features(records, score_windows(detector, records)).reshape(-1, 8) for records, _ in batches]
        targets = np.concatenate([(view.y > 0).ravel() for _, view in batches])
        return cls(detector, forest(709).fit(np.concatenate(features), targets))

    def probability(self, features):
        raw = self.occupancy.predict_proba(features.reshape(-1, 8))[:, 1]
        return raw if self.calibration is None else self.calibration.predict(raw)

    def calibrate(self, batches):
        values, truth = [], []
        for records, view in batches:
            values.append(self.probability(detection_features(records, score_windows(self.candidate, records))))
            truth.append((view.y > 0).ravel())
        self.calibration = IsotonicRegression(out_of_bounds="clip").fit(np.concatenate(values), np.concatenate(truth))

    def posterior(self, view, records):
        scores = score_windows(self.candidate, records)
        features = detection_features(records, scores)
        present = self.probability(features).reshape(features.shape[:2])
        result = np.empty(present.shape + (5,))
        for t, (windows, q, session) in enumerate(zip(records, scores, view.sessions, strict=True)):
            for w, ((parts, valid), weight) in enumerate(zip(windows, q, strict=True)):
                if valid < 16:
                    result[t, w] = 0.
                    continue
                zone = unit_spatial(zone_evidence(parts, weight, session.room))
                result[t, w] = np.r_[1 - present[t, w], present[t, w] * zone]
        return result


def residual_centroid(view, records):
    """Background-subtraction control with a single residual mass and plane."""
    pred = np.zeros(view.y.shape, dtype=np.int8)
    for i, (windows, session) in enumerate(zip(records, view.sessions, strict=True)):
        tangent = np.tan(np.deg2rad(session.room.fov_deg) / 2)
        origin = np.asarray(session.room.camera)
        for j, (parts, supported) in enumerate(windows):
            if supported < 16:
                pred[i, j] = -1
            elif parts:
                weights = sum(part.mass for part in parts)
                centroid = np.sum(weights[..., None] * PIXELS, axis=(0, 1)) / weights.sum()
                ray = np.r_[(centroid - 3.5) * tangent / 4, 1.] @ view_axes(session.room)
                xy = origin[:2] + (1.1 - origin[2]) / ray[2] * ray[:2]
                pred[i, j] = zone_at(xy, session.room.dimensions) if np.all((xy >= 0) & (xy <= session.room.dimensions[:2])) else -1
    return pred


def encode_posterior(posterior):
    """Five exact application bytes; zero sum is the unavailable sentinel."""
    raw = posterior * 255
    counts = np.floor(raw).astype(np.uint8)
    order = np.argsort(-(raw - counts), axis=-1, kind="stable")
    remainder = np.where(posterior.sum(axis=-1) > 0, 255 - counts.sum(axis=-1).astype(int), 0)
    for i in range(4):
        np.put_along_axis(counts, order[..., i:i + 1],
                          np.take_along_axis(counts, order[..., i:i + 1], axis=-1) + (remainder > i)[..., None], axis=-1)
    if not np.all(np.isin(counts.sum(axis=-1), (0, 255))):
        raise ValueError("posterior volume does not sum to 255")
    return counts


def smooth_posterior(posterior):
    """A short causal filter; missing reports reset state and remain unresolved."""
    output = np.empty_like(posterior)
    previous = np.zeros_like(posterior[:, 0])
    for w in range(posterior.shape[1]):
        current = posterior[:, w]
        available = current.sum(axis=-1, keepdims=True) > 0
        history = previous.sum(axis=-1, keepdims=True) > 0
        previous = np.where(available & history, .8 * current + .2 * previous, current)
        output[:, w] = previous
    return output


def decide_posterior(probabilities):
    present = 1 - probabilities[..., 0]
    zones = probabilities[..., 1:]
    spatial = zones.max(axis=-1) > zones.min(axis=-1) + (1.0001 / 255)
    occupied = np.where(spatial, np.argmax(zones, axis=-1) + 1, -1)
    return np.where(probabilities.sum(axis=-1) == 0, -1, np.where(present >= .5, occupied, 0)).astype(np.int8)
