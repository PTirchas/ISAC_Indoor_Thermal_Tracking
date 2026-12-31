"""Geometry-based 8x8 apparent-temperature rendering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Scene, positions_at


@dataclass(frozen=True)
class ThermalObservation:
    raw_c: np.ndarray
    valid_mask: np.ndarray
    background_c: float
    visible_occupants: int
    quality: np.ndarray


def _relative_angles(scene: Scene, point: np.ndarray) -> tuple[float, float, float]:
    delta = point - np.asarray(scene.thermal_position_m)
    distance = float(np.linalg.norm(delta))
    azimuth = np.degrees(np.arctan2(delta[1], delta[0]))
    relative_azimuth = (azimuth - scene.thermal_azimuth_deg + 180) % 360 - 180
    elevation = np.degrees(np.arctan2(delta[2], max(np.linalg.norm(delta[:2]), 1e-8)))
    return distance, float(relative_azimuth), float(elevation - scene.thermal_elevation_deg)


def _background(scene: Scene) -> np.ndarray:
    rows, columns = 8, 8
    rr, cc = np.mgrid[0:rows, 0:columns]
    coefficients = np.asarray(scene.background_coefficients)
    room_offset = {
        "A": -0.2,
        "B": 0.15,
        "C": 0.45,
        "D": 0.05,
        "E": -0.10,
    }[scene.room_id]
    ambient = 22.1 + room_offset + 0.22 * coefficients[0]
    field = (
        ambient
        + 0.035 * coefficients[1] * (cc - 3.5)
        + 0.030 * coefficients[2] * (rr - 3.5)
        + 0.10 * coefficients[3] * np.sin((cc + 1) * np.pi / 8)
        + 0.08 * coefficients[4] * np.cos((rr + 1) * np.pi / 8)
    )
    # Static warm/cool furniture footprints, shared across occupancy labels.
    for index, clutter in enumerate(scene.clutter[:3]):
        center_c = (clutter[0] / scene.width_m) * 7
        center_r = (clutter[1] / scene.length_m) * 7
        radius = 0.75 + 0.2 * (index % 2)
        mask = (rr - center_r) ** 2 + (cc - center_c) ** 2 <= radius**2
        field[mask] += float(0.18 * coefficients[5 + index % 3])
    return field


def render_thermal(
    scene: Scene,
    time_s: float,
    noise_rng: np.random.Generator,
    dropout_rng: np.random.Generator,
    occlusion_rng: np.random.Generator,
) -> ThermalObservation:
    """Project bounded-temperature body surfaces into angular sensor pixels."""

    rows, columns = 8, 8
    horizontal_fov, vertical_fov = scene.thermal_fov_deg
    pixel_az = np.linspace(-horizontal_fov / 2, horizontal_fov / 2, columns)
    pixel_el = np.linspace(vertical_fov / 2, -vertical_fov / 2, rows)
    az_grid, el_grid = np.meshgrid(pixel_az, pixel_el)
    image = _background(scene)
    background = float(np.median(image))

    candidates = []
    for person, position in zip(scene.people, positions_at(scene, time_s), strict=True):
        distance, azimuth, elevation = _relative_angles(scene, position)
        if abs(azimuth) <= horizontal_fov / 2 + 8 and abs(elevation) <= vertical_fov / 2 + 8:
            # Pixel footprint integration keeps a sub-pixel distant body from
            # disappearing between pixel centers while preserving its lower
            # apparent coverage/contrast.
            half_width = max(
                np.degrees(np.arctan2(0.48 / 2, max(distance, 0.2))),
                0.58 * horizontal_fov / columns,
            )
            half_height = max(
                np.degrees(np.arctan2(1.68 / 2, max(distance, 0.2))),
                0.58 * vertical_fov / rows,
            )
            candidates.append((distance, azimuth, elevation, half_width, half_height, person))

    occupied = np.zeros((rows, columns), dtype=bool)
    visible = 0
    # Nearest surfaces are rendered first and geometrically occlude farther ones.
    for distance, azimuth, elevation, half_width, half_height, person in sorted(candidates):
        ellipse = (
            ((az_grid - azimuth) / max(half_width, 1e-3)) ** 2
            + ((el_grid - elevation) / max(half_height, 1e-3)) ** 2
        )
        # Pixel-integrated silhouette approximation, not a count-scaled heat blob.
        coverage = np.clip(1.35 - ellipse, 0.0, 1.0)
        body_pixels = coverage > 0.08
        overlap = np.mean(occupied[body_pixels]) if np.any(body_pixels) else 1.0
        if overlap > 0.72 and occlusion_rng.random() < scene.occlusion_probability:
            continue
        uncovered = body_pixels & ~occupied
        if not np.any(uncovered):
            continue
        visible += 1
        apparent = background + person.emissivity * (
            person.body_temperature_c - background
        ) / (1.0 + 0.028 * distance**2)
        image[uncovered] = (
            image[uncovered] * (1.0 - coverage[uncovered])
            + apparent * coverage[uncovered]
        )
        occupied |= body_pixels

    pixel_dropout_probability = float(np.clip(0.012 + 0.01 * abs(scene.background_coefficients[6]), 0.0, 0.06))
    valid = dropout_rng.random((rows, columns)) >= pixel_dropout_probability
    noise_std = 0.22 + 0.035 * abs(scene.background_coefficients[7])
    image = image + noise_rng.normal(0.0, noise_std, image.shape)
    image[~valid] = background
    contrast = float(np.percentile(image[valid], 95) - np.median(image[valid]))
    quality = np.asarray(
        (
            np.mean(valid),
            contrast,
            np.max(image),
            np.median(image),
            background,
            1.0 - np.mean(valid),
        ),
        dtype=np.float32,
    )
    return ThermalObservation(
        image.astype(np.float32),
        valid,
        background,
        visible,
        quality,
    )
