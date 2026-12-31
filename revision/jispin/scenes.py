"""Revised geometry and thermal observations.

The room coordinate system is surveyed, with fixed x/y directions and thermal
pixels aligned to those directions up to mount jitter. Truth is returned in a
separate manifest. The model pipeline receives only observation arrays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json

import numpy as np
from scipy.ndimage import gaussian_filter

from semantic_iot.geometry import Person, Scene, generate_scene
from semantic_iot.presence_thermal import (
    PRESENCE_CONDITIONS, SESSION_TYPES, PresenceSessionSeeds, _apply_persistent_nuisance,
    persistent_nuisance_descriptor, session_presence_labels,
)
from semantic_iot.seeds import rng_for, seed_for
from semantic_iot.thermal import _background

from .stress import Stress


ROOT = Path(__file__).resolve().parents[1]
PIXELS = np.stack(np.meshgrid(np.arange(8), np.arange(8)), axis=-1)
SUBPIXELS = np.array([(x, y) for x in (-1 / 3, 0, 1 / 3) for y in (-1 / 3, 0, 1 / 3)])
_impulse = np.zeros((8, 8))
_impulse[0, 0] = 1
SMOOTH_NOISE_SD = np.linalg.norm(gaussian_filter(_impulse, 1.05, mode="wrap"))


def load_config(name: str) -> dict:
    return json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Room:
    id: str
    family: str
    role: str
    index: int
    seed: int
    dimensions: tuple[float, float, float]
    camera: tuple[float, float, float]
    tx: tuple[float, float, float]
    rx: tuple[float, float, float]
    yaw_deg: float
    tilt_x_deg: float
    tilt_y_deg: float
    fov_deg: tuple[float, float]
    exclusion: tuple[float, ...] | None
    partition: tuple[float, ...] | None
    clutter: int

    def base_scene(self) -> Scene:
        settings = {
            # Legacy background uses one of five hard-coded offsets. A common
            # reference avoids injecting family-specific temperature constants.
            "id": "E", "dimensions_m": self.dimensions, "tx_position_m": self.tx,
            "rx_position_m": self.rx, "thermal_position_m": self.camera,
            "thermal_azimuth_deg": self.yaw_deg, "thermal_elevation_deg": -90.0,
            "thermal_fov_deg": self.fov_deg, "layout": "surveyed-ceiling",
            "clutter_count": self.clutter, "occlusion_probability": 0.0,
            "excluded_rectangle_m": self.exclusion,
        }
        return generate_scene(settings, 0, 0, self.seed)


@dataclass(frozen=True)
class Session:
    id: str
    room: Room
    index: int
    seed: int
    sequence: str
    condition: str
    anchor_zone: int
    transition: int | None
    timestamps: np.ndarray
    labels: np.ndarray
    xyz: np.ndarray
    person: Person | None
    base_scene: Scene
    nuisance: object

    def metadata(self) -> dict:
        return {
            "session": self.id, "room": self.room.id, "family": self.room.family,
            "role": self.room.role, "session_index": self.index, "seed": self.seed,
            "sequence": self.sequence, "condition": self.condition, "anchor_zone": self.anchor_zone,
            "transition_window": self.transition,
        }


def make_room(family: str, role: str, index: int, master: int,
              template: dict, sensor: dict) -> Room:
    seed = seed_for(master, "jispin-room", role, family, index)
    rng = np.random.default_rng(seed)
    dimensions = np.array(template["dimensions"], dtype=float)
    common = rng.uniform(*sensor["common_scale_range"])
    dimensions[:2] *= common * rng.uniform(*sensor["axis_scale_range"], size=2)
    dimensions[2] *= rng.uniform(*sensor["axis_scale_range"])
    width, length, height = dimensions
    xy = dimensions[:2]

    def antenna(key: str) -> tuple[float, float, float]:
        u, v, h = template[key]
        jitter = rng.normal(0, .035, 3)
        return tuple(np.clip([u * width, v * length, h] + jitter, .05, dimensions - .05))

    def scaled(key: str) -> tuple[float, ...] | None:
        return tuple(np.array(template[key]) * np.tile(xy, 2)) if key in template else None

    center = (np.array(template["camera"])
              + rng.normal(0, sensor["mount_jitter_fraction_sd"], 2)) * xy
    camera_z = float(np.clip(height - .07 + rng.normal(0, sensor["height_jitter_m_sd"]),
                             height - .16, height - .02))
    yaw, tilt_x, tilt_y = rng.uniform(-sensor["pointing_jitter_degrees"],
                                     sensor["pointing_jitter_degrees"], 3)
    fov = np.array(sensor["fov_degrees"]) + rng.uniform(-sensor["fov_jitter_degrees"],
                                                       sensor["fov_jitter_degrees"], 2)
    return Room(f"{role}-{family}-{index:02d}", family, role, index, seed, tuple(dimensions),
                (*center, camera_z), antenna("tx"), antenna("rx"), float(yaw),
                float(tilt_x), float(tilt_y), tuple(fov), scaled("exclusion"),
                scaled("partition"), int(max(2, template["clutter"] + rng.integers(-2, 3))))


def zone_at(xy: np.ndarray, dimensions: tuple[float, ...]) -> np.ndarray:
    floor = np.array(dimensions[:2])
    position = np.asarray(xy, dtype=float)
    if position.shape[-1] != 2 or not np.isfinite(position).all():
        raise ValueError("zone requires finite physical floor coordinates")
    if np.any((position < 0) | (position > floor)):
        raise ValueError("coordinate outside room bounds")
    return 1 + (position[..., 0] >= floor[0] / 2) + 2 * (position[..., 1] >= floor[1] / 2)


def walkable(room: Room, xy: np.ndarray, margin: float = .35) -> np.ndarray:
    within = ((xy >= margin) & (xy <= np.array(room.dimensions[:2]) - margin)).all(axis=-1)
    if room.exclusion is not None:
        lower = np.array(room.exclusion[:2]) - .12
        upper = np.array(room.exclusion[2:]) + .12
        within &= ~((xy >= lower) & (xy <= upper)).all(axis=-1)
    return within


def crosses_partition(start: np.ndarray, end: np.ndarray,
                      segment: tuple[float, ...] | None) -> np.ndarray:
    """Test crossings of an axis-aligned partition at its real span."""
    if segment is None:
        return np.zeros(np.broadcast_shapes(start.shape[:-1], end.shape[:-1]), dtype=bool)
    axis = 0 if segment[0] == segment[2] else 1
    other = 1 - axis
    displacement = end[..., axis] - start[..., axis]
    safe = np.where(displacement == 0, 1., displacement)
    fraction = (segment[axis] - start[..., axis]) / safe
    at_crossing = start[..., other] + fraction * (end[..., other] - start[..., other])
    return ((displacement != 0) & (fraction >= 0) & (fraction <= 1)
            & (at_crossing >= min(segment[other], segment[other + 2]))
            & (at_crossing <= max(segment[other], segment[other + 2])))


def trajectory(room: Room, anchor: int, timestamps: np.ndarray, rng: np.random.Generator) -> tuple:
    width, length = room.dimensions[:2]
    zone_offset = np.array(((anchor - 1) % 2, (anchor - 1) // 2)) / 2
    endpoints = np.asarray((room.tx[:2], room.rx[:2]))
    # Check sub-window positions as well, so short passages through exclusions
    # do not slip through the sampled reporting grid.
    check_times = np.linspace(timestamps[0], timestamps[-1], 4 * (len(timestamps) - 1) + 1)
    for _ in range(10_000):
        start = (zone_offset + rng.uniform(.03, .47, 2)) * [width, length]
        speed = float(rng.uniform(0, .2))
        heading = float(rng.uniform(-np.pi, np.pi))
        velocity = speed * np.array([np.cos(heading), np.sin(heading)])
        points = start + check_times[:, None] * velocity
        if (walkable(room, points).all()
                and not crosses_partition(points[0], points[-1], room.partition)
                and np.linalg.norm(points[:, None] - endpoints, axis=-1).min() >= .5):
            xy = start + timestamps[:, None] * velocity
            if np.all(zone_at(xy, room.dimensions) == anchor):
                return xy, velocity
    raise RuntimeError(f"unable to sample a legal trajectory in {room.id}, zone {anchor}")


def room_sessions(room: Room, cfg: dict, *, replicate: int = 0) -> tuple[Session, ...]:
    if cfg["sessions_per_room"] != 32 or cfg["windows_per_session"] != 16:
        raise ValueError("the balanced session schedule requires 32 sessions and 16 windows")
    timestamps = np.arange(16) * cfg["interval_s"]
    templates = []
    base = room.base_scene()
    rng = rng_for(room.seed, "factorial-assignment")
    condition_order = rng.permutation(len(PRESENCE_CONDITIONS))
    zone_order = rng.permutation(4) + 1
    for index in range(32):
        sequence_index, condition_index = divmod(index, 8)
        sequence = SESSION_TYPES[sequence_index]
        condition = PRESENCE_CONDITIONS[condition_order[condition_index]]
        seed = (seed_for(room.seed, "session", index) if replicate == 0 else
                seed_for(room.seed, "development-session-replicate", replicate, index))
        seeds = PresenceSessionSeeds(seed, room.seed, seed_for(seed, "scene"),
                                     seed_for(seed, "nuisance"), seed_for(seed, "schedule"),
                                     room.id, index)
        presence, transition = session_presence_labels(
            sequence, 8 if sequence_index >= 2 else None)
        anchor = 0 if sequence_index == 0 else int(zone_order[(condition_index + sequence_index) % 4])
        xyz = np.full((len(timestamps), 3), np.nan)
        labels = np.zeros_like(presence)
        person = None
        if anchor:
            track, velocity = trajectory(room, anchor, timestamps, rng_for(seed, "track"))
            person_rng = rng_for(seed, "person")
            z = float(np.clip(person_rng.normal(.95, .04), .80, 1.1))
            person = Person(
                (*track[0], z), (*velocity, 0.),
                float(np.clip(person_rng.normal(33.1, .45), 31.8, 34.3)),
                float(np.clip(person_rng.normal(.97, .012), .93, .99)),
                float(np.clip(person_rng.normal(1, .18), .45, 1.55)),
            )
            present = presence.astype(bool)
            xyz[present] = np.column_stack((track[present], np.full(present.sum(), z)))
            labels[present] = zone_at(track[present], room.dimensions)
        coefficients = tuple(rng_for(seed, "temperature-background").normal(size=8))
        templates.append(Session(
            f"{room.id}-s{index:02d}" + (f"-r{replicate}" if replicate else ""),
            room, index, seed, sequence, condition, anchor, transition,
            timestamps, labels, xyz, person, replace(base, background_coefficients=coefficients),
            persistent_nuisance_descriptor(condition, seeds),
        ))
    return tuple(templates)


def view_axes(room: Room) -> np.ndarray:
    yaw, x, y = np.deg2rad([room.yaw_deg, room.tilt_x_deg, room.tilt_y_deg])
    yaw_rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                             [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    tilt_x = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    tilt_y = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    # Row basis: column, row, optical axis. Nadir has its viewing axis down.
    return np.diag([1, 1, -1]) @ (yaw_rotation @ tilt_y @ tilt_x).T


def project(room: Room, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    camera_xyz = (xyz - np.asarray(room.camera)) @ view_axes(room).T
    tangents = np.tan(np.deg2rad(room.fov_deg) / 2)
    depth = camera_xyz[..., 2]
    coordinates = camera_xyz[..., :2] / (np.maximum(depth[..., None], .01) * tangents)
    return 4 * coordinates + 3.5, depth


def field_of_view(room: Room, z: float = .95) -> np.ndarray:
    """Intersections of the camera corner rays with the target-height plane."""
    tangents = np.tan(np.deg2rad(room.fov_deg) / 2)
    layout = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    rays = np.column_stack((layout * tangents, np.ones(5))) @ view_axes(room)
    scale = (z - room.camera[2]) / rays[:, 2]
    return np.asarray(room.camera[:2]) + scale[:, None] * rays[:, :2]


def body_fraction(room: Room, xyz: np.ndarray) -> tuple[np.ndarray, str]:
    """Supersampled projected torso and head; partitions are 2.1 m high."""
    if not np.isfinite(xyz).all():
        return np.zeros((8, 8)), "absent"
    points = xyz + [[0, 0, .16], [0, 0, .62]]
    center, depth = project(room, points)
    # A partial silhouette can remain observable when the body-axis center is
    # beyond the image. A partition blocks only samples intersecting its span.
    camera = np.array(room.camera)
    blocked = np.zeros(2, dtype=bool)
    if room.partition:
        seg = room.partition
        axis = 0 if seg[0] == seg[2] else 1
        displacement = points[:, axis] - camera[axis]
        ratio = (seg[axis] - camera[axis]) / np.where(displacement == 0, 1., displacement)
        height = camera[2] + ratio * (points[:, 2] - camera[2])
        blocked = crosses_partition(camera[:2], points[:, :2], seg) & (height <= 2.1)
    scale = 4 / np.tan(np.deg2rad(room.fov_deg) / 2)
    radii = np.array([[.25, .20], [.12, .12]]) * scale / np.maximum(depth[:, None], .05)
    delta = (PIXELS[None, :, :, None] + SUBPIXELS[None, None, None] - center[:, None, None, None])
    distance = np.sum((delta / np.maximum(radii[:, None, None, None], .05)) ** 2, axis=-1)
    # Smooth pixel-integrated point-spread approximation avoids vanishing
    # sub-pixel bodies. FOV status is evaluated from the sampled body support.
    footprint = np.where(distance <= 12, np.exp(-.5 * distance), 0.)
    footprint[blocked | (depth <= 0)] = 0
    fraction = np.max(footprint.mean(axis=-1), axis=0)
    if not np.any(fraction > .002):
        return fraction, "occluded" if blocked.any() else "outside"
    full = ((center - radii >= -.5) & (center + radii <= 7.5)).all()
    return fraction, "visible" if full and not blocked.any() else "partial"


@dataclass(frozen=True)
class Thermal:
    frames: np.ndarray
    valid: np.ndarray
    visibility: np.ndarray
    nominal_noise_sd_c: float
    realized_noise_rms_c: float


def observe_thermal(session: Session, stress: Stress, *, footprint=body_fraction) -> Thermal:
    background = _background(session.base_scene)
    ambient = float(np.median(background))
    shape = (len(session.timestamps), 8, 8)
    standard = rng_for(session.seed, "thermal-noise").standard_normal(shape)
    if stress.thermal_structure == "rows":
        from .phy import autoregressive
        bias = autoregressive(rng_for(session.seed, "thermal-row").normal(size=shape[:2]), .7)
        standard = np.sqrt(.4) * standard + np.sqrt(.6) * bias[..., None]
    elif stress.thermal_structure == "smooth":
        standard = gaussian_filter(standard, (0, 1.05, 1.05), mode="wrap") / SMOOTH_NOISE_SD
    coefficients = session.base_scene.background_coefficients
    sigma = .22 + .035 * abs(coefficients[7])
    noise = stress.thermal_noise * sigma * standard
    dropout = min(.012 + .01 * abs(coefficients[6]), .06)
    masks = rng_for(session.seed, "thermal-dropout").random(shape) >= dropout
    frames = np.broadcast_to(background, shape).copy() + noise
    visibility = []
    for w, xyz in enumerate(session.xyz):
        fraction, status = footprint(session.room, xyz)
        visibility.append(status)
        if session.labels[w] != 0:
            assert session.person is not None
            distance = np.linalg.norm(xyz - session.room.camera)
            rise = session.person.emissivity * (session.person.body_temperature_c - ambient)
            frames[w] += fraction * rise / (1 + .028 * distance ** 2)
        frames[w, ~masks[w]] = ambient
        frames[w], masks[w] = _apply_persistent_nuisance(frames[w], masks[w], session.nuisance, w)
    if stress.thermal_structure == "hot-pulse":
        rng = rng_for(session.seed, "thermal-hot-pulse")
        center = rng.uniform(.5, 6.5, 2)
        hot = rng.uniform(2.5, 4.5) * np.exp(-.5 * ((PIXELS - center) ** 2).sum(axis=-1) / .65 ** 2)
        start = int(rng.integers(1, 11))
        frames[start:start + 5] += hot * masks[start:start + 5]
    return Thermal(frames.astype(np.float32), masks, np.array(visibility),
                   sigma, float(np.sqrt(np.mean(noise ** 2))))


def make_cohort(role: str, cfg: dict, *, master: int | None = None,
                rooms_per_family: int | None = None) -> tuple[Room, ...]:
    families = load_config("families")
    if role == "fit":
        templates, seed, count, offset = families["fit"], cfg["fit_seed"], cfg["fit_rooms_per_family"], 0
    elif role in {"calibrate", "select", "gate"}:
        templates, seed, count = families["selection"], cfg["development_seed"], cfg["rooms_per_c_role"]
        offset = ("calibrate", "select", "gate").index(role) * count
    elif role == "robustness":
        templates = families["development_robustness"]
        seed, count, offset = cfg["robustness_seed"], cfg["rooms_per_robustness_family"], 0
    elif role == "confirmatory" and master is not None and rooms_per_family is not None:
        templates, seed, count, offset = families[role], master, rooms_per_family, 0
    else:
        raise ValueError("unknown or unapproved cohort role")
    return tuple(make_room(family, role, index, seed, template, cfg["sensor"])
                 for family, template in templates.items() for index in range(offset, offset + count))
