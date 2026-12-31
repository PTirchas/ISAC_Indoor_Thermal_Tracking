"""Room, clutter, occupant, and motion generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np

from .seeds import rng_for, seed_for


@dataclass(frozen=True)
class Person:
    position_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float]
    body_temperature_c: float
    emissivity: float
    rcs_m2: float


@dataclass(frozen=True)
class Scene:
    room_id: str
    scene_id: str
    scene_index: int
    occupancy: int
    width_m: float
    length_m: float
    height_m: float
    tx_position_m: tuple[float, float, float]
    rx_position_m: tuple[float, float, float]
    thermal_position_m: tuple[float, float, float]
    thermal_azimuth_deg: float
    thermal_elevation_deg: float
    thermal_fov_deg: tuple[float, float]
    layout: str
    occlusion_probability: float
    clutter: tuple[tuple[float, float, float, float], ...]
    background_coefficients: tuple[float, ...]
    people: tuple[Person, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _inside_floor(room: dict, x: float, y: float, margin: float = 0.35) -> bool:
    width, length, _ = room["dimensions_m"]
    if not (margin <= x <= width - margin and margin <= y <= length - margin):
        return False
    excluded = room.get("excluded_rectangle_m")
    if excluded:
        x0, y0, x1, y1 = excluded
        if x0 <= x <= x1 and y0 <= y <= y1:
            return False
    return True


def _candidate_position(room: dict, rng: np.random.Generator) -> tuple[float, float]:
    width, length, _ = room["dimensions_m"]
    layout = room["layout"]
    if layout == "central_table":
        angle = rng.uniform(0, 2 * np.pi)
        radius_x = rng.uniform(1.05, 1.75)
        radius_y = rng.uniform(1.25, 2.15)
        return width / 2 + radius_x * np.cos(angle), length / 2 + radius_y * np.sin(angle)
    if layout == "workstation_rows":
        row_y = rng.choice(np.linspace(1.5, length - 1.5, 4))
        return float(rng.uniform(1.0, width - 0.7)), float(row_y + rng.normal(0, 0.25))
    if layout == "office_cluster":
        centers = np.asarray(((1.25, 1.6), (2.8, 3.4), (1.2, 3.8)))
        center = centers[int(rng.integers(0, len(centers)))]
        point = center + rng.normal(0, (0.55, 0.65), 2)
        return float(point[0]), float(point[1])
    # Confirmatory irregular room: broad placement on both sides of partition.
    return float(rng.uniform(0.5, width - 0.5)), float(rng.uniform(0.6, length - 0.55))


def _static_clutter(
    room: dict, master_seed: int, scene_index: int
) -> tuple[tuple[float, float, float, float], ...]:
    rng = rng_for(master_seed, room["id"], scene_index, "room_geometry")
    width, length, height = room["dimensions_m"]
    clutter = []
    while len(clutter) < int(room["clutter_count"]):
        x = float(rng.uniform(0.35, width - 0.35))
        y = float(rng.uniform(0.35, length - 0.35))
        if not _inside_floor(room, x, y, margin=0.2):
            continue
        clutter.append(
            (
                x,
                y,
                float(rng.uniform(0.45, height - 0.35)),
                float(rng.uniform(0.08, 0.35)),
            )
        )
    return tuple(clutter)


def generate_scene(
    room: dict,
    occupancy: int,
    scene_index: int,
    master_seed: int,
) -> Scene:
    """Generate a physical scene; static background excludes occupancy."""

    if occupancy not in range(6):
        raise ValueError("occupancy must be in 0..5")
    rng = rng_for(master_seed, room["id"], occupancy, scene_index, "occupant_geometry")
    motion_rng = rng_for(master_seed, room["id"], occupancy, scene_index, "motion")
    positions: list[tuple[float, float]] = []
    tx = np.asarray(room["tx_position_m"][:2], dtype=float)
    rx = np.asarray(room["rx_position_m"][:2], dtype=float)
    for _ in range(occupancy):
        for _attempt in range(10_000):
            x, y = _candidate_position(room, rng)
            if not _inside_floor(room, x, y):
                continue
            point = np.asarray((x, y))
            if np.linalg.norm(point - tx) <= 0.6 or np.linalg.norm(point - rx) <= 0.6:
                continue
            if any(np.linalg.norm(point - np.asarray(previous)) <= 0.55 for previous in positions):
                continue
            positions.append((x, y))
            break
        else:
            raise RuntimeError("could not place non-colliding occupants")

    people = []
    for x, y in positions:
        speed = float(motion_rng.uniform(0.0, 0.20))
        heading = float(motion_rng.uniform(0, 2 * np.pi))
        people.append(
            Person(
                (x, y, float(rng.normal(0.95, 0.04))),
                (speed * np.cos(heading), speed * np.sin(heading), 0.0),
                float(np.clip(rng.normal(33.1, 0.45), 31.8, 34.3)),
                float(np.clip(rng.normal(0.97, 0.012), 0.93, 0.99)),
                float(np.clip(rng.normal(1.0, 0.18), 0.45, 1.55)),
            )
        )

    bg_rng = rng_for(master_seed, room["id"], scene_index, "thermal_background")
    background = tuple(float(value) for value in bg_rng.normal(0, 1, 8))
    width, length, height = (float(value) for value in room["dimensions_m"])
    return Scene(
        room_id=room["id"],
        scene_id=f"{room['id']}-y{occupancy}-s{scene_index:02d}",
        scene_index=scene_index,
        occupancy=occupancy,
        width_m=width,
        length_m=length,
        height_m=height,
        tx_position_m=tuple(float(v) for v in room["tx_position_m"]),
        rx_position_m=tuple(float(v) for v in room["rx_position_m"]),
        thermal_position_m=tuple(float(v) for v in room["thermal_position_m"]),
        thermal_azimuth_deg=float(room["thermal_azimuth_deg"]),
        thermal_elevation_deg=float(room["thermal_elevation_deg"]),
        thermal_fov_deg=tuple(float(v) for v in room["thermal_fov_deg"]),
        layout=room["layout"],
        occlusion_probability=float(room["occlusion_probability"]),
        clutter=_static_clutter(room, master_seed, scene_index),
        background_coefficients=background,
        people=tuple(people),
    )


def positions_at(scene: Scene, time_s: float) -> tuple[np.ndarray, ...]:
    result = []
    for person in scene.people:
        position = np.asarray(person.position_m, dtype=float) + time_s * np.asarray(
            person.velocity_mps, dtype=float
        )
        # Reflect the short trajectory at room boundaries.
        for axis, upper in ((0, scene.width_m), (1, scene.length_m)):
            low = 0.35
            high = upper - 0.35
            if position[axis] < low:
                position[axis] = low + (low - position[axis])
            if position[axis] > high:
                position[axis] = high - (position[axis] - high)
        result.append(position)
    return tuple(result)


def scene_static_signature(scene: Scene) -> tuple:
    """Fields that must be invariant across occupancy labels."""

    return (
        scene.room_id,
        scene.scene_index,
        scene.clutter,
        scene.background_coefficients,
        scene.tx_position_m,
        scene.rx_position_m,
        scene.thermal_position_m,
    )


def scenes_for_rooms(
    rooms: Iterable[dict], classes: Iterable[int], scenes_per_class: int, master_seed: int
) -> list[Scene]:
    return [
        generate_scene(room, occupancy, scene_index, master_seed)
        for room in rooms
        for occupancy in classes
        for scene_index in range(scenes_per_class)
    ]

