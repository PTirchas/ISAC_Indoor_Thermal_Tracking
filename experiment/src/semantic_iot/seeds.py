"""Deterministic, named, independent random streams."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


STREAM_NAMES = (
    "room_geometry",
    "occupant_geometry",
    "motion",
    "rf_path_shadowing",
    "rf_diffuse_multipath",
    "front_end",
    "receiver_noise",
    "external_packet_loss",
    "thermal_background",
    "thermal_sensor_noise",
    "thermal_dropout",
    "thermal_occlusion",
    "quantization",
)


def seed_for(master_seed: int, *parts: Any) -> int:
    """Create a stable 64-bit seed without Python's salted hash()."""

    digest = hashlib.blake2b(digest_size=8, person=b"IoT-ISAC")
    digest.update(str(int(master_seed)).encode("ascii"))
    for part in parts:
        digest.update(b"\0")
        digest.update(str(part).encode("utf-8"))
    return int.from_bytes(digest.digest(), "little", signed=False)


def rng_for(master_seed: int, *parts: Any) -> np.random.Generator:
    return np.random.default_rng(seed_for(master_seed, *parts))


def scene_streams(
    master_seed: int,
    room_id: str,
    occupancy: int,
    scene_index: int,
    window_id: int,
) -> dict[str, np.random.Generator]:
    result = {}
    for name in STREAM_NAMES:
        # Static room/clutter deliberately excludes occupancy.
        if name in {"room_geometry", "thermal_background"}:
            parts = (room_id, scene_index, window_id, name)
        else:
            parts = (room_id, occupancy, scene_index, window_id, name)
        result[name] = rng_for(master_seed, *parts)
    return result

