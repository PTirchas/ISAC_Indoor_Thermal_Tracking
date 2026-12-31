"""Binary-presence thermal generation and causal feature extraction.

This module defines a second-generation, direct binary-presence experiment.
It deliberately exposes only a binary presence label: the physical renderer is
instantiated with either no body or one body, but no body-count target or
count-oriented metadata leave this module.

The design has three safeguards against label leakage:

* randomized rooms are generated before, and independently of, session labels;
* the persistent nuisance descriptor is keyed by room and session only; and
* sensor streams are keyed by room, session, window, and stream name, never by
  the session type or the binary label.

Consequently, sessions with the same room/session indices can be paired across
session types and corruption conditions while sharing all label-independent
random draws.  The current geometry and thermal renderer require canonical
room IDs.  :class:`PresenceRoomInstance` therefore keeps a unique public room
ID but supplies its ``base_cohort_id`` (A--D) to the existing renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .config import room_config
from .geometry import generate_scene, scene_static_signature
from .seeds import seed_for
from .thermal import render_thermal


WINDOWS_PER_SESSION = 16
HISTORY_FRAMES = 4
FRAME_SHAPE = (8, 8)

SESSION_TYPES = (
    "steady_absence",
    "steady_presence",
    "entry",
    "exit",
)

PRESENCE_CONDITIONS = (
    "nominal",
    "warm_object",
    "radiator",
    "sun_patch",
    "ambient_drift",
    "dead_pixels",
    "occlusion",
    "combined",
)

# A short alias is useful to callers constructing factorial designs.
CONDITIONS = PRESENCE_CONDITIONS

COMPACT_FEATURE_NAMES = (
    "morphological_hot_fraction",
    "largest_hot_component_fraction",
    "hot_component_count_scaled",
    "relative_temperature_p95_c",
    "relative_temperature_iqr_c",
    "causal_motion_median_abs_c",
    "causal_motion_active_fraction",
    "valid_pixel_fraction",
)

SessionType = Literal[
    "steady_absence",
    "steady_presence",
    "entry",
    "exit",
]
PresenceCondition = Literal[
    "nominal",
    "warm_object",
    "radiator",
    "sun_patch",
    "ambient_drift",
    "dead_pixels",
    "occlusion",
    "combined",
]


def _validate_seed(seed: int, name: str = "master_seed") -> int:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(
        seed, (int, np.integer)
    ):
        raise TypeError(f"{name} must be an integer")
    value = int(seed)
    if not 0 <= value < 2**64:
        raise ValueError(f"{name} must be in [0, 2**64)")
    return value


def _validate_nonnegative_index(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _bounded_position(
    position: tuple[float, float, float] | list[float],
    old_dimensions: np.ndarray,
    new_dimensions: np.ndarray,
) -> tuple[float, float, float]:
    scaled = np.asarray(position, dtype=float) * new_dimensions / old_dimensions
    scaled[0] = np.clip(scaled[0], 0.15, new_dimensions[0] - 0.15)
    scaled[1] = np.clip(scaled[1], 0.15, new_dimensions[1] - 0.15)
    scaled[2] = np.clip(scaled[2], 0.20, new_dimensions[2] - 0.12)
    return tuple(float(value) for value in scaled)


@dataclass(frozen=True)
class PresenceRoomInstance:
    """One randomized room belonging to a canonical A--D cohort."""

    room_id: str
    base_cohort_id: str
    room_index: int
    generation_seed: int
    name: str
    dimensions_m: tuple[float, float, float]
    tx_position_m: tuple[float, float, float]
    rx_position_m: tuple[float, float, float]
    thermal_position_m: tuple[float, float, float]
    thermal_azimuth_deg: float
    thermal_elevation_deg: float
    thermal_fov_deg: tuple[float, float]
    layout: str
    occlusion_probability: float
    clutter_count: int
    excluded_rectangle_m: tuple[float, float, float, float] | None = None
    partition_segment_m: tuple[float, float, float, float] | None = None

    def validate(self) -> None:
        """Raise when an instance cannot safely be passed to the renderer."""

        if self.base_cohort_id not in {"A", "B", "C", "D"}:
            raise ValueError("base_cohort_id must be one of A, B, C, or D")
        if not self.room_id or self.room_id == self.base_cohort_id:
            raise ValueError("room_id must be a nonempty, unique instance ID")
        _validate_nonnegative_index(self.room_index, "room_index")
        _validate_seed(self.generation_seed, "generation_seed")
        dimensions = np.asarray(self.dimensions_m, dtype=float)
        if dimensions.shape != (3,) or not np.all(np.isfinite(dimensions)):
            raise ValueError("dimensions_m must contain three finite values")
        if np.any(dimensions <= (2.5, 3.0, 2.2)):
            raise ValueError("room dimensions are outside renderer-safe bounds")
        for name, position in (
            ("tx_position_m", self.tx_position_m),
            ("rx_position_m", self.rx_position_m),
            ("thermal_position_m", self.thermal_position_m),
        ):
            values = np.asarray(position, dtype=float)
            if values.shape != (3,) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain three finite values")
            if np.any(values < 0.0) or np.any(values > dimensions):
                raise ValueError(f"{name} lies outside the randomized room")
        if (
            len(self.thermal_fov_deg) != 2
            or not 70.0 <= self.thermal_fov_deg[0] <= 130.0
            or not 45.0 <= self.thermal_fov_deg[1] <= 85.0
        ):
            raise ValueError("thermal_fov_deg is outside prespecified bounds")
        if not 0.0 <= self.occlusion_probability <= 0.5:
            raise ValueError("occlusion_probability must be in [0, 0.5]")
        if not 2 <= self.clutter_count <= 16:
            raise ValueError("clutter_count must be in [2, 16]")

    def as_renderer_config(self) -> dict:
        """Return an independent configuration for the existing renderer.

        The canonical cohort ID is intentional: ``thermal._background`` uses
        this ID to select a registered room-level offset.  The public
        ``room_id`` remains available on the generated session.
        """

        self.validate()
        result = {
            "id": self.base_cohort_id,
            "name": self.name,
            "dimensions_m": list(self.dimensions_m),
            "tx_position_m": list(self.tx_position_m),
            "rx_position_m": list(self.rx_position_m),
            "thermal_position_m": list(self.thermal_position_m),
            "thermal_azimuth_deg": float(self.thermal_azimuth_deg),
            "thermal_elevation_deg": float(self.thermal_elevation_deg),
            "thermal_fov_deg": list(self.thermal_fov_deg),
            "layout": self.layout,
            "occlusion_probability": float(self.occlusion_probability),
            "clutter_count": int(self.clutter_count),
        }
        if self.excluded_rectangle_m is not None:
            result["excluded_rectangle_m"] = list(self.excluded_rectangle_m)
        if self.partition_segment_m is not None:
            result["partition_segment_m"] = list(self.partition_segment_m)
        return result


def randomized_room_instance(
    base_cohort_id: str,
    room_index: int,
    master_seed: int,
) -> PresenceRoomInstance:
    """Create a deterministic randomized room within cohort A, B, C, or D."""

    cohort = str(base_cohort_id).upper()
    if cohort not in {"A", "B", "C", "D"}:
        raise ValueError("base_cohort_id must be one of A, B, C, or D")
    index = _validate_nonnegative_index(room_index, "room_index")
    master = _validate_seed(master_seed)
    generation_seed = seed_for(
        master, "presence-thermal-v2", "room", cohort, index
    )
    rng = np.random.default_rng(generation_seed)
    base = room_config(cohort)
    old_dimensions = np.asarray(base["dimensions_m"], dtype=float)

    # Bounded perturbations preserve the cohort's topology while varying
    # scale, device geometry, field of view, clutter, and occlusion.
    xy_common = float(rng.uniform(0.92, 1.08))
    dimension_scale = np.asarray(
        (
            xy_common * rng.uniform(0.96, 1.04),
            xy_common * rng.uniform(0.96, 1.04),
            rng.uniform(0.96, 1.04),
        ),
        dtype=float,
    )
    dimensions = old_dimensions * dimension_scale

    def scaled_position(key: str) -> tuple[float, float, float]:
        position = np.asarray(
            _bounded_position(base[key], old_dimensions, dimensions), dtype=float
        )
        jitter = np.asarray(
            (rng.normal(0.0, 0.035), rng.normal(0.0, 0.035), rng.normal(0.0, 0.025))
        )
        position += jitter
        return _bounded_position(position, dimensions, dimensions)

    def scaled_segment(key: str) -> tuple[float, float, float, float] | None:
        if key not in base:
            return None
        x0, y0, x1, y1 = (float(value) for value in base[key])
        return (
            float(x0 * dimensions[0] / old_dimensions[0]),
            float(y0 * dimensions[1] / old_dimensions[1]),
            float(x1 * dimensions[0] / old_dimensions[0]),
            float(y1 * dimensions[1] / old_dimensions[1]),
        )

    instance = PresenceRoomInstance(
        room_id=f"{cohort}-v2-m{master}-r{index:05d}",
        base_cohort_id=cohort,
        room_index=index,
        generation_seed=int(generation_seed),
        name=f"{base['name']}_presence_v2_{index:05d}",
        dimensions_m=tuple(float(value) for value in dimensions),
        tx_position_m=scaled_position("tx_position_m"),
        rx_position_m=scaled_position("rx_position_m"),
        thermal_position_m=scaled_position("thermal_position_m"),
        thermal_azimuth_deg=float(
            (float(base["thermal_azimuth_deg"]) + rng.uniform(-7.0, 7.0)) % 360.0
        ),
        thermal_elevation_deg=float(
            np.clip(
                float(base["thermal_elevation_deg"]) + rng.uniform(-3.0, 3.0),
                -30.0,
                -7.0,
            )
        ),
        thermal_fov_deg=(
            float(
                np.clip(
                    float(base["thermal_fov_deg"][0]) + rng.uniform(-7.0, 7.0),
                    70.0,
                    130.0,
                )
            ),
            float(
                np.clip(
                    float(base["thermal_fov_deg"][1]) + rng.uniform(-5.0, 5.0),
                    45.0,
                    85.0,
                )
            ),
        ),
        layout=str(base["layout"]),
        occlusion_probability=float(
            np.clip(
                float(base["occlusion_probability"]) + rng.uniform(-0.045, 0.045),
                0.02,
                0.40,
            )
        ),
        clutter_count=int(
            np.clip(
                int(base["clutter_count"]) + int(rng.integers(-2, 3)),
                2,
                16,
            )
        ),
        excluded_rectangle_m=scaled_segment("excluded_rectangle_m"),
        partition_segment_m=scaled_segment("partition_segment_m"),
    )
    instance.validate()
    return instance


@dataclass(frozen=True)
class PresenceSessionSeeds:
    """Caller-visible seeds for a paired session.

    None of these seeds includes the session type, condition, or presence
    label.  This is what makes the nuisance and sensor draws pairable.
    """

    master_seed: int
    room_seed: int
    scene_seed: int
    nuisance_seed: int
    schedule_seed: int
    room_id: str
    session_index: int

    def stream_seed(self, window_id: int, stream_name: str) -> int:
        window = _validate_nonnegative_index(window_id, "window_id")
        if window >= WINDOWS_PER_SESSION:
            raise ValueError(
                f"window_id must be less than {WINDOWS_PER_SESSION}"
            )
        if stream_name not in {
            "thermal_sensor_noise",
            "thermal_dropout",
            "thermal_occlusion",
        }:
            raise ValueError(f"unknown sensor stream {stream_name!r}")
        return seed_for(
            self.master_seed,
            "presence-thermal-v2",
            "sensor",
            self.room_id,
            self.session_index,
            window,
            stream_name,
        )

    def validate(self) -> None:
        _validate_seed(self.master_seed)
        _validate_seed(self.room_seed, "room_seed")
        _validate_seed(self.scene_seed, "scene_seed")
        _validate_seed(self.nuisance_seed, "nuisance_seed")
        _validate_seed(self.schedule_seed, "schedule_seed")
        _validate_nonnegative_index(self.session_index, "session_index")
        if not self.room_id:
            raise ValueError("room_id must be nonempty")


def session_seeds(
    room: PresenceRoomInstance,
    session_index: int,
    master_seed: int,
) -> PresenceSessionSeeds:
    """Return deterministic, label-independent seeds for one session."""

    room.validate()
    index = _validate_nonnegative_index(session_index, "session_index")
    master = _validate_seed(master_seed)
    expected_room_seed = seed_for(
        master,
        "presence-thermal-v2",
        "room",
        room.base_cohort_id,
        room.room_index,
    )
    if int(room.generation_seed) != int(expected_room_seed):
        raise ValueError(
            "room was not generated from the supplied master_seed; "
            "paired determinism cannot be guaranteed"
        )
    prefix = (
        "presence-thermal-v2",
        room.room_id,
        index,
    )
    result = PresenceSessionSeeds(
        master_seed=master,
        room_seed=int(room.generation_seed),
        scene_seed=int(seed_for(master, *prefix, "scene")),
        nuisance_seed=int(seed_for(master, *prefix, "persistent_nuisance")),
        schedule_seed=int(seed_for(master, *prefix, "transition_schedule")),
        room_id=room.room_id,
        session_index=index,
    )
    result.validate()
    return result


def session_presence_labels(
    session_type: SessionType | str,
    transition_window: int | None = None,
    *,
    schedule_seed: int | None = None,
) -> tuple[np.ndarray, int | None]:
    """Return the prespecified 16-window binary-presence trajectory.

    Entry and exit transitions are restricted to windows 4--12 so both states
    have at least four observations.  When no transition is supplied, a
    deterministic ``schedule_seed`` must be supplied.
    """

    kind = str(session_type)
    if kind not in SESSION_TYPES:
        raise ValueError(f"session_type must be one of {SESSION_TYPES}")
    if kind == "steady_absence":
        if transition_window is not None:
            raise ValueError("steady sessions do not accept a transition_window")
        return np.zeros(WINDOWS_PER_SESSION, dtype=np.int8), None
    if kind == "steady_presence":
        if transition_window is not None:
            raise ValueError("steady sessions do not accept a transition_window")
        return np.ones(WINDOWS_PER_SESSION, dtype=np.int8), None

    if transition_window is None:
        if schedule_seed is None:
            raise ValueError(
                "entry/exit requires transition_window or schedule_seed"
            )
        transition_window = int(
            np.random.default_rng(
                _validate_seed(schedule_seed, "schedule_seed")
            ).integers(4, 13)
        )
    transition = _validate_nonnegative_index(
        transition_window, "transition_window"
    )
    if not 4 <= transition <= 12:
        raise ValueError("transition_window must be in [4, 12]")

    indices = np.arange(WINDOWS_PER_SESSION)
    if kind == "entry":
        labels = indices >= transition
    else:
        labels = indices < transition
    return labels.astype(np.int8), transition


@dataclass(frozen=True)
class PersistentNuisanceDescriptor:
    """Parameters held fixed through a session and sampled without labels."""

    descriptor_id: str
    condition: str
    generation_seed: int
    warm_center_rc: tuple[float, float]
    warm_sigma_pixels: float
    warm_rise_c: float
    radiator_side: int
    radiator_depth_pixels: int
    radiator_rise_c: float
    sun_center_rc: tuple[float, float]
    sun_sigma_rc: tuple[float, float]
    sun_rise_c: float
    ambient_offset_c: float
    ambient_slope_c_per_window: float
    dead_pixel_indices: tuple[int, ...]
    occlusion_axis: int
    occlusion_start: int
    occlusion_width: int

    @property
    def active_components(self) -> tuple[str, ...]:
        if self.condition == "nominal":
            return ()
        if self.condition == "combined":
            return (
                "warm_object",
                "radiator",
                "sun_patch",
                "ambient_drift",
                "dead_pixels",
                "occlusion",
            )
        return (self.condition,)

    def validate(self) -> None:
        if self.condition not in PRESENCE_CONDITIONS:
            raise ValueError(f"condition must be one of {PRESENCE_CONDITIONS}")
        _validate_seed(self.generation_seed, "generation_seed")
        if not self.descriptor_id:
            raise ValueError("descriptor_id must be nonempty")
        if not all(0.0 <= value <= 7.0 for value in self.warm_center_rc):
            raise ValueError("warm_center_rc lies outside the 8x8 frame")
        if not all(0.0 <= value <= 7.0 for value in self.sun_center_rc):
            raise ValueError("sun_center_rc lies outside the 8x8 frame")
        if not 0 <= self.radiator_side <= 3:
            raise ValueError("radiator_side must be in [0, 3]")
        if not 1 <= self.radiator_depth_pixels <= 3:
            raise ValueError("radiator_depth_pixels must be in [1, 3]")
        if not 0 <= self.occlusion_axis <= 1:
            raise ValueError("occlusion_axis must be 0 or 1")
        if (
            not 0 <= self.occlusion_start <= 7
            or not 1 <= self.occlusion_width <= 4
            or self.occlusion_start + self.occlusion_width > 8
        ):
            raise ValueError("occlusion strip lies outside the 8x8 frame")
        dead = np.asarray(self.dead_pixel_indices, dtype=int)
        if len(dead) != len(set(self.dead_pixel_indices)):
            raise ValueError("dead_pixel_indices must be unique")
        if np.any(dead < 0) or np.any(dead >= 64):
            raise ValueError("dead_pixel_indices must lie in [0, 63]")


def persistent_nuisance_descriptor(
    condition: PresenceCondition | str,
    seeds: PresenceSessionSeeds,
) -> PersistentNuisanceDescriptor:
    """Sample the condition descriptor from its label-independent seed."""

    condition_name = str(condition)
    if condition_name not in PRESENCE_CONDITIONS:
        raise ValueError(f"condition must be one of {PRESENCE_CONDITIONS}")
    seeds.validate()
    rng = np.random.default_rng(seeds.nuisance_seed)
    dead_count = int(rng.integers(5, 11))
    occlusion_axis = int(rng.integers(0, 2))
    occlusion_width = int(rng.integers(2, 4))
    occlusion_start = int(rng.integers(0, 9 - occlusion_width))
    descriptor = PersistentNuisanceDescriptor(
        descriptor_id=f"{seeds.room_id}-session-{seeds.session_index:05d}",
        condition=condition_name,
        generation_seed=int(seeds.nuisance_seed),
        warm_center_rc=(
            float(rng.uniform(0.8, 6.2)),
            float(rng.uniform(0.8, 6.2)),
        ),
        warm_sigma_pixels=float(rng.uniform(0.55, 1.05)),
        warm_rise_c=float(rng.uniform(2.4, 4.8)),
        radiator_side=int(rng.integers(0, 4)),
        radiator_depth_pixels=int(rng.integers(1, 3)),
        radiator_rise_c=float(rng.uniform(2.5, 5.0)),
        sun_center_rc=(
            float(rng.uniform(1.0, 6.0)),
            float(rng.uniform(1.0, 6.0)),
        ),
        sun_sigma_rc=(
            float(rng.uniform(1.2, 2.3)),
            float(rng.uniform(1.4, 2.8)),
        ),
        sun_rise_c=float(rng.uniform(1.5, 3.4)),
        ambient_offset_c=float(rng.uniform(-1.25, 1.25)),
        ambient_slope_c_per_window=float(rng.uniform(-0.11, 0.11)),
        dead_pixel_indices=tuple(
            int(value)
            for value in np.sort(
                rng.choice(64, size=dead_count, replace=False)
            )
        ),
        occlusion_axis=occlusion_axis,
        occlusion_start=occlusion_start,
        occlusion_width=occlusion_width,
    )
    descriptor.validate()
    return descriptor


def _apply_persistent_nuisance(
    frame_c: np.ndarray,
    valid_mask: np.ndarray,
    descriptor: PersistentNuisanceDescriptor,
    window_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one prespecified condition without any label-dependent draws."""

    image = np.asarray(frame_c, dtype=np.float32).copy()
    valid = np.asarray(valid_mask, dtype=bool).copy()
    descriptor.validate()
    window = _validate_nonnegative_index(window_id, "window_id")
    if window >= WINDOWS_PER_SESSION:
        raise ValueError(f"window_id must be less than {WINDOWS_PER_SESSION}")
    active = set(descriptor.active_components)
    combined_scale = 0.72 if descriptor.condition == "combined" else 1.0
    rr, cc = np.mgrid[0:8, 0:8]

    if "ambient_drift" in active:
        image += combined_scale * (
            descriptor.ambient_offset_c
            + descriptor.ambient_slope_c_per_window
            * (window - (WINDOWS_PER_SESSION - 1) / 2.0)
        )

    if "radiator" in active:
        depth = descriptor.radiator_depth_pixels
        distance = {
            0: rr,
            1: 7 - cc,
            2: 7 - rr,
            3: cc,
        }[descriptor.radiator_side]
        profile = np.exp(-distance / max(float(depth), 0.5))
        image += (
            combined_scale * descriptor.radiator_rise_c * profile.astype(np.float32)
        )

    if "sun_patch" in active:
        center_r, center_c = descriptor.sun_center_rc
        sigma_r, sigma_c = descriptor.sun_sigma_rc
        patch = np.exp(
            -0.5
            * (
                ((rr - center_r) / sigma_r) ** 2
                + ((cc - center_c) / sigma_c) ** 2
            )
        )
        # A small deterministic daylight trend changes intensity without
        # changing the persistent patch geometry.
        daylight = 0.86 + 0.14 * window / (WINDOWS_PER_SESSION - 1)
        image += (
            combined_scale
            * descriptor.sun_rise_c
            * daylight
            * patch.astype(np.float32)
        )

    if "warm_object" in active:
        center_r, center_c = descriptor.warm_center_rc
        sigma = descriptor.warm_sigma_pixels
        object_profile = np.exp(
            -0.5
            * (((rr - center_r) / sigma) ** 2 + ((cc - center_c) / sigma) ** 2)
        )
        thermal_cycle = 0.96 + 0.04 * np.sin(2.0 * np.pi * window / 16.0)
        image += (
            combined_scale
            * descriptor.warm_rise_c
            * thermal_cycle
            * object_profile.astype(np.float32)
        )

    if "occlusion" in active:
        current = image[valid]
        fill = float(np.median(current)) if current.size else float(np.median(image))
        start = descriptor.occlusion_start
        stop = start + descriptor.occlusion_width
        if descriptor.occlusion_axis == 0:
            image[start:stop, :] = fill
        else:
            image[:, start:stop] = fill

    if "dead_pixels" in active:
        flat_image = image.reshape(-1)
        flat_valid = valid.reshape(-1)
        live_values = flat_image[flat_valid]
        fill = (
            float(np.median(live_values))
            if live_values.size
            else float(np.median(flat_image))
        )
        indices = np.asarray(descriptor.dead_pixel_indices, dtype=int)
        flat_valid[indices] = False
        flat_image[indices] = fill

    if not np.all(np.isfinite(image)):
        raise RuntimeError("condition application produced non-finite temperatures")
    return image.astype(np.float32), valid


@dataclass(frozen=True)
class CausalThermalFeatures:
    """Causal current-plus-three-past thermal representation."""

    compact: np.ndarray
    relative_history_c: np.ndarray
    robust_history: np.ndarray
    history_valid_mask: np.ndarray
    history_available: np.ndarray
    morphological_hot_mask: np.ndarray
    motion_history_c: np.ndarray
    motion_valid_mask: np.ndarray
    feature_names: tuple[str, ...] = COMPACT_FEATURE_NAMES

    def validate(self) -> None:
        windows = self.compact.shape[0]
        expected_history = (windows, HISTORY_FRAMES, *FRAME_SHAPE)
        expected_motion = (windows, HISTORY_FRAMES - 1, *FRAME_SHAPE)
        if self.compact.shape != (windows, len(COMPACT_FEATURE_NAMES)):
            raise ValueError("compact features must have shape (windows, 8)")
        if self.relative_history_c.shape != expected_history:
            raise ValueError("relative_history_c has an invalid shape")
        if self.robust_history.shape != expected_history:
            raise ValueError("robust_history has an invalid shape")
        if self.history_valid_mask.shape != expected_history:
            raise ValueError("history_valid_mask has an invalid shape")
        if self.history_available.shape != (windows, HISTORY_FRAMES):
            raise ValueError("history_available has an invalid shape")
        if self.morphological_hot_mask.shape != (windows, *FRAME_SHAPE):
            raise ValueError("morphological_hot_mask has an invalid shape")
        if self.motion_history_c.shape != expected_motion:
            raise ValueError("motion_history_c has an invalid shape")
        if self.motion_valid_mask.shape != expected_motion:
            raise ValueError("motion_valid_mask has an invalid shape")
        for array in (
            self.compact,
            self.relative_history_c,
            self.robust_history,
            self.motion_history_c,
        ):
            if not np.all(np.isfinite(array)):
                raise ValueError("causal features contain non-finite values")
        expected_availability = (
            np.arange(HISTORY_FRAMES)[None, :]
            <= np.arange(windows)[:, None]
        )
        if not np.array_equal(
            self.history_available.astype(bool), expected_availability
        ):
            raise ValueError("history_available is not strictly causal")
        if self.feature_names != COMPACT_FEATURE_NAMES:
            raise ValueError("unexpected compact feature ordering")


def _neighbor_count(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(np.asarray(mask, dtype=np.int8), 1)
    counts = np.zeros(FRAME_SHAPE, dtype=np.int8)
    for row_shift in range(3):
        for column_shift in range(3):
            if row_shift == 1 and column_shift == 1:
                continue
            counts += padded[
                row_shift : row_shift + 8,
                column_shift : column_shift + 8,
            ]
    return counts


def _morphological_hot_mask(
    relative_c: np.ndarray,
    valid: np.ndarray,
    robust_scale_c: float,
) -> np.ndarray:
    threshold = max(0.80, 2.5 * robust_scale_c)
    initial = valid & (relative_c > threshold)
    neighbors = _neighbor_count(initial)
    # Retain very strong isolated responses, remove weak isolated responses,
    # and fill a one-pixel hole surrounded by a hot component.
    cleaned = initial & ((neighbors >= 1) | (relative_c > 1.75 * threshold))
    cleaned |= valid & ~initial & (neighbors >= 5)
    return cleaned


def _component_sizes(mask: np.ndarray) -> tuple[int, ...]:
    remaining = np.asarray(mask, dtype=bool).copy()
    sizes: list[int] = []
    for start_row in range(8):
        for start_column in range(8):
            if not remaining[start_row, start_column]:
                continue
            remaining[start_row, start_column] = False
            pending = [(start_row, start_column)]
            size = 0
            while pending:
                row, column = pending.pop()
                size += 1
                for delta_r in (-1, 0, 1):
                    for delta_c in (-1, 0, 1):
                        if delta_r == 0 and delta_c == 0:
                            continue
                        next_r = row + delta_r
                        next_c = column + delta_c
                        if (
                            0 <= next_r < 8
                            and 0 <= next_c < 8
                            and remaining[next_r, next_c]
                        ):
                            remaining[next_r, next_c] = False
                            pending.append((next_r, next_c))
            sizes.append(size)
    return tuple(sizes)


def extract_causal_features(
    frames_c: np.ndarray,
    valid_masks: np.ndarray | None = None,
    *,
    max_past_frames: int = 3,
) -> CausalThermalFeatures:
    """Extract causal spatial-temporal features from 8x8 thermal frames.

    Each output row uses its current frame and at most the preceding three
    frames.  Per-frame medians and median absolute deviations remove global
    ambient level without fitting on future frames.  Invalid pixels never
    contribute to morphology, order statistics, or motion.
    """

    frames = np.asarray(frames_c, dtype=np.float32)
    if frames.ndim != 3 or frames.shape[1:] != FRAME_SHAPE:
        raise ValueError("frames_c must have shape (windows, 8, 8)")
    if len(frames) == 0:
        raise ValueError("at least one frame is required")
    if not np.all(np.isfinite(frames)):
        raise ValueError("frames_c contains non-finite temperatures")
    if max_past_frames != 3:
        raise ValueError("max_past_frames is prespecified as exactly 3")
    if valid_masks is None:
        valid = np.ones_like(frames, dtype=bool)
    else:
        valid = np.asarray(valid_masks, dtype=bool)
        if valid.shape != frames.shape:
            raise ValueError("valid_masks must have the same shape as frames_c")

    window_count = len(frames)
    relative = np.zeros_like(frames, dtype=np.float32)
    robust = np.zeros_like(frames, dtype=np.float32)
    robust_scale = np.zeros(window_count, dtype=np.float32)
    hot_masks = np.zeros_like(valid, dtype=bool)

    for window in range(window_count):
        values = frames[window][valid[window]]
        if values.size:
            center = float(np.median(values))
            deviations = np.abs(values - center)
            scale = max(1.4826 * float(np.median(deviations)), 0.15)
            relative_window = frames[window] - center
            relative_window[~valid[window]] = 0.0
        else:
            scale = 0.15
            relative_window = np.zeros(FRAME_SHAPE, dtype=np.float32)
        relative[window] = np.clip(relative_window, -12.0, 16.0)
        robust[window] = np.clip(relative[window] / scale, -12.0, 16.0)
        robust_scale[window] = scale
        hot_masks[window] = _morphological_hot_mask(
            relative[window], valid[window], scale
        )

    relative_history = np.zeros(
        (window_count, HISTORY_FRAMES, *FRAME_SHAPE), dtype=np.float32
    )
    robust_history = np.zeros_like(relative_history)
    history_valid = np.zeros_like(relative_history, dtype=bool)
    history_available = np.zeros(
        (window_count, HISTORY_FRAMES), dtype=bool
    )
    motion_history = np.zeros(
        (window_count, HISTORY_FRAMES - 1, *FRAME_SHAPE), dtype=np.float32
    )
    motion_valid = np.zeros_like(motion_history, dtype=bool)
    compact = np.zeros((window_count, len(COMPACT_FEATURE_NAMES)), dtype=np.float32)

    for window in range(window_count):
        for lag in range(HISTORY_FRAMES):
            source = window - lag
            if source < 0:
                continue
            history_available[window, lag] = True
            relative_history[window, lag] = relative[source]
            robust_history[window, lag] = robust[source]
            history_valid[window, lag] = valid[source]

        valid_count = int(np.sum(valid[window]))
        components = _component_sizes(hot_masks[window])
        hot_count = int(np.sum(hot_masks[window]))
        current_values = relative[window][valid[window]]
        if current_values.size:
            p25, p75, p95 = np.percentile(current_values, (25, 75, 95))
        else:
            p25 = p75 = p95 = 0.0

        motion_medians: list[float] = []
        motion_fractions: list[float] = []
        motion_weights: list[float] = []
        for lag in range(1, HISTORY_FRAMES):
            source = window - lag
            if source < 0:
                continue
            common = valid[window] & valid[source]
            difference = relative[window] - relative[source]
            difference[~common] = 0.0
            motion_history[window, lag - 1] = difference
            motion_valid[window, lag - 1] = common
            absolute = np.abs(difference[common])
            if not absolute.size:
                continue
            median_abs = float(np.median(absolute))
            diff_scale = max(
                1.4826
                * float(np.median(np.abs(absolute - np.median(absolute)))),
                0.12,
            )
            active_threshold = max(0.35, median_abs + 2.0 * diff_scale)
            weight = 1.0 / lag
            motion_medians.append(median_abs)
            motion_fractions.append(float(np.mean(absolute > active_threshold)))
            motion_weights.append(weight)

        if motion_weights:
            weights = np.asarray(motion_weights, dtype=float)
            causal_motion = float(
                np.average(np.asarray(motion_medians), weights=weights)
            )
            active_motion = float(
                np.average(np.asarray(motion_fractions), weights=weights)
            )
        else:
            causal_motion = 0.0
            active_motion = 0.0

        compact[window] = (
            hot_count / max(valid_count, 1),
            (max(components) if components else 0) / max(valid_count, 1),
            min(len(components), 8) / 8.0,
            float(p95),
            float(p75 - p25),
            causal_motion,
            active_motion,
            valid_count / 64.0,
        )

    result = CausalThermalFeatures(
        compact=compact,
        relative_history_c=relative_history,
        robust_history=robust_history,
        history_valid_mask=history_valid,
        history_available=history_available,
        morphological_hot_mask=hot_masks,
        motion_history_c=motion_history,
        motion_valid_mask=motion_valid,
    )
    result.validate()
    return result


@dataclass(frozen=True)
class PresenceThermalSession:
    """One validated 16-window direct binary-presence session."""

    session_id: str
    room_id: str
    base_cohort_id: str
    session_index: int
    session_type: str
    condition: str
    transition_window: int | None
    interval_s: float
    seeds: PresenceSessionSeeds
    nuisance: PersistentNuisanceDescriptor
    presence_labels: np.ndarray
    frames_c: np.ndarray
    valid_masks: np.ndarray
    renderer_background_c: np.ndarray
    visible_presence: np.ndarray

    def validate(self) -> None:
        if self.session_type not in SESSION_TYPES:
            raise ValueError(f"session_type must be one of {SESSION_TYPES}")
        if self.condition not in PRESENCE_CONDITIONS:
            raise ValueError(f"condition must be one of {PRESENCE_CONDITIONS}")
        if self.base_cohort_id not in {"A", "B", "C", "D"}:
            raise ValueError("base_cohort_id must be one of A, B, C, or D")
        if self.room_id != self.seeds.room_id:
            raise ValueError("session room_id and seed room_id differ")
        if self.session_index != self.seeds.session_index:
            raise ValueError("session_index and seed session_index differ")
        if not np.isfinite(self.interval_s) or self.interval_s <= 0.0:
            raise ValueError("interval_s must be positive and finite")
        if self.presence_labels.shape != (WINDOWS_PER_SESSION,):
            raise ValueError("presence_labels must have shape (16,)")
        if not set(np.unique(self.presence_labels)).issubset({0, 1}):
            raise ValueError("presence_labels must be binary")
        if self.frames_c.shape != (WINDOWS_PER_SESSION, *FRAME_SHAPE):
            raise ValueError("frames_c must have shape (16, 8, 8)")
        if self.valid_masks.shape != self.frames_c.shape:
            raise ValueError("valid_masks must match frames_c")
        if self.renderer_background_c.shape != (WINDOWS_PER_SESSION,):
            raise ValueError("renderer_background_c must have shape (16,)")
        if self.visible_presence.shape != (WINDOWS_PER_SESSION,):
            raise ValueError("visible_presence must have shape (16,)")
        if not np.all(np.isfinite(self.frames_c)):
            raise ValueError("frames_c contains non-finite temperatures")
        expected_labels, expected_transition = session_presence_labels(
            self.session_type,
            self.transition_window,
            schedule_seed=self.seeds.schedule_seed,
        )
        if self.transition_window != expected_transition or not np.array_equal(
            self.presence_labels, expected_labels
        ):
            raise ValueError("presence labels do not match the session design")
        if np.any(self.visible_presence & ~self.presence_labels.astype(bool)):
            raise ValueError("visible_presence cannot be true during absence")
        self.seeds.validate()
        self.nuisance.validate()
        if self.nuisance.generation_seed != self.seeds.nuisance_seed:
            raise ValueError("nuisance descriptor does not match session seeds")

    def causal_features(self) -> CausalThermalFeatures:
        """Extract the registered current-plus-three-past representation."""

        self.validate()
        return extract_causal_features(self.frames_c, self.valid_masks)


def generate_presence_session(
    room: PresenceRoomInstance,
    session_index: int,
    session_type: SessionType | str,
    condition: PresenceCondition | str,
    master_seed: int,
    *,
    transition_window: int | None = None,
    interval_s: float = 0.75,
) -> PresenceThermalSession:
    """Render one deterministic 16-window direct binary-presence session."""

    room.validate()
    if str(session_type) not in SESSION_TYPES:
        raise ValueError(f"session_type must be one of {SESSION_TYPES}")
    if str(condition) not in PRESENCE_CONDITIONS:
        raise ValueError(f"condition must be one of {PRESENCE_CONDITIONS}")
    if not np.isfinite(interval_s) or float(interval_s) <= 0.0:
        raise ValueError("interval_s must be positive and finite")
    seeds = session_seeds(room, session_index, master_seed)
    labels, resolved_transition = session_presence_labels(
        str(session_type),
        transition_window,
        schedule_seed=seeds.schedule_seed,
    )
    descriptor = persistent_nuisance_descriptor(str(condition), seeds)
    renderer_room = room.as_renderer_config()

    # The two scenes share all static room/background fields.  A single-body
    # scene is sufficient for the direct presence endpoint and avoids exposing
    # a count-oriented experimental variable.
    absence_scene = generate_scene(
        renderer_room, 0, int(session_index), seeds.scene_seed
    )
    presence_scene = generate_scene(
        renderer_room, 1, int(session_index), seeds.scene_seed
    )
    if scene_static_signature(absence_scene) != scene_static_signature(
        presence_scene
    ):
        raise RuntimeError("presence states do not share the static background")

    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    backgrounds: list[float] = []
    visible: list[bool] = []
    for window in range(WINDOWS_PER_SESSION):
        scene = presence_scene if labels[window] else absence_scene
        observation = render_thermal(
            scene,
            float(window) * float(interval_s),
            np.random.default_rng(
                seeds.stream_seed(window, "thermal_sensor_noise")
            ),
            np.random.default_rng(
                seeds.stream_seed(window, "thermal_dropout")
            ),
            np.random.default_rng(
                seeds.stream_seed(window, "thermal_occlusion")
            ),
        )
        frame, mask = _apply_persistent_nuisance(
            observation.raw_c,
            observation.valid_mask,
            descriptor,
            window,
        )
        frames.append(frame)
        masks.append(mask)
        backgrounds.append(float(observation.background_c))
        visible.append(bool(observation.visible_occupants > 0))

    result = PresenceThermalSession(
        session_id=(
            f"{room.room_id}-session-{int(session_index):05d}-"
            f"{str(session_type)}-{str(condition)}"
        ),
        room_id=room.room_id,
        base_cohort_id=room.base_cohort_id,
        session_index=int(session_index),
        session_type=str(session_type),
        condition=str(condition),
        transition_window=resolved_transition,
        interval_s=float(interval_s),
        seeds=seeds,
        nuisance=descriptor,
        presence_labels=labels,
        frames_c=np.asarray(frames, dtype=np.float32),
        valid_masks=np.asarray(masks, dtype=bool),
        renderer_background_c=np.asarray(backgrounds, dtype=np.float32),
        visible_presence=np.asarray(visible, dtype=bool),
    )
    result.validate()
    return result


def validate_paired_randomization(
    first: PresenceThermalSession,
    second: PresenceThermalSession,
) -> None:
    """Validate that two sessions use the same label-independent draws.

    This is intended for dataset builders pairing different session types or
    corruption conditions at a fixed room and session index.
    """

    first.validate()
    second.validate()
    if first.room_id != second.room_id or first.session_index != second.session_index:
        raise ValueError("paired sessions must share room_id and session_index")
    if first.seeds != second.seeds:
        raise ValueError("paired sessions do not share all caller-visible seeds")
    descriptor_fields = (
        "generation_seed",
        "warm_center_rc",
        "warm_sigma_pixels",
        "warm_rise_c",
        "radiator_side",
        "radiator_depth_pixels",
        "radiator_rise_c",
        "sun_center_rc",
        "sun_sigma_rc",
        "sun_rise_c",
        "ambient_offset_c",
        "ambient_slope_c_per_window",
        "dead_pixel_indices",
        "occlusion_axis",
        "occlusion_start",
        "occlusion_width",
    )
    for field in descriptor_fields:
        if getattr(first.nuisance, field) != getattr(second.nuisance, field):
            raise ValueError(f"paired nuisance field differs: {field}")


__all__ = [
    "COMPACT_FEATURE_NAMES",
    "CONDITIONS",
    "FRAME_SHAPE",
    "HISTORY_FRAMES",
    "PRESENCE_CONDITIONS",
    "SESSION_TYPES",
    "WINDOWS_PER_SESSION",
    "CausalThermalFeatures",
    "PersistentNuisanceDescriptor",
    "PresenceRoomInstance",
    "PresenceSessionSeeds",
    "PresenceThermalSession",
    "extract_causal_features",
    "generate_presence_session",
    "persistent_nuisance_descriptor",
    "randomized_room_instance",
    "session_presence_labels",
    "session_seeds",
    "validate_paired_randomization",
]
