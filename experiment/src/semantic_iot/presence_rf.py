"""RF and packet primitives for the synthetic binary-presence v2 study.

The module deliberately does not import or modify :mod:`semantic_iot.rf`.
It provides a separate RF pipeline with the following invariants:

* a static room environment is generated without a presence label or people;
* static paths persist across time instead of being redrawn per window;
* people affect the channel only through smooth blockage and bistatic scattering;
* channel amplitudes retain their absolute link-budget scale (there is no
  per-window unit-power normalization);
* receiver states evolve causally and all randomness comes from caller-supplied
  ``numpy.random.Generator`` instances; and
* paired packet attempts can share random draws, making their realized failure
  outcomes monotone in packet length.

The model is a controlled, physically motivated synthetic abstraction.  It is
not a replacement for calibrated ray tracing or measured RF validation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


SPEED_OF_LIGHT_MPS = 299_792_458.0
ACTIVE_SUBCARRIER_INDICES = np.asarray(
    tuple(range(-26, 0)) + tuple(range(1, 27)), dtype=np.int16
)
"""The 52 occupied subcarrier indices; the DC carrier is omitted."""


CSI_HISTORY_FEATURE_NAMES = (
    "absolute_power_mean_db",
    "absolute_power_std_db",
    "absolute_power_last_db",
    "frequency_selectivity_mean_db",
    "frequency_selectivity_last_db",
    "frequency_iqr_mean_db",
    "frequency_adjacent_coherence_mean",
    "phase_residual_circular_variance_mean",
    "temporal_magnitude_change_mean_db",
    "temporal_residual_phase_change_mean_rad",
    "temporal_complex_change_ratio",
    "temporal_change_power_db",
    "temporal_covariance_trace_db",
    "temporal_covariance_dominant_fraction",
    "temporal_covariance_effective_rank",
    "temporal_covariance_lag1_coherence",
    "delay_spread_mean_ns",
    "delay_spread_last_ns",
    "delay_peak_fraction_mean",
    "availability_fraction",
    "available_observation_count",
    "consecutive_missing_observations",
    "age_since_last_available_s",
    "snr_mean_db",
    "snr_last_db",
    "snr_std_db",
)
"""Ordered feature schema returned by :func:`extract_rolling_csi_features`."""


def _require_generator(rng: np.random.Generator, name: str) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"{name} must be a numpy.random.Generator")


def _finite_vector(
    value: Sequence[float], name: str, length: int = 3
) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain {length} finite values")
    return array


def _readonly(array: np.ndarray, dtype: np.dtype | type | None = None) -> np.ndarray:
    result = np.array(array, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return float(1.0 / (1.0 + np.exp(-value)))
    exponential = float(np.exp(value))
    return float(exponential / (1.0 + exponential))


def _wrap_phase(value: float) -> float:
    return float((value + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True)
class RFSimulationConfig:
    """Numerical and physical constants for the v2 RF abstraction."""

    center_frequency_hz: float = 2.45e9
    subcarrier_spacing_hz: float = 312_500.0
    specular_path_count: int = 6
    diffuse_path_count: int = 18
    wall_reflection_min: float = 0.10
    wall_reflection_max: float = 0.38
    clutter_scatter_scale: float = 0.30
    diffuse_scatter_scale: float = 0.22
    human_scatter_scale: float = 0.62
    blockage_width_scale: float = 1.15
    maximum_blockage_db: float = 22.0
    csi_symbols_per_attempt: int = 4
    ofdm_symbol_duration_s: float = 4.0e-6

    def __post_init__(self) -> None:
        positive = {
            "center_frequency_hz": self.center_frequency_hz,
            "subcarrier_spacing_hz": self.subcarrier_spacing_hz,
            "blockage_width_scale": self.blockage_width_scale,
            "maximum_blockage_db": self.maximum_blockage_db,
            "csi_symbols_per_attempt": self.csi_symbols_per_attempt,
            "ofdm_symbol_duration_s": self.ofdm_symbol_duration_s,
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("specular_path_count", "diffuse_path_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not 0.0 <= self.wall_reflection_min <= self.wall_reflection_max <= 1.0:
            raise ValueError("wall reflection bounds must satisfy 0 <= min <= max <= 1")
        for name in (
            "clutter_scatter_scale",
            "diffuse_scatter_scale",
            "human_scatter_scale",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def subcarrier_frequencies_hz(self) -> np.ndarray:
        frequencies = self.center_frequency_hz + (
            ACTIVE_SUBCARRIER_INDICES.astype(float) * self.subcarrier_spacing_hz
        )
        return _readonly(frequencies, float)


@dataclass(frozen=True)
class RFRoomGeometry:
    """Static RF geometry, intentionally excluding people and target labels."""

    room_id: str
    dimensions_m: tuple[float, float, float]
    tx_position_m: tuple[float, float, float]
    rx_position_m: tuple[float, float, float]
    clutter: tuple[tuple[float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.room_id:
            raise ValueError("room_id must be nonempty")
        dimensions = _finite_vector(self.dimensions_m, "dimensions_m")
        if np.any(dimensions <= 0.0):
            raise ValueError("room dimensions must be positive")
        for name in ("tx_position_m", "rx_position_m"):
            point = _finite_vector(getattr(self, name), name)
            if np.any(point < 0.0) or np.any(point > dimensions):
                raise ValueError(f"{name} must lie inside the room")
        if np.linalg.norm(
            np.asarray(self.tx_position_m) - np.asarray(self.rx_position_m)
        ) <= 0.05:
            raise ValueError("transmitter and receiver must be distinct")
        for index, item in enumerate(self.clutter):
            array = np.asarray(item, dtype=float)
            if array.shape != (4,) or not np.all(np.isfinite(array)):
                raise ValueError(f"clutter[{index}] must be (x, y, z, rcs_m2)")
            if np.any(array[:3] < 0.0) or np.any(array[:3] > dimensions):
                raise ValueError(f"clutter[{index}] lies outside the room")
            if array[3] <= 0.0:
                raise ValueError(f"clutter[{index}] must have positive RCS")

    @classmethod
    def from_scene(cls, scene: object) -> "RFRoomGeometry":
        """Extract only label-independent static fields from a legacy scene.

        ``occupancy``, ``people``, and ``scene_id`` are deliberately ignored.
        The returned object should be constructed once and shared by all paired
        presence conditions belonging to the same physical room realization.
        """

        return cls(
            room_id=str(getattr(scene, "room_id")),
            dimensions_m=(
                float(getattr(scene, "width_m")),
                float(getattr(scene, "length_m")),
                float(getattr(scene, "height_m")),
            ),
            tx_position_m=tuple(float(v) for v in getattr(scene, "tx_position_m")),
            rx_position_m=tuple(float(v) for v in getattr(scene, "rx_position_m")),
            clutter=tuple(
                tuple(float(v) for v in item) for item in getattr(scene, "clutter")
            ),
        )

    @classmethod
    def from_room_mapping(
        cls,
        room: Mapping[str, object],
        clutter: Iterable[Sequence[float]] = (),
    ) -> "RFRoomGeometry":
        """Construct static geometry from a room configuration mapping."""

        try:
            dimensions = room["dimensions_m"]
            tx = room["tx_position_m"]
            rx = room["rx_position_m"]
            room_id = room["id"]
        except KeyError as exc:
            raise ValueError(f"missing room geometry field {exc.args[0]!r}") from exc
        return cls(
            room_id=str(room_id),
            dimensions_m=tuple(float(v) for v in dimensions),  # type: ignore[arg-type]
            tx_position_m=tuple(float(v) for v in tx),  # type: ignore[arg-type]
            rx_position_m=tuple(float(v) for v in rx),  # type: ignore[arg-type]
            clutter=tuple(tuple(float(v) for v in item) for item in clutter),
        )


@dataclass(frozen=True)
class HumanScatterer:
    """Physical state used for smooth human blockage and scattering."""

    position_m: tuple[float, float, float]
    room_dimensions_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rcs_m2: float = 1.0
    body_radius_m: float = 0.28
    body_height_m: float = 1.70
    heading_rad: float = 0.0
    breathing_amplitude_m: float = 0.004
    breathing_frequency_hz: float = 0.24
    motion_phase_rad: float = 0.0

    def __post_init__(self) -> None:
        position = _finite_vector(self.position_m, "position_m")
        dimensions = _finite_vector(
            self.room_dimensions_m, "room_dimensions_m"
        )
        _finite_vector(self.velocity_mps, "velocity_mps")
        if np.any(dimensions <= (0.70, 0.70, 0.0)):
            raise ValueError(
                "room_dimensions_m must exceed the reflection margins"
            )
        if not (
            0.35 <= position[0] <= dimensions[0] - 0.35
            and 0.35 <= position[1] <= dimensions[1] - 0.35
            and 0.0 <= position[2] <= dimensions[2]
        ):
            raise ValueError("initial human position lies outside the room")
        for name in (
            "rcs_m2",
            "body_radius_m",
            "body_height_m",
            "breathing_frequency_hz",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not np.isfinite(self.breathing_amplitude_m)
            or self.breathing_amplitude_m < 0.0
        ):
            raise ValueError("breathing_amplitude_m must be finite and nonnegative")
        for name in ("heading_rad", "motion_phase_rad"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")

    def position_at(self, time_s: float) -> np.ndarray:
        """Return the causal room-reflected position at ``time_s``.

        The horizontal reflection is the same deterministic construction used
        by the thermal renderer.  This prevents the RF scatterer from
        extrapolating through a wall while the thermal body reflects at it.
        """

        if not np.isfinite(time_s) or time_s < 0.0:
            raise ValueError("time_s must be finite and nonnegative")
        position = np.asarray(self.position_m, dtype=float) + (
            time_s * np.asarray(self.velocity_mps, dtype=float)
        )
        dimensions = np.asarray(self.room_dimensions_m, dtype=float)
        for axis, upper in ((0, dimensions[0]), (1, dimensions[1])):
            low = 0.35
            high = upper - 0.35
            if position[axis] < low:
                position[axis] = low + (low - position[axis])
            if position[axis] > high:
                position[axis] = high - (position[axis] - high)
            if not low <= position[axis] <= high:
                raise RuntimeError(
                    "human trajectory crossed more than one room boundary"
                )
        position[2] += self.breathing_amplitude_m * np.sin(
            2.0 * np.pi * self.breathing_frequency_hz * time_s
            + self.motion_phase_rad
        )
        if not 0.0 <= position[2] <= dimensions[2]:
            raise RuntimeError("human vertical motion lies outside the room")
        return position

    @classmethod
    def from_person(
        cls,
        person: object,
        room_dimensions_m: Sequence[float],
    ) -> "HumanScatterer":
        """Convert a legacy geometry ``Person`` without using its class label."""

        velocity = tuple(float(v) for v in getattr(person, "velocity_mps"))
        return cls(
            position_m=tuple(float(v) for v in getattr(person, "position_m")),
            room_dimensions_m=tuple(float(v) for v in room_dimensions_m),
            velocity_mps=velocity,
            rcs_m2=float(getattr(person, "rcs_m2")),
            heading_rad=float(np.arctan2(velocity[1], velocity[0])),
        )


@dataclass(frozen=True)
class StaticRFEnvironment:
    """Immutable, label-independent, temporally persistent room response."""

    geometry: RFRoomGeometry
    config: RFSimulationConfig
    subcarrier_indices: np.ndarray
    frequencies_hz: np.ndarray
    static_path_delays_s: np.ndarray
    static_path_amplitudes: np.ndarray
    direct_response: np.ndarray
    static_response: np.ndarray
    reference_power_linear: float

    def __post_init__(self) -> None:
        carrier_count = len(ACTIVE_SUBCARRIER_INDICES)
        arrays = {
            "subcarrier_indices": (self.subcarrier_indices, (carrier_count,)),
            "frequencies_hz": (self.frequencies_hz, (carrier_count,)),
            "static_path_delays_s": (self.static_path_delays_s, None),
            "static_path_amplitudes": (self.static_path_amplitudes, None),
            "direct_response": (self.direct_response, (carrier_count,)),
            "static_response": (self.static_response, (carrier_count,)),
        }
        for name, (array, shape) in arrays.items():
            value = np.asarray(array)
            if shape is not None and value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains non-finite values")
        if self.static_path_delays_s.ndim != 1:
            raise ValueError("static_path_delays_s must be one-dimensional")
        if self.static_path_amplitudes.shape != self.static_path_delays_s.shape:
            raise ValueError("static path delays and amplitudes must align")
        if np.any(self.static_path_delays_s <= 0.0):
            raise ValueError("all static path delays must be positive")
        if (
            not np.isfinite(self.reference_power_linear)
            or self.reference_power_linear <= 0.0
        ):
            raise ValueError("reference_power_linear must be finite and positive")
        for name in arrays:
            np.asarray(getattr(self, name)).setflags(write=False)


@dataclass(frozen=True)
class ChannelSnapshot:
    """Absolute-scale frequency response at one causal time instant."""

    time_s: float
    frequency_response: np.ndarray
    static_component: np.ndarray
    human_scattering_component: np.ndarray
    blockage_db: float
    received_power_linear: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.time_s) or self.time_s < 0.0:
            raise ValueError("time_s must be finite and nonnegative")
        expected_shape = (len(ACTIVE_SUBCARRIER_INDICES),)
        for name in (
            "frequency_response",
            "static_component",
            "human_scattering_component",
        ):
            array = np.asarray(getattr(self, name))
            if array.shape != expected_shape or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite with shape {expected_shape}")
            array.setflags(write=False)
        if not np.isfinite(self.blockage_db) or self.blockage_db < 0.0:
            raise ValueError("blockage_db must be finite and nonnegative")
        if (
            not np.isfinite(self.received_power_linear)
            or self.received_power_linear <= 0.0
        ):
            raise ValueError("received_power_linear must be finite and positive")


@dataclass(frozen=True)
class LinkProfile:
    """Receiver/link profile with causal shadowing and packet parameters."""

    profile_id: str
    mean_snr_db: float
    snr_jitter_db: float
    external_loss_probability: float
    dynamic: bool = False
    shadow_coherence_time_s: float = 2.5
    cfo_std_hz: float = 28.0
    timing_slope_std_rad: float = 0.035
    synchronization_threshold_db: float = 0.0
    synchronization_scale_db: float = 1.25
    decoder_waterfall_db: float = 1.5
    decoder_waterfall_scale_db: float = 1.1
    coded_block_bits: float = 384.0

    def __post_init__(self) -> None:
        if not self.profile_id:
            raise ValueError("profile_id must be nonempty")
        finite = (
            "mean_snr_db",
            "snr_jitter_db",
            "external_loss_probability",
            "shadow_coherence_time_s",
            "cfo_std_hz",
            "timing_slope_std_rad",
            "synchronization_threshold_db",
            "synchronization_scale_db",
            "decoder_waterfall_db",
            "decoder_waterfall_scale_db",
            "coded_block_bits",
        )
        for name in finite:
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.snr_jitter_db < 0.0:
            raise ValueError("snr_jitter_db must be nonnegative")
        if not 0.0 <= self.external_loss_probability < 1.0:
            raise ValueError("external_loss_probability must be in [0, 1)")
        for name in (
            "shadow_coherence_time_s",
            "synchronization_scale_db",
            "decoder_waterfall_scale_db",
            "coded_block_bits",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.cfo_std_hz < 0.0 or self.timing_slope_std_rad < 0.0:
            raise ValueError("CFO and timing-slope standard deviations cannot be negative")

    @classmethod
    def from_mapping(cls, profile: Mapping[str, object]) -> "LinkProfile":
        """Read either the repository profile schema or the explicit v2 schema."""

        dynamic = bool(profile.get("dynamic", False))
        try:
            profile_id_value = (
                profile["profile_id"]
                if "profile_id" in profile
                else profile["id"]
            )
            snr_value = (
                profile["mean_snr_db"]
                if "mean_snr_db" in profile
                else profile["snr_db"]
            )
            loss_value = (
                profile["external_loss_probability"]
                if "external_loss_probability" in profile
                else profile["external_loss"]
            )
            profile_id = str(profile_id_value)
            mean_snr_db = float(snr_value)
            jitter = float(profile["snr_jitter_db"])
            external_loss = float(loss_value)
        except KeyError as exc:
            raise ValueError(f"missing link-profile field {exc.args[0]!r}") from exc
        default_coherence = 0.55 if dynamic else 2.5
        return cls(
            profile_id=profile_id,
            mean_snr_db=mean_snr_db,
            snr_jitter_db=jitter,
            external_loss_probability=external_loss,
            dynamic=dynamic,
            shadow_coherence_time_s=float(
                profile.get("shadow_coherence_time_s", default_coherence)
            ),
            cfo_std_hz=float(profile.get("cfo_std_hz", 42.0 if dynamic else 28.0)),
            timing_slope_std_rad=float(
                profile.get("timing_slope_std_rad", 0.055 if dynamic else 0.035)
            ),
            synchronization_threshold_db=float(
                profile.get("synchronization_threshold_db", 0.0)
            ),
            synchronization_scale_db=float(
                profile.get("synchronization_scale_db", 1.25)
            ),
            decoder_waterfall_db=float(profile.get("decoder_waterfall_db", 1.5)),
            decoder_waterfall_scale_db=float(
                profile.get("decoder_waterfall_scale_db", 1.1)
            ),
            coded_block_bits=float(profile.get("coded_block_bits", 384.0)),
        )


def _coerce_profile(profile: LinkProfile | Mapping[str, object]) -> LinkProfile:
    if isinstance(profile, LinkProfile):
        return profile
    if not isinstance(profile, Mapping):
        raise TypeError("profile must be a LinkProfile or mapping")
    return LinkProfile.from_mapping(profile)


@dataclass(frozen=True)
class ReceiverState:
    """Causal nuisance and shadowing state carried between observations."""

    timestamp_s: float
    shadowing_db: float
    common_phase_rad: float
    frequency_offset_hz: float
    timing_slope_rad: float

    def __post_init__(self) -> None:
        for name in (
            "timestamp_s",
            "shadowing_db",
            "common_phase_rad",
            "frequency_offset_hz",
            "timing_slope_rad",
        ):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.timestamp_s < 0.0:
            raise ValueError("timestamp_s must be nonnegative")


@dataclass(frozen=True)
class CSIObservation:
    """Noisy CSI available after causal preamble synchronization."""

    timestamp_s: float
    estimates: np.ndarray | None
    available: bool
    synchronization_probability: float
    true_snr_db: float
    snr_estimate_db: float | None
    subcarrier_spacing_hz: float
    state: ReceiverState

    def __post_init__(self) -> None:
        if not np.isfinite(self.timestamp_s) or self.timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        if self.state.timestamp_s != self.timestamp_s:
            raise ValueError("observation and receiver-state timestamps must match")
        if not 0.0 <= self.synchronization_probability <= 1.0:
            raise ValueError("synchronization_probability must be in [0, 1]")
        if not np.isfinite(self.true_snr_db):
            raise ValueError("true_snr_db must be finite")
        if (
            not np.isfinite(self.subcarrier_spacing_hz)
            or self.subcarrier_spacing_hz <= 0.0
        ):
            raise ValueError("subcarrier_spacing_hz must be finite and positive")
        if self.available:
            if self.estimates is None:
                raise ValueError("available CSI requires estimates")
            estimates = np.asarray(self.estimates)
            if estimates.ndim != 2:
                raise ValueError("CSI estimates must have shape (symbols, 52)")
            expected = (estimates.shape[0], len(ACTIVE_SUBCARRIER_INDICES))
            if estimates.shape != expected:
                raise ValueError("CSI estimates must have shape (symbols, 52)")
            if estimates.shape[0] < 2 or not np.all(np.isfinite(estimates)):
                raise ValueError("CSI estimates require at least two finite symbols")
            estimates.setflags(write=False)
            if self.snr_estimate_db is None or not np.isfinite(self.snr_estimate_db):
                raise ValueError("available CSI requires a finite SNR estimate")
        elif self.estimates is not None or self.snr_estimate_db is not None:
            raise ValueError("unavailable CSI must not expose estimates or an SNR estimate")


@dataclass(frozen=True)
class PacketRandomDraws:
    """Shared draws for fair, monotone comparisons of paired packet lengths."""

    external_loss_uniform: float
    decode_uniform: float

    def __post_init__(self) -> None:
        for name in ("external_loss_uniform", "decode_uniform"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")


@dataclass(frozen=True)
class PacketAttempt:
    """Packet and CSI outcome for one reporting attempt."""

    total_packet_bits: int
    observation: CSIObservation
    packet_success: bool
    payload_available: bool
    external_loss: bool
    decode_failure_probability: float
    marginal_failure_probability: float
    failure_reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.total_packet_bits, int) or self.total_packet_bits <= 0:
            raise ValueError("total_packet_bits must be a positive integer")
        for name in ("decode_failure_probability", "marginal_failure_probability"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.payload_available != self.packet_success:
            raise ValueError("payload availability must equal packet success")
        valid_reasons = {"none", "synchronization", "external_loss", "decode"}
        if self.failure_reason not in valid_reasons:
            raise ValueError(f"failure_reason must be one of {sorted(valid_reasons)}")
        if self.packet_success != (self.failure_reason == "none"):
            raise ValueError("packet success and failure reason are inconsistent")


def _path_response(
    frequencies_hz: np.ndarray,
    delays_s: np.ndarray,
    amplitudes: np.ndarray,
) -> np.ndarray:
    return np.sum(
        amplitudes[:, None]
        * np.exp(-2j * np.pi * delays_s[:, None] * frequencies_hz[None, :]),
        axis=0,
    )


def build_static_environment(
    geometry: RFRoomGeometry,
    rng: np.random.Generator,
    config: RFSimulationConfig | None = None,
) -> StaticRFEnvironment:
    """Generate one persistent RF environment without any presence input.

    The caller should invoke this once per static room realization and reuse the
    returned environment for absent and present examples.  Supplying the same
    geometry and identically initialized RNG reproduces the same environment.
    """

    if not isinstance(geometry, RFRoomGeometry):
        raise TypeError("geometry must be an RFRoomGeometry")
    _require_generator(rng, "rng")
    cfg = RFSimulationConfig() if config is None else config
    if not isinstance(cfg, RFSimulationConfig):
        raise TypeError("config must be an RFSimulationConfig")

    tx = np.asarray(geometry.tx_position_m, dtype=float)
    rx = np.asarray(geometry.rx_position_m, dtype=float)
    direct_distance = float(np.linalg.norm(rx - tx))
    wavelength = SPEED_OF_LIGHT_MPS / cfg.center_frequency_hz
    direct_amplitude = wavelength / (4.0 * np.pi * direct_distance)

    distances: list[float] = [direct_distance]
    amplitudes: list[complex] = [complex(direct_amplitude)]
    room_diagonal = float(np.linalg.norm(np.asarray(geometry.dimensions_m)))

    # Stable image-like room paths.  Random draws represent fixed materials and
    # geometry uncertainty, not per-window fading.
    for _ in range(cfg.specular_path_count):
        excess = float(rng.uniform(0.45, max(0.55, 1.35 * room_diagonal)))
        distance = direct_distance + excess
        reflection = float(
            rng.uniform(cfg.wall_reflection_min, cfg.wall_reflection_max)
        )
        amplitude = (
            direct_amplitude
            * reflection
            * (direct_distance / distance)
            * np.exp(1j * rng.uniform(-np.pi, np.pi))
        )
        distances.append(distance)
        amplitudes.append(complex(amplitude))

    # Fixed clutter contributes bistatic paths.  Its coordinates and RCS are
    # static inputs and therefore shared by both presence conditions.
    for x, y, z, rcs_m2 in geometry.clutter:
        point = np.asarray((x, y, z), dtype=float)
        distance_tx = max(float(np.linalg.norm(point - tx)), 0.15)
        distance_rx = max(float(np.linalg.norm(rx - point)), 0.15)
        distance = distance_tx + distance_rx
        relative = (
            cfg.clutter_scatter_scale
            * np.sqrt(rcs_m2)
            * direct_distance
            / (distance_tx * distance_rx)
        )
        amplitude = (
            direct_amplitude
            * relative
            * np.exp(1j * rng.uniform(-np.pi, np.pi))
        )
        distances.append(distance)
        amplitudes.append(complex(amplitude))

    # A fixed diffuse tail avoids independent white "multipath" redraws.
    for _ in range(cfg.diffuse_path_count):
        excess = float(rng.uniform(0.25, max(0.35, 1.8 * room_diagonal)))
        distance = direct_distance + excess
        decay = np.exp(-excess / max(0.45 * room_diagonal, 0.5))
        amplitude = (
            direct_amplitude
            * cfg.diffuse_scatter_scale
            * decay
            * float(rng.lognormal(mean=-0.25, sigma=0.35))
            / np.sqrt(max(cfg.diffuse_path_count, 1))
            * np.exp(1j * rng.uniform(-np.pi, np.pi))
        )
        distances.append(distance)
        amplitudes.append(complex(amplitude))

    frequencies = cfg.subcarrier_frequencies_hz
    delays = np.asarray(distances, dtype=float) / SPEED_OF_LIGHT_MPS
    complex_amplitudes = np.asarray(amplitudes, dtype=np.complex128)
    direct_response = _path_response(
        frequencies, delays[:1], complex_amplitudes[:1]
    )
    static_response = _path_response(frequencies, delays, complex_amplitudes)
    reference_power = float(np.mean(np.abs(static_response) ** 2))
    if not np.isfinite(reference_power) or reference_power <= 1e-24:
        raise RuntimeError("static environment has degenerate reference power")

    return StaticRFEnvironment(
        geometry=geometry,
        config=cfg,
        subcarrier_indices=_readonly(ACTIVE_SUBCARRIER_INDICES, np.int16),
        frequencies_hz=frequencies,
        static_path_delays_s=_readonly(delays, float),
        static_path_amplitudes=_readonly(complex_amplitudes, np.complex128),
        direct_response=_readonly(direct_response, np.complex128),
        static_response=_readonly(static_response, np.complex128),
        reference_power_linear=reference_power,
    )


def _distance_to_segment(
    point: np.ndarray, start: np.ndarray, end: np.ndarray
) -> tuple[float, float]:
    segment = end - start
    length_squared = float(np.dot(segment, segment))
    projection = float(np.dot(point - start, segment) / length_squared)
    closest = start + np.clip(projection, 0.0, 1.0) * segment
    return float(np.linalg.norm(point - closest)), projection


def _smooth_gate(value: float, center: float, width: float) -> float:
    return _sigmoid((value - center) / width)


def _human_blockage_db(
    environment: StaticRFEnvironment,
    humans: Sequence[HumanScatterer],
    time_s: float,
) -> float:
    tx = np.asarray(environment.geometry.tx_position_m, dtype=float)
    rx = np.asarray(environment.geometry.rx_position_m, dtype=float)
    contributions = []
    for human in humans:
        position = human.position_at(time_s)
        distance, projection = _distance_to_segment(position, tx, rx)
        width = environment.config.blockage_width_scale * human.body_radius_m
        radial_weight = np.exp(-0.5 * (distance / max(width, 1e-4)) ** 2)
        # Differentiable gates prevent discontinuities as a person passes the
        # transmitter or receiver endpoints.
        segment_gate = _smooth_gate(projection, 0.03, 0.025) * _smooth_gate(
            0.97 - projection, 0.0, 0.025
        )
        height_gate = np.exp(
            -0.5
            * (
                (position[2] - 0.5 * (tx[2] + rx[2]))
                / max(0.48 * human.body_height_m, 0.25)
            )
            ** 2
        )
        contributions.append(11.0 * radial_weight * segment_gate * height_gate)
    return float(
        np.clip(
            np.sum(contributions),
            0.0,
            environment.config.maximum_blockage_db,
        )
    )


def _human_scattering_response(
    environment: StaticRFEnvironment,
    humans: Sequence[HumanScatterer],
    time_s: float,
) -> np.ndarray:
    frequencies = environment.frequencies_hz
    tx = np.asarray(environment.geometry.tx_position_m, dtype=float)
    rx = np.asarray(environment.geometry.rx_position_m, dtype=float)
    direct_distance = float(np.linalg.norm(rx - tx))
    direct_amplitude = (
        SPEED_OF_LIGHT_MPS
        / environment.config.center_frequency_hz
        / (4.0 * np.pi * direct_distance)
    )
    response = np.zeros(len(frequencies), dtype=np.complex128)

    for human in humans:
        center = human.position_at(time_s)
        lateral = np.asarray(
            (-np.sin(human.heading_rad), np.cos(human.heading_rad), 0.0),
            dtype=float,
        )
        # A small deterministic body constellation produces coherent
        # frequency selectivity and micro-motion without label-conditioned noise.
        offsets = (
            np.asarray((0.0, 0.0, 0.0)),
            0.55 * human.body_height_m * np.asarray((0.0, 0.0, 1.0)),
            0.65 * human.body_radius_m * lateral
            + 0.20 * human.body_height_m * np.asarray((0.0, 0.0, 1.0)),
            -0.65 * human.body_radius_m * lateral
            + 0.20 * human.body_height_m * np.asarray((0.0, 0.0, 1.0)),
        )
        rcs_fractions = (0.54, 0.16, 0.15, 0.15)
        material_phases = (0.0, 0.63, -0.91, 1.37)
        for offset, fraction, material_phase in zip(
            offsets, rcs_fractions, material_phases
        ):
            point = center + offset
            distance_tx = max(float(np.linalg.norm(point - tx)), 0.15)
            distance_rx = max(float(np.linalg.norm(rx - point)), 0.15)
            path_distance = distance_tx + distance_rx
            relative_amplitude = (
                environment.config.human_scatter_scale
                * np.sqrt(human.rcs_m2 * fraction)
                * direct_distance
                / (distance_tx * distance_rx)
            )
            response += (
                direct_amplitude
                * relative_amplitude
                * np.exp(1j * material_phase)
                * np.exp(
                    -2j
                    * np.pi
                    * frequencies
                    * path_distance
                    / SPEED_OF_LIGHT_MPS
                )
            )
    return response


def channel_at(
    environment: StaticRFEnvironment,
    humans: Sequence[HumanScatterer],
    time_s: float,
) -> ChannelSnapshot:
    """Evaluate the absolute-scale channel using only physical state at ``time_s``."""

    if not isinstance(environment, StaticRFEnvironment):
        raise TypeError("environment must be a StaticRFEnvironment")
    if not np.isfinite(time_s) or time_s < 0.0:
        raise ValueError("time_s must be finite and nonnegative")
    people = tuple(humans)
    if any(not isinstance(person, HumanScatterer) for person in people):
        raise TypeError("humans must contain only HumanScatterer objects")

    blockage_db = _human_blockage_db(environment, people, float(time_s))
    direct_scale = 10.0 ** (-blockage_db / 20.0)
    blocked_static = environment.static_response + (
        direct_scale - 1.0
    ) * environment.direct_response
    human_response = _human_scattering_response(environment, people, float(time_s))
    response = blocked_static + human_response
    received_power = float(np.mean(np.abs(response) ** 2))
    if not np.isfinite(received_power) or received_power <= 1e-24:
        raise RuntimeError("channel evaluation produced degenerate received power")
    # Deliberately no response /= sqrt(mean(abs(response)**2)).
    return ChannelSnapshot(
        time_s=float(time_s),
        frequency_response=_readonly(response, np.complex128),
        static_component=_readonly(blocked_static, np.complex128),
        human_scattering_component=_readonly(human_response, np.complex128),
        blockage_db=blockage_db,
        received_power_linear=received_power,
    )


def _advance_receiver_state(
    profile: LinkProfile,
    timestamp_s: float,
    rng: np.random.Generator,
    previous_state: ReceiverState | None,
) -> ReceiverState:
    _require_generator(rng, "rng")
    if not np.isfinite(timestamp_s) or timestamp_s < 0.0:
        raise ValueError("timestamp_s must be finite and nonnegative")

    if previous_state is None:
        return ReceiverState(
            timestamp_s=float(timestamp_s),
            shadowing_db=float(rng.normal(0.0, profile.snr_jitter_db)),
            common_phase_rad=float(rng.uniform(-np.pi, np.pi)),
            frequency_offset_hz=float(rng.normal(0.0, profile.cfo_std_hz)),
            timing_slope_rad=float(
                rng.normal(0.0, profile.timing_slope_std_rad)
            ),
        )
    if not isinstance(previous_state, ReceiverState):
        raise TypeError("previous_state must be a ReceiverState or None")
    if timestamp_s < previous_state.timestamp_s:
        raise ValueError("receiver state cannot advance backward in time")
    delta_s = float(timestamp_s - previous_state.timestamp_s)
    if delta_s == 0.0:
        return ReceiverState(
            timestamp_s=float(timestamp_s),
            shadowing_db=previous_state.shadowing_db,
            common_phase_rad=previous_state.common_phase_rad,
            frequency_offset_hz=previous_state.frequency_offset_hz,
            timing_slope_rad=previous_state.timing_slope_rad,
        )

    correlation = float(
        np.exp(-delta_s / max(profile.shadow_coherence_time_s, 1e-9))
    )
    innovation_scale = np.sqrt(max(1.0 - correlation**2, 0.0))
    shadowing = (
        correlation * previous_state.shadowing_db
        + innovation_scale * rng.normal(0.0, profile.snr_jitter_db)
    )
    cfo = (
        correlation * previous_state.frequency_offset_hz
        + innovation_scale * rng.normal(0.0, profile.cfo_std_hz)
    )
    timing_slope = (
        correlation * previous_state.timing_slope_rad
        + innovation_scale * rng.normal(0.0, profile.timing_slope_std_rad)
    )
    phase_noise_std = 0.035 if profile.dynamic else 0.015
    common_phase = _wrap_phase(
        previous_state.common_phase_rad
        + 2.0 * np.pi * previous_state.frequency_offset_hz * delta_s
        + float(rng.normal(0.0, phase_noise_std * np.sqrt(delta_s)))
    )
    return ReceiverState(
        timestamp_s=float(timestamp_s),
        shadowing_db=float(shadowing),
        common_phase_rad=common_phase,
        frequency_offset_hz=float(cfo),
        timing_slope_rad=float(timing_slope),
    )


def _align_csi_symbols(estimates: np.ndarray) -> np.ndarray:
    values = np.asarray(estimates, dtype=np.complex128)
    reference = values[0]
    aligned = np.empty_like(values)
    aligned[0] = reference
    for index in range(1, len(values)):
        rotation = np.angle(np.vdot(reference, values[index]))
        aligned[index] = values[index] * np.exp(-1j * rotation)
    return aligned


def _estimate_snr_db(estimates: np.ndarray) -> float:
    aligned = _align_csi_symbols(estimates)
    noise_power = float(np.mean(np.abs(np.diff(aligned, axis=0)) ** 2) / 2.0)
    total_power = float(np.mean(np.abs(aligned) ** 2))
    signal_power = max(total_power - noise_power, 1e-24)
    return float(10.0 * np.log10(signal_power / max(noise_power, 1e-24)))


def observe_csi(
    snapshot: ChannelSnapshot,
    environment: StaticRFEnvironment,
    profile: LinkProfile | Mapping[str, object],
    rng: np.random.Generator,
    previous_state: ReceiverState | None = None,
) -> CSIObservation:
    """Generate one causal noisy CSI observation and updated receiver state.

    The returned state's timestamp equals ``snapshot.time_s`` and can be passed
    as ``previous_state`` for the next observation.  No future channel sample is
    inspected.  Noise is calibrated to the environment's fixed unoccupied
    reference power, so body blockage changes effective SNR rather than being
    cancelled by per-window normalization.
    """

    if not isinstance(snapshot, ChannelSnapshot):
        raise TypeError("snapshot must be a ChannelSnapshot")
    if not isinstance(environment, StaticRFEnvironment):
        raise TypeError("environment must be a StaticRFEnvironment")
    _require_generator(rng, "rng")
    link = _coerce_profile(profile)
    state = _advance_receiver_state(
        link, snapshot.time_s, rng, previous_state
    )
    nominal_snr_db = link.mean_snr_db + state.shadowing_db
    nominal_snr_linear = 10.0 ** (nominal_snr_db / 10.0)
    noise_power = environment.reference_power_linear / max(
        nominal_snr_linear, 1e-12
    )
    true_snr_db = float(
        10.0
        * np.log10(snapshot.received_power_linear / max(noise_power, 1e-24))
    )
    synchronization_probability = _sigmoid(
        (true_snr_db - link.synchronization_threshold_db)
        / link.synchronization_scale_db
    )

    symbol_count = environment.config.csi_symbols_per_attempt
    carrier_phase = (
        state.common_phase_rad
        + state.timing_slope_rad
        * environment.subcarrier_indices.astype(float)
    )
    noise_sigma = np.sqrt(noise_power / 2.0)
    estimates = np.empty(
        (symbol_count, len(ACTIVE_SUBCARRIER_INDICES)), dtype=np.complex128
    )
    for symbol_index in range(symbol_count):
        cfo_phase = (
            2.0
            * np.pi
            * state.frequency_offset_hz
            * environment.config.ofdm_symbol_duration_s
            * symbol_index
        )
        noise = noise_sigma * (
            rng.normal(size=len(ACTIVE_SUBCARRIER_INDICES))
            + 1j * rng.normal(size=len(ACTIVE_SUBCARRIER_INDICES))
        )
        estimates[symbol_index] = (
            snapshot.frequency_response * np.exp(1j * (carrier_phase + cfo_phase))
            + noise
        )

    synchronized = bool(rng.random() < synchronization_probability)
    if synchronized:
        estimates_out: np.ndarray | None = _readonly(estimates, np.complex128)
        snr_estimate: float | None = _estimate_snr_db(estimates)
    else:
        estimates_out = None
        snr_estimate = None
    return CSIObservation(
        timestamp_s=snapshot.time_s,
        estimates=estimates_out,
        available=synchronized,
        synchronization_probability=synchronization_probability,
        true_snr_db=true_snr_db,
        snr_estimate_db=snr_estimate,
        subcarrier_spacing_hz=environment.config.subcarrier_spacing_hz,
        state=state,
    )


def draw_packet_randomness(rng: np.random.Generator) -> PacketRandomDraws:
    """Draw reusable external-loss and decoding uniforms."""

    _require_generator(rng, "rng")
    return PacketRandomDraws(
        external_loss_uniform=float(rng.random()),
        decode_uniform=float(rng.random()),
    )


def _decode_failure_probability(
    snr_db: float,
    total_packet_bits: int,
    profile: LinkProfile,
) -> float:
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite")
    if not isinstance(total_packet_bits, int) or total_packet_bits <= 0:
        raise ValueError("total_packet_bits must be a positive integer")
    block_failure = _sigmoid(
        (profile.decoder_waterfall_db - snr_db)
        / profile.decoder_waterfall_scale_db
    )
    # A continuous effective-block exponent is strictly nondecreasing in packet
    # length and avoids treating every uncoded bit error as independent.
    effective_blocks = total_packet_bits / profile.coded_block_bits
    probability = -np.expm1(
        effective_blocks * np.log1p(-min(block_failure, 1.0 - 1e-15))
    )
    return float(np.clip(probability, 0.0, 1.0))


def packet_failure_probability(
    snr_db: float,
    total_packet_bits: int,
    profile: LinkProfile | Mapping[str, object],
) -> float:
    """Return marginal packet-failure probability at a specified true SNR.

    This includes synchronization, independent external loss, and residual
    decoder failure.  For fixed SNR and profile it is nondecreasing in
    ``total_packet_bits``.
    """

    link = _coerce_profile(profile)
    synchronization_probability = _sigmoid(
        (snr_db - link.synchronization_threshold_db)
        / link.synchronization_scale_db
    )
    decode_failure = _decode_failure_probability(
        snr_db, total_packet_bits, link
    )
    success_probability = (
        synchronization_probability
        * (1.0 - link.external_loss_probability)
        * (1.0 - decode_failure)
    )
    return float(np.clip(1.0 - success_probability, 0.0, 1.0))


def simulate_packet_attempt(
    observation: CSIObservation,
    profile: LinkProfile | Mapping[str, object],
    total_packet_bits: int,
    *,
    rng: np.random.Generator | None = None,
    draws: PacketRandomDraws | None = None,
) -> PacketAttempt:
    """Simulate payload delivery for an already observed CSI preamble.

    Exactly one of ``rng`` or ``draws`` must be supplied.  Reuse one
    :class:`PacketRandomDraws` instance with the same observation to compare
    payload sizes.  Under that coupling, a decode failure at a shorter length
    remains a failure at every longer length.
    """

    if not isinstance(observation, CSIObservation):
        raise TypeError("observation must be a CSIObservation")
    link = _coerce_profile(profile)
    if (rng is None) == (draws is None):
        raise ValueError("supply exactly one of rng or draws")
    if rng is not None:
        draws = draw_packet_randomness(rng)
    if not isinstance(draws, PacketRandomDraws):
        raise TypeError("draws must be PacketRandomDraws")
    decode_failure = _decode_failure_probability(
        observation.true_snr_db, total_packet_bits, link
    )
    external_loss = bool(
        draws.external_loss_uniform < link.external_loss_probability
    )
    decode_failed = bool(draws.decode_uniform < decode_failure)
    if not observation.available:
        failure_reason = "synchronization"
    elif external_loss:
        failure_reason = "external_loss"
    elif decode_failed:
        failure_reason = "decode"
    else:
        failure_reason = "none"
    packet_success = failure_reason == "none"
    marginal_failure = packet_failure_probability(
        observation.true_snr_db, total_packet_bits, link
    )
    return PacketAttempt(
        total_packet_bits=total_packet_bits,
        observation=observation,
        packet_success=packet_success,
        payload_available=packet_success,
        external_loss=external_loss,
        decode_failure_probability=decode_failure,
        marginal_failure_probability=marginal_failure,
        failure_reason=failure_reason,
    )


def _collapse_observation(observation: CSIObservation) -> np.ndarray:
    if not observation.available or observation.estimates is None:
        raise ValueError("cannot collapse unavailable CSI")
    aligned = _align_csi_symbols(observation.estimates)
    return np.mean(aligned, axis=0)


def _sanitize_phase(response: np.ndarray) -> np.ndarray:
    """Remove packet-common phase and linear timing slope, preserving magnitude."""

    values = np.asarray(response, dtype=np.complex128)
    phase = np.unwrap(np.angle(values))
    magnitude = np.abs(values)
    weights = np.maximum(magnitude**2, np.max(magnitude**2) * 1e-5)
    design = np.column_stack(
        (np.ones(len(ACTIVE_SUBCARRIER_INDICES)), ACTIVE_SUBCARRIER_INDICES)
    )
    weighted_design = design * np.sqrt(weights)[:, None]
    weighted_phase = phase * np.sqrt(weights)
    coefficients = np.linalg.lstsq(
        weighted_design, weighted_phase, rcond=None
    )[0]
    residual_phase = phase - design @ coefficients
    return magnitude * np.exp(1j * residual_phase)


def _delay_proxies(response: np.ndarray, spacing_hz: float) -> tuple[float, float]:
    spectrum = np.zeros(64, dtype=np.complex128)
    spectrum[ACTIVE_SUBCARRIER_INDICES % 64] = response
    impulse = np.fft.ifft(spectrum)
    power = np.abs(impulse) ** 2
    total = float(np.sum(power))
    if total <= 1e-30:
        return 0.0, 0.0
    weights = power / total
    peak = int(np.argmax(power))
    tap_indices = np.arange(64)
    cyclic_offsets = (tap_indices - peak + 32) % 64 - 32
    delay_seconds = cyclic_offsets / (64.0 * spacing_hz)
    mean_delay = float(np.sum(weights * delay_seconds))
    rms_delay = float(
        np.sqrt(np.sum(weights * (delay_seconds - mean_delay) ** 2))
    )
    return 1e9 * rms_delay, float(np.max(weights))


def extract_rolling_csi_features(
    observations: Sequence[CSIObservation],
    *,
    max_history: int | None = None,
    missing_snr_db: float = -30.0,
) -> np.ndarray:
    """Extract finite causal features from a rolling CSI history.

    Only the supplied current and past observations are used.  Absolute power
    features are computed before phase sanitation and are never centered by the
    current window.  Phase sanitation removes packet-common phase and linear
    timing slope before temporal variation and covariance proxies are formed.
    """

    if not observations:
        raise ValueError("at least one CSI observation is required")
    if max_history is not None:
        if not isinstance(max_history, int) or max_history <= 0:
            raise ValueError("max_history must be a positive integer or None")
        selected = tuple(observations[-max_history:])
    else:
        selected = tuple(observations)
    if any(not isinstance(item, CSIObservation) for item in selected):
        raise TypeError("observations must contain only CSIObservation objects")
    timestamps = np.asarray([item.timestamp_s for item in selected], dtype=float)
    if np.any(np.diff(timestamps) < 0.0):
        raise ValueError("observations must be ordered causally by timestamp")
    if not np.isfinite(missing_snr_db):
        raise ValueError("missing_snr_db must be finite")

    available = [item for item in selected if item.available]
    availability_fraction = len(available) / len(selected)
    consecutive_missing = 0
    for item in reversed(selected):
        if item.available:
            break
        consecutive_missing += 1
    if available:
        age_since_available = selected[-1].timestamp_s - available[-1].timestamp_s
    else:
        age_since_available = selected[-1].timestamp_s - selected[0].timestamp_s

    if not available:
        values = np.asarray(
            (
                -120.0,
                0.0,
                -120.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -120.0,
                -120.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                availability_fraction,
                0.0,
                float(consecutive_missing),
                float(age_since_available),
                missing_snr_db,
                missing_snr_db,
                0.0,
            ),
            dtype=np.float32,
        )
        return values

    collapsed = [_collapse_observation(item) for item in available]
    sanitized = [_sanitize_phase(item) for item in collapsed]
    collapsed_array = np.asarray(collapsed, dtype=np.complex128)
    sanitized_array = np.asarray(sanitized, dtype=np.complex128)
    powers_db = 10.0 * np.log10(
        np.maximum(np.mean(np.abs(collapsed_array) ** 2, axis=1), 1e-24)
    )
    magnitudes_db = 20.0 * np.log10(
        np.maximum(np.abs(collapsed_array), 1e-12)
    )
    selectivity = np.std(magnitudes_db, axis=1)
    frequency_iqr = np.percentile(magnitudes_db, 75, axis=1) - np.percentile(
        magnitudes_db, 25, axis=1
    )
    adjacent_numerator = np.abs(
        np.sum(
            sanitized_array[:, 1:] * np.conj(sanitized_array[:, :-1]), axis=1
        )
    )
    adjacent_denominator = np.sqrt(
        np.sum(np.abs(sanitized_array[:, 1:]) ** 2, axis=1)
        * np.sum(np.abs(sanitized_array[:, :-1]) ** 2, axis=1)
    )
    adjacent_coherence = adjacent_numerator / np.maximum(
        adjacent_denominator, 1e-24
    )
    phase_unit = sanitized_array / np.maximum(
        np.abs(sanitized_array), 1e-24
    )
    circular_variance = 1.0 - np.abs(np.mean(phase_unit, axis=1))

    if len(available) >= 2:
        magnitude_change = np.mean(np.abs(np.diff(magnitudes_db, axis=0)), axis=1)
        relative_phase = np.angle(
            sanitized_array[1:] * np.conj(sanitized_array[:-1])
        )
        phase_change = np.mean(np.abs(relative_phase), axis=1)
        complex_difference = np.diff(sanitized_array, axis=0)
        pair_power = 0.5 * (
            np.mean(np.abs(sanitized_array[1:]) ** 2, axis=1)
            + np.mean(np.abs(sanitized_array[:-1]) ** 2, axis=1)
        )
        change_power = np.mean(np.abs(complex_difference) ** 2, axis=1)
        complex_change_ratio = float(
            np.mean(change_power / np.maximum(pair_power, 1e-24))
        )
        temporal_change_power_db = float(
            10.0 * np.log10(max(float(np.mean(change_power)), 1e-24))
        )
        temporal_magnitude_change = float(np.mean(magnitude_change))
        temporal_phase_change = float(np.mean(phase_change))

        centered = sanitized_array - np.mean(sanitized_array, axis=0, keepdims=True)
        gram = centered @ np.conj(centered.T) / sanitized_array.shape[1]
        eigenvalues = np.maximum(np.linalg.eigvalsh(gram).real, 0.0)
        covariance_trace = float(np.sum(eigenvalues))
        if covariance_trace > 1e-24:
            normalized_eigenvalues = eigenvalues / covariance_trace
            positive = normalized_eigenvalues[normalized_eigenvalues > 1e-15]
            dominant_fraction = float(np.max(normalized_eigenvalues))
            effective_rank = float(
                np.exp(-np.sum(positive * np.log(positive)))
            )
            lag_numerator = np.abs(
                np.sum(centered[:, 1:] * np.conj(centered[:, :-1]))
            )
            lag_denominator = np.sqrt(
                np.sum(np.abs(centered[:, 1:]) ** 2)
                * np.sum(np.abs(centered[:, :-1]) ** 2)
            )
            lag_coherence = float(
                lag_numerator / max(float(lag_denominator), 1e-24)
            )
        else:
            dominant_fraction = 0.0
            effective_rank = 0.0
            lag_coherence = 0.0
        covariance_trace_db = float(
            10.0 * np.log10(max(covariance_trace, 1e-24))
        )
    else:
        temporal_magnitude_change = 0.0
        temporal_phase_change = 0.0
        complex_change_ratio = 0.0
        temporal_change_power_db = -120.0
        covariance_trace_db = -120.0
        dominant_fraction = 0.0
        effective_rank = 0.0
        lag_coherence = 0.0

    spacings = np.asarray(
        [item.subcarrier_spacing_hz for item in available], dtype=float
    )
    if not np.allclose(spacings, spacings[0], rtol=0.0, atol=1e-9):
        raise ValueError("all available observations must use one subcarrier spacing")
    delay_proxies = [
        _delay_proxies(response, float(spacings[0]))
        for response in sanitized_array
    ]
    delay_spreads = np.asarray([item[0] for item in delay_proxies], dtype=float)
    peak_fractions = np.asarray([item[1] for item in delay_proxies], dtype=float)
    snr_values = np.asarray(
        [float(item.snr_estimate_db) for item in available], dtype=float
    )

    values = np.asarray(
        (
            float(np.mean(powers_db)),
            float(np.std(powers_db)),
            float(powers_db[-1]),
            float(np.mean(selectivity)),
            float(selectivity[-1]),
            float(np.mean(frequency_iqr)),
            float(np.mean(adjacent_coherence)),
            float(np.mean(circular_variance)),
            temporal_magnitude_change,
            temporal_phase_change,
            complex_change_ratio,
            temporal_change_power_db,
            covariance_trace_db,
            dominant_fraction,
            effective_rank,
            lag_coherence,
            float(np.mean(delay_spreads)),
            float(delay_spreads[-1]),
            float(np.mean(peak_fractions)),
            float(availability_fraction),
            float(len(available)),
            float(consecutive_missing),
            float(age_since_available),
            float(np.mean(snr_values)),
            float(snr_values[-1]),
            float(np.std(snr_values)),
        ),
        dtype=np.float32,
    )
    if values.shape != (len(CSI_HISTORY_FEATURE_NAMES),):
        raise RuntimeError("internal CSI feature-schema mismatch")
    if not np.all(np.isfinite(values)):
        raise RuntimeError("non-finite rolling CSI features")
    return values


class RollingCSIHistory:
    """Bounded causal observation buffer with deterministic feature extraction."""

    def __init__(self, max_length: int = 8, missing_snr_db: float = -30.0) -> None:
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length must be a positive integer")
        if not np.isfinite(missing_snr_db):
            raise ValueError("missing_snr_db must be finite")
        self._observations: deque[CSIObservation] = deque(maxlen=max_length)
        self._missing_snr_db = float(missing_snr_db)

    @property
    def max_length(self) -> int:
        return int(self._observations.maxlen or 0)

    @property
    def observations(self) -> tuple[CSIObservation, ...]:
        return tuple(self._observations)

    def append(self, observation: CSIObservation) -> None:
        if not isinstance(observation, CSIObservation):
            raise TypeError("observation must be a CSIObservation")
        if (
            self._observations
            and observation.timestamp_s < self._observations[-1].timestamp_s
        ):
            raise ValueError("cannot append an observation from the past")
        self._observations.append(observation)

    def clear(self) -> None:
        self._observations.clear()

    def features(self) -> np.ndarray:
        if not self._observations:
            raise ValueError("cannot extract features from an empty history")
        return extract_rolling_csi_features(
            tuple(self._observations),
            missing_snr_db=self._missing_snr_db,
        )


__all__ = [
    "ACTIVE_SUBCARRIER_INDICES",
    "CSI_HISTORY_FEATURE_NAMES",
    "CSIObservation",
    "ChannelSnapshot",
    "HumanScatterer",
    "LinkProfile",
    "PacketAttempt",
    "PacketRandomDraws",
    "RFRoomGeometry",
    "RFSimulationConfig",
    "ReceiverState",
    "RollingCSIHistory",
    "StaticRFEnvironment",
    "build_static_environment",
    "channel_at",
    "draw_packet_randomness",
    "extract_rolling_csi_features",
    "observe_csi",
    "packet_failure_probability",
    "simulate_packet_attempt",
]
