"""Geometry-bound RF observations and common random numbers for paired reports."""

from dataclasses import dataclass, replace

import numpy as np

from semantic_iot.presence_rf import (
    HumanScatterer, RFRoomGeometry, RFSimulationConfig, SPEED_OF_LIGHT_MPS,
    StaticRFEnvironment, _human_blockage_db, _human_scattering_response, _path_response,
)
from semantic_iot.seeds import rng_for

from .phy import (
    ACTIVE, PHY, ChannelDraws, LinkOutcome, autoregressive, complex_normal,
    paired_erasure, pilot_estimates, qpsk_pair_log_success, retry_residual,
    synchronization_probability,
)
from .scenes import Room, Session
from .stress import NOMINAL, Stress


PREAMBLE_FEATURES = (
    "power_db", "amplitude_sd_db", "amplitude_iqr_db", "adjacent_coherence",
    "phase_curvature_cos", "delay_proxy_rms_ns", "delay_peak_fraction",
    *(f"subband_relative_power_db_{i}" for i in range(8)), "estimated_snr_db",
)
CSI_FEATURES = PREAMBLE_FEATURES + (
    "absolute_power_change_db", "absolute_selectivity_change_db",
    "availability_fraction", "age_since_prior_csi_s", "measurement_lag_s",
)


@dataclass(frozen=True)
class Environment:
    static: StaticRFEnvironment
    diffuse_incoherent_power: float
    maximum_excess_ns: float


def static_environment(room: Room, clutter: tuple, stress: Stress) -> Environment:
    geometry = RFRoomGeometry(room.id, room.dimensions, room.tx, room.rx, clutter)
    config = RFSimulationConfig(
        center_frequency_hz=PHY.center_hz, subcarrier_spacing_hz=PHY.spacing_hz,
        csi_symbols_per_attempt=PHY.preamble_symbols,
        ofdm_symbol_duration_s=PHY.symbol_samples / PHY.sample_hz,
        diffuse_path_count=stress.diffuse, specular_path_count=stress.specular,
    )
    tx, rx = np.array([room.tx, room.rx])
    direct_distance = np.linalg.norm(rx - tx)
    direct_amplitude = SPEED_OF_LIGHT_MPS / PHY.center_hz / (4 * np.pi * direct_distance)
    bounds = np.array(room.dimensions)
    room_diagonal = np.linalg.norm(bounds)
    spec_rng = rng_for(room.seed, "specular")
    # First-order image points at each bounding plane, then four double images.
    walls = [(axis, wall) for axis in range(3) for wall in (0., bounds[axis])]
    first_images = spec_rng.permutation(6)
    reflection = spec_rng.uniform(.10, .38, 6)
    phase = spec_rng.uniform(-np.pi, np.pi, 10)
    image_paths = [[walls[i]] for i in first_images] + [
        [walls[a], walls[b]] for a, b in ((0, 2), (1, 3), (2, 4), (3, 5))
    ]
    if not 0 <= stress.specular <= len(image_paths) or not 1 <= stress.diffuse <= 48:
        raise ValueError("requested RF paths exceed the declared draw pool")

    distances = [float(direct_distance)]
    amplitudes = [complex(direct_amplitude)]
    for index, image in enumerate(image_paths[:stress.specular]):
        point = tx.copy()
        magnitude = 1.
        for axis, surface in image:
            point[axis] = 2 * surface - point[axis]
            magnitude *= reflection[2 * axis + (surface > 0)]
        distance = np.linalg.norm(point - rx)
        distances.append(float(distance))
        amplitudes.append(direct_amplitude * magnitude * direct_distance / distance
                          * np.exp(1j * phase[index]))

    scatter_rng = rng_for(room.seed, "clutter-phase")
    for (x, y, z, rcs_m2), phase_value in zip(clutter, scatter_rng.uniform(-np.pi, np.pi, len(clutter))):
        point = np.array([x, y, z])
        a = max(np.linalg.norm(tx - point), .15)
        b = max(np.linalg.norm(rx - point), .15)
        distances.append(a + b)
        amplitudes.append(direct_amplitude * config.clutter_scatter_scale * np.sqrt(rcs_m2)
                          * direct_distance / (a * b) * np.exp(1j * phase_value))

    diffuser = rng_for(room.seed, "diffuse-pool")
    u = diffuser.random(48)
    multipliers = diffuser.lognormal(-.25, .35, 48)
    phases = diffuser.uniform(-np.pi, np.pi, 48)
    excess = .25 + (1.8 * room_diagonal - .25) * u
    if stress.rf_structure == "long-tail":
        excess = .25 + 4.5 * room_diagonal * u ** .62
    weights = np.exp(-excess / (.45 * room_diagonal)) * multipliers
    chosen = weights[:stress.diffuse]
    target_norm = direct_amplitude * config.diffuse_scatter_scale
    diffuse = target_norm * chosen / np.linalg.norm(chosen) * np.exp(1j * phases[:stress.diffuse])
    distances.extend(direct_distance + excess[:stress.diffuse])
    amplitudes.extend(diffuse)

    delays = np.asarray(distances) / SPEED_OF_LIGHT_MPS
    amplitudes = np.asarray(amplitudes)
    max_excess = float(np.ptp(delays))
    if max_excess >= PHY.cp / PHY.sample_hz:
        raise RuntimeError("an RF path family exceeded the cyclic prefix")
    response = _path_response(PHY.frequencies_hz, delays, amplitudes)
    direct = _path_response(PHY.frequencies_hz, delays[:1], amplitudes[:1])
    environment = StaticRFEnvironment(
        geometry, config, ACTIVE, PHY.frequencies_hz, delays, amplitudes, direct, response,
        float(np.mean(np.abs(response) ** 2)),
    )
    return Environment(environment, float(np.sum(np.abs(diffuse) ** 2)), max_excess * 1e9)


def scene_response(session: Session, environment: Environment,
                   stress: Stress) -> tuple[np.ndarray, np.ndarray]:
    static = environment.static
    response = np.tile(static.static_response, (len(session.labels), 1))
    blockage = np.zeros(len(response))
    person = session.person
    if person is None or stress.rf_structure == "null":
        return response, blockage
    human = HumanScatterer.from_person(person, session.room.dimensions)
    human = replace(human, rcs_m2=human.rcs_m2 * stress.rcs)
    for index in np.flatnonzero(session.labels):
        t = float(session.timestamps[index])
        # Both thermal and RF start from exactly the same legal trajectory.
        # Legacy RF additionally models vertical breathing about its center.
        expected = np.array(human.position_at(t))
        if not np.allclose(expected[:2], session.xyz[index, :2], atol=1e-12):
            raise RuntimeError("RF and thermal trajectories disagree")
        # The prior single-body expression has an 11 dB peak. Rescale its
        # geometry gate to make a swept peak meaningful for one person.
        blockage[index] = stress.blockage_db * _human_blockage_db(static, (human,), t) / 11.
        response[index] += (10 ** (-blockage[index] / 20) - 1) * static.direct_response
        response[index] += _human_scattering_response(static, (human,), t)
    return response, blockage


def preamble_features(training: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Features computed solely from observations of known training tones."""
    estimate = training.mean(axis=-2)
    n = training.shape[-2]
    noise = np.sum(np.abs(training - estimate[..., None, :]) ** 2, axis=(-2, -1)) / ((n - 1) * len(ACTIVE))
    raw_power = np.mean(np.abs(estimate) ** 2, axis=-1)
    power = np.maximum(raw_power - noise / n, 1e-24)
    signal_db = 10 * np.log10(power)
    quality = np.clip(10 * np.log10(power / np.maximum(noise, 1e-24)), -35, 45)
    magnitude = 20 * np.log10(np.maximum(np.abs(estimate), 1e-12))
    spread = magnitude.std(axis=-1)
    quartiles = np.percentile(magnitude, [25, 75], axis=-1)
    same_side = np.diff(ACTIVE) == 1
    earlier = estimate[..., :-1][..., same_side]
    later = estimate[..., 1:][..., same_side]
    cross = later * np.conj(earlier)
    denominator = np.sqrt(np.sum(np.abs(earlier) ** 2, axis=-1) * np.sum(np.abs(later) ** 2, axis=-1))
    coherence = np.abs(cross.sum(axis=-1)) / np.maximum(denominator, 1e-24)
    curvature = cross[..., 1:] * np.conj(cross[..., :-1])
    curvature = np.delete(curvature, 24, axis=-1)
    phase_shape = np.mean(curvature.real / np.maximum(np.abs(curvature), 1e-24), axis=-1)
    grid = np.zeros(estimate.shape[:-1] + (PHY.fft,), dtype=np.complex128)
    grid[..., ACTIVE % PHY.fft] = estimate
    delay_power = np.abs(np.fft.ifft(grid, axis=-1)) ** 2
    mass = delay_power / np.maximum(delay_power.sum(axis=-1, keepdims=True), 1e-24)
    offset = (np.arange(PHY.fft) - np.argmax(mass, axis=-1)[..., None] + PHY.fft // 2)
    delay_ns = 1e9 * ((offset % PHY.fft) - PHY.fft // 2) / PHY.sample_hz
    centered = delay_ns - np.sum(mass * delay_ns, axis=-1, keepdims=True)
    rms_delay = np.sqrt(np.sum(mass * centered ** 2, axis=-1))
    subbands = [10 * np.log10(np.mean(np.abs(estimate[..., region]) ** 2, axis=-1) + 1e-24) - signal_db
                for region in np.array_split(np.arange(len(ACTIVE)), 8)]
    features = np.stack((signal_db, spread, quartiles[1] - quartiles[0], coherence,
                         phase_shape, rms_delay, mass.max(axis=-1), *subbands, quality), axis=-1)
    if features.shape[-1] != len(PREAMBLE_FEATURES) or not np.isfinite(features).all():
        raise RuntimeError("invalid observed feature array")
    return features.astype(np.float32), quality.astype(np.float32)


def draw_channel(session: Session, environment: Environment, nominal_reference: float,
                 profiles: list[dict], stress: Stress, *,
                 scene_model=scene_response, retain_training: bool = False) -> tuple[ChannelDraws, np.ndarray]:
    response, blockage = scene_model(session, environment, stress)
    window_count, profile_count = len(response), len(profiles)
    shape = (window_count, profile_count)
    def profile_draw(key: str, suffix: tuple, *, complex_draw: bool = False,
                     uniform: bool = False) -> np.ndarray:
        values = []
        for profile in profiles:
            rng = rng_for(session.seed, key, profile["id"])
            slots = (window_count, *suffix)
            if complex_draw:
                values.append(complex_normal(rng, slots))
            else:
                values.append(rng.random(slots) if uniform else rng.normal(size=slots))
        return np.stack(values, axis=1)

    slow = autoregressive(profile_draw("slow-shadow", ()), .82)
    residual = profile_draw("retry-residual", (2,))
    residual = retry_residual(residual[..., 0], residual[..., 1], stress.retry_rho)
    jitter = np.array([prof["jitter_db"] for prof in profiles])[None, :, None]
    mean = np.array([prof["snr_db"] for prof in profiles])[None, :, None]
    shared = .7 * jitter * slow[..., None]
    residual_db = np.sqrt(1 - .7 ** 2) * jitter * residual
    noise_power = nominal_reference * 10 ** (-(mean + shared + residual_db + stress.rf_offset_db) / 10)
    true_snr = 10 * np.log10(np.mean(np.abs(response) ** 2, axis=-1)[:, None, None] / noise_power)
    synchronized = profile_draw("sync", (2,), uniform=True) < synchronization_probability(true_snr)
    erased = paired_erasure(profile_draw("erase", (3,), uniform=True),
                            np.clip(np.array([p["erasure"] for p in profiles]) * stress.erasure_scale, 0, 1),
                            stress.erasure_rho)
    phase = np.pi * (2 * profile_draw("receiver-phase", (2,), uniform=True) - 1)
    channel = response[:, None, None] * np.exp(1j * phase)[..., None]
    noise = profile_draw("training-noise", (2, PHY.preamble_symbols, len(ACTIVE)), complex_draw=True)
    estimates = pilot_estimates(channel, noise_power, noise)
    features, quality = preamble_features(estimates)
    pair_log = qpsk_pair_log_success(channel, estimates.mean(axis=-2), noise_power)
    uniform = profile_draw("decoder", (2,), uniform=True)
    return ChannelDraws(synchronized, erased, features, quality, true_snr.astype(np.float32),
                        residual_db.astype(np.float32), pair_log, uniform,
                        np.ones((*shape, 2), dtype=bool), estimates if retain_training else None), blockage


def receiver_csi(channel: ChannelDraws, link: LinkOutcome,
                 lag: int, interval_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Return observable, causal features for each session (time × profile)."""
    chosen = np.take_along_axis(channel.csi_features,
                               link.selected_attempt[..., None, None].clip(0), axis=-2)[..., 0, :]
    count, profiles, _ = chosen.shape
    available = link.csi_available.copy()
    if lag:
        chosen = np.roll(chosen, lag, axis=0)
        available = np.roll(available, lag, axis=0)
        available[:lag] = False
    chosen = np.where(available[..., None], chosen, 0.)
    features = np.zeros((count, profiles, len(CSI_FEATURES)), dtype=np.float32)
    features[..., :len(PREAMBLE_FEATURES)] = chosen
    previous = np.full(profiles, -1)
    profile_index = np.arange(profiles)
    for t in range(count):
        past = available[t] & (previous >= max(0, t - 3))
        features[t, :, -5:-3] = np.where(
            past[:, None], np.abs(chosen[t, :, :2] - chosen[previous.clip(0), profile_index, :2]), 0.)
        features[t, :, -3] = available[max(0, t - 3):t + 1].mean(axis=0)
        features[t, :, -2] = np.minimum(t - previous, 4) * interval_s
        features[t, :, -1] = lag * interval_s
        previous = np.where(available[t], t, previous)
    return features, available
