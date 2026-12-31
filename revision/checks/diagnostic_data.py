"""Development-only paired observations used by the scientific diagnostics."""

from dataclasses import replace

import numpy as np
from scipy.special import expit

from semantic_iot.presence_recalibrated import _full_thermal_feature_matrix
from semantic_iot.presence_rf import (
    CSIObservation, HumanScatterer, ReceiverState, build_static_environment, channel_at,
    extract_rolling_csi_features,
)
from semantic_iot.presence_thermal import extract_causal_features
from semantic_iot.seeds import rng_for

from jispin.data import LinkView, Panel
from jispin.phy import PHY, route_attempts, route_link
from jispin.radio import Environment, draw_channel, preamble_features, receiver_csi, scene_response, static_environment
from jispin.scenes import PIXELS, observe_thermal, room_sessions, view_axes
from jispin.stress import NOMINAL


def angular_footprint(room, xyz):
    """Archived angular ellipse on the current mount, scene and noise streams."""
    if not np.isfinite(xyz).all():
        return np.zeros((8, 8)), "absent"
    column, row, depth = (xyz - np.asarray(room.camera)) @ view_axes(room).T
    distance = np.linalg.norm((column, row, depth))
    azimuth = np.rad2deg(np.arctan2(column, depth))
    elevation = np.rad2deg(np.arctan2(-row, np.hypot(column, depth)))
    width, height = room.fov_deg
    if depth <= 0 or abs(azimuth) > width / 2 + 8 or abs(elevation) > height / 2 + 8:
        return np.zeros((8, 8)), "outside"
    # Keep the dimensions and minimum angular widths of the archived renderer.
    half_width = max(np.rad2deg(np.arctan2(.24, max(distance, .2))), .58 * width / 8)
    half_height = max(np.rad2deg(np.arctan2(.84, max(distance, .2))), .58 * height / 8)
    x = (PIXELS[..., 0] / 7 - .5) * width
    y = (.5 - PIXELS[..., 1] / 7) * height
    ellipse = ((x - azimuth) / half_width) ** 2 + ((y - elevation) / half_height) ** 2
    fraction = np.clip(1.35 - ellipse, 0, 1)
    fraction[fraction <= .08] = 0
    return fraction, "visible" if fraction.any() else "outside"


def legacy_propagation(session, environment, stress):
    """Evaluate the archived RF path law at the very same physical positions."""
    static = environment.static
    responses = np.tile(static.static_response, (len(session.labels), 1))
    blockage = np.zeros(len(responses))
    if session.person is not None:
        human = HumanScatterer.from_person(session.person, session.room.dimensions)
        for i in np.flatnonzero(session.labels):
            snapshot = channel_at(static, (human,), session.timestamps[i])
            responses[i] = snapshot.frequency_response
            blockage[i] = snapshot.blockage_db
    return responses, blockage


def stack_links(views: list[LinkView]) -> LinkView:
    return LinkView(*(np.stack([getattr(view, field) for view in views])
                      for field in LinkView.__dataclass_fields__))


def as_view(link, series) -> LinkView:
    csi, available = series
    return LinkView(csi, available, link.delivered, link.tx_samples,
                    link.selected_attempt, link.used, link.reason, link.decoder_success_probability)


def legacy_receiver_availability(channel, link):
    """An external loss leaves preamble CSI in the archived abstraction."""
    allowed = channel.synchronized & link.used
    available = allowed.any(axis=-1)
    return replace(link, csi_available=available,
                   selected_attempt=np.where(available, allowed.argmax(axis=-1), -1).astype(np.int8))


def archived_features(channel, link, interval):
    """Use the archived 26-feature extractor on the selected, permitted estimates."""
    windows, profiles = link.delivered.shape
    rows = np.zeros((windows, profiles, 26), dtype=np.float32)
    for profile in range(profiles):
        observations = []
        for window in range(windows):
            ix = link.selected_attempt[window, profile]
            observed = bool(link.csi_available[window, profile])
            observations.append(CSIObservation(
                timestamp_s=window * interval,
                estimates=channel.training_estimates[window, profile, ix] if observed else None,
                available=observed, synchronization_probability=1.0,
                true_snr_db=0.,  # extract_rolling_csi_features reads estimated SNR only
                snr_estimate_db=float(channel.quality_db[window, profile, ix]) if observed else None,
                subcarrier_spacing_hz=PHY.spacing_hz,
                state=ReceiverState(window * interval, 0., 0., 0., 0.),
            ))
            rows[window, profile] = extract_rolling_csi_features(observations[-4:], max_history=4)
    return rows, link.csi_available


def spectral_history(channel, link, interval):
    """Causal relative frequency-shape change, invariant to common phase."""
    features, available = receiver_csi(channel, link, 0, interval)
    selected = np.take_along_axis(channel.training_estimates,
        link.selected_attempt[..., None, None, None].clip(0), axis=2)[..., 0, :, :]
    estimates = selected.mean(axis=-2)
    motion = np.zeros((*available.shape, 2), dtype=np.float32)
    previous = np.full(available.shape[1], -1, dtype=int)
    profiles = np.arange(available.shape[1])
    for t, current in enumerate(estimates):
        valid = available[t] & (previous >= max(0, t - 3))
        earlier = estimates[previous.clip(0), profiles]
        denominator = np.linalg.norm(earlier, axis=-1) * np.linalg.norm(current, axis=-1)
        coherence = np.abs(np.sum(earlier.conj() * current, axis=-1)) / np.maximum(denominator, 1e-24)
        log_shape = 20 * np.log10(np.maximum(np.abs(current), 1e-12))
        prior_shape = 20 * np.log10(np.maximum(np.abs(earlier), 1e-12))
        change = log_shape - prior_shape
        motion[t, :, 0] = np.where(valid, np.clip(1 - coherence, 0, 1), 0.)
        motion[t, :, 1] = np.where(valid, change.std(axis=-1), 0.)
        previous = np.where(available[t], t, previous)
    return np.concatenate((features, motion), axis=-1), available


def full_receive(link):
    """First preamble always observed in a diagnostic, with the same noise draws."""
    return replace(link, csi_available=np.ones_like(link.csi_available),
                   selected_attempt=np.zeros_like(link.selected_attempt))


BRIDGE_LINKS = (
    "corrected", "legacy_decoder", "shared_retry_residual", "independent_erasure",
    "legacy_csi_routing", "legacy_csi_features", "legacy_rf_paths", "legacy_rf_blockage",
    "legacy_rf_fixed_routes", "spectral_history", "legacy_transport_and_rf",
)


def diagnostic_panel(rooms, cfg, *, replicate=0, bridge=False, observability=False):
    """Assemble paired interpretations of the same scenes, for diagnostics only."""
    sessions, frames, masks, dense, compact, visibility = [], [], [], [], [], []
    routes = {}
    alternates = {key: [] for key in ("frames", "masks", "visibility", "dense", "compact")}
    for room in rooms:
        group = room_sessions(room, cfg, replicate=replicate)
        clutter = group[0].base_scene.clutter
        environment = static_environment(room, clutter, NOMINAL)
        if bridge:
            legacy = build_static_environment(environment.static.geometry, rng_for(room.seed, "bridge-legacy-rf"))
            legacy_env = Environment(legacy, 0., float(np.ptp(legacy.static_path_delays_s) * 1e9))
        for session in group:
            sessions.append(session)
            observation = observe_thermal(session, NOMINAL)
            features = extract_causal_features(observation.frames, observation.valid)
            frames.append(observation.frames)
            masks.append(observation.valid)
            visibility.append(observation.visibility)
            dense.append(_full_thermal_feature_matrix(features))
            compact.append(features.compact)
            channel, _ = draw_channel(session, environment, environment.static.reference_power_linear,
                                      cfg["profiles"], NOMINAL, retain_training=True)
            link = route_link(channel, 1)
            spatial = route_link(channel, 8)
            interval = cfg["interval_s"]

            def save(name, draw, outcome, reader=receiver_csi):
                series = reader(draw, outcome, 0, interval) if reader is receiver_csi else reader(draw, outcome, interval)
                routes.setdefault(name, []).append(as_view(outcome, series))

            save("corrected", channel, link)
            save("spatial", channel, spatial)
            if bridge:
                # This changes the historical decoder probability only. Both laws
                # use the same uniform success draw and current synchronization.
                old_success = expit((channel.true_snr_db - 1.5) / 1.1) ** (512 / 384)
                save("legacy_decoder", channel, route_attempts(channel, 1, old_success, retry=True))
                for name, changes in (("shared_retry_residual", {"retry_rho": 1.0}),
                                      ("independent_erasure", {"erasure_rho": 0.0})):
                    alternative, _ = draw_channel(
                        session, environment, environment.static.reference_power_linear, cfg["profiles"],
                        replace(NOMINAL, **changes))
                    save(name, alternative, route_link(alternative, 1))
                save("legacy_csi_routing", channel, legacy_receiver_availability(channel, link))
                save("legacy_csi_features", channel, link, archived_features)
                save("spectral_history", channel, link, spectral_history)
                old_path, _ = draw_channel(session, legacy_env, legacy.reference_power_linear,
                                           cfg["profiles"], NOMINAL, retain_training=True)
                save("legacy_rf_paths", old_path, route_link(old_path, 1))
                old_blockage, _ = draw_channel(
                    session, environment, environment.static.reference_power_linear,
                    cfg["profiles"], NOMINAL, scene_model=legacy_propagation)
                save("legacy_rf_blockage", old_blockage, route_link(old_blockage, 1))
                save("legacy_rf_fixed_routes", old_path, link)
                old_radio, _ = draw_channel(
                    session, legacy_env, legacy.reference_power_linear, cfg["profiles"],
                    replace(NOMINAL, retry_rho=1.0, erasure_rho=0.0),
                    scene_model=legacy_propagation, retain_training=True)
                old_success = expit((old_radio.true_snr_db - 1.5) / 1.1) ** (512 / 384)
                old_link = route_attempts(old_radio, 1, old_success, retry=True)
                save("legacy_transport_and_rf", old_radio, legacy_receiver_availability(old_radio, old_link),
                     archived_features)
                heat = observe_thermal(session, NOMINAL, footprint=angular_footprint)
                rendered = extract_causal_features(heat.frames, heat.valid)
                for key, value in zip(alternates, (heat.frames, heat.valid, heat.visibility,
                                                  _full_thermal_feature_matrix(rendered), rendered.compact)):
                    alternates[key].append(value)
            if observability:
                save("no_erasure_noisy", channel, full_receive(spatial))
                save("spatial_spectral_history", channel, spatial, spectral_history)
                save("no_erasure_spectral", channel, full_receive(spatial), spectral_history)
                # A nondeployable sensing reference removes observation noise
                # and erasure without changing the scene or adding motion.
                truth, _ = scene_response(session, environment, NOMINAL)
                clean = np.broadcast_to(truth[:, None, None, None], channel.training_estimates.shape)
                stats, snr = preamble_features(clean)
                noiseless = replace(channel, training_estimates=clean, csi_features=stats, quality_db=snr)
                save("noiseless", noiseless, full_receive(spatial), spectral_history)
                null = replace(NOMINAL, rf_structure="null")
                off, _ = draw_channel(session, environment, environment.static.reference_power_linear,
                                      cfg["profiles"], null, retain_training=True)
                save("human_rf_null", off, route_link(off, 8))
    views = {name: stack_links(values) for name, values in routes.items()}
    panel = Panel(tuple(sessions), np.stack(frames), np.stack(masks), np.stack(visibility),
                  np.stack(compact), np.stack(dense), views, {}, [], 0.)
    if not bridge:
        return panel, None
    alternate_panel = replace(panel, **{key: np.stack(values) for key, values in alternates.items()})
    return panel, alternate_panel
