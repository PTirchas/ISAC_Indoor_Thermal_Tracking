"""Paired data assembly. Models consume only the feature/availability view."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from semantic_iot.presence_recalibrated import _full_thermal_feature_matrix
from semantic_iot.presence_thermal import extract_causal_features

from .phy import PHY, route_link
from .radio import draw_channel, receiver_csi, static_environment
from .scenes import Room, Session, observe_thermal, room_sessions
from .stress import NOMINAL, Stress


BUDGET_KEYS = {"0": (0, True), "1": (1, True), "8": (8, True),
               "72": (72, True), "1-single": (1, False)}


@dataclass(frozen=True)
class LinkView:
    csi: np.ndarray
    csi_available: np.ndarray
    delivered: np.ndarray
    samples: np.ndarray
    selected_attempt: np.ndarray
    used: np.ndarray
    reason: np.ndarray
    probability: np.ndarray


@dataclass(frozen=True)
class Panel:
    sessions: tuple[Session, ...]
    frames: np.ndarray
    masks: np.ndarray
    visibility: np.ndarray
    compact: np.ndarray
    dense: np.ndarray
    links: dict[str, LinkView]
    channel_trace: dict[str, np.ndarray]
    sanity: list[dict]
    wall_s: float

    @property
    def y(self) -> np.ndarray:
        return np.stack([s.labels for s in self.sessions])


def build_panel(rooms: tuple[Room, ...], config: dict, stress: Stress) -> Panel:
    start = perf_counter()
    sessions = []
    frames, masks, visibility, compact, dense = [], [], [], [], []
    trace = {key: [] for key in ("synchronized", "erased", "estimated_snr_db",
                                 "true_snr_db", "residual_db", "decoder_uniform")}
    route_rows = {key: [] for key in BUDGET_KEYS}
    sanity = []
    for room in rooms:
        cluster = room_sessions(room, config)
        clutter = cluster[0].base_scene.clutter
        environment = static_environment(room, clutter, stress)
        nominal = static_environment(room, clutter, NOMINAL)
        for session in cluster:
            thermal = observe_thermal(session, stress)
            channel, blockage = draw_channel(session, environment, nominal.static.reference_power_linear,
                                              config["profiles"], stress)
            row = {
                "room": room.id, "session": session.id, "stress": stress.id,
                "thermal_sigma_c": thermal.nominal_noise_sd_c,
                "thermal_noise_rms_c": thermal.realized_noise_rms_c,
                "diffuse_paths": environment.static.config.diffuse_path_count,
                "specular_paths": environment.static.config.specular_path_count,
                "diffuse_incoherent_power": environment.diffuse_incoherent_power,
                "excess_delay_ns": environment.maximum_excess_ns,
                "effective_rcs_m2": session.person.rcs_m2 * stress.rcs if session.person else np.nan,
                "blockage_mean_present_db": float(blockage[session.labels > 0].mean()) if session.person else np.nan,
                "blockage_max_db": float(blockage.max()),
            }
            if not np.isfinite(thermal.frames).all():
                raise RuntimeError(f"nonfinite temperatures in {session.id}")
            sessions.append(session)
            sanity.append(row)
            frames.append(thermal.frames)
            masks.append(thermal.valid)
            visibility.append(thermal.visibility)
            features = extract_causal_features(thermal.frames, thermal.valid)
            compact.append(features.compact)
            dense.append(_full_thermal_feature_matrix(features))
            for key, value in zip(trace, (channel.synchronized, channel.erased, channel.quality_db,
                                          channel.true_snr_db, channel.residual_db, channel.decoder_uniform)):
                trace[key].append(value)
            for key, (size, retry) in BUDGET_KEYS.items():
                link = route_link(channel, size, retry=retry)
                csi, available = receiver_csi(channel, link, stress.lag, config["interval_s"])
                route_rows[key].append(LinkView(csi, available, link.delivered, link.tx_samples,
                                                link.selected_attempt, link.used, link.reason,
                                                link.decoder_success_probability))

    links = {
        key: LinkView(*(np.stack([getattr(row, field) for row in rows])
                        for field in LinkView.__dataclass_fields__))
        for key, rows in route_rows.items()
    }
    panel = Panel(tuple(sessions), np.stack(frames), np.stack(masks), np.stack(visibility),
                  np.stack(compact), np.stack(dense), links,
                  {key: np.stack(rows) for key, rows in trace.items()}, sanity, perf_counter() - start)
    if not np.all(np.bincount(panel.y.ravel()) > 0):
        raise RuntimeError("empty class in generated panel")
    for key, (size, retry) in BUDGET_KEYS.items():
        view = panel.links[key]
        if not np.all(view.samples == PHY.budget(size).samples * view.used.sum(axis=-1)):
            raise RuntimeError("transmission sample ledger disagrees with used attempts")
        if not np.all(view.used[..., 1] == (retry & (view.reason[..., 0] != 0))):
            raise RuntimeError("unnecessary or missing retry")
    return panel


def full_receiver_history(frames: np.ndarray, masks: np.ndarray, delivered: np.ndarray) -> np.ndarray:
    """Construct the old dense feature representation from actual decoded masks."""
    sessions, windows, profiles = delivered.shape
    result = np.empty((sessions, windows, profiles, 531), dtype=np.float32)
    for session in range(sessions):
        for profile in range(profiles):
            keep = delivered[session, :, profile, None, None] & masks[session]
            observed = np.where(keep, frames[session], 0.)
            result[session, :, profile] = _full_thermal_feature_matrix(extract_causal_features(observed, keep))
    return result
