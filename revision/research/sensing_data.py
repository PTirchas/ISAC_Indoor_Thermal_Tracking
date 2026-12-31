"""Development sensor views, physical commissioning and exact report observations."""

from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path

import numpy as np

from semantic_iot.presence_recalibrated import _full_thermal_feature_matrix
from semantic_iot.presence_thermal import extract_causal_features
from semantic_iot.seeds import seed_for

from checks.diagnostic_data import archived_features, as_view, full_receive, stack_links
from jispin.data import BUDGET_KEYS, Panel
from jispin.io import ROOT, sha256, tree_hash
from jispin.phy import PHY, pack_frame, route_link, unpack_frame
from jispin.radio import draw_channel, receiver_csi, static_environment
from jispin.scenes import observe_thermal, room_sessions
from jispin.stress import NOMINAL
from research.rolling_csi_bridge import delay_history


@dataclass(frozen=True)
class ThermalView:
    sessions: tuple
    frames: np.ndarray
    masks: np.ndarray
    visibility: np.ndarray

    @property
    def y(self):
        return np.stack([s.labels for s in self.sessions])


def realized_sessions(rooms, cfg):
    if any(room.role not in {"fit", "calibrate", "select", "gate", "robustness", "sensing-dev"} for room in rooms):
        raise ValueError("this study accepts development room roles only")
    return tuple(s for room in rooms for s in room_sessions(room, cfg))


def images(sessions, mounts, deployment, camera_index, stress, design, *, tilt=0.):
    views, observations = [], []
    for session in sessions:
        pose = mounts[session.room.id][deployment][camera_index]
        if tilt:
            pose = replace(pose, tilt_x_deg=pose.tilt_x_deg + tilt)
        sensor = replace(session, room=pose,
                         seed=seed_for(session.seed, "second-thermal-head") if camera_index else session.seed)
        views.append(sensor)
        observations.append(observe_thermal(sensor, stress))
    frames = np.stack([t.frames for t in observations])
    if deployment != "current":
        step = design["wide_sensor"]["resolution_c"]
        frames = np.rint(frames / step) * step
    return ThermalView(tuple(views), frames, np.stack([t.valid for t in observations]),
                       np.stack([t.visibility for t in observations]))


def binary_panel(thermal, links):
    features = [extract_causal_features(x, m) for x, m in zip(thermal.frames, thermal.masks)]
    return Panel(thermal.sessions, thermal.frames, thermal.masks, thermal.visibility,
                 np.stack([row.compact for row in features]),
                 np.stack([_full_thermal_feature_matrix(row) for row in features]), links, {}, [], 0.)


def commission(template, cfg, design):
    """Use only scheduled, observable preambles acquired in a vacant room."""
    room, plan = template.room, design["commissioning"]
    total = plan["scheduled_windows"]
    empty = replace(template, seed=seed_for(room.seed, "sensing-dev-vacant-commissioning"),
                    timestamps=np.arange(total) * cfg["interval_s"], labels=np.zeros(total, dtype=np.int8),
                    xyz=np.full((total, 3), np.nan), person=None)
    environment = static_environment(room, template.base_scene.clutter, NOMINAL)
    draw, _ = draw_channel(empty, environment, environment.static.reference_power_linear,
                           cfg["profiles"], NOMINAL, retain_training=True)
    link = route_link(draw, 0)
    amplitudes = np.ones((len(cfg["profiles"]), draw.training_estimates.shape[-1]))
    ledger = []
    for profile in range(len(cfg["profiles"])):
        available = link.csi_available[:, profile]
        picks = link.selected_attempt[available, profile]
        if not (link.used[available, profile, picks].all()
                and draw.synchronized[available, profile, picks].all()
                and not draw.erased[available, profile, picks].any()):
            raise RuntimeError("commissioning used an inaccessible preamble")
        n = int(available.sum())
        fitted = n >= plan["minimum_synchronized"]
        if fitted:
            estimates = draw.training_estimates[available, profile, picks].mean(axis=-2)
            median = np.median(np.abs(estimates), axis=0)
            amplitudes[profile] = np.maximum(median, max(1e-12, plan["tone_floor_fraction"] * np.median(median)))
        ledger.append({"room": room.id, "family": room.family, "profile": cfg["profiles"][profile]["id"],
                       "commission_seed": empty.seed, "scheduled": total, "observed": n,
                       "reference_fitted": fitted, "attempts": int(link.used[:, profile].sum()),
                       "samples": int(link.tx_samples[:, profile].sum()),
                       "airtime_us": float(link.tx_samples[:, profile].sum() / (PHY.sample_hz / 1e6))})
    return amplitudes, ledger


def normalized_draw(draw, variant, commissioned=None):
    samples = draw.training_estimates
    if variant == "rolling-unit-power":
        amplitude = np.sqrt(np.mean(np.abs(samples.mean(axis=-2)) ** 2, axis=-1))
        samples = samples / np.maximum(amplitude[..., None, None], 1e-12)
    elif variant == "rolling-commissioned":
        samples = samples / commissioned[None, :, None, None, :]
    return replace(draw, training_estimates=samples)


def observed_links(sessions, cfg, stress, *, budget_keys, variants, commissioning=None):
    """Reuse actual packet routes across receiver views; ideal evidence is separate."""
    acquired = {name: {key: [] for key in budget_keys} for name in variants}
    for _, same_room in groupby(sessions, key=lambda s: s.room.id):
        group = tuple(same_room)
        room, clutter = group[0].room, group[0].base_scene.clutter
        environment = static_environment(room, clutter, stress)
        reference = static_environment(room, clutter, NOMINAL).static.reference_power_linear
        for session in group:
            draw, _ = draw_channel(session, environment, reference, cfg["profiles"], stress, retain_training=True)
            raw = {name: normalized_draw(draw, name, commissioning[room.id]
                                        if name == "rolling-commissioned" else None) for name in variants}
            # Different packet sizes can select the same preamble sequence.
            # Cache by the actual sequence on this session, including losses.
            cache = {}
            for key in budget_keys:
                size, retry = BUDGET_KEYS[key] if key != "ideal" else (0, True)
                link = route_link(draw, size, retry=retry)
                if key == "ideal":
                    link = full_receive(link)
                route_key = (link.selected_attempt.tobytes(), link.csi_available.tobytes())
                for name in variants:
                    if (name, route_key) not in cache:
                        if name == "summary":
                            features = receiver_csi(draw, link, stress.lag, cfg["interval_s"])
                        else:
                            shifted, observable = delay_history(raw[name], link, stress.lag)
                            features = archived_features(shifted, observable, cfg["interval_s"])
                        cache[name, route_key] = features
                    acquired[name][key].append(as_view(link, cache[name, route_key]))
    return {name: {key: stack_links(views) for key, views in links.items()} for name, links in acquired.items()}


def secondary_full_link(sessions, sensor, cfg, stress):
    """A second scheduled radio next to the second thermal head; use thermal only."""
    remote = []
    for session, view in zip(sessions, sensor.sessions, strict=True):
        x, y, z = view.room.camera
        secondary = replace(view.room, id=view.room.id + "-second-radio", tx=(x, y, z - .10),
                            seed=seed_for(view.room.seed, "second-radio-paths"))
        remote.append(replace(session, room=secondary, seed=seed_for(session.seed, "second-radio-packets")))
    return observed_links(remote, cfg, stress, budget_keys=("72",), variants=("summary",))["summary"]["72"]


def wire_roundtrip(code, size, *, node=0):
    if code.dtype != np.uint8 or code.shape[-1] != size:
        raise ValueError(f"expected {size} unsigned bytes per report")
    rows = np.reshape(code, (int(np.prod(code.shape[:-1])), size))
    decoded = np.empty_like(rows)
    for index, row in enumerate(rows):
        frame = pack_frame(row.tobytes(), node=node, sequence=index % 65536, mode=size)
        if len(frame) * 8 != PHY.budget(size).protected_bits:
            raise ValueError("serialized frame disagrees with the PHY ledger")
        decoded[index] = np.frombuffer(unpack_frame(frame), dtype=np.uint8)
    return decoded.reshape(code.shape)


def source_fingerprints(*paths):
    return {"revision_head_source_files": tree_hash([Path(p) for p in paths]),
            "previous_fit_manifest_sha256": sha256(ROOT / "runs" / "diagnostics-20261209" / "fit" / "manifest.json")}
