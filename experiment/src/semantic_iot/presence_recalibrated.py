"""Direct binary-presence v2 training, calibration, and sealed evaluation.

The original presence experiment is treated as pilot evidence.  This module
regenerates every observation from a direct binary design, keeps Room D
inaccessible until the Room-C adequacy gates pass, and never converts missing
evidence into a probability of 0.5 or a forced binary decision.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold

from .config import (
    ROOT,
    network_profiles,
    packet_config,
    presence_recalibrated,
)
from .presence_statistics import (
    PlattCalibrator,
    RejectPolicy,
    apply_platt_calibration,
    binary_selective_metrics,
    fit_platt_calibrator,
    make_hierarchical_paired_bootstrap_plan,
    select_two_sided_reject_region,
)
from .presence_fusion_baselines import (
    FUSION_BASELINE_SCHEMA_VERSION,
    fit_fusion_baseline_artifact,
)
from .presence_rf import (
    CSI_HISTORY_FEATURE_NAMES,
    HumanScatterer,
    LinkProfile,
    RFRoomGeometry,
    build_static_environment,
    channel_at,
    draw_packet_randomness,
    extract_rolling_csi_features,
    observe_csi,
    simulate_packet_attempt,
)
from .presence_thermal import (
    COMPACT_FEATURE_NAMES,
    HISTORY_FRAMES,
    PRESENCE_CONDITIONS,
    SESSION_TYPES,
    WINDOWS_PER_SESSION,
    CausalThermalFeatures,
    PresenceRoomInstance,
    extract_causal_features,
    generate_presence_session,
    randomized_room_instance,
    session_seeds,
)
from .geometry import generate_scene
from .seeds import rng_for, seed_for


REPORTS = ("S1", "K8", "TFULL")
TFULL_PIXEL_BYTES = 64
TFULL_VALID_MASK_BITS = 64
TFULL_VALID_MASK_BYTES = 8
TFULL_PAYLOAD_BYTES = TFULL_PIXEL_BYTES + TFULL_VALID_MASK_BYTES
DEPLOYED_RECEIVER_BRANCHES = ("learned_fusion", "csi_only")
FUSION_FEATURE_NAMES = (
    "thermal_score",
    "csi_score",
    "thermal_confidence",
    "csi_confidence",
    "score_difference",
    "score_product",
) + tuple(f"csi_{name}" for name in CSI_HISTORY_FEATURE_NAMES[-7:])
DATA_ROOT = ROOT / "data" / "presence_recalibrated"
MODEL_ROOT = ROOT / "models" / "artifacts" / "presence_recalibrated"
RESULT_ROOT = ROOT / "results" / "presence_detection" / "recalibrated"
LOCK_PATH = RESULT_ROOT / "frozen_room_c_gate.json"
EVALUATION_DATA = DATA_ROOT / "evaluation"


def _receiver_calibrator_key(report: str, branch: str) -> str:
    if report not in REPORTS:
        raise ValueError(f"unknown report {report!r}")
    if branch not in DEPLOYED_RECEIVER_BRANCHES:
        raise ValueError(f"unknown deployed receiver branch {branch!r}")
    return f"receiver_{report.lower()}_{branch}"


def _component_calibrator_key(report: str, modality: str) -> str:
    if report not in REPORTS:
        raise ValueError(f"unknown report {report!r}")
    if modality not in {"thermal", "csi"}:
        raise ValueError(f"unknown component modality {modality!r}")
    if report == "TFULL" and modality == "thermal":
        return "tfull_link"
    return f"component_{report.lower()}_{modality}_both"


def _expected_calibrator_keys() -> set[str]:
    return {
        "thermal",
        "compact",
        "tfull",
        "csi",
        *(
            _component_calibrator_key(report, modality)
            for report in REPORTS
            for modality in ("thermal", "csi")
        ),
        *(
            _receiver_calibrator_key(report, branch)
            for report in REPORTS
            for branch in DEPLOYED_RECEIVER_BRANCHES
        ),
    }


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _configuration() -> dict[str, Any]:
    config = presence_recalibrated()
    if not bool(config.get("synthetic_only")):
        raise ValueError("the v2 presence design must remain explicitly synthetic")
    if bool(config["endpoint"].get("allow_forced_guess")):
        raise ValueError("the v2 receiver must not force missing evidence to a class")
    if tuple(item["id"] for item in config["reports"]) != REPORTS:
        raise ValueError("the registered report order must be S1, K8, TFULL")
    tfull = config["reports"][-1]
    expected_tfull_fields = {
        "payload_values": TFULL_PAYLOAD_BYTES,
        "thermal_pixel_bytes": TFULL_PIXEL_BYTES,
        "valid_pixel_mask_bits": TFULL_VALID_MASK_BITS,
        "valid_pixel_mask_bytes": TFULL_VALID_MASK_BYTES,
    }
    mismatched_tfull_fields = {
        name: tfull.get(name)
        for name, expected in expected_tfull_fields.items()
        if int(tfull.get(name, -1)) != expected
    }
    if mismatched_tfull_fields:
        raise ValueError(
            "TFULL must register 64 pixel bytes and an 8-byte validity mask"
        )
    if int(config["session"]["windows"]) != WINDOWS_PER_SESSION:
        raise ValueError("session length differs from the registered renderer")
    if tuple(config["session"]["types"]) != SESSION_TYPES:
        raise ValueError("session-type order differs from the registered renderer")
    if tuple(config["session"]["conditions"]) != PRESENCE_CONDITIONS:
        raise ValueError("condition order differs from the registered renderer")
    obsolete_receiver_keys = {
        "minimum_expert_confidence",
        "reject_margin_candidates",
        "decision_threshold_candidates",
    }
    present_obsolete = obsolete_receiver_keys.intersection(config["receiver"])
    if present_obsolete:
        raise ValueError(
            "receiver configuration contains unused legacy keys: "
            + ", ".join(sorted(present_obsolete))
        )
    return config


def _link_profiles_for_presence_v2() -> tuple[LinkProfile, ...]:
    """Build v2 link profiles from one authoritative packet-block setting."""

    packet = packet_config()
    if "coded_block_bits" not in packet:
        raise ValueError("packet.yaml must define coded_block_bits")
    if "effective_coded_error_block_bits" in packet:
        raise ValueError(
            "packet.yaml contains the obsolete "
            "effective_coded_error_block_bits key"
        )
    coded_block_bits = float(packet["coded_block_bits"])
    if not np.isfinite(coded_block_bits) or coded_block_bits <= 0.0:
        raise ValueError("coded_block_bits must be finite and positive")
    profiles = []
    for mapping in network_profiles():
        explicit = dict(mapping)
        if (
            "coded_block_bits" in explicit
            and float(explicit["coded_block_bits"]) != coded_block_bits
        ):
            raise ValueError(
                f"network profile {explicit.get('id')!r} conflicts with "
                "packet.yaml coded_block_bits"
            )
        explicit["coded_block_bits"] = coded_block_bits
        profiles.append(LinkProfile.from_mapping(explicit))
    if not profiles:
        raise ValueError("at least one network profile is required")
    return tuple(profiles)


def _cohort_directory(cohort: str) -> Path:
    if cohort not in {"fit", "selection", "evaluation"}:
        raise ValueError("cohort must be fit, selection, or evaluation")
    return DATA_ROOT / cohort


def _cohort_paths(cohort: str) -> dict[str, Path]:
    root = _cohort_directory(cohort)
    return {
        "root": root,
        "arrays": root / "thermal_arrays.npz",
        "windows": root / "windows.csv",
        "rooms": root / "rooms.json",
        "sessions": root / "sessions.json",
        "rf_arrays": root / "rf_arrays.npz",
        "rf_rows": root / "rf_rows.csv",
        "packet_rows": root / "packet_rows.csv",
        "summary": root / "generation_summary.json",
    }


def _full_thermal_feature_matrix(
    features: CausalThermalFeatures,
) -> np.ndarray:
    """Flatten the registered causal representation without future frames."""

    features.validate()
    valid_fraction = features.history_valid_mask.mean(axis=(2, 3))
    motion_valid_fraction = features.motion_valid_mask.mean(axis=(2, 3))
    matrix = np.column_stack(
        (
            features.robust_history.reshape(len(features.compact), -1),
            features.motion_history_c.reshape(len(features.compact), -1),
            features.morphological_hot_mask.reshape(
                len(features.compact), -1
            ).astype(np.float32),
            valid_fraction,
            motion_valid_fraction,
            features.history_available.astype(np.float32),
            features.compact,
        )
    ).astype(np.float32)
    if not np.all(np.isfinite(matrix)):
        raise RuntimeError("thermal feature matrix contains non-finite values")
    return matrix


def _session_factorial_cell(session_index: int) -> tuple[str, str]:
    """Map each of 32 sessions to one of 4 x 8 prespecified cells."""

    if not 0 <= int(session_index) < 32:
        raise ValueError("the v2 factorial requires session_index in [0, 31]")
    return (
        SESSION_TYPES[int(session_index) % len(SESSION_TYPES)],
        PRESENCE_CONDITIONS[
            (int(session_index) // len(SESSION_TYPES))
            % len(PRESENCE_CONDITIONS)
        ],
    )


def _generate_thermal_cohort(cohort: str, destination: Path) -> dict[str, Any]:
    """Generate all direct binary thermal sessions for one cohort."""

    config = _configuration()
    cohort_config = config["cohorts"][cohort]
    master_seed = int(cohort_config["master_seed"])
    sessions_per_room = int(cohort_config["sessions_per_room"])
    if sessions_per_room != len(SESSION_TYPES) * len(PRESENCE_CONDITIONS):
        raise ValueError("sessions_per_room must cover the complete 4 x 8 design")

    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise RuntimeError("cohort staging directory must be empty")
    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    full_features: list[np.ndarray] = []
    compact_features: list[np.ndarray] = []
    window_records: list[dict[str, Any]] = []
    room_records: list[dict[str, Any]] = []
    session_records: list[dict[str, Any]] = []
    window_index = 0

    for family, room_count in cohort_config["families"].items():
        for room_index in range(int(room_count)):
            room = randomized_room_instance(family, room_index, master_seed)
            room_records.append(asdict(room))
            for session_index in range(sessions_per_room):
                session_type, condition = _session_factorial_cell(
                    session_index
                )
                session = generate_presence_session(
                    room,
                    session_index,
                    session_type,
                    condition,
                    master_seed,
                    transition_window=(
                        int(config["session"]["transition_window"])
                        if session_type in {"entry", "exit"}
                        else None
                    ),
                    interval_s=float(config["session"]["window_interval_s"]),
                )
                causal = session.causal_features()
                dense = _full_thermal_feature_matrix(causal)
                start = window_index
                for within_session in range(WINDOWS_PER_SESSION):
                    window_records.append(
                        {
                            "window_index": window_index,
                            "cohort": cohort,
                            "family": family,
                            "room_id": room.room_id,
                            "room_index": room.room_index,
                            "session_id": session.session_id,
                            "session_index": session.session_index,
                            "session_type": session.session_type,
                            "condition": session.condition,
                            "transition_window": (
                                session.transition_window
                                if session.transition_window is not None
                                else -1
                            ),
                            "window_id": within_session,
                            "timestamp_s": float(
                                within_session * session.interval_s
                            ),
                            "presence": int(
                                session.presence_labels[within_session]
                            ),
                            "visible_presence": int(
                                session.visible_presence[within_session]
                            ),
                            "valid_fraction": float(
                                np.mean(session.valid_masks[within_session])
                            ),
                            "thermal_contrast_c": float(
                                causal.compact[within_session, 3]
                            ),
                        }
                    )
                    window_index += 1
                frames.append(session.frames_c)
                masks.append(session.valid_masks)
                full_features.append(dense)
                compact_features.append(causal.compact)
                session_records.append(
                    {
                        "session_id": session.session_id,
                        "room_id": room.room_id,
                        "session_index": session.session_index,
                        "session_type": session.session_type,
                        "condition": session.condition,
                        "transition_window": session.transition_window,
                        "nuisance": asdict(session.nuisance),
                        "window_start": start,
                        "window_stop": window_index,
                    }
                )

    frame_array = np.concatenate(frames).astype(np.float32)
    mask_array = np.concatenate(masks).astype(bool)
    full_array = np.concatenate(full_features).astype(np.float32)
    compact_array = np.concatenate(compact_features).astype(np.float32)
    windows = pd.DataFrame.from_records(window_records)
    if not np.array_equal(
        windows["window_index"].to_numpy(dtype=int),
        np.arange(len(windows)),
    ):
        raise RuntimeError("thermal windows are not in canonical order")
    if (
        len(frame_array)
        != len(mask_array)
        != len(full_array)
        != len(compact_array)
    ):
        raise RuntimeError("thermal arrays do not align")
    room_balance = (
        windows.groupby("room_id")["presence"].agg(["count", "mean"])
    )
    if not np.allclose(room_balance["mean"], 0.5):
        raise RuntimeError("every room must have balanced binary labels")
    cell_counts = windows.drop_duplicates("session_id").groupby(
        ["room_id", "session_type", "condition"]
    ).size()
    if not np.all(cell_counts.to_numpy() == 1):
        raise RuntimeError("every room must contain one session per factorial cell")

    np.savez_compressed(
        destination / "thermal_arrays.npz",
        frames_c=frame_array,
        valid_masks=mask_array,
        thermal_features=full_array,
        compact_features=compact_array,
    )
    windows.to_csv(destination / "windows.csv", index=False)
    _json_dump(destination / "rooms.json", room_records)
    _json_dump(destination / "sessions.json", session_records)
    summary = {
        "cohort": cohort,
        "master_seed": master_seed,
        "room_configurations": len(room_records),
        "session_clusters": len(session_records),
        "windows": len(windows),
        "class_prevalence": float(windows["presence"].mean()),
        "factorial_cells_per_room": int(len(cell_counts) / len(room_records)),
        "direct_binary_endpoint": True,
        "synthetic_only": True,
    }
    _json_dump(destination / "generation_summary.json", summary)
    return summary


def _load_thermal_cohort(
    cohort: str,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    paths = _cohort_paths(cohort)
    with np.load(paths["arrays"], allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    windows = pd.read_csv(paths["windows"])
    if not np.array_equal(
        windows["window_index"].to_numpy(dtype=int),
        np.arange(len(windows)),
    ):
        raise RuntimeError(f"{cohort} thermal rows are not in canonical order")
    if any(len(value) != len(windows) for value in arrays.values()):
        raise RuntimeError(f"{cohort} thermal arrays do not align")
    return arrays, windows


def _generate_rf_cohort(cohort: str, destination: Path) -> dict[str, Any]:
    """Generate coherent CSI histories and paired two-attempt report outcomes."""

    config = _configuration()
    cohort_config = config["cohorts"][cohort]
    master_seed = int(cohort_config["master_seed"])
    profiles = _link_profiles_for_presence_v2()
    reports = {
        item["id"]: {
            **item,
            **_packet_budget(int(item["payload_values"])),
        }
        for item in config["reports"]
    }

    csi_features: list[np.ndarray] = []
    rf_records: list[dict[str, Any]] = []
    packet_records: list[dict[str, Any]] = []
    rf_row_index = 0
    packet_row_index = 0
    thermal_windows = pd.read_csv(destination / "windows.csv")
    window_lookup = thermal_windows.set_index(
        ["room_id", "session_index", "window_id"]
    )["window_index"]
    label_lookup = thermal_windows.set_index(
        ["room_id", "session_index", "window_id"]
    )["presence"]

    for family, room_count in cohort_config["families"].items():
        for room_index in range(int(room_count)):
            room = randomized_room_instance(family, room_index, master_seed)
            renderer_room = room.as_renderer_config()
            for session_index in range(
                int(cohort_config["sessions_per_room"])
            ):
                seeds = session_seeds(room, session_index, master_seed)
                presence_scene = generate_scene(
                    renderer_room, 1, session_index, seeds.scene_seed
                )
                geometry = RFRoomGeometry.from_scene(presence_scene)
                humans = tuple(
                    HumanScatterer.from_person(
                        person,
                        geometry.dimensions_m,
                    )
                    for person in presence_scene.people
                )
                environment = build_static_environment(
                    geometry,
                    rng_for(
                        master_seed,
                        "presence-rf-v2",
                        room.room_id,
                        session_index,
                        "static-environment",
                    ),
                )
                session_type, condition = _session_factorial_cell(
                    session_index
                )
                labels = np.asarray(
                    [
                        int(label_lookup.loc[(room.room_id, session_index, window)])
                        for window in range(WINDOWS_PER_SESSION)
                    ],
                    dtype=int,
                )
                if len(labels) != WINDOWS_PER_SESSION:
                    raise RuntimeError("RF session labels do not align")

                for profile in profiles:
                    selected_observations = []
                    first_observations = []
                    second_observations = []
                    snapshots = []
                    receiver_state = None
                    for window_id, label in enumerate(labels):
                        timestamp_s = float(
                            window_id
                            * config["session"]["window_interval_s"]
                        )
                        snapshot = channel_at(
                            environment,
                            humans if int(label) else (),
                            timestamp_s,
                        )
                        first = observe_csi(
                            snapshot,
                            environment,
                            profile,
                            rng_for(
                                master_seed,
                                "presence-rf-v2",
                                room.room_id,
                                session_index,
                                profile.profile_id,
                                window_id,
                                1,
                                "csi-observation",
                            ),
                            previous_state=receiver_state,
                        )
                        second = observe_csi(
                            snapshot,
                            environment,
                            profile,
                            rng_for(
                                master_seed,
                                "presence-rf-v2",
                                room.room_id,
                                session_index,
                                profile.profile_id,
                                window_id,
                                2,
                                "csi-observation",
                            ),
                            previous_state=first.state,
                        )
                        receiver_state = second.state
                        selected = first if first.available else second
                        selected_observations.append(selected)
                        first_observations.append(first)
                        second_observations.append(second)
                        snapshots.append(snapshot)

                    features = np.stack(
                        [
                            extract_rolling_csi_features(
                                selected_observations[: window + 1],
                                max_history=int(
                                    config["session"][
                                        "causal_history_windows"
                                    ]
                                ),
                            )
                            for window in range(WINDOWS_PER_SESSION)
                        ]
                    )
                    if features.shape != (
                        WINDOWS_PER_SESSION,
                        len(CSI_HISTORY_FEATURE_NAMES),
                    ):
                        raise RuntimeError("unexpected CSI feature shape")

                    for window_id in range(WINDOWS_PER_SESSION):
                        window_index = int(
                            window_lookup.loc[
                                (room.room_id, session_index, window_id)
                            ]
                        )
                        selected = selected_observations[window_id]
                        snapshot = snapshots[window_id]
                        csi_features.append(features[window_id])
                        rf_records.append(
                            {
                                "rf_row_index": rf_row_index,
                                "window_index": window_index,
                                "cohort": cohort,
                                "family": family,
                                "room_id": room.room_id,
                                "session_id": (
                                    f"{room.room_id}-session-"
                                    f"{session_index:05d}-{session_type}-"
                                    f"{condition}"
                                ),
                                "session_index": session_index,
                                "session_type": session_type,
                                "condition": condition,
                                "window_id": window_id,
                                "presence": int(labels[window_id]),
                                "network_profile": profile.profile_id,
                                "csi_available": int(selected.available),
                                "first_csi_available": int(
                                    first_observations[window_id].available
                                ),
                                "retry_csi_available": int(
                                    second_observations[window_id].available
                                ),
                                "true_snr_db": float(selected.true_snr_db),
                                "snr_estimate_db": (
                                    float(selected.snr_estimate_db)
                                    if selected.snr_estimate_db is not None
                                    else np.nan
                                ),
                                "blockage_db": float(snapshot.blockage_db),
                                "received_power_linear": float(
                                    snapshot.received_power_linear
                                ),
                            }
                        )
                        first_draws = draw_packet_randomness(
                            rng_for(
                                master_seed,
                                "presence-rf-v2",
                                room.room_id,
                                session_index,
                                profile.profile_id,
                                window_id,
                                1,
                                "packet-outcome",
                            )
                        )
                        second_draws = draw_packet_randomness(
                            rng_for(
                                master_seed,
                                "presence-rf-v2",
                                room.room_id,
                                session_index,
                                profile.profile_id,
                                window_id,
                                2,
                                "packet-outcome",
                            )
                        )
                        for report_id in REPORTS:
                            report = reports[report_id]
                            first_attempt = simulate_packet_attempt(
                                first_observations[window_id],
                                profile,
                                int(report["scheduled_bits"]),
                                draws=first_draws,
                            )
                            second_attempt = simulate_packet_attempt(
                                second_observations[window_id],
                                profile,
                                int(report["scheduled_bits"]),
                                draws=second_draws,
                            )
                            delivered = bool(
                                first_attempt.packet_success
                                or second_attempt.packet_success
                            )
                            attempts_used = (
                                1 if first_attempt.packet_success else 2
                            )
                            packet_records.append(
                                {
                                    "packet_row_index": packet_row_index,
                                    "rf_row_index": rf_row_index,
                                    "window_index": window_index,
                                    "room_id": room.room_id,
                                    "session_id": rf_records[-1]["session_id"],
                                    "session_index": session_index,
                                    "session_type": session_type,
                                    "condition": condition,
                                    "window_id": window_id,
                                    "presence": int(labels[window_id]),
                                    "network_profile": profile.profile_id,
                                    "report": report_id,
                                    "first_attempt_success": int(
                                        first_attempt.packet_success
                                    ),
                                    "retry_attempt_success": int(
                                        second_attempt.packet_success
                                    ),
                                    "payload_delivered": int(delivered),
                                    "attempts_used": attempts_used,
                                    "payload_values": int(
                                        report["payload_values"]
                                    ),
                                    "application_bits_per_attempt": int(
                                        report["application_bits"]
                                    ),
                                    "scheduled_bits_per_attempt": int(
                                        report["scheduled_bits"]
                                    ),
                                    "airtime_ms_per_attempt": float(
                                        report["airtime_ms"]
                                    ),
                                    "scheduled_bits_used": int(
                                        attempts_used
                                        * int(report["scheduled_bits"])
                                    ),
                                    "airtime_ms_used": float(
                                        attempts_used
                                        * float(report["airtime_ms"])
                                    ),
                                    "first_failure_reason": (
                                        first_attempt.failure_reason
                                    ),
                                    "retry_failure_reason": (
                                        second_attempt.failure_reason
                                        if not first_attempt.packet_success
                                        else "not_attempted"
                                    ),
                                }
                            )
                            packet_row_index += 1
                        rf_row_index += 1

    rf_rows = pd.DataFrame.from_records(rf_records)
    packets = pd.DataFrame.from_records(packet_records)
    feature_array = np.asarray(csi_features, dtype=np.float32)
    if not np.array_equal(
        rf_rows["rf_row_index"].to_numpy(dtype=int),
        np.arange(len(rf_rows)),
    ):
        raise RuntimeError("RF rows are not canonical")
    if len(feature_array) != len(rf_rows):
        raise RuntimeError("RF features do not align")
    expected_reports = packets.groupby("rf_row_index")["report"].agg(set)
    if not all(value == set(REPORTS) for value in expected_reports):
        raise RuntimeError("packet rows do not cover every report")
    # The shared draws and monotonic length-dependent decoder must never allow
    # a longer report to succeed where a shorter paired report failed.
    wide = packets.pivot(
        index="rf_row_index", columns="report", values="payload_delivered"
    )
    if np.any(wide["TFULL"].to_numpy() > wide["S1"].to_numpy()):
        raise RuntimeError("paired packet outcomes violate length monotonicity")

    np.savez_compressed(
        destination / "rf_arrays.npz",
        csi_features=feature_array,
    )
    rf_rows.to_csv(destination / "rf_rows.csv", index=False)
    packets.to_csv(destination / "packet_rows.csv", index=False)
    return {
        "rf_rows": int(len(rf_rows)),
        "packet_rows": int(len(packets)),
        "csi_feature_count": int(feature_array.shape[1]),
        "csi_availability": float(rf_rows["csi_available"].mean()),
        "coded_block_bits": float(profiles[0].coded_block_bits),
        "payload_delivery": {
            str(key): float(value)
            for key, value in packets.groupby("report")[
                "payload_delivered"
            ].mean().items()
        },
    }


def _load_rf_cohort(
    cohort: str,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    paths = _cohort_paths(cohort)
    with np.load(paths["rf_arrays"], allow_pickle=False) as archive:
        features = archive["csi_features"].astype(np.float32)
    rows = pd.read_csv(paths["rf_rows"])
    packets = pd.read_csv(paths["packet_rows"])
    if not np.array_equal(
        rows["rf_row_index"].to_numpy(dtype=int), np.arange(len(rows))
    ):
        raise RuntimeError(f"{cohort} RF rows are not canonical")
    if len(features) != len(rows):
        raise RuntimeError(f"{cohort} RF arrays do not align")
    return features, rows, packets


def _packet_budget(payload_values: int) -> dict[str, float | int]:
    """Return the configured illustrative PHY/application accounting."""

    if int(payload_values) not in {1, 8, TFULL_PAYLOAD_BYTES}:
        raise ValueError("payload_values must be 1, 8, or 72")
    cfg = packet_config()
    header_and_integrity_bytes = 12
    application_bits = 8 * (header_and_integrity_bytes + int(payload_values))
    bits_per_symbol = int(cfg["communication_subcarriers"]) * 2
    symbols = int(math.ceil(application_bits / bits_per_symbol))
    scheduled_bits = int(cfg["phy_overhead_equivalent_bits"]) + (
        symbols * bits_per_symbol
    )
    samples = (
        int(cfg["preamble_samples"])
        + int(cfg["guard_samples"])
        + symbols
        * (int(cfg["n_fft"]) + int(cfg["cyclic_prefix_samples"]))
    )
    airtime_ms = 1e3 * samples / float(cfg["sample_rate_hz"])
    return {
        "payload_values": int(payload_values),
        "application_bits": int(application_bits),
        "scheduled_bits": int(scheduled_bits),
        "ofdm_payload_symbols": int(symbols),
        "airtime_ms": float(airtime_ms),
    }


def _extra_trees(settings: dict[str, Any], seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=int(settings["trees"]),
        min_samples_leaf=int(settings["minimum_leaf"]),
        max_features=str(settings["max_features"]),
        class_weight=str(settings["class_weight"]),
        random_state=int(seed % (2**31)),
        n_jobs=-1,
    )


def _positive_probability(model: ExtraTreesClassifier, x: np.ndarray) -> np.ndarray:
    values = model.predict_proba(np.asarray(x, dtype=np.float32))
    result = np.zeros(len(values), dtype=float)
    for column, label in enumerate(model.classes_):
        if int(label) == 1:
            result = values[:, column].astype(float)
            break
    return np.clip(result, 0.0, 1.0)


def _fit_feature_quantizer(values: np.ndarray) -> dict[str, np.ndarray]:
    array = np.asarray(values, dtype=np.float32)
    low = np.percentile(array, 0.2, axis=0)
    high = np.percentile(array, 99.8, axis=0)
    high = np.maximum(high, low + 1e-4)
    return {"low": low.astype(np.float32), "high": high.astype(np.float32)}


def _quantize_reconstruct(
    values: np.ndarray, quantizer: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=np.float32)
    low = np.asarray(quantizer["low"], dtype=np.float32)
    high = np.asarray(quantizer["high"], dtype=np.float32)
    scaled = np.clip((array - low) / (high - low), 0.0, 1.0)
    encoded = np.rint(255.0 * scaled).astype(np.uint8)
    reconstructed = low + (encoded.astype(np.float32) / 255.0) * (
        high - low
    )
    return encoded, reconstructed.astype(np.float32)


def _quantize_score(scores: np.ndarray) -> np.ndarray:
    encoded = np.rint(np.clip(scores, 0.0, 1.0) * 255.0).astype(np.uint8)
    return encoded.astype(np.float64) / 255.0


def _profile_one_hot(profile_values: pd.Series | np.ndarray) -> np.ndarray:
    profile_ids = tuple(item["id"] for item in network_profiles())
    values = np.asarray(profile_values, dtype=object)
    result = np.zeros((len(values), len(profile_ids)), dtype=np.float32)
    for column, profile_id in enumerate(profile_ids):
        result[:, column] = (values == profile_id).astype(np.float32)
    if np.any(np.sum(result, axis=1) != 1):
        raise ValueError("RF rows contain an unknown network profile")
    return result


def _csi_model_matrix(features: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        (
            np.asarray(features, dtype=np.float32),
            _profile_one_hot(rows["network_profile"]),
        )
    ).astype(np.float32)


def _quality_aware_fusion_matrix(
    thermal_score: np.ndarray,
    csi_score: np.ndarray,
    csi_features: np.ndarray,
) -> np.ndarray:
    """Build fusion inputs after the availability router selects both experts.

    Availability flags are deliberately absent: they are identically one on
    the deployed fusion branch.  Missing-modality observations are routed to a
    single-expert branch before this function is called.
    """

    thermal = np.asarray(thermal_score, dtype=float)
    csi = np.asarray(csi_score, dtype=float)
    features = np.asarray(csi_features, dtype=np.float32)
    if thermal.ndim != 1 or csi.ndim != 1:
        raise ValueError("fusion scores must be one-dimensional")
    if len(thermal) != len(csi) or len(thermal) != len(features):
        raise ValueError("fusion inputs do not align")
    if features.ndim != 2 or features.shape[1] < 7:
        raise ValueError("CSI fusion features must contain seven quality fields")
    if (
        not np.all(np.isfinite(thermal))
        or not np.all(np.isfinite(csi))
        or not np.all(np.isfinite(features[:, -7:]))
    ):
        raise ValueError("the both-available fusion branch requires finite inputs")
    if (
        np.any((thermal < 0.0) | (thermal > 1.0))
        or np.any((csi < 0.0) | (csi > 1.0))
    ):
        raise ValueError("fusion expert scores must lie in [0, 1]")
    matrix = np.column_stack(
        (
            thermal,
            csi,
            2.0 * np.abs(thermal - 0.5),
            2.0 * np.abs(csi - 0.5),
            thermal - csi,
            thermal * csi,
            features[:, -7:],
        )
    ).astype(np.float32)
    if matrix.shape[1] != len(FUSION_FEATURE_NAMES):
        raise RuntimeError("registered fusion feature names do not align")
    return matrix


def _quantized_full_features(
    frames: np.ndarray,
    valid_masks: np.ndarray,
    windows: pd.DataFrame,
    pixel_quantizer: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct 8-bit thermal frames and honor the transmitted masks."""

    frame_array = np.asarray(frames, dtype=np.float32)
    mask_array = np.asarray(valid_masks, dtype=bool)
    if frame_array.ndim != 3 or frame_array.shape[1:] != (8, 8):
        raise ValueError("frames must have shape (windows, 8, 8)")
    if mask_array.shape != frame_array.shape:
        raise ValueError("valid_masks must have the same shape as frames")
    if len(windows) != len(frame_array):
        raise ValueError("windows, frames, and valid_masks must align")
    _, reconstructed = _quantize_reconstruct(
        frame_array.reshape(len(frame_array), -1),
        pixel_quantizer,
    )
    reconstructed_frames = reconstructed.reshape(-1, 8, 8)
    output = np.zeros(
        (
            len(frames),
            4 * 64 + 3 * 64 + 64 + 4 + 3 + 4 + 8,
        ),
        dtype=np.float32,
    )
    for _, group in windows.groupby("session_id", sort=False):
        indices = group.sort_values("window_id")["window_index"].to_numpy(
            dtype=int
        )
        features = extract_causal_features(
            reconstructed_frames[indices],
            mask_array[indices],
        )
        output[indices] = _full_thermal_feature_matrix(features)
    if not np.all(np.isfinite(output)):
        raise RuntimeError("quantized full-frame features are non-finite")
    return reconstructed_frames.astype(np.float32), output


def _fit_models() -> dict[str, Any]:
    """Fit grouped experts and report-matched, both-available fusion models."""

    config = _configuration()
    arrays, windows = _load_thermal_cohort("fit")
    csi_features, rf_rows, packets = _load_rf_cohort("fit")
    labels = windows["presence"].to_numpy(dtype=int)
    thermal_x = arrays["thermal_features"].astype(np.float32)
    compact_x = arrays["compact_features"].astype(np.float32)
    csi_x = _csi_model_matrix(csi_features, rf_rows)
    csi_labels = rf_rows["presence"].to_numpy(dtype=int)
    if not np.array_equal(csi_labels, labels[rf_rows["window_index"]]):
        raise RuntimeError("fit thermal and RF labels do not align")

    settings = config["models"]
    master_seed = int(config["cohorts"]["fit"]["master_seed"])
    group_folds = int(settings["group_folds"])
    unique_rooms = windows["room_id"].nunique()
    if unique_rooms < group_folds:
        raise ValueError("group_folds exceeds the number of fit rooms")

    thermal_oof = np.full(len(windows), np.nan, dtype=float)
    compact_oof = np.full(len(windows), np.nan, dtype=float)
    tfull_oof = np.full(len(windows), np.nan, dtype=float)
    csi_oof = np.full(len(rf_rows), np.nan, dtype=float)
    tfull_link_oof = np.full(len(packets), np.nan, dtype=float)
    splitter = GroupKFold(n_splits=group_folds)
    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(
            thermal_x,
            labels,
            groups=windows["room_id"].to_numpy(),
        )
    ):
        held_rooms = set(windows.iloc[test_indices]["room_id"])
        csi_train = ~rf_rows["room_id"].isin(held_rooms).to_numpy()
        csi_test = rf_rows["room_id"].isin(held_rooms).to_numpy()
        thermal_fold = _extra_trees(
            settings["thermal_extra_trees"],
            seed_for(master_seed, "presence-v2", "thermal-oof", fold),
        ).fit(thermal_x[train_indices], labels[train_indices])
        compact_fold_quantizer = _fit_feature_quantizer(
            compact_x[train_indices]
        )
        _, compact_fold_x = _quantize_reconstruct(
            compact_x, compact_fold_quantizer
        )
        compact_fold = _extra_trees(
            settings["compact_extra_trees"],
            seed_for(master_seed, "presence-v2", "compact-oof", fold),
        ).fit(
            compact_fold_x[train_indices],
            labels[train_indices],
        )
        csi_fold = _extra_trees(
            settings["csi_extra_trees"],
            seed_for(master_seed, "presence-v2", "csi-oof", fold),
        ).fit(csi_x[csi_train], csi_labels[csi_train])
        pixel_fold_quantizer = _fit_feature_quantizer(
            arrays["frames_c"][train_indices].reshape(len(train_indices), -1)
        )
        fold_reconstructed_frames, fold_tfull_x = _quantized_full_features(
            arrays["frames_c"],
            arrays["valid_masks"],
            windows,
            pixel_fold_quantizer,
        )
        thermal_oof[test_indices] = _positive_probability(
            thermal_fold, thermal_x[test_indices]
        )
        compact_oof[test_indices] = _positive_probability(
            compact_fold, compact_fold_x[test_indices]
        )
        tfull_oof[test_indices] = _positive_probability(
            thermal_fold, fold_tfull_x[test_indices]
        )
        csi_oof[csi_test] = _positive_probability(csi_fold, csi_x[csi_test])
        held_packet_positions = np.flatnonzero(
            packets["room_id"].isin(held_rooms).to_numpy()
        )
        held_packets = packets.iloc[held_packet_positions].reset_index(
            drop=True
        )
        held_link_scores = _linked_tfull_scores(
            held_packets,
            fold_reconstructed_frames,
            thermal_fold,
        )
        tfull_link_oof[held_packet_positions] = held_link_scores
    if not all(
        np.all(np.isfinite(values))
        for values in (thermal_oof, compact_oof, tfull_oof, csi_oof)
    ):
        raise RuntimeError("out-of-fold expert predictions are incomplete")
    tfull_packet = packets["report"].eq("TFULL").to_numpy()
    tfull_delivered = (
        tfull_packet & packets["payload_delivered"].to_numpy(dtype=bool)
    )
    if not np.array_equal(
        np.isfinite(tfull_link_oof),
        tfull_delivered,
    ):
        raise RuntimeError(
            "cross-fitted TFULL scores must exist exactly for delivered frames"
        )

    thermal_model = _extra_trees(
        settings["thermal_extra_trees"],
        seed_for(master_seed, "presence-v2", "thermal-full"),
    ).fit(thermal_x, labels)
    csi_model = _extra_trees(
        settings["csi_extra_trees"],
        seed_for(master_seed, "presence-v2", "csi-full"),
    ).fit(csi_x, csi_labels)

    compact_quantizer = _fit_feature_quantizer(compact_x)
    _, compact_reconstructed = _quantize_reconstruct(
        compact_x, compact_quantizer
    )
    compact_model = _extra_trees(
        settings["compact_extra_trees"],
        seed_for(master_seed, "presence-v2", "compact-full"),
    ).fit(compact_reconstructed, labels)

    pixel_values = arrays["frames_c"].reshape(len(windows), -1)
    pixel_quantizer = _fit_feature_quantizer(pixel_values)

    packet_training = packets.merge(
        rf_rows[["rf_row_index", "csi_available"]],
        on="rf_row_index",
        how="left",
        validate="many_to_one",
    )
    if packet_training["csi_available"].isna().any():
        raise RuntimeError("fit packet rows lack CSI availability")
    if np.any(
        packet_training["payload_delivered"].to_numpy(dtype=bool)
        & ~packet_training["csi_available"].to_numpy(dtype=bool)
    ):
        raise RuntimeError(
            "payload delivery without a synchronized CSI preamble violates "
            "the registered availability router"
        )
    packet_rf_indices = packet_training["rf_row_index"].to_numpy(dtype=int)
    packet_window_indices = packet_training["window_index"].to_numpy(dtype=int)
    report_oof_scores = {
        "S1": _quantize_score(thermal_oof)[packet_window_indices],
        "K8": compact_oof[packet_window_indices],
        "TFULL": tfull_link_oof,
    }
    fusion_models: dict[str, ExtraTreesClassifier] = {}
    fusion_training_metadata: dict[str, Any] = {}
    for report in REPORTS:
        report_mask = packet_training["report"].eq(report).to_numpy()
        both_available = (
            report_mask
            & packet_training["payload_delivered"].to_numpy(dtype=bool)
            & packet_training["csi_available"].to_numpy(dtype=bool)
            & np.isfinite(report_oof_scores[report])
        )
        report_labels = packet_training.loc[
            both_available, "presence"
        ].to_numpy(dtype=int)
        if set(np.unique(report_labels)) != {0, 1}:
            raise RuntimeError(
                f"{report} fusion training branch does not contain both classes"
            )
        fusion_x = _quality_aware_fusion_matrix(
            report_oof_scores[report][both_available],
            csi_oof[packet_rf_indices[both_available]],
            csi_features[packet_rf_indices[both_available]],
        )
        fusion_models[report] = _extra_trees(
            settings["fusion_extra_trees"],
            seed_for(
                master_seed,
                "presence-v2",
                "fusion-full",
                report,
            ),
        ).fit(fusion_x, report_labels)
        branch_rows = packet_training.loc[both_available]
        fusion_training_metadata[report] = {
            "raw_thermal_source": {
                "S1": "grouped_oof_quantized_local_score",
                "K8": "grouped_oof_quantized_feature_model_score",
                "TFULL": (
                    "grouped_oof_causal_link_conditioned_delivered_frame_score"
                ),
            }[report],
            "observations": int(np.sum(both_available)),
            "class_counts": {
                str(label): int(np.sum(report_labels == label))
                for label in (0, 1)
            },
            "rooms": sorted(branch_rows["room_id"].unique().tolist()),
            "room_count": int(branch_rows["room_id"].nunique()),
        }

    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    model_metadata = {
        "link": {
            "coded_block_bits": float(
                _link_profiles_for_presence_v2()[0].coded_block_bits
            ),
            "source": "configs/packet.yaml",
        },
        "fusion": {
            "schema_version": 2,
            "training_cohort": "fit",
            "cross_fitting": {
                "unit": "room_id",
                "folds": group_folds,
                "base_predictions": "grouped_out_of_fold",
            },
            "router": {
                "learned_fusion": (
                    "payload_delivered and synchronized_csi_available"
                ),
                "csi_only": (
                    "payload_not_delivered and synchronized_csi_available"
                ),
                "unresolved": (
                    "payload_not_delivered and synchronized_csi_unavailable"
                ),
                "thermal_only": (
                    "structurally_unreachable because every delivered payload "
                    "requires a synchronized preamble"
                ),
            },
            "feature_names": list(FUSION_FEATURE_NAMES),
            "availability_flags_in_model": False,
            "report_specific_models": True,
            "reports": fusion_training_metadata,
        }
    }
    bundle = {
        "release_id": config["release_id"],
        "thermal_model": thermal_model,
        "compact_model": compact_model,
        "csi_model": csi_model,
        "fusion_models": fusion_models,
        "compact_quantizer": compact_quantizer,
        "pixel_quantizer": pixel_quantizer,
        "calibrators": {},
        "calibration_metadata": {},
        "policies": {},
        "fit_rooms": sorted(windows["room_id"].unique().tolist()),
        "feature_dimensions": {
            "thermal": int(thermal_x.shape[1]),
            "compact": int(compact_x.shape[1]),
            "csi": int(csi_x.shape[1]),
            "fusion": {
                report: len(FUSION_FEATURE_NAMES) for report in REPORTS
            },
        },
        "model_metadata": model_metadata,
        "synthetic_only": True,
    }
    joblib.dump(bundle, MODEL_ROOT / "pipeline.joblib")

    diagnostics = {
        "thermal_oof": _room_macro_metrics(
            windows.assign(score=_quantize_score(thermal_oof)), "score"
        ),
        "csi_oof": _room_macro_metrics(
            rf_rows.assign(score=csi_oof), "score"
        ),
        "compact_oof": _room_macro_metrics(
            windows.assign(score=compact_oof), "score"
        ),
        "tfull_oof": _room_macro_metrics(
            windows.assign(score=tfull_oof), "score"
        ),
        "fit_room_count": int(unique_rooms),
        "group_folds": group_folds,
        "fusion_training": model_metadata["fusion"],
    }
    _json_dump(RESULT_ROOT / "fit_grouped_diagnostics.json", diagnostics)
    return bundle


def _raw_cohort_scores(
    cohort: str,
    bundle: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    arrays, windows = _load_thermal_cohort(cohort)
    csi_features, rf_rows, packets = _load_rf_cohort(cohort)
    _, compact_reconstructed = _quantize_reconstruct(
        arrays["compact_features"], bundle["compact_quantizer"]
    )
    reconstructed_frames, tfull_features = _quantized_full_features(
        arrays["frames_c"],
        arrays["valid_masks"],
        windows,
        bundle["pixel_quantizer"],
    )
    thermal_raw = _quantize_score(
        _positive_probability(
            bundle["thermal_model"], arrays["thermal_features"]
        )
    )
    compact_raw = _positive_probability(
        bundle["compact_model"], compact_reconstructed
    )
    tfull_raw = _positive_probability(
        bundle["thermal_model"], tfull_features
    )
    csi_raw = _positive_probability(
        bundle["csi_model"], _csi_model_matrix(csi_features, rf_rows)
    )
    return rf_rows, {
        "thermal_raw": thermal_raw,
        "compact_raw": compact_raw,
        "tfull_raw": tfull_raw,
        "csi_raw": csi_raw,
        "csi_features": csi_features,
        "packets": packets,
        "windows": windows,
        "reconstructed_frames": reconstructed_frames,
    }


def _selection_room_partitions(
    windows: pd.DataFrame,
) -> dict[str, tuple[str, ...] | tuple[int, ...]]:
    """Resolve and validate the disjoint Room-C calibration/gate partitions."""

    config = _configuration()["cohorts"]["selection"]
    master_seed = int(config["master_seed"])
    calibration_indices = tuple(
        int(value) for value in config["calibration_room_indices"]
    )
    gate_indices = tuple(int(value) for value in config["gate_room_indices"])
    if (
        len(set(calibration_indices)) != len(calibration_indices)
        or len(set(gate_indices)) != len(gate_indices)
    ):
        raise ValueError("Room-C partition indices must be unique")
    if set(calibration_indices).intersection(gate_indices):
        raise ValueError("Room-C calibration and gate partitions overlap")

    def room_id(index: int) -> str:
        return f"C-v2-m{master_seed}-r{index:05d}"

    calibration_ids = tuple(room_id(index) for index in calibration_indices)
    gate_ids = tuple(room_id(index) for index in gate_indices)
    observed = set(windows["room_id"].astype(str).unique())
    expected = set(calibration_ids).union(gate_ids)
    if observed != expected:
        missing = sorted(expected.difference(observed))
        unexpected = sorted(observed.difference(expected))
        raise RuntimeError(
            "Room-C rows do not match the registered partition; "
            f"missing={missing}, unexpected={unexpected}"
        )
    if "room_index" in windows:
        observed_pairs = set(
            zip(
                windows["room_id"].astype(str),
                windows["room_index"].astype(int),
            )
        )
        expected_pairs = {
            (room_id(index), index)
            for index in calibration_indices + gate_indices
        }
        if observed_pairs != expected_pairs:
            raise RuntimeError("Room-C room IDs and indices are inconsistent")
    return {
        "calibration_indices": calibration_indices,
        "gate_indices": gate_indices,
        "calibration_ids": calibration_ids,
        "gate_ids": gate_ids,
    }


def _fit_calibrators(bundle: dict[str, Any]) -> dict[str, Any]:
    """Fit local and branch-matched maps on designated Room-C calibration rooms."""

    rf_rows, raw = _raw_cohort_scores("selection", bundle)
    windows = raw["windows"]
    partitions = _selection_room_partitions(windows)
    calibration_rooms = set(partitions["calibration_ids"])
    receiver = _raw_receiver_frame(rf_rows, raw, bundle)
    calibrators: dict[str, PlattCalibrator] = {}
    records: dict[str, Any] = {}

    def register(
        key: str,
        scores: np.ndarray,
        labels: np.ndarray,
        room_ids: pd.Series | np.ndarray,
        *,
        role: str,
        raw_source: str,
        report: str | None = None,
        branch: str | None = None,
    ) -> None:
        score_values = np.asarray(scores, dtype=float)
        label_values = np.asarray(labels, dtype=int)
        room_values = np.asarray(room_ids, dtype=object)
        if not (
            len(score_values) == len(label_values) == len(room_values)
        ):
            raise ValueError(f"{key} calibration rows do not align")
        if not len(score_values) or not np.all(np.isfinite(score_values)):
            raise RuntimeError(
                f"{key} calibration requires nonempty finite raw scores"
            )
        if set(np.unique(label_values)) != {0, 1}:
            raise RuntimeError(
                f"{key} calibration branch does not contain both classes"
            )
        used_rooms = set(str(value) for value in room_values)
        if not used_rooms or not used_rooms.issubset(calibration_rooms):
            raise RuntimeError(
                f"{key} calibration accessed a noncalibration Room-C row"
            )
        calibrators[key] = fit_platt_calibrator(
            score_values,
            label_values,
        )
        records[key] = {
            "role": role,
            "report": report,
            "receiver_branch": branch,
            "raw_source": raw_source,
            "observations": int(len(score_values)),
            "class_counts": {
                str(label): int(np.sum(label_values == label))
                for label in (0, 1)
            },
            "room_ids": sorted(used_rooms),
            "room_count": int(len(used_rooms)),
        }

    window_calibration = windows["room_id"].isin(calibration_rooms).to_numpy()
    window_labels = windows.loc[window_calibration, "presence"].to_numpy(
        dtype=int
    )
    window_rooms = windows.loc[window_calibration, "room_id"]
    for key, source, description in (
        ("thermal", "thermal_raw", "local_quantized_s1_score"),
        ("compact", "compact_raw", "local_quantized_k8_feature_score"),
        ("tfull", "tfull_raw", "local_link_agnostic_tfull_score"),
    ):
        register(
            key,
            raw[source][window_calibration],
            window_labels,
            window_rooms,
            role="local_expert",
            raw_source=description,
        )

    rf_calibration = rf_rows["room_id"].isin(calibration_rooms).to_numpy()
    csi_calibration = (
        rf_calibration
        & rf_rows["csi_available"].to_numpy(dtype=bool)
    )
    register(
        "csi",
        raw["csi_raw"][csi_calibration],
        rf_rows.loc[csi_calibration, "presence"].to_numpy(dtype=int),
        rf_rows.loc[csi_calibration, "room_id"],
        role="local_expert",
        raw_source="synchronized_csi_expert_score",
    )

    receiver_calibration = receiver["room_id"].isin(calibration_rooms)
    for report in REPORTS:
        fusion_branch = (
            receiver_calibration
            & receiver["report"].eq(report)
            & receiver["receiver_branch"].eq("learned_fusion")
        )
        for modality, raw_column in (
            ("thermal", "thermal_raw"),
            ("csi", "csi_raw"),
        ):
            register(
                _component_calibrator_key(report, modality),
                receiver.loc[fusion_branch, raw_column].to_numpy(dtype=float),
                receiver.loc[fusion_branch, "presence"].to_numpy(dtype=int),
                receiver.loc[fusion_branch, "room_id"],
                role="branch_matched_component",
                report=report,
                branch="learned_fusion",
                raw_source=(
                    "causal_tfull_score_reconstructed_from_frames_delivered_on_link"
                    if report == "TFULL" and modality == "thermal"
                    else f"{modality}_expert_score_conditioned_on_both_available"
                ),
            )
        for branch in DEPLOYED_RECEIVER_BRANCHES:
            branch_mask = (
                receiver_calibration
                & receiver["report"].eq(report)
                & receiver["receiver_branch"].eq(branch)
            )
            raw_column = (
                "fusion_raw" if branch == "learned_fusion" else "csi_raw"
            )
            register(
                _receiver_calibrator_key(report, branch),
                receiver.loc[branch_mask, raw_column].to_numpy(dtype=float),
                receiver.loc[branch_mask, "presence"].to_numpy(dtype=int),
                receiver.loc[branch_mask, "room_id"],
                role="receiver_branch",
                report=report,
                branch=branch,
                raw_source=(
                    "report_specific_quality_aware_fusion_score"
                    if branch == "learned_fusion"
                    else "csi_expert_score_conditioned_on_report_nondelivery"
                ),
            )
    if set(calibrators) != _expected_calibrator_keys():
        raise RuntimeError("frozen calibrator registry is incomplete")

    metadata = {
        "schema_version": 2,
        "cohort": "selection",
        "room_family": "C",
        "partition": {
            "calibration_room_indices": list(
                partitions["calibration_indices"]
            ),
            "calibration_room_ids": list(partitions["calibration_ids"]),
            "gate_room_indices_excluded": list(partitions["gate_indices"]),
            "gate_room_ids_excluded": list(partitions["gate_ids"]),
        },
        "receiver_router": {
            "learned_fusion": (
                "payload_delivered and synchronized_csi_available"
            ),
            "csi_only": (
                "payload_not_delivered and synchronized_csi_available"
            ),
            "unresolved": (
                "payload_not_delivered and synchronized_csi_unavailable"
            ),
            "thermal_only": {
                "status": "structurally_unreachable",
                "reason": (
                    "payload delivery requires a synchronized preamble in the "
                    "registered shared-link packet model"
                ),
            },
        },
        "fit_records": records,
    }
    bundle["calibrators"] = calibrators
    bundle["calibration_metadata"] = metadata
    joblib.dump(bundle, MODEL_ROOT / "pipeline.joblib")
    _json_dump(
        RESULT_ROOT / "room_c_calibrators.json",
        {
            **metadata,
            "calibrators": {
                name: asdict(calibrator)
                for name, calibrator in calibrators.items()
            },
        },
    )
    return bundle


def _linked_tfull_scores(
    packet_frame: pd.DataFrame,
    reconstructed_frames: np.ndarray,
    model: ExtraTreesClassifier,
) -> np.ndarray:
    """Decode TFULL causally using only frames delivered by each link.

    Feature extraction remains separate for every room/session/link history,
    but inference is batched across all delivered TFULL rows.  Computing the
    complete causal feature sequence for a group is equivalent to repeatedly
    computing its prefixes because :func:`extract_causal_features` never uses
    future frames.
    """

    working = packet_frame.reset_index(drop=True)
    result = np.full(len(working), np.nan, dtype=float)
    tfull = working[working["report"].eq("TFULL")]
    feature_batches: list[np.ndarray] = []
    position_batches: list[np.ndarray] = []
    for _, group in tfull.groupby(
        ["room_id", "session_id", "network_profile"], sort=False
    ):
        ordered = group.sort_values("window_id")
        delivered = ordered["payload_delivered"].to_numpy(dtype=bool)
        if not np.any(delivered):
            continue

        source_frames = np.asarray(
            reconstructed_frames[
                ordered["window_index"].to_numpy(dtype=int)
            ],
            dtype=np.float32,
        )
        sequence_frames = np.zeros(
            (len(ordered), 8, 8),
            dtype=np.float32,
        )
        sequence_masks = np.zeros_like(sequence_frames, dtype=bool)

        # A missing frame repeats the last received image, exactly as the
        # deployed decoder did, while its false mask prevents that repeated
        # image from contributing as a newly observed frame.
        last_received_position = np.maximum.accumulate(
            np.where(delivered, np.arange(len(ordered)), -1)
        )
        history_exists = last_received_position >= 0
        sequence_frames[history_exists] = source_frames[
            last_received_position[history_exists]
        ]
        sequence_masks[delivered] = True

        features = extract_causal_features(
            sequence_frames,
            sequence_masks,
        )
        feature_matrix = _full_thermal_feature_matrix(features)
        feature_batches.append(feature_matrix[delivered])
        position_batches.append(
            ordered.index.to_numpy(dtype=int)[delivered]
        )

    if feature_batches:
        positions = np.concatenate(position_batches)
        result[positions] = _positive_probability(
            model,
            np.concatenate(feature_batches, axis=0),
        )
    delivered = (
        working["report"].eq("TFULL").to_numpy()
        & working["payload_delivered"].to_numpy(dtype=bool)
    )
    if not np.array_equal(np.isfinite(result), delivered):
        raise RuntimeError(
            "link-conditioned TFULL scores must match delivered TFULL rows"
        )
    return result


def _raw_receiver_frame(
    rf_rows: pd.DataFrame,
    raw: dict[str, np.ndarray | pd.DataFrame],
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """Assemble deployed raw-score branches before any calibration is fitted."""

    fusion_models = bundle.get("fusion_models")
    if not isinstance(fusion_models, dict) or set(fusion_models) != set(REPORTS):
        raise RuntimeError("the model bundle lacks report-specific fusion models")
    packets = raw["packets"].copy()
    if not isinstance(packets, pd.DataFrame):
        raise TypeError("raw packet rows must be a DataFrame")
    packets = packets.merge(
        rf_rows[
            [
                "rf_row_index",
                "csi_available",
                "true_snr_db",
                "snr_estimate_db",
                "blockage_db",
            ]
        ],
        on="rf_row_index",
        how="left",
        validate="many_to_one",
    )
    if packets["csi_available"].isna().any():
        raise RuntimeError("packet rows lack matched CSI availability")
    rf_indices = packets["rf_row_index"].to_numpy(dtype=int)
    window_indices = packets["window_index"].to_numpy(dtype=int)
    csi_features = np.asarray(raw["csi_features"], dtype=np.float32)
    csi_raw = np.asarray(raw["csi_raw"], dtype=float)[rf_indices]
    report_thermal_raw = np.select(
        (
            packets["report"].eq("S1").to_numpy(),
            packets["report"].eq("K8").to_numpy(),
            packets["report"].eq("TFULL").to_numpy(),
        ),
        (
            np.asarray(raw["thermal_raw"], dtype=float)[window_indices],
            np.asarray(raw["compact_raw"], dtype=float)[window_indices],
            np.asarray(raw["tfull_raw"], dtype=float)[window_indices],
        ),
        default=np.nan,
    ).astype(float)
    tfull_link_raw = _linked_tfull_scores(
        packets,
        np.asarray(raw["reconstructed_frames"], dtype=np.float32),
        bundle["thermal_model"],
    )
    tfull_rows = packets["report"].eq("TFULL").to_numpy()
    report_thermal_raw[tfull_rows] = tfull_link_raw[tfull_rows]

    payload_delivered = packets["payload_delivered"].to_numpy(dtype=bool)
    thermal_available = payload_delivered & np.isfinite(report_thermal_raw)
    csi_available = packets["csi_available"].to_numpy(dtype=bool)
    if np.any(payload_delivered & ~csi_available):
        raise RuntimeError(
            "payload delivery without synchronized CSI violates the registered "
            "shared-preamble receiver router"
        )
    if not np.array_equal(thermal_available, payload_delivered):
        raise RuntimeError("every delivered report must yield a thermal score")

    both = thermal_available & csi_available
    csi_only = ~thermal_available & csi_available
    unresolved = ~thermal_available & ~csi_available
    if not np.all(both | csi_only | unresolved):
        raise RuntimeError("receiver availability branches are not exhaustive")

    fusion_raw = np.full(len(packets), np.nan, dtype=float)
    for report in REPORTS:
        use = packets["report"].eq(report).to_numpy() & both
        if not np.any(use):
            raise RuntimeError(f"{report} has no both-available receiver rows")
        fusion_raw[use] = _positive_probability(
            fusion_models[report],
            _quality_aware_fusion_matrix(
                report_thermal_raw[use],
                csi_raw[use],
                csi_features[rf_indices[use]],
            ),
        )
    receiver_raw = np.full(len(packets), np.nan, dtype=float)
    receiver_raw[both] = fusion_raw[both]
    receiver_raw[csi_only] = csi_raw[csi_only]
    branch = np.full(len(packets), "unresolved", dtype=object)
    branch[both] = "learned_fusion"
    branch[csi_only] = "csi_only"

    packets["thermal_raw"] = report_thermal_raw
    packets["csi_raw"] = csi_raw
    packets["fusion_raw"] = fusion_raw
    packets["receiver_raw"] = receiver_raw
    packets["receiver_branch"] = branch
    packets["thermal_available"] = thermal_available.astype(int)
    packets["qualified_csi_available"] = csi_available.astype(int)
    return packets


def _calibrated_receiver_frame(
    cohort: str,
    bundle: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create local expert rows and end-to-end report rows for one cohort."""

    rf_rows, raw = _raw_cohort_scores(cohort, bundle)
    windows = raw["windows"].copy()
    calibrators: dict[str, PlattCalibrator] = bundle["calibrators"]
    if set(calibrators) != _expected_calibrator_keys():
        raise RuntimeError("the model bundle lacks the frozen calibrators")
    if not bundle.get("calibration_metadata"):
        raise RuntimeError("the model bundle lacks calibration provenance")

    windows["s1_raw"] = raw["thermal_raw"]
    windows["k8_raw"] = raw["compact_raw"]
    windows["tfull_raw"] = raw["tfull_raw"]
    windows["s1_score"] = apply_platt_calibration(
        windows["s1_raw"], calibrators["thermal"]
    )
    windows["k8_score"] = apply_platt_calibration(
        windows["k8_raw"], calibrators["compact"]
    )
    windows["tfull_score"] = apply_platt_calibration(
        windows["tfull_raw"], calibrators["tfull"]
    )

    packets = _raw_receiver_frame(rf_rows, raw, bundle)
    thermal_component_calibrators = {
        report: calibrators[_component_calibrator_key(report, "thermal")]
        for report in REPORTS
    }
    thermal_score = np.full(len(packets), np.nan, dtype=float)
    csi_score = np.full(len(packets), np.nan, dtype=float)
    learned_fusion_score = np.full(len(packets), np.nan, dtype=float)
    receiver_score = np.full(len(packets), np.nan, dtype=float)
    calibrator_key = np.full(len(packets), "none", dtype=object)
    thermal_available = packets["thermal_available"].to_numpy(dtype=bool)
    learned_branch = packets["receiver_branch"].eq(
        "learned_fusion"
    ).to_numpy()
    csi_only_branch = packets["receiver_branch"].eq("csi_only").to_numpy()

    for report in REPORTS:
        report_mask = packets["report"].eq(report).to_numpy()
        component_rows = report_mask & thermal_available
        thermal_score[component_rows] = apply_platt_calibration(
            packets.loc[component_rows, "thermal_raw"].to_numpy(dtype=float),
            thermal_component_calibrators[report],
        )
        fusion_rows = report_mask & learned_branch
        csi_score[fusion_rows] = apply_platt_calibration(
            packets.loc[fusion_rows, "csi_raw"].to_numpy(dtype=float),
            calibrators[_component_calibrator_key(report, "csi")],
        )
        fusion_key = _receiver_calibrator_key(report, "learned_fusion")
        learned_fusion_score[fusion_rows] = apply_platt_calibration(
            packets.loc[fusion_rows, "fusion_raw"].to_numpy(dtype=float),
            calibrators[fusion_key],
        )
        receiver_score[fusion_rows] = learned_fusion_score[fusion_rows]
        calibrator_key[fusion_rows] = fusion_key

        csi_rows = report_mask & csi_only_branch
        csi_key = _receiver_calibrator_key(report, "csi_only")
        receiver_score[csi_rows] = apply_platt_calibration(
            packets.loc[csi_rows, "csi_raw"].to_numpy(dtype=float),
            calibrators[csi_key],
        )
        csi_score[csi_rows] = receiver_score[csi_rows]
        calibrator_key[csi_rows] = csi_key
    if not np.array_equal(
        np.isfinite(receiver_score),
        learned_branch | csi_only_branch,
    ):
        raise RuntimeError("calibrated receiver scores do not match routed evidence")
    packets["thermal_score"] = thermal_score
    packets["csi_score"] = csi_score
    packets["learned_fusion_score"] = learned_fusion_score
    packets["receiver_score"] = receiver_score
    packets["receiver_calibrator_key"] = calibrator_key
    return windows, packets


def _fit_room_c_policy(
    bundle: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Freeze the three-way receiver policy using only gate Room-C rooms."""

    config = _configuration()
    windows, receiver = _calibrated_receiver_frame("selection", bundle)
    partitions = _selection_room_partitions(windows)
    calibration_room_ids = tuple(partitions["calibration_ids"])
    gate_room_ids = tuple(partitions["gate_ids"])
    fusion_baselines = fit_fusion_baseline_artifact(
        receiver,
        calibration_room_ids=calibration_room_ids,
        policy_room_ids=gate_room_ids,
    )
    _json_dump(
        RESULT_ROOT / "room_c_fusion_baselines.json",
        fusion_baselines,
    )
    gate_windows = windows[windows["room_id"].isin(gate_room_ids)].copy()
    gate_receiver = receiver[
        receiver["room_id"].isin(gate_room_ids)
    ].copy()
    if set(gate_windows["room_id"]).intersection(calibration_room_ids):
        raise RuntimeError("Room-C policy rows overlap calibration rooms")
    s1 = gate_receiver[gate_receiver["report"].eq("S1")].copy()
    finite = np.isfinite(s1["receiver_score"].to_numpy(dtype=float))
    evidence_coverage = float(np.mean(finite))
    labels = s1["presence"].to_numpy(dtype=int)
    absence = labels == 0
    presence = labels == 1
    absence_evidence_coverage = float(np.mean(finite[absence]))
    presence_evidence_coverage = float(np.mean(finite[presence]))
    requested_coverage = float(
        config["receiver"]["minimum_selection_coverage"]
    )
    if min(
        evidence_coverage,
        absence_evidence_coverage,
        presence_evidence_coverage,
    ) < requested_coverage:
        raise RuntimeError(
            "Room-C overall or class-specific evidence availability is below "
            "the prespecified coverage target"
        )
    conditional_overall_minimum = min(
        1.0, requested_coverage / max(evidence_coverage, 1e-12)
    )
    conditional_absence_minimum = min(
        1.0,
        requested_coverage / max(absence_evidence_coverage, 1e-12),
    )
    conditional_presence_minimum = min(
        1.0,
        requested_coverage / max(presence_evidence_coverage, 1e-12),
    )
    selection = select_two_sided_reject_region(
        s1.loc[finite, "presence"].to_numpy(dtype=int),
        s1.loc[finite, "receiver_score"].to_numpy(dtype=float),
        min_coverage=conditional_overall_minimum,
        min_sensitivity=0.70 / max(presence_evidence_coverage, 1e-12),
        min_specificity=0.70 / max(absence_evidence_coverage, 1e-12),
        min_absence_coverage=conditional_absence_minimum,
        min_presence_coverage=conditional_presence_minimum,
        objective="resolved_balanced_accuracy",
    )
    bundle["policies"]["receiver"] = selection.policy
    joblib.dump(bundle, MODEL_ROOT / "pipeline.joblib")
    _json_dump(
        RESULT_ROOT / "room_c_receiver_policy.json",
        {
            "policy": asdict(selection.policy),
            "selection_metrics_on_finite_evidence": dict(
                selection.selection_metrics
            ),
            "evidence_coverage_before_rejection": evidence_coverage,
            "absence_evidence_coverage_before_rejection": (
                absence_evidence_coverage
            ),
            "presence_evidence_coverage_before_rejection": (
                presence_evidence_coverage
            ),
            "conditional_coverage_constraints": {
                "overall": conditional_overall_minimum,
                "absence": conditional_absence_minimum,
                "presence": conditional_presence_minimum,
            },
            "search": {
                "method": (
                    "exhaustive_empirical_two_sided_boundary_search"
                ),
                "candidate_source": (
                    "all_unique_finite_gate_subset_score_boundaries"
                ),
                "objective": selection.objective,
                "tie_break_order": [
                    "conservative_balanced_accuracy",
                    "coverage",
                    "narrower_reject_interval",
                    "threshold_closer_to_0.5",
                    "lower_bounds",
                ],
                "fixed_candidate_grid_used": False,
            },
            "room_partition": {
                "calibration_room_ids_excluded": list(
                    calibration_room_ids
                ),
                "gate_room_ids_used": list(gate_room_ids),
            },
            "requested_overall_coverage": requested_coverage,
            "requested_class_coverage": requested_coverage,
            "candidates_evaluated": selection.candidates_evaluated,
            "feasible_candidates": selection.feasible_candidates,
        },
    )
    return bundle, gate_windows, gate_receiver


def _apply_policy(
    frame: pd.DataFrame, policy: RejectPolicy
) -> pd.DataFrame:
    result = frame.copy()
    decisions, resolved = policy.apply(
        result["receiver_score"].to_numpy(dtype=float)
    )
    result["decision"] = decisions
    result["resolved"] = resolved.astype(int)
    return result


def _binary_metrics_for_frame(
    frame: pd.DataFrame,
    score_column: str,
    *,
    decision_column: str | None = None,
    resolved_column: str | None = None,
) -> dict[str, float | int]:
    decisions = (
        frame[decision_column].to_numpy(dtype=float)
        if decision_column is not None
        else None
    )
    resolved = (
        frame[resolved_column].to_numpy(dtype=bool)
        if resolved_column is not None
        else None
    )
    return binary_selective_metrics(
        frame["presence"].to_numpy(dtype=int),
        frame[score_column].to_numpy(dtype=float),
        decisions,
        resolved,
    )


def _gate_diagnostics(
    bundle: dict[str, Any],
    gate_windows: pd.DataFrame,
    gate_receiver: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate every predeclared adequacy gate without accessing Room D."""

    config = _configuration()
    gate = config["adequacy_gates"]
    policy: RejectPolicy = bundle["policies"]["receiver"]
    applied = _apply_policy(gate_receiver, policy)
    s1 = applied[applied["report"].eq("S1")].copy()

    thermal = _binary_metrics_for_frame(gate_windows, "s1_score")
    rf_unique = (
        gate_receiver.sort_values("report")
        .drop_duplicates("rf_row_index")
        .copy()
    )
    rf_unique["csi_score"] = apply_platt_calibration(
        rf_unique["csi_raw"].to_numpy(dtype=float),
        bundle["calibrators"]["csi"],
    )
    csi_available_rows = rf_unique[
        rf_unique["csi_available"].eq(1)
    ].copy()
    csi = _binary_metrics_for_frame(csi_available_rows, "csi_score")
    csi["coverage"] = float(rf_unique["csi_available"].mean())
    system = _binary_metrics_for_frame(
        s1,
        "receiver_score",
        decision_column="decision",
        resolved_column="resolved",
    )

    degraded = s1[
        s1["condition"].isin(
            [
                "warm_object",
                "radiator",
                "sun_patch",
                "ambient_drift",
                "dead_pixels",
                "occlusion",
                "combined",
            ]
        )
        & s1["thermal_available"].eq(1)
        & s1["qualified_csi_available"].eq(1)
    ].copy()
    fusion_metrics = _binary_metrics_for_frame(degraded, "receiver_score")
    thermal_degraded_metrics = _binary_metrics_for_frame(
        degraded, "thermal_score"
    )
    degraded_improvement = float(
        fusion_metrics["balanced_accuracy"]
        - thermal_degraded_metrics["balanced_accuracy"]
    )

    profile_metrics = {
        profile: _binary_metrics_for_frame(
            frame,
            "receiver_score",
            decision_column="decision",
            resolved_column="resolved",
        )
        for profile, frame in s1.groupby("network_profile", sort=True)
    }
    condition_metrics = {
        condition: _binary_metrics_for_frame(
            frame,
            "receiver_score",
            decision_column="decision",
            resolved_column="resolved",
        )
        for condition, frame in s1.groupby("condition", sort=True)
    }
    checks = {
        "thermal_balanced_accuracy": float(
            thermal["balanced_accuracy"]
        )
        >= float(gate["thermal_balanced_accuracy_point"]),
        "thermal_sensitivity": float(thermal["sensitivity"])
        >= float(gate["thermal_sensitivity_point"]),
        "thermal_specificity": float(thermal["specificity"])
        >= float(gate["thermal_specificity_point"]),
        "csi_balanced_accuracy": float(csi["balanced_accuracy"])
        >= float(gate["csi_balanced_accuracy_point"]),
        "csi_auroc": float(csi["auroc"])
        >= float(gate["csi_auroc_point"]),
        "fusion_balanced_accuracy": float(system["balanced_accuracy"])
        >= float(gate["fusion_balanced_accuracy_point"]),
        "fusion_degraded_improvement": degraded_improvement
        >= float(gate["fusion_degraded_improvement_point"]),
        "resolved_coverage": float(system["coverage"])
        >= float(gate["resolved_coverage_point"]),
        "absence_coverage": float(system["absence_coverage"])
        >= float(gate["absence_coverage_point"]),
        "presence_coverage": float(system["presence_coverage"])
        >= float(gate["presence_coverage_point"]),
        "per_profile_balanced_accuracy": min(
            float(values["balanced_accuracy"])
            for values in profile_metrics.values()
        )
        >= float(gate["per_profile_balanced_accuracy_point"]),
        "per_condition_balanced_accuracy": min(
            float(values["balanced_accuracy"])
            for values in condition_metrics.values()
        )
        >= float(gate["per_condition_balanced_accuracy_point"]),
        "ece": float(system["ece"]) <= float(gate["ece_maximum"]),
    }
    result = {
        "thermal": thermal,
        "csi": csi,
        "system_s1": system,
        "thermal_degraded": thermal_degraded_metrics,
        "fusion_degraded": fusion_metrics,
        "fusion_degraded_improvement": degraded_improvement,
        "profiles": profile_metrics,
        "conditions": condition_metrics,
        "checks": checks,
        "all_passed": bool(all(checks.values())),
        "room_d_accessed": False,
    }
    _json_dump(RESULT_ROOT / "room_c_adequacy_gates.json", result)
    return result


def _room_macro_metrics(
    frame: pd.DataFrame,
    score_column: str,
    *,
    policy: RejectPolicy | None = None,
) -> dict[str, float]:
    room_values: list[dict[str, float | int]] = []
    for _, room in frame.groupby("room_id", sort=True):
        scores = room[score_column].to_numpy(dtype=float)
        if policy is None:
            decisions = np.where(np.isfinite(scores), scores >= 0.5, np.nan)
            resolved = np.isfinite(scores)
        else:
            decisions, resolved = policy.apply(scores)
        room_values.append(
            binary_selective_metrics(
                room["presence"].to_numpy(dtype=int),
                scores,
                decisions,
                resolved,
            )
        )
    keys = (
        "balanced_accuracy",
        "resolved_balanced_accuracy",
        "sensitivity",
        "specificity",
        "resolved_sensitivity",
        "resolved_specificity",
        "coverage",
        "absence_coverage",
        "presence_coverage",
        "auroc",
        "nll",
        "brier",
        "ece",
    )
    return {
        key: float(np.nanmean([float(item[key]) for item in room_values]))
        for key in keys
    }


def _replace_directory_atomically(
    target: Path, builder
) -> dict[str, Any]:
    """Build a non-evaluation cohort in a sibling staging directory."""

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent)
    )
    try:
        summary = builder(staging)
        if target.exists():
            suffix = 1
            backup = target.with_name(f"{target.name}_pilot_backup_{suffix:02d}")
            while backup.exists():
                suffix += 1
                backup = target.with_name(
                    f"{target.name}_pilot_backup_{suffix:02d}"
                )
            target.rename(backup)
        staging.rename(target)
        return summary
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _build_complete_cohort(
    cohort: str, destination: Path
) -> dict[str, Any]:
    thermal = _generate_thermal_cohort(cohort, destination)
    rf = _generate_rf_cohort(cohort, destination)
    summary = {**thermal, **rf}
    _json_dump(destination / "generation_summary.json", summary)
    return summary


def _room_macro_from_applied(frame: pd.DataFrame) -> dict[str, float]:
    values = []
    for _, room in frame.groupby("room_id", sort=True):
        values.append(
            _binary_metrics_for_frame(
                room,
                "receiver_score",
                decision_column="decision",
                resolved_column="resolved",
            )
        )
    keys = (
        "balanced_accuracy",
        "resolved_balanced_accuracy",
        "sensitivity",
        "specificity",
        "resolved_sensitivity",
        "resolved_specificity",
        "coverage",
        "absence_coverage",
        "presence_coverage",
        "auroc",
        "nll",
        "brier",
        "ece",
    )
    return {
        key: float(np.nanmean([float(item[key]) for item in values]))
        for key in keys
    }


def _hierarchical_primary_intervals(
    frame: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Two-stage room/session bootstrap using preaggregated confusion counts."""

    records = []
    working = frame.copy()
    labels = working["presence"].to_numpy(dtype=int)
    decisions = working["decision"].to_numpy(dtype=float)
    resolved = working["resolved"].to_numpy(dtype=bool)
    working["positive"] = (labels == 1).astype(int)
    working["negative"] = (labels == 0).astype(int)
    working["tp"] = ((labels == 1) & resolved & (decisions == 1)).astype(int)
    working["fn"] = ((labels == 1) & resolved & (decisions == 0)).astype(int)
    working["tn"] = ((labels == 0) & resolved & (decisions == 0)).astype(int)
    working["fp"] = ((labels == 0) & resolved & (decisions == 1)).astype(int)
    working["resolved_count"] = resolved.astype(int)
    aggregates = (
        working.groupby(["room_id", "session_id"], sort=True)[
            [
                "positive",
                "negative",
                "tp",
                "fn",
                "tn",
                "fp",
                "resolved_count",
            ]
        ]
        .sum()
        .reset_index()
    )
    rooms = sorted(aggregates["room_id"].unique())
    sessions_by_room = {
        room: aggregates[aggregates["room_id"].eq(room)]
        .reset_index(drop=True)
        for room in rooms
    }

    def metrics_from_counts(counts: pd.Series) -> dict[str, float]:
        sensitivity = float(counts["tp"] / max(counts["positive"], 1))
        specificity = float(counts["tn"] / max(counts["negative"], 1))
        resolved_sensitivity = float(
            counts["tp"] / max(counts["tp"] + counts["fn"], 1)
        )
        resolved_specificity = float(
            counts["tn"] / max(counts["tn"] + counts["fp"], 1)
        )
        return {
            "balanced_accuracy": 0.5 * (sensitivity + specificity),
            "resolved_balanced_accuracy": 0.5
            * (resolved_sensitivity + resolved_specificity),
            "sensitivity": sensitivity,
            "specificity": specificity,
            "coverage": float(
                counts["resolved_count"]
                / max(counts["positive"] + counts["negative"], 1)
            ),
        }

    room_point = [
        metrics_from_counts(
            sessions_by_room[room][
                [
                    "positive",
                    "negative",
                    "tp",
                    "fn",
                    "tn",
                    "fp",
                    "resolved_count",
                ]
            ].sum()
        )
        for room in rooms
    ]
    point = {
        metric: float(np.mean([item[metric] for item in room_point]))
        for metric in room_point[0]
    }

    rng = np.random.default_rng(int(seed))
    samples = {metric: np.zeros(replicates, dtype=float) for metric in point}
    for replicate in range(replicates):
        sampled_room_indices = rng.integers(0, len(rooms), size=len(rooms))
        replicate_room_metrics = []
        for room_position in sampled_room_indices:
            room_frame = sessions_by_room[rooms[int(room_position)]]
            chosen = rng.integers(0, len(room_frame), size=len(room_frame))
            counts = room_frame.iloc[chosen][
                [
                    "positive",
                    "negative",
                    "tp",
                    "fn",
                    "tn",
                    "fp",
                    "resolved_count",
                ]
            ].sum()
            replicate_room_metrics.append(metrics_from_counts(counts))
        for metric in samples:
            samples[metric][replicate] = float(
                np.mean([item[metric] for item in replicate_room_metrics])
            )
    for metric, estimate in point.items():
        records.append(
            {
                "metric": metric,
                "estimate": estimate,
                "low": float(np.percentile(samples[metric], 2.5)),
                "high": float(np.percentile(samples[metric], 97.5)),
                "replicates": int(replicates),
                "rooms": int(len(rooms)),
                "sessions": int(aggregates["session_id"].nunique()),
            }
        )
    return pd.DataFrame.from_records(records)


def _evaluation_tables(
    cohort: str,
    bundle: dict[str, Any],
    *,
    output_root: Path,
) -> dict[str, Any]:
    windows, receiver = _calibrated_receiver_frame(cohort, bundle)
    policy: RejectPolicy = bundle["policies"]["receiver"]
    applied = _apply_policy(receiver, policy)
    output_root.mkdir(parents=True, exist_ok=True)
    applied.to_csv(output_root / "decision_rows.csv", index=False)

    local_records = []
    for report, score_column in (
        ("S1", "s1_score"),
        ("K8", "k8_score"),
        ("TFULL", "tfull_score"),
    ):
        values = _room_macro_metrics(windows, score_column)
        local_records.append({"report": report, **values})
    local = pd.DataFrame.from_records(local_records)
    local.to_csv(output_root / "local_results.csv", index=False)

    primary_records = []
    interval_frames = []
    config = _configuration()
    for report in REPORTS:
        frame = applied[applied["report"].eq(report)].copy()
        values = _room_macro_from_applied(frame)
        primary_records.append(
            {
                "report": report,
                **values,
                "mean_attempts": float(frame["attempts_used"].mean()),
                "mean_scheduled_bits_used": float(
                    frame["scheduled_bits_used"].mean()
                ),
                "mean_airtime_ms_used": float(frame["airtime_ms_used"].mean()),
                "payload_delivery": float(frame["payload_delivered"].mean()),
            }
        )
        intervals = _hierarchical_primary_intervals(
            frame,
            replicates=int(config["bootstrap"]["replicates"]),
            seed=int(config["bootstrap"]["seed"]) + REPORTS.index(report),
        )
        intervals.insert(0, "report", report)
        interval_frames.append(intervals)
    primary = pd.DataFrame.from_records(primary_records)
    intervals = pd.concat(interval_frames, ignore_index=True)
    primary.to_csv(output_root / "primary_results.csv", index=False)
    intervals.to_csv(output_root / "primary_intervals.csv", index=False)

    s1 = applied[applied["report"].eq("S1")].copy()
    profile_records = [
        {
            "network_profile": profile,
            **_room_macro_from_applied(frame),
        }
        for profile, frame in s1.groupby("network_profile", sort=True)
    ]
    condition_records = [
        {
            "condition": condition,
            **_room_macro_from_applied(frame),
        }
        for condition, frame in s1.groupby("condition", sort=True)
    ]
    session_records = [
        {
            "session_type": session_type,
            **_room_macro_from_applied(frame),
        }
        for session_type, frame in s1.groupby("session_type", sort=True)
    ]
    pd.DataFrame(profile_records).to_csv(
        output_root / "profile_results.csv", index=False
    )
    pd.DataFrame(condition_records).to_csv(
        output_root / "condition_results.csv", index=False
    )
    pd.DataFrame(session_records).to_csv(
        output_root / "session_type_results.csv", index=False
    )

    rf_unique = s1.drop_duplicates("rf_row_index").copy()
    csi_available = rf_unique[rf_unique["csi_available"].eq(1)].copy()
    csi_available["csi_score"] = apply_platt_calibration(
        csi_available["csi_raw"], bundle["calibrators"]["csi"]
    )
    csi_metrics = _room_macro_metrics(csi_available, "csi_score")

    both = s1[
        s1["thermal_available"].eq(1)
        & s1["qualified_csi_available"].eq(1)
    ].copy()
    degraded = both[both["condition"].ne("nominal")].copy()
    fusion_degraded = _room_macro_metrics(degraded, "receiver_score")
    thermal_degraded = _room_macro_metrics(degraded, "thermal_score")
    fusion_gain = float(
        fusion_degraded["balanced_accuracy"]
        - thermal_degraded["balanced_accuracy"]
    )
    ablation = {
        "csi_available_only": csi_metrics,
        "thermal_degraded": thermal_degraded,
        "adaptive_fusion_degraded": fusion_degraded,
        "adaptive_fusion_minus_thermal_balanced_accuracy": fusion_gain,
    }
    _json_dump(output_root / "modality_ablation.json", ablation)

    summary = {
        "cohort": cohort,
        "room_configurations": int(windows["room_id"].nunique()),
        "session_clusters": int(windows["session_id"].nunique()),
        "windows": int(len(windows)),
        "report_profile_decisions_per_report": int(
            len(s1)
        ),
        "primary": {
            row["report"]: {
                key: (
                    float(value)
                    if isinstance(value, (float, np.floating))
                    else int(value)
                    if isinstance(value, (int, np.integer))
                    else value
                )
                for key, value in row.items()
                if key != "report"
            }
            for row in primary_records
        },
        "modality_ablation": ablation,
        "synthetic_only": True,
    }
    _json_dump(output_root / "evaluation_summary.json", summary)
    return summary


def _validate_frozen_bundle_for_evaluation(
    bundle: dict[str, Any],
    lock: dict[str, Any],
) -> None:
    """Fail closed before generating Room D if development artifacts disagree."""

    config = _configuration()
    if bundle.get("release_id") != config["release_id"]:
        raise RuntimeError("model bundle release does not match the v2 config")
    if lock.get("release_id") != config["release_id"]:
        raise RuntimeError("Room-C lock release does not match the v2 config")
    if set(bundle.get("calibrators", {})) != _expected_calibrator_keys():
        raise RuntimeError("model bundle calibrator registry is incomplete")
    if set(bundle.get("fusion_models", {})) != set(REPORTS):
        raise RuntimeError("model bundle lacks report-specific fusion models")
    policy = bundle.get("policies", {}).get("receiver")
    if not isinstance(policy, RejectPolicy):
        raise RuntimeError("model bundle lacks the frozen receiver policy")
    if lock.get("receiver_policy") != asdict(policy):
        raise RuntimeError("Room-C lock and model receiver policies disagree")

    selection = config["cohorts"]["selection"]
    master_seed = int(selection["master_seed"])
    expected_calibration_ids = [
        f"C-v2-m{master_seed}-r{int(index):05d}"
        for index in selection["calibration_room_indices"]
    ]
    expected_gate_ids = [
        f"C-v2-m{master_seed}-r{int(index):05d}"
        for index in selection["gate_room_indices"]
    ]
    calibration_partition = bundle.get("calibration_metadata", {}).get(
        "partition", {}
    )
    if calibration_partition.get(
        "calibration_room_ids"
    ) != expected_calibration_ids or calibration_partition.get(
        "gate_room_ids_excluded"
    ) != expected_gate_ids:
        raise RuntimeError("model calibration provenance disagrees with config")
    if lock.get("calibration_partition") != calibration_partition:
        raise RuntimeError("Room-C lock and model calibration provenance disagree")

    expected_block_bits = float(packet_config()["coded_block_bits"])
    stored_block_bits = (
        bundle.get("model_metadata", {})
        .get("link", {})
        .get("coded_block_bits")
    )
    if stored_block_bits is None or float(stored_block_bits) != expected_block_bits:
        raise RuntimeError("model link-block metadata disagrees with packet.yaml")
    baseline_path = RESULT_ROOT / "room_c_fusion_baselines.json"
    if not baseline_path.exists():
        raise RuntimeError("frozen Room-C fusion-baseline artifact is missing")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if (
        baseline.get("schema_version") != FUSION_BASELINE_SCHEMA_VERSION
        or baseline.get("development_room_ids")
        != sorted(expected_calibration_ids + expected_gate_ids)
        or baseline.get("status") != "frozen_before_room_d"
        or baseline.get("room_d_labels_used") is not False
    ):
        raise RuntimeError("fusion-baseline artifact is not safely frozen")


def run_presence_v2_development() -> dict[str, Any]:
    """Regenerate A/B/C and train the complete pipeline before Room D."""

    _configuration()
    if EVALUATION_DATA.exists():
        raise RuntimeError(
            "sealed Room-D data already exist; development cannot be rerun"
        )
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for cohort in ("fit", "selection"):
        summaries[cohort] = _replace_directory_atomically(
            _cohort_directory(cohort),
            lambda staging, name=cohort: _build_complete_cohort(
                name, staging
            ),
        )
    bundle = _fit_models()
    bundle = _fit_calibrators(bundle)
    bundle, gate_windows, gate_receiver = _fit_room_c_policy(bundle)
    gates = _gate_diagnostics(bundle, gate_windows, gate_receiver)
    if not gates["all_passed"]:
        if LOCK_PATH.exists():
            LOCK_PATH.unlink()
        failed = [
            name for name, passed in gates["checks"].items() if not passed
        ]
        raise RuntimeError(
            "Room-C adequacy gates failed; Room D remains sealed: "
            + ", ".join(failed)
        )
    lock = {
        "release_id": _configuration()["release_id"],
        "status": "room_c_gates_passed",
        "room_d_generated": False,
        "fit_summary": summaries["fit"],
        "selection_summary": summaries["selection"],
        "adequacy_checks": gates["checks"],
        "receiver_policy": asdict(bundle["policies"]["receiver"]),
        "calibration_partition": bundle["calibration_metadata"]["partition"],
        "fusion_model_schema_version": bundle["model_metadata"]["fusion"][
            "schema_version"
        ],
        "coded_block_bits": bundle["model_metadata"]["link"][
            "coded_block_bits"
        ],
        "evaluation_master_seed": int(
            _configuration()["cohorts"]["evaluation"]["master_seed"]
        ),
        "evaluation_room_configurations": int(
            sum(
                _configuration()["cohorts"]["evaluation"]["families"].values()
            )
        ),
        "evaluation_sessions_per_room": int(
            _configuration()["cohorts"]["evaluation"]["sessions_per_room"]
        ),
        "overwrite_allowed": False,
        "synthetic_only": True,
    }
    _json_dump(LOCK_PATH, lock)
    return {
        "status": "development_complete_and_room_c_gates_passed",
        "lock": str(LOCK_PATH.relative_to(ROOT)),
        "fit_summary": summaries["fit"],
        "selection_summary": summaries["selection"],
        "room_c_gates": gates,
    }


def run_presence_v2_evaluation() -> dict[str, Any]:
    """Generate and evaluate the sealed Room-D cohort exactly once."""

    if not LOCK_PATH.exists():
        raise RuntimeError("Room-D generation requires a passed Room-C lock")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if lock.get("status") not in {
        "room_c_gates_passed",
        "room_d_generated",
    }:
        raise RuntimeError("Room-C lock is not in a valid state")
    bundle = joblib.load(MODEL_ROOT / "pipeline.joblib")
    _validate_frozen_bundle_for_evaluation(bundle, lock)
    generated_now = False
    if not EVALUATION_DATA.exists():
        EVALUATION_DATA.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=".evaluation.",
                dir=EVALUATION_DATA.parent,
            )
        )
        try:
            generation = _build_complete_cohort("evaluation", staging)
            if EVALUATION_DATA.exists():
                raise RuntimeError("Room-D destination appeared during generation")
            staging.rename(EVALUATION_DATA)
            generated_now = True
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    else:
        generation = json.loads(
            (EVALUATION_DATA / "generation_summary.json").read_text(
                encoding="utf-8"
            )
        )
    summary = _evaluation_tables(
        "evaluation",
        bundle,
        output_root=RESULT_ROOT / "evaluation",
    )
    lock.update(
        {
            "status": "room_d_generated",
            "room_d_generated": True,
            "room_d_generated_in_this_call": generated_now,
            "evaluation_summary_path": str(
                (
                    RESULT_ROOT / "evaluation" / "evaluation_summary.json"
                ).relative_to(ROOT)
            ),
        }
    )
    _json_dump(LOCK_PATH, lock)
    return {
        "status": "sealed_room_d_evaluation_complete",
        "generated_now": generated_now,
        "generation": generation,
        "evaluation": summary,
    }


__all__ = [
    "DATA_ROOT",
    "EVALUATION_DATA",
    "LOCK_PATH",
    "MODEL_ROOT",
    "REPORTS",
    "RESULT_ROOT",
    "run_presence_v2_development",
    "run_presence_v2_evaluation",
]
