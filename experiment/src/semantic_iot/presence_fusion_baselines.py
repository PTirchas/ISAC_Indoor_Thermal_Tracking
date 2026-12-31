"""Frozen fusion baselines for the direct binary-presence experiment.

This module deliberately separates development from evaluation.  Composite
probability maps are fitted only on the designated Room-C calibration rooms,
ordinary (all-resolved) classification thresholds are selected only on the
disjoint Room-C policy rooms, and held-out rows are scored without inspecting
their labels.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .presence_statistics import (
    PlattCalibrator,
    binary_selective_metrics,
    fit_platt_calibrator,
)


FUSION_BASELINE_SCHEMA_VERSION = 1
FUSION_BASELINE_METHODS = (
    "thermal_only",
    "csi_only",
    "fixed_90_10",
    "confidence_weighted",
    "learned_fusion",
)
PRECALIBRATED_METHODS = {
    "thermal_only": "thermal_score",
    "csi_only": "csi_score",
    "learned_fusion": "learned_fusion_score",
}
COMPOSITE_METHODS = ("fixed_90_10", "confidence_weighted")
REQUIRED_COLUMNS = {
    "room_id",
    "report",
    "condition",
    "thermal_available",
    "qualified_csi_available",
    "thermal_score",
    "csi_score",
    "learned_fusion_score",
}
CONDITIONING = {
    "report": "S1",
    "exclude_condition": "nominal",
    "thermal_available": True,
    "qualified_csi_available": True,
}


def _require_columns(frame: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(
            "fusion-baseline frame lacks required columns: "
            + ", ".join(missing)
        )


def select_fusion_baseline_population(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the prespecified degraded, both-modalities-available S1 rows."""

    _require_columns(frame)
    selected = frame[
        frame["report"].eq(CONDITIONING["report"])
        & frame["condition"].ne(CONDITIONING["exclude_condition"])
        & frame["thermal_available"].astype(bool)
        & frame["qualified_csi_available"].astype(bool)
    ].copy()
    if selected.empty:
        raise ValueError("the prespecified fusion-baseline population is empty")
    for column in (
        "thermal_score",
        "csi_score",
        "learned_fusion_score",
    ):
        values = selected[column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{column} must be finite when both modalities are available"
            )
        if np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(f"{column} must lie in the unit interval")
    return selected


def _uncalibrated_method_scores(
    frame: pd.DataFrame,
) -> dict[str, np.ndarray]:
    thermal = frame["thermal_score"].to_numpy(dtype=float)
    csi = frame["csi_score"].to_numpy(dtype=float)
    thermal_confidence = np.abs(thermal - 0.5)
    csi_confidence = np.abs(csi - 0.5)
    denominator = thermal_confidence + csi_confidence
    thermal_weight = np.divide(
        thermal_confidence,
        denominator,
        out=np.full_like(denominator, 0.5),
        where=denominator > 0.0,
    )
    return {
        "thermal_only": thermal,
        "csi_only": csi,
        "fixed_90_10": 0.9 * thermal + 0.1 * csi,
        "confidence_weighted": (
            thermal_weight * thermal + (1.0 - thermal_weight) * csi
        ),
        "learned_fusion": frame["learned_fusion_score"].to_numpy(
            dtype=float
        ),
    }


def _calibrator_from_parameters(parameters: Mapping[str, Any]) -> PlattCalibrator:
    allowed = {
        "intercept",
        "slope",
        "epsilon",
        "converged",
        "iterations",
    }
    unexpected = set(parameters).difference(allowed)
    if unexpected:
        raise ValueError(
            "frozen Platt map has unexpected fields: "
            + ", ".join(sorted(unexpected))
        )
    return PlattCalibrator(**dict(parameters))


def _apply_method_calibration(
    method: str,
    scores: np.ndarray,
    method_artifact: Mapping[str, Any],
) -> np.ndarray:
    calibration = method_artifact.get("calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError(f"{method} lacks calibration metadata")
    kind = calibration.get("kind")
    if kind == "precalibrated":
        result = np.asarray(scores, dtype=float)
    elif kind == "platt":
        parameters = calibration.get("parameters")
        if not isinstance(parameters, Mapping):
            raise ValueError(f"{method} lacks frozen Platt parameters")
        result = _calibrator_from_parameters(parameters).transform(scores)
    else:
        raise ValueError(f"{method} has unsupported calibration kind {kind!r}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{method} produced non-finite calibrated scores")
    return np.clip(result, 0.0, 1.0)


def _room_macro_threshold_metrics(
    frame: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    values = np.asarray(scores, dtype=float)
    decisions = values >= float(threshold)
    sensitivities = []
    specificities = []
    room_values = frame["room_id"].astype(str).to_numpy()
    labels = frame["presence"].to_numpy(dtype=int)
    for room_id in sorted(np.unique(room_values)):
        room = room_values == room_id
        positive = room & (labels == 1)
        negative = room & (labels == 0)
        if not positive.any() or not negative.any():
            raise ValueError(
                "every Room-C policy room must contain both classes"
            )
        sensitivities.append(float(np.mean(decisions[positive])))
        specificities.append(float(np.mean(~decisions[negative])))
    sensitivity = float(np.mean(sensitivities))
    specificity = float(np.mean(specificities))
    return {
        "room_macro_balanced_accuracy": 0.5
        * (sensitivity + specificity),
        "room_macro_sensitivity": sensitivity,
        "room_macro_specificity": specificity,
    }


def _fit_room_macro_threshold(
    frame: pd.DataFrame,
    scores: np.ndarray,
) -> tuple[float, dict[str, float | int]]:
    """Choose an ordinary threshold by Room-C room-macro balanced accuracy."""

    values = np.asarray(scores, dtype=float)
    unique = np.unique(values)
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], unique)))
    best_key: tuple[float, ...] | None = None
    best_threshold = 0.5
    best_metrics: dict[str, float] | None = None
    for threshold in candidates:
        metrics = _room_macro_threshold_metrics(frame, values, float(threshold))
        # Prespecified deterministic tie-break: balanced accuracy, then the
        # weaker class, then proximity to the conventional 0.5 cutoff, and
        # finally the lower threshold.
        key = (
            metrics["room_macro_balanced_accuracy"],
            min(
                metrics["room_macro_sensitivity"],
                metrics["room_macro_specificity"],
            ),
            -abs(float(threshold) - 0.5),
            -float(threshold),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics
    if best_metrics is None:
        raise RuntimeError("no fusion-baseline threshold candidates exist")
    pooled_decisions = (values >= best_threshold).astype(float)
    pooled = binary_selective_metrics(
        frame["presence"].to_numpy(dtype=int),
        values,
        pooled_decisions,
        np.ones(len(frame), dtype=bool),
    )
    return best_threshold, {
        **best_metrics,
        "pooled_balanced_accuracy": float(pooled["balanced_accuracy"]),
        "pooled_sensitivity": float(pooled["sensitivity"]),
        "pooled_specificity": float(pooled["specificity"]),
        "coverage": 1.0,
        "candidates_evaluated": int(len(candidates)),
    }


def _population_metadata(frame: pd.DataFrame) -> dict[str, Any]:
    labels = frame["presence"].to_numpy(dtype=int)
    return {
        "rows": int(len(frame)),
        "rooms": int(frame["room_id"].nunique()),
        "room_ids": sorted(frame["room_id"].astype(str).unique().tolist()),
        "absence_rows": int(np.sum(labels == 0)),
        "presence_rows": int(np.sum(labels == 1)),
    }


def fit_fusion_baseline_artifact(
    selection_frame: pd.DataFrame,
    *,
    calibration_room_ids: Sequence[str],
    policy_room_ids: Sequence[str],
) -> dict[str, Any]:
    """Fit maps and thresholds on two disjoint, explicitly named Room-C sets."""

    calibration_ids = tuple(
        sorted({str(value) for value in calibration_room_ids})
    )
    policy_ids = tuple(sorted({str(value) for value in policy_room_ids}))
    if not calibration_ids or not policy_ids:
        raise ValueError(
            "calibration_room_ids and policy_room_ids cannot be empty"
        )
    overlap = set(calibration_ids).intersection(policy_ids)
    if overlap:
        raise ValueError(
            "Room-C calibration and policy rooms must be disjoint: "
            + ", ".join(sorted(overlap))
        )
    _require_columns(selection_frame)
    if "presence" not in selection_frame:
        raise ValueError("fusion-baseline fitting requires presence labels")
    requested_rooms = set(calibration_ids).union(policy_ids)
    requested_frame = selection_frame[
        selection_frame["room_id"].astype(str).isin(requested_rooms)
    ].copy()
    population = select_fusion_baseline_population(requested_frame)
    labels = population["presence"].to_numpy()
    if not np.all(np.isin(labels, (0, 1))):
        raise ValueError("presence must contain only binary labels")
    available_rooms = set(population["room_id"].astype(str))
    missing_calibration = sorted(set(calibration_ids).difference(available_rooms))
    missing_policy = sorted(set(policy_ids).difference(available_rooms))
    if missing_calibration or missing_policy:
        missing = sorted(set(missing_calibration + missing_policy))
        raise ValueError(
            "fusion-baseline population lacks requested Room-C rooms: "
            + ", ".join(missing)
        )
    calibration = population[
        population["room_id"].astype(str).isin(calibration_ids)
    ].copy()
    policy = population[
        population["room_id"].astype(str).isin(policy_ids)
    ].copy()
    if calibration["presence"].nunique() != 2:
        raise ValueError("Room-C calibration rows must contain both classes")
    if policy["presence"].nunique() != 2:
        raise ValueError("Room-C policy rows must contain both classes")

    calibration_raw = _uncalibrated_method_scores(calibration)
    calibration_room_sizes = calibration.groupby("room_id")[
        "room_id"
    ].transform("size")
    calibration_weights = 1.0 / calibration_room_sizes.to_numpy(dtype=float)
    calibrators = {
        method: fit_platt_calibrator(
            calibration_raw[method],
            calibration["presence"].to_numpy(dtype=int),
            sample_weight=calibration_weights,
        )
        for method in COMPOSITE_METHODS
    }
    policy_raw = _uncalibrated_method_scores(policy)
    method_artifacts: dict[str, dict[str, Any]] = {}
    for method in FUSION_BASELINE_METHODS:
        if method in PRECALIBRATED_METHODS:
            calibration_metadata: dict[str, Any] = {
                "kind": "precalibrated",
                "source_column": PRECALIBRATED_METHODS[method],
                "fitted_upstream_on_room_c_calibration_subset": True,
            }
        else:
            calibration_metadata = {
                "kind": "platt",
                "source_columns": ["thermal_score", "csi_score"],
                "room_weighting": "equal_room_configuration",
                "parameters": asdict(calibrators[method]),
            }
        provisional = {"calibration": calibration_metadata}
        policy_scores = _apply_method_calibration(
            method, policy_raw[method], provisional
        )
        threshold, threshold_metrics = _fit_room_macro_threshold(
            policy, policy_scores
        )
        method_artifacts[method] = {
            **provisional,
            "decision_threshold": threshold,
            "threshold_objective": "room_macro_balanced_accuracy",
            "threshold_policy": "ordinary_all_resolved",
            "policy_subset_metrics": threshold_metrics,
        }

    return {
        "schema_version": FUSION_BASELINE_SCHEMA_VERSION,
        "status": "frozen_before_room_d",
        "conditioning": dict(CONDITIONING),
        "calibration_population": _population_metadata(calibration),
        "policy_population": _population_metadata(policy),
        "development_room_ids": sorted(
            set(calibration_ids).union(policy_ids)
        ),
        "methods": method_artifacts,
        "room_d_labels_used": False,
    }


def _validate_artifact(artifact: Mapping[str, Any]) -> None:
    if artifact.get("schema_version") != FUSION_BASELINE_SCHEMA_VERSION:
        raise ValueError("unsupported fusion-baseline artifact schema")
    if artifact.get("status") != "frozen_before_room_d":
        raise ValueError("fusion-baseline artifact is not frozen")
    if artifact.get("room_d_labels_used") is not False:
        raise ValueError(
            "fusion-baseline artifact does not certify Room-D sealing"
        )
    if artifact.get("conditioning") != CONDITIONING:
        raise ValueError(
            "fusion-baseline conditioning does not match the protocol"
        )
    calibration_population = artifact.get("calibration_population")
    policy_population = artifact.get("policy_population")
    if not isinstance(calibration_population, Mapping) or not isinstance(
        policy_population, Mapping
    ):
        raise ValueError("fusion-baseline artifact lacks Room-C populations")
    calibration_rooms = {
        str(value) for value in calibration_population.get("room_ids", ())
    }
    policy_rooms = {
        str(value) for value in policy_population.get("room_ids", ())
    }
    if not calibration_rooms or not policy_rooms:
        raise ValueError("frozen Room-C populations cannot be empty")
    if calibration_rooms.intersection(policy_rooms):
        raise ValueError("frozen Room-C populations are not disjoint")
    development_rooms = {
        str(value) for value in artifact.get("development_room_ids", ())
    }
    if development_rooms != calibration_rooms.union(policy_rooms):
        raise ValueError("development room IDs do not match frozen populations")
    methods = artifact.get("methods")
    if not isinstance(methods, Mapping) or set(methods) != set(
        FUSION_BASELINE_METHODS
    ):
        raise ValueError("fusion-baseline artifact has an incomplete method set")
    for method in FUSION_BASELINE_METHODS:
        method_artifact = methods[method]
        if not isinstance(method_artifact, Mapping):
            raise ValueError(f"{method} artifact must be a mapping")
        threshold = float(method_artifact.get("decision_threshold", np.nan))
        if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"{method} has an invalid frozen threshold")
        if method_artifact.get("threshold_policy") != "ordinary_all_resolved":
            raise ValueError(f"{method} does not use an all-resolved threshold")
        calibration = method_artifact.get("calibration")
        if not isinstance(calibration, Mapping):
            raise ValueError(f"{method} lacks calibration metadata")
        if method in PRECALIBRATED_METHODS:
            if (
                calibration.get("kind") != "precalibrated"
                or calibration.get("source_column")
                != PRECALIBRATED_METHODS[method]
                or calibration.get(
                    "fitted_upstream_on_room_c_calibration_subset"
                )
                is not True
            ):
                raise ValueError(
                    f"{method} lacks its certified upstream Room-C map"
                )
        else:
            if (
                calibration.get("kind") != "platt"
                or calibration.get("room_weighting")
                != "equal_room_configuration"
            ):
                raise ValueError(f"{method} lacks its frozen Platt map")
            parameters = calibration.get("parameters")
            if not isinstance(parameters, Mapping):
                raise ValueError(f"{method} lacks frozen Platt parameters")
            _calibrator_from_parameters(parameters)


def validate_fusion_baseline_artifact(
    artifact: Mapping[str, Any],
) -> None:
    """Validate the frozen Room-C artifact without accessing evaluation rows."""

    _validate_artifact(artifact)


def apply_frozen_fusion_baselines(
    evaluation_frame: pd.DataFrame,
    artifact: Mapping[str, Any],
) -> pd.DataFrame:
    """Apply frozen Room-C maps and thresholds without using evaluation labels."""

    _validate_artifact(artifact)
    population = select_fusion_baseline_population(evaluation_frame)
    development_rooms = {
        str(value) for value in artifact.get("development_room_ids", ())
    }
    overlap = development_rooms.intersection(
        population["room_id"].astype(str).unique()
    )
    if overlap:
        raise ValueError(
            "evaluation rows overlap Room-C development rooms: "
            + ", ".join(sorted(overlap))
        )
    raw_scores = _uncalibrated_method_scores(population)
    outputs = []
    methods = artifact["methods"]
    for method in FUSION_BASELINE_METHODS:
        scores = _apply_method_calibration(
            method, raw_scores[method], methods[method]
        )
        threshold = float(methods[method]["decision_threshold"])
        working = population.copy()
        working["method"] = method
        working["ablation_score"] = scores
        working["ablation_decision"] = (scores >= threshold).astype(float)
        working["ablation_resolved"] = 1
        working["frozen_decision_threshold"] = threshold
        outputs.append(working)
    return pd.concat(outputs, ignore_index=True)


__all__ = [
    "CONDITIONING",
    "FUSION_BASELINE_METHODS",
    "FUSION_BASELINE_SCHEMA_VERSION",
    "apply_frozen_fusion_baselines",
    "fit_fusion_baseline_artifact",
    "select_fusion_baseline_population",
    "validate_fusion_baseline_artifact",
]
