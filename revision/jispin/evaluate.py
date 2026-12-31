"""Fit point calibration on Ccal and choose coverage on disjoint Csel."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from .data import BUDGET_KEYS, Panel
from .models import Fitted, Method, Scores, expand, predict_scores
from .phy import PHY


NONE, THERMAL, RF, BOTH, PRIOR = range(5)


@dataclass(frozen=True)
class Calibration:
    temperatures: dict[str, dict[str, float]]
    shared_rf: dict[int, float]
    thresholds: dict[str, float]
    calibration_rooms: tuple[str, ...]
    selection_rooms: tuple[str, ...]
    selection: list[dict]
    calibration: list[dict]


@dataclass(frozen=True)
class Decisions:
    probabilities: np.ndarray
    uncalibrated_probabilities: np.ndarray
    decision: np.ndarray
    route: np.ndarray
    delivered: np.ndarray
    tx_samples: np.ndarray
    attempts: np.ndarray
    threshold: float
    thermal_probabilities: np.ndarray | None
    rf_probabilities: np.ndarray | None


def target(panel: Panel, classes: int, n_profiles: int) -> np.ndarray:
    return expand(panel.y if classes == 5 else (panel.y > 0).astype(np.int8), n_profiles)


def temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    if logits.ndim != 2 or not (np.isfinite(logits).all() and len(labels) == len(logits)):
        raise ValueError("calibration logits are invalid")
    if len(labels) < 100 or len(np.unique(labels)) < logits.shape[-1]:
        return 1., {"rows": len(labels), "fitted": False, "before_nll": None, "after_nll": None}

    def nll(log_t: float) -> float:
        scaled = logits.astype(np.float64) / np.exp(log_t)
        return float(np.mean(logsumexp(scaled, axis=-1) - scaled[np.arange(len(labels)), labels]))

    selected = minimize_scalar(nll, bounds=(np.log(.2), np.log(8.)), method="bounded")
    if not selected.success:
        raise RuntimeError("temperature fitting failed")
    return float(np.exp(selected.x)), {"rows": len(labels), "fitted": True,
                                       "before_nll": nll(0), "after_nll": nll(selected.x)}


def select_threshold(p: np.ndarray, truth: np.ndarray, target_coverage: float,
                     class_floor: float) -> tuple[float, dict]:
    """Largest observed confidence cutoff satisfying the coverage constraints."""
    confidence = p.max(axis=-1)
    finite = np.isfinite(confidence)
    truth = truth.ravel()
    confidence, finite = confidence.ravel(), finite.ravel()
    counts = np.bincount(truth, minlength=p.shape[-1])
    if np.any(counts == 0):
        raise ValueError("selection does not contain all classes")
    all_scores = np.sort(confidence[finite])[::-1]
    class_scores = [np.sort(confidence[finite & (truth == level)])[::-1]
                    for level in range(p.shape[-1])]
    minimum_counts = np.ceil(counts * class_floor).astype(int)
    overall_minimum = int(np.ceil(len(truth) * target_coverage))
    feasible = len(all_scores) >= overall_minimum and all(
        len(scores) >= minimum for scores, minimum in zip(class_scores, minimum_counts))
    tau = (float(min(all_scores[overall_minimum - 1],
                     *(scores[minimum - 1] for scores, minimum in zip(class_scores, minimum_counts))))
           if feasible else 0.)
    accepted = confidence >= tau
    coverage = np.bincount(truth[accepted], minlength=len(counts)) / counts
    return tau, {"attainable": feasible, "threshold": tau, "coverage": float(accepted.mean()),
                 **{f"coverage_class_{y}": float(value) for y, value in enumerate(coverage)}}


def route_scores(scores: Scores, parameters: dict[str, float], rf_temp: float,
                 classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    locations = scores.thermal_available.shape
    p = np.full(locations + (classes,), np.nan, dtype=np.float32)
    uncalibrated = p.copy()
    if scores.prior is not None:
        p[...] = softmax(scores.prior)
        return p, p.copy(), np.full(locations, PRIOR, dtype=np.int8)
    route = scores.thermal_available.astype(np.int8) + 2 * scores.rf_available.astype(np.int8)
    for value, logits, t in (
        (THERMAL, scores.thermal, parameters.get("thermal", 1.)),
        (RF, scores.rf, rf_temp),
        (BOTH, scores.joint, parameters.get("joint", 1.)),
    ):
        active = route == value
        if active.any():
            if logits is None:
                raise RuntimeError("no score for a live evidence branch")
            p[active] = softmax(logits[active] / t, axis=-1)
            uncalibrated[active] = softmax(logits[active], axis=-1)
    return p, uncalibrated, route


def fit_calibration(fitted: Fitted, calibration_panel: Panel, selection_panel: Panel,
                    methods: tuple[Method, ...], cfg: dict) -> Calibration:
    def room_ids(panel: Panel, role: str) -> tuple[str, ...]:
        if any(s.room.role != role for s in panel.sessions):
            raise ValueError(f"{role} requires its dedicated room split")
        return tuple(sorted({s.room.id for s in panel.sessions}))

    calibration_rooms = room_ids(calibration_panel, "calibrate")
    selection_rooms = room_ids(selection_panel, "select")
    sets = (set(calibration_rooms), set(selection_rooms), set(fitted.fit_rooms))
    if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("training, calibration and policy rooms overlap")
    cal_scores = predict_scores(fitted, calibration_panel, methods)
    sel = predict_scores(fitted, selection_panel, methods)
    diagnostics, selection = [], []
    rf_temperatures, temperatures, thresholds = {}, {}, {}
    for cid, method_id in ((2, "B-RF"), (5, "RF")):
        scores = cal_scores[method_id]
        ix = scores.rf_available
        y = target(calibration_panel, cid, ix.shape[-1])
        rf_temperatures[cid], data = temperature(scores.rf[ix], y[ix])
        diagnostics.append({"method": method_id, "route": "shared RF", **data,
                            "temperature": rf_temperatures[cid]})
    for method in methods:
        scores = cal_scores[method.id]
        y = target(calibration_panel, method.classes, scores.thermal_available.shape[-1])
        temperatures[method.id] = {}
        if scores.thermal is not None:
            for name, logits, ix in (
                ("thermal", scores.thermal, scores.thermal_available),
                ("joint", scores.joint, scores.thermal_available & scores.rf_available),
            ):
                if ix.any():
                    t, data = temperature(logits[ix], y[ix])
                    temperatures[method.id][name] = t
                    diagnostics.append({"method": method.id, "route": name, **data, "temperature": t})
        selected = sel[method.id]
        p, _, _ = route_scores(selected, temperatures[method.id],
                               rf_temperatures[method.classes], method.classes)
        labels = target(selection_panel, method.classes, p.shape[-2])
        tau, data = select_threshold(p, labels, cfg["coverage_target"], cfg["per_class_coverage_floor"])
        if method.modality == "prior":
            tau = 0.
            data["threshold"] = tau
        thresholds[method.id] = tau
        selection.append({"method": method.id, **data})
    return Calibration(temperatures, rf_temperatures, thresholds, calibration_rooms, selection_rooms,
                       selection, diagnostics)


def decide(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    finite = np.isfinite(probabilities).all(axis=-1)
    safe = np.where(finite[..., None], probabilities, -np.inf)
    return np.where(finite & (safe.max(axis=-1) >= threshold), safe.argmax(axis=-1), -1).astype(np.int8)


def evaluate(fitted: Fitted, cal: Calibration, panel: Panel,
             methods: tuple[Method, ...]) -> dict[str, Decisions]:
    outputs = {}
    for method in methods:
        # Scores are computed in one batch for all reports below.
        if method.id not in cal.thresholds:
            raise ValueError(f"unregistered method {method.id}")
    scores_by_method = predict_scores(fitted, panel, methods)
    for method in methods:
        scores = scores_by_method[method.id]
        params = cal.temperatures[method.id]
        rf_temp = cal.shared_rf[method.classes]
        p, raw, route = route_scores(scores, params, rf_temp, method.classes)
        link = panel.links[method.budget]
        threshold = cal.thresholds[method.id]
        if not np.allclose(p[route != NONE].sum(axis=-1), 1., atol=1e-6):
            raise RuntimeError(f"probabilities do not sum to one for {method.id}")
        no_packet = method.modality == "prior"
        outputs[method.id] = Decisions(
            p, raw, decide(p, threshold), route,
            np.zeros_like(link.delivered) if no_packet else link.delivered,
            np.zeros_like(link.samples) if no_packet else link.samples,
            np.zeros_like(link.samples) if no_packet else link.used.sum(axis=-1),
            threshold, softmax(scores.thermal / params.get("thermal", 1.), axis=-1)
            if scores.thermal is not None else None,
            softmax(scores.rf / rf_temp, axis=-1) if scores.rf is not None else None,
        )
    return outputs


def frame_ledger() -> list[dict]:
    return [{"budget_key": key, **vars(PHY.budget(size)), "retry_allowed": retry,
             "header_bytes": 10, "crc_bytes": 2, "pilot_tones": 4,
             "preamble_cp_samples": PHY.cp * PHY.preamble_symbols,
             "sample_hz": PHY.sample_hz} for key, (size, retry) in BUDGET_KEYS.items()]
