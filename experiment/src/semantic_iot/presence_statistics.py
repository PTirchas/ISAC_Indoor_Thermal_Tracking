"""Statistical utilities for binary human-presence experiments.

The functions in this module deliberately keep an abstention distinct from a
negative decision.  In particular, no missing or rejected report is replaced
by a probability of 0.5.  Selective performance is reported both conditional
on resolved observations and conservatively over the complete target sample,
where an abstention receives no credit for either class.

Thresholds, reject regions, and calibration maps must be fitted on selection
data and then applied unchanged to evaluation data.  The API cannot itself
prevent data leakage, so the relevant arguments use ``selection_*`` names to
make that separation explicit.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score


DEFAULT_EPSILON = 1.0e-12
DEFAULT_ECE_BINS = 10


def _binary_labels(values: ArrayLike, *, name: str = "labels") -> NDArray[np.int8]:
    """Return a validated, nonempty, one-dimensional binary label array."""

    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    try:
        numeric = array.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only binary numeric values") from error
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{name} must not contain NaN or infinite values")
    if not np.all((numeric == 0.0) | (numeric == 1.0)):
        raise ValueError(f"{name} must contain only 0 and 1")
    return numeric.astype(np.int8)


def _probability_scores(
    values: ArrayLike,
    *,
    expected_length: int | None = None,
    allow_nan: bool,
    name: str = "scores",
) -> NDArray[np.float64]:
    """Return validated probability scores, optionally retaining NaNs."""

    try:
        scores = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric probabilities") from error
    if scores.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if expected_length is not None and len(scores) != expected_length:
        raise ValueError(
            f"{name} has length {len(scores)}, expected {expected_length}"
        )
    if np.any(np.isinf(scores)):
        raise ValueError(f"{name} must not contain infinite values")
    if not allow_nan and np.any(np.isnan(scores)):
        raise ValueError(f"{name} must not contain NaN values")
    finite = np.isfinite(scores)
    if np.any((scores[finite] < 0.0) | (scores[finite] > 1.0)):
        raise ValueError(f"{name} must lie in the closed interval [0, 1]")
    return scores


def _unit_interval(value: float, *, name: str) -> float:
    """Validate and return a finite scalar in ``[0, 1]``."""

    result = float(value)
    if not np.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and lie in [0, 1]")
    return result


def expected_calibration_error(
    labels: ArrayLike,
    scores: ArrayLike,
    *,
    bins: int = DEFAULT_ECE_BINS,
) -> float:
    """Compute equal-width expected calibration error (ECE).

    Parameters
    ----------
    labels, scores:
        Binary outcomes and corresponding probabilities.  All rows supplied to
        this function are treated as resolved; missing scores are rejected.
    bins:
        Number of equal-width bins over ``[0, 1]``.
    """

    y = _binary_labels(labels)
    p = _probability_scores(
        scores, expected_length=len(y), allow_nan=False, name="scores"
    )
    if isinstance(bins, bool) or int(bins) != bins or int(bins) < 1:
        raise ValueError("bins must be a positive integer")
    bin_count = int(bins)
    bin_ids = np.minimum((p * bin_count).astype(int), bin_count - 1)
    result = 0.0
    for bin_id in range(bin_count):
        mask = bin_ids == bin_id
        if np.any(mask):
            result += float(np.mean(mask)) * abs(
                float(np.mean(y[mask]) - np.mean(p[mask]))
            )
    return float(result)


def binary_selective_metrics(
    labels: ArrayLike,
    scores: ArrayLike,
    decisions: ArrayLike | None = None,
    resolved: ArrayLike | None = None,
    *,
    threshold: float = 0.5,
    ece_bins: int = DEFAULT_ECE_BINS,
    epsilon: float = DEFAULT_EPSILON,
) -> dict[str, float | int]:
    """Summarize binary predictions without converting abstentions to guesses.

    An observation is resolved when ``resolved`` is true.  If that mask is not
    supplied, finite decisions in ``{0, 1}`` define resolution when
    ``decisions`` is supplied; otherwise finite scores define resolution.
    Decisions may therefore use either ``NaN`` or ``-1`` for an abstention.

    ``balanced_accuracy`` is the conservative balanced accuracy:

    .. math::

       \\tfrac{1}{2}\\left(\\frac{TP}{P}+\\frac{TN}{N}\\right),

    where ``P`` and ``N`` count *all* target observations.  Thus, abstentions
    receive no true-positive or true-negative credit.  The metric cannot be
    inflated by silently scoring rejected rows as 0.5 guesses.
    ``resolved_balanced_accuracy`` instead describes discrimination conditional
    on the resolved subset.  AUROC, NLL, Brier score, and ECE are also evaluated
    only on resolved rows with genuine scores.
    """

    y = _binary_labels(labels)
    p = _probability_scores(
        scores, expected_length=len(y), allow_nan=True, name="scores"
    )
    cutoff = _unit_interval(threshold, name="threshold")
    eps = float(epsilon)
    if not np.isfinite(eps) or not 0.0 < eps < 0.5:
        raise ValueError("epsilon must be finite and lie strictly between 0 and 0.5")

    if decisions is None:
        prediction = np.full(len(y), np.nan, dtype=float)
        finite_score = np.isfinite(p)
        prediction[finite_score] = (p[finite_score] >= cutoff).astype(float)
        inferred_resolved = finite_score
    else:
        try:
            prediction = np.asarray(decisions, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "decisions must contain 0, 1, -1, or NaN"
            ) from error
        if prediction.ndim != 1 or len(prediction) != len(y):
            raise ValueError("decisions must be one-dimensional and match labels")
        if np.any(np.isinf(prediction)):
            raise ValueError("decisions must not contain infinite values")
        valid_decision = (
            np.isnan(prediction)
            | (prediction == -1.0)
            | (prediction == 0.0)
            | (prediction == 1.0)
        )
        if not np.all(valid_decision):
            raise ValueError("decisions must contain only 0, 1, -1, or NaN")
        inferred_resolved = (prediction == 0.0) | (prediction == 1.0)

    if resolved is None:
        is_resolved = inferred_resolved
    else:
        is_resolved = np.asarray(resolved)
        if is_resolved.ndim != 1 or len(is_resolved) != len(y):
            raise ValueError("resolved must be one-dimensional and match labels")
        if is_resolved.dtype.kind not in {"b", "i", "u", "f"}:
            raise ValueError("resolved must contain Boolean values")
        try:
            resolved_numeric = is_resolved.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("resolved must contain Boolean values") from error
        if not np.all(np.isfinite(resolved_numeric)) or not np.all(
            (resolved_numeric == 0.0) | (resolved_numeric == 1.0)
        ):
            raise ValueError("resolved must contain only Boolean values")
        is_resolved = resolved_numeric.astype(bool)
        if np.any(is_resolved & ~inferred_resolved):
            source = "finite scores" if decisions is None else "binary decisions"
            raise ValueError(f"every resolved row must have {source}")

    if np.any(is_resolved & ~np.isfinite(p)):
        raise ValueError("every resolved row must have a finite probability score")

    negative = y == 0
    positive = y == 1
    predicted_negative = is_resolved & (prediction == 0.0)
    predicted_positive = is_resolved & (prediction == 1.0)
    tn = int(np.sum(negative & predicted_negative))
    fp = int(np.sum(negative & predicted_positive))
    fn = int(np.sum(positive & predicted_negative))
    tp = int(np.sum(positive & predicted_positive))
    negative_total = int(np.sum(negative))
    positive_total = int(np.sum(positive))
    resolved_negative_total = tn + fp
    resolved_positive_total = tp + fn
    resolved_total = int(np.sum(is_resolved))
    total = len(y)
    negative_abstentions = negative_total - resolved_negative_total
    positive_abstentions = positive_total - resolved_positive_total

    conservative_sensitivity = (
        tp / positive_total if positive_total else float("nan")
    )
    conservative_specificity = (
        tn / negative_total if negative_total else float("nan")
    )
    conservative_balanced = (
        0.5 * (conservative_sensitivity + conservative_specificity)
        if positive_total and negative_total
        else float("nan")
    )
    resolved_sensitivity = (
        tp / resolved_positive_total
        if resolved_positive_total
        else float("nan")
    )
    resolved_specificity = (
        tn / resolved_negative_total
        if resolved_negative_total
        else float("nan")
    )
    resolved_balanced = (
        0.5 * (resolved_sensitivity + resolved_specificity)
        if resolved_positive_total and resolved_negative_total
        else float("nan")
    )
    precision = tp / (tp + fp) if tp + fp else float("nan")
    f1 = (
        2.0 * precision * resolved_sensitivity
        / (precision + resolved_sensitivity)
        if np.isfinite(precision)
        and np.isfinite(resolved_sensitivity)
        and precision + resolved_sensitivity > 0.0
        else float("nan")
    )

    resolved_labels = y[is_resolved]
    resolved_scores = p[is_resolved]
    if resolved_total:
        clipped = np.clip(resolved_scores, eps, 1.0 - eps)
        nll = -np.mean(
            resolved_labels * np.log(clipped)
            + (1 - resolved_labels) * np.log1p(-clipped)
        )
        brier = np.mean((resolved_scores - resolved_labels) ** 2)
        ece = expected_calibration_error(
            resolved_labels, resolved_scores, bins=ece_bins
        )
    else:
        nll = brier = ece = float("nan")
    auroc = (
        float(roc_auc_score(resolved_labels, resolved_scores))
        if resolved_total and len(np.unique(resolved_labels)) == 2
        else float("nan")
    )

    return {
        # Conservative whole-sample estimands.
        "balanced_accuracy": float(conservative_balanced),
        "conservative_balanced_accuracy": float(conservative_balanced),
        "sensitivity": float(conservative_sensitivity),
        "specificity": float(conservative_specificity),
        "conservative_accuracy": float((tp + tn) / total),
        # Conditional selective estimands.
        "resolved_balanced_accuracy": float(resolved_balanced),
        "resolved_sensitivity": float(resolved_sensitivity),
        "resolved_specificity": float(resolved_specificity),
        "resolved_accuracy": (
            float((tp + tn) / resolved_total)
            if resolved_total
            else float("nan")
        ),
        "resolved_precision": float(precision),
        "resolved_f1": float(f1),
        # Proper-score and ranking estimands use resolved scored rows only.
        "auroc": auroc,
        "nll": float(nll),
        "brier": float(brier),
        "ece": float(ece),
        # Coverage and transparent counts.
        "coverage": float(resolved_total / total),
        "absence_coverage": (
            float(resolved_negative_total / negative_total)
            if negative_total
            else float("nan")
        ),
        "presence_coverage": (
            float(resolved_positive_total / positive_total)
            if positive_total
            else float("nan")
        ),
        "observations": int(total),
        "resolved": int(resolved_total),
        "abstentions": int(total - resolved_total),
        "absence_abstentions": int(negative_abstentions),
        "presence_abstentions": int(positive_abstentions),
        "true_absence": int(negative_total),
        "true_presence": int(positive_total),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


# The longer name is useful in analysis scripts and makes the estimand explicit.
compute_binary_selective_metrics = binary_selective_metrics


@dataclass(frozen=True)
class PlattCalibrator:
    """A deterministic affine map on the logit of a probability score."""

    intercept: float
    slope: float
    epsilon: float = DEFAULT_EPSILON
    converged: bool = True
    iterations: int = 0

    def __post_init__(self) -> None:
        if not np.isfinite(self.intercept) or not np.isfinite(self.slope):
            raise ValueError("Platt parameters must be finite")
        if not np.isfinite(self.epsilon) or not 0.0 < self.epsilon < 0.5:
            raise ValueError("epsilon must lie strictly between 0 and 0.5")
        if isinstance(self.iterations, bool) or int(self.iterations) != self.iterations:
            raise ValueError("iterations must be a nonnegative integer")
        if self.iterations < 0:
            raise ValueError("iterations must be a nonnegative integer")

    def transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Apply the fitted map, preserving NaNs as unresolved scores."""

        raw = _probability_scores(scores, allow_nan=True, name="scores")
        transformed = np.full(raw.shape, np.nan, dtype=float)
        finite = np.isfinite(raw)
        clipped = np.clip(raw[finite], self.epsilon, 1.0 - self.epsilon)
        transformed[finite] = expit(
            self.intercept + self.slope * logit(clipped)
        )
        return transformed

    def predict_proba(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Alias for :meth:`transform` following estimator terminology."""

        return self.transform(scores)


def fit_platt_calibrator(
    selection_scores: ArrayLike,
    selection_labels: ArrayLike,
    *,
    sample_weight: ArrayLike | None = None,
    l2_penalty: float = 1.0,
    epsilon: float = DEFAULT_EPSILON,
    max_iterations: int = 200,
    tolerance: float = 1.0e-10,
) -> PlattCalibrator:
    """Fit a deterministic, L2-regularized Platt calibration map.

    The fitted model is

    .. math:: \\Pr(Y=1\\mid z)=\\sigma(a+b\\,\\operatorname{logit}(z)).

    Newton updates and a deterministic backtracking line search are used; no
    random initialization is involved.  The intercept is not penalized, while
    ``l2_penalty`` regularizes the slope.  Weights are normalized to mean one,
    making the result invariant to a common scaling of all weights.

    Raises
    ------
    ValueError
        If selection data are malformed or do not contain positive effective
        weight for both classes.
    RuntimeError
        If the deterministic optimizer does not converge.
    """

    y = _binary_labels(selection_labels, name="selection_labels").astype(float)
    p = _probability_scores(
        selection_scores,
        expected_length=len(y),
        allow_nan=False,
        name="selection_scores",
    )
    eps = float(epsilon)
    if not np.isfinite(eps) or not 0.0 < eps < 0.5:
        raise ValueError("epsilon must lie strictly between 0 and 0.5")
    penalty = float(l2_penalty)
    if not np.isfinite(penalty) or penalty <= 0.0:
        raise ValueError("l2_penalty must be finite and strictly positive")
    if (
        isinstance(max_iterations, bool)
        or int(max_iterations) != max_iterations
        or int(max_iterations) < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    maximum_iterations = int(max_iterations)
    tol = float(tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and strictly positive")

    if sample_weight is None:
        weights = np.ones(len(y), dtype=float)
    else:
        try:
            weights = np.asarray(sample_weight, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("sample_weight must contain finite numbers") from error
        if weights.ndim != 1 or len(weights) != len(y):
            raise ValueError(
                "sample_weight must be one-dimensional and match selection_labels"
            )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("sample_weight must be finite and nonnegative")
        if not np.any(weights > 0.0):
            raise ValueError("sample_weight must contain at least one positive value")
        weights = weights * (len(weights) / np.sum(weights))
    if np.sum(weights[y == 0.0]) <= 0.0 or np.sum(weights[y == 1.0]) <= 0.0:
        raise ValueError("both classes must have positive effective weight")

    x = logit(np.clip(p, eps, 1.0 - eps))
    design = np.column_stack((np.ones(len(x), dtype=float), x))
    prevalence = float(np.sum(weights * y) / np.sum(weights))
    beta = np.array([logit(np.clip(prevalence, eps, 1.0 - eps)), 0.0])

    def objective(parameters: NDArray[np.float64]) -> float:
        eta = design @ parameters
        likelihood = np.sum(weights * (np.logaddexp(0.0, eta) - y * eta))
        return float(likelihood + 0.5 * penalty * parameters[1] ** 2)

    converged = False
    iteration = 0
    for iteration in range(1, maximum_iterations + 1):
        eta = design @ beta
        fitted = expit(eta)
        gradient = design.T @ (weights * (fitted - y))
        gradient[1] += penalty * beta[1]
        if float(np.max(np.abs(gradient))) <= tol:
            converged = True
            break
        variance = weights * np.maximum(fitted * (1.0 - fitted), 1.0e-15)
        hessian = design.T @ (variance[:, None] * design)
        hessian[1, 1] += penalty
        # A negligible numerical ridge does not materially regularize the
        # intercept but prevents a singular solve at machine precision.
        hessian += np.eye(2) * 1.0e-14
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as error:
            raise RuntimeError("Platt calibration Hessian is singular") from error

        current = objective(beta)
        directional_derivative = float(gradient @ step)
        scale = 1.0
        accepted = False
        while scale >= 2.0**-40:
            candidate = beta - scale * step
            if objective(candidate) <= current - 1.0e-4 * scale * directional_derivative:
                beta = candidate
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            raise RuntimeError("Platt calibration line search failed")
        if float(np.max(np.abs(scale * step))) <= tol * (
            1.0 + float(np.max(np.abs(beta)))
        ):
            converged = True
            break

    if not converged:
        raise RuntimeError(
            f"Platt calibration did not converge in {maximum_iterations} iterations"
        )
    return PlattCalibrator(
        intercept=float(beta[0]),
        slope=float(beta[1]),
        epsilon=eps,
        converged=True,
        iterations=iteration,
    )


def fit_platt_calibration(
    selection_scores: ArrayLike,
    selection_labels: ArrayLike,
    **kwargs: Any,
) -> PlattCalibrator:
    """Alias for :func:`fit_platt_calibrator`."""

    return fit_platt_calibrator(selection_scores, selection_labels, **kwargs)


def apply_platt_calibration(
    scores: ArrayLike,
    calibrator: PlattCalibrator,
) -> NDArray[np.float64]:
    """Apply a fitted :class:`PlattCalibrator` to probability scores."""

    if not isinstance(calibrator, PlattCalibrator):
        raise TypeError("calibrator must be a PlattCalibrator")
    return calibrator.transform(scores)


@dataclass(frozen=True)
class RejectPolicy:
    """Three-way decision rule with an explicit two-sided reject interval.

    Scores below ``reject_lower`` are classified as absence, scores at or
    above ``reject_upper`` are classified as presence, and scores in
    ``[reject_lower, reject_upper)`` are unresolved.  When the bounds are equal
    the reject interval is empty and ``decision_threshold`` is an ordinary
    binary threshold.
    """

    decision_threshold: float
    reject_lower: float
    reject_upper: float

    def __post_init__(self) -> None:
        values = (
            self.decision_threshold,
            self.reject_lower,
            self.reject_upper,
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError("reject-policy thresholds must be finite")
        if not self.reject_lower <= self.decision_threshold <= self.reject_upper:
            raise ValueError(
                "reject_lower <= decision_threshold <= reject_upper is required"
            )

    @property
    def reject_width(self) -> float:
        """Width of the unresolved probability interval."""

        return float(self.reject_upper - self.reject_lower)

    def apply(
        self, scores: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return decisions and resolution mask; unresolved decisions are NaN."""

        p = _probability_scores(scores, allow_nan=True, name="scores")
        finite = np.isfinite(p)
        resolved = finite & (
            (p < self.reject_lower) | (p >= self.reject_upper)
        )
        decisions = np.full(len(p), np.nan, dtype=float)
        decisions[resolved] = (p[resolved] >= self.decision_threshold).astype(float)
        return decisions, resolved


@dataclass(frozen=True)
class RejectSelection:
    """Selected reject policy and its transparent selection-sample diagnostics."""

    policy: RejectPolicy
    selection_metrics: Mapping[str, float | int]
    objective: str
    objective_value: float
    candidates_evaluated: int
    feasible_candidates: int


def _candidate_boundaries(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return exact decision boundaries for every empirical classification."""

    unique = np.unique(scores)
    if len(unique) == 1:
        return np.array(
            [
                np.nextafter(unique[0], -np.inf),
                np.nextafter(unique[0], np.inf),
            ],
            dtype=float,
        )
    midpoints = unique[:-1] + (unique[1:] - unique[:-1]) / 2.0
    return np.concatenate(
        (
            [np.nextafter(unique[0], -np.inf)],
            midpoints,
            [np.nextafter(unique[-1], np.inf)],
        )
    )


def select_two_sided_reject_region(
    selection_labels: ArrayLike,
    selection_scores: ArrayLike,
    *,
    min_coverage: float,
    min_sensitivity: float = 0.0,
    min_specificity: float = 0.0,
    min_absence_coverage: float = 0.0,
    min_presence_coverage: float = 0.0,
    objective: str = "resolved_balanced_accuracy",
    ece_bins: int = DEFAULT_ECE_BINS,
) -> RejectSelection:
    """Select a threshold and two-sided reject interval on selection data.

    Every empirical boundary pair is considered.  Constraints on sensitivity
    and specificity are conservative: their denominators include all
    selection observations of the corresponding class, so abstention cannot
    satisfy a constraint by hiding an error.  Overall and class-conditional
    coverage constraints further limit selective reporting.

    The default objective maximizes balanced accuracy conditional on resolved
    rows.  Ties are resolved, in order, by larger conservative balanced
    accuracy, larger coverage, a narrower reject interval, and a threshold
    closer to 0.5.  No constraint is relaxed silently; infeasibility raises
    ``ValueError``.
    """

    y = _binary_labels(selection_labels, name="selection_labels")
    p = _probability_scores(
        selection_scores,
        expected_length=len(y),
        allow_nan=False,
        name="selection_scores",
    )
    if len(np.unique(y)) != 2:
        raise ValueError("selection_labels must contain both classes")
    constraints = {
        "min_coverage": _unit_interval(min_coverage, name="min_coverage"),
        "min_sensitivity": _unit_interval(
            min_sensitivity, name="min_sensitivity"
        ),
        "min_specificity": _unit_interval(
            min_specificity, name="min_specificity"
        ),
        "min_absence_coverage": _unit_interval(
            min_absence_coverage, name="min_absence_coverage"
        ),
        "min_presence_coverage": _unit_interval(
            min_presence_coverage, name="min_presence_coverage"
        ),
    }
    allowed_objectives = {
        "resolved_balanced_accuracy",
        "conservative_balanced_accuracy",
        "resolved_accuracy",
    }
    if objective not in allowed_objectives:
        raise ValueError(
            f"objective must be one of {sorted(allowed_objectives)}"
        )

    boundaries = _candidate_boundaries(p)
    order = np.argsort(p, kind="stable")
    sorted_scores = p[order]
    sorted_labels = y[order]
    cumulative_positive = np.concatenate(
        ([0], np.cumsum(sorted_labels == 1, dtype=np.int64))
    )
    cumulative_negative = np.concatenate(
        ([0], np.cumsum(sorted_labels == 0, dtype=np.int64))
    )
    positions = np.searchsorted(sorted_scores, boundaries, side="left")
    positives_below = cumulative_positive[positions]
    negatives_below = cumulative_negative[positions]
    positive_total = int(cumulative_positive[-1])
    negative_total = int(cumulative_negative[-1])
    total = len(y)

    candidates_evaluated = len(boundaries) * (len(boundaries) + 1) // 2
    feasible_candidates = 0
    best_key: tuple[float, ...] | None = None
    best_bounds: tuple[float, float] | None = None

    for lower_index, lower in enumerate(boundaries):
        upper_indices = np.arange(lower_index, len(boundaries))
        upper = boundaries[upper_indices]
        tn = np.full(len(upper_indices), negatives_below[lower_index], dtype=float)
        fn = np.full(len(upper_indices), positives_below[lower_index], dtype=float)
        fp = negative_total - negatives_below[upper_indices]
        tp = positive_total - positives_below[upper_indices]
        resolved_count = tn + fn + fp + tp
        coverage = resolved_count / total
        absence_coverage = (tn + fp) / negative_total
        presence_coverage = (tp + fn) / positive_total
        conservative_sensitivity = tp / positive_total
        conservative_specificity = tn / negative_total
        conservative_balanced = 0.5 * (
            conservative_sensitivity + conservative_specificity
        )
        resolved_positive = tp + fn
        resolved_negative = tn + fp
        with np.errstate(divide="ignore", invalid="ignore"):
            resolved_sensitivity = np.divide(tp, resolved_positive)
            resolved_specificity = np.divide(tn, resolved_negative)
            resolved_balanced = 0.5 * (
                resolved_sensitivity + resolved_specificity
            )
            resolved_accuracy = np.divide(tn + tp, resolved_count)

        feasible = (
            (coverage >= constraints["min_coverage"])
            & (conservative_sensitivity >= constraints["min_sensitivity"])
            & (conservative_specificity >= constraints["min_specificity"])
            & (absence_coverage >= constraints["min_absence_coverage"])
            & (presence_coverage >= constraints["min_presence_coverage"])
            & np.isfinite(resolved_balanced)
        )
        feasible_indices = np.flatnonzero(feasible)
        feasible_candidates += int(len(feasible_indices))
        if not len(feasible_indices):
            continue

        objective_values = {
            "resolved_balanced_accuracy": resolved_balanced,
            "conservative_balanced_accuracy": conservative_balanced,
            "resolved_accuracy": resolved_accuracy,
        }[objective]
        # Only the best candidate for this lower boundary can be globally best.
        local_best: tuple[float, ...] | None = None
        local_position = -1
        for position in feasible_indices:
            threshold = lower + (upper[position] - lower) / 2.0
            key = (
                float(objective_values[position]),
                float(conservative_balanced[position]),
                float(coverage[position]),
                -float(upper[position] - lower),
                -abs(float(threshold) - 0.5),
                -float(lower),
                -float(upper[position]),
            )
            if local_best is None or key > local_best:
                local_best = key
                local_position = int(position)
        if best_key is None or (local_best is not None and local_best > best_key):
            best_key = local_best
            best_bounds = (float(lower), float(upper[local_position]))

    if best_bounds is None or best_key is None:
        requested = ", ".join(f"{key}={value:g}" for key, value in constraints.items())
        raise ValueError(
            "no two-sided reject policy satisfies the selection constraints: "
            + requested
        )

    lower, upper = best_bounds
    threshold = lower + (upper - lower) / 2.0
    policy = RejectPolicy(
        decision_threshold=float(threshold),
        reject_lower=lower,
        reject_upper=upper,
    )
    decisions, resolved = policy.apply(p)
    metrics = binary_selective_metrics(
        y,
        p,
        decisions,
        resolved,
        ece_bins=ece_bins,
    )
    return RejectSelection(
        policy=policy,
        selection_metrics=metrics,
        objective=objective,
        objective_value=float(metrics[objective]),
        candidates_evaluated=int(candidates_evaluated),
        feasible_candidates=int(feasible_candidates),
    )


def select_reject_policy(
    selection_labels: ArrayLike,
    selection_scores: ArrayLike,
    **kwargs: Any,
) -> RejectSelection:
    """Alias for :func:`select_two_sided_reject_region`."""

    return select_two_sided_reject_region(
        selection_labels, selection_scores, **kwargs
    )


@dataclass(frozen=True)
class SessionClusterDraw:
    """One sampled top-level room occurrence and its sampled sessions."""

    room_id: Hashable
    session_ids: tuple[Hashable, ...]


@dataclass(frozen=True)
class HierarchicalBootstrapPlan:
    """Reusable two-stage room/session bootstrap indices.

    ``sample_indices[r]`` contains complete row clusters for replicate ``r``.
    The same plan must be applied to every paired method.  Rows may appear more
    than once, as required by sampling clusters with replacement.
    """

    observation_count: int
    replicates: int
    seed: int
    draws: tuple[tuple[SessionClusterDraw, ...], ...]
    sample_indices: tuple[NDArray[np.int64], ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.observation_count, bool)
            or int(self.observation_count) != self.observation_count
            or self.observation_count < 1
        ):
            raise ValueError("observation_count must be a positive integer")
        if (
            isinstance(self.replicates, bool)
            or int(self.replicates) != self.replicates
            or self.replicates < 1
        ):
            raise ValueError("replicates must be a positive integer")
        if len(self.draws) != self.replicates:
            raise ValueError("draw metadata must match replicates")
        if len(self.sample_indices) != self.replicates:
            raise ValueError("sample_indices must match replicates")
        for indices in self.sample_indices:
            if not isinstance(indices, np.ndarray) or indices.ndim != 1:
                raise ValueError("each bootstrap index array must be one-dimensional")
            if indices.dtype.kind not in {"i", "u"}:
                raise ValueError("bootstrap indices must be integers")
            if not len(indices):
                raise ValueError("bootstrap replicates must not be empty")
            if np.any(indices < 0) or np.any(indices >= self.observation_count):
                raise ValueError("bootstrap index is outside the source sample")

    def take(self, values: ArrayLike, replicate: int) -> NDArray[Any]:
        """Take one bootstrap sample from the first axis of ``values``."""

        if isinstance(replicate, bool) or int(replicate) != replicate:
            raise ValueError("replicate must be an integer")
        replicate_index = int(replicate)
        if not 0 <= replicate_index < self.replicates:
            raise IndexError("replicate is outside the bootstrap plan")
        array = np.asarray(values)
        if array.ndim == 0 or len(array) != self.observation_count:
            raise ValueError(
                "values must have observation_count entries on its first axis"
            )
        return array[self.sample_indices[replicate_index]]


def _validated_cluster_ids(
    values: Sequence[Hashable] | ArrayLike,
    *,
    name: str,
    expected_length: int | None = None,
) -> list[Hashable]:
    """Validate cluster identifiers while preserving their Python values."""

    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a one-dimensional sequence")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        raw_values = values.tolist()
    else:
        try:
            raw_values = list(values)
        except TypeError as error:
            raise ValueError(f"{name} must be a one-dimensional sequence") from error
    if expected_length is not None and len(raw_values) != expected_length:
        raise ValueError(
            f"{name} has length {len(raw_values)}, expected {expected_length}"
        )
    if not raw_values:
        raise ValueError(f"{name} must not be empty")
    result: list[Hashable] = []
    for value in raw_values:
        if value is None:
            raise ValueError(f"{name} must not contain missing identifiers")
        try:
            missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            missing = False
        if missing:
            raise ValueError(f"{name} must not contain missing identifiers")
        try:
            hash(value)
        except TypeError as error:
            raise ValueError(f"{name} identifiers must be hashable") from error
        result.append(value)
    return result


def _stable_unique(values: Sequence[Hashable]) -> list[Hashable]:
    """Return deterministically ordered unique identifiers of mixed types."""

    return sorted(set(values), key=lambda value: (type(value).__name__, repr(value)))


def make_hierarchical_paired_bootstrap_plan(
    room_ids: Sequence[Hashable] | ArrayLike,
    session_ids: Sequence[Hashable] | ArrayLike,
    *,
    replicates: int,
    seed: int,
) -> HierarchicalBootstrapPlan:
    """Create a shared room-then-session paired bootstrap draw plan.

    For each replicate, the observed room IDs are sampled with replacement.
    Within every sampled room occurrence, that room's observed session IDs are
    sampled with replacement.  Every row belonging to a sampled ``(room,
    session)`` cluster is then retained, so temporal/window observations are
    never broken apart.  A duplicated room triggers an independent second-stage
    session draw.  Applying the returned positional indices to all methods
    preserves pairing exactly.
    """

    rooms = _validated_cluster_ids(room_ids, name="room_ids")
    sessions = _validated_cluster_ids(
        session_ids, name="session_ids", expected_length=len(rooms)
    )
    if (
        isinstance(replicates, bool)
        or int(replicates) != replicates
        or int(replicates) < 1
    ):
        raise ValueError("replicates must be a positive integer")
    replicate_count = int(replicates)
    if isinstance(seed, bool) or int(seed) != seed:
        raise ValueError("seed must be an integer")
    bootstrap_seed = int(seed)

    unique_rooms = _stable_unique(rooms)
    sessions_by_room: dict[Hashable, list[Hashable]] = {}
    rows_by_cluster: dict[tuple[Hashable, Hashable], NDArray[np.int64]] = {}
    cluster_rows: dict[tuple[Hashable, Hashable], list[int]] = {}
    for row_index, cluster in enumerate(zip(rooms, sessions)):
        cluster_rows.setdefault(cluster, []).append(row_index)
    for room in unique_rooms:
        room_sessions = _stable_unique(
            [sessions[index] for index in range(len(rooms)) if rooms[index] == room]
        )
        if not room_sessions:
            raise RuntimeError("an observed room unexpectedly has no sessions")
        sessions_by_room[room] = room_sessions
        for session in room_sessions:
            indices = np.asarray(cluster_rows[(room, session)], dtype=np.int64)
            if not len(indices):
                raise RuntimeError("an observed session unexpectedly has no rows")
            indices.setflags(write=False)
            rows_by_cluster[(room, session)] = indices

    rng = np.random.default_rng(bootstrap_seed)
    all_draws: list[tuple[SessionClusterDraw, ...]] = []
    all_indices: list[NDArray[np.int64]] = []
    for _ in range(replicate_count):
        sampled_room_positions = rng.integers(
            0, len(unique_rooms), size=len(unique_rooms)
        )
        replicate_draws: list[SessionClusterDraw] = []
        replicate_indices: list[NDArray[np.int64]] = []
        for room_position in sampled_room_positions:
            room = unique_rooms[int(room_position)]
            available_sessions = sessions_by_room[room]
            sampled_session_positions = rng.integers(
                0, len(available_sessions), size=len(available_sessions)
            )
            sampled_sessions = tuple(
                available_sessions[int(position)]
                for position in sampled_session_positions
            )
            replicate_draws.append(
                SessionClusterDraw(room_id=room, session_ids=sampled_sessions)
            )
            replicate_indices.extend(
                rows_by_cluster[(room, session)] for session in sampled_sessions
            )
        joined = np.concatenate(replicate_indices).astype(np.int64, copy=False)
        joined.setflags(write=False)
        all_draws.append(tuple(replicate_draws))
        all_indices.append(joined)

    return HierarchicalBootstrapPlan(
        observation_count=len(rooms),
        replicates=replicate_count,
        seed=bootstrap_seed,
        draws=tuple(all_draws),
        sample_indices=tuple(all_indices),
    )


def build_hierarchical_bootstrap_plan(
    room_ids: Sequence[Hashable] | ArrayLike,
    session_ids: Sequence[Hashable] | ArrayLike,
    *,
    replicates: int,
    seed: int,
) -> HierarchicalBootstrapPlan:
    """Alias for :func:`make_hierarchical_paired_bootstrap_plan`."""

    return make_hierarchical_paired_bootstrap_plan(
        room_ids, session_ids, replicates=replicates, seed=seed
    )


BootstrapStatistic = Callable[
    [NDArray[Any]], Real | Mapping[str, Real]
]


def hierarchical_paired_bootstrap(
    values_by_method: Mapping[str, ArrayLike],
    plan: HierarchicalBootstrapPlan,
    statistic: BootstrapStatistic,
) -> pd.DataFrame:
    """Apply one hierarchical draw plan to aligned values from every method.

    ``statistic`` may return either one real scalar or a mapping of metric names
    to real scalars.  The result is a tidy data frame with one row per method
    and replicate.  Because each method uses the same positional draw in a
    replicate, differences between methods are paired at both hierarchy levels.
    """

    if not isinstance(plan, HierarchicalBootstrapPlan):
        raise TypeError("plan must be a HierarchicalBootstrapPlan")
    if not callable(statistic):
        raise TypeError("statistic must be callable")
    if not isinstance(values_by_method, Mapping) or not values_by_method:
        raise ValueError("values_by_method must be a nonempty mapping")

    aligned: dict[str, NDArray[Any]] = {}
    for method, values in values_by_method.items():
        if not isinstance(method, str) or not method:
            raise ValueError("method names must be nonempty strings")
        array = np.asarray(values)
        if array.ndim == 0 or len(array) != plan.observation_count:
            raise ValueError(
                f"values for {method!r} must have {plan.observation_count} "
                "entries on the first axis"
            )
        aligned[method] = array

    records: list[dict[str, float | int | str]] = []
    expected_metric_names: tuple[str, ...] | None = None
    returns_mapping: bool | None = None
    for replicate, indices in enumerate(plan.sample_indices):
        for method, values in aligned.items():
            computed = statistic(values[indices])
            if isinstance(computed, Mapping):
                if returns_mapping is False:
                    raise ValueError(
                        "statistic must consistently return a scalar or a mapping"
                    )
                returns_mapping = True
                metric_names = tuple(computed.keys())
                if any(
                    not isinstance(name, str)
                    or not name
                    or name in {"replicate", "method"}
                    for name in metric_names
                ):
                    raise ValueError(
                        "statistic metric names must be nonempty and not reserved"
                    )
                if expected_metric_names is None:
                    expected_metric_names = metric_names
                elif metric_names != expected_metric_names:
                    raise ValueError(
                        "statistic must return the same ordered metrics each time"
                    )
                values_record: dict[str, float] = {}
                for name, value in computed.items():
                    if not isinstance(value, Real):
                        raise TypeError(
                            f"statistic metric {name!r} must be a real scalar"
                        )
                    numeric = float(value)
                    if np.isinf(numeric):
                        raise ValueError(
                            f"statistic metric {name!r} must not be infinite"
                        )
                    values_record[name] = numeric
            else:
                if returns_mapping is True:
                    raise ValueError(
                        "statistic must consistently return a scalar or a mapping"
                    )
                returns_mapping = False
                if not isinstance(computed, Real):
                    raise TypeError(
                        "statistic must return a real scalar or metric mapping"
                    )
                numeric = float(computed)
                if np.isinf(numeric):
                    raise ValueError("statistic must not return an infinite value")
                values_record = {"value": numeric}
            records.append(
                {
                    "replicate": int(replicate),
                    "method": method,
                    **values_record,
                }
            )
    return pd.DataFrame.from_records(records)


__all__ = [
    "DEFAULT_ECE_BINS",
    "DEFAULT_EPSILON",
    "HierarchicalBootstrapPlan",
    "PlattCalibrator",
    "RejectPolicy",
    "RejectSelection",
    "SessionClusterDraw",
    "apply_platt_calibration",
    "binary_selective_metrics",
    "build_hierarchical_bootstrap_plan",
    "compute_binary_selective_metrics",
    "expected_calibration_error",
    "fit_platt_calibration",
    "fit_platt_calibrator",
    "hierarchical_paired_bootstrap",
    "make_hierarchical_paired_bootstrap_plan",
    "select_reject_policy",
    "select_two_sided_reject_region",
]
