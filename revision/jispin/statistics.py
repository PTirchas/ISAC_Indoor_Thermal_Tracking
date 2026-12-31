"""Paired room/session inference and condition-wise descriptive diagnostics."""

from dataclasses import dataclass

import numpy as np

from .evaluate import BOTH, NONE, decide
from .phy import PHY


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator,
                     out=np.full(np.broadcast_shapes(np.shape(numerator), np.shape(denominator)),
                                 np.nan), where=np.asarray(denominator) != 0)


def counts(y: np.ndarray, pred: np.ndarray, classes: int, *,
           keep: np.ndarray | None = None, samples=0, delivery=0, attempts=0,
           evidence=0) -> np.ndarray:
    """Each output row is a whole session. Window and link axes never resample."""
    mask = np.ones_like(y, dtype=bool) if keep is None else keep
    labels = (y[..., None] == np.arange(classes)) & mask[..., None]
    correct = labels & (y == pred)[..., None]
    resolved = labels & (pred >= 0)[..., None]
    axis = (1, 2)
    m = (mask * samples).sum(axis=axis)
    d = (mask * delivery).sum(axis=axis)
    a = (mask * attempts).sum(axis=axis)
    e = (mask * evidence).sum(axis=axis)
    presence_hit = (mask & (y > 0) & (pred > 0)).sum(axis=axis)
    return np.column_stack((labels.sum(axis=axis), correct.sum(axis=axis), resolved.sum(axis=axis),
                            m, d, a, e, presence_hit))


def decode_counts(stats: np.ndarray, classes: int) -> dict[str, np.ndarray]:
    n, correct, resolved = (stats[..., start:start + classes]
                            for start in range(0, 3 * classes, classes))
    sample_count = n.sum(axis=-1)
    airtime, delivery, attempts, evidence, presence_hit = (
        stats[..., 3 * classes + index] for index in range(5))
    recall = ratio(correct, n)
    result = {
        "conservative_ba": recall.mean(axis=-1),
        "resolved_ba": ratio(correct, resolved).mean(axis=-1),
        "coverage": ratio(resolved.sum(axis=-1), sample_count),
        "delivery": ratio(delivery, sample_count),
        "evidence": ratio(evidence, sample_count),
        "airtime_us": 1e6 * ratio(airtime, sample_count) / PHY.sample_hz,
        "mean_attempts": ratio(attempts, sample_count),
        "presence_ba": (recall[..., 0] + ratio(presence_hit, n[..., 1:].sum(axis=-1))) / 2,
    }
    if classes == 5:
        result["zone_accuracy"] = ratio(correct[..., 1:].sum(axis=-1), n[..., 1:].sum(axis=-1))
        result["zone_macro_recall"] = recall[..., 1:].mean(axis=-1)
        result["resolved_zone_accuracy"] = ratio(correct[..., 1:].sum(axis=-1), resolved[..., 1:].sum(axis=-1))
    for level in range(classes):
        result[f"recall_{level}"] = recall[..., level]
        result[f"coverage_{level}"] = ratio(resolved[..., level], n[..., level])
    return result


@dataclass(frozen=True)
class Bootstrap:
    room_ids: tuple[str, ...]
    families: tuple[str, ...]
    sessions: np.ndarray
    room_draws: np.ndarray
    weights: np.ndarray

    @classmethod
    def make(cls, sessions: list[dict], replicates: int, seed: int) -> "Bootstrap":
        room_ids = tuple(dict.fromkeys(row["room"] for row in sessions))
        order = np.array([row["room"] for row in sessions])
        indices = np.stack([np.flatnonzero(order == room) for room in room_ids])
        families = tuple(sessions[i[0]]["family"] for i in indices)
        groups = np.array(families)
        anchors = np.array([int(row["anchor_zone"]) for row in sessions])[indices]
        rng = np.random.default_rng(seed)
        selected = np.empty((replicates, len(room_ids)), dtype=np.int16)
        weights = np.zeros((replicates, len(room_ids), indices.shape[-1]), dtype=np.int8)
        draws = np.arange(replicates)
        for family in dict.fromkeys(families):
            eligible = np.flatnonzero(groups == family)
            for slot in eligible:
                selected[:, slot] = rng.choice(eligible, replicates)
                for room in eligible:
                    same = draws[selected[:, slot] == room]
                    for anchor in range(5):
                        cluster = np.flatnonzero(anchors[room] == anchor)
                        chosen = rng.choice(cluster, (len(same), len(cluster)))
                        np.add.at(weights[:, slot], (same[:, None], chosen), 1)
        if not np.all(weights.sum(axis=-1) == indices.shape[-1]):
            raise RuntimeError("bootstrap failed to preserve session count")
        return cls(room_ids, families, indices, selected, weights)

    def apply(self, session_counts: np.ndarray, classes: int) -> tuple[dict, dict, dict]:
        table = session_counts[self.sessions]
        rooms = decode_counts(table.sum(axis=1), classes)
        if not np.isfinite(rooms["conservative_ba"]).all():
            raise ValueError("the primary room-level estimand lacks observed class support")
        point = {name: float(values.mean()) for name, values in rooms.items()}
        dimensions = self.room_draws.shape + (table.shape[-1],)
        resampled = np.empty(dimensions, dtype=np.float64)
        for slot in range(len(self.room_ids)):
            for room in np.unique(self.room_draws[:, slot]):
                active = self.room_draws[:, slot] == room
                resampled[active, slot] = self.weights[active, slot] @ table[room].astype(float)
        bootstrap = {name: values.mean(axis=1) for name, values in decode_counts(resampled, classes).items()}
        if not np.isfinite(bootstrap["conservative_ba"]).all():
            raise RuntimeError("bootstrap lost support for at least one primary class")
        return point, bootstrap, rooms


def interval(values: np.ndarray) -> tuple[float, float]:
    return tuple(np.quantile(values, [.025, .975])) if np.isfinite(values).all() else (np.nan, np.nan)


def ci_fields(point: dict, draws: dict, fields: tuple[str, ...]) -> dict:
    output = dict(point)
    for name in fields:
        if name in draws:
            output[f"{name}_low"], output[f"{name}_high"] = interval(draws[name])
    return output


def calibration_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    if not len(y):
        return {"n_scores": 0, "nll": np.nan, "brier": np.nan, "ece": np.nan}
    confidence = p.max(axis=-1)
    accuracy = p.argmax(axis=-1) == y
    onehot = np.eye(p.shape[-1])[y]
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=accuracy - confidence, minlength=10)).sum() / len(y)
    return {"n_scores": len(y), "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
            "brier": float(np.square(p - onehot).sum(axis=-1).mean()), "ece": float(ece)}


PAIRS = (
    ("E-SI", "E0-FUSE"), ("E-SI", "PCA8"), ("E-SI", "DCT8"), ("E-SI", "FULL-FUSE"),
    ("E-SI", "E-SI-noCSI"), ("E-SI", "E-SI-direct"), ("E0-FUSE", "E0-noCSI"),
    ("B-S1", "B-FULL"), ("B-S1", "B-PCA1"), ("B-S1", "B-DCT1"), ("B-S1", "B-K8"),
    ("B-RF", "B-TH-S1"), ("B-S1", "B-S1-noRetry"),
)


def contrast(candidate: str, comparator: str, scenario: str,
             point: dict, draws: dict, n_rows: int) -> list[dict]:
    row = {"scenario": scenario, "method": candidate, "comparator": comparator, "paired_rows": n_rows}
    result = []
    for metric in ("conservative_ba", "zone_accuracy", "coverage", "airtime_us"):
        if metric not in point[candidate]:
            continue
        estimate = point[candidate][metric] - point[comparator][metric]
        low, high = interval(draws[candidate][metric] - draws[comparator][metric])
        result.append({**row, "metric": metric + "_difference", "estimate": estimate, "low": low, "high": high})
    estimate = 1 - ratio(point[candidate]["airtime_us"], point[comparator]["airtime_us"])
    low, high = interval(1 - ratio(draws[candidate]["airtime_us"], draws[comparator]["airtime_us"]))
    result.append({**row, "metric": "airtime_reduction", "estimate": float(estimate), "low": low, "high": high})
    return result


def conditional_pair(y: np.ndarray, output, degraded: np.ndarray,
                     plan: Bootstrap, scenario: str) -> dict:
    keep = (output.route == BOTH) & degraded
    heat = decide(output.thermal_probabilities, 0)
    rf = decide(output.rf_probabilities, 0)
    raw_counts = [counts(y, decisions, 2, keep=keep) for decisions in (heat, rf)]
    # Conditional populations can lack a class within a room. Pool numerator
    # and denominator within each clustered resample before computing BA.
    bootstrap = []
    points = []
    for data in raw_counts:
        table = data[plan.sessions]
        points.append(float(decode_counts(table.sum(axis=(0, 1)), 2)["conservative_ba"]))
        summed = np.zeros((len(plan.room_draws), table.shape[-1]))
        for slot in range(len(plan.room_ids)):
            for room in np.unique(plan.room_draws[:, slot]):
                active = plan.room_draws[:, slot] == room
                summed[active] += plan.weights[active, slot] @ table[room].astype(float)
        bootstrap.append(decode_counts(summed, 2)["conservative_ba"])
    low, high = interval(bootstrap[1] - bootstrap[0])
    return {"scenario": scenario, "scope": "both-evidence-nonnominal-thermal",
            "paired_rows": int(keep.sum()), "thermal_ba": points[0], "rf_ba": points[1],
            "difference_rf_minus_thermal": points[1] - points[0], "low": low, "high": high}


def summarize(results: dict, y_joint: np.ndarray, methods: tuple,
              manifest: list[dict], visibility: np.ndarray, scenario: str,
              plan: Bootstrap) -> tuple[dict[str, list[dict]], dict, dict]:
    summary, rooms, subgroup, confusion, calibration, risk = [], [], [], [], [], []
    points, draws = {}, {}
    y_binary = (y_joint > 0).astype(np.int8)
    n_rows = y_joint.size
    method_subset = {"E-SI", "E0-FUSE", "FULL-FUSE", "PCA8", "DCT8", "RF", "B-S1", "B-FULL", "B-RF"}
    conditions = np.array([row["condition"] for row in manifest])
    sequences = np.array([row["sequence"] for row in manifest])
    rows_by_group = {
        "condition": {v: conditions == v for v in np.unique(conditions)},
        "sequence": {v: sequences == v for v in np.unique(sequences)},
        "family": {v: np.array([row["family"] == v for row in manifest])
                   for v in dict.fromkeys(plan.families)},
    }
    for method in methods:
        outcome = results[method.id]
        y = y_joint if method.classes == 5 else y_binary
        pred, evidence = outcome.decision, outcome.route != NONE
        measured = counts(y, pred, method.classes, samples=outcome.tx_samples,
                          delivery=outcome.delivered, attempts=outcome.attempts, evidence=evidence)
        point, samples, per_room = plan.apply(measured, method.classes)
        points[method.id], draws[method.id] = point, samples
        tag = {"scenario": scenario, "task": "joint" if method.classes == 5 else "binary",
               "method": method.id, "budget": method.budget}
        summary.append({**tag, "n_rooms": len(plan.room_ids), "n_families": len(set(plan.families)),
                        "n_sessions": len(manifest), "n_rows": n_rows, "reject_threshold": outcome.threshold,
                        **ci_fields(point, samples, ("conservative_ba", "coverage", "zone_accuracy",
                                                     "delivery", "airtime_us"))})
        for index, (room, family) in enumerate(zip(plan.room_ids, plan.families)):
            rooms.append({**tag, "room": room, "family": family,
                          **{k: v[index] for k, v in per_room.items()}})
        matrix = np.bincount((y * (method.classes + 1) + pred + 1).ravel(),
                             minlength=method.classes * (method.classes + 1))
        for truth, row in enumerate(matrix.reshape(method.classes, method.classes + 1)):
            confusion.append({**tag, "truth": truth, "abstain": row[0],
                              **{f"pred_{k}": row[k + 1] for k in range(method.classes)}})
        if method.id not in method_subset and scenario != "M00":
            continue
        for route_id in (None, 1, 2, 3, 4):
            valid = evidence if route_id is None else (outcome.route == route_id)
            for mode, p in (("after", outcome.probabilities), ("before", outcome.uncalibrated_probabilities)):
                calibration.append({**tag, "route": str(route_id), "mode": mode,
                                    **calibration_metrics(p[valid], y[valid])})
        if scenario != "M00":
            continue
        for group, values in rows_by_group.items():
            for level, mask in values.items():
                aggregate = measured[mask].sum(axis=0)
                subgroup.append({**tag, "group": group, "level": level,
                                 "rows": int(mask.sum() * y.shape[1] * y.shape[2]),
                                 **decode_counts(aggregate, method.classes)})
        for profile in range(y.shape[-1]):
            keep = np.broadcast_to(np.arange(y.shape[-1]) == profile, y.shape)
            detail = counts(y, pred, method.classes, keep=keep, samples=outcome.tx_samples,
                            delivery=outcome.delivered, attempts=outcome.attempts, evidence=evidence)
            subgroup.append({**tag, "group": "profile_index", "level": profile,
                             "rows": int(keep.sum()), **decode_counts(detail.sum(axis=0), method.classes)})
        for view in np.unique(visibility):
            keep = np.broadcast_to((visibility == view)[..., None], y.shape)
            detail = counts(y, pred, method.classes, keep=keep)
            row = decode_counts(detail.sum(axis=0), method.classes)
            subgroup.append({**tag, "group": "visibility", "level": view, "rows": int(keep.sum()),
                             **{k: row[k] for k in row if k.startswith("recall") or k == "zone_accuracy"}})
        for threshold in np.linspace(0, .98, 50):
            swept = decide(outcome.probabilities, threshold)
            values = decode_counts(counts(y, swept, method.classes)[plan.sessions].sum(axis=1), method.classes)
            risk.append({**tag, "threshold": threshold, "coverage": values["coverage"].mean(),
                         "risk": 1 - values["conservative_ba"].mean()})

    contrasts = [row for left, right in PAIRS if left in points and right in points
                 for row in contrast(left, right, scenario, points, draws, n_rows)]
    conditional = conditional_pair(y_binary, results["B-S1"],
        np.broadcast_to((conditions != "nominal")[:, None, None], y_joint.shape),
        plan, scenario) if "B-S1" in results else {}
    return ({"metrics": summary, "per_room": rooms, "subgroups": subgroup,
             "confusion": confusion, "calibration": calibration, "risk_coverage": risk,
             "contrasts": contrasts, "conditional_modalities": [conditional] if conditional else []},
            points, draws)
