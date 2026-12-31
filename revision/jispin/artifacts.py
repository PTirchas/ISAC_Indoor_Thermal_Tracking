"""Write prediction, attempt, and uncertainty artifacts per scenario."""

from dataclasses import asdict, fields
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import BUDGET_KEYS, Panel
from .evaluate import BOTH, NONE, Decisions, decide
from .io import csv_file, json_file, npz_file, sha256
from .models import Method, expand
from .phy import PHY, SUCCESS
from .statistics import Bootstrap, decode_counts, counts, summarize
from .stress import Stress


def retry_summary(panel: Panel) -> list[dict]:
    records = []
    erased = panel.channel_trace["erased"]
    snr = panel.channel_trace["residual_db"]
    for key, view in panel.links.items():
        payload_bytes, retry = BUDGET_KEYS[key]
        budget = PHY.budget(payload_bytes)
        for profile in range(view.delivered.shape[-1]):
            f = view.reason[:, :, profile] != SUCCESS
            used = view.used[:, :, profile]
            failures = f[..., 0]
            x = snr[:, :, profile, :].reshape(-1, 2)
            e = erased[:, :, profile, :].reshape(-1, 2)
            attempts = used.sum(axis=-1)
            corr = np.corrcoef(f.reshape(-1, 2).T)[0, 1] if f[..., 0].std() and f[..., 1].std() else np.nan
            e_corr = np.corrcoef(e.T)[0, 1] if e[:, 0].std() and e[:, 1].std() else np.nan
            conditional = float(f[..., 1][failures].mean()) if failures.any() and retry else np.nan
            records.append({
                "budget_key": key, "profile_index": profile, "rows": len(x),
                "first_failure": failures.mean(), "latent_second_failure": f[..., 1].mean(),
                "joint_failure": f.all(axis=-1).mean() if retry else np.nan,
                "actual_retry_failure_given_first_failure": conditional,
                "residual_correlation": np.corrcoef(x.T)[0, 1],
                "latent_failure_correlation": corr, "latent_erasure_correlation": e_corr,
                "retries": int(used[..., 1].sum()), "delivery": view.delivered[:, :, profile].mean(),
                "mean_attempts": attempts.mean(), "mean_preamble_samples": budget.preamble_samples * attempts.mean(),
                "mean_retry_samples": budget.samples * used[..., 1].mean(),
                "mean_receiver_csi": view.csi_available[:, :, profile].mean(),
            })
    return records


def raw_prediction_table(results: dict[str, Decisions]) -> dict[str, np.ndarray]:
    raw = {}
    for method, result in results.items():
        for field in fields(result):
            value = getattr(result, field.name)
            if value is not None:
                raw[f"{method}__{field.name}"] = np.asarray(value)
    return raw


def raw_attempt_table(panel: Panel) -> dict[str, np.ndarray]:
    trace = dict(panel.channel_trace)
    for key, link in panel.links.items():
        trace.update({
            f"{key}__used": link.used,
            f"{key}__reason": np.where(link.used, link.reason, -1).astype(np.int8),
            f"{key}__latent_reason": link.reason.astype(np.int8),
            f"{key}__selected_attempt": link.selected_attempt,
            f"{key}__conditional_decode_success_probability": link.probability.astype(np.float32),
            f"{key}__sample_count": np.where(link.used, PHY.budget(BUDGET_KEYS[key][0]).samples, 0).astype(np.int16),
        })
    return trace


def diagnostics(panel: Panel, methods: tuple[Method, ...],
                ideal: dict[str, np.ndarray] | None = None) -> tuple[list[dict], list[dict]]:
    visibility, local = [], []
    for family in dict.fromkeys(s.room.family for s in panel.sessions):
        chosen = np.array([s.room.family == family for s in panel.sessions])
        for zone in range(1, 5):
            base = (panel.y == zone) & chosen[:, None]
            statuses = panel.visibility[base]
            visibility.append({"family": family, "zone": zone, "windows": len(statuses),
                               **{level: int(np.sum(statuses == level))
                                  for level in ("visible", "partial", "occluded", "outside")}})
    if ideal is not None:
        profiles = panel.links["8"].delivered.shape[-1]
        for method in methods:
            p = ideal.get(method.id)
            if p is None:
                continue
            labels = expand(panel.y if method.classes == 5 else (panel.y > 0), profiles)
            decisions = decide(p, 0)
            totals = counts(labels, decisions, method.classes).sum(axis=0)
            local.append({"method": method.id, "rows": labels.size,
                          "local_ideal_delivery_ba": float(decode_counts(totals, method.classes)["conservative_ba"])})
    return visibility, local


def write_scenario(out: Path, panel: Panel, methods: tuple[Method, ...],
                   results: dict[str, Decisions], scenario: Stress, plan: Bootstrap,
                   *, metadata: dict, ideal: dict[str, np.ndarray] | None = None) -> None:
    start = perf_counter()
    sessions = [session.metadata() for session in panel.sessions]
    profile_count = panel.links["8"].delivered.shape[-1]
    tables, point, draws = summarize(results, expand(panel.y, profile_count), methods,
                                     sessions, panel.visibility, scenario.id, plan)
    for name, table in tables.items():
        if table:
            csv_file(out / f"{name}.csv", table)
    csv_file(out / "retry.csv", retry_summary(panel))
    csv_file(out / "stress_sanity.csv", panel.sanity)
    visibility, local = diagnostics(panel, methods, ideal)
    csv_file(out / "visibility.csv", visibility)
    if local:
        csv_file(out / "ideal_delivery.csv", local)
    raw_predictions = raw_prediction_table(results)
    if ideal:
        raw_predictions.update({f"{key}__ideal_probabilities": value for key, value in ideal.items()
                                if value is not None})
    npz_file(out / "predictions.npz", raw_predictions)
    npz_file(out / "packet_attempts.npz", raw_attempt_table(panel))
    npz_file(out / "truth.npz", {
        "zone": panel.y, "visibility": panel.visibility,
        "xyz_m": np.stack([session.xyz for session in panel.sessions]),
    })
    npz_file(out / "bootstrap.npz", {
        f"{method}__{metric}": values for method, metrics in draws.items()
        for metric, values in metrics.items()
        if metric in {"conservative_ba", "zone_accuracy", "coverage", "airtime_us", "delivery"}
    })
    files = sorted(out.iterdir())
    json_file(out / "manifest.json", {
        **metadata, "scenario": asdict(scenario), "method_ids": list(results),
        "rows_per_method": panel.y.size * profile_count, "scenario_wall_s": perf_counter() - start + panel.wall_s,
        "generation_wall_s": panel.wall_s, "outputs": {file.name: sha256(file) for file in files},
    })
