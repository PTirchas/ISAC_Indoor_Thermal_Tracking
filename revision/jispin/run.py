"""Development execution and shared helpers for the J-ISPIN revision."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import lru_cache
import multiprocessing
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import scipy
import sklearn
import torch

from .data import BUDGET_KEYS, Panel, build_panel
from .artifacts import write_scenario
from .evaluate import evaluate, fit_calibration, frame_ledger
from .io import (WORKSPACE, assert_hashes, csv_file, execution_sources, json_file, model_sources,
                 new_stage, npz_file, read_json, sha256)
from .models import METHODS, fit_models
from .protocol import PRIMARY_STRESS
from .scenes import load_config, make_cohort
from .statistics import Bootstrap, interval
from .stress import NOMINAL, sweep


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def environment() -> dict:
    return {"os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "joblib": joblib.__version__, "torch": torch.__version__,
            "threads": 1, "torch_deterministic": True}


def session_manifest(panel: Panel) -> list[dict]:
    import hashlib
    return [{**session.metadata(), "trajectory_sha256": hashlib.sha256(
        session.xyz.tobytes() + session.labels.tobytes()).hexdigest() if session.anchor_zone else ""}
        for session in panel.sessions]


def split_audit(panels: dict[str, Panel]) -> dict:
    roles = tuple(panels)
    sets = {role: (set(s.room.id for s in panel.sessions),
                   set(s.id for s in panel.sessions),
                   set(s.seed for s in panel.sessions),
                   set(row["trajectory_sha256"] for row in session_manifest(panel)
                       if row["trajectory_sha256"])) for role, panel in panels.items()}
    for index, role in enumerate(roles):
        for other in roles[index + 1:]:
            if any(left & right for left, right in zip(sets[role], sets[other])):
                raise RuntimeError(f"overlap between {role} and {other}")
    families = {role: sorted({s.room.family for s in panel.sessions}) for role, panel in panels.items()}
    if "confirmatory" in families and set(families["confirmatory"]) & {
        family for role in roles if role != "confirmatory" for family in families[role]
    }:
        raise RuntimeError("final and development base families overlap")
    return {role: {"families": families[role], "rooms": len(sets[role][0]),
                   "sessions": len(sets[role][1]), "windows": panels[role].y.size,
                   "class_windows": np.bincount(panels[role].y.ravel(), minlength=5).tolist()}
            for role in roles}


def write_panel_index(output: Path, panel: Panel, cfg: dict) -> None:
    csv_file(output / "sessions.csv", session_manifest(panel))
    unique = {s.room.id: s.room for s in panel.sessions}
    json_file(output / "rooms.json", [asdict(room) for room in unique.values()])
    json_file(output / "index.json", {
        "schema": 1, "axes": ["session (sessions.csv, in file order)", "window", "profile"],
        "attempt_axis": ["first", "latent second"],
        "profiles": [p["id"] for p in cfg["profiles"]],
        "windows": cfg["windows_per_session"], "window_interval_s": cfg["interval_s"],
    })


def develop(directory: Path, cfg: dict) -> None:
    inputs = model_sources()
    start = perf_counter()
    started = utc_now()
    destination = directory / "fit"
    with new_stage(destination) as output:
        panels = {}
        for role in ("fit", "calibrate", "select", "gate"):
            panel = build_panel(make_cohort(role, cfg), cfg, NOMINAL)
            panels[role] = panel
            print(f"{role}: {len(panel.sessions)} sessions, {panel.wall_s:.1f} s", flush=True)
        splits = split_audit(panels)
        fitting, cal, sel, gate = (panels[role] for role in ("fit", "calibrate", "select", "gate"))
        fitted = fit_models(fitting, cfg)
        calibration = fit_calibration(fitted, cal, sel, METHODS, cfg)
        joblib.dump(fitted, output / "models.joblib", compress=3)
        joblib.dump(calibration, output / "calibration.joblib", compress=3)
        json_file(output / "calibration.json", asdict(calibration))
        csv_file(output / "training_curves.csv", fitted.train_log)
        csv_file(output / "frame_ledger.csv", frame_ledger())
        json_file(output / "split_audit.json", splits)
        for role, panel in panels.items():
            folder = output / role
            folder.mkdir()
            write_panel_index(folder, panel, cfg)
        for name, result in evaluate(fitted, calibration, gate, METHODS).items():
            if result.probabilities.shape[:-1] != gate.links["8"].delivered.shape:
                raise RuntimeError(f"incomplete gate scores for {name}")
        model_count = {key: [
            {"encoder_parameters": sum(x.numel() for x in net.encoder.parameters()) if net.encoder else 0,
             "head_parameters": sum(x.numel() for x in net.heads.parameters())} for net in value]
            for key, value in fitted.networks.items()}
        json_file(output / "model_registry.json", {"models": model_count, "methods": [
            asdict(method) for method in METHODS], "fit_rooms": fitted.fit_rooms,
            "deployed_model_seed": cfg["model_seeds"][0],
            "independent_diagnostic_seeds": cfg["model_seeds"], "architecture": cfg["hidden"],
            "binary_s1_group_folds": fitted.binary_oof})
        if inputs != model_sources():
            raise RuntimeError("model-fitting sources changed during development")
        json_file(output / "manifest.json", {
            "stage": "DEV", "started_utc": started, "finished_utc": utc_now(), "wall_s": perf_counter() - start,
            "commands": ["make -C revision develop"], "sources": inputs, "environment": environment(),
            "outputs": {name: sha256(output / name) for name in
                        ("models.joblib", "calibration.joblib", "calibration.json",
                         "training_curves.csv", "frame_ledger.csv", "split_audit.json", "model_registry.json")},
        })
    print(f"Development models recorded in {destination}", flush=True)


def load_models(directory: Path):
    source = directory / "fit"
    manifest = read_json(source / "manifest.json")
    if model_sources() != manifest["sources"] or environment() != manifest["environment"]:
        raise RuntimeError("model-fitting sources or environment differ from the development manifest")
    assert_hashes(manifest["outputs"], source)
    return (joblib.load(source / "models.joblib"), joblib.load(source / "calibration.joblib"),
            manifest["outputs"])


def completed_case(path: Path, case, rows: int, code: dict, model_hash: str, protocol_hash: str | None) -> str:
    record = read_json(path / "manifest.json")
    if (record["rows_per_method"] != rows or record["scenario"] != asdict(case)
            or record["protocol_sha256"] != protocol_hash or record["model_sha256"] != model_hash
            or record["sources"] != code or record["method_ids"] != [m.id for m in METHODS]):
        raise RuntimeError(f"mismatched or partial scenario {path.name}")
    assert_hashes(record["outputs"], path)
    return sha256(path / "manifest.json")


def verify_final_splits(directory: Path, panel: Panel, approval: dict) -> None:
    import csv

    expected = approval["cohort"]
    rooms = {session.room.id for session in panel.sessions}
    families = {session.room.family for session in panel.sessions}
    if (families != set(expected["families"]) or len(rooms) != 4 * expected["rooms_per_family"]
            or panel.y.size * expected["profiles"] != expected["rows_per_method_case"]
            or len(panel.sessions) != len(rooms) * expected["sessions_per_room"]):
        raise RuntimeError("confirmatory assignments do not match the authorized design")
    fields = ("room", "session", "seed", "trajectory_sha256")
    current = session_manifest(panel)
    for role in ("fit", "calibrate", "select", "gate"):
        with (directory / "fit" / role / "sessions.csv").open(newline="", encoding="utf-8") as handle:
            previous = list(csv.DictReader(handle))
        if families & {row["family"] for row in previous}:
            raise RuntimeError(f"confirmatory families overlap {role}")
        for field in fields:
            a = {str(row[field]) for row in current if row[field] != ""}
            b = {row[field] for row in previous if row[field] != ""}
            if a & b:
                raise RuntimeError(f"confirmatory cohort overlaps {role} on {field}")


def stress_summary(destination: Path, records: dict[str, str], final: bool) -> None:
    import pandas as pd

    cases = destination / "cases"
    for table in ("metrics", "contrasts", "conditional_modalities"):
        merged = pd.concat([pd.read_csv(cases / case / f"{table}.csv") for case in records], ignore_index=True)
        merged.fillna("").to_csv(destination / f"{table}.csv", index=False)
    # Pilot includes a smaller stress panel. Nominal is kept separate and the
    # equal-scenario diagnostic uses the same scene clusters in every case.
    metrics = pd.read_csv(destination / "metrics.csv").set_index(["scenario", "method"])
    aggregates = []
    for left, right in (("E-SI", "FULL-FUSE"), ("E-SI", "E0-FUSE"), ("B-S1", "B-FULL")):
        for metric in ("conservative_ba", "airtime_us"):
            stack, values = [], []
            for case in PRIMARY_STRESS:
                key_left, key_right = f"{left}__{metric}", f"{right}__{metric}"
                with np.load(cases / case / "bootstrap.npz", allow_pickle=False) as boot:
                    a, b = boot[key_left], boot[key_right]
                    stack.append(a - b if metric == "conservative_ba" else 1 - a / b)
                a, b = metrics.loc[(case, left), metric], metrics.loc[(case, right), metric]
                values.append(a - b if metric == "conservative_ba" else 1 - a / b)
            lower, upper = interval(np.mean(stack, axis=0))
            worst = int(np.argmin(values))
            aggregates.append({
                "stage": "FINAL" if final else "DEV", "method": left, "comparator": right,
                "metric": "ba_difference" if metric == "conservative_ba" else "airtime_reduction",
                "scenarios": len(PRIMARY_STRESS), "estimate": float(np.mean(values)),
                "low": lower, "high": upper, "worst_scenario": PRIMARY_STRESS[worst],
                "worst_estimate": values[worst],
            })
    csv_file(destination / "stress_aggregate.csv", aggregates)


@lru_cache(maxsize=1)
def worker_models(directory: Path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return load_models(directory)


def evaluate_case(directory: Path, case_dir: Path, rooms, case, cfg: dict,
                  provenance: dict, approved: dict | None, expected: int) -> str:
    protocol_hash = provenance["protocol_sha256"]
    if not case_dir.is_dir():
        fitted, calibration, hashes = worker_models(directory)
        if (hashes["models.joblib"] != provenance["model_sha256"] or
                hashes["calibration.joblib"] != provenance["calibration_sha256"]):
            raise RuntimeError("evaluation worker loaded a different fitted model")
        with new_stage(case_dir) as output:
            panel = build_panel(rooms, cfg, case)
            if approved is not None:
                verify_final_splits(directory, panel, approved)
            write_panel_index(output, panel, cfg)
            plan = Bootstrap.make(session_manifest(panel),
                                  cfg["bootstrap_replicates"] if approved is not None else 500,
                                  cfg["bootstrap_seed"])
            results = evaluate(fitted, calibration, panel, METHODS)
            ideal = None
            if case.id == "M00":
                from scipy.special import softmax
                from .models import predict_scores
                links = {key: replace(link, delivered=np.ones_like(link.delivered))
                         for key, link in panel.links.items()}
                ideal_scores = predict_scores(fitted, replace(panel, links=links), METHODS)
                ideal = {key: softmax(row.thermal, axis=-1) if row.thermal is not None else None
                         for key, row in ideal_scores.items()}
            write_scenario(output, panel, METHODS, results, case, plan, metadata=provenance, ideal=ideal)
    return completed_case(case_dir, case, expected, provenance["sources"],
                          provenance["model_sha256"], protocol_hash)


def panels(directory: Path, cfg: dict, *, approved: dict | None = None,
           protocol_hash: str | None = None, jobs: int = 1) -> None:
    final = approved is not None
    source_hash = execution_sources()
    fit_record = read_json(directory / "fit" / "manifest.json")
    assert_hashes(fit_record["sources"], WORKSPACE)
    assert_hashes(fit_record["outputs"], directory / "fit")
    hashes = fit_record["outputs"]
    scenarios = sweep()
    start = perf_counter()
    started = utc_now()
    destination = directory / ("confirmatory" if final else "pilot")
    if (destination / "manifest.json").is_file():
        raise FileExistsError(f"complete run already exists at {destination}")
    if final:
        rooms = make_cohort("confirmatory", cfg, master=approved["cohort"]["master_seed"],
                            rooms_per_family=approved["cohort"]["rooms_per_family"])
        if [asdict(case) for case in scenarios] != approved["scenarios"]:
            raise ValueError("stress parameters changed after lock")
        if [asdict(method) for method in METHODS] != approved["ordered_methods"]:
            raise ValueError("method registry changed after lock")
    else:
        rooms = make_cohort("gate", cfg) + make_cohort("robustness", cfg)
    provenance = {
        "stage": "FINAL" if final else "DEV", "protocol_sha256": protocol_hash,
        "model_sha256": hashes["models.joblib"], "calibration_sha256": hashes["calibration.joblib"],
        "sources": source_hash,
    }
    manifests = {}
    expected = len(rooms) * cfg["sessions_per_room"] * cfg["windows_per_session"] * len(cfg["profiles"])
    args = {case.id: (directory, destination / "cases" / case.id, rooms, case, cfg, provenance,
                      approved, expected) for case in scenarios}

    def record(case_id: str, digest: str) -> None:
        manifests[f"{case_id}/manifest.json"] = digest
        print(f"{provenance['stage']} {case_id}: {expected} paired rows/method", flush=True)

    if jobs == 1:
        for case_id, values in args.items():
            record(case_id, evaluate_case(*values))
    else:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = {pool.submit(evaluate_case, *values): case_id for case_id, values in args.items()}
            for future in as_completed(pending):
                record(pending[future], future.result())

    manifests = {f"{case.id}/manifest.json": manifests[f"{case.id}/manifest.json"] for case in scenarios}
    case_order = {case.id: manifests[f"{case.id}/manifest.json"] for case in scenarios}
    stress_summary(destination, case_order, final)
    assert_hashes(source_hash, WORKSPACE)
    json_file(destination / "manifest.json", {
        **provenance, "started_utc": started, "finished_utc": utc_now(), "wall_s": perf_counter() - start,
        "scenario_ids": list(case_order), "scenario_manifests": manifests, "workers": jobs,
        "outputs": {name: sha256(destination / name) for name in
                    ("metrics.csv", "contrasts.csv", "conditional_modalities.csv", "stress_aggregate.csv")},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "pilot"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="independent development-pilot cases")
    arguments = parser.parse_args()
    if arguments.jobs < 1 or (arguments.jobs != 1 and arguments.stage != "pilot"):
        parser.error("--jobs must be positive and parallel evaluation is development-only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = load_config("study")
    run = arguments.run.expanduser().resolve()
    if arguments.stage == "develop":
        develop(run, cfg)
    else:
        panels(run, cfg, jobs=arguments.jobs)


if __name__ == "__main__":
    main()
