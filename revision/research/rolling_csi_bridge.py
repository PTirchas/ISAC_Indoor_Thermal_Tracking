"""Reintroduce the audited rolling CSI descriptors on the corrected 8-byte link."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from checks.diagnostic_data import archived_features
from checks.encoder_diagnostics import serialize
from jispin.data import build_panel
from jispin.evaluate import evaluate, fit_calibration
from jispin.io import csv_file, json_file, new_stage, npz_file, sha256
from jispin.models import METHOD_BY_ID, Method, expand, fit_rf, fit_spatial_encoder
from jispin.phy import route_link
from jispin.radio import draw_channel, static_environment
from jispin.run import load_models, session_manifest, split_audit
from jispin.scenes import load_config, make_cohort
from jispin.statistics import Bootstrap, counts, interval
from jispin.stress import NOMINAL, SEVERE


def delay_history(channel, link, windows):
    if not windows:
        return channel, link
    available = np.roll(link.csi_available, windows, axis=0)
    available[:windows] = False
    return replace(channel, training_estimates=np.roll(channel.training_estimates, windows, axis=0),
                   quality_db=np.roll(channel.quality_db, windows, axis=0)), replace(
        link, csi_available=available, selected_attempt=np.roll(link.selected_attempt, windows, axis=0))


def observation_views(rooms, cfg, stress):
    panel = build_panel(rooms, cfg, stress)
    corrected = panel.links["8"]
    features, availability = [], []
    for i, session in enumerate(panel.sessions):
        if i % cfg["sessions_per_room"] == 0:
            clutter = session.base_scene.clutter
            environment = static_environment(session.room, clutter, stress)
            reference = static_environment(session.room, clutter, NOMINAL).static.reference_power_linear
        channel, _ = draw_channel(session, environment, reference, cfg["profiles"], stress,
                                  retain_training=True)
        link = route_link(channel, 8)
        np.testing.assert_array_equal(link.delivered, corrected.delivered[i])
        np.testing.assert_array_equal(link.tx_samples, corrected.samples[i])
        observable, selection = delay_history(channel, link, stress.lag)
        csi, available = archived_features(observable, selection, cfg["interval_s"])
        if i == 0:
            changed = observable.training_estimates.copy()
            changed[8:] *= 9.
            future, _ = archived_features(replace(observable, training_estimates=changed),
                                          selection, cfg["interval_s"])
            np.testing.assert_array_equal(csi[:8], future[:8])
        features.append(csi)
        availability.append(available)
    np.testing.assert_array_equal(availability, corrected.csi_available)
    replacement = replace(corrected, csi=np.stack(features))
    return panel, replace(panel, links={**panel.links, "8": replacement})


def fitted_pair(base, fit, cfg, extractor):
    link = fit.links["8"]
    modeled = link.csi[link.csi_available]
    center, scale = modeled.mean(axis=0), np.maximum(modeled.std(axis=0), .1)
    result = replace(base, rf_center=center, rf_scale=scale, networks={}, rf_networks={})
    log = []
    seed = cfg["model_seeds"][0]
    labels = expand(fit.y, link.delivered.shape[-1])
    for classes, target in ((2, labels > 0), (5, labels)):
        result.rf_networks[classes] = fit_rf(result.normalize_csi(modeled),
            target[link.csi_available], cfg, classes, seed, log)
    local = result.transform.model_input(fit.frames, fit.masks)
    thermal = expand(local, link.delivered.shape[-1])[link.delivered]
    y = labels[link.delivered]
    rf = result.normalize_csi(link.csi[link.delivered])
    available = link.csi_available[link.delivered]
    for name in ("E0", "E-SI"):
        _, head = fit_spatial_encoder(thermal, rf, available, y, cfg, seed, f"{extractor}-{name}",
                                      log, with_side_info=name == "E-SI")
        result.networks[name] = [head]
    return result, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = load_config("study")
    base, _, hashes = load_models(args.run)
    methods = (Method("B-RF", 2, "8", "", "rf"), METHOD_BY_ID["RF"],
               Method("E0", 5, "8", "E-SI"), Method("E-SI", 5, "8", "E-SI"))
    rooms = make_cohort("gate", cfg) + make_cohort("robustness", cfg)
    scenarios = (NOMINAL, replace(NOMINAL, id="M09-null", rf_structure="null"), SEVERE)
    with new_stage(args.run / "rolling-csi") as out:
        panels = {role: observation_views(make_cohort(role, cfg), cfg, NOMINAL)
                  for role in ("fit", "calibrate", "select")}
        comparison = {case.id: observation_views(rooms, cfg, case) for case in scenarios}
        json_file(out / "split_audit.json", split_audit({
            **{role: pair[0] for role, pair in panels.items()}, "gate": comparison["M00"][0]}))
        plan = Bootstrap.make(session_manifest(comparison["M00"][0]), 500, 772023)
        records, contrasts, curves, raw, codes = [], [], [], {}, {}
        statistics = {}
        families = np.asarray(plan.families)
        for i, name in enumerate(("corrected-summary", "rolling")):
            fit, cal, select = (p[i] for p in panels.values())
            model, log = fitted_pair(base, fit, cfg, name)
            curves.extend(log)
            calibrated = fit_calibration(model, cal, select, methods, cfg)
            for case in scenarios:
                gate = comparison[case.id][i]
                local = model.transform.model_input(gate.frames, gate.masks)
                raw[f"{case.id}__truth"] = gate.y
                for method, result in evaluate(model, calibrated, gate, methods).items():
                    cls = 2 if method == "B-RF" else 5
                    y = expand((gate.y > 0).astype(int) if cls == 2 else gate.y, result.decision.shape[-1])
                    point, samples, room = plan.apply(counts(y, result.decision, cls, samples=result.tx_samples), cls)
                    key = f"{case.id}__{name}__{method}"
                    raw[key] = result.decision
                    if case.id == "M00" and method in model.networks:
                        codes[key], _ = serialize(model.networks[method][0].encoder.pack(local), 8)
                    statistics[(case.id, name, method)] = (point, samples)
                    low, high = interval(samples["conservative_ba"])
                    records.append({"case": case.id, "extractor": name, "method": method,
                                    "family": "all", "ba_low": low, "ba_high": high, **point})
                    for family in dict.fromkeys(families):
                        records.append({"case": case.id, "extractor": name, "method": method, "family": family,
                                        **{k: np.mean(v[families == family]) for k, v in room.items()}})
                    print(f"{key}: BA {point['conservative_ba']:.4f}", flush=True)
        for case in scenarios:
            comparisons = [("rolling", name, "corrected-summary", name) for name in ("B-RF", "RF", "E-SI", "E0")]
            comparisons += [(extractor, "E-SI", extractor, "E0")
                            for extractor in ("corrected-summary", "rolling")]
            for left, a, right, b in comparisons:
                pa, ba = statistics[(case.id, left, a)]
                pb, bb = statistics[(case.id, right, b)]
                low, high = interval(ba["conservative_ba"] - bb["conservative_ba"])
                contrasts.append({"case": case.id, "left_extractor": left, "left": a,
                    "right_extractor": right, "right": b,
                    "difference": pa["conservative_ba"] - pb["conservative_ba"], "low": low, "high": high})
        csv_file(out / "metrics.csv", records)
        csv_file(out / "contrasts.csv", contrasts)
        csv_file(out / "training_curves.csv", curves)
        csv_file(out / "sessions.csv", session_manifest(comparison["M00"][0]))
        npz_file(out / "predictions.npz", raw)
        npz_file(out / "payloads.npz", codes)
        json_file(out / "manifest.json", {"stage": "EXPLORATORY_DEV", "wall_s": perf_counter() - start,
            "model_sha256": hashes["models.joblib"], "script_sha256": sha256(Path(__file__)),
            "outputs": {f.name: sha256(f) for f in out.iterdir()}})


if __name__ == "__main__":
    main()
