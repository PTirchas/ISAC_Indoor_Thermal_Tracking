"""Day-disjoint measured thermal localization with an optional simulated forward link."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from jispin.io import csv_file, json_file, new_stage, npz_file, sha256, tree_hash
from jispin.phy import (ACTIVE, PHY, ChannelDraws, autoregressive, complex_normal, paired_erasure, pilot_estimates,
                        qpsk_pair_log_success, retry_residual, route_link, synchronization_probability)
from jispin.scenes import Room, load_config, project
from research.sensing_data import wire_roundtrip
from research.thermal_foreground import Background, encode_posterior, forest, foreground_sequence, zone_evidence
from research.z1q import estimate


ROOM = Room("Faulkner-rig", "measured", "external", 0, 0, (5., 5., 2.5), (2.5, 2.5, 2.5),
            (0., 0., 0.), (0., 0., 0.), 0., 0., 0., (60., 60.), None, None, 0)


def load(path):
    frame = pd.read_csv(path)
    frames = frame[[f"p{i}" for i in range(64)]].to_numpy(dtype=float).reshape(-1, 8, 8)
    thermistor = frame["thermistor"].to_numpy(dtype=float)
    coordinates = frame[["x", "y"]].to_numpy(dtype=float)
    seconds = (pd.to_datetime(frame.time) - pd.to_datetime(frame.time.iloc[0])).dt.total_seconds().to_numpy()
    if not np.isfinite(seconds).all() or not np.isfinite(coordinates).all() or not frame["index"].is_monotonic_increasing or not frame["index"].is_unique:
        raise ValueError(f"Invalid measured records in {path}")
    return frames, thermistor, coordinates, seconds


def floor_zone(xy):
    return (xy[..., 0] >= 0).astype(np.int8) + 2 * (xy[..., 1] >= 2.5).astype(np.int8) + 1


def rig_axes(frames, swap, row_flip, col_flip):
    rotated = frames.transpose(0, 2, 1) if swap else frames
    return rotated[:, ::-1 if row_flip else 1, ::-1 if col_flip else 1]


def calibrate_orientation(train):
    data, thermistor, xy, _ = train
    keep = (np.abs(xy - [0., 2.5]) < np.tan(np.pi / 6) * 2.5).all(axis=1)
    residual = data[keep] - thermistor[keep, None, None]
    relative = residual - np.quantile(residual, .25, axis=0)
    heat = np.maximum(relative - .65, 0.)
    target = floor_zone(xy[keep])
    methods = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    return max(methods, key=lambda pose: np.mean(estimate(rig_axes(heat, *pose), np.isfinite(heat), ROOM).decision == target))


def foregrounds(data, background):
    return foreground_sequence(data, np.isfinite(data), background, adaptive=True)


def full_features(data):
    flat = data.reshape(-1, 64)
    level = np.median(flat, axis=1)
    return np.column_stack((flat, flat - level[:, None]))


def fit(train, pose):
    arrays = [(rig_axes(frames, *pose), ambient, xy) for frames, ambient, xy, _ in train]
    corrected = [frames - ambient[:, None, None] for frames, ambient, _ in arrays]
    pile = np.concatenate(corrected)
    lower = np.quantile(pile, .25, axis=0)
    spread = np.maximum(.25, (np.quantile(pile, .50, axis=0) - lower) / .6745)
    background = Background(lower, spread, np.ones((8, 8), dtype=bool))
    x, y = [], []
    for observed, (_, _, ground) in zip(corrected, arrays, strict=True):
        optical_xyz = np.column_stack((ground + [2.5, 0.], np.full(len(ground), 1.15)))
        projected, depth = project(ROOM, optical_xyz)
        for (candidates, _), target, distance in zip(foregrounds(observed, background), projected, depth, strict=True):
            for component in candidates:
                rows, cols = np.where(component.support)
                x.append(component.features)
                separation = np.hypot(cols - target[0], rows - target[1]).min()
                y.append(distance > 0 and separation < 1.6)
    human = forest(1214).fit(x, y)
    regressor = ExtraTreesRegressor(n_estimators=48, min_samples_leaf=6, max_features=.6, n_jobs=1, random_state=1213)
    regressor.fit(np.concatenate([full_features(f) for f, _, _ in arrays]), np.concatenate([xy for _, _, xy in arrays]))
    return background, human, regressor


def world_full(frames, model):
    # Full frames use a stated unsigned quarter-degree codec plus eight mask bytes.
    raw = np.clip(np.rint(frames * 4), 0, 255).astype(np.uint8)
    all_valid = np.packbits(np.isfinite(frames).reshape(-1, 64), axis=-1, bitorder="big")
    payload = np.column_stack((raw.reshape(-1, 64), all_valid))
    decoded = wire_roundtrip(payload, 72)[..., :64].reshape(-1, 8, 8) / 4.
    return payload, model.predict(full_features(decoded))


def evaluate_spatial(frames, thermistor, background, detector):
    records = foregrounds(frames - thermistor[:, None, None], background)
    posterior = np.zeros((len(frames), 5))
    features_flat = [component.features for parts, _ in records for component in parts]
    confidence = iter(detector.predict_proba(features_flat)[:, 1] if features_flat else [])
    for i, (parts, _) in enumerate(records):
        score = np.fromiter((next(confidence) for _ in parts), float, count=len(parts))
        mass = zone_evidence(parts, score, ROOM)
        if mass.sum():
            posterior[i, 1:] = mass / mass.sum()
    return posterior


def zone_decision(p):
    return np.where(p.sum(axis=-1) != 0, p[..., 1:].argmax(axis=-1) + 1, -1)


def synthetic_delivery(count, seed, sizes):
    """Independent flat channel with the original profile, synchronization, QPSK and ARQ laws."""
    profile = load_config("study")["profiles"]
    mean = np.array([p["snr_db"] for p in profile])[None, :, None]
    jitter = np.array([p["jitter_db"] for p in profile])[None, :, None]
    drop = np.array([p["erasure"] for p in profile])
    rng = np.random.default_rng(seed)
    holders = {size: [] for size in sizes}
    for first in range(0, count, 256):
        n = min(count - first, 256)
        shape = (n, len(profile), 2)
        rho = .65
        slow = autoregressive(rng.normal(size=shape[:2]), .82)
        residual = retry_residual(rng.normal(size=shape[:2]), rng.normal(size=shape[:2]), rho)
        snr = mean + jitter * (.7 * slow[..., None] + np.sqrt(1 - .7 ** 2) * residual)
        noise = 10 ** (-snr / 10)
        response = np.ones(shape + (len(ACTIVE),), dtype=complex)
        estimates = pilot_estimates(response, noise, complex_normal(rng, shape + (PHY.preamble_symbols, len(ACTIVE))))
        errors = qpsk_pair_log_success(response, estimates.mean(axis=-2), noise)
        sync = rng.random(shape) < synchronization_probability(snr)
        erased = paired_erasure(rng.random(shape[:2] + (3,)), drop, .35)
        ch = ChannelDraws(sync, erased, None, 10 * np.log10(np.mean(np.abs(estimates.mean(axis=-2))**2, axis=-1) / noise),
                          snr, residual, errors, rng.random(shape), np.ones(shape, dtype=bool))
        for size in sizes:
            link = route_link(ch, size)
            holders[size].append((link.delivered, link.tx_samples, link.used))
    return {size: tuple(np.concatenate(item) for item in zip(*parts, strict=True)) for size, parts in holders.items()}


def metrics(truth, prediction, scope):
    present = prediction >= 1
    correct = prediction == truth
    recall = [correct[truth == z].mean() for z in range(1, 5) if np.any(truth == z)]
    return {"scope": scope, "rows": int(truth.size), "zone_accuracy": float(correct.mean()),
            "zone_macro_recall": float(np.mean(recall)), "coverage": float(present.mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    day = args.dataset / "data"
    training = [day / "day1" / name for name in ("subject1.csv", "subject1_coat.csv")]
    testing = [day / "day2" / f"subject{i}.csv" for i in range(1, 5)]
    data = [load(path) for path in training]
    pose = calibrate_orientation(data[0])
    background, detector, regressor = fit(data, pose)
    rows = []
    with new_stage(args.output) as out:
        for i, file in enumerate(testing):
            frames, thermistor, xy, seconds = load(file)
            frames = rig_axes(frames, *pose)
            zones = floor_zone(xy)
            inside = (np.abs(xy - [0., 2.5]) < np.tan(np.pi / 6) * 2.5).all(axis=1)
            z1 = estimate(frames, np.isfinite(frames), ROOM).decision
            _, full = world_full(frames, regressor)
            posterior = evaluate_spatial(frames, thermistor, background, detector)
            p5 = encode_posterior(posterior)
            raw = {"xy": xy, "time_s": seconds, "inside_floor_fov_proxy": inside, "p5": p5}
            local = {"Z1-local": z1, "Foreground-local": zone_decision(posterior), "FULL-regression-local": floor_zone(full)}
            links = synthetic_delivery(len(xy), 91201 + i, (1, 5, 72))
            hard = wire_roundtrip(np.where(z1 < 0, 255, z1).astype(np.uint8)[:, None], 1)[:, 0]
            for name, decision, b in (("Z1", np.where(hard == 255, -1, hard), 1),
                                      ("P5", zone_decision(wire_roundtrip(p5, 5)), 5), ("FULL-regression", floor_zone(full), 72)):
                delivered, samples, used = links[b]
                local[name] = np.where(delivered, decision[:, None], -1)
                np.testing.assert_array_equal(samples, used.sum(axis=-1) * PHY.budget(b).samples)
                raw[f"{b}__samples"], raw[f"{b}__delivered"], raw[f"{b}__used"] = samples, delivered, used
            for name, pred in local.items():
                raw[name] = pred
                for scope, keep in (("all", np.ones(len(xy), dtype=bool)), ("inside", inside), ("outside", ~inside)):
                    actual = np.broadcast_to(zones if pred.ndim == 1 else zones[:, None], pred.shape)
                    rate = 0 if pred.ndim == 1 else raw[f"{dict(Z1=1, P5=5, **{'FULL-regression': 72})[name]}__samples"][keep].mean() / 20.
                    result = {"test": file.stem, "method": name, "nonincreasing_timestamp_pairs": int(np.count_nonzero(np.diff(seconds) <= 0)),
                              "airtime_us": rate, **metrics(actual[keep], pred[keep], scope)}
                    if name == "FULL-regression-local":
                        result["coordinate_median_error_m"] = float(np.median(np.linalg.norm(full[keep] - xy[keep], axis=1)))
                    rows.append(result)
            npz_file(out / f"{file.stem}.npz", raw)
        csv_file(out / "metrics.csv", rows)
        source = subprocess.check_output(["git", "-C", str(args.dataset), "rev-parse", "HEAD"], text=True).strip()
        json_file(out / "manifest.json", {"dataset_doi": "10.1109/JIOT.2022.3161646", "dataset_commit": source,
                  "input_sha256": {str(p.relative_to(day)): sha256(p) for p in training + testing},
                  "source": tree_hash([Path(__file__), Path(__file__).with_name("thermal_foreground.py")]),
                  "inputs": "Measured thermal and Vive labels. Nominal synthetic RF transport independent of coordinates; no CSI inference.",
                  "supported_claim": "Day 2 subject-held spatial evaluation. Subject 1 is repeated from Day 1. No vacancy experiment or measured commissioning.",
                  "orientation_day1_only_swap_row_col_flips": pose,
                  "outputs": {p.name: sha256(p) for p in out.iterdir()}})


if __name__ == "__main__":
    main()
