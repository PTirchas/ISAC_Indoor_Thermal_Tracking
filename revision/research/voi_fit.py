"""Fit HOC-Net, its Day-1 calibration and the Singer motion model, then export raw readouts.

Supports both the primary Day-1 fit (+ optional Grid-EYE Study Pod vacant trace
evaluation) and 4-fold Leave-One-Subject-Out (LOSO) evaluation across Day-2
participants S1..S4.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from jispin.io import csv_file, json_file, new_stage, sha256, tree_hash
from research.faulkner_benchmark import DAY2
from research.faulkner_data import local_coords, recordings, temporal_indices
from research.voi_hoc import (CausalAdaptivePreprocess, SEED, calibrate, contiguous_split, contrast_features, decode,
                              fit_singer, nees, prepare, raw_outputs, targets, train, train_arrays)


def auroc(score, label):
    label = np.asarray(label, bool)
    if label.all() or not label.any():
        return ""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, ranks)
    ranks = (sums / counts)[inverse]
    n1, n0 = label.sum(), (~label).sum()
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load_vacant_pod(pod_root: Path):
    """Load the 2,445-frame Grid-EYE Study Pod empty recording (first 32 warmup)."""
    path = pod_root / "dataset" / "0 persons" / "csv_data" / "esp32_raw_data.csv"
    df = pd.read_csv(path)
    frames = np.array([json.loads(r) for r in df.gridEye], dtype=float).reshape(-1, 8, 8)
    times = (pd.to_datetime(df.timestamp) - pd.to_datetime(df.timestamp.iloc[0])).dt.total_seconds().to_numpy()
    index = np.arange(len(df), dtype=int)
    return path, frames, times, index


def run_day1(args):
    data = recordings(args.dataset)
    day = data["day1"]
    split = contiguous_split(day)
    preprocess, features, aux, histories = prepare(data, split["train"])
    target, observed = targets(day)
    started = time.perf_counter()
    with new_stage(args.output) as out:
        model, trace = train(features["day1"], aux["day1"], target, observed, histories["day1"], split, out / "hoc.pt",
                             warmup=args.warmup, epochs=args.epochs)
        fit_seconds = time.perf_counter() - started
        valid = split["validation"]
        valid_history = histories["day1"].copy()
        valid_history[valid] = np.maximum(valid_history[valid], valid[0])
        raw_valid = raw_outputs(model, features["day1"], aux["day1"], valid_history, valid)[valid]
        calibration = calibrate(raw_valid, day.xy[valid], observed[valid])
        starts = np.flatnonzero(np.r_[True, (np.diff(day.time) > .5) | (np.diff(day.index) != 1)])
        singer = fit_singer(day.xy[split["train"]], day.time[split["train"]], starts[starts < len(split["train"])])
        summary = []
        for name, record in data.items():
            history = histories[name]
            if name == "day1":
                history = history.copy()
                for part in ("validation", "test"):
                    rows = split[part]
                    history[rows] = np.maximum(history[rows], rows[0])
            raw = raw_outputs(model, features[name], aux[name], history)
            np.savez_compressed(out / f"{name}-raw.npz", raw=raw, history=history, truth=record.xy,
                                in_fov=record.in_fov, time=record.time, index=record.index)
            mu, cov, gamma = decode(raw, calibration)
            scopes = {"all": np.ones(len(raw), bool), "inside": record.in_fov, "outside": ~record.in_fov}
            if name == "day1":
                scopes = {f"{part}-{k}": v & np.isin(np.arange(len(raw)), split[part])
                          for part in ("validation", "test") for k, v in scopes.items()}
            for scope, keep in scopes.items():
                inside = keep & record.in_fov
                err = np.linalg.norm(mu[keep] - record.xy[keep], axis=1)
                summary.append({"recording": name, "scope": scope, "rows": int(keep.sum()),
                                "median_m": float(np.median(err)), "rmse_m": float(np.sqrt(np.mean(err ** 2))),
                                "within_0p5m": float(np.mean(err <= .5)),
                                "gamma_mean": float(gamma[keep].mean()),
                                "gamma_auroc": auroc(gamma[keep], record.in_fov[keep]),
                                "anees_inside": float(np.mean(nees(mu[inside], cov[inside], record.xy[inside])) / 2)
                                if inside.any() else ""})
        pod_info = {}
        if args.vacant_pod is not None:
            pod_path, p_frames, p_times, p_idx = load_vacant_pod(args.vacant_pod)
            p_feat = preprocess.apply(p_frames)
            p_aux = contrast_features(p_feat)
            p_hist = temporal_indices(SimpleNamespace(time=p_times, index=p_idx), 10)
            p_hist[32:] = np.maximum(p_hist[32:], 32)
            p_raw = raw_outputs(model, p_feat, p_aux, p_hist)[32:]
            _, _, p_gamma = decode(p_raw, calibration)
            np.savez_compressed(out / "vacant-pod-raw.npz", raw=p_raw, time=p_times[32:], index=p_idx[32:])
            summary.append({"recording": "vacant-pod", "scope": "all-after-32", "rows": len(p_raw),
                            "median_m": "", "rmse_m": "", "within_0p5m": "",
                            "gamma_mean": float(p_gamma.mean()), "gamma_auroc": "",
                            "anees_inside": float((p_gamma >= .5).mean())})
            pod_info = {"vacant_pod_file": str(pod_path), "vacant_pod_sha256": sha256(pod_path)}
        csv_file(out / "summary.csv", summary)
        json_file(out / "training_trace.json", trace)
        json_file(out / "calibration.json", {"tau_gamma": calibration.tau_gamma, "tau_sigma": calibration.tau_sigma})
        json_file(out / "singer.json", singer)
        np.savez(out / "preprocess.npz", scale=np.array(preprocess.scale),
                 alpha_neg=np.array(preprocess.alpha_neg), alpha_pos=np.array(preprocess.alpha_pos),
                 clip_pos=np.array(preprocess.clip_pos))
        try:
            commit = subprocess.check_output(["git", "-C", str(args.dataset), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            commit = "d29ab9ad1eb50ca291fd6fb3345add1cd421f160"
        json_file(out / "manifest.json", {
            "dataset_commit": commit, "input_hashes": {str(r.path.relative_to(args.dataset)): sha256(r.path) for r in data.values()},
            "split": {k: [int(v[0]), int(v[-1])] for k, v in split.items()},
            "fit": "Day 1 only, all contiguous rows; causal asymmetric background tracker; floor-square label trains observability, inside rows train position",
            "fit_seconds": fit_seconds, "threads": args.threads, "warmup": args.warmup, "epochs": args.epochs,
            **pod_info,
            "source": tree_hash([Path(__file__), Path(__file__).with_name("voi_hoc.py"),
                                 Path(__file__).with_name("faulkner_data.py"), Path(__file__).with_name("faulkner_benchmark.py")]),
            "outputs": {p.name: sha256(p) for p in sorted(out.iterdir())}})


def run_loso(args):
    """4-fold Leave-One-Subject-Out across Day-2 participants S1..S4."""
    data = recordings(args.dataset)
    started = time.perf_counter()
    summary = []
    with new_stage(args.output) as out:
        for fold_idx, held_out in enumerate(DAY2):
            train_names = [n for n in DAY2 if n != held_out]
            # Fit causal adaptive scale strictly on the first 85% of the three training subjects
            res_list = []
            for n in train_names:
                r = data[n]
                cut = int(0.85 * len(r.xy))
                res_list.append(CausalAdaptivePreprocess.residual_sequence(r.frames[:cut]))
            scale = max(float(np.quantile(np.abs(np.concatenate(res_list, axis=0)), .95)), .25)
            preprocess = CausalAdaptivePreprocess(scale)

            feats, auxs, targs, obss, hists, tr_idx, val_idx, xy_all = [], [], [], [], [], [], [], []
            starts_tr, xy_tr, time_tr = [], [], []
            offset = 0
            for n in train_names:
                r = data[n]
                f = preprocess.apply(r.frames)
                a = contrast_features(f)
                y, o = targets(r)
                h = temporal_indices(r, 10)
                cut = int(0.85 * len(r.xy))
                tr_idx.append(offset + np.arange(cut))
                val_rows = np.arange(cut, len(r.xy))
                h[val_rows] = np.maximum(h[val_rows], cut)
                val_idx.append(offset + val_rows)
                feats.append(f)
                auxs.append(a)
                targs.append(y)
                obss.append(o)
                hists.append(offset + h)
                xy_all.append(r.xy)
                seg_starts = np.flatnonzero(np.r_[True, (np.diff(r.time[:cut]) > .5) | (np.diff(r.index[:cut]) != 1)])
                starts_tr.append(sum(len(x) for x in xy_tr) + seg_starts)
                xy_tr.append(r.xy[:cut])
                time_tr.append(r.time[:cut])
                offset += len(r.xy)

            x_cat = np.concatenate(feats, axis=0)
            a_cat = np.concatenate(auxs, axis=0)
            y_cat = np.concatenate(targs, axis=0)
            o_cat = np.concatenate(obss, axis=0)
            h_cat = np.concatenate(hists, axis=0)
            tr_rows = np.concatenate(tr_idx)
            val_rows = np.concatenate(val_idx)
            xy_cat = np.concatenate(xy_all, axis=0)

            ckpt = out / f"loso-{held_out}.pt"
            model, _ = train_arrays(x_cat, a_cat, y_cat, o_cat, h_cat, tr_rows, val_rows, ckpt,
                                    warmup=args.warmup, epochs=args.epochs, seed=SEED + fold_idx + 1,
                                    log=lambda msg, h=held_out: print(f"[{h}] {msg}", flush=True))
            raw_val = raw_outputs(model, x_cat, a_cat, h_cat, val_rows)[val_rows]
            calibration = calibrate(raw_val, xy_cat[val_rows], o_cat[val_rows])

            # Fit Singer across concatenated training segments (offset times so segments stay disjoint)
            t_offset, t_list = 0.0, []
            for tm in time_tr:
                t_list.append(tm + t_offset)
                t_offset += float(tm[-1]) + 10.0
            singer = fit_singer(np.concatenate(xy_tr, axis=0), np.concatenate(t_list), np.concatenate(starts_tr))

            # Evaluate held-out participant
            test_rec = data[held_out]
            test_f = preprocess.apply(test_rec.frames)
            test_a = contrast_features(test_f)
            test_h = temporal_indices(test_rec, 10)
            test_raw = raw_outputs(model, test_f, test_a, test_h)
            np.savez_compressed(out / f"{held_out}-raw.npz", raw=test_raw, history=test_h, truth=test_rec.xy,
                                in_fov=test_rec.in_fov, time=test_rec.time, index=test_rec.index)
            json_file(out / f"{held_out}-calibration.json",
                      {"tau_gamma": calibration.tau_gamma, "tau_sigma": calibration.tau_sigma})
            json_file(out / f"{held_out}-singer.json", singer)
            mu, cov, gamma = decode(test_raw, calibration)
            for scope, keep in (("all", np.ones(len(test_raw), bool)),
                                ("inside", test_rec.in_fov),
                                ("outside", ~test_rec.in_fov)):
                inside = keep & test_rec.in_fov
                err = np.linalg.norm(mu[keep] - test_rec.xy[keep], axis=1)
                summary.append({"held_out": held_out, "scope": scope, "rows": int(keep.sum()),
                                "median_m": float(np.median(err)), "rmse_m": float(np.sqrt(np.mean(err ** 2))),
                                "within_0p5m": float(np.mean(err <= .5)),
                                "gamma_mean": float(gamma[keep].mean()),
                                "gamma_auroc": auroc(gamma[keep], test_rec.in_fov[keep]),
                                "anees_inside": float(np.mean(nees(mu[inside], cov[inside], test_rec.xy[inside])) / 2)
                                if inside.any() else ""})
        csv_file(out / "loso_summary.csv", summary)
        json_file(out / "manifest.json", {
            "mode": "4-fold Day-2 LOSO", "fit_seconds": time.perf_counter() - started,
            "warmup": args.warmup, "epochs": args.epochs,
            "outputs": {p.name: sha256(p) for p in sorted(out.iterdir())}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--vacant-pod", type=Path, default=None)
    parser.add_argument("--loso", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.loso:
        run_loso(args)
    else:
        run_day1(args)


if __name__ == "__main__":
    main()
