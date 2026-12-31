"""5-seed HOC-Net replication (frozen seed 52911 + 4 fresh seeds 52912..52915).

Trains the 4 additional Day-1 seeds in parallel (2 CPU threads each) and
evaluates all 5 seeds on unseen S2-S4 (N0-N3 uncoded) + vacant Study Pod.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from checks.io_utils import load_json
from jispin.io import csv_file, json_file, sha256
from jispin.phy import route_link
from research.faulkner_benchmark import DAY2
from research.faulkner_data import SENSOR_XY, recordings, temporal_indices
from research.faulkner_hybrid_transport import PROFILES, flat_channel
from research.voi_audit import _channel_slice
from research.voi_baselines import run_cov_voi
from research.voi_fit import load_vacant_pod
from research.voi_hoc import (
    Calibration,
    calibrate,
    contiguous_split,
    contrast_features,
    decode,
    prepare,
    raw_outputs,
    targets,
    train_arrays,
)
from research.voi_study import GAMMA_MIN, UNSEEN_DAY2, nominal_expected_costs
from research.voi_tracker import prepare_voi_bundle, simulate_voi_osr, workspace_reversion_rate


def _train_one_seed(job: tuple[str, str, str, int, int, int]):
    dataset_s, pod_s, out_s, seed, warmup, epochs = job
    torch.set_num_threads(2)
    out_dir = Path(out_s)
    if (out_dir / "done.json").exists():
        print(f"Seed {seed}: reusing completed {out_dir}", flush=True)
        return seed
    out_dir.mkdir(parents=True, exist_ok=True)
    data = recordings(Path(dataset_s))
    day = data["day1"]
    split = contiguous_split(day)
    preprocess, features, aux, histories = prepare(data, split["train"])
    target, observed = targets(day)
    model, _ = train_arrays(
        features["day1"], aux["day1"], target, observed, histories["day1"],
        split["train"], split["validation"], out_dir / "hoc.pt",
        warmup=warmup, epochs=epochs, seed=seed,
        log=lambda msg: print(f"[seed {seed}] {msg}", flush=True),
    )
    valid = split["validation"]
    vh = histories["day1"].copy()
    vh[valid] = np.maximum(vh[valid], valid[0])
    raw_val = raw_outputs(model, features["day1"], aux["day1"], vh, valid)[valid]
    cal = calibrate(raw_val, day.xy[valid], observed[valid])
    json_file(out_dir / "calibration.json", {"tau_gamma": cal.tau_gamma, "tau_sigma": cal.tau_sigma})

    for rname in UNSEEN_DAY2:
        rec = data[rname]
        raw = raw_outputs(model, features[rname], aux[rname], histories[rname])
        np.savez_compressed(out_dir / f"{rname}-raw.npz", raw=raw, time=rec.time, index=rec.index)

    _, p_frames, p_times, p_idx = load_vacant_pod(Path(pod_s))
    p_feat = preprocess.apply(p_frames)
    p_aux = contrast_features(p_feat)
    p_hist = temporal_indices(SimpleNamespace(time=p_times, index=p_idx), 10)
    p_hist[32:] = np.maximum(p_hist[32:], 32)
    p_raw = raw_outputs(model, p_feat, p_aux, p_hist)[32:]
    np.savez_compressed(out_dir / "vacant-pod-raw.npz", raw=p_raw, time=p_times[32:], index=p_idx[32:])
    json_file(out_dir / "done.json", {"seed": seed, "tau_gamma": cal.tau_gamma, "tau_sigma": cal.tau_sigma})
    return seed


def _make_uncoded_links(radio, p_idx: int):
    ch1 = _channel_slice(radio, p_idx)
    r4, r6 = route_link(ch1, 4, retry=True), route_link(ch1, 6, retry=True)
    return {4: (r4.delivered[:, 0], r4.tx_samples[:, 0] / 20.0),
            6: (r6.delivered[:, 0], r6.tx_samples[:, 0] / 20.0)}


def _eval_seed(seed: int, sdir: Path, data: dict, study_man: dict, nom_costs: dict) -> list[dict]:
    cal_d = load_json(sdir / "calibration.json")
    cal = Calibration(tau_gamma=float(cal_d["tau_gamma"]), tau_sigma=float(cal_d["tau_sigma"]))
    bv = float(study_man["singer"]["beta_v"])
    sa = float(study_man["singer"]["sigma_a"])
    br = float(study_man["beta_r"])
    assert abs(br - workspace_reversion_rate(bv, sa)) < 1e-12

    rec_info = {}
    for ordinal, rname in enumerate(DAY2, 1):
        if rname not in UNSEEN_DAY2:
            continue
        rec = data[rname]
        starts = np.flatnonzero(np.r_[True, (np.diff(rec.time) > 0.5) | (np.diff(rec.index) != 1)])
        with np.load(sdir / f"{rname}-raw.npz") as raw_arc:
            mu_h, cov_h, gam_h = decode(raw_arc["raw"], cal)
        radio = flat_channel(len(rec.xy), starts, 12000 + ordinal)
        links = {prof["id"]: _make_uncoded_links(radio, p_idx) for p_idx, prof in enumerate(PROFILES)}
        b_on = prepare_voi_bundle(mu_h, cov_h, gam_h, rec.time, starts, bv, sa,
                                  beta_r=br, gamma_min=GAMMA_MIN, formats=(4, 6))
        b_off = prepare_voi_bundle(mu_h, cov_h, np.ones_like(gam_h), rec.time, starts, bv, sa,
                                   beta_r=br, gamma_min=GAMMA_MIN, formats=(4, 6))
        rec_info[rname] = {"rec": rec, "starts": starts, "mu": mu_h, "cov": cov_h, "gamma": gam_h,
                           "links": links, "b_on": b_on, "b_off": b_off}

    with np.load(sdir / "vacant-pod-raw.npz") as parc:
        mu_p, cov_p, gam_p = decode(parc["raw"], cal)
        t_p = parc["time"]
    pod_starts = np.flatnonzero(np.r_[True, np.diff(t_p) > 0.5])
    pod_radio = flat_channel(len(t_p), pod_starts, 12006)
    pod_links = {prof["id"]: _make_uncoded_links(pod_radio, p_idx) for p_idx, prof in enumerate(PROFILES)}
    pod_on = prepare_voi_bundle(mu_p, cov_p, gam_p, t_p, pod_starts, bv, sa,
                                beta_r=br, gamma_min=GAMMA_MIN, formats=(4, 6))
    pod_off = prepare_voi_bundle(mu_p, cov_p, np.ones_like(gam_p), t_p, pod_starts, bv, sa,
                                 beta_r=br, gamma_min=GAMMA_MIN, formats=(4, 6))

    rows = []
    # Standalone HOC-Net
    eh, fvh = [], []
    for rname in UNSEEN_DAY2:
        info = rec_info[rname]
        eh.append(np.linalg.norm(info["mu"] - info["rec"].xy, axis=1))
        fvh.append(info["rec"].in_fov)
    eh, fvh = np.concatenate(eh), np.concatenate(fvh)
    rows.append({
        "seed": seed, "config": "HOC-Net", "occ_airtime_us": 0.0, "pod_tx_rate": 0.0,
        "proj_mix25_us": 0.0, "rmse_m": float(np.sqrt(np.mean(eh ** 2))),
        "in_fov_rmse_m": float(np.sqrt(np.mean(eh[fvh] ** 2))),
        "in_fov_within_0p5m": float(np.mean(eh[fvh] <= 0.5)), "out_fov_tx_rate": 0.0,
    })

    configs = [
        ("ON+VoI-Unw(0.01)",        True,  "voi",  0.01,  0.0),
        ("OFF+VoI-Unw(0.02)",       False, "voi",  0.02,  0.0),
        ("ON+VoI-OSR(0.005)",       True,  "voi",  0.005, 1.0),
        ("OFF+VoI-OSR(0.01)",       False, "voi",  0.01,  1.0),
        ("ON+VoI-GaussKL-2D(0.05)", True,  "kl2d", 0.05,  0.0),
        ("OFF+VoI-GaussKL-2D(0.07)", False, "kl2d", 0.07, 0.0),
        ("OFF+VoI-GaussKL-2D(0.09)", False, "kl2d", 0.09, 0.0),
        ("ON+VoI-GaussKL-2D(0.04)", True,  "kl2d", 0.04,  0.0),
    ]
    for cfg, g_on, kind, lam, pw in configs:
        el, txl, airl, fvl = [], [], [], []
        for rname in UNSEEN_DAY2:
            info = rec_info[rname]
            bun = info["b_on"] if g_on else info["b_off"]
            gam_s = info["gamma"] if (g_on or pw > 0.0) else np.ones_like(info["gamma"])
            for prof in PROFILES:
                pid = prof["id"]
                lnk = info["links"][pid]
                if kind == "kl2d":
                    rx_xy, tx_s, air_s = run_cov_voi(bun, info["starts"], bv, sa, br, lnk[6], nom_costs[pid][6], lam, mode="gauss_kl_2d")
                else:
                    res = simulate_voi_osr(info["mu"], info["cov"], gam_s, info["rec"].time, info["starts"],
                                           bv, sa, lnk, nom_costs[pid], beta_r=br, gamma_min=GAMMA_MIN,
                                           voi_gamma_power=pw, formats=(4, 6), lam=lam, precomputed=bun)
                    rx_xy, tx_s, air_s = res.rx_states[:, :2], res.transmitted, res.airtime_us
                el.append(np.linalg.norm(rx_xy - info["rec"].xy, axis=1))
                txl.append(tx_s); airl.append(air_s); fvl.append(info["rec"].in_fov)
        pbun = pod_on if g_on else pod_off
        pgam = gam_p if (g_on or pw > 0.0) else np.ones_like(gam_p)
        ptx, pair = [], []
        for prof in PROFILES:
            pid = prof["id"]
            plnk = pod_links[pid]
            if kind == "kl2d":
                _, txp, airp = run_cov_voi(pbun, pod_starts, bv, sa, br, plnk[6], nom_costs[pid][6], lam, mode="gauss_kl_2d")
            else:
                resp = simulate_voi_osr(mu_p, cov_p, pgam, t_p, pod_starts, bv, sa, plnk, nom_costs[pid],
                                        beta_r=br, gamma_min=GAMMA_MIN, voi_gamma_power=pw,
                                        formats=(4, 6), lam=lam, precomputed=pbun)
                txp, airp = resp.transmitted, resp.airtime_us
            ptx.append(float(txp.mean())); pair.append(float(airp.mean()))
        ea, ta, aa, fa = np.concatenate(el), np.concatenate(txl), np.concatenate(airl), np.concatenate(fvl)
        occ_air = float(aa.mean()); pod_air = float(np.mean(pair))
        rows.append({
            "seed": seed, "config": cfg, "occ_airtime_us": occ_air,
            "pod_tx_rate": float(np.mean(ptx)), "proj_mix25_us": 0.25 * occ_air + 0.75 * pod_air,
            "rmse_m": float(np.sqrt(np.mean(ea ** 2))),
            "in_fov_rmse_m": float(np.sqrt(np.mean(ea[fa] ** 2))),
            "in_fov_within_0p5m": float(np.mean(ea[fa] <= 0.5)),
            "out_fov_tx_rate": float(ta[~fa].mean()),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("vacant_pod", type=Path)
    parser.add_argument("hoc_dir", type=Path)
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    hoc_man = load_json(args.hoc_dir / "manifest.json")
    study_man = load_json(args.study_dir / "manifest.json")
    args.output.mkdir(parents=True, exist_ok=True)
    new_seeds = (52912, 52913, 52914, 52915)
    jobs = [
        (str(args.dataset), str(args.vacant_pod), str(args.output / f"seed-{s}"), s, args.warmup, args.epochs)
        for s in new_seeds
    ]
    print(f"Training {len(new_seeds)} additional HOC-Net seeds across {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        done_seeds = list(pool.map(_train_one_seed, jobs))
    print(f"Completed training seeds: {done_seeds}", flush=True)

    data = recordings(args.dataset)
    nom_costs = {
        prof["id"]: nominal_expected_costs(prof["snr_db"], prof["jitter_db"], prof["erasure"], (4, 6), fec=False)
        for prof in PROFILES
    }
    all_rows = []
    # Frozen seed 52911 (from voi-osr-v1/hoc-day1)
    all_rows.extend(_eval_seed(52911, args.hoc_dir, data, study_man, nom_costs))
    for s in new_seeds:
        all_rows.extend(_eval_seed(s, args.output / f"seed-{s}", data, study_man, nom_costs))

    # Aggregate mean / std / min / max across 5 seeds
    configs = []
    for r in all_rows:
        if r["config"] not in configs:
            configs.append(r["config"])
    summary_rows = []
    metric_keys = ("occ_airtime_us", "pod_tx_rate", "proj_mix25_us",
                   "rmse_m", "in_fov_rmse_m", "in_fov_within_0p5m", "out_fov_tx_rate")
    for cfg in configs:
        sub = [r for r in all_rows if r["config"] == cfg]
        srow = {"config": cfg, "n_seeds": len(sub)}
        for mk in metric_keys:
            vals = np.array([float(r[mk]) for r in sub], dtype=np.float64)
            srow[f"{mk}_mean"] = float(vals.mean())
            srow[f"{mk}_std"] = float(vals.std(ddof=1))
            srow[f"{mk}_min"] = float(vals.min())
            srow[f"{mk}_max"] = float(vals.max())
        summary_rows.append(srow)
        print(f"5-SEED {cfg:25s}: Occ={srow['occ_airtime_us_mean']:.2f}±{srow['occ_airtime_us_std']:.2f} "
              f"RMSE={srow['rmse_m_mean']:.3f}±{srow['rmse_m_std']:.3f} "
              f"InR={srow['in_fov_rmse_m_mean']:.3f}±{srow['in_fov_rmse_m_std']:.3f} "
              f"Hit={srow['in_fov_within_0p5m_mean']*100:.2f}±{srow['in_fov_within_0p5m_std']*100:.2f}% "
              f"PodTX={srow['pod_tx_rate_mean']*100:.2f}±{srow['pod_tx_rate_std']*100:.2f}%", flush=True)

    csv_file(args.output / "multiseed_per_seed.csv", all_rows)
    csv_file(args.output / "multiseed_summary.csv", summary_rows)
    json_file(args.output / "manifest.json", {
        "version": "voi-osr-v8-multiseed",
        "seeds": [52911, *new_seeds],
        "script_sha256": sha256(Path(__file__)),
        "outputs": {
            "multiseed_per_seed.csv": sha256(args.output / "multiseed_per_seed.csv"),
            "multiseed_summary.csv": sha256(args.output / "multiseed_summary.csv"),
        },
    })
    print(f"Wrote verified 5-seed results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
