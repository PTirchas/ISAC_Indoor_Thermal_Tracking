"""Verify exact on-wire payloads and compare single-checkpoint encoder objectives."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch

from jispin.data import BUDGET_KEYS, build_panel
from jispin.evaluate import evaluate, fit_calibration
from jispin.io import WORKSPACE, csv_file, execution_sources, json_file, new_stage, npz_file, sha256
from jispin.models import (METHODS, METHOD_BY_ID, Method, expand, fit_spatial_encoder,
                          pack_s1, predict_scores, to_tensor)
from jispin.phy import PHY, pack_frame, unpack_frame
from jispin.run import load_models, session_manifest, split_audit
from jispin.scenes import load_config, make_cohort
from jispin.statistics import Bootstrap, counts, interval
from jispin.stress import NOMINAL


VARIANTS = {
    "E0": (False, False, False, False),
    "E-SI": (True, False, False, False),
    "E-SI-warm": (True, True, False, False),
    "E0-balanced": (False, False, True, False),
    "E-SI-balanced": (True, False, True, False),
    "E-SI-shuffled": (True, False, False, True),
}
COMPARE = {"E-SI": "E0", "E-SI-warm": "E0", "E-SI-balanced": "E0-balanced",
           "E0-balanced": "E0", "E-SI-shuffled": "E-SI"}


def serialize(code, size):
    """Round-trip the real frame bytes and return only the received payload."""
    if code.dtype != np.uint8 or code.shape[-1] != size:
        raise ValueError(f"expected a uint8 array of {size}-byte reports")
    rows = code.reshape(int(np.prod(code.shape[:-1])), size)
    received = np.empty_like(rows)
    ledger = hashlib.sha256()
    for i, row in enumerate(rows):
        frame = pack_frame(row.tobytes(), sequence=i % 65536, mode=size)
        if len(frame) * 8 != PHY.budget(size).protected_bits:
            raise RuntimeError("frame length does not match protected bits")
        payload = unpack_frame(frame)
        ledger.update(frame)
        received[i] = np.frombuffer(payload, dtype=np.uint8)
    decoded = received.reshape(code.shape)
    np.testing.assert_array_equal(decoded, code)
    return decoded, ledger.hexdigest()


def primary_reports(fitted, panel):
    transform = fitted.transform
    thermal = transform.model_input(panel.frames, panel.masks)
    codes = {
        "FULL": transform.pack_full(panel.frames, panel.masks),
        "S1": pack_s1(fitted.thermal_s1, panel.dense),
        "K8": fitted.compact_range.pack(panel.compact),
    }
    codes["FULL-history"] = codes["FULL"]
    for receiver, representation in (("E-SI", "E-SI"), ("E0-FUSE", "E0"),
                                     ("E-SI-direct", "E-SI-direct")):
        (member,) = fitted.networks[receiver]
        codes[representation] = member.encoder.pack(thermal)
    for (kind, depth), source in fitted.classical.items():
        encoded = source.pack(transform, panel.frames, panel.masks)
        for size in (1, 8):
            codes[f"{kind}{size}" + ("-history" if depth == 4 else "")] = encoded[..., :size]
    return codes


@torch.no_grad()
def budget_audit(fitted, panel, out):
    payloads = primary_reports(fitted, panel)
    records, hashes, raw = [], {}, {}
    for method in METHODS:
        link = panel.links[method.budget]
        size, retry = BUDGET_KEYS[method.budget]
        if method.modality == "prior":
            records.append({"method": method.id, "payload_bytes": 0, "protected_bits": 0,
                            "samples_per_attempt": 0, "forward_samples": 0, "report_source": "none"})
            continue
        representation = {"RF": "E-SI", "B-RF": "S1"}.get(method.id, method.representation)
        code = payloads[representation] if representation else np.empty(panel.y.shape + (0,), dtype=np.uint8)
        if representation not in hashes:
            raw[representation or "probe"], hashes[representation] = serialize(code, size)
        np.testing.assert_array_equal(link.samples, link.used.sum(axis=-1) * PHY.budget(size).samples)
        records.append({"method": method.id, "payload_bytes": size,
                        "protected_bits": PHY.budget(size).protected_bits, "retry": retry,
                        "samples_per_attempt": PHY.budget(size).samples,
                        "forward_samples": int(link.samples.sum()), "report_source": representation or "probe",
                        "serialized_frame_stream_sha256": hashes[representation]})
    for name in ("E-SI", "E0-FUSE", "E-SI-direct"):
        method = METHOD_BY_ID[name]
        (network,) = fitted.networks[name]
        code = raw[method.representation]
        link = panel.links[method.budget]
        csi = fitted.normalize_csi(link.csi)
        values = expand(code.astype(np.float32) / 255, csi.shape[-2])
        a, b = network.heads.both(to_tensor(values), to_tensor(csi))
        scores = predict_scores(fitted, panel, (method,))[name]
        np.testing.assert_array_equal(a.numpy(), scores.thermal)
        np.testing.assert_array_equal(b.numpy(), scores.joint)
    csv_file(out / "serialized_baselines.csv", records)
    npz_file(out / "verified_payloads.npz", raw)

    archived = WORKSPACE / "revision/runs/development-oof/fit/models.joblib"
    old = joblib.load(archived)
    thermal = old.transform.model_input(panel.frames, panel.masks)
    old_checks = {}
    for method in ("E-SI", "E0-FUSE", "E-SI-direct"):
        members = [net.encoder.pack(thermal) for net in old.networks[method]]
        different = np.any(np.stack(members) != members[0], axis=(0, -1))
        old_checks[method] = {"members": len(members), "bytes_per_member": members[0].shape[-1],
            "windows_different_member_codes": int(different.sum()), "windows": different.size,
            "charge_if_all_concatenated_in_one_frame_samples": PHY.budget(24).samples}
    json_file(out / "archived_budget_failure.json", {"stage": "INVALID_RATE_COMPARISON",
        "archived_models_sha256": sha256(archived), "forward_samples_charged_per_attempt": 512,
        "distinct_payloads_needed": old_checks,
        "note": "The original predictions would require three serialized codes. A new physical experiment would be needed to cost a longer or multi-packet design."})


def shuffled_csi(panel, link):
    """Break paired thermal/RF training while keeping same-room RF sessions intact."""
    rooms = np.array([s.room.id for s in panel.sessions])
    order = np.arange(len(rooms))
    for room in dict.fromkeys(rooms):
        sessions = np.flatnonzero(rooms == room)
        order[sessions] = np.roll(sessions, 1)
    return link.csi[order], link.csi_available[order]


def compare_variants(run, train, cal, select, gate, fitted, cfg, out):
    log, records, contrasts, raw, codes = [], [], [], {"truth": gate.y}, {}
    manifest = session_manifest(gate)
    plan = Bootstrap.make(manifest, 500, 772023)
    fit_link = train.links["8"]
    labels = expand(train.y, fit_link.delivered.shape[-1])
    train_t = expand(fitted.transform.model_input(train.frames, train.masks), labels.shape[-1])
    gate_t = fitted.transform.model_input(gate.frames, gate.masks)
    y = expand(gate.y, labels.shape[-1])
    xtrain = train_t[fit_link.delivered]
    ytrain = labels[fit_link.delivered]
    common = (METHOD_BY_ID["B-RF"], METHOD_BY_ID["RF"])
    duration = cfg["epochs_encoder"]
    for seed in cfg["model_seeds"]:
        results, distributions = {}, {}
        for name, (side, warm, balanced, shuffle) in VARIANTS.items():
            path = f"{name}-{seed}"
            if seed == cfg["model_seeds"][0] and name in {"E0", "E-SI"}:
                # The registered deployment seed is evaluated as a single method.
                receiver = fitted.networks["E0-FUSE" if name == "E0" else "E-SI"][0]
            else:
                csi, available = shuffled_csi(train, fit_link) if shuffle else (fit_link.csi, fit_link.csi_available)
                _, receiver = fit_spatial_encoder(xtrain, fitted.normalize_csi(csi[fit_link.delivered]),
                    available[fit_link.delivered], ytrain, cfg, seed, path, log, with_side_info=side,
                    thermal_warmup=duration // 2 if warm else 0, class_balanced=balanced)
            method = Method(name, 5, "8", "E-SI")
            model = replace(fitted, networks={name: [receiver]})
            selected = fit_calibration(model, cal, select, common + (method,), cfg)
            outputs = evaluate(model, selected, gate, (method,))[name]
            raw[f"{path}__decision"] = outputs.decision
            code, digest = serialize(receiver.encoder.pack(gate_t), 8)
            codes[path] = code
            point, samples, room = plan.apply(counts(y, outputs.decision, 5, samples=outputs.tx_samples), 5)
            thermal = outputs.thermal_probabilities.argmax(axis=-1)
            therm, _, _ = plan.apply(counts(y, thermal, 5), 5)
            joint = outputs.route == 3
            low, high = interval(samples["conservative_ba"])
            records.append({"model": name, "seed": seed, "rows": y.size, "family": "all",
                "ba_low": low, "ba_high": high, **point, "thermal_ideal_ba": therm["conservative_ba"],
                "both_rows": int(joint.sum()), "both_accuracy": float((outputs.decision[joint] == y[joint]).mean()),
                "frame_stream_sha256": digest})
            for family in dict.fromkeys(plan.families):
                pick = [i for i, value in enumerate(plan.families) if value == family]
                records.append({"model": name, "seed": seed, "family": family,
                                **{k: np.mean(v[pick]) for k, v in room.items()}})
            results[name], distributions[name] = point, samples
            print(f"encoder {path}: BA {point['conservative_ba']:.4f}", flush=True)
        for left, right in COMPARE.items():
            draws = distributions[left]["conservative_ba"] - distributions[right]["conservative_ba"]
            low, high = interval(draws)
            contrasts.append({"seed": seed, "candidate": left, "comparison": right,
                "difference": results[left]["conservative_ba"] - results[right]["conservative_ba"],
                "low": low, "high": high, "sample_difference":
                (results[left]["airtime_us"] - results[right]["airtime_us"]) * PHY.sample_hz / 1e6})
    csv_file(out / "variants.csv", records)
    csv_file(out / "paired_seed_contrasts.csv", contrasts)
    csv_file(out / "training_curves.csv", log)
    csv_file(out / "sessions.csv", manifest)
    npz_file(out / "variant_predictions.npz", raw)
    npz_file(out / "variant_payloads.npz", codes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = load_config("study")
    sources = execution_sources()
    fitted, _, hashes = load_models(args.run)
    with new_stage(args.run / "encoders") as out:
        gate = build_panel(make_cohort("gate", cfg) + make_cohort("robustness", cfg), cfg, NOMINAL)
        budget_audit(fitted, gate, out)
        panels = {role: build_panel(make_cohort(role, cfg), cfg, NOMINAL)
                  for role in ("fit", "calibrate", "select")}
        json_file(out / "split_audit.json", split_audit({**panels, "comparison": gate}))
        compare_variants(args.run, *panels.values(), gate, fitted, cfg, out)
        json_file(out / "manifest.json", {"stage": "DEV", "wall_s": perf_counter() - start,
            "model_sha256": hashes["models.joblib"], "sources": sources,
            "outputs": {f.name: sha256(f) for f in out.iterdir()}})


if __name__ == "__main__":
    main()
