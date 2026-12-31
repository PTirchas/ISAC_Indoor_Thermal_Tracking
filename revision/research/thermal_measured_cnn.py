"""Day-1-trained two-dimensional convolutional measured thermal reference."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jispin.io import csv_file, json_file, new_stage, sha256, tree_hash
from research.thermal_measured import calibrate_orientation, floor_zone, load, metrics, rig_axes
from research.sensing_data import wire_roundtrip


def inputs(frames):
    codec = np.clip(np.rint(frames * 4), 0, 255).astype(np.uint8)
    valid = np.packbits(np.isfinite(frames).reshape(-1, 64), axis=-1, bitorder="big")
    decoded = wire_roundtrip(np.column_stack((codec.reshape(-1, 64), valid)), 72)[..., :64]
    data = decoded.astype(np.float32).reshape(-1, 8, 8) * .25
    mean = np.median(data, axis=(1, 2), keepdims=True)
    return torch.from_numpy(np.stack(((data - 24) / 4, (data - mean) / 4), axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.dataset / "data"
    training = [root / "day1" / name for name in ("subject1.csv", "subject1_coat.csv")]
    testing = [root / "day2" / f"subject{i}.csv" for i in range(1,5)]
    train = [load(p) for p in training]
    pose = calibrate_orientation(train[0])
    torch.manual_seed(81412)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x = torch.cat([inputs(rig_axes(frames, *pose)) for frames, _, _, _ in train])
    y = torch.from_numpy(np.concatenate([xy for _, _, xy, _ in train]).astype(np.float32))
    y = (y - torch.tensor([0., 2.5])) / 2.5
    model = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                          nn.AvgPool2d(2), nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    history = []
    for _ in range(12):
        loss_total = 0.
        for pick in torch.randperm(len(x)).split(256):
            objective = nn.functional.smooth_l1_loss(model(x[pick]), y[pick], beta=.15)
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            loss_total += objective.item() * len(pick)
        history.append(loss_total / len(x))
    model.eval()
    rows = []
    with new_stage(args.output) as out, torch.no_grad():
        for p in testing:
            frames, _, truth, _ = load(p)
            predicted = np.concatenate([model(q).numpy() for q in inputs(rig_axes(frames,*pose)).split(512)]) * 2.5 + [0., 2.5]
            keep = (np.abs(truth - [0., 2.5]) < np.tan(np.pi / 6) * 2.5).all(axis=1)
            for tag, scope in (("all", np.ones(len(keep), dtype=bool)), ("inside", keep), ("outside", ~keep)):
                rows.append({"test":p.stem, "method":"CNN-local-72-input", **metrics(floor_zone(truth[scope]), floor_zone(predicted[scope]), tag),
                            "coordinate_median_error_m": float(np.median(np.linalg.norm(predicted[scope] - truth[scope], axis=1)))})
        csv_file(out / "metrics.csv", rows)
        torch.save(model.state_dict(), out / "cnn.pt")
        json_file(out / "manifest.json", {"role":"measured thermal branch, alternate same-split supervised reference", "train_loss":history,
                    "input_hashes":{str(p.relative_to(root)):sha256(p) for p in training + testing},
                    "source":tree_hash([Path(__file__)]), "outputs":{p.name:sha256(p) for p in out.iterdir()}})


if __name__ == "__main__":
    main()
