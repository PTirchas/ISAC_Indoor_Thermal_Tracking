"""Bounded preprocessing ablation using only the Day-1 fit and validation blocks."""

import argparse
from pathlib import Path

import numpy as np
import torch

from checks.io_utils import load_json
from jispin.io import csv_file, json_file, new_stage, sha256, tree_hash
from research.faulkner_benchmark import CNN, CausalCNNLSTM, classical, predict_network, score, train_network
from research.faulkner_data import (blocked_split, local_coords, median_filter, recordings, survey_to_world,
                                    temporal_indices)


BASELINES = ('WKNN-causal', 'CNN-causal', 'CNN-LSTM-causal')
MODES = ('frozen-rank1', 'past-adaptive-rank1')


def rank1_residual(frames, seed, *, adaptive):
    smoothed = median_filter(frames, paper=False).reshape(-1, 64)
    if not adaptive:
        return smoothed - np.outer(smoothed @ seed, seed)
    result = np.empty_like(smoothed)
    direction = seed.copy()
    for i, current in enumerate(smoothed):
        result[i] = current - (direction @ current) * direction
        # A ten-second exponential time constant at the nominal 10 Hz. The
        # update is applied only after producing the current residual.
        direction += .01 * (current / np.linalg.norm(current) - direction)
        direction /= np.linalg.norm(direction)
    return result


def features(data, end, mode):
    prefix = median_filter(data['day1'].frames[:end], paper=False).reshape(-1, 64)
    _, _, directions = np.linalg.svd(prefix, full_matrices=False)
    seed = directions[0]
    if seed.sum() < 0:
        seed = -seed
    residuals = {name: rank1_residual(r.frames, seed, adaptive=mode == MODES[1]) for name, r in data.items()}
    training = residuals['day1'][:end]
    low, high = training.min(), training.max()
    return {name: ((v - low) / (high - low)).reshape(-1, 8, 8).astype(np.float32) for name, v in residuals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'benchmark', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    baseline = load_json(args.benchmark / 'manifest.json')
    data = recordings(args.dataset)
    split = blocked_split(data['day1'])
    train, validate, test = (split[k] for k in ('train', 'validation', 'test'))
    truth = data['day1'].xy
    target = local_coords(truth)
    end = train[-1] + 1
    predict = {tag: {} for tag in BASELINES}
    for name in data:
        with np.load(args.benchmark / f'{name}.npz', allow_pickle=False) as archive:
            for tag in BASELINES:
                predict[tag][name] = archive[tag]
    prepared, selection, training = {}, [], {}
    with new_stage(args.output) as out:
        for mode in MODES:
            prepared[mode] = features(data, end, mode)
            x = prepared[mode]['day1'].reshape(-1, 64)
            model = classical('wknn').fit(x[train], target[train])
            v = survey_to_world(model.predict(x[validate]))
            selection.append({'preprocessing': mode, 'day1_validation_mse_m2': float(np.mean(np.sum((v - truth[validate])**2, axis=1)))})
            predict[f'WKNN-{mode}'] = {name: survey_to_world(model.predict(frames.reshape(-1, 64)))
                                      for name, frames in prepared[mode].items()}
        winner = min(selection, key=lambda row: row['day1_validation_mse_m2'])['preprocessing']
        histories = {name: temporal_indices(r, 10) for name, r in data.items()}
        for label, factory, temporal in (('CNN', CNN, False), ('CNN-LSTM', CausalCNNLSTM, True)):
            tag = f'{label}-{winner}'
            matched = histories if temporal else {name: None for name in data}
            network, training[tag] = train_network(factory, prepared[winner]['day1'], target, split, matched['day1'], 32, out / f'{tag}.pt')
            if temporal:
                matched['day1'][test[0]:] = np.maximum(matched['day1'][test[0]:], test[0])
            predict[tag] = {name: predict_network(network, x, matched[name]) for name, x in prepared[winner].items()}
        csv_file(out / 'metrics.csv', score(predict, data, split, out))
        csv_file(out / 'validation.csv', selection)
        json_file(out / 'training_trace.json', training)
        json_file(out / 'manifest.json', {
            'benchmark_sha256': sha256(args.benchmark / 'manifest.json'), 'input_hashes': baseline['input_hashes'],
            'selection': winner, 'selection_rule': 'Day-1 validation position MSE in weighted KNN, among the two alternative transforms only',
            'hybrid_estimator': 'original causal checkpoint fixed, not selected with these results',
            'source': tree_hash([Path(__file__), Path(__file__).with_name('faulkner_benchmark.py'), Path(__file__).with_name('faulkner_data.py')]),
            'outputs': {p.name: sha256(p) for p in out.iterdir()},
        })


if __name__ == '__main__':
    main()
