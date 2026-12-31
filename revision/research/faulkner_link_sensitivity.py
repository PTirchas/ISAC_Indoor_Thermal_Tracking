"""Bounded paired link sweep and one decision-time causal gap-fill reference."""

import argparse
from pathlib import Path

import numpy as np
import torch

from checks.io_utils import load_json
from jispin.io import ROOT, csv_file, json_file, new_stage, npz_file, sha256, tree_hash
from jispin.phy import (ACTIVE, DATA, PHY, ChannelDraws, autoregressive, complex_normal, paired_erasure,
                        pilot_estimates, qpsk_pair_log_success, retry_residual, route_attempts, route_link,
                        synchronization_probability)
from research.faulkner_benchmark import DAY2
from research.faulkner_data import axis_zone, blocked_split, recordings, windows
from research.faulkner_hybrid import infer_lstm, load_models
from research.faulkner_hybrid_transport import coordinates, decode_full, hold_observations


SNR_SWEEP = (8, 10, 12, 14, 16, 20)
GRID = tuple((f'S{snr:02}', snr, .035) for snr in SNR_SWEEP) + (
    ('E12-low', 12, .005), ('E12-high', 12, .15), ('E20-high', 20, .15),
)
CODE = ('S10', 'S14', 'S20')
JITTER_DB = 1.8


def paired_grid(count, starts, seed):
    rng = np.random.default_rng(seed)
    slow = rng.standard_normal(count)
    for first, last in zip(starts, np.r_[starts[1:], count], strict=True):
        slow[first:last] = autoregressive(slow[first:last], .82)
    residual = retry_residual(rng.standard_normal(count), rng.standard_normal(count), .65)
    mean = np.array([x[1] for x in GRID])
    drop = np.array([x[2] for x in GRID])
    snr = mean[None, :, None] + JITTER_DB * (.7 * slow[:, None, None] + np.sqrt(1 - .7 ** 2) * residual[:, None])
    synchronized = rng.random((count, 1, 2)) < synchronization_probability(snr)
    erased = paired_erasure(rng.random((count, 1, 3)), drop, .35)
    uniform = np.broadcast_to(rng.random((count, 1, 2)), snr.shape)
    noise = 10 ** (-snr / 10)
    quality, pair_log = [], []
    for first in range(0, count, 256):
        scale = noise[first:first + 256]
        response = np.ones(scale.shape + (len(ACTIVE),), dtype=complex)
        # Pair the underlying innovations across every hypothetical link, not only across payload lengths.
        innovations = complex_normal(rng, (len(scale), 1, 2, PHY.preamble_symbols, len(ACTIVE)))
        estimate = pilot_estimates(response, scale, innovations).mean(axis=-2)
        quality.append(10 * np.log10(np.mean(np.abs(estimate) ** 2, axis=-1) / scale))
        pair_log.append(qpsk_pair_log_success(response, estimate, scale))
    return ChannelDraws(synchronized, erased, None, np.concatenate(quality), snr, np.broadcast_to(residual[:, None], snr.shape),
                        np.concatenate(pair_log), uniform, np.ones(snr.shape, dtype=bool))


def at_condition(channel, index):
    return ChannelDraws(**{k: None if v is None else v[:, index] for k, v in vars(channel).items()})


def repeated_dibits(frame_bytes):
    """Three frame-length streams, each with the same actual protected dibits."""
    bits = np.unpackbits(frame_bytes, axis=-1).reshape(len(frame_bytes), -1, 2)
    dibits = (2 * bits[..., 0] + bits[..., 1]).astype(np.uint8)
    return np.tile(dibits, (1, 3))


def majority_dibits(copies):
    """Decode an explicit hard-symbol majority. An all-different trio is invalid."""
    a, b, c = np.split(copies, 3, axis=-1)
    return np.where((a == b) | (a == c), a, np.where(b == c, b, -1)).astype(np.int8)


def triplicate_success(pair_log, size):
    pairs = 4 * (size + 12)
    a, b, c = np.split(np.exp(pair_log[..., np.arange(3 * pairs) % len(DATA)]), 3, axis=-1)
    both_or_third = a * b + (a * (1 - b) + (1 - a) * b) * c
    return np.prod(both_or_third, axis=-1)


def interpolated_history(frames, received, initial, segment_start):
    """Construct values whose next received anchor is used only at or after its arrival."""
    index = np.arange(len(frames))
    back = np.maximum.accumulate(np.where(received, index, -1))
    ahead = np.minimum.accumulate(np.where(received, index, len(index))[::-1])[::-1]
    segment = np.cumsum(segment_start)
    available = (back >= 0) & (ahead < len(index)) & (ahead > back)
    available &= segment[np.maximum(back, 0)] == segment[np.minimum(ahead, len(index) - 1)]
    out = hold_observations(frames, received, initial)
    a, b, j = back[available], ahead[available], index[available]
    weight = ((j - a) / (b - a))[:, None, None]
    out[j] = (1 - weight) * frames[a] + weight * frames[b]
    ready = np.where(available, ahead, np.maximum(back, 0))
    return out, ready


def recover_positions(model, preprocess, frame, history, received, initial, restart, *, interpolate):
    if interpolate:
        reconstructed, ready = interpolated_history(frame, received, initial, restart)
        target = np.flatnonzero(received)
        support = windows(len(frame), (-3, -2, -1, 0))[history[target]]
        if np.any(ready[support] > target[:, None, None]):
            raise AssertionError('The interpolation would access a future frame')
    else:
        reconstructed = hold_observations(frame, received, initial)
    return infer_lstm(model, preprocess.apply(reconstructed), history, received)


def pack_condition(output, condition, method, xy, received, used, reason, samples):
    for key, value in (('xy', xy), ('delivery', received), ('used', used), ('reason', reason), ('samples', samples)):
        output[f'{condition}|{method}|{key}'] = value


def capture(record, shard, channel, model, preprocess, median):
    history, restart = shard['history'], shard['acquisition_break']
    full_packet, compact_packet = shard['FULL64|frame'], shard['XY2|frame']
    raw = decode_full(full_packet[:, 10:-2])
    np.testing.assert_array_equal(raw, record.frames)
    compact = coordinates(compact_packet[:, 10:-2])
    coded = {size: repeated_dibits(frame) for size, frame in ((2, compact_packet), (64, full_packet))}
    for size, frame in ((2, compact_packet), (64, full_packet)):
        decoded = majority_dibits(coded[size]).astype(np.uint8)
        np.testing.assert_array_equal(np.packbits(np.stack((decoded >> 1, decoded & 1), axis=-1).reshape(len(frame), -1), axis=-1), frame)
    output = {'truth': shard['truth'], 'in_fov': shard['inside'], 'start': restart, 'index': shard['index'],
              'pair_log': channel.pair_log_success, 'uniform': channel.decoder_uniform, 'synchronized': channel.synchronized,
              'erased': channel.erased, 'snr': channel.true_snr_db, 'xy2_ideal': compact, 'full_ideal': shard['FULL64|ideal_xy'],
              'xy2_coded': coded[2], 'full_coded': coded[64]}
    for p, profile in enumerate(('N0', 'N1', 'N2', 'N3')):
        current = shard['64|ARQ|delivered'][:, p]
        held = recover_positions(model, preprocess, raw, history, current, median, restart, interpolate=False)
        np.testing.assert_allclose(held, shard['FULL64|ARQ|xy'][:, p], atol=2e-6, rtol=0, equal_nan=True)
        interp = recover_positions(model, preprocess, raw, history, current, median, restart, interpolate=True)
        for name, pos, size in (('XY2', shard['XY2|ARQ|xy'][:, p], 2), ('FULL64-hold', held, 64), ('FULL64-interp', interp, 64)):
            attempted = [shard[f'{size}|ARQ|{k}'][:, p] for k in ('delivered', 'used', 'reason', 'tx_samples')]
            pack_condition(output, profile, name, pos, *attempted)
    for i, (name, _, _) in enumerate(GRID):
        link = at_condition(channel, i)
        for size in (2, 64):
            route = route_link(link, size)
            if size == 2:
                reports = [('XY2', np.where(route.delivered[:, None], compact, np.nan))]
            else:
                reports = [(f'FULL64-{tag}', recover_positions(model, preprocess, raw, history, route.delivered,
                                                                median, restart, interpolate=use))
                           for tag, use in [('hold', False), ('interp', True)]]
            for method, xy in reports:
                pack_condition(output, name, method, xy, route.delivered, route.used, route.reason, route.tx_samples)
            if name in CODE:
                code_bytes = 3 * (size + 12) - 12  # virtual application length for coded DATA-symbol accounting
                protection = route_attempts(link, code_bytes, triplicate_success(link.pair_log_success, size), retry=True)
                if size == 2:
                    xy = np.where(protection.delivered[:, None], compact, np.nan)
                else:
                    xy = recover_positions(model, preprocess, raw, history, protection.delivered, median, restart, interpolate=True)
                method = 'XY2-code' if size == 2 else 'FULL64-interp-code'
                pack_condition(output, name, method, xy, protection.delivered, protection.used, protection.reason, protection.tx_samples)
    return output


def estimates(shards):
    rng = np.random.default_rng(945213)
    block = [np.concatenate([np.arange(a, b, 100) for a, b in zip(s, np.r_[s[1:], len(r['truth'])], strict=True)])
             for r in shards for s in [np.flatnonzero(r['start'])]]
    draws = [rng.integers(len(b), size=(2000, len(b))) for b in block]
    profile_set = ('N0', 'N1', 'N2', 'N3')
    rows, effects = [], []
    for name in (*profile_set, *(k for k, _, _ in GRID), 'published-profiles'):
        profile_keys = profile_set if name == 'published-profiles' else (name,)
        standard = ('XY2', 'FULL64-hold', 'FULL64-interp')
        extra = ('XY2-code', 'FULL64-interp-code') if name in CODE else ()
        test_pairs = [('XY2', 'FULL64-interp'), ('FULL64-interp', 'FULL64-hold')]
        if extra:
            test_pairs.extend([('XY2-code', 'FULL64-interp-code'), ('XY2-code', 'XY2'), ('FULL64-interp-code', 'FULL64-interp')])
        for scope in ('restricted', 'all', 'outside'):
            selections = [r['in_fov'] if scope == 'restricted' else ~r['in_fov'] if scope == 'outside' else np.ones(len(r['truth']), bool) for r in shards]
            paired, ns = {}, []
            for q, indices in zip(selections, block, strict=True):
                ns.append(np.add.reduceat(q.astype(int), indices))
            for method in (*standard, *extra):
                event, distances, history_parts = [], [], []
                for r, keep, indices in zip(shards, selections, block, strict=True):
                    xy = np.stack([r[f'{p}|{method}|xy'] for p in profile_keys], axis=1)
                    valid = np.isfinite(xy).all(axis=-1)
                    te = np.linalg.norm(xy - r['truth'][:, None], axis=-1)
                    zone = valid & (axis_zone(xy) == axis_zone(r['truth'])[:, None])
                    cost = np.stack([r[f'{p}|{method}|samples'] for p in profile_keys], axis=1) / 20.
                    trials = np.stack((valid, zone, te <= .5, te <= 1, cost), axis=-1)
                    averages = trials.mean(axis=1)
                    averages[~keep] = 0
                    paired.setdefault(method, []).append(np.add.reduceat(averages, indices, axis=0))
                    event.append(trials[keep].reshape(-1, 5))
                    distances.extend(te[keep].ravel())
                    intact_xy = r['xy2_ideal'] if method.startswith('XY2') else r['full_ideal']
                    ideal_dist = np.linalg.norm(intact_xy - r['truth'], axis=-1)
                    history_parts.extend((((ideal_dist[:, None] <= .5) & valid).astype(float) - (te <= .5))[keep].ravel())
                avg = np.concatenate(event).mean(axis=0)
                err = np.nan_to_num(distances, nan=np.inf)
                rows.append(dict(condition=name, scope=scope, method=method, coverage=avg[0], zone_accuracy=avg[1], within_0p5m=avg[2], within_1m=avg[3],
                                 airtime_us=avg[4], median_m=np.quantile(err, .5, method='inverted_cdf'),
                                 p95_m=np.quantile(err, .95, method='inverted_cdf'), history_loss_0p5m=np.mean(history_parts),
                                 simulated_rows=len(err)))
            denominators = sum(n[d].sum(axis=1) for n, d in zip(ns, draws, strict=True))
            for left, right in test_pairs:
                diffs = [a - b for a, b in zip(paired[left], paired[right], strict=True)]
                point = sum(x.sum(axis=0) for x in diffs) / sum(n.sum() for n in ns)
                replicate = sum(x[d].sum(axis=1) for x, d in zip(diffs, draws, strict=True)) / denominators[:, None]
                for k, metric in enumerate(('coverage', 'zone_accuracy', 'within_0p5m', 'within_1m', 'airtime_delta_us')):
                    lo, hi = np.quantile(replicate[:, k], (.025, .975))
                    effects.append(dict(condition=name, scope=scope, method=left, comparator=right, metric=metric,
                                        estimate=point[k], ci_low=lo, ci_high=hi))
    return rows, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'benchmark', 'hybrid', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    baseline = load_json(args.hybrid / 'manifest.json')
    data = recordings(args.dataset)
    preprocess, models = load_models(args.benchmark, data)
    day = data['day1']
    fit = blocked_split(day)['train']
    median = np.rint(4 * np.median(day.frames[fit], axis=0)) / 4
    results = []
    with new_stage(args.output) as out:
        for i, name in enumerate(DAY2):
            with np.load(args.hybrid / f'{name}.npz', allow_pickle=False) as shard:
                link = paired_grid(len(data[name].xy), np.flatnonzero(shard['acquisition_break']), 207601 + i)
                result = capture(data[name], shard, link, models['LSTM'], preprocess, median)
            npz_file(out / f'{name}.npz', result)
            results.append({k: v for k, v in result.items() if not replays_only(k)})
            print(f'{name}: all bounded scenarios complete', flush=True)
        metric, contrast = estimates(results)
        csv_file(out / 'metrics.csv', metric)
        csv_file(out / 'contrasts.csv', contrast)
        json_file(out / 'manifest.json', {
            'parent': sha256(args.hybrid / 'manifest.json'), 'benchmark': sha256(args.benchmark / 'manifest.json'),
            'grid': GRID, 'coded_conditions': CODE, 'jitter_db': JITTER_DB,
            'seeds': dict(zip(DAY2, range(207601, 207605), strict=True)),
            'repetition': 'three consecutive copies of protected QPSK dibits; hard majority by dibit; CRC abstracts wrong output as erasure',
            'history_control': 'capture-index linear interpolation between decoded bracketing observations available by the current decision; no model refit',
            'bootstrap': '2,000 paired 100-capture block resamples within fixed participants',
            'source': tree_hash([Path(__file__), ROOT / 'jispin' / 'phy.py']),
            'outputs': {p.name: sha256(p) for p in out.iterdir()},
        })


def replays_only(key):
    return key in ('pair_log', 'uniform', 'synchronized', 'erased', 'snr', 'xy2_coded', 'full_coded')


if __name__ == '__main__':
    main()
