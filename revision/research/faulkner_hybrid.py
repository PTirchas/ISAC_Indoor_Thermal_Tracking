"""Send frozen causal localization estimates, lossless frames and matched codecs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from checks.io_utils import load_json
from jispin.io import ROOT, csv_file, json_file, new_stage, npz_file, sha256, tree_hash
from jispin.phy import PHY, route_link
from research.faulkner_benchmark import CNN, DAY2, CausalCNNLSTM, classical, predict_network
from research.faulkner_data import (CausalPreprocess, SENSOR_XY, axis_zone, blocked_split, local_coords,
                                    recordings, survey_to_world, temporal_indices, windows)
from research.faulkner_hybrid_transport import (HALF_RANGE_M, PROFILES, SIZES, TransformCodec, coordinate_bytes,
                                               coordinates, decode_full, first_attempt_schedule, flat_channel,
                                               full_payload, hold_observations, serialize)


BASE = {'LSTM': 'CNN-LSTM-causal', 'CNN': 'CNN-causal', 'WKNN': 'WKNN-causal'}
COORDINATE = {'XY1': (1, 'LSTM'), 'XY2': (2, 'LSTM'), 'XY3': (3, 'LSTM'),
              'XY2-CNN': (2, 'CNN'), 'XY2-WKNN': (2, 'WKNN')}
CONVENTIONAL = tuple((name, size) for name in ('PCA', 'DCT') for size in (1, 2, 3, 12))
ADAPTED = ('PCA12-WKNN', 'DCT12-WKNN')
FULL = ('FULL64', 'FULL72')
METHODS = ('ZONE1', *COORDINATE, *FULL, *(f'{name}{size}' for name, size in CONVENTIONAL), *ADAPTED)
POLICIES = ('first', 'ARQ')


def load_models(benchmark, data):
    manifest = load_json(benchmark / 'manifest.json')
    with np.load(benchmark / 'causal_transform.npz', allow_pickle=False) as fit:
        preprocess = CausalPreprocess(fit['offset'], float(fit['scale']))
    day = data['day1']
    train = blocked_split(day)['train']
    target = local_coords(day.xy)
    models = {}
    for tag, factory in (('LSTM', CausalCNNLSTM), ('CNN', CNN)):
        network = factory()
        network.load_state_dict(torch.load(benchmark / f'{BASE[tag]}.pt', weights_only=True))
        models[tag] = network.eval()
    features = preprocess.apply(day.frames)
    models['WKNN'] = classical('wknn').fit(features[train].reshape(-1, 64), target[train])
    return preprocess, models


def coefficients(payload):
    h = windows(len(payload), (-3, -2, -1, 0))
    return np.median(payload[h].astype(np.float32), axis=1)


def infer_lstm(network, features, history, received=None):
    indices = np.arange(len(history)) if received is None else np.flatnonzero(received)
    result = np.full((len(history), 2), np.nan)
    values = torch.from_numpy(features)
    with torch.inference_mode():
        conv = torch.cat([network.body(v[:, None]).flatten(1) for v in values.split(512)])
        for selected in np.array_split(indices, max(1, (len(indices) + 255) // 256)):
            if selected.size:
                initial, _ = network.first(conv[history[selected]])
                recurrent, _ = network.second(initial)
                result[selected] = survey_to_world(network.readout(recurrent[:, -1]).numpy())
    return result


def zones(xy):
    valid = np.isfinite(xy).all(axis=-1)
    return np.where(valid, axis_zone(xy), -1).astype(np.int8)


def matched_routes(channel):
    routes, raw = {}, {}
    for size in SIZES:
        for policy in POLICIES:
            outcome = route_link(channel, size, retry=policy == 'ARQ')
            value = (outcome.delivered, outcome.tx_samples)
            routes[size, policy] = value
            for name in ('delivered', 'reason', 'used', 'tx_samples', 'decoder_success_probability'):
                raw[f'{size}|{policy}|{name}'] = getattr(outcome, name)
    return routes, raw


def analyse_record(record, ordinal, benchmark, models, preprocess, calibrations, day, out):
    history = temporal_indices(record, 10)
    signal = preprocess.apply(record.frames)
    local = {'LSTM': infer_lstm(models['LSTM'], signal, history), 'CNN': predict_network(models['CNN'], signal, None),
             'WKNN': survey_to_world(models['WKNN'].predict(signal.reshape(-1, 64)))}
    with np.load(benchmark / f'{record.name}.npz', allow_pickle=False) as original:
        for method, position in local.items():
            np.testing.assert_allclose(position, original[BASE[method]], rtol=0, atol=2e-6)
            np.testing.assert_array_equal(zones(position), zones(original[BASE[method]]))
    count = len(record.xy)
    breaks = (np.diff(record.time) > .5) | (np.diff(record.index) != 1)
    radio = flat_channel(count, np.r_[0, np.flatnonzero(breaks) + 1], 12000 + ordinal)
    routes, route_arrays = matched_routes(radio)
    schedule = first_attempt_schedule(record.time)
    raw = {'truth': record.xy, 'inside': record.in_fov, 'index': record.index, 'captured_s': record.time,
           'first_attempt_s': schedule, 'acquisition_break': np.r_[True, breaks], 'history': history,
           'channel_erased': radio.erased, 'channel_sync': radio.synchronized, 'channel_uniform': radio.decoder_uniform,
           'channel_pair_log_success': radio.pair_log_success, 'channel_snr_db': radio.true_snr_db,
           **route_arrays, **{f'LOCAL-{key}|xy': value for key, value in local.items()}}
    payload = {'ZONE1': zones(local['LSTM'])[:, None].astype(np.uint8),
               **{name: coordinate_bytes(local[tag], size) for name, (size, tag) in COORDINATE.items()},
               **{name: full_payload(record.frames, name == 'FULL72') for name in FULL},
               **{f'{name}{size}': calibrations[name].encode(record.frames, size) for name, size in CONVENTIONAL}}
    for name in ADAPTED:
        payload[name] = payload[name.split('-')[0]]
    fill_frame = day['initial']
    raw_history = windows(count, (-3, -2, -1, 0))[history]
    for mode, name in enumerate(METHODS, 1):
        packed, wire = serialize(payload[name], schedule, node=ordinal, mode=mode)
        size = wire.shape[1]
        raw[f'{name}|frame'] = packed
        if name in FULL:
            observed, initial = decode_full(wire), fill_frame
        elif name in ADAPTED:
            observed = wire
            initial = calibrations[name[:3]].encode(fill_frame[None], 12)[0]
        elif name[:3] in calibrations:
            observed = calibrations[name[:3]].decode(wire)
            initial = calibrations[name[:3]].decode(calibrations[name[:3]].encode(fill_frame[None], size))[0]
        else:
            observed, initial = None, None
        if name == 'ZONE1':
            perfect = None
            perfect_zone = wire[:, 0].astype(np.int8)
        elif name in COORDINATE:
            perfect = coordinates(wire)
        elif name in ADAPTED:
            perfect = survey_to_world(day[name].predict(coefficients(observed)))
        elif name in FULL:
            np.testing.assert_array_equal(observed, record.frames)
            perfect = local['LSTM']
        else:
            perfect = infer_lstm(models['LSTM'], preprocess.apply(observed), history)
        if perfect is not None:
            raw[f'{name}|ideal_xy'] = perfect
            perfect_zone = zones(perfect)
        raw[f'{name}|ideal_zone'] = perfect_zone
        for policy in POLICIES:
            delivered, _ = routes[size, policy]
            if observed is None:
                predicted = None if perfect is None else np.where(delivered[..., None], perfect[:, None], np.nan)
                decisions = np.where(delivered, perfect_zone[:, None], -1)
            else:
                if name in ADAPTED:
                    predicted = np.full(delivered.shape + (2,), np.nan)
                    for p, received in enumerate(delivered.T):
                        filled = hold_observations(observed, received, initial)
                        predicted[received, p] = survey_to_world(day[name].predict(coefficients(filled)[received]))
                else:
                    predicted = np.stack([infer_lstm(models['LSTM'], preprocess.apply(hold_observations(observed, ok, initial)), history, ok)
                                          for ok in delivered.T], axis=1)
                decisions = zones(predicted)
                index = raw_history if name not in ADAPTED else windows(count, (-3, -2, -1, 0))
                raw[f'{name}|{policy}|complete_history'] = np.stack([ok[index].all(axis=tuple(range(1, index.ndim))) for ok in delivered.T], axis=1)
            raw[f'{name}|{policy}|zone'] = decisions
            if predicted is not None:
                raw[f'{name}|{policy}|xy'] = predicted
    raw['coordinate_clips'] = np.array([np.sum(np.any(np.abs(x - SENSOR_XY) >= HALF_RANGE_M, axis=1)) for x in local.values()])
    npz_file(out / f'{record.name}.npz', raw)
    print(record.name, count, 'observations routed', flush=True)
    return {'recording': record.name, 'rows': count, 'capture_seconds': float(record.time[-1] - record.time[0]),
            'observed_mean_hz': float((count - 1) / (record.time[-1] - record.time[0])),
            'positive_gap_median_s': float(np.median(np.diff(record.time)[np.diff(record.time) > 0])),
            'max_tie_scheduling_delay_s': float(np.max(schedule - record.time)), 'acquisition_gaps': int(breaks.sum()),
            'clipped_LSTM': int(raw['coordinate_clips'][0]), 'clipped_CNN': int(raw['coordinate_clips'][1]),
            'clipped_WKNN': int(raw['coordinate_clips'][2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'benchmark', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    baseline = load_json(args.benchmark / 'manifest.json')
    data = recordings(args.dataset)
    preprocess, models = load_models(args.benchmark, data)
    day1 = data['day1']
    train = blocked_split(day1)['train']
    fit_frames = day1.frames[train]
    calibrations = {name: TransformCodec.fit(name, fit_frames) for name in ('DCT', 'PCA')}
    training = {'initial': np.rint(4 * np.median(fit_frames, axis=0)) / 4}
    for name in ADAPTED:
        feat = coefficients(calibrations[name[:3]].encode(day1.frames, 12))
        # A tree queries each discrete coefficient vector with a fixed tie order.
        # Brute-force batching can change the final neighbor on exact distance ties.
        training[name] = classical('wknn').set_params(algorithm='kd_tree').fit(feat[train], local_coords(day1.xy[train]))
    with new_stage(args.output) as out:
        schedules = [analyse_record(data[name], ordinal, args.benchmark, models, preprocess, calibrations, training, out)
                     for ordinal, name in enumerate(DAY2, 1)]
        csv_file(out / 'schedule.csv', schedules)
        csv_file(out / 'payload_budget.csv', [vars(PHY.budget(size)) for size in SIZES])
        npz_file(out / 'source_codecs.npz', {f'{n}|{v}': getattr(c, v) for n, c in calibrations.items() for v in ('lo', 'hi', 'mean', 'axes')})
        source_files = [Path(__file__), *(Path(__file__).with_name(f'{n}.py') for n in ('faulkner_hybrid_transport', 'faulkner_data', 'faulkner_benchmark')),
                        ROOT / 'jispin' / 'phy.py', ROOT / 'configs' / 'study.json']
        json_file(out / 'manifest.json', {
            'inputs': baseline['input_hashes'], 'benchmark': sha256(args.benchmark / 'manifest.json'), 'methods': METHODS,
            'profiles': PROFILES, 'policies': POLICIES, 'seeds': dict(zip(DAY2, range(12001, 12005), strict=True)),
            'retry_law': {'slow_ar': .82, 'retry_rho': .65, 'erasure_persistence': .35, 'retry_delay_s': PHY.retry_delay_s},
            'reporting': 'one frame per capture in chronological CSV order, plus at most one retry; all profiles paired',
            'evidence': 'measured Faulkner coordinate and thermal traces, reused Day 2; transport is simulated, no CSI localization',
            'source': tree_hash(source_files), 'outputs': {path.name: sha256(path) for path in out.iterdir()},
        })


if __name__ == '__main__':
    main()
