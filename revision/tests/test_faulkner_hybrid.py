import unittest

import numpy as np

from research.faulkner_causal_ablation import rank1_residual
from research.faulkner_data import SENSOR_XY, axis_zone
from research.faulkner_hybrid_transport import (coordinate_bytes, coordinates, decode_full, first_attempt_schedule,
                                               full_payload, hold_observations, serialize)


class FaulknerHybridTests(unittest.TestCase):
    def test_signed_coordinate_grid_and_serialized_width(self):
        xy = SENSOR_XY + np.array([[-2., 2.], [1., -2.], [-1.e-6, -1.e-6], [0., 0.], [2., 1.]])
        times = np.arange(len(xy)) / 10
        for size in (1, 2, 3):
            encoded = coordinate_bytes(xy, size)
            frame, payload = serialize(encoded, times, node=1, mode=size)
            self.assertEqual(frame.shape, (len(xy), 12 + size))
            decoded = coordinates(payload)
            np.testing.assert_array_equal(axis_zone(xy), axis_zone(decoded))
            self.assertLessEqual(np.abs(decoded - xy).max(), 3 / (2 ** (4 * size)))

    def test_lossless_raw_frame_and_receiver_causality(self):
        frames = np.ones((5, 8, 8)) * np.arange(20., 21.25, .25)[:, None, None]
        for masked in (False, True):
            np.testing.assert_array_equal(decode_full(full_payload(frames, masked)), frames)
        selection = np.array([False, True, False, False, True])
        held = hold_observations(frames, selection, np.zeros((8, 8)))
        np.testing.assert_array_equal(held[:, 0, 0], [0, 20.25, 20.25, 20.25, 21.])

    def test_adaptive_background_and_slot_schedule_do_not_use_future(self):
        rng = np.random.default_rng(42)
        frames = rng.normal(22, .4, size=(18, 8, 8))
        u = np.ones(64) / 8
        alternate = frames.copy()
        alternate[12:] *= 2
        for adaptive in (False, True):
            before = rank1_residual(frames, u, adaptive=adaptive)[:12]
            after = rank1_residual(alternate, u, adaptive=adaptive)[:12]
            np.testing.assert_allclose(before, after, atol=1e-14)
        np.testing.assert_allclose(first_attempt_schedule(np.array([0., .1, .1, .101, .2])), [0., .1, .102, .104, .2])
