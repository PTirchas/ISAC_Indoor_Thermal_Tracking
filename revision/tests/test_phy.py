import unittest
from dataclasses import replace

import numpy as np

from jispin.phy import ACTIVE, DATA, PHY, PILOTS, ChannelDraws, decoder_probability
from jispin.phy import pack_frame, paired_erasure, qpsk_pair_log_success, retry_residual
from jispin.phy import route_link, unpack_frame
from jispin.verify_phy import pass_waveform


class PhysicalLayerTests(unittest.TestCase):
    def test_budget_and_grid(self):
        self.assertEqual(PHY.spacing_hz, 312_500)
        self.assertEqual(len(ACTIVE), 52)
        self.assertEqual(len(DATA), 48)
        self.assertFalse(set(ACTIVE[DATA]) & set(PILOTS))
        sizes = [PHY.budget(n) for n in (1, 8, 72, 288)]
        self.assertEqual([x.symbols for x in sizes], [2, 2, 7, 25])
        self.assertEqual([x.padding_bits for x in sizes], [88, 32, 0, 0])
        self.assertEqual([x.samples for x in sizes], [512, 512, 912, 2352])
        self.assertAlmostEqual(sizes[0].airtime_ms, .0256)

    def test_serialization_and_crc(self):
        self.assertEqual(pack_frame(b"a", node=12, sequence=24, ticks=2, mode=3).hex(),
                         "000c0018000203000001613a3b")
        for count in (0, 1, 8, 72, 288):
            raw = bytes(np.arange(count, dtype=np.uint8))
            frame = pack_frame(raw)
            self.assertEqual(unpack_frame(frame), raw)
            self.assertEqual(len(frame) * 8, PHY.budget(count).protected_bits)
            with self.assertRaises(ValueError):
                unpack_frame(frame[:-1] + bytes([frame[-1] ^ 1]))

    def test_integer_decoder_and_waveform(self):
        one = np.ones(52)
        probability = qpsk_pair_log_success(one, one, np.array(.1))
        from scipy.special import ndtr
        self.assertAlmostEqual(decoder_probability(probability, 1), ndtr(np.sqrt(10))**104)
        self.assertGreater(decoder_probability(probability, 8), decoder_probability(probability, 72))
        self.assertLess(float(decoder_probability(qpsk_pair_log_success(one, -one, np.array(.1)), 1)), .0001)
        taps = np.array([.5, 0, .25j, 0, -.3])
        rng = np.random.default_rng(7639)
        grid = rng.normal(size=(3, 64)) + 1j
        np.testing.assert_allclose(pass_waveform(grid, taps, 0, rng),
                                   grid * np.fft.fft(taps, n=64), atol=1e-12)

    def test_route_uses_only_transmitted_attempts(self):
        sync = np.array([[True, True], [True, True], [False, True], [False, False],
                         [True, False], [True, True], [True, True]])
        erased = np.zeros_like(sync)
        erased[5] = True
        uniforms = np.array([[.1, .1], [.8, .1], [.1, .1], [.1, .1],
                             [.9, .9], [.1, .1], [.9, .9]])
        quality = np.tile([5., 35.], (len(sync), 1))
        channel = ChannelDraws(sync, erased, np.zeros(sync.shape + (2,)), quality,
                               quality, quality, np.full(sync.shape + (48,), -.004),
                               uniforms, np.ones_like(sync))
        outcome = route_link(channel, 8)
        np.testing.assert_array_equal(outcome.delivered, [1, 1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(outcome.selected_attempt, [0, 1, 1, -1, 0, -1, 1])
        np.testing.assert_array_equal(outcome.used[:, 1], [0, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(route_link(channel, 8, retry=False).selected_attempt,
                                      [0, 0, -1, -1, 0, -1, 0])
        suppressed = replace(channel, estimator_available=np.zeros_like(sync))
        np.testing.assert_array_equal(route_link(suppressed, 8).selected_attempt, -1)
        np.testing.assert_array_equal(route_link(suppressed, 8).delivered, outcome.delivered)

    def test_retry_law(self):
        rng = np.random.default_rng(5224)
        draws = rng.normal(size=(100_000, 2))
        for rho in (0, .5, .9, .99):
            residual = retry_residual(draws[:, 0], draws[:, 1], rho)
            self.assertAlmostEqual(np.corrcoef(residual.T)[0, 1], rho, delta=.015)
        burst = paired_erasure(rng.random((100_000, 3)), np.array(.1), .8)
        self.assertAlmostEqual(burst[:, 0].mean(), .1, delta=.004)
        self.assertAlmostEqual(burst[:, 1].mean(), .1, delta=.004)
        self.assertAlmostEqual(np.corrcoef(burst.T)[0, 1], .8, delta=.015)


if __name__ == "__main__":
    unittest.main()
