"""Unit and theoretical-property tests for VoI-OSR, HOC-Net, OG-KF, and FEC."""

import unittest

import numpy as np
import torch

from jispin.phy import PHY, ChannelDraws, pack_frame, unpack_frame
from research.faulkner_data import SENSOR_XY
from research.voi_baselines import (conv_fec_budget, conv_fec_route, full64_causal_interp_raw, run_cov_voi,
                                    viterbi_decode_soft, viterbi_empirical_success_prob, viterbi_encode, viterbi_raw_grid)
from research.voi_hoc import Calibration, CausalAdaptivePreprocess, HOCNet
from research.voi_study import paired_physical_block_contrast
from research.voi_tracker import (lyapunov_matrix, og_kf_update, pack_svu6, pack_uxy4, precompute_singer_sequence,
                                  prepare_voi_bundle, singer_matrices, simulate_voi_osr, stationary_covariance,
                                  unpack_svu6, unpack_uxy4, voi_weight_matrix, workspace_reversion_rate)


class TestVoIOSR(unittest.TestCase):
    def test_causal_adaptive_preprocess_strict_causality(self):
        rng = np.random.default_rng(1)
        frames = 24.0 + rng.normal(0.0, 0.5, size=(60, 8, 8))
        prep = CausalAdaptivePreprocess.fit(frames[:30])
        out_orig = prep.apply(frames)
        perturbed = frames.copy()
        perturbed[35:] += 20.0
        out_pert = prep.apply(perturbed)
        np.testing.assert_array_equal(out_orig[:35], out_pert[:35])

    def test_og_kf_update_psd_and_symmetry(self):
        s_pred = np.array([0.2, 2.7, 0.4, -0.3])
        P_pred = np.diag([0.5, 0.4, 0.2, 0.2])
        mu = np.array([2.5, 0.5])  # huge innovation
        cov = np.array([[0.12, 0.04], [0.04, 0.18]])
        s0, P0 = og_kf_update(s_pred, P_pred, mu, cov, 0.0)
        np.testing.assert_array_equal(s0, s_pred)
        np.testing.assert_array_equal(P0, P_pred)
        for gam in (0.1, 0.5, 0.95, 1.0):
            s_post, P_post = og_kf_update(s_pred, P_pred, mu, cov, gam)
            np.testing.assert_allclose(P_post, P_post.T, atol=1e-12)
            eigvals = np.linalg.eigvalsh(P_post)
            self.assertTrue(np.all(eigvals > 0.0), f"Non-PSD eigenvalues at gamma={gam}: {eigvals}")

    def test_wire_roundtrips_and_phy_budget(self):
        b4 = PHY.budget(4)
        b6 = PHY.budget(6)
        self.assertEqual((b4.symbols, b4.protected_bits), (2, 128))
        self.assertEqual((b6.symbols, b6.protected_bits), (2, 144))
        self.assertAlmostEqual(b4.airtime_ms * 1000.0, 25.6)
        self.assertAlmostEqual(b6.airtime_ms * 1000.0, 25.6)

        mu = np.array([[0.3, 2.8], [-1.1, 1.4]])
        cov = np.array([[[0.25, 0.08], [0.08, 0.12]], [[0.60, -0.15], [-0.15, 0.40]]])
        gamma = np.array([0.92, 0.14])
        p4 = pack_uxy4(mu, cov, gamma)
        self.assertEqual(p4.shape, (2, 4))
        for row in p4:
            self.assertEqual(unpack_frame(pack_frame(row.tobytes())), row.tobytes())
        mu_d, cov_d, gam_d = unpack_uxy4(p4)
        self.assertLess(np.max(np.abs(mu_d - mu)), 0.025)
        self.assertTrue(np.all(np.linalg.eigvalsh(cov_d) > 0.0))
        self.assertLess(np.max(np.abs(gam_d - gamma)), 0.005)

        states = np.array([[0.3, 2.8, 0.65, -0.42], [-1.1, 1.4, -0.20, 0.85]])
        P_all = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
        P_all[:, :2, :2] = cov
        p6 = pack_svu6(states, P_all, gamma)
        self.assertEqual(p6.shape, (2, 6))
        for row in p6:
            self.assertEqual(unpack_frame(pack_frame(row.tobytes())), row.tobytes())
        pos_d, vel_d, cov_d6, gam_d6 = unpack_svu6(p6)
        self.assertLess(np.max(np.abs(vel_d - states[:, 2:4])), 0.025)
        self.assertTrue(np.all(np.linalg.eigvalsh(cov_d6) > 0.0))

    def test_proposition_1_unobservability_silence(self):
        n = 120
        time = 0.1 * np.arange(n)
        starts = np.array([0])
        beta_v, sigma_a = 0.289695, 0.235229
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        F_mat, _ = singer_matrices(0.1, beta_v, sigma_a, beta_r=beta_r)
        # Verify Euclidean norm > 1 while spectral radius < 1 and Lyapunov P_L norm < 1
        self.assertGreater(float(np.linalg.svd(F_mat, compute_uv=False)[0]), 1.02)
        self.assertLess(float(np.max(np.abs(np.linalg.eigvals(F_mat)))), 0.995)
        P_L = lyapunov_matrix(beta_v, beta_r)
        e_pl, U_pl = np.linalg.eigh(P_L)
        PL_h = U_pl @ np.diag(np.sqrt(e_pl)) @ U_pl.T
        PL_ih = U_pl @ np.diag(1.0 / np.sqrt(e_pl)) @ U_pl.T
        self.assertLess(float(np.linalg.svd(PL_h @ F_mat @ PL_ih, compute_uv=False)[0]), 1.0)
        # Continuous-time Lyapunov equation A1^T P_L1 + P_L1 A1 = -I2
        A1 = np.array([[-beta_r, 1.0], [0.0, -beta_v]])
        P_L1 = P_L[np.ix_([0, 2], [0, 2])]
        np.testing.assert_allclose(A1.T @ P_L1 + P_L1 @ A1, -np.eye(2), atol=1e-12)

        mu = np.tile(SENSOR_XY, (n, 1))
        mu[:15] = SENSOR_XY + np.column_stack((0.05 * np.arange(15), -0.03 * np.arange(15)))
        cov = np.broadcast_to(0.08 * np.eye(2), (n, 2, 2)).copy()
        gamma = np.zeros(n)
        gamma[:15] = 1.0  # observable up to k=14, then target leaves FOV (gamma=0 for k>=15)

        M_K = voi_weight_matrix(beta_v, dt0=0.1, horizon=5, alpha=0.9, beta_r=beta_r)
        eps_q = 0.05
        # Corrected 4-D P_L Lyapunov silence bound: 4 * lambda_max(PL^{-1/2} M_K PL^{-1/2}) * lambda_max(P_L) * eps_q^2
        ratio = float(np.max(np.linalg.eigvalsh(PL_ih @ M_K @ PL_ih)))
        voi_bound = ratio * float(np.max(e_pl)) * (4.0 * (eps_q ** 2))
        lam = (voi_bound / 25.6) * 1.1

        deliv = np.ones(n, dtype=bool)
        cost = np.full(n, 25.6)
        res_unw = simulate_voi_osr(
            mu, cov, gamma, time, starts, beta_v, sigma_a,
            {4: (deliv, cost), 6: (deliv, cost)}, {4: (1.0, 25.6), 6: (1.0, 25.6)},
            beta_r=beta_r, voi_gamma_power=0.0, formats=(4, 6), lam=lam, horizon=5, alpha=0.9, p_ack=1.0,
        )
        self.assertEqual(int(res_unw.transmitted[20:].sum()), 0)

        # Unconditional silence under pw > 0 for any lam > 0 whenever gamma_k == 0
        res_pw1 = simulate_voi_osr(
            mu, cov, gamma, time, starts, beta_v, sigma_a,
            {4: (deliv, cost), 6: (deliv, cost)}, {4: (1.0, 25.6), 6: (1.0, 25.6)},
            beta_r=beta_r, voi_gamma_power=1.0, formats=(4, 6), lam=1e-6, horizon=5, alpha=0.9, p_ack=1.0,
        )
        self.assertEqual(int(res_pw1.transmitted[15:].sum()), 0)

    def test_proposition_2_format_threshold_exact(self):
        rng = np.random.default_rng(314)
        for _ in range(1000):
            w_k = float(rng.uniform(0.05, 1.0))
            p4 = float(rng.uniform(0.3, 1.0))
            p6 = float(rng.uniform(0.2, 1.0))
            a4 = float(rng.uniform(25.0, 45.0))
            a6 = float(a4 + rng.uniform(0.0, 6.0))
            mse4 = float(rng.uniform(0.1, 2.0))
            mse6 = float(mse4 + rng.uniform(0.01, 1.5))
            lam = float(rng.uniform(0.0, 0.05))
            u4 = w_k * p4 * mse4 - lam * a4
            u6 = w_k * p6 * mse6 - lam * a6
            rhs = (mse4 / mse6) + (lam * (a6 - a4)) / (w_k * p4 * mse6)
            self.assertEqual(u6 > u4, (p6 / p4) > rhs)

    def test_proposition_3_outage_exponential_convergence(self):
        bv, sa = 0.29, 0.235
        br = workspace_reversion_rate(bv, sa)
        P_inf = stationary_covariance(bv, sa, br)
        P_L = lyapunov_matrix(bv, br)
        e_pl, U_pl = np.linalg.eigh(P_L)
        PL_h = U_pl @ np.diag(np.sqrt(e_pl)) @ U_pl.T
        F_mat, Q_mat = singer_matrices(0.1, bv, sa, beta_r=br)
        # Arbitrary large SPD initial covariance converges exponentially to P_inf
        P = np.diag([5.0, 0.2, 2.0, 0.05])
        prev_fro = float(np.linalg.norm(P - P_inf, ord="fro"))
        prev_lyap = float(np.linalg.norm(PL_h @ (P - P_inf) @ PL_h, ord="fro"))
        for _ in range(400):
            P = F_mat @ P @ F_mat.T + Q_mat
            curr_lyap = float(np.linalg.norm(PL_h @ (P - P_inf) @ PL_h, ord="fro"))
            self.assertLessEqual(curr_lyap, prev_lyap + 1e-12)
            prev_lyap = curr_lyap
        err_end = float(np.linalg.norm(P - P_inf, ord="fro"))
        self.assertLess(err_end, 0.05 * prev_fro)
        self.assertTrue(np.all(np.linalg.eigvalsh(P_L) > 0.0))

    def test_proposition_3_bounded_under_lossy_ack_and_total_drop(self):
        n = 80
        time = 0.1 * np.arange(n)
        starts = np.array([0])
        mu = SENSOR_XY + np.column_stack((0.5 * np.sin(0.2 * np.arange(n)), 0.5 * np.cos(0.2 * np.arange(n))))
        cov = np.broadcast_to(0.10 * np.eye(2), (n, 2, 2)).copy()
        gamma = np.ones(n)

        # Case 1: 100% packet drops
        drop = np.zeros(n, dtype=bool)
        cost = np.full(n, 51.2)
        res_drop = simulate_voi_osr(
            mu, cov, gamma, time, starts, 0.4, 0.35,
            {6: (drop, cost)}, {6: (0.01, 51.2)},
            formats=(6,), lam=0.0, p_ack=0.5,
        )
        self.assertTrue(np.all(np.isfinite(res_drop.rx_states)))
        self.assertTrue(np.all(np.abs(res_drop.rx_states[:, :2] - SENSOR_XY) <= 3.0))

        # Case 2: 50% ACK loss with imperfect channel
        rng = np.random.default_rng(7)
        half = rng.random(n) < 0.7
        res_ack = simulate_voi_osr(
            mu, cov, gamma, time, starts, 0.4, 0.35,
            {4: (half, np.full(n, 25.6)), 6: (half, np.full(n, 25.6))},
            {4: (0.7, 25.6), 6: (0.7, 25.6)},
            formats=(4, 6), lam=0.001, p_ack=0.5,
        )
        self.assertTrue(np.all(np.isfinite(res_ack.rx_states)))
        self.assertTrue(np.all(np.linalg.eigvalsh(res_ack.rx_covs) > 0.0))

    def test_conv_fec_and_full64_causality(self):
        sym2, samp2, us2 = conv_fec_budget(2, tail_bits=6)
        sym4, samp4, us4 = conv_fec_budget(4, tail_bits=6)
        sym6, samp6, us6 = conv_fec_budget(6, tail_bits=6)
        sym64, samp64, us64 = conv_fec_budget(64, tail_bits=6)
        self.assertEqual((sym2, samp2, us2), (3, 592, 29.6))
        self.assertEqual((sym4, samp4, us4), (3, 592, 29.6))
        self.assertEqual((sym6, samp6, us6), (4, 672, 33.6))
        self.assertEqual((sym64, samp64, us64), (13, 1392, 69.6))
        self.assertEqual(conv_fec_budget(6, tail_bits=0)[:2], (3, 592))
        self.assertGreater(us64, 2.0 * us6)

        # Bit-level K=7 encode -> AWGN -> soft-Viterbi decode -> CRC-16 verify
        raw_frame = pack_frame(b"\x12\x34\x56\x78\x9a\xbc", node=1, sequence=7, ticks=42, mode=6)
        bits = np.unpackbits(np.frombuffer(raw_frame, dtype=np.uint8))
        enc = viterbi_encode(bits, tail_bits=6)
        rng_v = np.random.default_rng(77)
        sigma_6db = 1.0 / np.sqrt(10.0 ** (6.0 / 10.0))
        dec = viterbi_decode_soft(enc + sigma_6db * rng_v.standard_normal(enc.shape), len(bits), tail_bits=6)
        self.assertEqual(unpack_frame(np.packbits(dec).tobytes()), b"\x12\x34\x56\x78\x9a\xbc")

        # Monotonicity in SNR and payload length using real Viterbi routing
        snr = np.array([2.0, 4.0, 8.0, 12.0])
        shape = (4, 1, 2)
        ch = ChannelDraws(
            synchronized=np.ones(shape, dtype=bool),
            erased=np.zeros(shape, dtype=bool),
            csi_features=None,
            quality_db=np.broadcast_to(snr[:, None, None], shape),
            true_snr_db=np.broadcast_to(snr[:, None, None], shape),
            residual_db=np.zeros(shape),
            pair_log_success=np.zeros((4, 1, 2, 48)),
            decoder_uniform=np.full(shape, 0.5),
            estimator_available=np.ones(shape, dtype=bool),
        )
        _, _, p_short = conv_fec_route(ch, 4)
        _, _, p_long = conv_fec_route(ch, 64)
        self.assertTrue(np.all(np.diff(p_short[:, 0, 0]) >= -1e-12))
        self.assertTrue(np.all(p_short >= p_long - 1e-12))

    def test_physical_block_bootstrap_no_replica_inflation(self):
        truth = np.zeros((250, 2))
        fov = np.ones(250, dtype=bool)
        starts = np.array([0])
        ra = np.full((250, 2), 0.1)
        rb = np.full((250, 2), 0.3)
        aa = np.full(250, 5.0)
        ab = np.full(250, 25.0)
        c1 = paired_physical_block_contrast({"r": [(ra, aa)]}, {"r": [(rb, ab)]}, ("r",),
                                            {"r": truth}, {"r": fov}, {"r": starts}, n_boot=100)
        c4 = paired_physical_block_contrast({"r": [(ra, aa)] * 4}, {"r": [(rb, ab)] * 4}, ("r",),
                                            {"r": truth}, {"r": fov}, {"r": starts}, n_boot=100)
        self.assertEqual(c1["n_physical_blocks"], 3)
        self.assertEqual(c4["n_physical_blocks"], 3)

        # Strict causality of full64_causal_interp_raw
        torch.manual_seed(0)
        model = HOCNet().eval()
        prep = CausalAdaptivePreprocess(1.0)
        cal = Calibration(1.0, 1.0)
        rng = np.random.default_rng(9)
        frames = 25.0 + rng.normal(0.0, 0.4, size=(30, 8, 8))
        delivered = np.ones(30, dtype=bool)
        delivered[12:15] = False
        delivered[20] = False
        history = np.clip(np.arange(30)[:, None] + np.arange(-9, 1), 0, 29)
        mu1, cov1, gam1 = full64_causal_interp_raw(frames, delivered, frames[0], np.array([0]), history, model, prep, cal)
        frames_fut = frames.copy()
        frames_fut[19:] += 40.0
        mu2, cov2, gam2 = full64_causal_interp_raw(frames_fut, delivered, frames[0], np.array([0]), history, model, prep, cal)
        np.testing.assert_allclose(mu1[:19], mu2[:19], atol=1e-12)
        np.testing.assert_allclose(cov1[:19], cov2[:19], atol=1e-12)
        np.testing.assert_allclose(gam1[:19], gam2[:19], atol=1e-12)

    def test_workspace_ou_lyapunov_and_singer_limit(self):
        beta_v, sigma_a = 0.29, 0.235
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        self.assertGreater(beta_r, 0.05)
        P_inf = stationary_covariance(beta_v, sigma_a, beta_r)
        F_s, Q_s = singer_matrices(0.1, beta_v, sigma_a, beta_r=beta_r)
        # Exact discrete-time Lyapunov invariance: F P_inf F^T + Q = P_inf
        np.testing.assert_allclose(F_s @ P_inf @ F_s.T + Q_s, P_inf, atol=1e-12)
        self.assertLess(float(np.max(np.abs(np.linalg.eigvals(F_s)))), 1.0)
        self.assertTrue(np.all(np.linalg.eigvalsh(Q_s) >= -1e-12))

        # Vectorized precompute_singer_sequence matches scalar singer_matrices
        time = np.array([0.0, 0.1, 0.25, 0.50])
        F_v, Q_v = precompute_singer_sequence(time, beta_v, sigma_a, beta_r=beta_r)
        F_2, Q_2 = singer_matrices(0.15, beta_v, sigma_a, beta_r=beta_r)
        np.testing.assert_allclose(F_v[2], F_2, atol=1e-12)
        np.testing.assert_allclose(Q_v[2], Q_2, atol=1e-12)

        # beta_r -> 0 converges continuously to pure Singer
        F_lim, Q_lim = singer_matrices(0.1, beta_v, sigma_a, beta_r=1e-6)
        F_pure, Q_pure = singer_matrices(0.1, beta_v, sigma_a, beta_r=0.0)
        np.testing.assert_allclose(F_lim, F_pure, atol=1e-5)
        np.testing.assert_allclose(Q_lim, Q_pure, atol=1e-5)

    def test_bayes_gate_strict_silence_on_subthreshold_noise(self):
        n = 100
        time = 0.1 * np.arange(n)
        starts = np.array([0])
        beta_v, sigma_a = 0.29, 0.235
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        rng = np.random.default_rng(42)
        mu = SENSOR_XY + rng.normal(0.0, 0.8, size=(n, 2))
        cov = np.broadcast_to(0.25 * np.eye(2), (n, 2, 2)).copy()
        gamma = np.full(n, 0.15)  # strictly below gamma_min=0.5 Bayes MAP boundary
        deliv = np.ones(n, dtype=bool)
        cost = np.full(n, 25.6)
        res = simulate_voi_osr(
            mu, cov, gamma, time, starts, beta_v, sigma_a,
            {4: (deliv, cost), 6: (deliv, cost)}, {4: (1.0, 25.6), 6: (1.0, 25.6)},
            beta_r=beta_r, gamma_min=0.5, formats=(4, 6), lam=0.0,
        )
        self.assertEqual(int(res.transmitted.sum()), 0)
        np.testing.assert_allclose(res.rx_states[:, :2], np.broadcast_to(SENSOR_XY, (n, 2)), atol=1e-12)

    def test_obs_weighted_voi_silence_on_low_gamma(self):
        n = 120
        time = 0.1 * np.arange(n)
        starts = np.array([0])
        beta_v, sigma_a = 0.29, 0.235
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        rng = np.random.default_rng(11)
        mu = SENSOR_XY + rng.normal(0.0, 0.3, size=(n, 2))
        cov = np.broadcast_to(0.25 * np.eye(2), (n, 2, 2)).copy()
        gamma = np.full(n, 0.08)
        deliv = np.ones(n, dtype=bool)
        cost = np.full(n, 25.6)
        res = simulate_voi_osr(
            mu, cov, gamma, time, starts, beta_v, sigma_a,
            {4: (deliv, cost), 6: (deliv, cost)}, {4: (1.0, 25.6), 6: (1.0, 25.6)},
            beta_r=beta_r, gamma_min=0.0, voi_gamma_power=2.0, formats=(4, 6), lam=0.002,
        )
        self.assertLess(float(res.transmitted.mean()), 0.02)
        self.assertEqual(int(res.transmitted[10:].sum()), 0)

    def test_k_step_mse_cancellation_and_gamma_scaling(self):
        # 1) Monte Carlo check that future process noise & conditional estimation cov cancel in K-step MSE difference
        beta_v, sigma_a = 0.289695, 0.235229
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        M_K = voi_weight_matrix(beta_v, dt0=0.1, horizon=5, alpha=0.9, beta_r=beta_r)
        F_step, Q_step = singer_matrices(0.1, beta_v, sigma_a, beta_r=beta_r)
        s_loc = np.array([0.8, 2.9, 0.35, -0.2])
        s_mir_minus = np.array([0.1, 2.3, -0.05, 0.1])
        s_mir_plus = np.array([0.72, 2.84, 0.28, -0.15])
        P_loc = np.array([
            [0.14, 0.02, 0.03, 0.00],
            [0.02, 0.16, 0.00, 0.02],
            [0.03, 0.00, 0.09, 0.00],
            [0.00, 0.02, 0.00, 0.08],
        ])
        exact_diff = float((s_loc - s_mir_minus) @ M_K @ (s_loc - s_mir_minus)
                           - (s_loc - s_mir_plus) @ M_K @ (s_loc - s_mir_plus))

        rng = np.random.default_rng(314)
        n_mc = 12000
        s_draw = rng.multivariate_normal(s_loc, P_loc, size=n_mc)
        # Future state evolution s_{k+tau} with shared process noise over tau=0..4
        s_fut = s_draw.copy()
        acc = np.zeros(n_mc)
        mir_m, mir_p = s_mir_minus.copy(), s_mir_plus.copy()
        for tau in range(5):
            w_tau = 0.9 ** tau
            err_m = s_fut[:, :2] - mir_m[:2]
            err_p = s_fut[:, :2] - mir_p[:2]
            acc += w_tau * (np.sum(err_m ** 2, axis=1) - np.sum(err_p ** 2, axis=1))
            s_fut = s_fut @ F_step.T + rng.multivariate_normal(np.zeros(4), Q_step, size=n_mc)
            mir_m = F_step @ mir_m
            mir_p = F_step @ mir_p
        mc_diff = float(np.mean(acc))
        self.assertLess(abs(mc_diff - exact_diff), 0.025)

        # 2) Synchronized single-step gamma^{p_w + 2} scaling law on utility
        s_pred = np.array([0.0, 2.5, 0.1, -0.1])
        P_pred = 0.4 * np.eye(4)
        mu_k = np.array([0.6, 3.0])
        cov_k = 0.12 * np.eye(2)
        u_vals = {}
        for pw in (0.0, 0.5, 1.0, 2.0):
            vals = []
            for gam in (0.2, 0.4):
                s_loc_g, _ = og_kf_update(s_pred, P_pred, mu_k, cov_k, gam)
                delta_m = s_loc_g - s_pred
                gain_pw = (gam ** pw) * float(delta_m @ M_K @ delta_m)
                vals.append(gain_pw)
            ratio = vals[0] / vals[1]
            self.assertAlmostEqual(ratio, (0.2 / 0.4) ** (pw + 2.0), places=10)
            u_vals[pw] = ratio

    def test_cov_voi_causality_and_budget_monotonicity(self):
        n = 80
        time = 0.1 * np.arange(n)
        starts = np.array([0])
        beta_v, sigma_a = 0.29, 0.235
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        rng = np.random.default_rng(19)
        mu = SENSOR_XY + rng.normal(0.0, 0.4, size=(n, 2))
        cov = np.broadcast_to(0.18 * np.eye(2), (n, 2, 2)).copy()
        gamma = np.clip(0.5 + 0.4 * np.sin(0.2 * np.arange(n)), 0.05, 0.99)
        bundle = prepare_voi_bundle(mu, cov, gamma, time, starts, beta_v, sigma_a, beta_r=beta_r, formats=(4, 6))
        deliv = np.ones(n, dtype=bool)
        cost = np.full(n, 25.6)

        for mode, lam_lo, lam_hi in (("trace", 0.005, 0.05), ("logdet", 0.02, 0.10), ("mse_trace", 0.01, 0.08)):
            rx_lo, tx_lo, air_lo = run_cov_voi(bundle, starts, beta_v, sigma_a, beta_r, (deliv, cost), (1.0, 25.6), lam_lo, mode=mode)
            rx_hi, tx_hi, air_hi = run_cov_voi(bundle, starts, beta_v, sigma_a, beta_r, (deliv, cost), (1.0, 25.6), lam_hi, mode=mode)
            self.assertGreaterEqual(int(tx_lo.sum()), int(tx_hi.sum()))
            self.assertTrue(np.all(np.isfinite(rx_lo)) and np.all(np.isfinite(air_lo)))
            self.assertGreaterEqual(float(air_lo.mean()), float(air_hi.mean()))

            # Strict causality: perturbing future mu[50:] leaves steps <50 unchanged
            mu_pert = mu.copy()
            mu_pert[50:] += 1.5
            bundle_pert = prepare_voi_bundle(mu_pert, cov, gamma, time, starts, beta_v, sigma_a, beta_r=beta_r, formats=(4, 6))
            rx_p, tx_p, _ = run_cov_voi(bundle_pert, starts, beta_v, sigma_a, beta_r, (deliv, cost), (1.0, 25.6), lam_lo, mode=mode)
            np.testing.assert_array_equal(tx_lo[:50], tx_p[:50])
            np.testing.assert_allclose(rx_lo[:50], rx_p[:50], atol=1e-12)

    def test_prop3_similarity_contraction_and_loewner_bound(self):
        beta_v, sigma_a = 0.289695, 0.235229
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        P_inf = stationary_covariance(beta_v, sigma_a, beta_r)
        P_L = lyapunov_matrix(beta_v, beta_r)
        vals, vecs = np.linalg.eigh(P_L)
        P_L_sqrt = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
        P_L_inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        c_rate = 1.0 / (2.0 * float(np.max(vals)))

        F_s, Q_s = singer_matrices(0.1, beta_v, sigma_a, beta_r=beta_r)
        F_tilde = P_L_sqrt @ F_s @ P_L_inv_sqrt
        self.assertLessEqual(float(np.linalg.norm(F_tilde, ord=2)), float(np.exp(-c_rate * 0.1)) + 1e-12)

        # Outage similarity-norm contraction
        P_k = 0.2 * np.eye(4)
        for _ in range(15):
            prev_sim = float(np.linalg.norm(P_L_sqrt @ (P_k - P_inf) @ P_L_sqrt, ord=2))
            P_next = F_s @ P_k @ F_s.T + Q_s
            next_sim = float(np.linalg.norm(P_L_sqrt @ (P_next - P_inf) @ P_L_sqrt, ord=2))
            self.assertLessEqual(next_sim, float(np.exp(-2.0 * c_rate * 0.1)) * prev_sim + 1e-12)
            P_k = P_next

        # UXY4 Loewner non-expansion when (1 - gamma) * ||nu||_{S^{-1}}^2 <= 1
        P_pred = np.diag([0.5, 0.5, 0.15, 0.15])
        cov_k = np.array([[0.15, 0.02], [0.02, 0.18]])
        s_pred = np.array([0.1, 2.6, 0.2, -0.1])
        gam = 0.75
        S = P_pred[:2, :2] + cov_k
        # Pick nu such that (1 - gam) * nu^T S^{-1} nu = 0.9 <= 1
        nu = 0.6 * np.linalg.cholesky(S) @ np.array([1.0, 0.5])
        ratio = (1.0 - gam) * float(nu @ np.linalg.solve(S, nu))
        self.assertLessEqual(ratio, 1.0)
        _, P_post = og_kf_update(s_pred, P_pred, s_pred[:2] + nu, cov_k, gam)
        diff_eigs = np.linalg.eigvalsh(0.5 * ((P_pred - P_post) + (P_pred - P_post).T))
        self.assertTrue(np.all(diff_eigs >= -1e-12), f"Expected Loewner non-expansion, got {diff_eigs}")

    def test_prop3_exact_expanded_covariance_difference(self):
        P_pred = np.diag([0.5, 0.5, 0.15, 0.15])
        cov_k = np.array([[0.15, 0.02], [0.02, 0.18]])
        s_pred = np.array([0.1, 2.6, 0.2, -0.1])
        gam = 0.70
        S = P_pred[:2, :2] + cov_k
        K = P_pred[:, :2] @ np.linalg.inv(S)

        # Case (a): non-expansion when psi = (1 - gam) * ||nu||_{S^{-1}}^2 <= 1
        nu_small = 0.8 * np.linalg.cholesky(S) @ np.array([1.0, 0.2]) / np.sqrt(1.0 - gam)
        psi_small = (1.0 - gam) * float(nu_small @ np.linalg.solve(S, nu_small))
        self.assertLessEqual(psi_small, 1.0)
        _, P_post_small = og_kf_update(s_pred, P_pred, s_pred[:2] + nu_small, cov_k, gam)
        K_nu_small = K @ nu_small
        exact_diff_small = -gam * (K @ S @ K.T) + gam * (1.0 - gam) * np.outer(K_nu_small, K_nu_small)
        np.testing.assert_allclose(P_post_small - P_pred, exact_diff_small, atol=1e-12)
        self.assertLessEqual(float(np.max(np.linalg.eigvalsh(P_post_small - P_pred))), 1e-12)

        # Case (b): strict covariance expansion when psi > 1
        nu_large = 1.6 * np.linalg.cholesky(S) @ np.array([1.0, 0.0]) / np.sqrt(1.0 - gam)
        psi_large = (1.0 - gam) * float(nu_large @ np.linalg.solve(S, nu_large))
        self.assertGreater(psi_large, 1.0)
        _, P_post_large = og_kf_update(s_pred, P_pred, s_pred[:2] + nu_large, cov_k, gam)
        K_nu_large = K @ nu_large
        exact_diff_large = -gam * (K @ S @ K.T) + gam * (1.0 - gam) * np.outer(K_nu_large, K_nu_large)
        np.testing.assert_allclose(P_post_large - P_pred, exact_diff_large, atol=1e-12)
        self.assertGreater(float(np.max(np.linalg.eigvalsh(P_post_large - P_pred))), 0.0)

    def test_ideal_gross_benefit_scaling_vs_quantized_net_utility(self):
        beta_v, sigma_a = 0.289695, 0.235229
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        M_K = voi_weight_matrix(beta_v, dt0=0.1, horizon=5, alpha=0.9, beta_r=beta_r)
        s_pred = np.array([0.0, 2.5, 0.1, -0.1])
        P_pred = 0.4 * np.eye(4)
        mu_k = np.array([0.4, 2.8])
        cov_k = 0.12 * np.eye(2)
        S = P_pred[:2, :2] + cov_k
        K = P_pred[:, :2] @ np.linalg.inv(S)
        nu = mu_k - s_pred[:2]
        K_nu_norm_sq = float((K @ nu) @ M_K @ (K @ nu))
        p_del6, a_bar6, lam = 0.96, 25.6, 0.005

        for pw in (0.0, 0.5, 1.0, 2.0):
            gam = 0.65
            s_loc, _ = og_kf_update(s_pred, P_pred, mu_k, cov_k, gam)
            delta_minus = s_loc - s_pred
            # Idealized gross benefit (synchronized prior, non-clipped interior, Delta^+=0)
            g_ideal = p_del6 * (gam ** pw) * float(delta_minus @ M_K @ delta_minus)
            self.assertAlmostEqual(g_ideal, p_del6 * (gam ** (pw + 2.0)) * K_nu_norm_sq, places=12)
            # Net quantized utility subtracts post-quantization residual & airtime penalty
            s_mir_quant = s_loc + np.array([0.011, -0.009, 0.02, -0.02])
            delta_plus = s_loc - s_mir_quant
            g_quant = p_del6 * (gam ** pw) * (float(delta_minus @ M_K @ delta_minus) - float(delta_plus @ M_K @ delta_plus))
            u_quant = g_quant - lam * a_bar6
            self.assertLess(u_quant, g_ideal)

    def test_gauss_kl_baseline_nonnegativity_and_causality(self):
        n = 60
        time = 0.1 * np.arange(n)
        starts = np.array([0])
        beta_v, sigma_a = 0.29, 0.235
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        rng = np.random.default_rng(271)
        mu = SENSOR_XY + rng.normal(0.0, 0.45, size=(n, 2))
        cov = np.broadcast_to(0.16 * np.eye(2), (n, 2, 2)).copy()
        gamma = np.clip(0.5 + 0.4 * np.sin(0.25 * np.arange(n)), 0.05, 0.99)
        bundle = prepare_voi_bundle(mu, cov, gamma, time, starts, beta_v, sigma_a, beta_r=beta_r, formats=(4, 6))
        deliv = np.ones(n, dtype=bool)
        cost = np.full(n, 25.6)

        for mode, lam_lo, lam_hi in (("gauss_kl_2d", 0.02, 0.08), ("gauss_kl_4d", 0.04, 0.16)):
            rx_lo, tx_lo, air_lo = run_cov_voi(bundle, starts, beta_v, sigma_a, beta_r, (deliv, cost), (1.0, 25.6), lam_lo, mode=mode)
            rx_hi, tx_hi, air_hi = run_cov_voi(bundle, starts, beta_v, sigma_a, beta_r, (deliv, cost), (1.0, 25.6), lam_hi, mode=mode)
            self.assertGreaterEqual(int(tx_lo.sum()), int(tx_hi.sum()))
            self.assertGreaterEqual(float(air_lo.mean()), float(air_hi.mean()))
            mu_pert = mu.copy()
            mu_pert[35:] += 1.4
            b_pert = prepare_voi_bundle(mu_pert, cov, gamma, time, starts, beta_v, sigma_a, beta_r=beta_r, formats=(4, 6))
            rx_p, tx_p, _ = run_cov_voi(b_pert, starts, beta_v, sigma_a, beta_r, (deliv, cost), (1.0, 25.6), lam_lo, mode=mode)
            np.testing.assert_array_equal(tx_lo[:35], tx_p[:35])
            np.testing.assert_allclose(rx_lo[:35], rx_p[:35], atol=1e-12)

    def test_viterbi_raw_grid_vs_interpolated_probs(self):
        info_bits = 8 * (10 + 2 + 4)  # UXY4 = 128 info bits
        grid_db, k_ok, raw_p, mono_p = viterbi_raw_grid(info_bits, tail_bits=6, n_mc=4000)
        np.testing.assert_allclose(k_ok / 4000.0, raw_p, atol=1e-12)
        self.assertTrue(np.all(np.diff(mono_p) >= -1e-12))
        self.assertEqual(float(mono_p[-1]), 1.0)
        snr_2db = 10.0 ** (2.0 / 10.0)
        eff_db = 10.0 * np.log10(snr_2db / (1.0 + 1.0 / (4.0 * snr_2db)))
        p_interp = float(viterbi_empirical_success_prob(np.array([eff_db]), info_bits, tail_bits=6, n_mc=4000)[0])
        self.assertAlmostEqual(p_interp, float(np.interp(eff_db, grid_db, mono_p, left=0.0, right=1.0)), places=12)

    def test_run_cov_voi_return_covs_psd(self):
        n = 30
        time = 0.1 * np.arange(n)
        starts = np.array([0])
        beta_v, sigma_a = 0.29, 0.235
        beta_r = workspace_reversion_rate(beta_v, sigma_a)
        rng = np.random.default_rng(314)
        mu = SENSOR_XY + rng.normal(0.0, 0.4, size=(n, 2))
        cov = np.broadcast_to(0.15 * np.eye(2), (n, 2, 2)).copy()
        gamma = np.full(n, 0.9)
        bundle = prepare_voi_bundle(mu, cov, gamma, time, starts, beta_v, sigma_a, beta_r=beta_r, formats=(4, 6))
        deliv = np.ones(n, dtype=bool)
        cost = np.full(n, 25.6)
        rx_a, tx_a, air_a = run_cov_voi(bundle, starts, beta_v, sigma_a, beta_r, (deliv, cost), (1.0, 25.6), 0.05, mode="gauss_kl_2d")
        rx_b, covs_b, tx_b, air_b = run_cov_voi(bundle, starts, beta_v, sigma_a, beta_r, (deliv, cost), (1.0, 25.6), 0.05,
                                                mode="gauss_kl_2d", return_covs=True)
        np.testing.assert_allclose(rx_a, rx_b, atol=1e-12)
        np.testing.assert_array_equal(tx_a, tx_b)
        np.testing.assert_allclose(air_a, air_b, atol=1e-12)
        self.assertEqual(covs_b.shape, (n, 4, 4))
        for k in range(n):
            eigs = np.linalg.eigvalsh(0.5 * (covs_b[k] + covs_b[k].T))
            self.assertTrue(np.all(eigs > 0.0))


if __name__ == "__main__":
    unittest.main()
