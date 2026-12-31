"""Verify the conditional decoder law using an independent OFDM waveform."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from .phy import ACTIVE, DATA, PHY, PILOTS, TRAINING, complex_normal
from .phy import decoder_probability, pack_frame, qpsk_pair_log_success


def pass_waveform(grid: np.ndarray, taps: np.ndarray, noise_power: float,
                  rng: np.random.Generator) -> np.ndarray:
    """Unitarily transform, add CP, linearly convolve and receive with noise."""
    time = np.fft.ifft(grid, axis=-1, norm="ortho")
    padded = np.concatenate((time[..., -PHY.cp:], time), axis=-1)
    delayed = np.zeros_like(padded)
    for delay, value in enumerate(taps):
        delayed[..., delay:] += value * padded[..., :padded.shape[-1] - delay]
    samples = delayed + np.sqrt(noise_power) * complex_normal(rng, delayed.shape)
    return np.fft.fft(samples[..., PHY.cp:], axis=-1, norm="ortho")


def waveform_check(trials: int = 4096, seed: int = 899236) -> list[dict]:
    channels = {
        "AWGN": np.array([1.0]),
        "three-tap": np.array([1, 0, .48j, 0, 0, -.32]),
    }
    rng = np.random.default_rng(seed)
    records = []
    for channel_name, taps in channels.items():
        response = np.fft.fft(taps, n=PHY.fft)[ACTIVE % PHY.fft]
        for snr in (-5, -2.5, 0, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25, 30):
            power = float(np.mean(np.abs(response) ** 2) * 10 ** (-snr / 10))
            training = np.zeros((trials, PHY.preamble_symbols, PHY.fft), dtype=complex)
            training[..., ACTIVE % PHY.fft] = TRAINING
            observed = pass_waveform(training, taps, power, rng)[..., ACTIVE % PHY.fft]
            estimate = (observed / TRAINING).mean(axis=-2)
            pair_success = qpsk_pair_log_success(response, estimate, np.asarray(power))
            for size in (1, 8, 72):
                budget = PHY.budget(size)
                frame = pack_frame(rng.bytes(size))
                bits = np.unpackbits(np.frombuffer(frame, dtype=np.uint8))
                sent = np.pad(bits, (0, budget.padding_bits)).reshape(budget.symbols, len(DATA), 2)
                signs = 1 - 2 * sent.astype(float)
                grid = np.zeros((trials, budget.symbols, PHY.fft), dtype=complex)
                grid[..., ACTIVE[DATA] % PHY.fft] = (signs[..., 0] + 1j * signs[..., 1]) / np.sqrt(2)
                grid[..., PILOTS % PHY.fft] = 1
                received = pass_waveform(grid, taps, power, rng)[..., ACTIVE[DATA] % PHY.fft]
                decoded = received / estimate[:, None, DATA]
                recovered = np.stack((decoded.real < 0, decoded.imag < 0), axis=-1)
                failed = np.any(recovered.reshape(trials, -1)[:, :len(bits)] != bits, axis=1)
                reference = 1 - decoder_probability(pair_success, size)
                difference = failed - reference
                mean = float(failed.mean())
                z = ndtri(.975)
                half = z * np.sqrt(mean * (1 - mean) / trials + z ** 2 / (4 * trials ** 2))
                denominator = (1 + z ** 2 / trials)
                center = mean + z ** 2 / (2 * trials)
                allowed = 4 * np.sqrt(np.mean(reference * (1 - reference)) / trials) + .002
                records.append({
                    "channel": channel_name, "snr_es_db": snr, "payload_bytes": size,
                    "trials": trials, "failures": int(failed.sum()),
                    "waveform_per": mean, "wilson_low": max(0, (center - half) / denominator),
                    "wilson_high": min(1, (center + half) / denominator),
                    "analytic_per": float(reference.mean()), "finite_mc_tolerance": allowed,
                    "waveform_minus_analytic": float(difference.mean()),
                    "pass": bool(abs(difference.mean()) <= allowed),
                })
    return records


def main(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    records = waveform_check()
    with (output / "phy_waveform.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    if not all(row["pass"] for row in records):
        raise RuntimeError("analytic/waveform agreement check failed")
    print(f"{len(records)} waveform cases passed with {records[0]['trials']} trials each")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
