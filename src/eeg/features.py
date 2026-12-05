"""Welch-based EEG spectral and statistical feature extraction."""
from typing import Any
import numpy as np
from scipy.signal import welch
from scipy.integrate import trapezoid


def extract_window_features(window: np.ndarray, sampling_rate: int, bands: dict[str, list[float]],
                            frontal_channels: list[int] | tuple[int, int] = (2, 19)) -> tuple[np.ndarray, list[str]]:
    """Extract log band power/channel, ratios, frontal asymmetry and statistics.

    Input shape is (channels, samples). Output is a flat vector and aligned names.
    """
    values = np.asarray(window, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("window must have shape (channels, samples).")
    frequencies, power = welch(values, fs=sampling_rate, nperseg=min(values.shape[-1], 256), axis=-1)
    band_power: dict[str, np.ndarray] = {}
    names: list[str] = []
    features: list[float] = []
    for band_name, limits in bands.items():
        low, high = float(limits[0]), float(limits[1])
        mask = (frequencies >= low) & (frequencies < high if band_name != "gamma" else frequencies <= high)
        if not np.any(mask):
            bp = np.full(values.shape[0], 1e-12)
        else:
            bp = trapezoid(power[:, mask], frequencies[mask], axis=1)
        band_power[band_name] = bp
        for channel, value in enumerate(bp):
            names.append(f"log_{band_name}_ch{channel:02d}")
            features.append(float(np.log(max(value, 1e-12))))
    eps = 1e-12
    for numerator, denominator, name in [("beta", "theta", "beta_theta_ratio"), ("beta", "alpha", "beta_alpha_ratio")]:
        ratio = np.mean(band_power[numerator]) / (np.mean(band_power[denominator]) + eps)
        names.append(name)
        features.append(float(ratio))
    f3, f4 = frontal_channels
    if max(f3, f4) >= values.shape[0]:
        raise ValueError("Frontal channel index exceeds available channels.")
    # Log-power difference F4 - F3, using the configured DEAP channel indices.
    asymmetry = np.log(band_power["alpha"][f4] + eps) - np.log(band_power["alpha"][f3] + eps)
    names.append("frontal_alpha_asymmetry_f4_minus_f3")
    features.append(float(asymmetry))
    for channel in range(values.shape[0]):
        names.extend([f"mean_amplitude_ch{channel:02d}", f"spectral_variance_ch{channel:02d}"])
        features.extend([float(np.mean(values[channel])), float(np.var(power[channel]))])
    return np.asarray(features, dtype=np.float32), names


def extract_trial_features(windows: np.ndarray, sampling_rate: int, bands: dict[str, Any],
                           frontal_channels: list[int]) -> tuple[np.ndarray, list[str]]:
    """Extract features from (windows, channels, samples)."""
    rows, names = [], []
    for window in windows:
        row, names = extract_window_features(window, sampling_rate, bands, frontal_channels)
        rows.append(row)
    return (np.vstack(rows) if rows else np.empty((0, 0), dtype=np.float32)), names
