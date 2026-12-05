import numpy as np
from src.eeg.features import extract_window_features


def test_ten_hz_sine_has_alpha_peak():
    fs = 128
    t = np.arange(fs * 4) / fs
    signal = np.stack([np.sin(2*np.pi*10*t + phase) for phase in np.linspace(0, 1, 32)])
    bands = {"delta": [0.5, 4], "theta": [4, 8], "alpha": [8, 13],
             "beta": [13, 30], "gamma": [30, 45]}
    features, names = extract_window_features(signal, fs, bands, [2, 19])
    alpha_idx = names.index("log_alpha_ch00")
    beta_idx = names.index("log_beta_ch00")
    assert features[alpha_idx] > features[beta_idx] + 3
    assert len(features) == len(names)
