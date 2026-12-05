import numpy as np
from scipy.signal import periodogram
from src.eeg.filters import bandpass_filter


def test_filter_removes_dc_and_60hz():
    fs, duration = 256, 4
    t = np.arange(fs * duration) / fs
    signal = 2.0 + np.sin(2*np.pi*10*t) + 2*np.sin(2*np.pi*60*t)
    filtered = bandpass_filter(signal, fs, 4, 45, 4)
    f, p = periodogram(filtered, fs)
    assert abs(np.mean(filtered)) < 0.05
    assert p[np.argmin(abs(f - 60))] < p[np.argmin(abs(f - 10))] * 1e-2


def test_invalid_filter_band_rejected():
    import pytest
    with pytest.raises(ValueError):
        bandpass_filter(np.ones(512), 128, 4, 70)
