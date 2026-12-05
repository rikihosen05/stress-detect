"""EEG filtering utilities."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass_filter(signal: np.ndarray, sampling_rate: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth band-pass filter on the last axis."""
    if not 0 < low_hz < high_hz < sampling_rate / 2:
        raise ValueError("Require 0 < low_hz < high_hz < Nyquist frequency.")
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=sampling_rate, output="sos")
    values = np.asarray(signal, dtype=np.float64)
    if values.shape[-1] < max( padlen := 3 * (2 * len(sos) + 1), 1):
        raise ValueError(f"Signal too short for zero-phase filtering; need more than {padlen} samples.")
    return sosfiltfilt(sos, values, axis=-1).astype(np.float32)


def zscore(signal: np.ndarray, axis: int = -1, epsilon: float = 1e-8) -> np.ndarray:
    """Z-score normalise along the selected axis."""
    values = np.asarray(signal, dtype=np.float32)
    mean = np.mean(values, axis=axis, keepdims=True)
    std = np.std(values, axis=axis, keepdims=True)
    return (values - mean) / np.maximum(std, epsilon)
