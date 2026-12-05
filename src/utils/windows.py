"""Sliding-window utilities."""
import numpy as np


def sliding_windows(signal: np.ndarray, sampling_rate: int, window_seconds: float, overlap: float) -> np.ndarray:
    """Split (..., samples) into windows along the last axis."""
    values = np.asarray(signal)
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1).")
    size = int(round(sampling_rate * window_seconds))
    step = int(round(size * (1.0 - overlap)))
    if size <= 0 or step <= 0:
        raise ValueError("Window size and step must be positive.")
    if values.shape[-1] < size:
        return np.empty((*values.shape[:-1], 0, size), dtype=values.dtype)
    starts = range(0, values.shape[-1] - size + 1, step)
    return np.stack([values[..., start:start + size] for start in starts], axis=0)
