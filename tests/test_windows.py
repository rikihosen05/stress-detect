import numpy as np
from src.utils.windows import sliding_windows


def test_two_second_windows_half_overlap():
    signal = np.arange(128 * 5)
    windows = sliding_windows(signal, 128, 2.0, 0.5)
    assert windows.shape == (4, 256)
    assert np.array_equal(windows[0, 128:], windows[1, :128])
