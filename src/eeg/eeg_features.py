import numpy as np
from scipy.signal import welch
from scipy.stats import skew, kurtosis


def extract_features(X):
    """
    Extract consistent frequency-domain and time-domain features.

    Expected input:
        (channels, samples)
        (samples, channels)
        (batch, channels, samples)
        (batch, samples, channels)
    """

    X = np.asarray(X, dtype=np.float32)

    if X.ndim == 2:
        X = X[np.newaxis, ...]

    if X.ndim == 4 and X.shape[1] == 1:
        X = X[:, 0]

    if X.ndim != 3:
        raise ValueError(f"Unexpected EEG dimensions: {X.shape}")

    if X.shape[1] != 32 and X.shape[2] == 32:
        X = np.transpose(X, (0, 2, 1))

    if X.shape[1:] != (32, 512):
        raise ValueError(
            f"Expected (N,32,512), received {X.shape}"
        )

    if not np.isfinite(X).all():
        X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)

    X = X.astype(np.float64, copy=False)

    n = len(X)
    features = []

    # Frequency-domain analysis
    freq, power = welch(
        X,
        fs=128,
        nperseg=256,
        noverlap=128,
        axis=-1
    )

    bands = [
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 13.0),
        (13.0, 30.0),
        (30.0, 45.0)
    ]

    total_power = np.sum(power, axis=-1) + 1e-12

    for low, high in bands:
        mask = (freq >= low) & (freq < high)
        band_power = np.mean(power[..., mask], axis=-1)
        features.append(np.log(band_power + 1e-12))

    for low, high in bands:
        mask = (freq >= low) & (freq < high)
        band_power = np.sum(power[..., mask], axis=-1)
        features.append(band_power / total_power)

    # Spectral entropy
    normalized_power = power / total_power[..., None]
    spectral_entropy = -np.sum(
        normalized_power * np.log(normalized_power + 1e-12),
        axis=-1
    )
    features.append(spectral_entropy)

    # Spectral centroid
    centroid = np.sum(
        power * freq[None, None, :],
        axis=-1
    ) / total_power
    features.append(centroid)

    # Time-domain features
    mean = np.mean(X, axis=-1)
    variance = np.var(X, axis=-1) + 1e-12
    std = np.sqrt(variance)
    rms = np.sqrt(np.mean(X ** 2, axis=-1) + 1e-12)
    peak_to_peak = np.ptp(X, axis=-1)

    features.extend([
        mean,
        np.log(variance),
        np.log(rms),
        peak_to_peak
    ])

    # Distribution shape
    features.append(
        np.nan_to_num(skew(X, axis=-1), nan=0.0)
    )
    features.append(
        np.nan_to_num(kurtosis(X, axis=-1), nan=0.0)
    )

    # Hjorth parameters
    dx = np.diff(X, axis=-1)
    ddx = np.diff(dx, axis=-1)

    activity = variance
    mobility = np.sqrt(
        (np.var(dx, axis=-1) + 1e-12) / activity
    )

    complexity = (
        np.sqrt(
            (np.var(ddx, axis=-1) + 1e-12) /
            (np.var(dx, axis=-1) + 1e-12)
        ) / (mobility + 1e-12)
    )

    features.extend([
        np.log(activity),
        np.log(mobility + 1e-12),
        np.log(complexity + 1e-12)
    ])

    # Signal shape
    line_length = np.mean(np.abs(dx), axis=-1)
    zero_crossings = np.mean(
        np.diff(np.signbit(X), axis=-1),
        axis=-1
    )

    features.extend([
        np.log(line_length + 1e-12),
        zero_crossings
    ])

    result = np.concatenate(
        [f.reshape(n, -1) for f in features],
        axis=1
    )

    return np.nan_to_num(
        result,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).astype(np.float32)
