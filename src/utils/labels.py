"""Configurable DEAP valence/arousal proxy-label derivation."""
from collections import Counter
from typing import Any

import numpy as np

CLASS_NAMES = {0: "No Stress", 1: "Low Stress", 2: "High Stress"}


def derive_stress_labels(labels: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Map DEAP [valence, arousal, dominance, liking] ratings to proxy classes.

    This is a heuristic proxy because DEAP contains no native stress annotation.
    """
    ratings = np.asarray(labels, dtype=float)
    if ratings.ndim != 2 or ratings.shape[1] < 2:
        raise ValueError("Expected labels with shape (trials, >=2): valence and arousal.")
    settings = config["labels"]
    valence, arousal = ratings[:, 0], ratings[:, 1]
    result = np.full(len(ratings), 1, dtype=np.int64)  # Low Stress default
    result[valence >= settings["no_stress_valence_gte"]] = 0
    high = (valence < settings["high_stress_valence_lt"]) & (arousal > settings["high_stress_arousal_gt"])
    result[high] = 2
    return result


def class_balance(values: np.ndarray) -> dict[str, int]:
    """Return counts for all three named classes, including absent classes."""
    counts = Counter(np.asarray(values, dtype=int).tolist())
    return {CLASS_NAMES[index]: int(counts.get(index, 0)) for index in CLASS_NAMES}
