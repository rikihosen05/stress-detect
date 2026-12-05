"""DEAP preprocessed Python-format loader."""
from pathlib import Path
import pickle
from typing import Any

import numpy as np


def load_deap_subject(data_dir: str | Path, subject: int, eeg_channels: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Load one DEAP subject; returns EEG (trials, channels, samples) and ratings."""
    path = Path(data_dir) / f"s{subject:02d}.dat"
    if not path.exists():
        raise FileNotFoundError(
            f"DEAP subject file not found: {path}. Download the DEAP preprocessed Python data "
            "under data/raw/DEAP/data_preprocessed_python/ (s01.dat ... s32.dat) after accepting its EULA."
        )
    with path.open("rb") as stream:
        payload: dict[str, Any] = pickle.load(stream, encoding="latin1")
    if "data" not in payload or "labels" not in payload:
        raise ValueError(f"{path} must contain 'data' and 'labels' entries.")
    data = np.asarray(payload["data"], dtype=np.float32)
    ratings = np.asarray(payload["labels"], dtype=np.float32)
    if data.ndim != 3 or data.shape[1] < eeg_channels:
        raise ValueError(f"Unexpected DEAP data shape {data.shape}; expected (trials, >= {eeg_channels}, samples).")
    if ratings.ndim != 2 or ratings.shape[0] != data.shape[0] or ratings.shape[1] < 2:
        raise ValueError(f"Unexpected DEAP labels shape {ratings.shape} for data shape {data.shape}.")
    return data[:, :eeg_channels, :], ratings
