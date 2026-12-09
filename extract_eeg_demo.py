import numpy as np
from pathlib import Path

source = Path("data/processed/sam40_windows_v2.npz")
output = Path("data/processed/sam40_demo_eeg_window.npy")

with np.load(source, allow_pickle=False) as data:
    X = data["X_test"]

    if X.ndim != 3 or X.shape[1:] != (32, 512):
        raise ValueError(f"Unexpected EEG shape: {X.shape}")

    sample = X[0].astype(np.float32)

    if not np.isfinite(sample).all():
        raise ValueError("EEG sample contains invalid values.")

    np.save(output, sample)

print("EEG sample extracted successfully.")
print("Shape:", sample.shape)
print("Saved:", output)
