import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
"""Generate synthetic EEG and face features for smoke testing."""
from src.utils.synthetic import generate_synthetic_dataset
from src.utils.seed import set_seed

if __name__ == "__main__":
    set_seed(42)
    eeg, ratings, subjects, face = generate_synthetic_dataset()
    print(f"Synthetic dataset saved: EEG={eeg.shape}, ratings={ratings.shape}, subjects={subjects.shape}, face={face.shape}")
