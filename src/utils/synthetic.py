"""Deterministic synthetic multimodal samples for pipeline development."""
from pathlib import Path
import numpy as np


def generate_synthetic_dataset(output_dir: str | Path = "data/processed", subjects: int = 8,
                                trials_per_subject: int = 9, channels: int = 32,
                                sampling_rate: int = 128, duration_seconds: int = 8,
                                seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create fake EEG, DEAP-shaped ratings, subject IDs and face-feature vectors.

    Synthetic classes are deliberately generated with class-dependent rhythms for
    software testing only; they are not evidence of real-world model performance.
    """
    rng = np.random.default_rng(seed)
    samples = sampling_rate * duration_seconds
    t = np.arange(samples, dtype=np.float32) / sampling_rate
    all_eeg, all_ratings, all_subjects, all_face = [], [], [], []
    for subject in range(1, subjects + 1):
        for trial in range(trials_per_subject):
            cls = trial % 3  # 0 no stress, 1 low stress, 2 high stress
            valence, arousal = {0: (6.5, 3.0), 1: (4.5, 5.0), 2: (2.8, 7.0)}[cls]
            ratings = np.array([valence, arousal, 5.0, 5.0], dtype=np.float32)
            eeg = np.empty((channels, samples), dtype=np.float32)
            alpha_amp = [2.0, 1.2, 0.5][cls]
            beta_amp = [0.5, 1.0, 2.0][cls]
            for ch in range(channels):
                phase = rng.uniform(0, 2 * np.pi)
                eeg[ch] = (alpha_amp * np.sin(2 * np.pi * 10 * t + phase)
                           + beta_amp * np.sin(2 * np.pi * 20 * t + phase / 2)
                           + 0.35 * np.sin(2 * np.pi * 6 * t)
                           + rng.normal(0, 0.45, samples))
            # Placeholder 12-D face vector for Phase 0 integration tests.
            face = np.array([0.15 + cls * 0.25, 0.2 + cls * 0.15, 0.1 + cls * 0.2,
                             12 + cls * 5, 0.0, cls * 2.0, 0.0, 0.0, 0.0,
                             0.2 + cls * 0.1, 0.1, 0.05], dtype=np.float32)
            all_eeg.append(eeg)
            all_ratings.append(ratings)
            all_subjects.append(subject)
            all_face.append(face)
    eeg_array = np.stack(all_eeg)
    ratings_array = np.stack(all_ratings)
    subject_array = np.asarray(all_subjects, dtype=np.int32)
    face_array = np.stack(all_face)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "synthetic_multimodal.npz", eeg=eeg_array, ratings=ratings_array,
                        subjects=subject_array, face_features=face_array)
    return eeg_array, ratings_array, subject_array, face_array
