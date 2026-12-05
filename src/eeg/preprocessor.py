
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "sam40_eeg.npz"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "sam40_windows.npz"

SAMPLING_RATE = 128
WINDOW_SECONDS = 4
OVERLAP = 0.5

WINDOW_SAMPLES = SAMPLING_RATE * WINDOW_SECONDS
STRIDE = int(WINDOW_SAMPLES * (1 - OVERLAP))

RANDOM_SEED = 42


def split_subjects(subjects):
    """Split participants, not individual recordings."""

    unique_subjects = np.unique(subjects)

    if len(unique_subjects) != 40:
        raise ValueError(
            f"Expected 40 participants, found {len(unique_subjects)}"
        )

    rng = np.random.default_rng(RANDOM_SEED)
    shuffled = rng.permutation(unique_subjects)

    train_subjects = shuffled[:28]
    val_subjects = shuffled[28:34]
    test_subjects = shuffled[34:40]

    return train_subjects, val_subjects, test_subjects


def create_windows(X, y, subjects):
    """Create overlapping windows from EEG recordings."""

    all_windows = []
    all_labels = []
    all_subjects = []

    for recording, label, subject in zip(X, y, subjects):

        windows = []

        for start in range(
            0,
            recording.shape[1] - WINDOW_SAMPLES + 1,
            STRIDE
        ):
            end = start + WINDOW_SAMPLES
            windows.append(recording[:, start:end])

        windows = np.asarray(windows, dtype=np.float32)

        all_windows.extend(windows)
        all_labels.extend([label] * len(windows))
        all_subjects.extend([subject] * len(windows))

    return (
        np.asarray(all_windows, dtype=np.float32),
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_subjects, dtype=np.int16),
    )


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}. "
            "Run the SAM 40 loader first."
        )

    print("Loading SAM 40 dataset...")

    dataset = np.load(INPUT_FILE)

    X = dataset["X"]
    y = dataset["y"]
    subjects = dataset["subjects"]

    print("Original EEG shape:", X.shape)

    # Split participants before window generation.
    train_subjects, val_subjects, test_subjects = split_subjects(
        subjects
    )

    splits = {
        "train": np.isin(subjects, train_subjects),
        "val": np.isin(subjects, val_subjects),
        "test": np.isin(subjects, test_subjects),
    }

    # Verify no participant appears in multiple splits.
    assert not set(train_subjects) & set(val_subjects)
    assert not set(train_subjects) & set(test_subjects)
    assert not set(val_subjects) & set(test_subjects)

    processed = {}

    for split_name, mask in splits.items():

        print(f"\nGenerating {split_name} windows...")

        windows, labels, window_subjects = create_windows(
            X[mask],
            y[mask],
            subjects[mask]
        )

        processed[split_name] = {
            "X": windows,
            "y": labels,
            "subjects": window_subjects,
        }

        print("Windows:", windows.shape)
        print("Labels:", labels.shape)
        print("Participants:", len(np.unique(window_subjects)))

    # Learn normalization statistics using training data only.
    train_X = processed["train"]["X"]

    channel_mean = train_X.mean(
        axis=(0, 2),
        keepdims=True
    )

    channel_std = train_X.std(
        axis=(0, 2),
        keepdims=True
    )

    # Avoid division by zero.
    channel_std = np.where(channel_std < 1e-8, 1.0, channel_std)

    for split_name in processed:

        data = processed[split_name]

        normalized = (
            data["X"] - channel_mean
        ) / channel_std

        # CNN input format: samples, 1, channels, time.
        normalized = normalized[:, np.newaxis, :, :]

        processed[split_name]["X"] = normalized.astype(
            np.float32
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_FILE,

        X_train=processed["train"]["X"],
        y_train=processed["train"]["y"],
        subjects_train=processed["train"]["subjects"],

        X_val=processed["val"]["X"],
        y_val=processed["val"]["y"],
        subjects_val=processed["val"]["subjects"],

        X_test=processed["test"]["X"],
        y_test=processed["test"]["y"],
        subjects_test=processed["test"]["subjects"],

        channel_mean=channel_mean,
        channel_std=channel_std,

        sampling_rate=np.asarray(SAMPLING_RATE),
        window_seconds=np.asarray(WINDOW_SECONDS),
        overlap=np.asarray(OVERLAP),
    )

    print("\nPREPROCESSING COMPLETED")
    print("-----------------------")

    for split_name in ("train", "val", "test"):

        data = processed[split_name]

        print(f"\n{split_name.upper()}")
        print("Shape:", data["X"].shape)

        unique, counts = np.unique(
            data["y"],
            return_counts=True
        )

        print("Class distribution:", dict(zip(unique, counts)))

    print("\nNormalization:")
    print("Training data mean:", float(channel_mean.mean()))
    print("Training data std:", float(channel_std.mean()))

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
