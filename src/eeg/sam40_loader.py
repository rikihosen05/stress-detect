
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.io import loadmat


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "SAM40" / "Data"
EEG_DIR = DATA_DIR / "filtered_data"
SCALES_FILE = DATA_DIR / "scales.xls"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_NPZ = OUTPUT_DIR / "sam40_eeg.npz"
OUTPUT_CSV = OUTPUT_DIR / "sam40_manifest.csv"


# Expected EEG recording dimensions
EXPECTED_CHANNELS = 32
EXPECTED_SAMPLES = 3200
SAMPLING_RATE = 128

# Three-class labels
NO_STRESS = 0
LOW_STRESS = 1
HIGH_STRESS = 2

# Filename task -> corresponding scales.xls task column
TASK_COLUMN = {
    "Arithmetic": 0,       # Maths
    "Mirror_image": 1,     # Symmetry
    "Stroop": 2,            # Stroop
}


def load_stress_ratings():
    """Read participant stress ratings from the two-header-row XLS file."""

    if not SCALES_FILE.exists():
        raise FileNotFoundError(f"Scales file not found: {SCALES_FILE}")

    sheet = pd.read_excel(
        SCALES_FILE,
        header=None,
        engine="xlrd"
    )

    ratings = {}

    # Rows 0 and 1 contain the headers.
    # Each participant has three trials, with three task ratings per trial.
    for _, row in sheet.iloc[2:].iterrows():

        subject_value = pd.to_numeric(row.iloc[0], errors="coerce")

        if pd.isna(subject_value):
            continue

        subject = int(subject_value)

        for trial in range(1, 4):
            for task, task_index in TASK_COLUMN.items():

                column_index = 1 + (trial - 1) * 3 + task_index
                rating = pd.to_numeric(
                    row.iloc[column_index],
                    errors="coerce"
                )

                if pd.isna(rating):
                    raise ValueError(
                        f"Missing rating: subject {subject}, "
                        f"trial {trial}, task {task}"
                    )

                rating = float(rating)

                if not 1 <= rating <= 10:
                    raise ValueError(
                        f"Invalid rating {rating}: subject {subject}, "
                        f"trial {trial}, task {task}"
                    )

                ratings[(subject, trial, task)] = rating

    if len(ratings) != 360:
        raise ValueError(
            f"Expected 360 cognitive-task ratings, found {len(ratings)}"
        )

    return ratings


def get_label(task, rating):
    """Convert the experimental condition and rating into a class label."""

    if task == "Relax":
        return NO_STRESS

    if rating is None:
        raise ValueError(f"Missing rating for task {task}")

    if 1 <= rating <= 5:
        return LOW_STRESS

    if 6 <= rating <= 10:
        return HIGH_STRESS

    raise ValueError(f"Unexpected stress rating: {rating}")


def load_sam40():
    """Load SAM 40 EEG recordings and create the labelled dataset."""

    if not EEG_DIR.exists():
        raise FileNotFoundError(f"EEG directory not found: {EEG_DIR}")

    ratings = load_stress_ratings()

    mat_files = sorted(EEG_DIR.glob("*.mat"))

    if len(mat_files) != 480:
        raise ValueError(
            f"Expected 480 EEG files, found {len(mat_files)}"
        )

    recordings = []
    labels = []
    original_ratings = []
    subjects = []
    trials = []
    tasks = []
    filenames = []

    filename_pattern = re.compile(
        r"^(Arithmetic|Mirror_image|Relax|Stroop)"
        r"_sub_(\d+)_trial([123])\.mat$"
    )

    for file_path in mat_files:

        match = filename_pattern.match(file_path.name)

        if not match:
            raise ValueError(
                f"Unexpected SAM 40 filename: {file_path.name}"
            )

        task = match.group(1)
        subject = int(match.group(2))
        trial = int(match.group(3))

        if not 1 <= subject <= 40:
            raise ValueError(f"Unexpected subject number: {subject}")

        # Relax recordings have no corresponding stress rating.
        if task == "Relax":
            rating = None
        else:
            rating = ratings.get((subject, trial, task))

            if rating is None:
                raise ValueError(
                    f"Rating not found for {file_path.name}"
                )

        label = get_label(task, rating)

        mat_data = loadmat(file_path)

        if "Clean_data" not in mat_data:
            raise KeyError(
                f"'Clean_data' variable missing in {file_path.name}"
            )

        eeg = np.asarray(mat_data["Clean_data"], dtype=np.float32)

        if eeg.shape != (EXPECTED_CHANNELS, EXPECTED_SAMPLES):
            raise ValueError(
                f"Unexpected shape in {file_path.name}: {eeg.shape}"
            )

        if not np.isfinite(eeg).all():
            raise ValueError(
                f"NaN or infinite EEG values found in {file_path.name}"
            )

        recordings.append(eeg)
        labels.append(label)
        original_ratings.append(
            np.nan if rating is None else rating
        )
        subjects.append(subject)
        trials.append(trial)
        tasks.append(task)
        filenames.append(file_path.name)

    X = np.stack(recordings).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)

    metadata = pd.DataFrame({
        "filename": filenames,
        "subject": subjects,
        "trial": trials,
        "task": tasks,
        "stress_rating": original_ratings,
        "label": labels,
    })

    return X, y, metadata


def main():

    print("Loading SAM 40 EEG dataset...")
    X, y, metadata = load_sam40()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save EEG recordings and labels.
    np.savez_compressed(
        OUTPUT_NPZ,
        X=X,
        y=y,
        sampling_rate=np.asarray(SAMPLING_RATE),
        subjects=metadata["subject"].to_numpy(dtype=np.int16),
        trials=metadata["trial"].to_numpy(dtype=np.int8),
        tasks=metadata["task"].to_numpy(dtype="U20"),
        stress_ratings=metadata["stress_rating"].to_numpy(
            dtype=np.float32
        ),
        filenames=metadata["filename"].to_numpy(dtype="U80"),
    )

    # Save a human-readable recording manifest.
    metadata.to_csv(OUTPUT_CSV, index=False)

    print("\nDATASET LOADED SUCCESSFULLY")
    print("---------------------------")
    print(f"EEG array shape: {X.shape}")
    print(f"Labels shape:    {y.shape}")
    print(f"Sampling rate:   {SAMPLING_RATE} Hz")
    print("Duration:        25 seconds per recording")
    print(f"Total files:     {len(metadata)}")

    print("\nCLASS DISTRIBUTION")
    print("------------------")

    class_names = {
        NO_STRESS: "No Stress",
        LOW_STRESS: "Low Stress",
        HIGH_STRESS: "High Stress",
    }

    counts = metadata["label"].value_counts().sort_index()

    for class_id, count in counts.items():
        percentage = count / len(metadata) * 100
        print(
            f"{class_names[class_id]:12s}: "
            f"{count:3d} ({percentage:.1f}%)"
        )

    print("\nTASK DISTRIBUTION")
    print("-----------------")
    print(metadata["task"].value_counts().to_string())

    print("\nSUBJECTS:", metadata["subject"].nunique())
    print("TRIALS:", metadata["trial"].nunique())

    print("\nSAVED FILES")
    print("-----------")
    print(OUTPUT_NPZ)
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
