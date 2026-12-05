
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

WINDOW_FILE = PROJECT_ROOT / "data" / "processed" / "sam40_windows.npz"
PREDICTION_FILE = PROJECT_ROOT / "models" / "eeg" / "test_predictions.npz"

OUTPUT_DIR = PROJECT_ROOT / "models" / "eeg"

WINDOWS_PER_RECORDING = 11

CLASS_NAMES = [
    "No Stress",
    "Low Stress",
    "High Stress",
]


def majority_vote(predictions):
    """Return the most frequently predicted class."""
    counts = np.bincount(predictions, minlength=3)
    return int(np.argmax(counts))


def main():

    print("Loading test data and predictions...")

    windows = np.load(WINDOW_FILE)
    predictions = np.load(PREDICTION_FILE)

    y_true_windows = predictions["y_true"]
    y_pred_windows = predictions["y_pred"]

    y_test = windows["y_test"]
    subjects_test = windows["subjects_test"]

    # Confirm prediction order matches the saved test set.
    if not np.array_equal(y_true_windows, y_test):
        raise ValueError(
            "Prediction labels do not match the saved test labels."
        )

    total_windows = len(y_pred_windows)

    if total_windows % WINDOWS_PER_RECORDING != 0:
        raise ValueError(
            "Test window count is not divisible by "
            "the expected windows per recording."
        )

    recording_count = total_windows // WINDOWS_PER_RECORDING

    print("Total test windows:", total_windows)
    print("Windows per recording:", WINDOWS_PER_RECORDING)
    print("Expected test recordings:", recording_count)

    # Reconstruct consecutive groups of 11 windows.
    true_groups = y_true_windows.reshape(
        recording_count,
        WINDOWS_PER_RECORDING
    )

    pred_groups = y_pred_windows.reshape(
        recording_count,
        WINDOWS_PER_RECORDING
    )

    subject_groups = subjects_test.reshape(
        recording_count,
        WINDOWS_PER_RECORDING
    )

    # Verify that every group belongs to one recording:
    # all windows must have the same label and participant.
    if not np.all(true_groups == true_groups[:, :1]):
        raise ValueError(
            "Some recording groups contain inconsistent true labels."
        )

    if not np.all(subject_groups == subject_groups[:, :1]):
        raise ValueError(
            "Some recording groups contain different participants."
        )

    # One true label and one participant ID per recording.
    y_true_recordings = true_groups[:, 0]
    y_pred_recordings = np.array(
        [majority_vote(group) for group in pred_groups]
    )
    recording_subjects = subject_groups[:, 0]

    print("\nRECORDING-LEVEL EVALUATION")
    print("--------------------------")

    print("Test recordings:", len(y_true_recordings))
    print("Test participants:", len(np.unique(recording_subjects)))

    accuracy = accuracy_score(
        y_true_recordings,
        y_pred_recordings
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true_recordings,
        y_pred_recordings
    )

    macro_f1 = f1_score(
        y_true_recordings,
        y_pred_recordings,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nCLASSIFICATION REPORT")
    print("---------------------")

    print(
        classification_report(
            y_true_recordings,
            y_pred_recordings,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0,
            digits=4
        )
    )

    cm = confusion_matrix(
        y_true_recordings,
        y_pred_recordings,
        labels=[0, 1, 2]
    )

    print("CONFUSION MATRIX")
    print("----------------")
    print("Rows = Actual, Columns = Predicted")
    print("Class order:", CLASS_NAMES)
    print(cm)

    # Save recording-level predictions.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame({
        "recording_index": np.arange(recording_count),
        "subject_id": recording_subjects,
        "actual_class": y_true_recordings,
        "predicted_class": y_pred_recordings,
        "correct": (
            y_true_recordings == y_pred_recordings
        )
    })

    csv_path = OUTPUT_DIR / "recording_level_predictions.csv"
    results.to_csv(csv_path, index=False)

    npz_path = OUTPUT_DIR / "recording_level_results.npz"

    np.savez_compressed(
        npz_path,
        y_true=y_true_recordings,
        y_pred=y_pred_recordings,
        subjects=recording_subjects,
        confusion_matrix=cm,
        accuracy=np.asarray(accuracy),
        balanced_accuracy=np.asarray(balanced_accuracy),
        macro_f1=np.asarray(macro_f1),
    )

    print("\nFiles saved:")
    print(csv_path)
    print(npz_path)

    print("\nRecording-level evaluation completed successfully.")


if __name__ == "__main__":
    main()
