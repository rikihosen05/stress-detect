
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EEG_RESULTS_DIR = PROJECT_ROOT / "models" / "eeg"


def read_csv(filename):
    file_path = EEG_RESULTS_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"EEG result file not found: {filename}")

    with file_path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def get_eeg_results():
    class_metrics = read_csv("test_metrics.csv")
    training_history = read_csv("training_history.csv")
    participant_performance = read_csv("participant_performance.csv")

    return {
        "dataset": "SAM40",
        "model": "EEGNet-inspired CNN",
        "sampling_rate": 128,
        "window_seconds": 4,
        "test_accuracy": 0.5051,
        "balanced_accuracy": 0.4292,
        "macro_f1": 0.4284,
        "test_windows": 792,
        "test_participants": 6,
        "best_epoch": 4,
        "best_validation_macro_f1": 0.5094,
        "class_metrics": [
            {
                "class": row["class"],
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
                "support": int(row["support"])
            }
            for row in class_metrics
        ],
        "training_history": [
            {
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
                "val_accuracy": float(row["val_accuracy"]),
                "val_macro_f1": float(row["val_macro_f1"]),
                "learning_rate": float(row["learning_rate"])
            }
            for row in training_history
        ],
        "participant_performance": [
            {
                "subject": int(row["Subject"]),
                "recordings": int(row["Recordings"]),
                "accuracy": float(row["Accuracy"]),
                "macro_f1": float(row["Macro_F1"])
            }
            for row in participant_performance
        ]
    }
