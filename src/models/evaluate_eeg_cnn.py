
from pathlib import Path

import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.eeg_cnn import EEGStressCNN


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "sam40_windows.npz"
MODEL_FILE = ROOT / "models" / "eeg" / "eeg_cnn_best.pth"
OUTPUT_DIR = ROOT / "models" / "eeg"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "No Stress",
    "Low Stress",
    "High Stress"
]

BATCH_SIZE = 16


def calculate_metrics(y_true, y_pred):

    confusion = np.zeros((3, 3), dtype=np.int64)

    for actual, predicted in zip(y_true, y_pred):
        confusion[actual, predicted] += 1

    results = []

    for class_id, name in enumerate(CLASS_NAMES):

        tp = confusion[class_id, class_id]
        fp = confusion[:, class_id].sum() - tp
        fn = confusion[class_id, :].sum() - tp

        precision = (
            tp / (tp + fp) if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn) if tp + fn else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        results.append({
            "class": name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion[class_id].sum())
        })

    accuracy = np.trace(confusion) / confusion.sum()
    macro_f1 = np.mean([r["f1"] for r in results])
    balanced_accuracy = np.mean([r["recall"] for r in results])

    return confusion, accuracy, balanced_accuracy, macro_f1, results


def main():

    if not DATA_FILE.exists() or not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Processed data or trained model is missing."
        )

    print("Loading held-out test data...")

    data = np.load(DATA_FILE)

    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.int64)

    # Confirm that test participants were excluded from training.
    train_subjects = set(data["subjects_train"].tolist())
    val_subjects = set(data["subjects_val"].tolist())
    test_subjects = set(data["subjects_test"].tolist())

    assert not train_subjects & test_subjects
    assert not val_subjects & test_subjects
    assert len(test_subjects) == 6

    dataset = TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(y_test)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Loading best checkpoint...")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    model = EEGStressCNN(num_classes=3).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    all_predictions = []
    all_labels = []

    print("\nEvaluating test set...")

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(DEVICE)

            outputs = model(inputs)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_predictions)

    confusion, accuracy, balanced_acc, macro_f1, results = (
        calculate_metrics(y_true, y_pred)
    )

    print("\nEEG CNN TEST RESULTS")
    print("--------------------")
    print("Test windows:", len(y_true))
    print("Test participants:", len(test_subjects))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nCLASSIFICATION REPORT")
    print("---------------------")

    for result in results:

        print(f"\n{result['class']}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"F1-score:  {result['f1']:.4f}")
        print(f"Support:   {result['support']}")

    print("\nCONFUSION MATRIX")
    print("----------------")
    print("Rows = Actual, Columns = Predicted")
    print("Class order: No Stress, Low Stress, High Stress")
    print(confusion)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_DIR / "test_metrics.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    np.savez_compressed(
        OUTPUT_DIR / "test_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        confusion_matrix=confusion
    )

    print("\nEvaluation files saved:")
    print(OUTPUT_DIR / "test_metrics.csv")
    print(OUTPUT_DIR / "test_predictions.npz")


if __name__ == "__main__":
    main()
