
from pathlib import Path
import csv
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.models.eeg_cnn import EEGStressCNN


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "sam40_windows.npz"

MODEL_DIR = PROJECT_ROOT / "models" / "eeg"
MODEL_FILE = MODEL_DIR / "eeg_cnn_best.pth"
HISTORY_FILE = MODEL_DIR / "training_history.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16
EPOCHS = 60
LEARNING_RATE = 0.001

EARLY_STOPPING_PATIENCE = 12
NUM_CLASSES = 3

CLASS_NAMES = [
    "No Stress",
    "Low Stress",
    "High Stress"
]

SEED = 42


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_datasets():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Processed EEG data not found: {DATA_FILE}"
        )

    print("Loading processed EEG windows...")

    data = np.load(DATA_FILE)

    X_train = data["X_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.int64)

    X_val = data["X_val"].astype(np.float32)
    y_val = data["y_val"].astype(np.int64)

    expected_shape = (1, 32, 512)

    for name, X, y in [
        ("Training", X_train, y_train),
        ("Validation", X_val, y_val)
    ]:

        if X.ndim != 4 or X.shape[1:] != expected_shape:
            raise ValueError(
                f"{name} input has unexpected shape: {X.shape}"
            )

        if len(X) != len(y):
            raise ValueError(
                f"{name} input and labels have different lengths"
            )

        if not np.isfinite(X).all():
            raise ValueError(
                f"{name} data contains NaN or infinite values"
            )

        if not np.isin(y, [0, 1, 2]).all():
            raise ValueError(
                f"{name} contains invalid class labels"
            )

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train)
    )

    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    return train_loader, val_loader, y_train


# --------------------------------------------------
# CLASS WEIGHTS
# --------------------------------------------------

def calculate_class_weights(y_train):

    counts = np.bincount(
        y_train,
        minlength=NUM_CLASSES
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Training data is missing a class: {counts}"
        )

    weights = len(y_train) / (
        NUM_CLASSES * counts
    )

    print("\nTRAINING CLASS COUNTS")
    print("---------------------")

    for class_id, count in enumerate(counts):
        print(
            f"{CLASS_NAMES[class_id]}: "
            f"{count} | Weight: {weights[class_id]:.4f}"
        )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(all_labels, all_predictions):

    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64
    )

    for actual, predicted in zip(
        all_labels,
        all_predictions
    ):
        confusion[actual, predicted] += 1

    accuracy = (
        confusion.diag().sum().item()
        / confusion.sum().item()
    )

    recalls = []

    for class_id in range(NUM_CLASSES):

        total_actual = confusion[class_id].sum().item()

        recall = (
            confusion[class_id, class_id].item()
            / total_actual
            if total_actual > 0 else 0.0
        )

        recalls.append(recall)

    macro_f1 = []

    for class_id in range(NUM_CLASSES):

        true_positive = confusion[class_id, class_id].item()

        false_positive = (
            confusion[:, class_id].sum().item()
            - true_positive
        )

        false_negative = (
            confusion[class_id, :].sum().item()
            - true_positive
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0 else 0.0
        )

        recall = recalls[class_id]

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        macro_f1.append(f1)

    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(macro_f1)),
        "recalls": recalls
    }


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for inputs, labels in loader:

        inputs = inputs.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    average_loss = total_loss / total_samples

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    return average_loss, metrics


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    set_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EEG CNN TRAINING")
    print("----------------")
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.reset_peak_memory_stats()

    train_loader, val_loader, y_train = load_datasets()

    class_weights = calculate_class_weights(y_train)

    model = EEGStressCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4
    )

    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    print("\nStarting training...\n")

    for epoch in range(1, EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, metrics = validate(
            model,
            val_loader,
            nn.CrossEntropyLoss()
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {metrics['accuracy']:.4f} | "
            f"Val Macro F1: {metrics['macro_f1']:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "learning_rate": current_lr
        })

        improved = (
            metrics["macro_f1"] > best_macro_f1
            or (
                metrics["macro_f1"] == best_macro_f1
                and val_loss < best_val_loss
            )
        )

        if improved:

            best_macro_f1 = metrics["macro_f1"]
            best_val_loss = val_loss

            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "class_weights": class_weights.cpu(),
                "best_val_loss": best_val_loss,
                "best_val_macro_f1": best_macro_f1,
                "class_names": CLASS_NAMES,
                "input_shape": (1, 32, 512)
            }, MODEL_FILE)

            print("  -> Best model saved")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print(
                "\nEarly stopping: "
                "validation macro F1 did not improve."
            )
            break

    # Save training history.
    with open(
        HISTORY_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nTRAINING COMPLETED")
    print("------------------")
    print("Best validation Macro F1:", round(best_macro_f1, 4))
    print("Best validation loss:", round(best_val_loss, 4))
    print("Model saved:", MODEL_FILE)
    print("History saved:", HISTORY_FILE)

    if DEVICE.type == "cuda":
        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        )

        print(
            f"Peak GPU memory allocated: "
            f"{peak_memory:.2f} MB"
        )


if __name__ == "__main__":
    main()
