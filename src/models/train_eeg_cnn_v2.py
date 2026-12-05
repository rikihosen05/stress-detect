from pathlib import Path
import csv
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.models.eeg_cnn_v2 import EEGStressCNNv2


# Configuration
ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "sam40_windows.npz"

MODEL_DIR = ROOT / "models" / "eeg"
MODEL_FILE = MODEL_DIR / "eeg_cnn_v2_best.pth"
HISTORY_FILE = MODEL_DIR / "training_history_v2.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0005

EARLY_STOPPING_PATIENCE = 18
NUM_CLASSES = 3
SEED = 42

CLASS_NAMES = [
    "No Stress",
    "Low Stress",
    "High Stress"
]


# Reproducibility
def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# Load training and validation data only
def load_datasets():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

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
                f"{name} shape is invalid: {X.shape}"
            )

        if len(X) != len(y):
            raise ValueError("Input and label counts differ.")

        if not np.isfinite(X).all():
            raise ValueError(f"{name} data contains invalid values.")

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
        num_workers=0
    )

    return train_loader, val_loader, y_train


# Mild training-only EEG augmentation
def augment_eeg(inputs):

    # Small amplitude variation per recording
    scale = torch.empty(
        inputs.size(0), 1, 1, 1,
        device=inputs.device
    ).uniform_(0.9, 1.1)

    inputs = inputs * scale

    # Small additive noise
    noise = torch.randn_like(inputs) * 0.02

    return inputs + noise


# Calculate classification metrics
def calculate_metrics(y_true, y_pred):

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    for actual, predicted in zip(y_true, y_pred):
        confusion[actual, predicted] += 1

    recalls = []
    f1_scores = []

    for class_id in range(NUM_CLASSES):

        tp = confusion[class_id, class_id]
        fp = confusion[:, class_id].sum() - tp
        fn = confusion[class_id, :].sum() - tp

        precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        recalls.append(recall)
        f1_scores.append(f1)

    accuracy = np.trace(confusion) / confusion.sum()

    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1_scores)),
        "balanced_accuracy": float(np.mean(recalls)),
        "class_f1": f1_scores
    }


# Train one epoch
def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for inputs, labels in loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        inputs = augment_eeg(inputs)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item() * len(labels)
        total_samples += len(labels)

    return total_loss / total_samples


# Validation without augmentation
def validate(model, loader):

    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0
    total_samples = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * len(labels)
            total_samples += len(labels)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    average_loss = total_loss / total_samples

    return average_loss, metrics


# Main
def main():

    set_seed()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("EEG CNN V2 TRAINING")
    print("-------------------")
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_loader, val_loader, y_train = load_datasets()

    counts = np.bincount(
        y_train,
        minlength=NUM_CLASSES
    )

    if np.any(counts == 0):
        raise ValueError("Training data is missing a class.")

    weights = len(y_train) / (
        NUM_CLASSES * counts
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nTraining class distribution:")

    for i, name in enumerate(CLASS_NAMES):
        print(
            f"{name}: {counts[i]} "
            f"(weight={weights[i]:.4f})"
        )

    model = EEGStressCNNv2().to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5
    )

    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    print("\nStarting EEG CNN v2 training...\n")

    for epoch in range(1, EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, metrics = validate(
            model,
            val_loader
        )

        scheduler.step(metrics["macro_f1"])

        lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f} | "
            f"LR: {lr:.6f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "learning_rate": lr
        })

        improved = (
            metrics["macro_f1"] > best_macro_f1 + 1e-4
            or (
                abs(metrics["macro_f1"] - best_macro_f1) <= 1e-4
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
                "best_val_macro_f1": best_macro_f1,
                "best_val_loss": best_val_loss,
                "class_names": CLASS_NAMES,
                "input_shape": (1, 32, 512)
            }, MODEL_FILE)

            print("  -> Best v2 model saved")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    with open(HISTORY_FILE, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nEEG CNN V2 TRAINING COMPLETED")
    print("-----------------------------")
    print("Best validation Macro F1:", round(best_macro_f1, 4))
    print("Best validation loss:", round(best_val_loss, 4))
    print("Model:", MODEL_FILE)
    print("History:", HISTORY_FILE)


if __name__ == "__main__":
    main()