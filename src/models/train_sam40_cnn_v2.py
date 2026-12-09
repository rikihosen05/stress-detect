from pathlib import Path
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "sam40_windows_v2.npz"
MODEL_DIR = ROOT / "models" / "eeg"
RESULT_DIR = ROOT / "results" / "eeg"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = MODEL_DIR / "sam40_cnn_v2_best.pth"
RESULT_FILE = RESULT_DIR / "sam40_cnn_v2_test_results.json"

SEED = 42
EPOCHS = 60
BATCH_SIZE = 16
LEARNING_RATE = 0.0005
PATIENCE = 12

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

class EEGStressCNNV2(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 15), padding=(1, 7), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.MaxPool2d((2, 4)),

            nn.Conv2d(16, 32, kernel_size=(3, 9), padding=(1, 4), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.MaxPool2d((2, 4)),

            nn.Conv2d(32, 64, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.ELU(),
            nn.MaxPool2d((2, 2)),

            nn.AdaptiveAvgPool2d((2, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 4, 128),
            nn.ELU(),
            nn.Dropout(0.40),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def make_loader(X, y, shuffle=False):
    X = torch.from_numpy(X).float().unsqueeze(1)
    y = torch.from_numpy(y).long()
    return DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )


def predict(model, loader):
    model.eval()
    predictions, actual = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            logits = model(xb)
            predictions.extend(logits.argmax(dim=1).cpu().numpy())
            actual.extend(yb.numpy())

    return np.asarray(actual), np.asarray(predictions)


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    archive = np.load(DATA, allow_pickle=False)

    X_train = archive["X_train"].astype(np.float32)
    y_train = archive["y_train"].astype(np.int64)
    X_val = archive["X_val"].astype(np.float32)
    y_val = archive["y_val"].astype(np.int64)
    X_test = archive["X_test"].astype(np.float32)
    y_test = archive["y_test"].astype(np.int64)

    # Validate dimensions and class coverage.
    for name, X, y in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test)
    ]:
        if X.ndim != 3 or X.shape[1:] != (32, 512):
            raise ValueError(f"Unexpected {name} shape: {X.shape}")
        if len(X) != len(y) or len(np.unique(y)) != 3:
            raise ValueError(f"Invalid {name} labels or sample count.")
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite values found in {name} data.")

    # Verify subject separation again before training.
    subjects_train = set(archive["subjects_train"].tolist())
    subjects_val = set(archive["subjects_val"].tolist())
    subjects_test = set(archive["subjects_test"].tolist())

    assert not subjects_train & subjects_val
    assert not subjects_train & subjects_test
    assert not subjects_val & subjects_test

    print("\nDataset:")
    print(f"Training:   {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Testing:    {X_test.shape}")
    print("Subject separation verified.")

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val)
    test_loader = make_loader(X_test, y_test)

    counts = np.bincount(y_train, minlength=3)
    weights = len(y_train) / (3.0 * np.maximum(counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    model = EEGStressCNNV2().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0

    print("\nStarting EEG CNN training...\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += len(yb)

        train_loss = total_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_actual, val_pred = predict(model, val_loader)
        val_acc = accuracy_score(val_actual, val_pred)
        val_f1 = f1_score(
            val_actual, val_pred, average="macro", zero_division=0
        )

        scheduler.step(val_f1)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            stale_epochs = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "input_shape": (1, 32, 512),
                "validation_macro_f1": float(val_f1),
                "validation_accuracy": float(val_acc),
                "class_weights": weights.tolist(),
                "architecture": "EEGStressCNNV2",
                "dataset": "SAM40 task-derived proxy labels",
            }, CHECKPOINT)

            print("  Best validation checkpoint saved.")
        else:
            stale_epochs += 1

        if stale_epochs >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation macro-F1: {best_f1:.4f}")

    # Load the best validation checkpoint and evaluate held-out subjects.
    saved = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])

    test_actual, test_pred = predict(model, test_loader)

    accuracy = accuracy_score(test_actual, test_pred)
    balanced = balanced_accuracy_score(test_actual, test_pred)
    macro_f1 = f1_score(
        test_actual, test_pred, average="macro", zero_division=0
    )
    matrix = confusion_matrix(test_actual, test_pred, labels=[0, 1, 2])
    report = classification_report(
        test_actual,
        test_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    results = {
        "model": "EEGStressCNNV2",
        "best_epoch": best_epoch,
        "validation_macro_f1": best_f1,
        "test_accuracy": float(accuracy),
        "test_balanced_accuracy": float(balanced),
        "test_macro_f1": float(macro_f1),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "test_subjects": sorted(subjects_test),
        "test_samples": len(test_actual),
        "label_warning": (
            "SAM40 task-derived proxy labels. These metrics measure "
            "classification of the task-based labels, not clinical stress."
        ),
        "checkpoint": str(CHECKPOINT),
    }

    RESULT_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n========== HELD-OUT TEST RESULTS ==========")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced:.4f}")
    print(f"Macro-F1:          {macro_f1:.4f}")
    print("\nConfusion matrix:")
    print(matrix)
    print("\nPer-class report:")
    for name in CLASS_NAMES:
        row = report[name]
        print(
            f"{name}: precision={row['precision']:.3f}, "
            f"recall={row['recall']:.3f}, "
            f"F1={row['f1-score']:.3f}"
        )

    print(f"\nCheckpoint: {CHECKPOINT}")
    print(f"Results:    {RESULT_FILE}")


if __name__ == "__main__":
    main()
