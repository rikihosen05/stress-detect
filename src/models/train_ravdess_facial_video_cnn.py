from pathlib import Path
import json, random, time, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/ravdess_facial_hf"
VIDEO_FILE = DATA / "video_data.npy"
LABEL_FILE = DATA / "label_data.npy"

MODEL_DIR = ROOT / "models/external"
RESULT_DIR = ROOT / "results/external_models/ravdess"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "ravdess_facial_video_cnn.pth"
RESULT_PATH = RESULT_DIR / "ravdess_facial_video_results.json"

SEED = 42
BATCH_SIZE = 4
EPOCHS = 35
PATIENCE = 7
IMAGE_SIZE = 96
FRAME_COUNT = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", device)

if not VIDEO_FILE.exists() or not LABEL_FILE.exists():
    raise FileNotFoundError("RAVDESS facial .npy files are missing.")

print("\nLoading facial dataset using memory mapping...")
videos = np.load(VIDEO_FILE, mmap_mode="r")
original_labels = np.load(LABEL_FILE)

print("Video shape:", videos.shape)
print("Label shape:", original_labels.shape)
print("Original labels:", np.unique(original_labels))

if videos.ndim != 5:
    raise ValueError(f"Expected 5D video array, got {videos.shape}")

if videos.shape[0] != len(original_labels):
    raise ValueError("Video and label counts do not match.")

if videos.shape[2] != 3:
    raise ValueError("Expected video layout [N,T,3,H,W].")

# Handle either zero-based or one-based RAVDESS emotion labels.
original_labels = original_labels.astype(np.int64)
if original_labels.min() == 1 and original_labels.max() == 8:
    original_labels = original_labels - 1

if not set(np.unique(original_labels)).issubset(set(range(8))):
    raise ValueError("Unexpected emotion labels. Expected labels 0 through 7.")

# RAVDESS emotion -> three project classes:
# 0 neutral/calm -> No Stress
# 2 happy, 7 surprised -> Low Stress
# 3 sad, 4 angry, 5 fearful, 6 disgust -> High Stress
mapping = np.array([0, 0, 1, 2, 2, 2, 2, 1], dtype=np.int64)
labels = mapping[original_labels]

class_names = ["No Stress", "Low Stress", "High Stress"]

print("\nThree-class distribution:")
for i, name in enumerate(class_names):
    print(f"{name}: {int(np.sum(labels == i))}")

if len(np.unique(labels)) != 3:
    raise ValueError("Dataset does not contain all three mapped classes.")

indices = np.arange(len(labels))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SEED,
    stratify=labels[temp_idx]
)

print(
    f"\nSplit sizes: train={len(train_idx)}, "
    f"validation={len(val_idx)}, test={len(test_idx)}"
)

class FacialVideoDataset(Dataset):
    def __init__(self, x, y, indices, training=False):
        self.x = x
        self.y = y
        self.indices = indices
        self.training = training
        self.frame_indices = np.linspace(
            0, x.shape[1] - 1, FRAME_COUNT
        ).astype(int)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])

        # [T,C,H,W], copied from memory-mapped source.
        frames = np.asarray(
            self.x[index, self.frame_indices],
            dtype=np.float32
        ).copy()

        if frames.max() > 1.5:
            frames /= 255.0

        frames = np.nan_to_num(
            frames, nan=0.0, posinf=1.0, neginf=0.0
        )
        frames = np.clip(frames, 0.0, 1.0)

        tensor = torch.from_numpy(frames)

        # Resize all frames together.
        tensor = F.interpolate(
            tensor,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        # [T,C,H,W] -> [C,T,H,W]
        tensor = tensor.permute(1, 0, 2, 3).contiguous()

        if self.training and random.random() < 0.5:
            tensor = torch.flip(tensor, dims=[3])

        return tensor, torch.tensor(
            int(self.y[index]), dtype=torch.long
        )


train_ds = FacialVideoDataset(videos, labels, train_idx, True)
val_ds = FacialVideoDataset(videos, labels, val_idx)
test_ds = FacialVideoDataset(videos, labels, test_idx)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, pin_memory=torch.cuda.is_available()
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)


class FacialVideoCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2)),

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),

            nn.Conv3d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool3d((1, 1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.40),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = FacialVideoCNN().to(device)

counts = np.bincount(labels[train_idx], minlength=3)
weights = len(train_idx) / (
    3.0 * np.maximum(counts, 1)
)
class_weights = torch.tensor(
    weights, dtype=torch.float32, device=device
)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.0005, weight_decay=0.0001
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)

def evaluate(loader):
    model.eval()
    all_true, all_pred = [], []
    total_loss = 0.0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            logits = model(xb)
            loss = criterion(logits, yb)

            total_loss += loss.item() * len(yb)
            predictions = logits.argmax(dim=1)

            all_true.extend(yb.cpu().numpy().tolist())
            all_pred.extend(predictions.cpu().numpy().tolist())

    return (
        total_loss / max(len(all_true), 1),
        np.array(all_true),
        np.array(all_pred)
    )


best_f1 = -1.0
best_epoch = 0
bad_epochs = 0
history = []
start = time.time()

print("\nStarting Facial Video CNN training...\n")

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=2.0
        )

        optimizer.step()

        running_loss += loss.item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        total += len(yb)

    val_loss, val_true, val_pred = evaluate(val_loader)

    val_accuracy = accuracy_score(val_true, val_pred)
    val_f1 = f1_score(
        val_true, val_pred, average="macro", zero_division=0
    )

    scheduler.step(val_f1)

    train_loss = running_loss / max(total, 1)
    train_accuracy = correct / max(total, 1)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_f1
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss {train_loss:.4f} | "
        f"Train Acc {train_accuracy:.4f} | "
        f"Val Acc {val_accuracy:.4f} | "
        f"Val Macro-F1 {val_f1:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_epoch = epoch
        bad_epochs = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "input_frames": FRAME_COUNT,
            "input_size": IMAGE_SIZE,
            "architecture": "FacialVideoCNN-3D",
            "label_mapping": mapping.tolist()
        }, MODEL_PATH)
    else:
        bad_epochs += 1

    if bad_epochs >= PATIENCE:
        print("\nEarly stopping.")
        break

print("\nLoading best model...")
checkpoint = torch.load(
    MODEL_PATH, map_location=device, weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])

test_loss, y_true, y_pred = evaluate(test_loader)

accuracy = accuracy_score(y_true, y_pred)
balanced = balanced_accuracy_score(y_true, y_pred)
macro_f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

report = classification_report(
    y_true, y_pred,
    labels=[0, 1, 2],
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

results = {
    "model": "RAVDESS Facial Video 3D CNN",
    "dataset": "RAVDESS_preprocessed_npy",
    "samples": int(len(labels)),
    "train_samples": int(len(train_idx)),
    "validation_samples": int(len(val_idx)),
    "test_samples": int(len(test_idx)),
    "split_method": "Stratified recording-level random split",
    "class_names": class_names,
    "original_label_distribution": {
        str(int(k)): int(v)
        for k, v in zip(*np.unique(original_labels, return_counts=True))
    },
    "test_accuracy": float(accuracy),
    "test_balanced_accuracy": float(balanced),
    "test_macro_f1": float(macro_f1),
    "test_loss": float(test_loss),
    "confusion_matrix": matrix.tolist(),
    "classification_report": report,
    "best_epoch": int(best_epoch),
    "best_validation_macro_f1": float(best_f1),
    "training_history": history,
    "training_seconds": round(time.time() - start, 2),
    "checkpoint": str(MODEL_PATH)
}

RESULT_PATH.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\n========== FACIAL CNN TEST RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Balanced accuracy:", round(balanced, 4))
print("Macro F1:", round(macro_f1, 4))
print("\nConfusion matrix:")
print(matrix)
print("\nClassification report:")
print(classification_report(
    y_true, y_pred,
    target_names=class_names,
    zero_division=0
))
print("\nMODEL SAVED:", MODEL_PATH)
print("RESULTS SAVED:", RESULT_PATH)
print("\nFACIAL CNN TRAINING COMPLETED.")
