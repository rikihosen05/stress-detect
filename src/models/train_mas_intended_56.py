from pathlib import Path
import copy
import random
import time
import warnings

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import spectrogram
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "mas" / "joint_av_dataset"
CSV = DATA / "mas_joint_av_dataset.csv"
OUT = ROOT / "models" / "mas" / "mas_joint_av_cnn_intended_54.pth"

SEED = 42
EPOCHS = 35
BATCH = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 65)
print("INTENDED MAS AUDIOVISUAL CNN TRAINING")
print("=" * 65)
print("Dataset:", DATA)
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

df = pd.read_csv(CSV)
df = df[df["status"].astype(str).str.lower() == "ready"].copy()
df["binary_label"] = df["binary_label"].astype(int)

if len(df) != 54:
    raise RuntimeError(
        f"Expected 56 ready samples, found {len(df)}. "
        "Stopping to avoid training on the wrong dataset."
    )

if set(df["binary_label"].unique()) != {0, 1}:
    raise RuntimeError("Both classes are required.")

print("\nVerified samples:", len(df))
print("Class counts:", df["binary_label"].value_counts().sort_index().to_dict())

def resolve_path(value):
    p = Path(str(value))
    return p if p.is_absolute() else ROOT / p

def load_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Cannot read video: {path}")

    indices = np.linspace(0, max(total - 1, 0), 8).astype(int)
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (64, 64))
        frames.append(frame)

    cap.release()
    arr = np.asarray(frames, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(3, 0, 1, 2)

def load_audio(path):
    sr, audio = wavfile.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype(np.float32)
    peak = np.max(np.abs(audio)) if len(audio) else 0
    if peak > 0:
        audio /= peak

    if len(audio) < 512:
        audio = np.pad(audio, (0, 512 - len(audio)))

    _, _, spec = spectrogram(
        audio,
        fs=sr,
        nperseg=512,
        noverlap=256,
        mode="magnitude"
    )

    spec = np.log1p(spec * 1000).astype(np.float32)
    spec = cv2.resize(spec, (64, 64))
    spec = (spec - spec.mean()) / (spec.std() + 1e-6)

    return torch.from_numpy(spec).unsqueeze(0)

class MASDataset(Dataset):
    def __init__(self, frame):
        self.items = []
        for _, row in frame.iterrows():
            video = resolve_path(row["video_path"])
            audio = resolve_path(row["audio_path"])

            if not video.is_file() or not audio.is_file():
                raise FileNotFoundError(
                    f"Missing sample files: {video} | {audio}"
                )

            self.items.append((
                str(video),
                str(audio),
                float(row["binary_label"])
            ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        video, audio, label = self.items[index]
        return load_video(video), load_audio(audio), torch.tensor(label)

class AudioVisualCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.video_net = nn.Sequential(
            nn.Conv3d(3, 16, 3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
            nn.Flatten()
        )

        self.audio_net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1)
        )

    def forward(self, video, audio):
        v = self.video_net(video)
        a = self.audio_net(audio)
        return self.classifier(torch.cat([v, a], dim=1)).squeeze(1)

# Find a source-video-separated split containing both classes.
groups = df["source_video"].astype(str).values
labels = df["binary_label"].values
splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.25,
    random_state=SEED
)

best = None
best_score = float("inf")

for train_idx, val_idx in splitter.split(df, labels, groups):
    y_train = labels[train_idx]
    y_val = labels[val_idx]

    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
        continue

    val_ratio = float(y_val.mean())
    score = abs(val_ratio - float(labels.mean()))

    if score < best_score:
        best_score = score
        best = (train_idx, val_idx)

if best is None:
    raise RuntimeError(
        "Could not find a source-separated split with both classes."
    )

train_df = df.iloc[best[0]].reset_index(drop=True)
val_df = df.iloc[best[1]].reset_index(drop=True)

train_groups = set(train_df["source_video"].astype(str))
val_groups = set(val_df["source_video"].astype(str))
assert train_groups.isdisjoint(val_groups)

print("\nTraining samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Training labels:", train_df["binary_label"].value_counts().to_dict())
print("Validation labels:", val_df["binary_label"].value_counts().to_dict())
print("Source-video overlap: 0")

train_ds = MASDataset(train_df)
val_ds = MASDataset(val_df)

train_loader = DataLoader(
    train_ds, batch_size=BATCH, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH, shuffle=False, num_workers=0
)

model = AudioVisualCNN().to(DEVICE)

positive = int((train_df["binary_label"] == 1).sum())
negative = int((train_df["binary_label"] == 0).sum())
pos_weight = torch.tensor(
    [negative / max(positive, 1)],
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.0003, weight_decay=0.01
)

best_val_loss = float("inf")
best_state = None
patience = 8
no_improve = 0

print("\nStarting training...\n")
start = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for video, audio, target in train_loader:
        video = video.to(DEVICE)
        audio = audio.to(DEVICE)
        target = target.float().to(DEVICE)

        optimizer.zero_grad()
        logits = model(video, audio)
        loss = criterion(logits, target)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(target)
        train_correct += (
            (torch.sigmoid(logits) >= 0.5) == (target >= 0.5)
        ).sum().item()
        train_total += len(target)

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for video, audio, target in val_loader:
            video = video.to(DEVICE)
            audio = audio.to(DEVICE)
            target = target.float().to(DEVICE)

            logits = model(video, audio)
            loss = criterion(logits, target)

            val_loss += loss.item() * len(target)
            val_correct += (
                (torch.sigmoid(logits) >= 0.5) == (target >= 0.5)
            ).sum().item()
            val_total += len(target)

    train_loss /= max(train_total, 1)
    val_loss /= max(val_total, 1)
    train_acc = 100 * train_correct / max(train_total, 1)
    val_acc = 100 * val_correct / max(val_total, 1)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"train_loss={train_loss:.4f} | "
        f"train_acc={train_acc:.1f}% | "
        f"val_loss={val_loss:.4f} | "
        f"val_acc={val_acc:.1f}%"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0
    else:
        no_improve += 1

    if no_improve >= patience:
        print("Early stopping.")
        break

if best_state is None:
    raise RuntimeError("Training did not produce a checkpoint.")

OUT.parent.mkdir(parents=True, exist_ok=True)

torch.save({
    "model_state_dict": best_state,
    "model_name": "AudioVisualCNN",
    "classes": ["No Stress", "Joint Facial + Prosodic Stress Cue"],
    "input_video_shape": [3, 8, 64, 64],
    "input_audio_shape": [1, 64, 64],
    "training_samples": len(train_df),
    "validation_samples": len(val_df),
    "source_video_split": True,
    "best_validation_loss": best_val_loss,
    "manifest": str(CSV),
    "training_sample_ids": train_df["sample_id"].tolist(),
    "validation_sample_ids": val_df["sample_id"].tolist(),
    "state_dict": best_state
}, OUT)

print("\n" + "=" * 65)
print("INTENDED MAS TRAINING COMPLETED")
print("=" * 65)
print("Checkpoint:", OUT)
print("Samples used:", len(df))
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Best validation loss:", round(best_val_loss, 4))
print("Time (minutes):", round((time.time() - start) / 60, 2))
print("Device:", DEVICE)
print("\nNote: This is a small research dataset. Validation results")
print("are preliminary and do not establish clinical stress accuracy.")
