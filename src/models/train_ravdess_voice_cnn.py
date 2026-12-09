from pathlib import Path
import zipfile, json, time, random, warnings
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/ravdess_external"
ZIP = RAW / "Audio_Speech_Actors_01-24.zip"
AUDIO_DIR = RAW / "audio"

MODEL_DIR = ROOT / "models/external"
RESULT_DIR = ROOT / "results/external_models/ravdess"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "ravdess_voice_cnn.pth"
RESULT_PATH = RESULT_DIR / "ravdess_voice_results.json"
FEATURE_PATH = RAW / "ravdess_voice_features.npz"

SEED = 42
SAMPLE_RATE = 16000
N_MELS = 64
MAX_FRAMES = 160
BATCH_SIZE = 16
EPOCHS = 45
PATIENCE = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", device)

if not ZIP.exists():
    raise FileNotFoundError(f"Audio ZIP not found: {ZIP}")

# Extract audio only when necessary.
wav_files = list(AUDIO_DIR.rglob("*.wav")) if AUDIO_DIR.exists() else []

if len(wav_files) < 100:
    print("\nExtracting RAVDESS audio ZIP...")
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(AUDIO_DIR)
    wav_files = list(AUDIO_DIR.rglob("*.wav"))

print("Audio recordings found:", len(wav_files))

if len(wav_files) < 500:
    raise RuntimeError("Insufficient RAVDESS audio recordings.")

# RAVDESS emotion code -> project class
# 01 neutral, 02 calm -> No Stress
# 03 happy, 08 surprised -> Low Stress
# 04 sad, 05 angry, 06 fearful, 07 disgust -> High Stress
emotion_map = {
    "01": 0, "02": 0,
    "03": 1, "08": 1,
    "04": 2, "05": 2, "06": 2, "07": 2
}

class_names = ["No Stress", "Low Stress", "High Stress"]

def extract_mel(path):
    audio, sr = librosa.load(
        path, sr=SAMPLE_RATE, mono=True
    )

    if len(audio) < SAMPLE_RATE // 2:
        return None

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=160,
        n_mels=N_MELS,
        fmin=40,
        fmax=7600,
        power=2.0
    )

    mel = librosa.power_to_db(mel, ref=np.max)
    mel = np.clip(mel, -80, 0)
    mel = (mel + 80.0) / 80.0

    if mel.shape[1] < MAX_FRAMES:
        mel = np.pad(
            mel,
            ((0, 0), (0, MAX_FRAMES - mel.shape[1])),
            mode="constant"
        )
    else:
        start = (mel.shape[1] - MAX_FRAMES) // 2
        mel = mel[:, start:start + MAX_FRAMES]

    return mel.astype(np.float32)

features, labels, actors = [], [], []
failed = 0

if FEATURE_PATH.exists():
    print("\nLoading previously extracted audio features...")
    cached = np.load(FEATURE_PATH)
    X = cached["X"]
    y = cached["y"]
    actor_ids = cached["actors"]
else:
    print("\nExtracting mel spectrograms from RAVDESS...")
    for i, path in enumerate(wav_files, 1):
        parts = path.stem.split("-")

        if len(parts) != 7:
            continue

        modality, channel, emotion, intensity, statement, repetition, actor = parts

        # Speech recordings, not song recordings.
        if modality != "03" or channel != "01":
            continue

        if emotion not in emotion_map:
            continue

        try:
            mel = extract_mel(str(path))
            if mel is None:
                failed += 1
                continue

            features.append(mel)
            labels.append(emotion_map[emotion])
            actors.append(int(actor))

        except Exception as exc:
            failed += 1
            print("Skipped:", path.name, str(exc)[:120])

        if i % 100 == 0:
            print(
                f"Processed {i}/{len(wav_files)} | "
                f"usable recordings: {len(features)}"
            )

    if len(features) < 500:
        raise RuntimeError(
            f"Only {len(features)} usable recordings. "
            "At least 500 are required."
        )

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    actor_ids = np.asarray(actors, dtype=np.int64)

    np.savez_compressed(
        FEATURE_PATH,
        X=X,
        y=y,
        actors=actor_ids
    )

    print("Feature cache saved:", FEATURE_PATH)

print("\nFeature shape:", X.shape)
print("Label distribution:", np.bincount(y, minlength=3))
print("Failed/skipped recordings:", failed)

# Actor-disjoint split: actors 1-16 train, 17-20 validation,
# 21-24 test. This avoids putting the same actor in multiple sets.
train_idx = np.where(actor_ids <= 16)[0]
val_idx = np.where((actor_ids >= 17) & (actor_ids <= 20))[0]
test_idx = np.where(actor_ids >= 21)[0]

if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
    raise RuntimeError("Actor-based split produced an empty set.")

for split_name, idx in [
    ("Train", train_idx),
    ("Validation", val_idx),
    ("Test", test_idx)
]:
    print(
        f"{split_name}: {len(idx)} recordings | "
        f"class counts {np.bincount(y[idx], minlength=3)}"
    )

class VoiceDataset(Dataset):
    def __init__(self, X, y, indices, training=False):
        self.X = X
        self.y = y
        self.indices = indices
        self.training = training

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x = torch.from_numpy(self.X[idx].copy()).unsqueeze(0)

        if self.training:
            # Small spectrogram masking augmentation.
            if random.random() < 0.35:
                width = random.randint(2, 8)
                start = random.randint(0, N_MELS - width)
                x[:, start:start + width, :] = 0

            if random.random() < 0.35:
                width = random.randint(4, 16)
                start = random.randint(0, MAX_FRAMES - width)
                x[:, :, start:start + width] = 0

        return x, torch.tensor(int(self.y[idx]), dtype=torch.long)


train_loader = DataLoader(
    VoiceDataset(X, y, train_idx, True),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    VoiceDataset(X, y, val_idx),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    VoiceDataset(X, y, test_idx),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)


class VoiceCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 192, 3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.45),
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(96, 3)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = VoiceCNN().to(device)

counts = np.bincount(y[train_idx], minlength=3)
weights = len(train_idx) / (3.0 * np.maximum(counts, 1))
class_weights = torch.tensor(
    weights, dtype=torch.float32, device=device
)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.0005, weight_decay=0.0005
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3
)

def evaluate(loader):
    model.eval()
    true, pred = [], []
    total_loss = 0.0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)

            total_loss += loss.item() * len(yb)
            pred.extend(logits.argmax(1).cpu().numpy())
            true.extend(yb.cpu().numpy())

    return (
        total_loss / max(len(true), 1),
        np.asarray(true),
        np.asarray(pred)
    )


best_f1 = -1
best_epoch = 0
bad_epochs = 0
history = []
start_time = time.time()

print("\n========== VOICE CNN TRAINING ==========\n")

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for xb, yb in train_loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 2.0
        )

        optimizer.step()

        total_loss += loss.item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        total += len(yb)

    val_loss, val_true, val_pred = evaluate(val_loader)

    val_acc = accuracy_score(val_true, val_pred)
    val_f1 = f1_score(
        val_true, val_pred, average="macro", zero_division=0
    )

    scheduler.step(val_f1)

    train_loss = total_loss / max(total, 1)
    train_acc = correct / max(total, 1)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "validation_loss": val_loss,
        "validation_accuracy": val_acc,
        "validation_macro_f1": val_f1
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss {train_loss:.4f} | "
        f"Train Acc {train_acc:.4f} | "
        f"Val Acc {val_acc:.4f} | "
        f"Val Macro-F1 {val_f1:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_epoch = epoch
        bad_epochs = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "sample_rate": SAMPLE_RATE,
            "n_mels": N_MELS,
            "max_frames": MAX_FRAMES,
            "architecture": "VoiceCNN-2D",
            "feature_type": "log_mel_spectrogram"
        }, MODEL_PATH)
    else:
        bad_epochs += 1

    if bad_epochs >= PATIENCE:
        print("\nEarly stopping.")
        break

print("\nLoading best checkpoint...")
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

matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

report = classification_report(
    y_true, y_pred,
    labels=[0, 1, 2],
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

results = {
    "model": "RAVDESS Voice CNN",
    "dataset": "RAVDESS Speech",
    "samples": int(len(y)),
    "train_samples": int(len(train_idx)),
    "validation_samples": int(len(val_idx)),
    "test_samples": int(len(test_idx)),
    "split_method": "Actor-disjoint: train 1-16, validation 17-20, test 21-24",
    "class_names": class_names,
    "test_accuracy": float(accuracy),
    "test_balanced_accuracy": float(balanced),
    "test_macro_f1": float(macro_f1),
    "test_loss": float(test_loss),
    "confusion_matrix": matrix.tolist(),
    "classification_report": report,
    "best_epoch": int(best_epoch),
    "best_validation_macro_f1": float(best_f1),
    "training_history": history,
    "training_seconds": round(time.time() - start_time, 2),
    "checkpoint": str(MODEL_PATH)
}

RESULT_PATH.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\n========== VOICE CNN TEST RESULTS ==========")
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
print("\nVOICE CNN TRAINING COMPLETED.")
