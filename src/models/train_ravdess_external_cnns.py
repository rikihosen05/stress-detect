from pathlib import Path
import re, zipfile, json, urllib.request, time, warnings
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/ravdess_external"
AUDIO_DIR = RAW / "audio"
FACE_DIR = RAW / "facial"
OUT = ROOT / "results/external_models/ravdess"
MODELS = ROOT / "models/external"
for p in [AUDIO_DIR, FACE_DIR, OUT, MODELS]:
    p.mkdir(parents=True, exist_ok=True)

AUDIO_URL = 'https://zenodo.org/records/11063852/files/Audio_Speech_Actors_01-24_16k.zip?download=1'
FACE_URL = "https://zenodo.org/api/records/3255102/files/FacialTracking_Actors_01-24.zip/content"
AUDIO_ZIP = RAW / "Audio_Speech_Actors_01-24.zip"
FACE_ZIP = RAW / "FacialTracking_Actors_01-24.zip"


def download(url, path):
    import os
    import subprocess
    import zipfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 10_000_000:
        if zipfile.is_zipfile(path):
            print("Already downloaded:", path.name)
            return

    tmp = path.with_suffix(path.suffix + ".part")

    urls = [url]
    if path.name.startswith("Audio_Speech_Actors"):
        urls = [
            "https://huggingface.co/Dongchao/detect_dataset/resolve/main/Audio_Speech_Actors_01-24.zip",
            "https://zenodo.org/records/11063852/files/Audio_Speech_Actors_01-24_16k.zip?download=1",
            "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1",
        ]

    errors = []
    for candidate in urls:
        try:
            if tmp.exists():
                tmp.unlink()

            print("\\nTrying download:", candidate, flush=True)

            result = subprocess.run([
                "curl.exe", "-fL",
                "--retry", "3",
                "--retry-all-errors",
                "--connect-timeout", "30",
                "--max-time", "1800",
                "-A", "Mozilla/5.0",
                "-o", str(tmp),
                candidate
            ], check=False)

            if result.returncode != 0:
                raise RuntimeError("curl exit code: " + str(result.returncode))

            if not tmp.exists() or tmp.stat().st_size < 1_000_000:
                raise RuntimeError("Downloaded file is too small.")

            if not zipfile.is_zipfile(tmp):
                raise RuntimeError("Downloaded file is not a valid ZIP.")

            os.replace(tmp, path)
            print("\\nVerified download:", path, flush=True)
            return

        except Exception as e:
            errors.append(candidate + " -> " + str(e))
            print("Download source failed:", str(e), flush=True)

    if tmp.exists():
        tmp.unlink()

    raise RuntimeError("All download sources failed:\\n" + "\\n".join(errors))


def extract(zip_path, target):
    marker = target / ".extracted"
    if marker.exists():
        print("Already extracted:", target)
        return
    print("\nExtracting:", zip_path.name)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(target)
    marker.touch()

download(AUDIO_URL, AUDIO_ZIP)
download(FACE_URL, FACE_ZIP)
extract(AUDIO_ZIP, AUDIO_DIR)
extract(FACE_ZIP, FACE_DIR)

# RAVDESS emotion IDs are mapped to three broad expression groups:
# neutral/calm=0, happy/surprised=1, sad/angry/fearful/disgust=2.
# These are expression labels, not measured psychological stress labels.
def label_from_name(name):
    parts = Path(name).stem.split("-")
    if len(parts) != 7:
        return None
    emotion = int(parts[2])
    if emotion in (1, 2):
        return 0
    if emotion in (3, 8):
        return 1
    if emotion in (4, 5, 6, 7):
        return 2
    return None

def actor_from_name(name):
    try:
        return int(Path(name).stem.split("-")[-1])
    except Exception:
        return None

# Actor-disjoint split: 16 train actors, 4 validation actors, 4 test actors.
def split_for_actor(actor):
    if actor <= 16:
        return "train"
    if actor <= 20:
        return "val"
    return "test"

# ---------------- AUDIO DATASET ----------------
print("\n========== PREPARING VOCAL DATA ==========")
try:
    import librosa
except Exception as e:
    raise RuntimeError("librosa is required in the project virtual environment: " + str(e))

audio_files = list(AUDIO_DIR.rglob("*.wav"))
audio_samples = []
for i, f in enumerate(audio_files):
    parts = f.stem.split("-")
    if len(parts) != 7 or parts[0] != "03" or parts[1] != "01":
        continue
    label = label_from_name(f.name)
    actor = actor_from_name(f.name)
    if label is None or actor is None:
        continue
    try:
        signal, sr = librosa.load(f, sr=22050, mono=True, duration=3.5)
        if len(signal) < 2048:
            continue
        mel = librosa.feature.melspectrogram(
            y=signal, sr=sr, n_fft=1024, hop_length=256,
            n_mels=64, fmin=50, fmax=8000
        )
        mel = librosa.power_to_db(mel, ref=np.max)
        frames = 160
        if mel.shape[1] < frames:
            mel = np.pad(mel, ((0,0),(0,frames-mel.shape[1])), mode="constant")
        else:
            mel = mel[:, :frames]
        audio_samples.append((mel.astype(np.float32), label, actor))
    except Exception as e:
        print("Skipped audio:", f.name, str(e)[:100])
    if (i + 1) % 200 == 0:
        print("Audio files scanned:", i + 1, "/", len(audio_files))

if len(audio_samples) < 500:
    raise RuntimeError(f"Too few RAVDESS audio samples extracted: {len(audio_samples)}")

# ---------------- FACIAL DATASET ----------------
print("\n========== PREPARING FACIAL DATA ==========")
face_files = list(FACE_DIR.rglob("*.csv"))
face_samples = []

def find_face_columns(columns):
    cols = []
    for c in columns:
        name = str(c).strip()
        if re.fullmatch(r"AU\d+_r", name) or re.fullmatch(r"AU\d+_c", name):
            cols.append(name)
    for name in ["gaze_angle_x", "gaze_angle_y", "pose_Rx", "pose_Ry", "pose_Rz"]:
        if name in columns:
            cols.append(name)
    return list(dict.fromkeys(cols))

for i, f in enumerate(face_files):
    parts = f.stem.split("-")
    # Full audio-video speech recordings only.
    if len(parts) != 7 or parts[0] != "01" or parts[1] != "01":
        continue
    label = label_from_name(f.name)
    actor = actor_from_name(f.name)
    if label is None or actor is None:
        continue
    try:
        df = pd.read_csv(f, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        cols = find_face_columns(df.columns)
        if len(cols) < 10:
            continue
        if "confidence" in df.columns:
            conf = pd.to_numeric(df["confidence"], errors="coerce").fillna(0)
            df = df.loc[conf >= 0.70]
        values = df[cols].apply(pd.to_numeric, errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)
        values = values.interpolate(limit_direction="both").fillna(0)
        arr = values.to_numpy(dtype=np.float32)
        if arr.shape[0] < 4:
            continue
        # Resample each recording into a fixed 64-frame facial sequence.
        positions = np.linspace(0, arr.shape[0]-1, 64)
        lo = np.floor(positions).astype(int)
        hi = np.ceil(positions).astype(int)
        frac = (positions-lo)[:, None]
        seq = arr[lo] * (1-frac) + arr[hi] * frac
        face_samples.append((seq.T.astype(np.float32), label, actor, cols))
    except Exception as e:
        print("Skipped facial file:", f.name, str(e)[:100])
    if (i + 1) % 300 == 0:
        print("Facial files scanned:", i + 1, "/", len(face_files))

if len(face_samples) < 500:
    raise RuntimeError(f"Too few facial samples extracted: {len(face_samples)}")

# ---------------- TRAINING UTILITIES ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nTraining device:", device)
torch.manual_seed(42)
np.random.seed(42)

def prepare_splits(samples):
    splits = {"train": [], "val": [], "test": []}
    for sample in samples:
        x, y, actor = sample[:3]
        splits[split_for_actor(actor)].append((x, y, actor))
    for k in splits:
        if not splits[k]:
            raise RuntimeError("Empty " + k + " split")
    return splits

class ArrayDataset(Dataset):
    def __init__(self, items, mean=None, std=None, audio=False):
        self.x = np.stack([v[0] for v in items]).astype(np.float32)
        self.y = np.array([v[1] for v in items], dtype=np.int64)
        self.audio = audio
        if mean is None:
            axes = (0, 2) if audio else (0, 2)
            self.mean = self.x.mean(axis=axes, keepdims=True)
            self.std = self.x.std(axis=axes, keepdims=True) + 1e-5
        else:
            self.mean, self.std = mean, std
        self.x = (self.x - self.mean) / self.std
        self.x = np.clip(self.x, -6, 6)
        if audio:
            self.x = self.x[:, None, :, :]
        else:
            # Facial arrays already have channels x time.
            pass
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return torch.tensor(self.x[idx]), torch.tensor(self.y[idx])

class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(.15),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(.20),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten()
        )
        self.head = nn.Sequential(
            nn.Linear(128*4*4, 128), nn.ReLU(), nn.Dropout(.35),
            nn.Linear(128, 3)
        )
    def forward(self, x):
        return self.head(self.features(x))

class FacialCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Dropout(.15),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(.2),
            nn.Conv1d(128, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(.35),
            nn.Linear(128, 3)
        )
    def forward(self, x):
        return self.net(x)

def fit_model(name, splits, model, audio, output_path):
    train_items = splits["train"]
    val_items = splits["val"]
    test_items = splits["test"]

    train_ds = ArrayDataset(train_items, audio=audio)
    val_ds = ArrayDataset(val_items, train_ds.mean, train_ds.std, audio=audio)
    test_ds = ArrayDataset(test_items, train_ds.mean, train_ds.std, audio=audio)

    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    counts = np.bincount(train_ds.y, minlength=3)
    weights = len(train_ds.y) / (3 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=4
    )

    best_f1 = -1
    best_state = None
    stale = 0

    def evaluate(loader):
        model.eval()
        actual, predicted = [], []
        with torch.no_grad():
            for xb, yb in loader:
                logits = model(xb.to(device))
                predicted.extend(logits.argmax(1).cpu().numpy())
                actual.extend(yb.numpy())
        return np.asarray(actual), np.asarray(predicted)

    print(f"\n========== TRAINING {name} ==========")
    for epoch in range(1, 61):
        model.train()
        losses = []
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(loss.item())

        va, vp = evaluate(val_dl)
        val_f1 = f1_score(va, vp, average="macro", zero_division=0)
        scheduler.step(val_f1)

        if epoch == 1 or epoch % 5 == 0:
            print(f"{name} | epoch {epoch:02d} | loss {np.mean(losses):.4f} | val macro-F1 {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= 12:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError("No best model state produced for " + name)

    model.load_state_dict(best_state)
    ta, tp = evaluate(test_dl)
    report = classification_report(
        ta, tp, labels=[0,1,2],
        target_names=["Neutral-Calm", "Positive-HighArousal", "Negative-HighArousal"],
        output_dict=True, zero_division=0
    )
    metrics = {
        "dataset": "RAVDESS",
        "model": name,
        "task": "three-class emotional-expression proxy classification",
        "split": "actor-disjoint: actors 01-16 train, 17-20 validation, 21-24 test",
        "train_samples": len(train_ds),
        "validation_samples": len(val_ds),
        "test_samples": len(test_ds),
        "train_class_counts": np.bincount(train_ds.y, minlength=3).tolist(),
        "test_accuracy": float(accuracy_score(ta, tp)),
        "test_balanced_accuracy": float(balanced_accuracy_score(ta, tp)),
        "test_macro_f1": float(f1_score(ta, tp, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(ta, tp, labels=[0,1,2]).tolist(),
        "classification_report": report
    }

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_mean": train_ds.mean,
        "input_std": train_ds.std,
        "class_names": ["Neutral-Calm", "Positive-HighArousal", "Negative-HighArousal"],
        "metrics": metrics
    }, output_path)

    print("\n", name, "HELD-OUT TEST")
    print("Accuracy:", round(metrics["test_accuracy"]*100, 2), "%")
    print("Balanced accuracy:", round(metrics["test_balanced_accuracy"]*100, 2), "%")
    print("Macro-F1:", round(metrics["test_macro_f1"]*100, 2), "%")
    print(classification_report(
        ta, tp, labels=[0,1,2],
        target_names=["Neutral-Calm", "Positive-HighArousal", "Negative-HighArousal"],
        zero_division=0
    ))
    return metrics

audio_splits = prepare_splits(audio_samples)
audio_model = AudioCNN()
audio_metrics = fit_model(
    "RAVDESS Vocal CNN",
    audio_splits,
    audio_model,
    True,
    MODELS / "ravdess_vocal_emotion_cnn.pth"
)

face_splits = prepare_splits(face_samples)
face_channels = face_samples[0][0].shape[0]
face_model = FacialCNN(face_channels)
face_metrics = fit_model(
    "RAVDESS Facial CNN",
    face_splits,
    face_model,
    False,
    MODELS / "ravdess_facial_emotion_cnn.pth"
)

summary = {
    "dataset": "RAVDESS",
    "vocal": audio_metrics,
    "facial": face_metrics,
    "class_mapping": {
        "0": "Neutral / Calm",
        "1": "Happy / Surprised",
        "2": "Sad / Angry / Fearful / Disgust"
    },
    "note": "RAVDESS provides acted emotion labels, not direct psychological stress labels."
}
(OUT / "ravdess_training_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\n========== BOTH TRAINING RUNS COMPLETED ==========")
print("Vocal checkpoint:", MODELS / "ravdess_vocal_emotion_cnn.pth")
print("Facial checkpoint:", MODELS / "ravdess_facial_emotion_cnn.pth")
print("Metrics:", OUT / "ravdess_training_results.json")
