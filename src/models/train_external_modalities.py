import os, json, random, copy
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "results" / "external_models"
MODELS = ROOT / "models" / "external"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

CLASSES = ["No Stress", "Low Stress", "High Stress"]


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


# ---------------------------------------------------------
# FACIAL CNN: FER2013 EMOTION RECOGNITION
# ---------------------------------------------------------

class FacialCNN(nn.Module):
    def __init__(self, classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_fer():
    csv_files = list(RAW.rglob("fer2013.csv"))
    if csv_files:
        df = pd.read_csv(csv_files[0])
        if not {"emotion", "pixels"}.issubset(df.columns):
            raise RuntimeError("FER2013 CSV lacks emotion/pixels columns.")

        images, labels = [], []
        for _, row in df.iterrows():
            try:
                pixels = np.fromstring(str(row["pixels"]), sep=" ")
                if pixels.size != 48 * 48:
                    continue
                images.append(pixels.reshape(48, 48))
                labels.append(int(row["emotion"]))
            except Exception:
                continue

        return np.asarray(images, dtype=np.uint8), np.asarray(labels)

    # Also supports image folders with one directory per emotion.
    candidates = [
        p for p in RAW.rglob("*")
        if p.is_dir() and p.name.lower() in {
            "angry", "disgust", "fear", "happy",
            "sad", "surprise", "neutral"
        }
    ]

    if not candidates:
        raise FileNotFoundError(
            "FER2013 not found. Expected fer2013.csv or emotion-class folders under data/raw/FER2013."
        )

    names = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    images, labels = [], []

    for folder in candidates:
        label = names.index(folder.name.lower())
        for file in folder.rglob("*"):
            if file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                im = Image.open(file).convert("L").resize((48, 48))
                images.append(np.asarray(im))
                labels.append(label)
            except Exception:
                pass

    return np.asarray(images, dtype=np.uint8), np.asarray(labels)


def train_face():
    print("\n========== FACIAL CNN: FER2013 ==========")
    X, y = load_fer()
    print("Images:", len(y), "Classes:", Counter(y.tolist()))

    if len(y) < 100:
        raise RuntimeError("Too few FER2013 images to train a useful CNN.")

    X = X.astype(np.float32) / 255.0
    X = X[:, None, :, :]

    x_train, x_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    train_x = torch.tensor(x_train, dtype=torch.float32)
    train_y = torch.tensor(y_train, dtype=torch.long)
    val_x = torch.tensor(x_val, dtype=torch.float32, device=DEVICE)

    counts = np.bincount(y_train, minlength=7)
    weights = len(y_train) / (7 * np.maximum(counts, 1))
    weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=64, shuffle=True
    )

    model = FacialCNN(7).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0005, weight_decay=0.0001
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=4, factor=0.5
    )

    best_f1, best_state, stale = -1, None, 0

    for epoch in range(40):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(val_x)
            pred = logits.argmax(1).cpu().numpy()

        score = f1_score(y_val, pred, average="macro", zero_division=0)
        scheduler.step(1.0 - score)

        if score > best_f1:
            best_f1 = score
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/40 | validation macro-F1: {score:.4f}")

        if stale >= 9:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(val_x).argmax(1).cpu().numpy()

    metrics = {
        "dataset": "FER2013",
        "task": "facial emotion recognition, not stress classification",
        "images": int(len(y)),
        "validation_accuracy": float(accuracy_score(y_val, pred)),
        "validation_macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_val, pred, output_dict=True, zero_division=0
        ),
        "emotion_classes": [
            "Angry", "Disgust", "Fear", "Happy",
            "Sad", "Surprise", "Neutral"
        ]
    }

    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        },
        "classes": metrics["emotion_classes"],
        "input_shape": [1, 48, 48],
        "dataset": "FER2013"
    }, MODELS / "fer2013_facial_cnn.pth")

    save_json(OUT / "facial_metrics.json", metrics)
    print("Facial validation accuracy:", round(metrics["validation_accuracy"] * 100, 2), "%")


# ---------------------------------------------------------
# VOICE CNN: CO-LIVE STRESS CLASSIFICATION
# ---------------------------------------------------------

class VoiceCNN(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1))


def find_voice_table():
    candidates = []
    for file in PROCESSED.rglob("*.csv"):
        try:
            df = pd.read_csv(file)
            cols = {str(c).lower().strip() for c in df.columns}
            has_label = bool(cols & {
                "stress_class", "stress", "label", "stress_score",
                "original_stress_score", "stress_level"
            })
            if has_label:
                candidates.append((file, df))
        except Exception:
            pass

    if not candidates:
        raise FileNotFoundError(
            "No processed CoLive CSV with a stress label column found under data/processed."
        )

    # Prefer the largest table with an explicit stress class.
    candidates.sort(
        key=lambda item: (
            "stress_class" in [str(c).lower() for c in item[1].columns],
            len(item[1])
        ),
        reverse=True
    )
    return candidates[0]


def map_stress(value):
    if pd.isna(value):
        return None
    s = str(value).strip().lower()

    mappings = {
        "no stress": 0, "non-stress": 0, "relaxed": 0,
        "low stress": 1, "moderate": 1, "medium": 1,
        "high stress": 2, "stressed": 2, "high": 2
    }
    if s in mappings:
        return mappings[s]

    try:
        v = float(s)
        if v <= 1:
            return 0
        if v <= 3:
            return 1
        return 2
    except Exception:
        return None


def train_voice():
    print("\n========== VOICE CNN: COLIVE ==========")
    file, df = find_voice_table()
    print("Using:", file)
    print("Rows:", len(df))

    lower = {str(c).lower().strip(): c for c in df.columns}

    label_col = next(
        (lower[k] for k in [
            "stress_class_name", "stress_class", "stress", "label",
            "stress_score", "original_stress_score", "stress_level"
        ] if k in lower),
        None
    )

    participant_col = next(
        (lower[k] for k in [
            "participant_id", "participant", "subject_id",
            "subject", "speaker_id", "speaker"
        ] if k in lower),
        None
    )

    if label_col is None:
        raise RuntimeError("No voice stress label column found.")

    y = df[label_col].apply(map_stress)
    valid = y.notna()
    df = df.loc[valid].copy()
    y = y.loc[valid].astype(int).to_numpy()

    excluded = {
        label_col,
        participant_col,
        lower.get("stress"),
        lower.get("stress_class"),
        lower.get("stress_class_name"),
        lower.get("paid_score"),
        lower.get("split"),
        lower.get("session_id"),
        lower.get("file"),
        lower.get("filename"),
        lower.get("recording_id")
    }
    excluded = {x for x in excluded if x is not None}

    numeric = df.select_dtypes(include=[np.number])
    numeric = numeric.drop(
        columns=[c for c in excluded if c in numeric.columns],
        errors="ignore"
    )

    if numeric.shape[1] < 3:
        raise RuntimeError(
            "CoLive table has fewer than three usable numeric voice features. "
            "Use the existing prepared CoLive feature table."
        )

    X = numeric.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).to_numpy(dtype=np.float32)

    if len(y) < 30:
        raise RuntimeError("Too few labelled CoLive rows for model training.")

    groups = None
    if participant_col is not None:
        candidate_groups = df[participant_col].astype(str).to_numpy()
        # A usable grouping column must contain repeated IDs.
        if len(np.unique(candidate_groups)) < len(candidate_groups):
            groups = candidate_groups

    # Use grouped splitting only when identifiers actually repeat.
    if groups is not None and len(np.unique(groups)) >= 2:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=SEED
        )
        train_idx, val_idx = next(splitter.split(X, y, groups))
        split_type = "group-disjoint; repeated identifiers"
    else:
        train_idx, val_idx = train_test_split(
            np.arange(len(y)),
            test_size=0.20,
            random_state=SEED,
            stratify=y
        )
        split_type = "stratified row split; no repeated participant IDs"

    scaler = StandardScaler()
    x_train = scaler.fit_transform(X[train_idx]).astype(np.float32)
    x_val = scaler.transform(X[val_idx]).astype(np.float32)

    y_train, y_val = y[train_idx], y[val_idx]

    counts = np.bincount(y_train, minlength=3)
    weights = len(y_train) / (3 * np.maximum(counts, 1))
    weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(x_train),
            torch.tensor(y_train, dtype=torch.long)
        ),
        batch_size=32,
        shuffle=True
    )

    model = VoiceCNN(X.shape[1]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0005, weight_decay=0.01
    )

    vx = torch.tensor(x_val, dtype=torch.float32, device=DEVICE)
    best_f1, best_state, stale = -1, None, 0

    for epoch in range(150):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(vx).argmax(1).cpu().numpy()

        score = f1_score(y_val, pred, average="macro", zero_division=0)

        if score > best_f1:
            best_f1 = score
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if (epoch + 1) % 15 == 0:
            print(f"Epoch {epoch+1}/150 | validation macro-F1: {score:.4f}")

        if stale >= 20:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(vx).argmax(1).cpu().numpy()

    metrics = {
        "dataset": str(file.relative_to(ROOT)),
        "task": "three-class voice stress classification",
        "split": split_type,
        "rows": int(len(y)),
        "features": int(X.shape[1]),
        "train_class_counts": np.bincount(y_train, minlength=3).tolist(),
        "validation_class_counts": np.bincount(y_val, minlength=3).tolist(),
        "validation_accuracy": float(accuracy_score(y_val, pred)),
        "validation_balanced_accuracy": float(balanced_accuracy_score(y_val, pred)),
        "validation_macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_val, pred, labels=[0,1,2], target_names=CLASSES,
            output_dict=True, zero_division=0
        )
    }

    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        },
        "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
        "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
        "num_features": int(X.shape[1]),
        "classes": CLASSES,
        "dataset": "CoLive"
    }, MODELS / "colive_voice_cnn_external.pth")

    save_json(OUT / "voice_metrics.json", metrics)
    print("Voice validation accuracy:", round(metrics["validation_accuracy"] * 100, 2), "%")
    print("Voice balanced accuracy:", round(metrics["validation_balanced_accuracy"] * 100, 2), "%")
    print("Voice macro-F1:", round(metrics["validation_macro_f1"] * 100, 2), "%")


if __name__ == "__main__":
    print("External modality training device:", DEVICE)
    train_face()
    train_voice()
    print("\nExternal model training completed.")
    print("New models saved under models/external/")
    print("Existing production checkpoints were not overwritten.")
