import os, json, random, warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

class FaceStressCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1), nn.BatchNorm2d(192),
            nn.ReLU(), nn.AdaptiveAvgPool2d((3, 3))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(.4),
            nn.Linear(192*9, 128), nn.ReLU(),
            nn.Dropout(.3), nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def extract_faces(video_path, max_frames=8):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    positions = np.linspace(0, max(0, total-1), min(max_frames, total)).astype(int)
    faces = []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = detector.detectMultiScale(gray, 1.1, 5, minSize=(35, 35))
        if len(found):
            x, y, w, h = max(found, key=lambda z: z[2]*z[3])
            crop = gray[y:y+h, x:x+w]
            crop = cv2.resize(crop, (48, 48))
            faces.append(crop.astype(np.float32)/255.0)
    cap.release()
    return faces

def prepare_data():
    manifest = ROOT / "data/raw/MAS/manifest.csv"
    clips_dir = ROOT / "data/raw/MAS/clips"
    if not manifest.exists():
        raise FileNotFoundError(manifest)

    df = pd.read_csv(manifest).fillna("")
    required = {"video_key", "clip_file", "labels"}
    if not required.issubset(df.columns):
        raise ValueError(f"Manifest needs columns: {required}")

    # Only use clean negative labels and explicit face-stress positives.
    df["labels"] = df["labels"].astype(str).str.lower()
    df["target"] = -1
    df.loc[df["labels"].str.strip().eq("no stress"), "target"] = 0
    df.loc[df["labels"].str.contains("face stress", regex=False), "target"] = 1

    df = df[df["target"] >= 0].copy()
    lookup = {}
    for p in clips_dir.rglob("*.mp4"):
        lookup.setdefault(p.name.lower(), p)

    X, y, groups = [], [], []
    missing, no_face = 0, 0

    for row in df.itertuples(index=False):
        path = lookup.get(str(row.clip_file).lower())
        if path is None:
            missing += 1
            continue
        faces = extract_faces(path)
        if not faces:
            no_face += 1
            continue
        for face in faces:
            X.append(face)
            y.append(int(row.target))
            groups.append(str(row.video_key))

    if len(X) < 20 or len(set(y)) < 2:
        raise RuntimeError(
            f"Insufficient facial data: {len(X)} face frames, "
            f"classes={set(y)}. Available clips={len(lookup)}. "
            "More face-stress-labelled videos are required."
        )

    X = np.asarray(X, dtype=np.float32)[:, None, :, :]
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups)

    print(f"Extracted face frames: {len(X)}")
    print("Class counts (0=no stress, 1=face-stress cue):",
          np.bincount(y, minlength=2))
    print(f"Missing video files: {missing}; videos without detected faces: {no_face}")
    return X, y, groups

class FaceDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X, self.y, self.augment = X, y, augment
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.augment:
            if random.random() < .5:
                x = x[:, :, ::-1].copy()
            if random.random() < .5:
                x = np.clip(x * random.uniform(.85, 1.15), 0, 1)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(self.y[i])


def train():
    X, y, groups = prepare_data()

    # Find a video-grouped train/validation/test split.
    # No video can appear in more than one set.
    best_split = None
    best_score = -1

    for outer_seed in range(500):
        outer = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=outer_seed
        )
        try:
            trainval_idx, test_idx = next(
                outer.split(X, y, groups)
            )
        except ValueError:
            continue

        if len(np.unique(y[test_idx])) != 2:
            continue

        for inner_seed in range(40):
            inner = GroupShuffleSplit(
                n_splits=1, test_size=0.20,
                random_state=inner_seed
            )
            try:
                train_rel, val_rel = next(
                    inner.split(
                        X[trainval_idx],
                        y[trainval_idx],
                        groups[trainval_idx]
                    )
                )
            except ValueError:
                continue

            train_idx = trainval_idx[train_rel]
            val_idx = trainval_idx[val_rel]

            if (len(np.unique(y[train_idx])) != 2 or
                len(np.unique(y[val_idx])) != 2):
                continue

            test_counts = np.bincount(y[test_idx], minlength=2)
            val_counts = np.bincount(y[val_idx], minlength=2)

            # Prefer splits with more examples of the minority class.
            score = (
                min(test_counts) +
                0.5 * min(val_counts) -
                abs(len(test_idx) / len(y) - 0.20) * 10
            )

            if score > best_score:
                best_score = score
                best_split = (train_idx, val_idx, test_idx)

    if best_split is None:
        raise RuntimeError(
            "Could not create train/validation/test sets containing "
            "both classes while keeping videos separate. "
            "The MAS face-stress annotations are too sparse or "
            "concentrated in too few videos. Do not use a frame-level "
            "random split to hide this limitation."
        )

    tr, va, te = best_split

    print("\nVIDEO-GROUPED DATA SPLIT")
    for name, idx in [("Train", tr), ("Validation", va), ("Test", te)]:
        print(
            f"{name}: {len(idx)} frames | "
            f"class counts={np.bincount(y[idx], minlength=2)} | "
            f"videos={len(np.unique(groups[idx]))}"
        )

    # Verify there is absolutely no video overlap.
    train_groups = set(groups[tr])
    val_groups = set(groups[va])
    test_groups = set(groups[te])

    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)

    train_ds = FaceDataset(X[tr], y[tr], True)
    val_ds = FaceDataset(X[va], y[va], False)
    test_ds = FaceDataset(X[te], y[te], False)

    counts = np.bincount(y[tr], minlength=2)
    weights = torch.tensor(
        len(tr) / (2 * np.maximum(counts, 1)),
        dtype=torch.float32, device=DEVICE
    )

    model = FaceStressCNN().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0005, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss(weight=weights)

    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_ds, batch_size=64, shuffle=False, num_workers=0
    )

    best_f1 = -1
    best_state = None
    patience, stale = 10, 0

    # Use validation only for model selection and early stopping.
    for epoch in range(1, 61):
        model.train()
        losses = []

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.long().to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        val_actual, val_predicted = [], []

        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb.to(DEVICE)).argmax(1).cpu().numpy()
                val_actual.extend(yb.numpy())
                val_predicted.extend(pred)

        val_f1 = f1_score(
            val_actual, val_predicted,
            average="macro", zero_division=0
        )

        print(
            f"Epoch {epoch:02d}/60 | "
            f"loss={np.mean(losses):.4f} | "
            f"validation macro-F1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            stale = 0
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                print("Early stopping based on validation score.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    # Final test is evaluated once, after model selection.
    actual, predicted = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            predicted.extend(
                model(xb.to(DEVICE)).argmax(1).cpu().numpy()
            )
            actual.extend(yb.numpy())

    accuracy = accuracy_score(actual, predicted)
    balanced = balanced_accuracy_score(actual, predicted)
    macro = f1_score(
        actual, predicted, average="macro", zero_division=0
    )

    metrics = {
        "dataset": "MAS",
        "task": "binary face-stress-cue classification",
        "frames": int(len(X)),
        "train_frames": int(len(tr)),
        "validation_frames": int(len(va)),
        "test_frames": int(len(te)),
        "train_class_counts": np.bincount(y[tr], minlength=2).tolist(),
        "validation_class_counts": np.bincount(y[va], minlength=2).tolist(),
        "test_class_counts": np.bincount(y[te], minlength=2).tolist(),
        "train_videos": len(train_groups),
        "validation_videos": len(val_groups),
        "test_videos": len(test_groups),
        "split": "disjoint video_key groups; validation-based early stopping",
        "validation_macro_f1": float(best_f1),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced),
        "macro_f1": float(macro),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).tolist(),
        "warning": (
            "MAS weak annotations; face-stress cue is not verified "
            "psychological stress. Small and imbalanced dataset."
        )
    }

    out = ROOT / "models/external/mas_facial_stress_cnn.pth"
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_shape": [1, 48, 48],
        "classes": ["No Stress", "Face Stress Cue"],
        "label_type": "MAS weak audiovisual annotation",
        "metrics": metrics
    }, out)

    dest = ROOT / "results/external_models/mas_facial_metrics.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(metrics, indent=2))

    print("\nFINAL FACIAL CNN TEST RESULTS")
    print(json.dumps(metrics, indent=2))
    print("\nSaved model:", out)
    print("Saved metrics:", dest)

if __name__ == "__main__":
    print("Facial CNN training device:", DEVICE)
    train()
