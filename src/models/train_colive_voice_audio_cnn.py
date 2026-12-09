from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/colive_voice/colive_voice_merged.csv"
OUT = ROOT / "results/external_models"
MODEL = ROOT / "models/external/colive_voice_audio_only_cnn.pth"

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

df = pd.read_csv(DATA)
target = df["stress_class_name"].astype(str).str.strip()
valid = target.isin(["No Stress", "Low Stress", "High Stress"])

prefixes = ("prosody_", "phonation_", "articulation_", "phonological_")
columns = [c for c in df.columns if str(c).lower().startswith(prefixes)]

Xdf = df.loc[valid, columns].apply(pd.to_numeric, errors="coerce")
Xdf = Xdf.replace([np.inf, -np.inf], np.nan)
columns = [c for c in Xdf if Xdf[c].notna().any() and Xdf[c].nunique(dropna=True) > 1]
Xdf = Xdf[columns]

labels = {"No Stress": 0, "Low Stress": 1, "High Stress": 2}
y = target.loc[valid].map(labels).to_numpy(dtype=np.int64)
X = Xdf.to_numpy(dtype=np.float32)

print("Samples:", len(y), "Acoustic features:", len(columns))
print("Class counts:", np.bincount(y, minlength=3).tolist())

idx = np.arange(len(y))
trainval, test = train_test_split(idx, test_size=.20, random_state=42, stratify=y)
train, val = train_test_split(trainval, test_size=.1875, random_state=42, stratify=y[trainval])

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
a = imputer.fit_transform(X[train])
b = imputer.transform(X[val])
c = imputer.transform(X[test])
a = scaler.fit_transform(a).astype("float32")
b = scaler.transform(b).astype("float32")
c = scaler.transform(c).astype("float32")

def loader(x, yy, shuffle=False):
    ds = TensorDataset(torch.tensor(x).unsqueeze(1), torch.tensor(yy, dtype=torch.long))
    return DataLoader(ds, batch_size=32, shuffle=shuffle)

train_dl = loader(a, y[train], True)
val_dl = loader(b, y[val])
test_dl = loader(c, y[test])

class VoiceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Dropout(.2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(.25),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.35),
            nn.Linear(64, 3)
        )
    def forward(self, x):
        return self.net(x)

model = VoiceCNN().to(device)
counts = np.bincount(y[train], minlength=3)
if np.any(counts == 0):
    raise RuntimeError("A class is missing from training data.")

weights = len(train) / (3 * counts)
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
opt = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)

def predict(dl):
    model.eval()
    actual, pred = [], []
    with torch.no_grad():
        for xb, yb in dl:
            logits = model(xb.to(device))
            pred.extend(logits.argmax(1).cpu().numpy())
            actual.extend(yb.numpy())
    return np.asarray(actual), np.asarray(pred)

best, best_state, stale = -1, None, 0
for epoch in range(1, 101):
    model.train()
    losses = []
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
        losses.append(loss.item())

    actual, pred = predict(val_dl)
    score = f1_score(actual, pred, average="macro", zero_division=0)
    if epoch % 5 == 0:
        print(f"Epoch {epoch:03d} | loss={np.mean(losses):.4f} | val_macro_f1={score:.4f}")
    if score > best:
        best = score
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        stale = 0
    else:
        stale += 1
    if stale >= 18:
        print("Early stopping.")
        break

model.load_state_dict(best_state)
actual, pred = predict(test_dl)

metrics = {
    "dataset": "CoLiVe",
    "task": "acoustic voice feature classification using dataset-derived stress labels",
    "split": "stratified row split; participant-independent evaluation unavailable",
    "samples": len(y),
    "features": len(columns),
    "test_accuracy": float(accuracy_score(actual, pred)),
    "test_balanced_accuracy": float(balanced_accuracy_score(actual, pred)),
    "test_macro_f1": float(f1_score(actual, pred, average="macro", zero_division=0)),
    "confusion_matrix": confusion_matrix(actual, pred, labels=[0,1,2]).tolist(),
    "classification_report": classification_report(
        actual, pred, labels=[0,1,2],
        target_names=["No Stress", "Low Stress", "High Stress"],
        output_dict=True, zero_division=0
    ),
    "warning": "Dataset-derived proxy labels; row split is not an unseen-participant evaluation."
}

OUT.mkdir(parents=True, exist_ok=True)
MODEL.parent.mkdir(parents=True, exist_ok=True)
torch.save({
    "model_state_dict": model.state_dict(),
    "feature_names": columns,
    "imputer_statistics": imputer.statistics_.tolist(),
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "label_map": labels,
    "metrics": metrics
}, MODEL)
(OUT / "colive_voice_audio_only_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

print("\n========== HELD-OUT TEST RESULTS ==========")
print("Accuracy:", round(metrics["test_accuracy"]*100, 2), "%")
print("Balanced accuracy:", round(metrics["test_balanced_accuracy"]*100, 2), "%")
print("Macro-F1:", round(metrics["test_macro_f1"]*100, 2), "%")
print(classification_report(actual, pred, labels=[0,1,2], target_names=["No Stress","Low Stress","High Stress"], zero_division=0))
print("Saved model:", MODEL)
print("Saved metrics:", OUT / "colive_voice_audio_only_metrics.json")
