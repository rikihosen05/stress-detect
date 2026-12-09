import copy
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report

from src.models.multimodal_cnn import MultimodalStressCNN

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "multimodal_samples"
OUT_DIR = ROOT / "results" / "multimodal_upgrade"
MODEL_DIR = ROOT / "models" / "multimodal"

BEST_MODEL = OUT_DIR / "multimodal_cnn_evaluated.pth"
FINAL_MODEL = MODEL_DIR / "multimodal_cnn_improved.pth"
METRICS_FILE = OUT_DIR / "multimodal_evaluation.json"

SEED = 42
EPOCHS = 250
BATCH_SIZE = 4
LEARNING_RATE = 0.0003
PATIENCE = 35

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    files = sorted(DATA_DIR.rglob("sample_*.npz"))

    if not files:
        raise RuntimeError(f"No multimodal samples found in {DATA_DIR}")

    faces, voices, labels, groups = [], [], [], []

    for file in files:
        with np.load(file, allow_pickle=False) as d:
            face = np.asarray(d["facial"], dtype=np.float32)
            voice = np.asarray(d["voice"], dtype=np.float32)
            label = int(d["label"])
            participant = str(d["participant_id"].item())

        if face.shape != (10, 30) or voice.shape != (7, 10):
            print("Skipping invalid shape:", file)
            continue

        if label not in (0, 1, 2):
            continue

        if not np.isfinite(face).all() or not np.isfinite(voice).all():
            continue

        faces.append(face)
        voices.append(voice)
        labels.append(label)
        groups.append(participant)

    if len(labels) < 6:
        raise RuntimeError("At least six valid samples are required.")

    return (
        np.asarray(faces),
        np.asarray(voices),
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups)
    )


def normalize(train_f, train_v, val_f, val_v):
    fm = train_f.mean(axis=(0, 2), keepdims=True)
    fs = train_f.std(axis=(0, 2), keepdims=True)
    vm = train_v.mean(axis=(0, 2), keepdims=True)
    vs = train_v.std(axis=(0, 2), keepdims=True)

    fs = np.where(fs < 1e-6, 1.0, fs)
    vs = np.where(vs < 1e-6, 1.0, vs)

    return (
        (train_f - fm) / fs,
        (train_v - vm) / vs,
        (val_f - fm) / fs,
        (val_v - vm) / vs,
        fm, fs, vm, vs
    )


def train_one(train_f, train_v, train_y, val_f, val_v, val_y):
    values = normalize(train_f, train_v, val_f, val_v)
    train_f, train_v, val_f, val_v, fm, fs, vm, vs = values

    x1 = torch.tensor(train_f, dtype=torch.float32)
    x2 = torch.tensor(train_v, dtype=torch.float32)
    y = torch.tensor(train_y, dtype=torch.long)

    vx1 = torch.tensor(val_f, dtype=torch.float32, device=DEVICE)
    vx2 = torch.tensor(val_v, dtype=torch.float32, device=DEVICE)

    model = MultimodalStressCNN(num_classes=3).to(DEVICE)

    counts = np.bincount(train_y, minlength=3)
    weights = len(train_y) / (3 * np.maximum(counts, 1))
    weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.05
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    loader = DataLoader(
        TensorDataset(x1, x2, y),
        batch_size=min(BATCH_SIZE, len(y)),
        shuffle=True
    )

    best_score = -1
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for bf, bv, by in loader:
            bf = bf.to(DEVICE)
            bv = bv.to(DEVICE)
            by = by.to(DEVICE)

            # Small noise augmentation; no synthetic labels.
            bf = bf + torch.randn_like(bf) * 0.015
            bv = bv + torch.randn_like(bv) * 0.015

            optimizer.zero_grad(set_to_none=True)
            logits = model(bf, bv)
            loss = criterion(logits, by)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            logits = model(vx1, vx2)
            val_loss = criterion(
                logits,
                torch.tensor(val_y, dtype=torch.long, device=DEVICE)
            ).item()
            pred = logits.argmax(dim=1).cpu().numpy()

        score = f1_score(
            val_y, pred, average="macro", zero_division=0
        )

        scheduler.step(val_loss)

        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if (epoch + 1) % 25 == 0:
            print(
                f"Epoch {epoch+1:03d} | "
                f"train_loss={total_loss/max(len(loader),1):.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_macro_f1={score:.4f}"
            )

        if stale >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, best_score, best_epoch, (fm, fs, vm, vs)


def main():
    print("\nMULTIMODAL CNN PARTICIPANT-SEPARATED TRAINING")
    print("=" * 52)
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    faces, voices, labels, groups = load_data()
    participants = np.unique(groups)

    print("\nSamples:", len(labels))
    print("Participants:", participants.tolist())
    print("Class distribution:", {
        CLASS_NAMES[k]: int(v)
        for k, v in Counter(labels.tolist()).items()
    })

    if len(participants) < 2:
        raise RuntimeError(
            "At least two participants are required for participant-separated evaluation."
        )

    # Leave-one-participant-out evaluation.
    all_true, all_pred = [], []
    fold_results = []

    for participant in participants:
        train_idx = np.where(groups != participant)[0]
        test_idx = np.where(groups == participant)[0]

        if len(train_idx) < 4 or len(test_idx) < 1:
            continue

        train_classes = set(labels[train_idx].tolist())
        if train_classes != {0, 1, 2}:
            print(
                f"Skipping fold {participant}: training data "
                "does not contain all three classes."
            )
            continue

        print(f"\nHeld-out participant: {participant}")

        model, score, epoch, stats = train_one(
            faces[train_idx],
            voices[train_idx],
            labels[train_idx],
            faces[test_idx],
            voices[test_idx],
            labels[test_idx]
        )

        fm, fs, vm, vs = stats

        tf = torch.tensor(
            (faces[test_idx] - fm) / fs,
            dtype=torch.float32,
            device=DEVICE
        )
        tv = torch.tensor(
            (voices[test_idx] - vm) / vs,
            dtype=torch.float32,
            device=DEVICE
        )

        model.eval()
        with torch.no_grad():
            pred = model(tf, tv).argmax(dim=1).cpu().numpy()

        all_true.extend(labels[test_idx].tolist())
        all_pred.extend(pred.tolist())

        fold_results.append({
            "held_out_participant": str(participant),
            "samples": int(len(test_idx)),
            "best_epoch": int(epoch),
            "validation_macro_f1": float(score)
        })

        print("Held-out predictions:", pred.tolist())
        print("Actual labels:", labels[test_idx].tolist())

    if not all_true:
        raise RuntimeError(
            "No valid participant-separated folds. "
            "Collect more participants with all three classes."
        )

    metrics = {
        "evaluation": "leave-one-participant-out",
        "samples_evaluated": len(all_true),
        "participants": participants.tolist(),
        "accuracy": float(accuracy_score(all_true, all_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(all_true, all_pred)
        ),
        "macro_f1": float(
            f1_score(all_true, all_pred, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            all_true, all_pred, labels=[0, 1, 2]
        ).tolist(),
        "classification_report": classification_report(
            all_true,
            all_pred,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        ),
        "folds": fold_results,
        "warning": (
            "Small pilot dataset. Participant-separated results are "
            "not evidence of general population or clinical accuracy."
        )
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nPARTICIPANT-SEPARATED RESULTS")
    print("=" * 40)
    print("Accuracy:", round(metrics["accuracy"] * 100, 2), "%")
    print("Balanced accuracy:", round(metrics["balanced_accuracy"] * 100, 2), "%")
    print("Macro F1:", round(metrics["macro_f1"] * 100, 2), "%")
    print("Confusion matrix:")
    print(np.asarray(metrics["confusion_matrix"]))
    print("\n", classification_report(
        all_true, all_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    # Final production fit on all collected samples.
    # Evaluation above remains participant-separated.
    print("\nTraining final model using all available samples...")

    all_values = normalize(faces, voices, faces, voices)
    nf, nv, _, _, fm, fs, vm, vs = all_values

    model = MultimodalStressCNN(num_classes=3).to(DEVICE)
    counts = np.bincount(labels, minlength=3)
    weights = len(labels) / (3 * np.maximum(counts, 1))
    weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=0.05
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.05
    )

    dataset = TensorDataset(
        torch.tensor(nf, dtype=torch.float32),
        torch.tensor(nv, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long)
    )
    loader = DataLoader(
        dataset,
        batch_size=min(BATCH_SIZE, len(dataset)),
        shuffle=True
    )

    for epoch in range(EPOCHS):
        model.train()
        for bf, bv, by in loader:
            bf, bv, by = bf.to(DEVICE), bv.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bf, bv), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    checkpoint = {
        "model_state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "facial_mean": torch.tensor(fm),
        "facial_std": torch.tensor(fs),
        "voice_mean": torch.tensor(vm),
        "voice_std": torch.tensor(vs),
        "classes": {i: name for i, name in enumerate(CLASS_NAMES)},
        "num_samples": len(labels),
        "participants": participants.tolist(),
        "independent_test_performed": True,
        "evaluation_method": "leave-one-participant-out",
        "evaluation_metrics": {
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"]
        },
        "training_data_warning": (
            "Small pilot dataset. Do not interpret as validated clinical accuracy."
        )
    }

    torch.save(checkpoint, FINAL_MODEL)

    # Also save the best candidate separately.
    torch.save(checkpoint, BEST_MODEL)

    print("\nCOMPLETED")
    print("Evaluation:", METRICS_FILE)
    print("New checkpoint:", FINAL_MODEL)
    print("Original demo checkpoint was NOT overwritten.")


if __name__ == "__main__":
    main()
