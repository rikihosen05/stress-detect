"""Train binary MAS facial, voice and audiovisual CNNs from prepared clips.

Uses only rows marked ready in:
  data/processed/mas/joint_av_dataset/mas_joint_av_dataset.csv

Targets retain the MAS annotation meaning:
  0 = no-stress annotation
  1 = joint facial-stress + prosodic-stress cue annotation

This script is a small-data demonstration trainer. It trains on all currently
prepared clips and reports training fit only; it does NOT claim independent
validation or generalization performance.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import resample_poly

from src.facial.face_detector import FaceDetector
from src.facial.feature_extractor import FacialFeatureExtractor
from src.voice.feature_extractor import VoiceFeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "data" / "processed" / "mas" / "joint_av_dataset"
MANIFEST = DATASET_DIR / "mas_joint_av_dataset.csv"
OUTPUT_DIR = ROOT / "models" / "mas"
FEATURE_CACHE = OUTPUT_DIR / "mas_binary_feature_cache.npz"

FACIAL_NAMES = [
    "left_ear", "right_ear", "mean_ear", "mouth_aspect_ratio",
    "left_brow_eye_distance", "right_brow_eye_distance",
    "facial_symmetry_error", "nose_position_x", "nose_position_y",
    "head_movement",
]
VOICE_NAMES = [
    "pitch_mean", "pitch_std", "rms_mean", "rms_std",
    "zcr_mean", "zcr_std", "voiced_ratio",
]
LABEL_NAMES = {0: "No Stress annotation", 1: "Joint facial + prosodic stress cues"}
EPOCHS = 80
BATCH_SIZE = 4
SEED = 42


class TemporalEncoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.network(x)


class TemporalCNN(nn.Module):
    def __init__(self, channels: int, classes: int = 2):
        super().__init__()
        self.encoder = TemporalEncoder(channels)
        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(16, classes),
        )

    def forward(self, x):
        return self.classifier(self.encoder(x))


class AudiovisualCNN(nn.Module):
    def __init__(self, classes: int = 2):
        super().__init__()
        self.facial_encoder = TemporalEncoder(10)
        self.voice_encoder = TemporalEncoder(7)
        self.fusion = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(32, classes),
        )

    def forward(self, facial, voice):
        facial_embedding = self.facial_encoder(facial)
        voice_embedding = self.voice_encoder(voice)
        return self.fusion(torch.cat([facial_embedding, voice_embedding], dim=1))


def extract_facial_sequence(frames_dir: Path, detector, extractor):
    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    if len(frame_files) != 30:
        raise ValueError(f"Expected 30 frames, found {len(frame_files)} in {frames_dir}")

    if hasattr(extractor, "previous_nose_position"):
        extractor.previous_nose_position = None

    rows = []
    for path in frame_files:
        frame = cv2.imread(str(path))
        if frame is None:
            rows.append(None)
            continue
        detector.process_frame(frame)
        landmarks = detector.last_landmarks
        if landmarks is None:
            rows.append(None)
            continue
        features = extractor.extract(landmarks, frame.shape)
        if not isinstance(features, dict):
            rows.append(None)
            continue
        try:
            vector = np.asarray([features[name] for name in FACIAL_NAMES], dtype=np.float32)
        except (KeyError, TypeError, ValueError):
            rows.append(None)
            continue
        if not np.isfinite(vector).all():
            rows.append(None)
            continue
        rows.append(vector)

    valid = np.asarray([r is not None for r in rows], dtype=bool)
    valid_count = int(valid.sum())
    if valid_count < 20:
        raise ValueError(f"Only {valid_count}/30 frames had valid facial landmarks")

    matrix = np.full((30, 10), np.nan, dtype=np.float32)
    for i, row in enumerate(rows):
        if row is not None:
            matrix[i] = row

    positions = np.arange(30)
    for col in range(10):
        good = np.isfinite(matrix[:, col])
        matrix[:, col] = np.interp(positions, positions[good], matrix[good, col])

    sequence = matrix.T.copy()
    if sequence.shape != (10, 30) or not np.isfinite(sequence).all():
        raise ValueError("Facial sequence has invalid dimensions or values")
    return sequence, valid_count


def extract_voice_sequence(audio_path: Path, extractor):
    audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        # Resample rationally to match the existing voice extractor.
        from math import gcd
        g = gcd(int(sample_rate), 16000)
        audio = resample_poly(audio, 16000 // g, int(sample_rate) // g).astype(np.float32)
        sample_rate = 16000
    if len(audio) < 16000:
        raise ValueError(f"Audio shorter than one second: {len(audio) / sample_rate:.2f}s")

    # Ten equal-duration temporal bins preserve each clip's full duration.
    boundaries = np.linspace(0, len(audio), 11).round().astype(int)
    columns = []
    for i in range(10):
        segment = audio[boundaries[i]:boundaries[i + 1]]
        features = extractor.extract(segment)
        if features is None:
            # Silence/undetectable speech: zero acoustic measurements and
            # zero voiced ratio, matching the project's existing convention.
            values = np.zeros(7, dtype=np.float32)
        else:
            values = np.asarray([features[name] for name in VOICE_NAMES], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite voice features in segment {i + 1}")
        columns.append(values)

    sequence = np.stack(columns, axis=1).astype(np.float32)
    if sequence.shape != (7, 10) or not np.isfinite(sequence).all():
        raise ValueError("Voice sequence has invalid dimensions or values")
    return sequence


def load_or_extract_features(df: pd.DataFrame):
    # Cache is keyed by prepared manifest path/status/clip list. Existing cache
    # is reused only when it contains the same ready sample IDs.
    expected_ids = df["sample_id"].astype(str).tolist()
    if FEATURE_CACHE.exists():
        with np.load(FEATURE_CACHE, allow_pickle=False) as cache:
            cached_ids = cache["sample_ids"].astype(str).tolist()
            if cached_ids == expected_ids:
                print("Reusing cached extracted feature sequences.")
                return (
                    cache["facial"].copy(),
                    cache["voice"].copy(),
                    cache["valid_face_frames"].copy(),
                )

    detector = FaceDetector()
    facial_extractor = FacialFeatureExtractor()
    voice_extractor = VoiceFeatureExtractor(sample_rate=16000)

    facial_data, voice_data, valid_frames = [], [], []
    accepted_rows, rejected = [], []
    try:
        for n, row in enumerate(df.itertuples(index=False), start=1):
            sample_id = str(row.sample_id)
            print(f"[{n}/{len(df)}] Extracting {sample_id} | {row.label_name}")
            try:
                frames_dir = ROOT / str(row.frames_dir)
                audio_path = ROOT / str(row.audio_path)
                face_seq, count = extract_facial_sequence(
                    frames_dir, detector, facial_extractor
                )
                voice_seq = extract_voice_sequence(audio_path, voice_extractor)
                facial_data.append(face_seq)
                voice_data.append(voice_seq)
                valid_frames.append(count)
                accepted_rows.append(row._asdict())
            except Exception as exc:
                print(f"  REJECTED {sample_id}: {exc}")
                rejected.append({"sample_id": sample_id, "error": str(exc)})
    finally:
        detector.close()

    if not accepted_rows:
        raise RuntimeError("No clips produced valid facial and voice features.")

    kept = pd.DataFrame(accepted_rows)
    F = np.stack(facial_data).astype(np.float32)
    V = np.stack(voice_data).astype(np.float32)
    VF = np.asarray(valid_frames, dtype=np.int32)
    y = kept["binary_label"].to_numpy(dtype=np.int64)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURE_CACHE,
        facial=F,
        voice=V,
        labels=y,
        source_videos=kept["source_video"].astype(str).to_numpy(),
        sample_ids=kept["sample_id"].astype(str).to_numpy(),
        valid_face_frames=VF,
    )
    kept.to_csv(OUTPUT_DIR / "mas_binary_training_manifest.csv", index=False)
    pd.DataFrame(rejected).to_csv(OUTPUT_DIR / "mas_rejected_clips.csv", index=False)
    return F, V, VF, y, kept


def normalize_sequences(x: np.ndarray):
    # Dataset-wide statistics are used here because this pilot trainer fits
    # every available clip and makes no held-out evaluation claim.
    mean = x.mean(axis=(0, 2), keepdims=True)
    std = x.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def train_one(name, model, tensors, labels, device, input_description):
    model = model.to(device)
    ds = TensorDataset(*tensors, labels) if len(tensors) == 2 else TensorDataset(tensors[0], labels)
    batch_size = min(BATCH_SIZE, len(ds))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    counts = np.bincount(labels.detach().cpu().numpy(), minlength=2)
    weights = len(ds) / (2.0 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for batch in loader:
            if len(tensors) == 2:
                xb1, xb2, yb = [v.to(device) for v in batch]
                logits = model(xb1, xb2)
            else:
                xb, yb = [v.to(device) for v in batch]
                logits = model(xb)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
            seen += len(yb)

        model.eval()
        with torch.no_grad():
            if len(tensors) == 2:
                logits = model(tensors[0].to(device), tensors[1].to(device))
            else:
                logits = model(tensors[0].to(device))
            pred = logits.argmax(1).cpu()
            target = labels.cpu()
            train_accuracy = float((pred == target).float().mean())
        mean_loss = total_loss / max(seen, 1)
        history.append({"epoch": epoch, "loss": mean_loss, "training_accuracy": train_accuracy})
        if epoch == 1 or epoch % 10 == 0:
            print(f"{name} | Epoch {epoch:03d}/{EPOCHS} | loss={mean_loss:.4f} | training accuracy={train_accuracy*100:.2f}%")

    return model, history, train_accuracy


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not MANIFEST.exists():
        raise FileNotFoundError(f"Prepared MAS manifest not found: {MANIFEST}")
    manifest = pd.read_csv(MANIFEST)
    if "status" not in manifest or "binary_label" not in manifest:
        raise ValueError("MAS prepared manifest is missing status/binary_label columns")
    ready = manifest[manifest["status"].astype(str).str.lower() == "ready"].copy()
    ready = ready[ready["binary_label"].isin([0, 1])].reset_index(drop=True)

    print("\nMAS FIVE-VIDEO PILOT TRAINING")
    print("=" * 60)
    print("Prepared clips marked ready:", len(ready))
    print("Unique source videos:", ready["source_video"].nunique())
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Ready class counts:", dict(Counter(ready["binary_label"].astype(int))))

    if ready.empty:
        raise RuntimeError("No prepared clips are marked ready. The downloader must finish extracting clips first.")
    if ready["binary_label"].nunique() < 2:
        raise RuntimeError("The downloaded clips contain only one class. Need both no-stress and joint-stress-cue clips to train a binary classifier.")

    result = load_or_extract_features(ready)
    if len(result) == 5:
        F, V, valid_frames, y, kept = result
    else:
        F, V, valid_frames = result
        # Cache reuse: obtain matching labels and metadata from ready manifest.
        with np.load(FEATURE_CACHE, allow_pickle=False) as cached:
            ids = cached["sample_ids"].astype(str).tolist()
        kept = ready.set_index("sample_id").loc[ids].reset_index()
        y = kept["binary_label"].to_numpy(dtype=np.int64)

    print("\nFEATURE DATASET")
    print("---------------")
    print("Usable clips:", len(y))
    print("Source videos:", kept["source_video"].nunique())
    print("Facial tensor:", F.shape)
    print("Voice tensor:", V.shape)
    print("Mean valid facial frames:", round(float(valid_frames.mean()), 2))
    print("Class counts:", dict(Counter(y.tolist())))

    if len(np.unique(y)) < 2:
        raise RuntimeError("Feature extraction left only one label; cannot train the binary model.")

    F_norm, F_mean, F_std = normalize_sequences(F)
    V_norm, V_mean, V_std = normalize_sequences(V)

    F_tensor = torch.tensor(F_norm, dtype=torch.float32)
    V_tensor = torch.tensor(V_norm, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    models = [
        ("facial", TemporalCNN(10), (F_tensor,), {"mean": F_mean, "std": F_std}, "(batch, 10, 30)"),
        ("voice", TemporalCNN(7), (V_tensor,), {"mean": V_mean, "std": V_std}, "(batch, 7, 10)"),
        ("audiovisual", AudiovisualCNN(), (F_tensor, V_tensor), {
            "facial_mean": F_mean, "facial_std": F_std,
            "voice_mean": V_mean, "voice_std": V_std,
        }, "facial (batch,10,30) + voice (batch,7,10)"),
    ]

    summary = {
        "dataset": "MAS",
        "task": "binary annotated stress-cue classification",
        "labels": LABEL_NAMES,
        "num_usable_clips": int(len(y)),
        "num_source_videos": int(kept["source_video"].nunique()),
        "class_counts": {str(k): int(v) for k, v in Counter(y.tolist()).items()},
        "independent_test_performed": False,
        "evaluation_note": "Training-set fit only; this small pilot set is not sufficient to claim generalization.",
        "models": {},
    }

    for name, model, tensors, norm, input_description in models:
        print(f"\nTRAINING {name.upper()} CNN")
        trained, history, train_acc = train_one(
            name, model, tensors, y_tensor, device, input_description
        )
        checkpoint = {
            "model_state_dict": {k: v.detach().cpu() for k, v in trained.state_dict().items()},
            "model_type": name,
            "input_description": input_description,
            "labels": LABEL_NAMES,
            "normalization": {k: torch.tensor(v) for k, v in norm.items()},
            "num_samples": int(len(y)),
            "source_videos": sorted(kept["source_video"].astype(str).unique().tolist()),
            "independent_test_performed": False,
            "target_definition": "0=no-stress annotation; 1=joint facial-stress and prosodic-stress annotation; not stress intensity.",
        }
        ckpt_path = OUTPUT_DIR / f"mas_{name}_cnn_binary.pth"
        torch.save(checkpoint, ckpt_path)
        pd.DataFrame(history).to_csv(OUTPUT_DIR / f"mas_{name}_training_history.csv", index=False)
        summary["models"][name] = {
            "checkpoint": str(ckpt_path.relative_to(ROOT)),
            "final_training_accuracy": float(train_acc),
            "final_training_loss": float(history[-1]["loss"]),
            "epochs": EPOCHS,
        }
        print("Saved:", ckpt_path)

    summary_path = OUTPUT_DIR / "mas_binary_training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nMAS PILOT TRAINING COMPLETED")
    print("=" * 60)
    print("Usable clips:", len(y))
    print("Unique source videos:", kept["source_video"].nunique())
    print("Facial checkpoint:", OUTPUT_DIR / "mas_facial_cnn_binary.pth")
    print("Voice checkpoint:", OUTPUT_DIR / "mas_voice_cnn_binary.pth")
    print("Audiovisual checkpoint:", OUTPUT_DIR / "mas_audiovisual_cnn_binary.pth")
    print("Summary:", summary_path)
    print("IMPORTANT: Training accuracy is resubstitution accuracy, NOT independent test accuracy.")
    print("The MAS positive label represents joint annotated facial/prosodic cues, not High Stress.")


if __name__ == "__main__":
    main()
