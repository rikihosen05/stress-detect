"""
Train a small audiovisual CNN using five already-extracted MAS clips.
Uses 3 joint-stress clips and 2 no-stress clips where available.
Run from the project root:
    python -m src.models.train_mas_random_five_clips
"""

import json
import random
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import spectrogram
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
MAS_ROOT = Path.home() / "Downloads" / "MAS_dataset_review" / "MAS_dataset-main"
CLIPS_ROOT = ROOT / "data" / "raw" / "mas" / "clips"
OUT_DIR = ROOT / "models" / "mas"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def load_label_map():
    ann_path = MAS_ROOT / "jsons" / "annotations.json"
    videos_path = MAS_ROOT / "jsons" / "videos.json"
    if not ann_path.exists() or not videos_path.exists():
        raise FileNotFoundError(
            "MAS annotation files not found. Expected: " + str(ann_path)
        )

    annotations = json.loads(ann_path.read_text(encoding="utf-8"))
    videos = json.loads(videos_path.read_text(encoding="utf-8"))

    # Map each annotated clip filename to its source-video folder and labels.
    labels_by_name = {}
    for source_name, record in videos.items():
        clip_records = record[1]
        for clip in clip_records:
            clip_name = Path(str(clip[2])).name
            labels = annotations.get(clip_name)
            if labels is not None:
                labels_by_name[(source_name, clip_name)] = [
                    str(x).strip().lower() for x in labels
                ]

    return labels_by_name


def discover_five():
    label_map = load_label_map()
    positives, negatives = [], []

    for path in CLIPS_ROOT.rglob("*.mp4"):
        source = path.parent.name
        labels = label_map.get((source, path.name))
        if not labels:
            continue

        # Strict audiovisual positive: both facial and prosodic stress tags.
        is_positive = "face stress" in labels and "prosodic stress" in labels
        is_negative = "no stress" in labels

        if is_positive:
            positives.append(path)
        elif is_negative:
            negatives.append(path)

    if len(positives) < 3 or len(negatives) < 2:
        raise RuntimeError(
            f"Not enough labelled local clips. Found {len(positives)} joint-stress "
            f"and {len(negatives)} no-stress clips under {CLIPS_ROOT}. "
            "This script only uses clips already present on disk."
        )

    random.shuffle(positives)
    random.shuffle(negatives)
    chosen = [(p, 1) for p in positives[:3]] + [(p, 0) for p in negatives[:2]]
    random.shuffle(chosen)
    return chosen


def extract_audio_spectrogram(video_path):
    # Decode the MP4 audio track with imageio-ffmpeg's bundled executable.
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "audio.wav"
        cmd = [
            ffmpeg, "-y", "-i", str(video_path), "-vn",
            "-ac", "1", "-ar", "16000", "-t", "12",
            str(wav_path)
        ]
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        if result.returncode != 0 or not wav_path.exists():
            raise RuntimeError(f"Could not decode audio from {video_path.name}")

        sr, audio = wavfile.read(wav_path)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if audio.size == 0:
            raise RuntimeError(f"Empty audio in {video_path.name}")
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

        _, _, spec = spectrogram(
            audio, fs=sr, nperseg=512, noverlap=256,
            scaling="spectrum", mode="magnitude"
        )
        spec = np.log1p(spec[:128, :])
        # Resize to a fixed 64 x 64 tensor.
        spec = cv2.resize(spec, (64, 64), interpolation=cv2.INTER_AREA)
        return spec.astype(np.float32)


def extract_frames(video_path, count=8):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"No readable frames in {video_path.name}")

    indices = np.linspace(0, max(0, total - 1), count).astype(int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame = cv2.resize(frame, (64, 64))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    arr = np.stack(frames).astype(np.float32) / 255.0
    arr = np.transpose(arr, (3, 0, 1, 2))  # C,T,H,W
    return arr


class FiveClipDataset(Dataset):
    def __init__(self, records):
        self.items = []
        for path, label in records:
            print("Preparing:", path.name, "| label:", "joint stress" if label else "no stress")
            frames = extract_frames(path)
            audio = extract_audio_spectrogram(path)[None, :, :]
            self.items.append((frames, audio, np.float32(label)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        frames, audio, label = self.items[idx]
        return (
            torch.tensor(frames, dtype=torch.float32),
            torch.tensor(audio, dtype=torch.float32),
            torch.tensor(label, dtype=torch.float32),
        )


class AudiovisualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.video = nn.Sequential(
            nn.Conv3d(3, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)), nn.Flatten(),
        )
        self.audio = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(32, 1)
        )

    def forward(self, video, audio):
        v = self.video(video)
        a = self.audio(audio)
        return self.classifier(torch.cat([v, a], dim=1)).squeeze(1)


def main():
    if not CLIPS_ROOT.exists():
        raise FileNotFoundError(f"Extracted MAS clips folder not found: {CLIPS_ROOT}")

    selected = discover_five()
    print("\nSELECTED FIVE LOCAL MAS CLIPS")
    for path, label in selected:
        print(("STRESS   " if label else "NO-STRESS"), path)

    dataset = FiveClipDataset(selected)
    loader = DataLoader(dataset, batch_size=5, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudiovisualCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(1, 31):
        total_loss = 0.0
        correct = 0
        seen = 0
        for video, audio, labels in loader:
            video, audio, labels = video.to(device), audio.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(video, audio)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels.bool()).sum().item()
            seen += labels.size(0)

        print(
            f"Epoch {epoch:02d}/30 | loss={total_loss / seen:.4f} "
            f"| training_accuracy={100.0 * correct / seen:.1f}%"
        )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": {0: "No Stress", 1: "Joint Facial + Prosodic Stress"},
        "input_frames": 8,
        "frame_size": 64,
        "audio_spectrogram_size": 64,
        "selected_clips": [str(p) for p, _ in selected],
        "labels": [int(y) for _, y in selected],
        "training_samples": len(selected),
        "warning": "Five-clip pilot only; training accuracy is not a generalization estimate."
    }
    save_path = OUT_DIR / "mas_audiovisual_cnn_five_clip_pilot.pth"
    torch.save(checkpoint, save_path)

    print("\nTRAINING COMPLETED")
    print("Checkpoint:", save_path)
    print("Training clips:", len(dataset))
    print("Device:", device)
    print("IMPORTANT: This five-clip run verifies the training pipeline only; it is not a reliable evaluated model.")


if __name__ == "__main__":
    main()
