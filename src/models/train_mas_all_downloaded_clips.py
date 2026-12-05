from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.io import wavfile
from scipy.signal import spectrogram

ROOT = Path(__file__).resolve().parents[2]
MAS_ROOT = Path.home() / "Downloads" / "MAS_dataset_review" / "MAS_dataset-main"
CLIPS_ROOT = ROOT / "data" / "raw" / "mas" / "clips"
ANNOTATIONS_FILE = MAS_ROOT / "jsons" / "annotations.json"
VIDEOS_FILE = MAS_ROOT / "jsons" / "videos.json"
OUTPUT_DIR = ROOT / "models" / "mas"
CACHE_DIR = ROOT / "data" / "processed" / "mas" / "audiovisual_cache"

SEED = 42
FRAMES_PER_CLIP = 8
IMAGE_SIZE = 64
EPOCHS = 25
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.20

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def normalise_labels(value):
    """Extract label strings from common MAS annotation JSON structures."""
    found = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and any(s in k.lower() for s in
                    ("stress", "no stress", "nostress")):
                if v not in (False, None, 0, "", []):
                    found.append(k)
            found.extend(normalise_labels(v))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(normalise_labels(item))
    return [str(x).strip().lower().replace("_", " ") for x in found]


def load_annotation_map():
    with ANNOTATIONS_FILE.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    mapping = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            mapping[Path(str(key)).name.lower()] = normalise_labels(value)
            mapping[Path(str(key)).stem.lower()] = normalise_labels(value)
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                key = item.get("clip") or item.get("filename") or item.get("video")
                if key:
                    labels = normalise_labels(item)
                    mapping[Path(str(key)).name.lower()] = labels
                    mapping[Path(str(key)).stem.lower()] = labels
    return mapping


def label_for(labels):
    joined = " | ".join(labels)
    # Use audiovisual cues only. Body-only annotations are not treated as AV stress.
    positive = ("face stress" in joined or "facial stress" in joined or
                "prosodic stress" in joined or "audio stress" in joined)
    negative = ("no stress" in joined or "no-stress" in joined)
    if positive and not negative:
        return 1
    if negative and not positive:
        return 0
    return None


def discover_clips():
    if not CLIPS_ROOT.exists():
        raise FileNotFoundError(f"Local clip folder not found: {CLIPS_ROOT}")
    annotations = load_annotation_map()
    with VIDEOS_FILE.open("r", encoding="utf-8") as f:
        videos = json.load(f)

    # Build the same source-folder + clip-name index used by the successful
    # five-clip pilot, with filename-only fallbacks for extracted local clips.
    indexed = {}
    if isinstance(videos, dict):
        for source, entries in videos.items():
            for entry in entries if isinstance(entries, list) else []:
                if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                    filename = Path(str(entry[2])).name
                    labels = annotations.get(filename.lower(),
                              annotations.get(Path(filename).stem.lower(), []))
                    indexed[(str(source), filename.lower())] = labels

    rows = []
    unmatched = []
    for path in CLIPS_ROOT.rglob("*.mp4"):
        source = path.parent.name
        filename = path.name.lower()
        labels = indexed.get((source, filename), [])
        if not labels:
            labels = annotations.get(filename,
                     annotations.get(path.stem.lower(), []))
        target = label_for(labels)
        if target is None:
            unmatched.append(path)
            continue
        rows.append((path, target, source, labels))

    # If JSON matching did not resolve any, stop with an actionable message.
    if not rows:
        raise RuntimeError(
            "No locally downloaded clips could be matched to MAS labels. "
            "The clips are present, but their filenames/source folders did not "
            "match annotations.json and videos.json."
        )

    counts = Counter(y for _, y, _, _ in rows)
    print(f"Matched labelled local clips: {len(rows)}")
    print(f"No-stress: {counts.get(0, 0)} | AV-stress cues: {counts.get(1, 0)}")
    print(f"Unmatched/unusable local clips: {len(unmatched)}")
    if len(counts) < 2:
        raise RuntimeError(
            "Only one class was found among local clips. Download/extract clips "
            "for both 'no stress' and facial/prosodic/audio stress."
        )
    return rows


def extract_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = FRAMES_PER_CLIP
    indices = np.linspace(0, max(0, total - 1), FRAMES_PER_CLIP).astype(int)
    frames = []
    current = 0
    wanted = set(indices.tolist())
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if current in wanted:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
            frames.append(frame)
        current += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"No readable video frames: {path}")
    while len(frames) < FRAMES_PER_CLIP:
        frames.append(frames[-1].copy())
    frames = frames[:FRAMES_PER_CLIP]
    arr = np.asarray(frames, dtype=np.float32) / 255.0
    return np.transpose(arr, (3, 0, 1, 2))  # C,T,H,W


def ffmpeg_path():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "imageio-ffmpeg is required in the active .venv. "
            "Install with: python -m pip install imageio-ffmpeg"
        ) from exc


def extract_audio_feature(video_path, wav_path):
    cmd = [
        ffmpeg_path(), "-y", "-v", "error", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not wav_path.exists():
        raise RuntimeError(f"Audio extraction failed for {video_path.name}: {result.stderr[-500:]}")
    sr, audio = wavfile.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if np.max(np.abs(audio)) > 0:
        audio /= np.max(np.abs(audio))
    if len(audio) < 512:
        audio = np.pad(audio, (0, 512 - len(audio)))
    _, _, spec = spectrogram(audio, fs=sr, nperseg=512, noverlap=384,
                             scaling="spectrum", mode="magnitude")
    spec = np.log1p(spec)
    # Resize spectrogram to a fixed 64x64 representation.
    spec = cv2.resize(spec.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE))
    spec -= spec.mean()
    spec /= (spec.std() + 1e-6)
    return spec[None, :, :]  # 1,H,W


def load_sample(path, index):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{index:05d}_{path.stem}.npz"
    if cache_file.exists():
        try:
            z = np.load(cache_file)
            return z["video"].astype(np.float32), z["audio"].astype(np.float32)
        except Exception:
            cache_file.unlink(missing_ok=True)

    video = extract_video(path)
    wav_path = CACHE_DIR / f"{index:05d}_{path.stem}.wav"
    try:
        audio = extract_audio_feature(path, wav_path)
    finally:
        wav_path.unlink(missing_ok=True)
    np.savez_compressed(cache_file, video=video, audio=audio)
    return video, audio


class AVData(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        v, a, y = self.samples[i]
        return (torch.from_numpy(v), torch.from_numpy(a),
                torch.tensor(float(y), dtype=torch.float32))


class AVStressCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.video_branch = nn.Sequential(
            nn.Conv3d(3, 16, 3, padding=1), nn.BatchNorm3d(16), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1), nn.BatchNorm3d(32), nn.ReLU(),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(32, 64, 3, padding=1), nn.BatchNorm3d(64), nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)), nn.Flatten()
        )
        self.audio_branch = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(64, 1)
        )

    def forward(self, video, audio):
        vf = self.video_branch(video)
        af = self.audio_branch(audio)
        return self.classifier(torch.cat((vf, af), dim=1)).squeeze(1)


def split_by_source(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row[2], []).append(row)
    group_names = list(groups)
    random.shuffle(group_names)

    # Greedy source-wise validation selection, seeking both classes in each split.
    all_rows = rows
    target_n = max(2, int(round(len(rows) * VAL_FRACTION)))
    val_groups, val_rows = [], []
    for name in group_names:
        if len(val_rows) >= target_n:
            break
        val_groups.append(name)
        val_rows.extend(groups[name])

    train_rows = [r for r in all_rows if r[2] not in set(val_groups)]
    if (len({r[1] for r in train_rows}) == 2 and
            len({r[1] for r in val_rows}) == 2 and
            len(train_rows) >= 2 and len(val_rows) >= 2):
        return train_rows, val_rows, "source-video split"

    # Fallback only when the source grouping cannot retain both labels.
    random.shuffle(all_rows)
    by_class = {0: [], 1: []}
    for row in all_rows:
        by_class[row[1]].append(row)
    val_rows = []
    train_rows = []
    for cls, items in by_class.items():
        n_val = max(1, int(round(len(items) * VAL_FRACTION)))
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])
    return train_rows, val_rows, "stratified clip split (source-wise split lacked both classes)"


def main():
    print("=" * 65)
    print("MAS FULL LOCAL-CLIP AUDIOVISUAL CNN TRAINING")
    print("=" * 65)
    print(f"Project: {ROOT}")
    print(f"Local clips: {CLIPS_ROOT}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    rows = discover_clips()
    train_rows, val_rows, split_name = split_by_source(rows)
    print(f"Split: {split_name}")
    print(f"Training clips: {len(train_rows)} | Validation clips: {len(val_rows)}")

    # Decode/cache all matched clips. Skip only corrupt individual files.
    prepared = []
    failed = []
    for i, (path, label, source, labels) in enumerate(rows):
        print(f"[{i + 1}/{len(rows)}] Preparing {path.name} | "
              f"{'AV-stress cue' if label else 'no stress'}", flush=True)
        try:
            video, audio = load_sample(path, i)
            prepared.append((path, label, source, video, audio))
        except Exception as exc:
            failed.append((path, str(exc)))
            print(f"  SKIPPED: {exc}", flush=True)

    good_by_path = {str(x[0]): x for x in prepared}
    train_samples = [(x[3], x[4], x[1]) for x in prepared
                     if any(str(x[0]) == str(r[0]) for r in train_rows)]
    val_samples = [(x[3], x[4], x[1]) for x in prepared
                   if any(str(x[0]) == str(r[0]) for r in val_rows)]

    if len(train_samples) < 4 or len({s[2] for s in train_samples}) < 2:
        raise RuntimeError("Too few usable training clips or only one training class remained after decoding.")
    if not val_samples:
        raise RuntimeError("No validation clips remained after decoding.")

    train_loader = DataLoader(AVData(train_samples), batch_size=min(BATCH_SIZE, len(train_samples)),
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(AVData(val_samples), batch_size=min(BATCH_SIZE, len(val_samples)),
                            shuffle=False, num_workers=0)

    model = AVStressCNN().to(device)
    labels = [s[2] for s in train_samples]
    pos = max(1, sum(labels))
    neg = max(1, len(labels) - sum(labels))
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([neg / pos], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    best_val = float("inf")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUTPUT_DIR / "mas_audiovisual_cnn_full_local_training.pth"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for video, audio, target in train_loader:
            video, audio, target = video.to(device), audio.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(video, audio)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * target.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == (target >= 0.5)).sum().item()
            total += target.size(0)

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for video, audio, target in val_loader:
                video, audio, target = video.to(device), audio.to(device), target.to(device)
                logits = model(video, audio)
                loss = criterion(logits, target)
                val_loss += loss.item() * target.size(0)
                val_correct += ((torch.sigmoid(logits) >= 0.5) == (target >= 0.5)).sum().item()
                val_total += target.size(0)

        train_loss = total_loss / max(1, total)
        val_loss_avg = val_loss / max(1, val_total)
        train_acc = 100.0 * correct / max(1, total)
        val_acc = 100.0 * val_correct / max(1, val_total)
        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"train_loss={train_loss:.4f} | train_acc={train_acc:.1f}% | "
              f"val_loss={val_loss_avg:.4f} | val_acc={val_acc:.1f}%", flush=True)

        if val_loss_avg < best_val:
            best_val = val_loss_avg
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "AVStressCNN",
                "class_names": ["no_stress", "audiovisual_stress_cues"],
                "input": {"video": [3, FRAMES_PER_CLIP, IMAGE_SIZE, IMAGE_SIZE],
                          "audio": [1, IMAGE_SIZE, IMAGE_SIZE]},
                "epochs_trained": epoch,
                "best_validation_loss": best_val,
                "validation_accuracy": val_acc,
                "training_clip_count": len(train_samples),
                "validation_clip_count": len(val_samples),
                "training_paths": [str(r[0]) for r in train_rows],
                "validation_paths": [str(r[0]) for r in val_rows],
                "label_note": "MAS weak annotations for facial/prosodic/audio stress cues; not clinical stress diagnoses.",
                "seed": SEED
            }, checkpoint)

    print("\nTRAINING FINISHED")
    print(f"Checkpoint: {checkpoint}")
    print(f"Usable clips: {len(prepared)} / {len(rows)}")
    print(f"Training: {len(train_samples)} | Validation: {len(val_samples)}")
    print(f"Skipped corrupt/unreadable clips: {len(failed)}")
    if failed:
        print("Skipped files:")
        for path, reason in failed[:10]:
            print(f" - {path.name}: {reason[:180]}")
    print("Validation metrics are a preliminary estimate; MAS labels are weak cue annotations.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nTRAINING STOPPED: {exc}", file=sys.stderr)
        raise
