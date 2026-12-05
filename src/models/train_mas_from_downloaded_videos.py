"""Prepare annotated MAS clips from already-downloaded source videos and train pilot CNNs.

This script does NOT download anything. It:
1) Reads the existing MAS joint audiovisual clip manifest.
2) Finds matching source videos already present locally.
3) Extracts each annotated interval into MP4 + mono 16 kHz WAV + 30 frames.
4) Writes the processed clip manifest expected by the MAS feature extractor.
5) Extracts 10x30 facial and 7x10 voice sequences.
6) Trains facial-only, voice-only and audiovisual binary CNN pilot models.

Targets are annotation cues, not stress intensity:
  0 = no-stress annotation
  1 = joint facial-stress + prosodic-stress annotations

Only training-set fit is reported. No independent test performance is claimed.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from math import gcd
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, TensorDataset

from src.facial.face_detector import FaceDetector
from src.facial.feature_extractor import FacialFeatureExtractor
from src.voice.feature_extractor import VoiceFeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
MAS_DIR = ROOT / "data" / "processed" / "mas"
BASE_MANIFEST = MAS_DIR / "mas_joint_av_manifest.csv"
DATASET_DIR = MAS_DIR / "joint_av_dataset"
SAMPLES_DIR = DATASET_DIR / "samples"
OUTPUT_DIR = ROOT / "models" / "mas"
SOURCE_DIRS = [
    ROOT / "data" / "raw" / "mas_source_videos",
    ROOT / "data" / "raw" / "mas",
    Path.home() / "Downloads" / "MAS_dataset_review" / "MAS_dataset-main" / "MAS" / "temp",
    Path.home() / "Downloads" / "MAS_dataset_review" / "MAS_dataset-main" / "MAS",
]
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
FRAMES_PER_CLIP = 30
EPOCHS = 80
BATCH_SIZE = 4
SEED = 42
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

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


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")[:100] or "source_video"


def normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def run_ffmpeg(args: list[str]) -> None:
    import subprocess
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "FFmpeg failed")[-2500:])


def youtube_id(url: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{6,})", str(url))
    return match.group(1) if match else ""


def discover_source_videos() -> list[Path]:
    found: dict[str, Path] = {}
    for folder in SOURCE_DIRS:
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS and path.stat().st_size > 100_000:
                # Ignore already extracted individual annotated samples.
                if "joint_av_dataset" in str(path).lower() or "samples" in path.parts:
                    continue
                key = str(path.resolve()).lower()
                found[key] = path
    return sorted(found.values(), key=lambda p: (p.parent.as_posix().lower(), p.name.lower()))


def find_source_for_row(source_name: str, url: str, videos: list[Path]) -> Path | None:
    target = normalized_name(safe_name(source_name))
    yt_id = youtube_id(url).lower()
    exact = []
    partial = []
    for path in videos:
        stem_norm = normalized_name(path.stem)
        if stem_norm == target:
            exact.append(path)
        elif yt_id and yt_id in path.name.lower():
            partial.append(path)
        elif target and (target in stem_norm or stem_norm in target):
            partial.append(path)
    matches = exact or partial
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_size, reverse=True)
    return matches[0]


def sample_complete(sample_dir: Path) -> bool:
    return (
        (sample_dir / "video.mp4").is_file()
        and (sample_dir / "video.mp4").stat().st_size > 10_000
        and (sample_dir / "audio.wav").is_file()
        and (sample_dir / "audio.wav").stat().st_size > 1_000
        and len(list((sample_dir / "frames").glob("frame_*.jpg"))) == FRAMES_PER_CLIP
    )


def prepare_clip(source_path: Path, row: pd.Series, sample_id: str) -> dict:
    sample_dir = SAMPLES_DIR / sample_id
    frames_dir = sample_dir / "frames"
    sample_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    video_out = sample_dir / "video.mp4"
    audio_out = sample_dir / "audio.wav"

    if sample_complete(sample_dir):
        return {
            "status": "ready",
            "video_path": video_out.relative_to(ROOT).as_posix(),
            "audio_path": audio_out.relative_to(ROOT).as_posix(),
            "frames_dir": frames_dir.relative_to(ROOT).as_posix(),
            "frame_count": FRAMES_PER_CLIP,
            "error": "",
        }

    start = float(row["start_seconds"])
    duration = float(row["duration_seconds"])
    if start < 0 or duration <= 0:
        raise ValueError(f"Invalid clip interval start={start}, duration={duration}")

    run_ffmpeg([
        "-ss", f"{start:.3f}", "-i", str(source_path),
        "-t", f"{duration:.3f}",
        "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
        "-movflags", "+faststart", str(video_out),
    ])
    if not video_out.exists() or video_out.stat().st_size <= 10_000:
        raise RuntimeError("Extracted clip missing or too small")

    run_ffmpeg([
        "-i", str(video_out), "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(audio_out),
    ])
    if not audio_out.exists() or audio_out.stat().st_size <= 1_000:
        raise RuntimeError("Audio extraction failed or produced empty WAV")

    cap = cv2.VideoCapture(str(video_out))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open extracted clip")
    saved = 0
    try:
        frame_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_total < FRAMES_PER_CLIP:
            raise RuntimeError(f"Clip has only {frame_total} frames; need {FRAMES_PER_CLIP}")
        positions = np.linspace(0, frame_total - 1, FRAMES_PER_CLIP).round().astype(int)
        for i, pos in enumerate(positions, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
            ok, frame = cap.read()
            if ok and frame is not None:
                if cv2.imwrite(str(frames_dir / f"frame_{i:04d}.jpg"), frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    saved += 1
    finally:
        cap.release()
    if saved != FRAMES_PER_CLIP:
        raise RuntimeError(f"Saved {saved}/{FRAMES_PER_CLIP} frames")

    return {
        "status": "ready",
        "video_path": video_out.relative_to(ROOT).as_posix(),
        "audio_path": audio_out.relative_to(ROOT).as_posix(),
        "frames_dir": frames_dir.relative_to(ROOT).as_posix(),
        "frame_count": saved,
        "error": "",
    }


class TemporalEncoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, 16, 3, padding=1),
            nn.GroupNorm(4, 16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 3, padding=1),
            nn.GroupNorm(4, 32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )

    def forward(self, x):
        return self.network(x)


class TemporalCNN(nn.Module):
    def __init__(self, channels: int, classes: int = 2):
        super().__init__()
        self.encoder = TemporalEncoder(channels)
        self.classifier = nn.Sequential(
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.25), nn.Linear(16, classes)
        )

    def forward(self, x):
        return self.classifier(self.encoder(x))


class AudiovisualCNN(nn.Module):
    def __init__(self, classes: int = 2):
        super().__init__()
        self.facial_encoder = TemporalEncoder(10)
        self.voice_encoder = TemporalEncoder(7)
        self.fusion = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.30), nn.Linear(32, classes)
        )

    def forward(self, facial, voice):
        return self.fusion(torch.cat([
            self.facial_encoder(facial), self.voice_encoder(voice)
        ], dim=1))


def extract_facial_sequence(frames_dir: Path, detector, extractor):
    paths = sorted(frames_dir.glob("frame_*.jpg"))
    if len(paths) != FRAMES_PER_CLIP:
        raise ValueError(f"Expected 30 frames, found {len(paths)} in {frames_dir}")
    if hasattr(extractor, "previous_nose_position"):
        extractor.previous_nose_position = None
    rows = []
    for path in paths:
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
        try:
            vector = np.asarray([features[name] for name in FACIAL_NAMES], dtype=np.float32)
        except (TypeError, KeyError, ValueError):
            rows.append(None)
            continue
        rows.append(vector if np.isfinite(vector).all() else None)
    valid = np.asarray([x is not None for x in rows])
    valid_count = int(valid.sum())
    if valid_count < 20:
        raise ValueError(f"Only {valid_count}/30 frames have valid landmarks")
    matrix = np.full((30, 10), np.nan, dtype=np.float32)
    for i, value in enumerate(rows):
        if value is not None:
            matrix[i] = value
    for col in range(10):
        good = np.isfinite(matrix[:, col])
        matrix[:, col] = np.interp(np.arange(30), np.arange(30)[good], matrix[good, col])
    return matrix.T.copy(), valid_count


def extract_voice_sequence(audio_path: Path, extractor):
    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
    if len(audio) < 16000:
        raise ValueError("Audio shorter than one second")
    boundaries = np.linspace(0, len(audio), 11).round().astype(int)
    columns = []
    for i in range(10):
        segment = audio[boundaries[i]:boundaries[i + 1]]
        features = extractor.extract(segment)
        if features is None:
            values = np.zeros(7, dtype=np.float32)
        else:
            values = np.asarray([features[name] for name in VOICE_NAMES], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid voice features in segment {i + 1}")
        columns.append(values)
    return np.stack(columns, axis=1).astype(np.float32)


def normalize_sequences(x: np.ndarray):
    mean = x.mean(axis=(0, 2), keepdims=True)
    std = x.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def train_one(name, model, inputs, labels, device):
    model = model.to(device)
    ds = TensorDataset(*inputs, labels) if len(inputs) == 2 else TensorDataset(inputs[0], labels)
    loader = DataLoader(ds, batch_size=min(BATCH_SIZE, len(ds)), shuffle=True)
    counts = np.bincount(labels.cpu().numpy(), minlength=2)
    weights = len(ds) / (2.0 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for batch in loader:
            if len(inputs) == 2:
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
            logits = model(inputs[0].to(device), inputs[1].to(device)) if len(inputs) == 2 else model(inputs[0].to(device))
            accuracy = float((logits.argmax(1).cpu() == labels.cpu()).float().mean())
        loss_value = total_loss / max(seen, 1)
        history.append({"epoch": epoch, "loss": loss_value, "training_accuracy": accuracy})
        if epoch == 1 or epoch % 10 == 0:
            print(f"{name} | Epoch {epoch:03d}/{EPOCHS} | loss={loss_value:.4f} | training accuracy={accuracy*100:.2f}%")
    return model, history, accuracy


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not BASE_MANIFEST.exists():
        raise FileNotFoundError(f"Base MAS manifest missing: {BASE_MANIFEST}")

    df = pd.read_csv(BASE_MANIFEST).sort_values(
        ["source_video", "start_seconds", "clip_filename"]
    ).reset_index(drop=True)
    required = {"clip_filename", "source_video", "youtube_url", "start_seconds", "duration_seconds", "binary_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Base manifest is missing columns: {sorted(missing)}")
    df = df[df["binary_label"].isin([0, 1])].copy().reset_index(drop=True)
    df["sample_id"] = [f"mas_{i:04d}" for i in range(1, len(df) + 1)]
    df["label_name"] = df["binary_label"].astype(int).map(LABEL_NAMES)

    videos = discover_source_videos()
    print("\nMAS TRAINING FROM ALREADY DOWNLOADED SOURCE VIDEOS")
    print("=" * 62)
    print("Correct Python environment:", __import__("sys").executable)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Base annotated clips:", len(df))
    print("Local source video files discovered:", len(videos))
    for p in videos:
        print("  ", p)

    # Match locally downloaded videos to source-video keys in the MAS manifest.
    source_path_map = {}
    for source, group in df.groupby("source_video", sort=False):
        url = str(group.iloc[0]["youtube_url"])
        path = find_source_for_row(source, url, videos)
        if path:
            source_path_map[source] = path

    print("Matched MAS source videos:", len(source_path_map))
    if not source_path_map:
        expected = SOURCE_DIRS[0]
        raise RuntimeError(
            "No downloaded source videos matched the MAS source list. "
            f"Place the five source MP4 files in: {expected}. "
            "Keep their source names (or the YouTube video ID) in the filenames."
        )

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    output_rows = []
    matched_df = df[df["source_video"].isin(source_path_map)].copy()
    print("Annotated clips belonging to downloaded sources:", len(matched_df))

    for source_num, (source, group) in enumerate(matched_df.groupby("source_video", sort=False), start=1):
        source_path = source_path_map[source]
        print(f"\nSOURCE [{source_num}/{len(source_path_map)}]: {source}")
        for _, row in group.iterrows():
            sid = row["sample_id"]
            try:
                result = prepare_clip(source_path, row, sid)
                status = result["status"]
                error = result["error"]
                print(f"  {sid}: {status} ({result['frame_count']} frames)")
            except Exception as exc:
                result = {"status": "failed", "video_path": "", "audio_path": "", "frames_dir": "", "frame_count": 0, "error": str(exc)}
                print(f"  {sid}: FAILED: {exc}")
            output_rows.append({
                "sample_id": sid,
                "source_video": source,
                "clip_filename": row["clip_filename"],
                "start_seconds": float(row["start_seconds"]),
                "duration_seconds": float(row["duration_seconds"]),
                "annotations": str(row.get("annotations", "")),
                "binary_label": int(row["binary_label"]),
                "label_name": row["label_name"],
                "status": result["status"],
                "video_path": result["video_path"],
                "audio_path": result["audio_path"],
                "frames_dir": result["frames_dir"],
                "frame_count": result["frame_count"],
                "error": result["error"],
            })
        time.sleep(0.2)

    manifest_path = DATASET_DIR / "mas_joint_av_dataset.csv"
    prepared_manifest = pd.DataFrame(output_rows)
    prepared_manifest.to_csv(manifest_path, index=False)
    ready = prepared_manifest[prepared_manifest["status"] == "ready"].copy().reset_index(drop=True)
    print("\nPREPARATION SUMMARY")
    print("=" * 50)
    print("Matched sources:", len(source_path_map))
    print("Clips considered:", len(prepared_manifest))
    print("Prepared clips:", len(ready))
    if not ready.empty:
        print("Class counts:", dict(Counter(ready["binary_label"].astype(int))))
    print("Prepared manifest:", manifest_path)

    if ready.empty:
        raise RuntimeError("None of the downloaded videos produced usable annotated clips.")
    if ready["binary_label"].nunique() < 2:
        raise RuntimeError(
            "The prepared clips contain only one annotation class. "
            "A binary CNN requires both no-stress and joint stress-cue clips. "
            "Download source videos that include both classes."
        )

    # Extract feature sequences from every prepared clip.
    detector = FaceDetector()
    face_extractor = FacialFeatureExtractor()
    voice_extractor = VoiceFeatureExtractor(sample_rate=16000)
    F, V, labels, kept, valid_counts, rejected = [], [], [], [], [], []
    try:
        for i, row in enumerate(ready.itertuples(index=False), start=1):
            print(f"\nFEATURE EXTRACTION [{i}/{len(ready)}] {row.sample_id} | {row.label_name}")
            try:
                face_seq, valid_count = extract_facial_sequence(ROOT / row.frames_dir, detector, face_extractor)
                voice_seq = extract_voice_sequence(ROOT / row.audio_path, voice_extractor)
                F.append(face_seq)
                V.append(voice_seq)
                labels.append(int(row.binary_label))
                kept.append(row._asdict())
                valid_counts.append(valid_count)
                print(f"  Accepted | face={face_seq.shape} voice={voice_seq.shape} valid_frames={valid_count}/30")
            except Exception as exc:
                rejected.append({"sample_id": row.sample_id, "error": str(exc)})
                print(f"  REJECTED: {exc}")
    finally:
        detector.close()

    if not kept:
        raise RuntimeError("No prepared clips produced valid facial and voice features.")
    F = np.stack(F).astype(np.float32)
    V = np.stack(V).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if len(np.unique(y)) < 2:
        raise RuntimeError("Feature extraction left only one class; cannot train binary CNNs.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    kept_df = pd.DataFrame(kept)
    np.savez_compressed(
        OUTPUT_DIR / "mas_binary_feature_cache.npz",
        facial=F, voice=V, labels=y,
        source_videos=kept_df["source_video"].astype(str).to_numpy(),
        sample_ids=kept_df["sample_id"].astype(str).to_numpy(),
        valid_face_frames=np.asarray(valid_counts, dtype=np.int32),
    )
    kept_df.to_csv(OUTPUT_DIR / "mas_binary_training_manifest.csv", index=False)
    pd.DataFrame(rejected, columns=["sample_id", "error"]).to_csv(OUTPUT_DIR / "mas_rejected_clips.csv", index=False)

    F_norm, F_mean, F_std = normalize_sequences(F)
    V_norm, V_mean, V_std = normalize_sequences(V)
    Ft = torch.tensor(F_norm, dtype=torch.float32)
    Vt = torch.tensor(V_norm, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    print("\nTRAINING DATA")
    print("=" * 50)
    print("Usable clips:", len(y))
    print("Source videos:", kept_df["source_video"].nunique())
    print("Facial tensor:", tuple(Ft.shape))
    print("Voice tensor:", tuple(Vt.shape))
    print("Class counts:", dict(Counter(y.tolist())))

    experiments = [
        ("facial", TemporalCNN(10), (Ft,), {"mean": F_mean, "std": F_std}, "(N,10,30)"),
        ("voice", TemporalCNN(7), (Vt,), {"mean": V_mean, "std": V_std}, "(N,7,10)"),
        ("audiovisual", AudiovisualCNN(), (Ft, Vt), {"facial_mean": F_mean, "facial_std": F_std, "voice_mean": V_mean, "voice_std": V_std}, "facial (N,10,30) + voice (N,7,10)"),
    ]
    summary = {
        "dataset": "MAS",
        "task": "binary annotated stress-cue classification",
        "labels": LABEL_NAMES,
        "num_usable_clips": int(len(y)),
        "num_source_videos": int(kept_df["source_video"].nunique()),
        "class_counts": {str(k): int(v) for k, v in Counter(y.tolist()).items()},
        "independent_test_performed": False,
        "evaluation_note": "Training-set fit only; pilot subset from locally downloaded source videos; no independent generalization claim.",
        "models": {},
    }
    for name, model, inputs, norm, description in experiments:
        print(f"\nTRAINING {name.upper()} CNN")
        model = model.to(device)
        dataset = TensorDataset(*inputs, yt) if len(inputs) == 2 else TensorDataset(inputs[0], yt)
        loader = DataLoader(dataset, batch_size=min(BATCH_SIZE, len(dataset)), shuffle=True)
        counts = np.bincount(y, minlength=2)
        class_weights = len(y) / (2.0 * np.maximum(counts, 1))
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
        history = []
        train_accuracy = 0.0
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss, seen = 0.0, 0
            for batch in loader:
                if len(inputs) == 2:
                    bx1, bx2, by = [v.to(device) for v in batch]
                    logits = model(bx1, bx2)
                else:
                    bx, by = [v.to(device) for v in batch]
                    logits = model(bx)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item()) * len(by)
                seen += len(by)
            model.eval()
            with torch.no_grad():
                logits = model(Ft.to(device), Vt.to(device)) if name == "audiovisual" else model((Ft if name == "facial" else Vt).to(device))
                train_accuracy = float((logits.argmax(1).cpu() == yt).float().mean())
            mean_loss = total_loss / max(seen, 1)
            history.append({"epoch": epoch, "loss": mean_loss, "training_accuracy": train_accuracy})
            if epoch == 1 or epoch % 10 == 0:
                print(f"Epoch {epoch:03d}/{EPOCHS} | loss={mean_loss:.4f} | training accuracy={train_accuracy*100:.2f}%")
        checkpoint = {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_type": name,
            "input_description": description,
            "labels": LABEL_NAMES,
            "normalization": {k: torch.tensor(v) for k, v in norm.items()},
            "num_samples": int(len(y)),
            "source_videos": sorted(kept_df["source_video"].astype(str).unique().tolist()),
            "independent_test_performed": False,
            "target_definition": "0=no-stress annotation; 1=joint facial-stress and prosodic-stress annotation; not stress intensity.",
        }
        ckpt = OUTPUT_DIR / f"mas_{name}_cnn_binary.pth"
        torch.save(checkpoint, ckpt)
        pd.DataFrame(history).to_csv(OUTPUT_DIR / f"mas_{name}_training_history.csv", index=False)
        summary["models"][name] = {
            "checkpoint": ckpt.relative_to(ROOT).as_posix(),
            "final_training_accuracy": train_accuracy,
            "final_training_loss": history[-1]["loss"],
            "epochs": EPOCHS,
        }
        print("Saved:", ckpt)

    summary_path = OUTPUT_DIR / "mas_binary_training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nMAS PILOT TRAINING COMPLETED")
    print("=" * 60)
    print("Usable clips:", len(y))
    print("Unique source videos:", kept_df["source_video"].nunique())
    print("Facial checkpoint:", OUTPUT_DIR / "mas_facial_cnn_binary.pth")
    print("Voice checkpoint:", OUTPUT_DIR / "mas_voice_cnn_binary.pth")
    print("Audiovisual checkpoint:", OUTPUT_DIR / "mas_audiovisual_cnn_binary.pth")
    print("Summary:", summary_path)
    print("NOTE: These are training-set fit numbers, not independent test accuracy.")
    print("NOTE: MAS positive class means joint annotated facial/prosodic cues, not High Stress.")


if __name__ == "__main__":
    main()
