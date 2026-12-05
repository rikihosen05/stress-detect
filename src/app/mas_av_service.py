from pathlib import Path
import threading

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import spectrogram


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "mas" / "joint_av_dataset"
CSV_PATH = DATA_DIR / "mas_joint_av_dataset.csv"
CHECKPOINT_PATH = ROOT / "models" / "mas" / "mas_joint_av_cnn_intended_54.pth"


class AudioVisualCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.video_net = nn.Sequential(
            nn.Conv3d(3, 16, 3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
            nn.Flatten()
        )

        self.audio_net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1)
        )

    def forward(self, video, audio):
        video_features = self.video_net(video)
        audio_features = self.audio_net(audio)

        combined = torch.cat(
            [video_features, audio_features],
            dim=1
        )

        return self.classifier(combined).squeeze(1)


class MASAVService:

    CLASS_NAMES = {
        0: "No Stress",
        1: "Joint Facial + Prosodic Stress Cue"
    }

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.lock = threading.Lock()
        self.model = None
        self.checkpoint = None

    def load_model(self):
        if self.model is not None:
            return

        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(
                f"MAS checkpoint not found: {CHECKPOINT_PATH}"
            )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True
        )

        model = AudioVisualCNN()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()

        self.model = model
        self.checkpoint = checkpoint

        print("MAS audiovisual CNN loaded.")
        print("Device:", self.device)

    @staticmethod
    def _resolve_sample_path(value):
        path = Path(str(value))
        return path if path.is_absolute() else ROOT / path

    @staticmethod
    def _load_video(path):
        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total <= 0:
            cap.release()
            raise RuntimeError(f"Video contains no frames: {path}")

        indices = np.linspace(
            0, max(total - 1, 0), 8
        ).astype(int)

        frames = []

        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()

            if not ok:
                frame = np.zeros(
                    (64, 64, 3), dtype=np.uint8
                )
            else:
                frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )
                frame = cv2.resize(frame, (64, 64))

            frames.append(frame)

        cap.release()

        array = np.asarray(frames, dtype=np.float32) / 255.0

        return torch.from_numpy(array).permute(3, 0, 1, 2)

    @staticmethod
    def _load_audio(path):
        sample_rate, audio = wavfile.read(str(path))

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        audio = audio.astype(np.float32)

        peak = np.max(np.abs(audio)) if len(audio) else 0

        if peak > 0:
            audio /= peak

        if len(audio) < 512:
            audio = np.pad(audio, (0, 512 - len(audio)))

        _, _, spec = spectrogram(
            audio,
            fs=sample_rate,
            nperseg=512,
            noverlap=256,
            mode="magnitude"
        )

        spec = np.log1p(spec * 1000).astype(np.float32)
        spec = cv2.resize(spec, (64, 64))
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)

        return torch.from_numpy(spec).unsqueeze(0)

    def predict_sample(self, sample_id):
        self.load_model()

        if not CSV_PATH.is_file():
            raise FileNotFoundError(
                f"Dataset CSV not found: {CSV_PATH}"
            )

        df = pd.read_csv(CSV_PATH)

        matches = df[
            (df["sample_id"].astype(str) == str(sample_id))
            & (df["status"].astype(str).str.lower() == "ready")
        ]

        if matches.empty:
            raise ValueError(
                f"Ready sample not found: {sample_id}"
            )

        row = matches.iloc[0]

        video_path = self._resolve_sample_path(
            row["video_path"]
        )
        audio_path = self._resolve_sample_path(
            row["audio_path"]
        )

        if not video_path.is_file() or not audio_path.is_file():
            raise FileNotFoundError(
                f"Video or audio missing for {sample_id}"
            )

        video = self._load_video(video_path).unsqueeze(0)
        audio = self._load_audio(audio_path).unsqueeze(0)

        video = video.to(self.device)
        audio = audio.to(self.device)

        with self.lock:
            with torch.no_grad():
                logit = self.model(video, audio)
                stress_probability = torch.sigmoid(logit)[0].item()

        probabilities = {
            "No Stress": 1.0 - stress_probability,
            "Joint Facial + Prosodic Stress Cue": stress_probability
        }

        predicted_class = int(stress_probability >= 0.5)

        return {
            "sample_id": str(sample_id),
            "predicted_class": predicted_class,
            "predicted_label": self.CLASS_NAMES[predicted_class],
            "confidence": probabilities[
                self.CLASS_NAMES[predicted_class]
            ],
            "probabilities": probabilities,
            "reference_label": self.CLASS_NAMES[
                int(row["binary_label"])
            ],
            "model": "MAS AudioVisualCNN",
            "device": str(self.device),
            "training_samples": self.checkpoint["training_samples"],
            "validation_samples": self.checkpoint["validation_samples"],
            "note": (
                "Prediction of audiovisual stress cues from a "
                "processed dataset clip. Not a clinical diagnosis "
                "or an independent test result."
            )
        }


mas_av_service = MASAVService()
