from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, sosfiltfilt


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "eeg" / "sam40_cnn_v2_best.pth"

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]


class EEGStressCNNV2(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 15), padding=(1, 7), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.MaxPool2d((2, 4)),

            nn.Conv2d(16, 32, kernel_size=(3, 9), padding=(1, 4), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.MaxPool2d((2, 4)),

            nn.Conv2d(32, 64, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.ELU(),
            nn.MaxPool2d((2, 2)),

            nn.AdaptiveAvgPool2d((2, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 4, 128),
            nn.ELU(),
            nn.Dropout(0.40),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SAM40EEGPredictor:
    """
    Inference for the SAM40 task-derived EEG CNN.

    Input:
        A single EEG window with shape (32, 512), sampled at 128 Hz.

    Output:
        Three class probabilities and the predicted task-derived class.
    """

    def __init__(self, checkpoint_path=CHECKPOINT, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"EEG checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        self.model = EEGStressCNNV2(num_classes=3).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.epoch = checkpoint.get("epoch")
        self.validation_macro_f1 = checkpoint.get("validation_macro_f1")

        self.filter_sos = butter(
            4,
            [0.5, 45],
            btype="bandpass",
            fs=128,
            output="sos"
        )

    def preprocess(self, eeg_window):
        signal = np.asarray(eeg_window, dtype=np.float64)

        if signal.shape == (512, 32):
            signal = signal.T

        if signal.shape != (32, 512):
            raise ValueError(
                f"Expected EEG shape (32, 512), received {signal.shape}"
            )

        if not np.isfinite(signal).all():
            raise ValueError("EEG window contains NaN or infinite values.")

        signal = sosfiltfilt(self.filter_sos, signal, axis=1)

        mean = signal.mean(axis=1, keepdims=True)
        std = signal.std(axis=1, keepdims=True)
        signal = (signal - mean) / np.maximum(std, 1e-6)

        return torch.tensor(
            signal,
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, eeg_window):
        tensor = self.preprocess(eeg_window)
        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

        predicted_index = int(np.argmax(probabilities))

        return {
            "prediction": CLASS_NAMES[predicted_index],
            "class_index": predicted_index,
            "probabilities": {
                CLASS_NAMES[i]: round(float(probabilities[i]), 6)
                for i in range(3)
            },
            "model": "SAM40 EEG CNN V2",
            "model_epoch": self.epoch,
            "validation_macro_f1": self.validation_macro_f1,
            "label_type": "task-derived proxy labels",
            "clinical_diagnosis": False
        }


_predictor = None


def get_eeg_predictor():
    global _predictor
    if _predictor is None:
        _predictor = SAM40EEGPredictor()
    return _predictor


def predict_eeg_window(eeg_window):
    return get_eeg_predictor().predict(eeg_window)
