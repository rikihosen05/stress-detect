
from pathlib import Path
import numpy as np
import torch
from src.models.eeg_cnn import EEGStressCNN

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "sam40_windows.npz"
MODEL_FILE = ROOT / "models" / "eeg" / "eeg_cnn_best.pth"

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = None
_result = None


def load_eeg_model():
    global _model

    if _model is not None:
        return _model

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"EEG checkpoint not found: {MODEL_FILE}")

    model = EEGStressCNN()

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=_device,
        weights_only=False
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    model.to(_device)
    model.eval()

    _model = model
    return _model


def run_eeg_inference():
    global _result

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"SAM40 dataset not found: {DATA_FILE}")

    data = np.load(DATA_FILE)

    x_key = next(
        (k for k in ("X_test", "x_test", "X", "x", "windows") if k in data.files),
        None
    )

    if x_key is None:
        raise ValueError("No recognized EEG input array in SAM40 dataset.")

    X = np.asarray(data[x_key], dtype=np.float32)

    if len(X.shape) < 3:
        raise ValueError(f"Unexpected EEG data shape: {X.shape}")

    # Use a held-out test sample when available.
    sample = X[0:1]

    # Match the model's expected input layout.
    if sample.ndim == 3 and sample.shape[1] != 32 and sample.shape[2] == 32:
        sample = np.transpose(sample, (0, 2, 1))

    tensor = torch.tensor(sample, dtype=torch.float32, device=_device)

    model = load_eeg_model()

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted = int(probabilities.argmax().item())

    _result = {
        "success": True,
        "prediction": predicted,
        "label": CLASS_NAMES[predicted],
        "confidence": round(float(probabilities[predicted].item()) * 100, 2),
        "probabilities": {
            CLASS_NAMES[i]: round(float(probabilities[i].item()) * 100, 2)
            for i in range(3)
        },
        "source": "Pre-recorded SAM40 EEG sample",
        "live_eeg": False
    }

    return _result


def get_eeg_result():
    return _result
