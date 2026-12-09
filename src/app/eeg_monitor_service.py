from pathlib import Path
import numpy as np

from src.eeg.feature_inference import get_feature_predictor

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "sam40_windows_v2.npz"

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]

_result = None


def run_eeg_inference():
    """
    Run the trained SAM40 feature-based SVM on a held-out EEG window.

    This is prerecorded EEG dataset inference, not live EEG acquisition.
    """

    global _result

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"SAM40 v2 dataset not found: {DATA_FILE}"
        )

    with np.load(DATA_FILE, allow_pickle=True) as data:
        if "X_test" not in data.files:
            raise ValueError(
                "SAM40 v2 dataset does not contain X_test."
            )

        if len(data["X_test"]) == 0:
            raise ValueError("SAM40 held-out test set is empty.")

        sample = np.asarray(data["X_test"][0], dtype=np.float32)

    if sample.shape == (512, 32):
        sample = sample.T

    if sample.shape != (32, 512):
        raise ValueError(
            f"Unexpected EEG sample shape: {sample.shape}; expected (32,512)."
        )

    predictor = get_feature_predictor()
    prediction = predictor.predict(sample)

    label = prediction["prediction"]
    class_index = prediction["class_index"]

    _result = {
        "success": True,
        "prediction": class_index,
        "class_index": class_index,
        "label": label,

        # SVC was trained without probability=True.
        # Do not present decision scores as calibrated probabilities.
        "confidence": None,
        "confidence_available": False,

        "decision_scores": prediction.get("decision_scores"),

        "model": "SAM40 EEG Feature SVM RBF",
        "test_accuracy": prediction.get("test_accuracy"),
        "test_balanced_accuracy": prediction.get(
            "test_balanced_accuracy"
        ),
        "test_macro_f1": prediction.get("test_macro_f1"),

        "source": "Held-out prerecorded SAM40 EEG sample",
        "live_eeg": False,
        "label_type": "task-derived proxy labels",
        "clinical_diagnosis": False
    }

    return _result


def get_eeg_result():
    return _result
