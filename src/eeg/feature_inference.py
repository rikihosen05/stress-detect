from pathlib import Path
import json
import joblib
import numpy as np

from src.eeg.eeg_features import extract_features

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "results" / "accuracy_upgrade" /
    "best_eeg_feature_model.joblib"
)

METRICS_PATH = (
    ROOT / "results" / "accuracy_upgrade" /
    "best_eeg_feature_model_results.json"
)

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]


class SAM40EEGFeaturePredictor:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained EEG model not found: {MODEL_PATH}"
            )

        self.model = joblib.load(MODEL_PATH)

        self.metrics = {}
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

    def predict(self, eeg_window):
        signal = np.asarray(eeg_window, dtype=np.float32)

        if signal.shape == (512, 32):
            signal = signal.T

        if signal.shape != (32, 512):
            raise ValueError(
                f"Expected EEG shape (32,512), received {signal.shape}"
            )

        if not np.isfinite(signal).all():
            raise ValueError("EEG contains invalid values.")

        features = extract_features(signal)
        prediction = int(self.model.predict(features)[0])

        if prediction not in (0, 1, 2):
            raise ValueError(f"Unexpected class index: {prediction}")

        scores = None
        if hasattr(self.model, "decision_function"):
            raw = np.asarray(
                self.model.decision_function(features)
            ).reshape(-1)

            # Keep raw decision values separate from probabilities.
            scores = [round(float(v), 6) for v in raw]

        return {
            "prediction": CLASS_NAMES[prediction],
            "class_index": prediction,
            "probabilities": None,
            "decision_scores": scores,
            "model": self.metrics.get(
                "selected_model", "SAM40 optimized EEG classifier"
            ),
            "test_accuracy": self.metrics.get("test_accuracy"),
            "test_balanced_accuracy": self.metrics.get(
                "test_balanced_accuracy"
            ),
            "test_macro_f1": self.metrics.get("test_macro_f1"),
            "label_type": "task-derived proxy labels",
            "clinical_diagnosis": False
        }


_predictor = None


def get_feature_predictor():
    global _predictor

    if _predictor is None:
        _predictor = SAM40EEGFeaturePredictor()

    return _predictor
