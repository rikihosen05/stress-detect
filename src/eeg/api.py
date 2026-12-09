from pathlib import Path

import numpy as np
from flask import Blueprint, request, jsonify

from src.eeg.feature_inference import get_feature_predictor

eeg_api = Blueprint("eeg_api", __name__, url_prefix="/api/eeg")

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]


@eeg_api.get("/status")
def eeg_status():
    try:
        predictor = get_feature_predictor()

        return jsonify({
            "success": True,
            "available": True,
            "model": "SAM40 EEG Feature SVM RBF",
            "test_accuracy": predictor.metrics.get("test_accuracy"),
            "test_balanced_accuracy": predictor.metrics.get(
                "test_balanced_accuracy"
            ),
            "test_macro_f1": predictor.metrics.get("test_macro_f1"),
            "classes": CLASS_NAMES,
            "label_type": "task-derived proxy labels",
            "clinical_diagnosis": False
        })

    except Exception as exc:
        return jsonify({
            "success": False,
            "available": False,
            "error": str(exc)
        }), 503


@eeg_api.post("/predict")
def eeg_predict():
    try:
        payload = request.get_json(silent=True) or {}
        eeg_data = payload.get("eeg")

        if eeg_data is None:
            return jsonify({
                "success": False,
                "error": "Missing EEG array. Expected 32 channels x 512 samples."
            }), 400

        signal = np.asarray(eeg_data, dtype=np.float32)

        if signal.shape not in ((32, 512), (512, 32)):
            return jsonify({
                "success": False,
                "error": f"Invalid EEG shape: {signal.shape}. Expected (32,512)."
            }), 400

        result = get_feature_predictor().predict(signal)

        return jsonify({
            "success": True,
            "result": result
        })

    except ValueError as exc:
        return jsonify({
            "success": False,
            "error": str(exc)
        }), 400

    except Exception as exc:
        return jsonify({
            "success": False,
            "error": str(exc)
        }), 500


@eeg_api.post("/predict_cnn")
def eeg_predict_cnn():
    """Preserves access to the original EEG CNN."""
    try:
        from src.eeg.sam40_inference import get_eeg_predictor

        payload = request.get_json(silent=True) or {}
        eeg_data = payload.get("eeg")

        if eeg_data is None:
            return jsonify({
                "success": False,
                "error": "Missing EEG array."
            }), 400

        signal = np.asarray(eeg_data, dtype=np.float32)

        if signal.shape not in ((32, 512), (512, 32)):
            return jsonify({
                "success": False,
                "error": f"Invalid EEG shape: {signal.shape}"
            }), 400

        result = get_eeg_predictor().predict(signal)

        return jsonify({
            "success": True,
            "result": result
        })

    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@eeg_api.get("/sample")
def eeg_sample():
    try:
        root = Path(__file__).resolve().parents[2]
        dataset_path = root / "data" / "processed" / "sam40_windows_v2.npz"

        with np.load(dataset_path) as dataset:
            sample = dataset["X_test"][0].astype(float).tolist()

        return jsonify({
            "success": True,
            "eeg": sample,
            "shape": [len(sample), len(sample[0])],
            "description": "Held-out SAM40 EEG demonstration sample"
        })

    except Exception as exc:
        return jsonify({
            "success": False,
            "error": str(exc)
        }), 500


@eeg_api.post("/compare")
def compare_eeg_with_live():
    from src.fusion.eeg_comparison import compare_predictions

    data = request.get_json(silent=True) or {}

    live_prediction = data.get("live_prediction")
    eeg_prediction = data.get("eeg_prediction")

    if not live_prediction or not eeg_prediction:
        return jsonify({
            "success": False,
            "error": "Both live_prediction and eeg_prediction are required."
        }), 400

    try:
        result = compare_predictions(
            live_prediction,
            eeg_prediction
        )
        return jsonify(result)

    except ValueError as exc:
        return jsonify({
            "success": False,
            "error": str(exc)
        }), 400
