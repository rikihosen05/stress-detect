
import os
import numpy as np
from flask import Blueprint, jsonify

isti_bp = Blueprint("isti_analysis", __name__)

DATA_PATH = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "StressNet-Detecting-stress-from-thermal-videos",
    "data",
    "isti_labels",
    "sample_isti.npy"
)

@isti_bp.route("/api/eeg/isti-summary", methods=["GET"])
def isti_summary():
    try:
        values = np.load(DATA_PATH).astype(np.float64)
        q1, q2 = np.quantile(values, [1/3, 2/3])
        labels = np.digitize(values, [q1, q2])

        names = ["No Stress", "Low Stress", "High Stress"]
        classes = []

        for i, name in enumerate(names):
            group = values[labels == i]
            classes.append({
                "class_id": i,
                "label": name,
                "observations": int(len(group)),
                "percentage": round(float(len(group) / len(values) * 100), 2),
                "mean": round(float(group.mean()), 6),
                "minimum": round(float(group.min()), 6),
                "maximum": round(float(group.max()), 6)
            })

        return jsonify({
            "success": True,
            "dataset": "StressNet ISTI sample",
            "total_observations": int(len(values)),
            "classes": classes,
            "thresholds": {
                "no_stress_max": round(float(q1), 6),
                "low_stress_max": round(float(q2), 6)
            }
        })

    except Exception as error:
        return jsonify({"success": False, "error": str(error)}), 500
