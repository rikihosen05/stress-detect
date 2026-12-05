
from flask import Blueprint, jsonify
from src.app.eeg_monitor_service import run_eeg_inference, get_eeg_result

eeg_monitor_bp = Blueprint("eeg_monitor", __name__)


@eeg_monitor_bp.route("/api/eeg/monitor", methods=["POST"])
def start_eeg_monitor():
    try:
        result = run_eeg_inference()
        return jsonify(result)
    except Exception as error:
        return jsonify({
            "success": False,
            "error": str(error),
            "source": "Pre-recorded SAM40 EEG sample",
            "live_eeg": False
        }), 500


@eeg_monitor_bp.route("/api/eeg/monitor/status", methods=["GET"])
def eeg_monitor_status():
    result = get_eeg_result()
    return jsonify(result or {
        "success": False,
        "message": "EEG inference has not run yet."
    })
