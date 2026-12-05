
import time

from flask import (
    Blueprint,
    jsonify,
    render_template,
    Response
)
from src.app.eeg_service import get_eeg_results
from src.app.facial_stream import facial_stream
from src.app.voice_stream import voice_stream
from src.app.live_prediction_service import live_prediction_service
from src.app.session_service import (
    initialize_database,
    start_session,
    stop_session,
    get_session_history
)

from src.app.mas_av_service import mas_av_service


main = Blueprint("main", __name__)


@main.route("/")
def home():
    return render_template("index.html")


@main.route("/api/health")
def health():
    return jsonify({
        "application": "Multimodal AI-Based Stress Detection System",
        "status": "running",
        "facial_detection": "available",
        "voice_detection": "available",
        "eeg_model": "trained_separate_component",
        "fusion_model": "live_temporal_cnn",
        "mas_audiovisual_cnn": "available_separate_inference"
    })


# ----------------------------------
# FACIAL API
# ----------------------------------

@main.route("/api/facial/start", methods=["POST"])
def start_facial():
    facial_stream.start()

    return jsonify({
        "status": "starting",
        "message": "Facial monitoring requested"
    })


@main.route("/api/facial/stop", methods=["POST"])
def stop_facial():
    facial_stream.stop()

    return jsonify({
        "status": "stopped",
        "message": "Facial monitoring stopped"
    })


@main.route("/api/facial/status")
def facial_status():
    return jsonify(facial_stream.get_status())


@main.route("/api/facial/video")
def facial_video():

    def generate():

        while True:

            frame = facial_stream.get_frame()

            if frame is not None:

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame
                    + b"\r\n"
                )

            time.sleep(0.04)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ----------------------------------
# VOICE API
# ----------------------------------

@main.route("/api/voice/start", methods=["POST"])
def start_voice():

    voice_stream.start()

    return jsonify({
        "status": "starting",
        "message": "Voice monitoring requested"
    })


@main.route("/api/voice/stop", methods=["POST"])
def stop_voice():

    voice_stream.stop()

    return jsonify({
        "status": "stopped",
        "message": "Voice monitoring stopped"
    })


@main.route("/api/voice/status")
def voice_status():

    return jsonify(voice_stream.get_status())
@main.route("/api/eeg/results")
def eeg_results():
    try:
        return jsonify(get_eeg_results())

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500

    # Session management API

@main.route("/api/sessions/start", methods=["POST"])
def api_start_session():
    try:
        result = start_session()

        if not result["success"]:
            return jsonify(result), 409

        return jsonify(result)

    except Exception as error:
        return jsonify({"error": str(error)}), 500


@main.route("/api/sessions/stop", methods=["POST"])
def api_stop_session():
    try:
        result = stop_session()

        if not result["success"]:
            return jsonify(result), 400

        return jsonify(result)

    except Exception as error:
        return jsonify({"error": str(error)}), 500


@main.route("/api/sessions/history")
def api_session_history():
    try:
        return jsonify({
            "sessions": get_session_history()
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500

# ----------------------------------
# MAS AUDIOVISUAL CNN API
# ----------------------------------

@main.route("/api/mas/predict/<sample_id>")
def mas_predict_sample(sample_id):
    try:
        result = mas_av_service.predict_sample(sample_id)
        return jsonify(result)

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500


@main.route("/api/mas/status")
def mas_status():
    return jsonify({
        "model": "MAS AudioVisualCNN",
        "checkpoint_exists": mas_av_service.checkpoint_exists
            if hasattr(mas_av_service, "checkpoint_exists")
            else True,
        "device": str(mas_av_service.device),
        "classes": [
            "No Stress",
            "Joint Facial + Prosodic Stress Cue"
        ],
        "training_samples": 54,
        "validation_samples": 14
    })



# ----------------------------------
# LIVE MULTIMODAL STRESS CNN API
# ----------------------------------

@main.route("/api/stress/live")
def live_stress_status():
    return jsonify(live_prediction_service.get_status())

