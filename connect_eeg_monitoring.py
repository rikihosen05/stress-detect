from pathlib import Path
import re

ROOT = Path.cwd()
JS = ROOT / "src/app/static/js/dashboard.js"
MODEL = ROOT / "src/models/eeg_cnn.py"
CHECKPOINT = ROOT / "models/eeg/eeg_cnn_best.pth"
DATA = ROOT / "data/processed/sam40_windows.npz"

if not JS.exists() or not MODEL.exists():
    raise SystemExit("Required project files are missing.")

if not CHECKPOINT.exists() or not DATA.exists():
    raise SystemExit("EEG checkpoint or SAM40 dataset is missing.")

# --------------------------------------------------
# 1. CREATE EEG INFERENCE SERVICE
# --------------------------------------------------

service = ROOT / "src/app/eeg_monitor_service.py"

service.write_text(r'''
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
''', encoding="utf-8")

# --------------------------------------------------
# 2. CREATE EEG API BLUEPRINT
# --------------------------------------------------

api = ROOT / "src/app/eeg_monitor_routes.py"

api.write_text(r'''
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
''', encoding="utf-8")

# --------------------------------------------------
# 3. REGISTER API BLUEPRINT
# --------------------------------------------------

init = ROOT / "src/app/__init__.py"

if init.exists():
    content = init.read_text(encoding="utf-8-sig")

    if "eeg_monitor_bp" not in content:
        match = re.search(r"(?m)^([ \t]*)return app\s*$", content)

        if match:
            indent = match.group(1)
            registration = (
                f"{indent}from src.app.eeg_monitor_routes import eeg_monitor_bp\n"
                f"{indent}app.register_blueprint(eeg_monitor_bp)\n"
            )
            content = content[:match.start()] + registration + content[match.start():]
            init.write_text(content, encoding="utf-8")
        else:
            print("WARNING: Could not automatically register EEG blueprint.")
            print("Use the existing Flask app registration manually if needed.")
    else:
        print("EEG blueprint already registered.")

# --------------------------------------------------
# 4. ADD EEG RESULT PANEL TO DASHBOARD
# --------------------------------------------------

html = ROOT / "src/app/templates/index.html"

if html.exists():
    content = html.read_text(encoding="utf-8-sig")

    if "eegMonitoringResultPanel" not in content:
        panel = """
<div id="eegMonitoringResultPanel" class="panel" style="margin:20px 0;padding:20px;">
    <h3>PRERECORDED EEG CNN RESULT</h3>
    <p id="eegMonitoringSource">SAM40 offline evaluation sample</p>
    <h2 id="eegMonitoringPrediction">Waiting for monitoring...</h2>
    <p id="eegMonitoringConfidence">Confidence: --</p>
    <p id="eegMonitoringAgreement">Comparison: Waiting for live prediction</p>
    <small>EEG prediction uses prerecorded data, not a live EEG headset.</small>
</div>
"""
        # Place panel in the live monitoring section if identifiable.
        match = re.search(r'<div[^>]+id=["\']liveView["\'][^>]*>', content)

        if match:
            end = content.find("</div>", match.end())
            if end != -1:
                content = content[:end + 6] + panel + content[end + 6:]
                html.write_text(content, encoding="utf-8")
                print("EEG result panel added to live dashboard.")
            else:
                print("WARNING: Live panel insertion point not found.")
        else:
            print("WARNING: liveView not found; panel not injected.")
    else:
        print("EEG result panel already exists.")
else:
    print("WARNING: index.html not found.")

# --------------------------------------------------
# 5. CONNECT EEG INFERENCE TO MAIN START MONITORING
# --------------------------------------------------

js = JS.read_text(encoding="utf-8-sig")

marker = "// SAM40_EEG_START_MONITORING_INTEGRATION"

if marker not in js:
    # Add EEG call after the existing camera and microphone start requests.
    anchor = 'const results = await Promise.allSettled(['

    if anchor not in js:
        raise SystemExit("Could not locate main monitoring start handler.")

    # Keep existing camera and microphone starts unchanged.
    # EEG call runs independently after their start requests.
    replacement = anchor

    js = js.replace(anchor, replacement, 1)

    # Inject after Promise.allSettled call closes.
    pattern = r'(const results = await Promise\.allSettled\(\[\s*fetch\("/api/facial/start",\s*\{ method: "POST" \}\),\s*fetch\("/api/voice/start",\s*\{ method: "POST" \}\)\s*\]\);)'

    match = re.search(pattern, js)

    if not match:
        raise SystemExit(
            "Could not safely locate the camera/microphone startup block. "
            "Existing JavaScript was not overwritten."
        )

    eeg_code = r'''

        // SAM40_EEG_START_MONITORING_INTEGRATION
        // Run prerecorded EEG CNN inference separately.
        runMonitoringEEG();
'''

    js = js[:match.end()] + eeg_code + js[match.end():]

    js += r'''

// SAM40 EEG monitoring result
async function runMonitoringEEG() {
    const prediction = document.getElementById("eegMonitoringPrediction");
    const confidence = document.getElementById("eegMonitoringConfidence");
    const agreement = document.getElementById("eegMonitoringAgreement");

    if (prediction) prediction.textContent = "Running EEG CNN...";
    if (confidence) confidence.textContent = "Calculating prediction...";

    try {
        const response = await fetch("/api/eeg/monitor", {
            method: "POST"
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "EEG inference failed");
        }

        if (prediction) prediction.textContent = data.label;
        if (confidence) {
            confidence.textContent = "Model confidence: " + data.confidence + "%";
        }

        if (agreement) {
            agreement.textContent =
                "EEG result is separate from live facial and voice monitoring.";
        }

        window.latestEEGPrediction = data.label;

        console.log("SAM40 EEG CNN result:", data);

    } catch (error) {
        if (prediction) prediction.textContent = "EEG unavailable";
        if (confidence) confidence.textContent = error.message;
        if (agreement) agreement.textContent = "EEG inference could not be completed.";
        console.error("EEG monitoring error:", error);
    }
}
'''

    JS.write_text(js, encoding="utf-8")
else:
    print("EEG monitoring integration already exists.")

print("\nEEG monitoring integration files created.")
