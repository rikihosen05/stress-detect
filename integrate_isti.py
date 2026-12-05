from pathlib import Path
import re

root = Path.cwd()

# 1. Create ISTI backend
backend = root / "src" / "eeg" / "isti_integration.py"
backend.parent.mkdir(parents=True, exist_ok=True)

backend.write_text(r'''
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
''', encoding="utf-8")

print("[1/4] ISTI backend created")

# 2. Automatically register blueprint
init_file = root / "src" / "app" / "__init__.py"

if not init_file.exists():
    raise FileNotFoundError(f"Application initialization file not found: {init_file}")

init_text = init_file.read_text(encoding="utf-8-sig")

if "isti_bp" not in init_text:
    match = re.search(r"(?m)^([ \t]*)return app\s*$", init_text)

    if not match:
        raise RuntimeError(
            "Could not locate 'return app' in src/app/__init__.py. "
            "No existing application code was overwritten."
        )

    indent = match.group(1)
    registration = (
        f"{indent}from src.eeg.isti_integration import isti_bp\n"
        f"{indent}app.register_blueprint(isti_bp)\n"
    )

    init_text = init_text[:match.start()] + registration + init_text[match.start():]
    init_file.write_text(init_text, encoding="utf-8")

print("[2/4] API blueprint registered")

# 3. Inject dashboard panel and JavaScript automatically
js_file = root / "src" / "app" / "static" / "js" / "dashboard.js"

if not js_file.exists():
    raise FileNotFoundError(f"Dashboard JavaScript not found: {js_file}")

js_text = js_file.read_text(encoding="utf-8-sig")

marker = "/* ISTI_DASHBOARD_INTEGRATION */"

if marker not in js_text:
    integration_js = r"""

/* ISTI_DASHBOARD_INTEGRATION */
(function () {
    async function loadISTIResults() {
        const eegView = document.getElementById("eegView");
        if (!eegView) return;

        let panel = document.getElementById("istiIntegrationPanel");

        if (!panel) {
            panel = document.createElement("div");
            panel.id = "istiIntegrationPanel";
            panel.className = "panel eeg-panel";
            panel.style.cssText =
                "margin:20px 0;padding:22px;border-radius:12px;";

            panel.innerHTML = `
                <div class="panel-heading">
                    <h3>STRESSNET ISTI CLASSIFICATION</h3>
                    <span class="module-tag">ISTI DATASET</span>
                </div>
                <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:15px;margin:20px 0;">
                    <div class="stat-card" style="padding:16px;">
                        <span>NO STRESS</span>
                        <h2 id="istiNoStress">--</h2>
                        <span id="istiNoStressMean">Mean: --</span>
                    </div>
                    <div class="stat-card" style="padding:16px;">
                        <span>LOW STRESS</span>
                        <h2 id="istiLowStress">--</h2>
                        <span id="istiLowStressMean">Mean: --</span>
                    </div>
                    <div class="stat-card" style="padding:16px;">
                        <span>HIGH STRESS</span>
                        <h2 id="istiHighStress">--</h2>
                        <span id="istiHighStressMean">Mean: --</span>
                    </div>
                </div>
                <div style="overflow-x:auto;">
                    <table style="width:100%;border-collapse:collapse;">
                        <thead>
                            <tr>
                                <th>CLASS</th>
                                <th>OBSERVATIONS</th>
                                <th>MEAN ISTI</th>
                                <th>MINIMUM</th>
                                <th>MAXIMUM</th>
                            </tr>
                        </thead>
                        <tbody id="istiClassTable">
                            <tr><td colspan="5">Loading...</td></tr>
                        </tbody>
                    </table>
                </div>
                <p id="istiStatus" style="margin-top:15px;">Loading ISTI results...</p>
            `;

            eegView.appendChild(panel);
        }

        const status = document.getElementById("istiStatus");

        try {
            const response = await fetch("/api/eeg/isti-summary");
            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error(data.error || "Unable to load ISTI results");
            }

            const ids = [
                ["istiNoStress", "istiNoStressMean"],
                ["istiLowStress", "istiLowStressMean"],
                ["istiHighStress", "istiHighStressMean"]
            ];

            data.classes.forEach((item, index) => {
                document.getElementById(ids[index][0]).textContent =
                    item.observations;

                document.getElementById(ids[index][1]).textContent =
                    "Mean: " + item.mean;
            });

            document.getElementById("istiClassTable").innerHTML =
                data.classes.map(item => `
                    <tr>
                        <td>${item.label}</td>
                        <td>${item.observations}</td>
                        <td>${item.mean}</td>
                        <td>${item.minimum}</td>
                        <td>${item.maximum}</td>
                    </tr>
                `).join("");

            status.textContent =
                "Successfully loaded " + data.total_observations +
                " ISTI observations across three groups.";

        } catch (error) {
            status.textContent = "ISTI loading failed: " + error.message;
            console.error("ISTI integration:", error);
        }
    }

    document.addEventListener("DOMContentLoaded", loadISTIResults);
    window.addEventListener("load", loadISTIResults);
})();
"""
    js_file.write_text(js_text + "\n" + integration_js, encoding="utf-8")

print("[3/4] EEG dashboard integration added")

# 4. Confirm files
print("[4/4] Integration files:")
print(backend)
print(init_file)
print(js_file)
print("\nIntegration setup complete.")
