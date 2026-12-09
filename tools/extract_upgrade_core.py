import json
from pathlib import Path

root = Path.cwd()
inspection = json.loads(Path("UPGRADE_INSPECTION.json").read_text(encoding="utf-8"))

output = []
def add(title, content):
    output.append("\n" + "=" * 90)
    output.append(title)
    output.append("=" * 90)
    output.append(content)

# Full frontend source
for item in inspection.get("frontend", []):
    name = item["file"].replace("\\", "/")
    if name.endswith((".html", ".css", ".js")):
        p = root / item["file"]
        if p.exists():
            add("FRONTEND: " + name, p.read_text(encoding="utf-8", errors="replace"))

# Important backend source files
backend_names = {
    "__init__.py", "routes.py", "live_prediction_service.py",
    "stress_predictor.py", "session_service.py", "socket_events.py",
    "websocket_events.py"
}
for item in inspection.get("application", []):
    name = Path(item["file"]).name.lower()
    if name in backend_names:
        p = root / item["file"]
        if p.exists():
            add("BACKEND: " + item["file"], p.read_text(encoding="utf-8", errors="replace"))

# Relevant training and evaluation scripts
wanted = (
    "train_eeg_cnn.py",
    "train_eeg_cnn_v2.py",
    "evaluate_eeg_cnn.py",
    "train_colive_voice.py",
    "train_multimodal_cnn.py",
    "train_stressnet_cnn.py",
    "train_test_cnn.py",
    "live_prediction_service.py",
    "stress_predictor.py"
)
for item in inspection.get("training", []):
    name = Path(item["file"]).name
    if name in wanted:
        add("MODEL SCRIPT: " + item["file"], item.get("source", ""))

add("APPLICATION ROUTES", json.dumps(inspection.get("routes", []), indent=2))
add("MODEL CHECKPOINTS", json.dumps(inspection.get("model_metrics", []), indent=2))
add("DATASET REPORT FILES", json.dumps(inspection.get("datasets", []), indent=2))

report = "\n".join(output)
Path("UPGRADE_CORE_REPORT.txt").write_text(report, encoding="utf-8")

print("Created UPGRADE_CORE_REPORT.txt")
print("Characters:", len(report))
print("Frontend files:", sum(
    1 for x in inspection.get("frontend", [])
    if x["file"].lower().endswith((".html", ".css", ".js"))
))
print("Backend and model scripts extracted.")
print("\nFirst 120 lines:\n")
for line in report.splitlines()[:120]:
    print(line)
