import json
from pathlib import Path
import torch

root = Path.cwd()
inspection = json.loads(
    (root / "UPGRADE_INSPECTION.json").read_text(encoding="utf-8")
)

lines = []

def section(title, content):
    lines.extend(["\n" + "=" * 75, title, "=" * 75, str(content)])

# Existing checkpoint metadata
for item in inspection.get("model_metrics", []):
    section("CHECKPOINT: " + item.get("file", "unknown"),
            json.dumps(item, indent=2, default=str))

# Dataset inventory and label information
for item in inspection.get("datasets", []):
    section("DATASET: " + item.get("file", "unknown"),
            json.dumps(item, indent=2, default=str))

# Training scripts: filenames and source, capped per script
wanted = (
    "train_eeg_cnn.py", "train_eeg_cnn_v2.py",
    "evaluate_eeg_cnn.py", "train_colive_voice.py",
    "train_multimodal_cnn.py", "train_stressnet_cnn.py",
    "train_test_cnn.py"
)

for item in inspection.get("training", []):
    if Path(item["file"]).name in wanted:
        section("TRAINING SCRIPT: " + item["file"],
                item.get("source", "")[:6500])

# Directly inspect actual checkpoint metadata
for folder in ("eeg", "facial", "voice", "multimodal", "mas"):
    directory = root / "models" / folder
    if not directory.exists():
        continue
    for file in directory.glob("*.pth"):
        try:
            obj = torch.load(file, map_location="cpu", weights_only=False)
            metadata = {
                k: v for k, v in obj.items()
                if k != "model_state_dict" and k != "optimizer_state_dict"
            } if isinstance(obj, dict) else str(type(obj))
            section("ACTUAL CHECKPOINT: " + str(file.relative_to(root)),
                    json.dumps(metadata, indent=2, default=str)[:5000])
        except Exception as e:
            section("CHECKPOINT ERROR: " + str(file), repr(e))

report = "\n".join(lines)
out = root / "MODEL_AUDIT_REPORT.txt"
out.write_text(report, encoding="utf-8")

print("Created:", out)
print("Report characters:", len(report))
print("\n".join(report.splitlines()[:220]))
