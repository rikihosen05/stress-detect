import json
from pathlib import Path

p = Path("UPGRADE_INSPECTION.json")
data = json.loads(p.read_text(encoding="utf-8"))

print("\n========== FRONTEND SOURCE FILES ==========")
for item in data.get("frontend", []):
    print("\n\n###", item["file"], "|", item["bytes"], "bytes")
    print(item.get("source", "[No source captured]"))

print("\n========== APPLICATION SOURCE FILES ==========")
for item in data.get("application", []):
    print("\n\n###", item["file"], "|", item["bytes"], "bytes")
    print(item.get("source", "[No source captured]"))

print("\n========== TRAINING AND EVALUATION SCRIPTS ==========")
for item in data.get("training", []):
    print("\n\n###", item["file"])
    print(item.get("source", "[No source captured]"))

print("\n========== APPLICATION ROUTES ==========")
print(json.dumps(data.get("routes", []), indent=2))

print("\n========== DATASET REPORT FILES ==========")
print(json.dumps(data.get("datasets", []), indent=2))

print("\n========== MODEL CHECKPOINTS ==========")
print(json.dumps(data.get("model_metrics", []), indent=2))
