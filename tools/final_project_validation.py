import json, sys, traceback
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat

root = Path.cwd()
report = {"models": {}, "datasets": {}, "checks": {}, "warnings": []}

# Inspect all trained checkpoints and their actual class labels.
for p in (root / "models").rglob("*.pth"):
    try:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(obj, dict):
            raise TypeError(f"Unexpected checkpoint type: {type(obj).__name__}")
        state = obj.get("model_state_dict", obj.get("state_dict", {}))
        tensors = [v for v in state.values() if torch.is_tensor(v)]
        report["models"][str(p.relative_to(root))] = {
            "bytes": p.stat().st_size,
            "tensor_count": len(tensors),
            "parameter_count": int(sum(v.numel() for v in tensors)),
            "classes": obj.get("class_names", obj.get("classes")),
            "epoch": obj.get("epoch"),
            "validation_macro_f1": obj.get("best_val_macro_f1"),
            "validation_accuracy": obj.get("validation_accuracy"),
            "independent_test_performed": obj.get("independent_test_performed"),
            "warning": obj.get("warning"),
            "label_note": obj.get("label_note")
        }
        if not tensors:
            report["warnings"].append(f"{p}: no model tensors found")
    except Exception as e:
        report["warnings"].append(f"{p}: checkpoint load failed: {e}")

# Count and validate the available SAM40 EEG recordings.
for folder_name in ("raw_data", "filtered_data"):
    folder = root / "data" / "raw" / "SAM40" / "Data" / folder_name
    files = sorted(folder.glob("*.mat")) if folder.exists() else []
    report["datasets"][folder_name] = {"recordings": len(files)}
    if files:
        valid, invalid = 0, []
        for p in files:
            try:
                d = loadmat(p, squeeze_me=True)
                arr = np.asarray(d["Data"])
                if arr.ndim == 2 and arr.shape[0] == 32 and np.isfinite(arr).all():
                    valid += 1
                else:
                    invalid.append({"file": p.name, "shape": list(arr.shape)})
            except Exception as e:
                invalid.append({"file": p.name, "error": str(e)})
        report["datasets"][folder_name].update({"valid_recordings": valid, "invalid_recordings": invalid[:20]})

# Validate the landmark model file.
landmark = root / "models" / "facial" / "face_landmarker.task"
report["checks"]["face_landmarker"] = {
    "exists": landmark.exists(),
    "bytes": landmark.stat().st_size if landmark.exists() else 0
}
if not landmark.exists() or landmark.stat().st_size < 100000:
    report["warnings"].append("Face landmarker task file is missing or unexpectedly small.")

# Check available application routes through Flask's test client.
try:
    from src.app import create_app
    app = create_app()
    client = app.test_client()
    results = []
    for route in sorted(app.url_map.iter_rules(), key=lambda r: str(r)):
        if "GET" in route.methods and "<" not in str(route):
            try:
                response = client.get(str(route))
                results.append({
                    "path": str(route),
                    "status": response.status_code,
                    "content_type": response.content_type
                })
            except Exception as e:
                results.append({"path": str(route), "error": str(e)})
    report["checks"]["http_routes"] = results
except Exception:
    report["checks"]["app_test_client_error"] = traceback.format_exc()[-3000:]

# Confirm core modules import.
for module in ("src.eeg", "src.facial", "src.voice", "src.fusion", "src.app"):
    try:
        __import__(module)
        report["checks"][module] = "PASS"
    except Exception as e:
        report["checks"][module] = f"FAIL: {e}"

out = root / "FINAL_PROJECT_VALIDATION.json"
out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

print("\nMODEL CHECKPOINTS")
for name, item in report["models"].items():
    print(f"\n{name}")
    print(json.dumps(item, indent=2, default=str))

print("\nDATASET VALIDATION")
print(json.dumps(report["datasets"], indent=2))
print("\nAPPLICATION AND MODULE CHECKS")
print(json.dumps(report["checks"], indent=2, default=str))
print("\nWARNINGS")
for warning in report["warnings"]:
    print("-", warning)
print("\nSaved:", out)
