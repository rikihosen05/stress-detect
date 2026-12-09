import os, json, traceback, inspect
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()
REPORT = {"project": str(ROOT), "python": __import__("sys").version, "datasets": {}, "checkpoints": {}, "modules": {}, "eeg_samples": [], "tests": {}, "errors": []}

def record_error(where):
    REPORT["errors"].append({"where": where, "error": traceback.format_exc()[-2500:]})

# Dataset inventory
data_root = ROOT / "data"
if data_root.exists():
    for folder in [data_root] + [p for p in data_root.rglob("*") if p.is_dir()]:
        try:
            files = [p for p in folder.iterdir() if p.is_file()]
            if files:
                REPORT["datasets"][str(folder.relative_to(ROOT))] = {
                    "file_count": len(files),
                    "extensions": dict(Counter(p.suffix.lower() for p in files)),
                    "sample_files": [p.name for p in files[:8]]
                }
        except Exception:
            record_error("dataset inventory " + str(folder))

# Inspect SAM40 MATLAB data format
try:
    from scipy.io import loadmat
    sam = ROOT / "data" / "raw" / "SAM40" / "Data" / "raw_data"
    if sam.exists():
        mats = sorted(sam.glob("*.mat"))[:8]
        for path in mats:
            try:
                obj = loadmat(path, squeeze_me=True, struct_as_record=False)
                item = {"file": path.name, "variables": {}}
                for key, value in obj.items():
                    if key.startswith("__"):
                        continue
                    shape = getattr(value, "shape", None)
                    item["variables"][key] = {
                        "type": type(value).__name__,
                        "shape": list(shape) if shape is not None else None,
                        "dtype": str(getattr(value, "dtype", "")),
                        "preview": str(value)[:180] if shape is None else None
                    }
                REPORT["eeg_samples"].append(item)
            except Exception:
                record_error("MAT file " + path.name)
except Exception:
    record_error("MATLAB inspection")

# Checkpoint structure and metadata
try:
    import torch
    model_dir = ROOT / "models"
    if model_dir.exists():
        for path in model_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".pth", ".pt", ".ckpt"}:
                info = {"bytes": path.stat().st_size}
                try:
                    try:
                        obj = torch.load(path, map_location="cpu", weights_only=False)
                    except TypeError:
                        obj = torch.load(path, map_location="cpu")
                    info["loaded_type"] = type(obj).__name__
                    if isinstance(obj, dict):
                        info["keys"] = list(obj.keys())[:60]
                        for key in ("epoch", "accuracy", "best_accuracy", "val_accuracy", "test_accuracy", "classes", "class_names", "input_dim", "num_classes"):
                            if key in obj:
                                val = obj[key]
                                info[key] = val.tolist() if hasattr(val, "tolist") else str(val)[:300]
                        state = obj.get("model_state_dict", obj.get("state_dict", obj))
                        if isinstance(state, dict):
                            info["tensor_shapes"] = {
                                str(k): list(v.shape) for k, v in list(state.items())[:40]
                                if hasattr(v, "shape")
                            }
                except Exception as e:
                    info["load_error"] = str(e)
                REPORT["checkpoints"][str(path.relative_to(ROOT))] = info
except Exception:
    record_error("checkpoint inspection")

# Source module inventory and key source files
src = ROOT / "src"
if src.exists():
    for path in src.rglob("*.py"):
        rel = str(path.relative_to(ROOT))
        REPORT["modules"][rel] = {"bytes": path.stat().st_size}

# Inspect application entry point and model/training interfaces
inspect_targets = [
    "run.py",
    "src/app/__init__.py",
    "src/app/routes.py",
    "src/app/live_prediction_service.py",
    "src/app/stress_predictor.py",
    "src/models/train_eeg_cnn.py",
    "src/models/train_eeg_cnn_v2.py",
    "src/models/evaluate_eeg_cnn.py",
    "src/models/train_colive_voice.py",
    "src/models/train_multimodal_cnn.py",
    "src/facial/train_stressnet_cnn.py",
    "src/voice/train_test_cnn.py",
    "src/eeg/__init__.py",
    "src/fusion/__init__.py"
]
REPORT["source_excerpt"] = {}
for rel in inspect_targets:
    path = ROOT / rel
    if path.exists():
        try:
            REPORT["source_excerpt"][rel] = path.read_text(encoding="utf-8", errors="replace")[:9000]
        except Exception:
            record_error("read source " + rel)

# Installed runtime and hardware backend
try:
    import numpy, scipy, sklearn, cv2, mediapipe, sounddevice
    REPORT["runtime"] = {
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "opencv": cv2.__version__,
        "mediapipe": getattr(mediapipe, "__version__", "unknown"),
        "sounddevice": sounddevice.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    }
except Exception:
    record_error("runtime dependency inspection")

out = ROOT / "COMPLETION_PROBE.json"
out.write_text(json.dumps(REPORT, indent=2, default=str), encoding="utf-8")
print("PROBE REPORT:", out)
print("DATASET LOCATIONS:", len(REPORT["datasets"]))
print("CHECKPOINTS:", len(REPORT["checkpoints"]))
print("PYTHON MODULES:", len(REPORT["modules"]))
print("MAT FILES INSPECTED:", len(REPORT["eeg_samples"]))
print("PROBE ERRORS:", len(REPORT["errors"]))
print("\n--- DATASET SUMMARY ---")
for name, info in REPORT["datasets"].items():
    print(name, "=>", info["file_count"], "files", info["extensions"])
print("\n--- CHECKPOINT SUMMARY ---")
for name, info in REPORT["checkpoints"].items():
    print(name, "=>", info.get("bytes"), "bytes;", info.get("loaded_type"), info.get("keys", info.get("load_error")))
print("\n--- EEG SAMPLE STRUCTURE ---")
for item in REPORT["eeg_samples"]:
    print(json.dumps(item, default=str))
print("\n--- RUNTIME ---")
print(json.dumps(REPORT.get("runtime", {}), indent=2))
print("\n--- ERRORS ---")
for err in REPORT["errors"]:
    print(err["where"], err["error"])
