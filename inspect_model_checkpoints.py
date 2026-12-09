from pathlib import Path
import torch

root = Path.cwd()
files = [
    root / "models/eeg/sam40_cnn_v2_best.pth",
    root / "models/external/ravdess_facial_video_cnn.pth",
    root / "models/external/ravdess_voice_cnn.pth",
]

for path in files:
    print("\n" + "=" * 70)
    print("CHECKPOINT:", path)
    if not path.exists():
        print("NOT FOUND")
        continue

    obj = torch.load(path, map_location="cpu", weights_only=False)
    print("OBJECT TYPE:", type(obj).__name__)

    if isinstance(obj, dict):
        print("TOP-LEVEL KEYS:", list(obj.keys()))

        state = obj.get("model_state_dict", obj.get("state_dict", obj))
        if isinstance(state, dict):
            print("\nPARAMETER NAMES AND SHAPES:")
            for key, value in state.items():
                if hasattr(value, "shape"):
                    print(f"{key}: {tuple(value.shape)}")

print("\n" + "=" * 70)
print("EEG MODEL SOURCE FILES:")
for path in (root / "src").rglob("*.py"):
    if "eeg" in str(path).lower() and ("model" in path.name.lower() or "train" in path.name.lower()):
        print(path.relative_to(root))
