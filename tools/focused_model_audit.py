from pathlib import Path
import torch
import pandas as pd

root = Path.cwd()

print("\n========== CHECKPOINT METRICS ==========")

for folder in ["eeg", "facial", "voice", "multimodal", "mas"]:
    directory = root / "models" / folder
    if not directory.exists():
        continue

    for file in directory.glob("*.pth"):
        try:
            obj = torch.load(file, map_location="cpu", weights_only=False)
            print(f"\n{file.relative_to(root)}")
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if key not in ("model_state_dict", "optimizer_state_dict"):
                        print(f"  {key}: {str(value)[:350]}")
        except Exception as e:
            print("ERROR:", file.name, str(e))

print("\n========== DATASET LABEL DISTRIBUTIONS ==========")

manifests = [
    "data/processed/sam40_manifest.csv",
    "data/processed/stressnet_manifest.csv",
    "data/processed/colive_voice/colive_voice_merged.csv",
    "data/processed/mas/mas_joint_av_manifest.csv",
    "data/processed/mas/mas_binary_clip_manifest.csv",
    "data/processed/mas/mas_facial_binary_manifest.csv",
    "data/processed/mas/mas_voice_binary_manifest.csv",
]

for relative in manifests:
    path = root / relative
    if not path.exists():
        continue

    print(f"\n--- {relative} ---")
    try:
        df = pd.read_csv(path)
        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        for col in df.columns:
            name = col.lower()
            if any(word in name for word in [
                "label", "class", "stress", "subject", "participant",
                "split", "target", "valence", "arousal"
            ]):
                print(f"\n{col} distribution:")
                print(df[col].value_counts(dropna=False).head(15).to_string())

        print("\nSample rows:")
        print(df.head(2).to_string(index=False, max_cols=12))
    except Exception as e:
        print("ERROR:", str(e))

print("\n========== AVAILABLE TRAINING SCRIPTS ==========")

for folder in ["src/models", "src/eeg", "src/facial", "src/voice"]:
    path = root / folder
    if path.exists():
        for file in sorted(path.rglob("*.py")):
            if any(word in file.name.lower() for word in [
                "train", "eval", "model", "dataset"
            ]):
                print(file.relative_to(root))
