from pathlib import Path
import pandas as pd

root = Path.cwd()

print("\n========== SAM40 LABELS BY TASK ==========")
df = pd.read_csv(root / "data/processed/sam40_manifest.csv")

print("\nTask distribution:")
print(df["task"].value_counts(dropna=False).to_string())

print("\nTask vs label:")
print(pd.crosstab(df["task"], df["label"], margins=True).to_string())

print("\nTask vs stress rating:")
print(pd.crosstab(df["task"], df["stress_rating"], margins=True).to_string())

print("\n========== EEG TRAINING SOURCE ==========")

files = [
    "src/models/train_eeg_cnn.py",
    "src/models/train_eeg_cnn_v2.py",
    "src/models/evaluate_eeg_cnn.py",
]

for relative in files:
    path = root / relative
    print(f"\n\n{'=' * 25} {relative} {'=' * 25}")

    if path.exists():
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for number, line in enumerate(lines, 1):
            print(f"{number:4}: {line}")
    else:
        print("FILE NOT FOUND")
