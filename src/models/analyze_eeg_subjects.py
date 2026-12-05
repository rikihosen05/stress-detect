
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "models" / "eeg" / "recording_level_results.npz"

data = np.load(FILE)

y_true = data["y_true"]
y_pred = data["y_pred"]
subjects = data["subjects"]

rows = []

for subject in np.unique(subjects):
    mask = subjects == subject

    rows.append({
        "Subject": int(subject),
        "Recordings": int(mask.sum()),
        "Accuracy": round(
            accuracy_score(y_true[mask], y_pred[mask]), 4
        ),
        "Macro_F1": round(
            f1_score(
                y_true[mask],
                y_pred[mask],
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            ), 4
        )
    })

results = pd.DataFrame(rows)

print("\nPER-PARTICIPANT EEG PERFORMANCE")
print("--------------------------------")
print(results.to_string(index=False))

print("\nOverall participant count:", len(results))
print("Total recordings:", len(y_true))

output = ROOT / "models" / "eeg" / "participant_performance.csv"
results.to_csv(output, index=False)

print("\nSaved:", output)
