from pathlib import Path
from collections import Counter, defaultdict

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT / "data" / "processed" / "multimodal_samples"
)

LABEL_NAMES = {
    0: "No Stress",
    1: "Low Stress",
    2: "High Stress"
}


def main():

    files = sorted(
        DATA_DIR.glob("*/*/sample_*.npz")
    )

    if not files:
        print("No multimodal samples found.")
        return

    participant_counts = Counter()
    class_counts = Counter()

    participant_classes = defaultdict(Counter)

    valid_files = []
    invalid_files = []

    synchronization_values = []
    overlap_values = []

    print("MULTIMODAL DATASET QUALITY AUDIT")
    print("--------------------------------")

    for file in files:

        participant_id = file.parent.parent.name

        try:

            with np.load(file, allow_pickle=False) as data:

                facial = data["facial"]
                voice = data["voice"]
                label = int(data["label"])

                if facial.shape != (10, 30):
                    raise ValueError("Invalid facial shape")

                if voice.shape != (7, 10):
                    raise ValueError("Invalid voice shape")

                if label not in LABEL_NAMES:
                    raise ValueError("Invalid label")

                if not np.isfinite(facial).all():
                    raise ValueError("Invalid facial values")

                if not np.isfinite(voice).all():
                    raise ValueError("Invalid voice values")

                difference = float(
                    data["synchronization_difference"]
                )

                if difference > 0.75:
                    raise ValueError("Synchronization threshold exceeded")

                overlap = None

                if "overlap_ratio" in data:

                    overlap = float(data["overlap_ratio"])

                    if overlap < 0.80:
                        raise ValueError("Insufficient observation overlap")

                participant_counts[participant_id] += 1
                class_counts[label] += 1
                participant_classes[participant_id][label] += 1

                synchronization_values.append(difference)

                if overlap is not None:
                    overlap_values.append(overlap)

                valid_files.append(file)

        except Exception as exc:

            invalid_files.append((file, str(exc)))

    print("\nOVERALL SUMMARY")
    print("---------------")

    print("Total files:", len(files))
    print("Valid samples:", len(valid_files))
    print("Invalid samples:", len(invalid_files))
    print("Unique participants:", len(participant_counts))

    print("\nCLASS DISTRIBUTION")
    print("------------------")

    for label, name in LABEL_NAMES.items():

        print(
            f"{name}: {class_counts[label]}"
        )

    print("\nPARTICIPANT DISTRIBUTION")
    print("------------------------")

    for participant, count in sorted(participant_counts.items()):

        print(f"\n{participant}: {count} samples")

        for label, name in LABEL_NAMES.items():

            print(
                f"  {name}: "
                f"{participant_classes[participant][label]}"
            )

    if synchronization_values:

        print("\nSYNCHRONIZATION QUALITY")
        print("-----------------------")

        print(
            "Mean centre difference:",
            round(float(np.mean(synchronization_values)), 4)
        )

        print(
            "Maximum centre difference:",
            round(float(np.max(synchronization_values)), 4)
        )

    if overlap_values:

        print(
            "Mean observation overlap:",
            round(float(np.mean(overlap_values)) * 100, 2),
            "%"
        )

    print("\nDATASET READINESS")
    print("-----------------")

    if len(participant_counts) < 4:

        print(
            "NOT READY: More participants are needed "
            "for a meaningful participant-wise split."
        )

    elif any(class_counts[label] == 0 for label in LABEL_NAMES):

        print(
            "NOT READY: At least one stress class is missing."
        )

    else:

        print(
            "Basic checks passed. Further dataset review "
            "is required before model training."
        )

    if invalid_files:

        print("\nINVALID FILES")

        for file, reason in invalid_files:
            print(file, "->", reason)

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()