from pathlib import Path
import numpy as np

root = Path("data")
found = []

print("Searching project EEG data files...\n")

for p in root.rglob("*"):
    if p.suffix.lower() not in (".npy", ".npz"):
        continue

    try:
        if p.suffix.lower() == ".npy":
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            shape = a.shape
            if len(shape) >= 2 and shape[-2:] == (32, 512):
                found.append((p, "npy", shape))
        else:
            with np.load(p, allow_pickle=False) as z:
                for key in z.files:
                    a = z[key]
                    shape = a.shape
                    if len(shape) >= 2 and shape[-2:] == (32, 512):
                        found.append((p, key, shape))
    except Exception:
        pass

if not found:
    print("No array with trailing shape (32, 512) found.")
    print("\nEEG-related files found:")
    for p in root.rglob("*"):
        if p.is_file() and any(x in str(p).lower() for x in ("eeg", "sam40")):
            print(p)
else:
    print("Matching EEG arrays:")
    for p, key, shape in found:
        print(f"FILE: {p}")
        print(f"KEY: {key}")
        print(f"SHAPE: {shape}\n")
