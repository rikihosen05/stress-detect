from pathlib import Path
import re
import json
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "raw" / "SAM40" / "Data" / "filtered_data"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    "arithmetic": 1,
    "mirror_image": 1,
    "relax": 0,
    "stroop": 2,
}
CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]
FS = 128
WINDOW = FS * 4
STEP = FS * 2

def identify_task(filename):
    name = filename.lower()
    for task in LABELS:
        if name.startswith(task + "_") or name.startswith(task + "-"):
            return task
    return None

def find_eeg_matrix(mat):
    candidates = []
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        try:
            arr = np.asarray(value)
            if arr.dtype.kind not in "fiu" or arr.ndim != 2:
                continue
            if 32 in arr.shape and max(arr.shape) >= 512:
                candidates.append((key, arr))
        except Exception:
            continue

    if not candidates:
        raise ValueError(
            "No numeric 2D EEG matrix with 32 channels found. "
            f"Available variables: {list(k for k in mat if not k.startswith('__'))}"
        )

    # Prefer the conventional Data variable if present.
    candidates.sort(key=lambda item: (
        item[0].lower() != "data",
        item[0].lower() != "eeg",
        -item[1].size
    ))
    key, arr = candidates[0]
    arr = np.asarray(arr, dtype=np.float64)

    if arr.shape[0] == 32:
        return key, arr
    if arr.shape[1] == 32:
        return key, arr.T

    raise ValueError(f"Unexpected EEG matrix shape: {arr.shape}")

def make_windows(signal):
    windows = []
    for start in range(0, signal.shape[1] - WINDOW + 1, STEP):
        segment = signal[:, start:start + WINDOW]
        if np.isfinite(segment).all():
            windows.append(segment.astype(np.float32))
    return windows

def main():
    files = sorted(SOURCE.glob("*.mat"))
    if not files:
        raise FileNotFoundError(f"No .mat files found: {SOURCE}")

    X, y, groups, tasks = [], [], [], []
    skipped = []
    variable_names = {}

    sos = butter(4, [0.5, 45], btype="bandpass", fs=FS, output="sos")

    for path in files:
        task = identify_task(path.stem)
        if task is None:
            skipped.append({"file": path.name, "reason": "Unrecognized task name"})
            continue

        try:
            mat = loadmat(path)
            variable, signal = find_eeg_matrix(mat)
            variable_names[variable] = variable_names.get(variable, 0) + 1

            signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
            signal = sosfiltfilt(sos, signal, axis=1)

            # Per-recording normalization.
            mean = signal.mean(axis=1, keepdims=True)
            std = signal.std(axis=1, keepdims=True)
            signal = (signal - mean) / np.maximum(std, 1e-6)

            windows = make_windows(signal)
            if not windows:
                raise ValueError(f"Recording too short: {signal.shape}")

            subject_match = re.search(r"_sub_([^_]+)", path.stem, re.I)
            subject = subject_match.group(1) if subject_match else path.stem

            for window in windows:
                X.append(window)
                y.append(LABELS[task])
                groups.append(subject)
                tasks.append(task)

        except Exception as exc:
            skipped.append({"file": path.name, "reason": str(exc)})

    print(f"Files discovered: {len(files)}")
    print(f"Files successfully processed: {len(files) - len(skipped)}")
    print(f"Files skipped: {len(skipped)}")
    print(f"MATLAB variables used: {variable_names}")
    if skipped:
        print("First skipped files:")
        for item in skipped[:10]:
            print(f"  {item['file']}: {item['reason']}")

    if not X:
        raise RuntimeError(
            "No EEG windows generated. See the skipped-file reasons above."
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups)
    tasks = np.asarray(tasks)

    def counts(indices):
        return {
            CLASS_NAMES[c]: int(np.sum(y[indices] == c))
            for c in range(3)
        }

    # Split by subject to prevent windows from one subject appearing
    # in multiple partitions.
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.20, random_state=42)
    split = None

    for train_val_idx, test_idx in splitter.split(X, y, groups):
        if len(np.unique(y[test_idx])) != 3:
            continue

        inner = GroupShuffleSplit(n_splits=100, test_size=0.20, random_state=43)
        for train_rel, val_rel in inner.split(
            X[train_val_idx], y[train_val_idx], groups[train_val_idx]
        ):
            train_idx = train_val_idx[train_rel]
            val_idx = train_val_idx[val_rel]
            if len(np.unique(y[train_idx])) == 3 and len(np.unique(y[val_idx])) == 3:
                split = (train_idx, val_idx, test_idx)
                break
        if split:
            break

    if split is None:
        raise RuntimeError(
            "Could not create subject-independent train/validation/test sets "
            "containing all three classes. The dataset needs a different "
            "evaluation strategy; no misleading split was saved."
        )

    train_idx, val_idx, test_idx = split

    subject_sets = {
        "train": sorted(set(groups[train_idx].tolist())),
        "validation": sorted(set(groups[val_idx].tolist())),
        "test": sorted(set(groups[test_idx].tolist())),
    }

    assert not set(subject_sets["train"]) & set(subject_sets["validation"])
    assert not set(subject_sets["train"]) & set(subject_sets["test"])
    assert not set(subject_sets["validation"]) & set(subject_sets["test"])

    output = OUT / "sam40_windows_v2.npz"
    np.savez_compressed(
        output,
        X_train=X[train_idx], y_train=y[train_idx],
        X_val=X[val_idx], y_val=y[val_idx],
        X_test=X[test_idx], y_test=y[test_idx],
        subjects_train=np.asarray(subject_sets["train"]),
        subjects_val=np.asarray(subject_sets["validation"]),
        subjects_test=np.asarray(subject_sets["test"]),
        tasks_train=tasks[train_idx],
        tasks_val=tasks[val_idx],
        tasks_test=tasks[test_idx],
    )

    report = {
        "recordings_found": len(files),
        "recordings_processed": len(files) - len(skipped),
        "windows_total": len(X),
        "window_shape": list(X.shape[1:]),
        "class_counts": {
            "all": counts(np.arange(len(y))),
            "train": counts(train_idx),
            "validation": counts(val_idx),
            "test": counts(test_idx),
        },
        "subjects": subject_sets,
        "task_label_mapping": LABELS,
        "matlab_variables_used": variable_names,
        "skipped_files": skipped,
        "warning": (
            "These are task-derived proxy labels, not clinical stress labels. "
            "Task and class are confounded in SAM40. Report results as "
            "task-proxy classification, not validated stress detection."
        ),
    }

    (OUT / "sam40_preparation_v2.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nDATASET PREPARATION SUCCESSFUL")
    print(f"Saved: {output}")
    print(json.dumps(report["class_counts"], indent=2))
    print(f"Subject counts: { {k: len(v) for k, v in subject_sets.items()} }")

if __name__ == "__main__":
    main()
