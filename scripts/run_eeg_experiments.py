import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
"""Build EEG window features and run subject-independent baselines."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.labels import derive_stress_labels, class_balance
from src.utils.synthetic import generate_synthetic_dataset
from src.utils.windows import sliding_windows
from src.eeg.loader import load_deap_subject
from src.eeg.filters import bandpass_filter, zscore
from src.eeg.features import extract_trial_features
from src.models.train_classical import build_estimators
from src.models.evaluate import evaluate_loso
from src.utils.logging import get_logger


def build_features(config, use_synthetic: bool):
    data_cfg, eeg_cfg = config["data"], config["eeg"]
    cache_root = Path(data_cfg["cache_dir"])
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_payload = {"mode": "synthetic" if use_synthetic else "deap",
                     "data": data_cfg, "eeg": eeg_cfg, "labels": config["labels"],
                     "seed": config["project"]["random_seed"]}
    cache_hash = hashlib.sha256(json.dumps(cache_payload, sort_keys=True).encode()).hexdigest()[:12]
    cache_file = cache_root / f"eeg_features_{cache_hash}.npz"
    if cache_file.exists():
        cached = np.load(cache_file)
        return cached["X"], cached["y"], cached["groups"]
    if use_synthetic:
        eeg, ratings, subjects, _ = generate_synthetic_dataset(seed=config["project"]["random_seed"])
    else:
        eeg_parts, rating_parts, subject_parts = [], [], []
        for subject in range(1, data_cfg["expected_subjects"] + 1):
            subject_eeg, subject_ratings = load_deap_subject(data_cfg["deap_dir"], subject, data_cfg["eeg_channels"])
            eeg_parts.append(subject_eeg)
            rating_parts.append(subject_ratings)
            subject_parts.extend([subject] * len(subject_eeg))
        eeg, ratings, subjects = np.concatenate(eeg_parts), np.concatenate(rating_parts), np.asarray(subject_parts)
    labels = derive_stress_labels(ratings, config)
    print("Trial-level proxy class balance:", class_balance(labels))
    feature_rows, window_labels, window_groups = [], [], []
    fs = data_cfg["sampling_rate"]
    for trial_index, trial in enumerate(eeg):
        # DEAP preprocessed data is already filtered (approximately 4-45 Hz).
        # Synthetic data also passes through this configured filter for parity.
        filtered = bandpass_filter(trial, fs, eeg_cfg["filter_low_hz"], eeg_cfg["filter_high_hz"], eeg_cfg["filter_order"])
        if data_cfg.get("use_baseline_correction", True) and not use_synthetic:
            baseline_n = int(data_cfg["baseline_seconds"] * fs)
            if filtered.shape[-1] <= baseline_n:
                raise ValueError(f"Trial {trial_index} is shorter than its configured baseline.")
            baseline = np.mean(filtered[:, :baseline_n], axis=-1, keepdims=True)
            # Baseline-correct the task segment, then exclude baseline samples from windows.
            filtered = filtered[:, baseline_n:] - baseline
        normalised = zscore(filtered)
        windows = sliding_windows(normalised, fs, eeg_cfg["window_seconds"], eeg_cfg["overlap"])
        features, _ = extract_trial_features(windows, fs, eeg_cfg["bands"], eeg_cfg["frontal_asymmetry_channels"])
        feature_rows.extend(features)
        window_labels.extend([int(labels[trial_index])] * len(features))
        window_groups.extend([int(subjects[trial_index])] * len(features))
    X, y, groups = np.asarray(feature_rows), np.asarray(window_labels), np.asarray(window_groups)
    np.savez_compressed(cache_file, X=X, y=y, groups=groups)
    return X, y, groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--deap", action="store_true")
    args = parser.parse_args()
    config = load_config()
    set_seed(config["project"]["random_seed"])
    logger = get_logger("eeg-experiments")
    X, y, groups = build_features(config, args.synthetic)
    logger.info("Feature matrix %s; labels %s; subjects %s", X.shape, y.shape, len(np.unique(groups)))
    logger.info("Window class balance: %s", class_balance(y))
    metrics = evaluate_loso(X, y, groups, build_estimators(config), config["project"]["output_dir"])
    print(metrics.groupby("model")[["accuracy", "macro_precision", "macro_recall", "macro_f1"]].mean().round(4))
