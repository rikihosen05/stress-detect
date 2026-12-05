"""Subject-independent evaluation and reporting."""
from pathlib import Path
import json
import time
import io
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.base import clone


def model_size_bytes(model) -> int:
    """Estimate serialized model size in bytes."""
    import joblib
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return buffer.tell()


def evaluate_loso(features: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                  estimators: dict[str, object], output_dir: str | Path) -> pd.DataFrame:
    """Run leave-one-subject-out CV and save fold metrics, reports and plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logo = LeaveOneGroupOut()
    records, all_reports, split_rows = [], [], []
    for model_name, estimator in estimators.items():
        y_true_all, y_pred_all = [], []
        fit_times, infer_times = [], []
        sizes = []
        for fold, (train_idx, test_idx) in enumerate(logo.split(features, labels, groups), start=1):
            split_rows.append({"model": model_name, "fold": fold,
                               "train_subjects": ";".join(map(str, sorted(np.unique(groups[train_idx])))),
                               "test_subject": int(groups[test_idx][0])})
            model = clone(estimator)
            start = time.perf_counter()
            model.fit(features[train_idx], labels[train_idx])
            fit_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            predictions = model.predict(features[test_idx])
            infer_times.append((time.perf_counter() - start) / max(len(test_idx), 1))
            sizes.append(model_size_bytes(model))
            y_true_all.extend(labels[test_idx].tolist())
            y_pred_all.extend(predictions.tolist())
            records.append({"model": model_name, "held_out_subject": int(groups[test_idx][0]),
                            "accuracy": accuracy_score(labels[test_idx], predictions),
                            "macro_precision": precision_recall_fscore_support(labels[test_idx], predictions,
                                average="macro", zero_division=0)[0],
                            "macro_recall": precision_recall_fscore_support(labels[test_idx], predictions,
                                average="macro", zero_division=0)[1],
                            "macro_f1": precision_recall_fscore_support(labels[test_idx], predictions,
                                average="macro", zero_division=0)[2]})
        report = classification_report(y_true_all, y_pred_all, labels=[0, 1, 2],
                                       target_names=["No Stress", "Low Stress", "High Stress"],
                                       zero_division=0, output_dict=True)
        all_reports.append({"model": model_name, "report": report,
                            "mean_training_seconds": float(np.mean(fit_times)),
                            "mean_inference_seconds_per_sample": float(np.mean(infer_times)),
                            "model_size_bytes": int(np.mean(sizes))})
        matrix = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1, 2])
        display = ConfusionMatrixDisplay(matrix, display_labels=["No Stress", "Low Stress", "High Stress"])
        display.plot(cmap="Blues", values_format="d")
        plt.title(f"{model_name} — LOSO confusion matrix")
        plt.tight_layout()
        plt.savefig(out / f"{model_name}_confusion_matrix.png", dpi=150)
        plt.close()
    frame = pd.DataFrame(records)
    frame.to_csv(out / "eeg_loso_fold_metrics.csv", index=False)
    pd.DataFrame(split_rows).to_csv(out / "loso_split_manifest.csv", index=False)
    with (out / "eeg_loso_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(all_reports, stream, indent=2)
    return frame
