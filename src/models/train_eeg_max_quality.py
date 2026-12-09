from pathlib import Path
import json
import warnings
import joblib
import numpy as np

from scipy.stats import loguniform, randint

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.eeg.eeg_features import extract_features


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "sam40_windows_v2.npz"

OUTPUT_DIR = ROOT / "results" / "accuracy_upgrade"
MODEL_FILE = OUTPUT_DIR / "best_eeg_feature_model.joblib"
METRICS_FILE = OUTPUT_DIR / "best_eeg_feature_model_results.json"

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]


def get_array(data, names):
    for name in names:
        if name in data.files:
            return np.asarray(data[name])
    raise KeyError(
        f"Missing array. Tried {names}. Available: {data.files}"
    )


def prepare_labels(y):
    y = np.asarray(y)

    if y.ndim > 1:
        if y.shape[-1] == 3:
            y = np.argmax(y, axis=-1)
        else:
            y = y.reshape(-1)

    y = y.astype(int)

    if not set(np.unique(y)).issubset({0, 1, 2}):
        raise ValueError(
            f"Labels must be 0, 1, 2. Found: {np.unique(y)}"
        )

    return y


def evaluate(model, X, y, name):
    pred = model.predict(X)

    return {
        "model": name,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(y, pred, average="macro", zero_division=0)
        ),
        "predictions": pred
    }


def main():
    warnings.filterwarnings("ignore")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    print("Loading subject-disjoint SAM40 dataset...")

    with np.load(DATA_FILE, allow_pickle=True) as data:
        X_train = get_array(data, ["X_train", "x_train"])
        y_train = prepare_labels(
            get_array(data, ["y_train", "Y_train"])
        )

        X_val = get_array(data, ["X_val", "x_val", "X_valid"])
        y_val = prepare_labels(
            get_array(data, ["y_val", "Y_val", "y_valid"])
        )

        X_test = get_array(data, ["X_test", "x_test"])
        y_test = prepare_labels(
            get_array(data, ["y_test", "Y_test"])
        )

    if len(X_train) != len(y_train):
        raise ValueError("Training EEG and labels have different lengths.")

    if len(X_val) != len(y_val):
        raise ValueError("Validation EEG and labels have different lengths.")

    if len(X_test) != len(y_test):
        raise ValueError("Test EEG and labels have different lengths.")

    print("Extracting richer EEG features...")
    F_train = extract_features(X_train)
    F_val = extract_features(X_val)
    F_test = extract_features(X_test)

    print("Feature matrix:", F_train.shape)
    print("Train:", len(y_train), "Validation:", len(y_val),
          "Test:", len(y_test))

    print("\nTraining class counts:")
    print(np.bincount(y_train, minlength=3))

    print("\nValidation class counts:")
    print(np.bincount(y_val, minlength=3))

    print("\nTest class counts:")
    print(np.bincount(y_test, minlength=3))

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    candidates = []

    # RBF SVM with feature selection and scaling
    svm = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", SVC(
            kernel="rbf",
            class_weight="balanced",
            cache_size=1500
        ))
    ])

    candidates.append((
        "SVM_RBF",
        svm,
        {
            "select__k": [40, 80, 120, 180, 250, "all"],
            "model__C": loguniform(0.01, 100),
            "model__gamma": loguniform(0.0001, 0.1)
        },
        24
    ))

    # Extra Trees
    extra = Pipeline([
        ("select", SelectKBest(score_func=f_classif)),
        ("model", ExtraTreesClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    candidates.append((
        "ExtraTrees",
        extra,
        {
            "select__k": [80, 120, 180, 250, "all"],
            "model__n_estimators": [300, 500, 700],
            "model__max_features": ["sqrt", "log2", 0.5, 0.8],
            "model__min_samples_leaf": [1, 2, 3, 5],
            "model__max_depth": [None, 15, 25, 40]
        },
        14
    ))

    # Random Forest
    forest = Pipeline([
        ("select", SelectKBest(score_func=f_classif)),
        ("model", RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])

    candidates.append((
        "RandomForest",
        forest,
        {
            "select__k": [80, 120, 180, 250, "all"],
            "model__n_estimators": [300, 500, 700],
            "model__max_features": ["sqrt", "log2", 0.5],
            "model__min_samples_leaf": [1, 2, 3, 5],
            "model__max_depth": [None, 15, 25, 40]
        },
        14
    ))

    # Logistic regression
    logistic = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=4000,
            solver="lbfgs"
        ))
    ])

    candidates.append((
        "LogisticRegression",
        logistic,
        {
            "select__k": [40, 80, 120, 180, 250, "all"],
            "model__C": loguniform(0.001, 100)
        },
        14
    ))

    results = []
    best_model = None
    best_name = None
    best_validation_f1 = -1.0

    for name, estimator, params, iterations in candidates:
        print("\n" + "=" * 65)
        print("OPTIMIZING:", name)
        print("=" * 65)

        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=params,
            n_iter=iterations,
            scoring="f1_macro",
            cv=cv,
            random_state=42,
            n_jobs=-1,
            verbose=1,
            refit=True,
            error_score="raise"
        )

        search.fit(F_train, y_train)

        candidate_model = search.best_estimator_
        validation = evaluate(
            candidate_model,
            F_val,
            y_val,
            name
        )

        record = {
            "model": name,
            "cv_macro_f1": float(search.best_score_),
            "validation_accuracy": validation["accuracy"],
            "validation_balanced_accuracy":
                validation["balanced_accuracy"],
            "validation_macro_f1": validation["macro_f1"],
            "best_parameters": {
                key: str(value)
                for key, value in search.best_params_.items()
            }
        }

        results.append(record)

        print("Best CV macro-F1:", round(search.best_score_, 4))
        print("Validation accuracy:",
              round(validation["accuracy"], 4))
        print("Validation balanced accuracy:",
              round(validation["balanced_accuracy"], 4))
        print("Validation macro-F1:",
              round(validation["macro_f1"], 4))

        # Choose using validation macro-F1, not the test set.
        if validation["macro_f1"] > best_validation_f1:
            best_validation_f1 = validation["macro_f1"]
            best_model = candidate_model
            best_name = name

    if best_model is None:
        raise RuntimeError("No candidate model was successfully trained.")

    print("\nSelected model:", best_name)
    print("Selected validation macro-F1:",
          round(best_validation_f1, 4))

    # Refit selected configuration on training + validation.
    # Test data remains untouched until this final evaluation.
    print("\nRefitting selected model on train + validation...")

    F_train_val = np.concatenate([F_train, F_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)

    final_model = clone(best_model)
    final_model.fit(F_train_val, y_train_val)

    print("\nFINAL HELD-OUT TEST EVALUATION")
    print("=" * 65)

    test_result = evaluate(
        final_model,
        F_test,
        y_test,
        best_name
    )

    test_pred = test_result["predictions"]

    report = classification_report(
        y_test,
        test_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("Test accuracy:",
          round(test_result["accuracy"] * 100, 2), "%")
    print("Test balanced accuracy:",
          round(test_result["balanced_accuracy"] * 100, 2), "%")
    print("Test macro-F1:",
          round(test_result["macro_f1"] * 100, 2), "%")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, test_pred, labels=[0, 1, 2]))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        test_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    joblib.dump(final_model, MODEL_FILE)

    metrics = {
        "selected_model": best_name,
        "feature_extraction": "EEG frequency + time + Hjorth + spectral features",
        "feature_count": int(F_train.shape[1]),
        "train_samples": int(len(y_train)),
        "validation_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "selection_metric": "validation macro-F1",
        "test_accuracy": test_result["accuracy"],
        "test_balanced_accuracy": test_result["balanced_accuracy"],
        "test_macro_f1": test_result["macro_f1"],
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_test, test_pred, labels=[0, 1, 2]
        ).tolist(),
        "candidate_results": results,
        "label_type": "task-derived SAM40 proxy labels",
        "clinical_diagnosis": False
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved optimized model:")
    print(MODEL_FILE)

    print("\nSaved evaluation:")
    print(METRICS_FILE)

    print("\nOPTIMIZATION COMPLETED.")


if __name__ == "__main__":
    main()
