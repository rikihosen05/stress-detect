import os, json, joblib, warnings
import numpy as np
from scipy.signal import welch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")

DATA = "data/processed/sam40_windows_v2.npz"
OUT = "results/accuracy_upgrade"
os.makedirs(OUT, exist_ok=True)

d = np.load(DATA, allow_pickle=True)
print("Dataset arrays:", d.files)

required = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
if not all(k in d.files for k in required):
    raise RuntimeError("Expected subject-disjoint train/val/test arrays were not found.")

Xtr, ytr = d["X_train"], d["y_train"].astype(int)
Xv, yv = d["X_val"], d["y_val"].astype(int)
Xte, yte = d["X_test"], d["y_test"].astype(int)

print("Shapes:", Xtr.shape, Xv.shape, Xte.shape)
print("Train labels:", np.unique(ytr, return_counts=True))

def extract_features(X):
    X = np.asarray(X, dtype=np.float32)
    freq, power = welch(X, fs=128, nperseg=256, axis=-1)
    bands = [(0.5,4), (4,8), (8,13), (13,30), (30,45)]
    features = []

    for low, high in bands:
        mask = (freq >= low) & (freq < high)
        bp = np.mean(power[..., mask], axis=-1)
        features.append(np.log(bp + 1e-10))

    total = np.sum(power, axis=-1) + 1e-10
    relative = [np.mean(power[..., (freq>=lo)&(freq<hi)],axis=-1)/total
                for lo,hi in bands]
    features.extend(relative)

    # Hjorth activity, mobility and complexity
    activity = np.var(X, axis=-1) + 1e-10
    dx = np.diff(X, axis=-1)
    ddx = np.diff(dx, axis=-1)
    mobility = np.sqrt((np.var(dx,axis=-1)+1e-10)/activity)
    complexity = np.sqrt((np.var(ddx,axis=-1)+1e-10)/
                         (np.var(dx,axis=-1)+1e-10))/(mobility+1e-10)

    features.extend([
        np.log(activity),
        np.log(mobility+1e-10),
        np.log(complexity+1e-10)
    ])

    return np.concatenate([f.reshape(len(X), -1) for f in features], axis=1)

print("\nExtracting EEG features...")
A, B, C = extract_features(Xtr), extract_features(Xv), extract_features(Xte)
A = np.nan_to_num(A, nan=0, posinf=0, neginf=0)
B = np.nan_to_num(B, nan=0, posinf=0, neginf=0)
C = np.nan_to_num(C, nan=0, posinf=0, neginf=0)

models = {
    "SVM_RBF": make_pipeline(StandardScaler(), SVC(
        C=1, kernel="rbf", gamma="scale", class_weight="balanced")),
    "SVM_RBF_STRONG": make_pipeline(StandardScaler(), SVC(
        C=10, kernel="rbf", gamma="scale", class_weight="balanced")),
    "LOGISTIC": make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, max_iter=2000, class_weight="balanced")),
    "EXTRA_TREES": ExtraTreesClassifier(
        n_estimators=500, max_features="sqrt",
        min_samples_leaf=2, class_weight="balanced",
        n_jobs=-1, random_state=42),
    "RANDOM_FOREST": RandomForestClassifier(
        n_estimators=400, max_features="sqrt",
        min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42),
}

results = []
trained = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(A, ytr)
    pred = model.predict(B)
    score = f1_score(yv, pred, average="macro")
    acc = accuracy_score(yv, pred)
    results.append((score, name, acc))
    trained[name] = model
    print(f"Validation accuracy={acc:.4f}, macro-F1={score:.4f}")

results.sort(reverse=True)
print("\nVALIDATION RANKING")
for score, name, acc in results:
    print(f"{name:20s} accuracy={acc:.4f} macro-F1={score:.4f}")

best_name = results[0][1]
best_model = trained[best_name]

# Test only the validation-selected model.
test_pred = best_model.predict(C)
test_result = {
    "model": best_name,
    "validation_macro_f1": float(results[0][0]),
    "validation_accuracy": float(results[0][2]),
    "test_accuracy": float(accuracy_score(yte, test_pred)),
    "test_balanced_accuracy": float(balanced_accuracy_score(yte, test_pred)),
    "test_macro_f1": float(f1_score(yte, test_pred, average="macro")),
    "confusion_matrix": confusion_matrix(yte, test_pred).tolist(),
    "classification_report": classification_report(
        yte, test_pred,
        target_names=["No Stress","Low Stress","High Stress"],
        output_dict=True, zero_division=0),
    "warning": "SAM40 task-derived proxy labels, not clinical stress labels."
}

joblib.dump(best_model, f"{OUT}/best_eeg_feature_model.joblib")
with open(f"{OUT}/best_eeg_feature_model_results.json","w") as f:
    json.dump(test_result, f, indent=2)

print("\nHELD-OUT TEST RESULTS")
print(json.dumps(test_result, indent=2))
print("\nSaved candidate separately. Existing CNN remains the production model.")
