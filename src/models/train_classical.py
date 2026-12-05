"""Lightweight EEG-only classical baselines."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_estimators(config: dict) -> dict:
    """Create configured Random Forest, RBF-SVM and MLP estimators."""
    settings = config["experiments"]
    weight = settings.get("class_weight", "balanced")
    return {
        "random_forest": RandomForestClassifier(n_estimators=settings["n_estimators"],
            class_weight=weight, random_state=config["project"]["random_seed"], n_jobs=-1),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight=weight,
            probability=True, random_state=config["project"]["random_seed"])),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=tuple(settings["mlp_hidden_layers"]),
            max_iter=settings["mlp_max_iter"], early_stopping=True,
            random_state=config["project"]["random_seed"]))
    }
