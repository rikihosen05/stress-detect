import copy
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    f1_score
)


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" / "processed" /
    "colive_voice" / "colive_voice_merged.csv"
)

OUTPUT_DIR = ROOT / "models" / "voice"

EPOCHS = 250
BATCH_SIZE = 32
LEARNING_RATE = 0.0005
PATIENCE = 30
SELECTED_FEATURE_COUNT = 100
SEED = 42

CLASS_NAMES = [
    "No Stress",
    "Low Stress",
    "High Stress"
]


class ColiveVoiceMLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.40),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.network(x)


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    feature_columns = [
        col for col in df.columns
        if col.startswith((
            "prosody_",
            "phonation_",
            "articulation_",
            "phonological_"
        ))
    ]

    if len(feature_columns) != 337:
        raise ValueError(
            f"Expected 337 features, found {len(feature_columns)}"
        )

    if df["participant_key"].duplicated().any():
        raise ValueError("Duplicate participant IDs found.")

    X = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=np.float64, copy=True)

    X[~np.isfinite(X)] = np.nan

    y = df["stress_class"].to_numpy(dtype=np.int64)

    participant_ids = (
        df["participant_key"].astype(str).to_numpy()
    )

    if set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("Expected all three stress classes.")

    print("\nDATASET")
    print("-------")
    print("Samples:", len(y))
    print("Participants:", len(np.unique(participant_ids)))
    print("Acoustic features:", len(feature_columns))

    print("\nCLASS DISTRIBUTION")

    for label, name in enumerate(CLASS_NAMES):
        print(name, ":", int(np.sum(y == label)))

    return X, y, participant_ids, feature_columns


def create_splits(X, y, participant_ids):

    all_indices = np.arange(len(y))

    train_val_idx, test_idx = train_test_split(
        all_indices,
        test_size=0.15,
        random_state=SEED,
        stratify=y
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.15 / 0.85,
        random_state=SEED,
        stratify=y[train_val_idx]
    )

    train_ids = set(participant_ids[train_idx])
    val_ids = set(participant_ids[val_idx])
    test_ids = set(participant_ids[test_idx])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("\nPARTICIPANT-INDEPENDENT SPLIT")
    print("-----------------------------")
    print("Training:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Testing:", len(test_idx))
    print("Participant overlap: NONE")

    return train_idx, val_idx, test_idx


def prepare_features(X_train, X_val, X_test):

    # Fit every preprocessing operation using training data only.

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)

    variance_filter = VarianceThreshold(threshold=1e-12)

    X_train = variance_filter.fit_transform(X_train)
    X_val = variance_filter.transform(X_val)
    X_test = variance_filter.transform(X_test)

    selector = SelectKBest(
        score_func=f_classif,
        k=min(SELECTED_FEATURE_COUNT, X_train.shape[1])
    )

    X_train = selector.fit_transform(
        X_train,
        current_y_train
    )

    X_val = selector.transform(X_val)
    X_test = selector.transform(X_test)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    preprocessing = {
        "imputer": imputer,
        "variance_filter": variance_filter,
        "selector": selector,
        "scaler": scaler
    }

    return (
        X_train.astype(np.float32),
        X_val.astype(np.float32),
        X_test.astype(np.float32),
        preprocessing
    )


def evaluate(model, X, y, criterion, device):

    model.eval()

    with torch.no_grad():

        logits = model(X)
        loss = criterion(logits, y).item()

        predictions = logits.argmax(dim=1)

    predictions = predictions.cpu().numpy()
    targets = y.cpu().numpy()

    return (
        loss,
        f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0
        ),
        accuracy_score(targets, predictions),
        predictions
    )


def main():

    global current_y_train

    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nCOLIVE VOICE MODEL TRAINING")
    print("===========================")
    print("Device:", device)

    X, y, participant_ids, feature_columns = load_data()

    train_idx, val_idx, test_idx = create_splits(
        X, y, participant_ids
    )

    current_y_train = y[train_idx]

    X_train, X_val, X_test, preprocessing = prepare_features(
        X[train_idx],
        X[val_idx],
        X[test_idx]
    )

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    print("\nPREPROCESSING")
    print("-------------")
    print("Original features:", len(feature_columns))
    print("Selected features:", X_train.shape[1])

    def make_tensor(values):
        return torch.tensor(
            values,
            dtype=torch.float32,
            device=device
        )

    def make_labels(values):
        return torch.tensor(
            values,
            dtype=torch.long,
            device=device
        )

    train_x = make_tensor(X_train)
    val_x = make_tensor(X_val)
    test_x = make_tensor(X_test)

    train_y = make_labels(y_train)
    val_y = make_labels(y_val)
    test_y = make_labels(y_test)

    dataset = TensorDataset(train_x, train_y)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = ColiveVoiceMLP(
        input_size=train_x.shape[1]
    ).to(device)

    counts = np.bincount(
        y_train,
        minlength=3
    )

    class_weights = len(y_train) / (
        3.0 * np.maximum(counts, 1)
    )

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=device
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.05
    )

    history = []

    best_f1 = -1
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0

    print("\nTRAINING")
    print("--------")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for batch_x, batch_y in loader:

            optimizer.zero_grad(set_to_none=True)

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            total_samples += len(batch_y)

        train_loss = total_loss / total_samples

        val_loss, val_f1, val_accuracy, _ = evaluate(
            model,
            val_x,
            val_y,
            criterion,
            device
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "val_accuracy": val_accuracy
        })

        improved = (
            val_f1 > best_f1 + 1e-6
            or (
                abs(val_f1 - best_f1) <= 1e-6
                and val_loss < best_loss
            )
        )

        if improved:

            best_f1 = val_f1
            best_loss = val_loss
            best_epoch = epoch + 1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            patience_counter = 0

        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:

            print(
                f"Epoch {epoch+1:03d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Macro F1: {val_f1:.4f} | "
                f"Val Accuracy: {val_accuracy*100:.2f}%"
            )

        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch+1}"
            )
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    model.load_state_dict(best_state)

    # Evaluate the held-out test set only after model selection.
    test_loss, test_f1, test_accuracy, predictions = evaluate(
        model,
        test_x,
        test_y,
        criterion,
        device
    )

    test_targets = test_y.cpu().numpy()

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            test_targets,
            predictions,
            labels=[0, 1, 2],
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        test_targets,
        predictions,
        labels=[0, 1, 2]
    )

    balanced_accuracy = balanced_accuracy_score(
        test_targets,
        predictions
    )

    report = classification_report(
        test_targets,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    metrics = {
        "dataset": "Colive Voice",
        "samples": len(y),
        "participants": len(np.unique(participant_ids)),
        "train_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "test_samples": len(test_idx),
        "best_epoch": best_epoch,
        "test_accuracy": float(test_accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float(test_f1),
        "test_loss": float(test_loss),
        "confusion_matrix": matrix.tolist(),
        "class_names": CLASS_NAMES,
        "classification_report": report,
        "split_type": "participant_independent"
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save reusable preprocessing parameters.
    prep = preprocessing

    selected_original_indices = (
        np.where(prep["variance_filter"].get_support())[0][
            prep["selector"].get_support()
        ]
    )

    checkpoint = {

        "model_state_dict": best_state,

        "input_size": int(X_train.shape[1]),

        "feature_columns": feature_columns,

        "selected_feature_names": [
            feature_columns[i]
            for i in selected_original_indices
        ],

        "imputer_statistics": torch.tensor(
            prep["imputer"].statistics_,
            dtype=torch.float32
        ),

        "variance_mask": torch.tensor(
            prep["variance_filter"].get_support(),
            dtype=torch.bool
        ),

        "selected_mask": torch.tensor(
            prep["selector"].get_support(),
            dtype=torch.bool
        ),

        "scaler_mean": torch.tensor(
            prep["scaler"].mean_,
            dtype=torch.float32
        ),

        "scaler_scale": torch.tensor(
            prep["scaler"].scale_,
            dtype=torch.float32
        ),

        "classes": {
            0: "No Stress",
            1: "Low Stress",
            2: "High Stress"
        },

        "stress_mapping": {
            0: 0,
            1: 1,
            2: 1,
            3: 2,
            4: 2
        },

        "best_epoch": best_epoch,
        "metrics": metrics,
        "independent_test_performed": True
    }

    checkpoint_path = OUTPUT_DIR / "colive_voice_mlp.pth"

    torch.save(
        checkpoint,
        checkpoint_path
    )

    history_path = OUTPUT_DIR / "colive_voice_training_history.csv"

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    metrics_path = OUTPUT_DIR / "colive_voice_test_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    # Save the exact participant-level split.
    split_values = np.empty(len(y), dtype=object)

    split_values[train_idx] = "train"
    split_values[val_idx] = "validation"
    split_values[test_idx] = "test"

    split_manifest = pd.DataFrame({
        "participant_id": participant_ids,
        "original_stress_score": np.rint(
            pd.read_csv(DATA_FILE)["stress"].to_numpy()
        ).astype(int),
        "stress_class": y,
        "split": split_values
    })

    split_manifest.to_csv(
        OUTPUT_DIR / "colive_voice_split_manifest.csv",
        index=False
    )

    print("\nHELD-OUT TEST RESULTS")
    print("=====================")
    print("Best epoch:", best_epoch)
    print(f"Accuracy: {test_accuracy*100:.2f}%")
    print(f"Balanced Accuracy: {balanced_accuracy*100:.2f}%")
    print(f"Macro F1: {test_f1*100:.2f}%")

    print("\nCLASS-WISE RESULTS")

    for i, name in enumerate(CLASS_NAMES):

        print(
            f"{name}: "
            f"Precision={precision[i]:.3f}, "
            f"Recall={recall[i]:.3f}, "
            f"F1={f1[i]:.3f}, "
            f"Support={support[i]}"
        )

    print("\nCONFUSION MATRIX")
    print(matrix)

    print("\nSAVED")
    print("Checkpoint:", checkpoint_path)
    print("Training history:", history_path)
    print("Metrics:", metrics_path)

    print(
        "\nNOTE: These are held-out participant-level results "
        "on the mapped self-reported stress labels."
    )


if __name__ == "__main__":
    main()