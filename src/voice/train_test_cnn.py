from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
DATA_ROOT = Path.home() / "Downloads" / "VoiceStressDistress"
MODEL_PATH = Path("models/voice/voice_cnn.pth")

RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]

# Original ordinal stress values:
# 0,1 -> No Stress | 2,3 -> Low Stress | 4 -> High Stress
STRESS_MAPPING = {
    0: 0, 1: 0,
    2: 1, 3: 1,
    4: 2
}

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", DEVICE)


# --------------------------------------------------
# LOAD AND MERGE DATASET
# --------------------------------------------------
def load_voice_data():
    all_data = []

    feature_types = [
        "prosody",
        "phonation",
        "articulation",
        "phonological"
    ]

    for gender in ["female", "male"]:
        metadata_path = DATA_ROOT / f"metadata_{gender}.pkl"

        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)

        metadata = pd.read_pickle(metadata_path)

        if not {"participant_id", "stress"}.issubset(metadata.columns):
            raise ValueError(f"Required columns missing in {metadata_path.name}")

        metadata = metadata[["participant_id", "stress"]].copy()

        merged = metadata

        for feature_type in feature_types:
            filename = f"{feature_type}_1_{gender}.pkl"
            path = DATA_ROOT / filename

            if not path.exists():
                raise FileNotFoundError(path)

            features = pd.read_pickle(path)

            if "participant_id" not in features.columns:
                raise ValueError(f"participant_id missing in {filename}")

            merged = merged.merge(
                features,
                on="participant_id",
                how="inner",
                validate="one_to_one"
            )

        merged["gender_code"] = 0 if gender == "female" else 1
        all_data.append(merged)

        print(f"{gender}: {len(merged)} matched participants")

    data = pd.concat(all_data, ignore_index=True)

    data["stress"] = pd.to_numeric(data["stress"], errors="coerce")
    data = data.dropna(subset=["stress"]).copy()

    data["stress"] = data["stress"].astype(int)
    data = data[data["stress"].isin(STRESS_MAPPING)].copy()
    data["label"] = data["stress"].map(STRESS_MAPPING)

    # Keep numerical voice features and gender.
    excluded = {"participant_id", "stress", "label"}
    feature_columns = [
        column for column in data.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(data[column])
    ]

    data[feature_columns] = data[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    # Remove columns that contain no usable values.
    feature_columns = [
        column for column in feature_columns
        if data[column].notna().any()
    ]

    if not feature_columns:
        raise ValueError("No usable numerical voice features found.")

    X = data[feature_columns].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy(dtype=np.int64)

    print("\nTotal participants:", len(data))
    print("Number of voice features:", len(feature_columns))
    print("\nThree-class distribution:")

    for index, name in enumerate(CLASS_NAMES):
        print(f"{name}: {int(np.sum(y == index))}")

    return X, y, feature_columns


# --------------------------------------------------
# CNN MODEL
# --------------------------------------------------
class VoiceCNN(nn.Module):
    def __init__(self, input_features, num_classes=3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class VoiceTensorDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


# --------------------------------------------------
# TRAIN AND TEST
# --------------------------------------------------
def main():
    X, y, feature_columns = load_voice_data()

    # Split before fitting preprocessing to avoid test-data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Median imputation using training data only.
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)

    X_train = np.where(np.isnan(X_train), medians, X_train)
    X_test = np.where(np.isnan(X_test), medians, X_test)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    train_loader = DataLoader(
        VoiceTensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        VoiceTensorDataset(X_test, y_test),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = VoiceCNN(X_train.shape[1]).to(DEVICE)

    counts = np.bincount(y_train, minlength=3)
    weights = len(y_train) / (3.0 * np.maximum(counts, 1))
    class_weights = torch.tensor(
        weights, dtype=torch.float32, device=DEVICE
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    best_loss = float("inf")
    best_state = None

    print("\n========== TRAINING VOICE CNN ==========")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)

        average_loss = total_loss / len(train_loader.dataset)

        model.eval()
        validation_loss = 0.0

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(inputs)
                validation_loss += (
                    criterion(outputs, labels).item() * inputs.size(0)
                )

        validation_loss /= len(test_loader.dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"| Train Loss: {average_loss:.4f} "
            f"| Test Loss: {validation_loss:.4f}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("CNN training did not produce a model.")

    model.load_state_dict(best_state)
    model.eval()

    # --------------------------------------------------
    # FINAL TEST RESULTS
    # --------------------------------------------------
    predictions = []

    with torch.no_grad():
        for inputs, _ in test_loader:
            outputs = model(inputs.to(DEVICE))
            predictions.extend(outputs.argmax(dim=1).cpu().numpy())

    accuracy = accuracy_score(y_test, predictions)

    print("\n========== VOICE CNN TEST RESULTS ==========")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1, 2]))

    # --------------------------------------------------
    # SAVE MODEL AND PREPROCESSING INFORMATION
    # --------------------------------------------------
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "input_features": len(feature_columns),
        "feature_columns": feature_columns,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "imputation_medians": medians.tolist(),
        "class_names": CLASS_NAMES,
        "stress_mapping": STRESS_MAPPING,
        "test_accuracy": float(accuracy)
    }, MODEL_PATH)

    print(f"\nSaved voice CNN model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
