import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

REPO = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "StressNet-Detecting-stress-from-thermal-videos"
)

DATA_PATH = os.path.join(REPO, "data", "isti_labels", "sample_isti.npy")
OUTPUT_DIR = "models/facial"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "stressnet_isti_cnn.pth")

WINDOW = 64
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.001

class ISTICNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.regressor(self.features(x))


def create_windows(signal):
    windows = []
    targets = []

    for i in range(len(signal) - WINDOW):
        windows.append(signal[i:i + WINDOW])
        targets.append(signal[i + WINDOW])

    x = np.asarray(windows, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)

    return x, y


def main():
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(f"ISTI file not found: {DATA_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    signal = np.load(DATA_PATH).astype(np.float32)

    if signal.ndim != 1 or len(signal) <= WINDOW + 10:
        raise ValueError("ISTI signal is too short or has an unexpected shape.")

    mean = float(signal.mean())
    std = float(signal.std())

    if std == 0:
        raise ValueError("ISTI signal has zero variance.")

    normalized = (signal - mean) / std
    x, y = create_windows(normalized)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, shuffle=False
    )

    train_dataset = TensorDataset(
        torch.tensor(x_train).unsqueeze(1),
        torch.tensor(y_train).unsqueeze(1)
    )

    test_x = torch.tensor(x_test).unsqueeze(1)
    test_y = torch.tensor(y_test).unsqueeze(1)

    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ISTICNN().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    print("Device:", device)
    print("Signal samples:", len(signal))
    print("Training windows:", len(x_train))
    print("Testing windows:", len(x_test))

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            predictions = model(test_x.to(device))
            test_loss = criterion(
                predictions, test_y.to(device)
            ).item()

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {total_loss / len(loader):.6f} | "
            f"Test Loss: {test_loss:.6f}"
        )

    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "window_size": WINDOW,
        "signal_mean": mean,
        "signal_std": std,
        "task": "ISTI next-sample regression",
        "architecture": "1D CNN"
    }, OUTPUT_PATH)

    print("\nTraining completed.")
    print("Saved model:", OUTPUT_PATH)
    print("NOTE: This is ISTI regression, NOT a facial stress classifier.")


if __name__ == "__main__":
    main()
