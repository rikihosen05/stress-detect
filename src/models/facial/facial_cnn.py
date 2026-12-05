
import torch
import torch.nn as nn


class FacialCNN(nn.Module):
    """
    1D CNN for facial stress classification.

    Input shape:  (batch_size, 10, 30)
    Output shape: (batch_size, 3)

    Classes:
        0 - No Stress
        1 - Low Stress
        2 - High Stress
    """

    def __init__(self, num_features=10, num_classes=3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(num_features, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
