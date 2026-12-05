import torch
import torch.nn as nn


class TemporalBranch(nn.Module):

    def __init__(self, input_features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(input_features, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

    def forward(self, x):
        return self.network(x)


class MultimodalStressCNN(nn.Module):

    """
    Multimodal temporal CNN.

    Facial input: (batch, 10, 30)
    Voice input:  (batch, 7, 10)
    Output:       (batch, 3)

    Classes:
        0 = No Stress
        1 = Low Stress
        2 = High Stress
    """

    def __init__(self, num_classes=3):
        super().__init__()

        self.facial_branch = TemporalBranch(10)
        self.voice_branch = TemporalBranch(7)

        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, facial, voice):

        facial_features = self.facial_branch(facial)
        voice_features = self.voice_branch(voice)

        combined = torch.cat(
            (facial_features, voice_features),
            dim=1
        )

        return self.classifier(combined)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = MultimodalStressCNN().to(device)

    facial = torch.randn(4, 10, 30, device=device)
    voice = torch.randn(4, 7, 10, device=device)

    with torch.no_grad():
        output = model(facial, voice)

    print("MULTIMODAL CNN TEST")
    print("-------------------")
    print("Device:", device)
    print("Facial input:", tuple(facial.shape))
    print("Voice input:", tuple(voice.shape))
    print("Output:", tuple(output.shape))
    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    assert output.shape == (4, 3)

    print("CNN TEST PASSED")
    