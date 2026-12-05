
import torch
import torch.nn as nn


class EEGStressCNN(nn.Module):
    """
    Lightweight EEG CNN.

    Input:  (batch_size, 1, 32, 512)
    Output: (batch_size, 3)
    """

    def __init__(self, num_classes=3):
        super().__init__()

        self.features = nn.Sequential(

            # Temporal feature extraction
            nn.Conv2d(
                1, 16,
                kernel_size=(1, 63),
                padding=(0, 31),
                bias=False
            ),
            nn.BatchNorm2d(16),

            # Spatial feature extraction across 32 channels
            nn.Conv2d(
                16, 32,
                kernel_size=(32, 1),
                groups=16,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ELU(),

            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(0.25),

            # Depthwise temporal convolution
            nn.Conv2d(
                32, 32,
                kernel_size=(1, 15),
                padding=(0, 7),
                groups=32,
                bias=False
            ),

            # Pointwise convolution
            nn.Conv2d(
                32, 32,
                kernel_size=(1, 1),
                bias=False
            ),

            nn.BatchNorm2d(32),
            nn.ELU(),

            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16, 64),
            nn.ELU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = EEGStressCNN().to(device)

    # Simulate a batch with the real EEG input dimensions.
    sample = torch.randn(
        8, 1, 32, 512,
        device=device
    )

    with torch.no_grad():
        output = model(sample)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("EEG CNN INITIALIZED")
    print("-------------------")
    print("Device:", device)
    print("Input shape:", tuple(sample.shape))
    print("Output shape:", tuple(output.shape))
    print("Trainable parameters:", parameters)
    print("GPU:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    assert output.shape == (8, 3)

    print("\nCNN TEST PASSED")
