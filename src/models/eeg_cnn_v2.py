import torch
import torch.nn as nn


class EEGStressCNNv2(nn.Module):
    """
    Regularized EEG CNN for three-class stress classification.

    Input:  (batch_size, 1, 32, 512)
    Output: (batch_size, 3)

    Classes:
        0 = No Stress
        1 = Low Stress
        2 = High Stress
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
            nn.ELU(),

            # Spatial feature extraction across EEG channels
            nn.Conv2d(
                16, 32,
                kernel_size=(32, 1),
                groups=16,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ELU(),

            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout2d(0.35),

            # Depthwise temporal convolution
            nn.Conv2d(
                32, 32,
                kernel_size=(1, 15),
                padding=(0, 7),
                groups=32,
                bias=False
            ),

            # Pointwise feature combination
            nn.Conv2d(
                32, 32,
                kernel_size=(1, 1),
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ELU(),

            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout2d(0.35)
        )

        # Preserve four coarse temporal feature regions.
        self.pool = nn.AdaptiveAvgPool2d((1, 4))

        # Smaller classifier to reduce overfitting.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4, 32),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):

        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 32, 512):
            raise ValueError(
                f"Expected input shape (batch, 1, 32, 512), "
                f"received {tuple(x.shape)}"
            )

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = EEGStressCNNv2().to(device)

    sample = torch.randn(
        8, 1, 32, 512,
        device=device
    )

    with torch.no_grad():
        output = model(sample)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("EEG CNN V2 INITIALIZED")
    print("----------------------")
    print("Device:", device)
    print("Input shape:", tuple(sample.shape))
    print("Output shape:", tuple(output.shape))
    print("Trainable parameters:", parameters)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    assert output.shape == (8, 3)

    print("\nCNN V2 TEST PASSED")   