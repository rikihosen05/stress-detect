from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path("data/facial")
MODEL_PATH = Path("models/facial/facial_cnn.pth")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 15
BATCH_SIZE = 32
IMAGE_SIZE = 128


class FacialCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, classes):
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * len(classes)
    class_total = [0] * len(classes)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            predictions = model(images).argmax(1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                class_correct[label] += (
                    predictions[i].item() == label
                )

    print(f"\nTest accuracy: {100 * correct / max(total, 1):.2f}%")

    for i, name in enumerate(classes):
        accuracy = 100 * class_correct[i] / max(class_total[i], 1)
        print(f"{name}: {accuracy:.2f}%")


def main():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    train_data = datasets.ImageFolder(
        ROOT / "train", transform=train_transform
    )

    test_data = datasets.ImageFolder(
        ROOT / "test", transform=test_transform
    )

    if train_data.classes != test_data.classes:
        raise ValueError("Training and testing classes do not match.")

    if len(train_data) == 0 or len(test_data) == 0:
        raise ValueError("Training or testing dataset is empty.")

    print("Classes:", train_data.classes)
    print("Training images:", len(train_data))
    print("Testing images:", len(test_data))
    print("Device:", DEVICE)

    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0
    )

    test_loader = DataLoader(
        test_data, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    model = FacialCNN(len(train_data.classes)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # TRAINING
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {running_loss / len(train_loader):.4f}"
        )

    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": train_data.classes
    }, MODEL_PATH)

    print("\nFacial CNN saved:", MODEL_PATH)

    # TESTING
    evaluate(model, test_loader, train_data.classes)


if __name__ == "__main__":
    main()
