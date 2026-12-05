import csv
import numpy as np
import torch

from pathlib import Path
from collections import Counter

from src.models.multimodal_cnn import MultimodalStressCNN


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "multimodal_samples"

OUTPUT_DIR = ROOT / "models" / "multimodal"

CHECKPOINT = OUTPUT_DIR / "multimodal_cnn_demo.pth"

CLASS_NAMES = {
    0: "No Stress",
    1: "Low Stress",
    2: "High Stress"
}

EPOCHS = 100
BATCH_SIZE = 4
LEARNING_RATE = 0.001
SEED = 42


def load_dataset():

    files = sorted(DATA_DIR.rglob("sample_*.npz"))

    if not files:
        raise RuntimeError("No training samples found.")

    facial_data = []
    voice_data = []
    labels = []
    participants = []

    for file in files:

        with np.load(file, allow_pickle=False) as data:

            facial = np.asarray(
                data["facial"],
                dtype=np.float32
            )

            voice = np.asarray(
                data["voice"],
                dtype=np.float32
            )

            label = int(data["label"])

            participant = str(
                data["participant_id"].item()
            )

            if facial.shape != (10, 30):
                raise ValueError(
                    f"Invalid facial shape in {file}"
                )

            if voice.shape != (7, 10):
                raise ValueError(
                    f"Invalid voice shape in {file}"
                )

            if label not in CLASS_NAMES:
                raise ValueError(
                    f"Invalid label in {file}"
                )

            if not (
                np.isfinite(facial).all()
                and np.isfinite(voice).all()
            ):
                raise ValueError(
                    f"Non-finite values in {file}"
                )

            facial_data.append(facial)
            voice_data.append(voice)
            labels.append(label)
            participants.append(participant)

    return (
        np.stack(facial_data),
        np.stack(voice_data),
        np.asarray(labels, dtype=np.int64),
        participants
    )


def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nMULTIMODAL CNN TRAINING")
    print("=======================")

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load samples
    facial, voice, labels, participants = load_dataset()

    total = len(labels)

    counts = Counter(labels.tolist())

    print("\nDATASET SUMMARY")
    print("----------------")
    print("Total samples:", total)
    print("Participants:", sorted(set(participants)))

    for label, name in CLASS_NAMES.items():
        print(f"{name}: {counts[label]}")

    # Ensure every class is represented.
    if any(counts[label] == 0 for label in CLASS_NAMES):
        raise RuntimeError("At least one class has no samples.")

    # Calculate normalization using collected samples.
    # This is a demo training setup, not an independent evaluation.
    facial_mean = facial.mean(
        axis=(0, 2), keepdims=True
    )

    facial_std = facial.std(
        axis=(0, 2), keepdims=True
    )

    voice_mean = voice.mean(
        axis=(0, 2), keepdims=True
    )

    voice_std = voice.std(
        axis=(0, 2), keepdims=True
    )

    facial_std = np.where(
        facial_std < 1e-6, 1.0, facial_std
    )

    voice_std = np.where(
        voice_std < 1e-6, 1.0, voice_std
    )

    facial = (facial - facial_mean) / facial_std
    voice = (voice - voice_mean) / voice_std

    # Move data to selected device.
    facial_tensor = torch.tensor(
        facial, dtype=torch.float32, device=device
    )

    voice_tensor = torch.tensor(
        voice, dtype=torch.float32, device=device
    )

    labels_tensor = torch.tensor(
        labels, dtype=torch.long, device=device
    )

    # Initialize model.
    model = MultimodalStressCNN().to(device)

    criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    print("\nMODEL TRAINING")
    print("---------------")
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    history = []

    # Train on all collected pilot samples.
    for epoch in range(EPOCHS):

        model.train()

        permutation = torch.randperm(
            total, device=device
        )

        total_loss = 0.0

        for start in range(0, total, BATCH_SIZE):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            batch_facial = facial_tensor[indices]
            batch_voice = voice_tensor[indices]
            batch_labels = labels_tensor[indices]

            optimizer.zero_grad(set_to_none=True)

            outputs = model(
                batch_facial,
                batch_voice
            )

            loss = criterion(
                outputs,
                batch_labels
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(indices)

        epoch_loss = total_loss / total

        # Training-set fit only.
        model.eval()

        with torch.no_grad():

            predictions = model(
                facial_tensor,
                voice_tensor
            ).argmax(dim=1)

            train_accuracy = (
                predictions == labels_tensor
            ).float().mean().item()

        history.append({
            "epoch": epoch + 1,
            "loss": epoch_loss,
            "training_accuracy": train_accuracy
        })

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch+1:03d}/{EPOCHS} | "
                f"Loss: {epoch_loss:.4f} | "
                f"Training accuracy: "
                f"{train_accuracy * 100:.2f}%"
            )

    # Save model and preprocessing information.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {

        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },

        "facial_mean": torch.tensor(facial_mean),
        "facial_std": torch.tensor(facial_std),

        "voice_mean": torch.tensor(voice_mean),
        "voice_std": torch.tensor(voice_std),

        "classes": CLASS_NAMES,

        "num_samples": total,

        "participants": sorted(set(participants)),

        "training_only_accuracy": train_accuracy,

        "independent_test_performed": False
    }

    torch.save(checkpoint, CHECKPOINT)

    # Save training history.
    history_path = OUTPUT_DIR / "training_history.csv"

    with open(history_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "loss",
                "training_accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nTRAINING COMPLETED")
    print("------------------")
    print("Samples:", total)
    print("Final loss:", round(epoch_loss, 5))
    print("Training accuracy:", round(train_accuracy * 100, 2), "%")
    print("Checkpoint:", CHECKPOINT)
    print("History:", history_path)

    print(
        "\nIMPORTANT: Training accuracy is not "
        "independent test accuracy."
    )


if __name__ == "__main__":
    main()