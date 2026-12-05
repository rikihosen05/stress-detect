import threading
from pathlib import Path

import numpy as np
import torch

from src.models.multimodal_cnn import MultimodalStressCNN


class MultimodalStressPredictor:

    CLASS_NAMES = {
        0: "No Stress",
        1: "Low Stress",
        2: "High Stress"
    }

    def __init__(self, checkpoint_path=None):

        project_root = Path(__file__).resolve().parents[2]

        if checkpoint_path is None:
            checkpoint_path = (
                project_root
                / "models"
                / "multimodal"
                / "multimodal_cnn_demo.pth"
            )

        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Multimodal CNN checkpoint not found: "
                f"{self.checkpoint_path}"
            )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.lock = threading.Lock()

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        self.model = MultimodalStressCNN(
            num_classes=3
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        # Use exactly the same normalization learned during training.
        self.facial_mean = checkpoint["facial_mean"].to(self.device)
        self.facial_std = checkpoint["facial_std"].to(self.device)

        self.voice_mean = checkpoint["voice_mean"].to(self.device)
        self.voice_std = checkpoint["voice_std"].to(self.device)

        self.training_samples = checkpoint["num_samples"]

        self.participants = checkpoint["participants"]

        self.independent_test_performed = checkpoint[
            "independent_test_performed"
        ]

        print("Multimodal CNN loaded successfully.")
        print("Device:", self.device)
        print("Training samples:", self.training_samples)

    def predict(self, facial, voice):

        facial = np.asarray(facial, dtype=np.float32)
        voice = np.asarray(voice, dtype=np.float32)

        if facial.shape != (10, 30):
            raise ValueError(
                f"Expected facial shape (10, 30), "
                f"received {facial.shape}"
            )

        if voice.shape != (7, 10):
            raise ValueError(
                f"Expected voice shape (7, 10), "
                f"received {voice.shape}"
            )

        if not (
            np.isfinite(facial).all()
            and np.isfinite(voice).all()
        ):
            raise ValueError(
                "Input contains NaN or infinite values."
            )

        facial_tensor = torch.from_numpy(
            facial
        ).unsqueeze(0).to(self.device)

        voice_tensor = torch.from_numpy(
            voice
        ).unsqueeze(0).to(self.device)

        # Apply training-set normalization.
        facial_tensor = (
            facial_tensor - self.facial_mean
        ) / self.facial_std

        voice_tensor = (
            voice_tensor - self.voice_mean
        ) / self.voice_std

        with self.lock:
            with torch.no_grad():

                logits = self.model(
                    facial_tensor,
                    voice_tensor
                )

                probabilities = torch.softmax(
                    logits,
                    dim=1
                )[0]

        predicted_class = int(
            torch.argmax(probabilities).item()
        )

        probability_values = probabilities.cpu().tolist()

        return {
            "class_id": predicted_class,
            "label": self.CLASS_NAMES[predicted_class],
            "confidence": probability_values[predicted_class],
            "probabilities": {
                self.CLASS_NAMES[i]: probability_values[i]
                for i in range(3)
            },
            "training_samples": self.training_samples,
            "independent_test_performed":
                self.independent_test_performed
        }