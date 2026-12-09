from pathlib import Path
import argparse
import time
import warnings
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import sounddevice as sd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["No Stress", "Low Stress", "High Stress"]

FACE_PATH = ROOT / "models/external/ravdess_facial_video_cnn.pth"
VOICE_PATH = ROOT / "models/external/ravdess_voice_cnn.pth"
EEG_PATH = ROOT / "models/eeg/sam40_cnn_v2_best.pth"


class FacialVideoCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(3, 16, 3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(64, 96, 3, padding=1),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.40),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class VoiceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.45),
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(96, 3)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class EEGCNN(nn.Module):
    """
    Reconstructed from the saved EEG checkpoint parameter shapes.
    The original training architecture may require adjustments.
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 15), padding=(1, 7), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=(3, 9), padding=(1, 4), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 8))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_model(model_class, path):
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")

    checkpoint = torch.load(
        path, map_location=DEVICE, weights_only=False
    )

    model = model_class().to(DEVICE)
    state = checkpoint.get("model_state_dict", checkpoint)

    model.load_state_dict(state, strict=True)
    model.eval()

    print("Loaded:", path.name)
    return model, checkpoint


def predict(model, tensor):
    model.eval()
    with torch.no_grad():
        tensor = tensor.to(DEVICE)
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        index = int(probabilities.argmax().item())

    return {
        "label": CLASS_NAMES[index],
        "confidence": float(probabilities[index].item()),
        "probabilities": probabilities.cpu().numpy().tolist()
    }


def prepare_face(frames):
    selected = np.linspace(0, len(frames) - 1, 8).astype(int)
    output = []

    for idx in selected:
        frame = frames[idx]
        h, w = frame.shape[:2]

        # Face detection and crop.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )
        faces = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4,
            minSize=(50, 50)
        )

        if len(faces):
            x, y, fw, fh = max(
                faces, key=lambda box: box[2] * box[3]
            )
            margin_x = int(fw * 0.15)
            margin_y = int(fh * 0.15)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(w, x + fw + margin_x)
            y2 = min(h, y + fh + margin_y)
            frame = frame[y1:y2, x1:x2]

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (96, 96))
        frame = frame.astype(np.float32) / 255.0
        output.append(frame)

    array = np.asarray(output, dtype=np.float32)
    tensor = torch.from_numpy(array)
    tensor = tensor.permute(3, 0, 1, 2).unsqueeze(0)
    return tensor


def capture_webcam(duration):
    import cv2
    import time

    camera = None
    backends = [
        ("DirectShow", cv2.CAP_DSHOW),
        ("Media Foundation", cv2.CAP_MSMF),
        ("Default", cv2.CAP_ANY),
    ]

    for backend_name, backend in backends:
        print(f"Trying webcam backend: {backend_name}")
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            # Warm up the camera and verify that frames are actually arriving.
            for _ in range(20):
                ret, frame = cap.read()
                if ret and frame is not None:
                    camera = cap
                    print(f"Webcam connected using {backend_name}.")
                    break
                time.sleep(0.1)

        if camera is not None:
            break
        cap.release()

    if camera is None:
        raise RuntimeError(
            "Webcam could not provide frames. Close Camera/Teams/Zoom and "
            "check Windows Settings > Privacy & security > Camera."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frames = []
    start_time = time.time()
    last_capture = 0.0
    duration = max(float(duration), 15.0)

    print("Webcam monitoring started. Keep your face visible.")
    print("Collecting at least 8 frames...")

    try:
        while time.time() - start_time < duration:
            ret, frame = camera.read()

            if not ret or frame is None:
                time.sleep(0.05)
                continue

            now = time.time()
            if now - last_capture >= 0.12:
                frames.append(frame.copy())
                last_capture = now

            cv2.putText(
                frame,
                f"Captured frames: {len(frames)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            cv2.imshow("Stress Detection - Webcam", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") and len(frames) >= 8:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Total webcam frames captured: {len(frames)}")

    if len(frames) < 8:
        raise RuntimeError(
            f"Only {len(frames)} frames received from webcam. "
            "Check camera permissions or try another camera."
        )

    return frames


def capture_microphone(duration=10):
    print("\nMicrophone recording started. Speak naturally.")

    audio = sd.rec(
        int(duration * 16000),
        samplerate=16000,
        channels=1,
        dtype="float32"
    )
    sd.wait()

    audio = audio.flatten()

    if np.max(np.abs(audio)) < 0.002:
        raise RuntimeError(
            "Microphone recording is too quiet. Check microphone input."
        )

    return audio


def prepare_voice(audio):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=16000,
        n_fft=1024,
        hop_length=160,
        n_mels=64,
        fmin=40,
        fmax=7600,
        power=2.0
    )

    mel = librosa.power_to_db(mel, ref=np.max)
    mel = np.clip(mel, -80, 0)
    mel = (mel + 80.0) / 80.0

    if mel.shape[1] < 160:
        mel = np.pad(
            mel, ((0, 0), (0, 160 - mel.shape[1]))
        )
    else:
        start = (mel.shape[1] - 160) // 2
        mel = mel[:, start:start + 160]

    return torch.from_numpy(
        mel.astype(np.float32)
    ).unsqueeze(0).unsqueeze(0)


def load_eeg_file(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"EEG sample not found: {path}")

    if path.suffix.lower() == ".npy":
        data = np.load(path)
    elif path.suffix.lower() == ".npz":
        archive = np.load(path)
        candidates = [
            key for key in archive.files
            if key.lower() in ("x", "eeg", "data", "signal", "window")
        ]
        data = archive[candidates[0]] if candidates else archive[archive.files[0]]
    else:
        raise ValueError("EEG input must be .npy or .npz")

    data = np.asarray(data, dtype=np.float32)
    data = np.squeeze(data)

    # Expected checkpoint input: [batch, 1, channels, samples].
    if data.ndim == 2:
        if data.shape == (32, 512):
            pass
        elif data.shape == (512, 32):
            data = data.T
        else:
            raise ValueError(
                f"Expected EEG shape (32,512), got {data.shape}"
            )
    else:
        raise ValueError(
            f"Expected one 2D EEG window, got {data.shape}"
        )

    data = np.nan_to_num(data)
    return torch.from_numpy(data).unsqueeze(0).unsqueeze(0)


def show_result(name, result):
    print(f"\n{name}: {result['label']}")
    print(f"Confidence: {result['confidence'] * 100:.2f}%")
    print("Class probabilities:")

    for class_name, probability in zip(
        CLASS_NAMES, result["probabilities"]
    ):
        print(f"  {class_name}: {probability * 100:.2f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eeg",
        type=str,
        required=True,
        help="Path to one preprocessed EEG .npy window, shape (32,512)"
    )
    parser.add_argument("--duration", type=int, default=10)
    args = parser.parse_args()

    print("=" * 60)
    print("MULTIMODAL AI-BASED STRESS DETECTION SYSTEM")
    print("=" * 60)
    print("Device:", DEVICE)

    facial_model, _ = load_model(FacialVideoCNN, FACE_PATH)
    voice_model, _ = load_model(VoiceCNN, VOICE_PATH)
    eeg_model, _ = load_model(EEGCNN, EEG_PATH)

    print("\nAll three model checkpoints loaded.")

    frames = capture_webcam(args.duration)
    audio = capture_microphone(args.duration)

    face_tensor = prepare_face(frames)
    voice_tensor = prepare_voice(audio)
    eeg_tensor = load_eeg_file(args.eeg)

    facial_result = predict(facial_model, face_tensor)
    voice_result = predict(voice_model, voice_tensor)
    eeg_result = predict(eeg_model, eeg_tensor)

    show_result("FACIAL CNN", facial_result)
    show_result("VOICE CNN", voice_result)
    show_result("EEG CNN", eeg_result)

    # Live facial + voice fusion by averaging class probabilities.
    live_probabilities = (
        np.asarray(facial_result["probabilities"]) +
        np.asarray(voice_result["probabilities"])
    ) / 2.0

    live_index = int(np.argmax(live_probabilities))
    live_label = CLASS_NAMES[live_index]

    print("\n" + "=" * 60)
    print("LIVE FACIAL + VOICE RESULT")
    print("=" * 60)
    print("Prediction:", live_label)
    print(
        "Confidence:",
        f"{live_probabilities[live_index] * 100:.2f}%"
    )

    print("\nEEG COMPARISON")
    if live_label == eeg_result["label"]:
        print("AGREEMENT: Live facial+voice and EEG labels match.")
    else:
        print("DISAGREEMENT: The model outputs differ.")
        print("Live facial+voice:", live_label)
        print("EEG:", eeg_result["label"])

    print("\nINDIVIDUAL MODEL COMPARISON")
    predictions = [
        facial_result["label"],
        voice_result["label"],
        eeg_result["label"]
    ]

    print("Facial:", predictions[0])
    print("Voice:", predictions[1])
    print("EEG:", predictions[2])

    print("\nPrediction comparison completed.")
    print("These are experimental emotion-derived proxy predictions.")
    print("=" * 60)


if __name__ == "__main__":
    main()

