import numpy as np
from src.eeg.sam40_inference import SAM40EEGPredictor

predictor = SAM40EEGPredictor()

# Test the inference interface with one real held-out EEG window.
data_path = "data/processed/sam40_windows_v2.npz"
data = np.load(data_path, allow_pickle=False)
sample = data["X_test"][0]

result = predictor.predict(sample)

print("\nEEG INFERENCE TEST")
print("==================")
print("Input shape:", sample.shape)
print("Prediction:", result["prediction"])
print("Probabilities:")
for label, probability in result["probabilities"].items():
    print(f"  {label}: {probability:.4f}")
print("Model:", result["model"])
print("Checkpoint epoch:", result["model_epoch"])
print("Label type:", result["label_type"])
