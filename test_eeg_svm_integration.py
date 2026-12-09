import numpy as np
from src.eeg.feature_inference import (
    extract_features,
    get_feature_predictor
)

data = np.load(
    "data/processed/sam40_windows_v2.npz",
    allow_pickle=True
)

sample = data["X_test"][0]

print("Input shape:", sample.shape)

features = extract_features(sample)
print("Extracted feature shape:", features.shape)

predictor = get_feature_predictor()
result = predictor.predict(sample)

print("\nSVM PREDICTION:")
for key, value in result.items():
    print(f"{key}: {value}")

assert features.shape == (1, 416)
assert result["prediction"] in [
    "No Stress", "Low Stress", "High Stress"
]

print("\nSVM INFERENCE TEST PASSED")
