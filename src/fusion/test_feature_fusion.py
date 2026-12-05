import numpy as np

from src.fusion.feature_fusion import MultimodalFeatureFusion


def main():

    fusion = MultimodalFeatureFusion()

    # Simulated synchronised measurements
    fusion_record = {
        "facial": {
            "mean_ear_mean": 0.28,
            "mean_ear_std": 0.02,
            "mouth_aspect_ratio_mean": 0.15,
            "head_movement_mean": 0.03
        },

        "voice": {
            "pitch_mean": 145.5,
            "pitch_std": 25.2,
            "rms_mean": 0.015,
            "rms_std": 0.004,
            "zcr_mean": 0.08,
            "zcr_std": 0.02,
            "voiced_ratio": 0.75
        }
    }

    # Extract the combined vector
    result = fusion.fuse(
        fusion_record,
        normalize=False
    )

    print("\nMULTIMODAL FEATURE FUSION TEST")
    print("--------------------------------")

    print("Feature count:", result["feature_count"])

    print("\nFeature names and values:")

    for name, value in zip(
        result["feature_names"],
        result["features"]
    ):
        print(f"{name}: {value:.5f}")

    # Check expected feature count
    assert result["feature_count"] == 11

    # Check that all values are valid
    assert np.all(np.isfinite(result["features"]))

    print("\nRaw feature extraction: PASSED")

    # Simulated training samples for testing standardisation.
    # These are test values, NOT real training data.
    training_vectors = np.array([
        [0.27, 0.02, 0.14, 0.03, 140, 20, 0.014, 0.003, 0.07, 0.01, 0.70],
        [0.29, 0.03, 0.16, 0.04, 150, 25, 0.016, 0.004, 0.09, 0.02, 0.80],
        [0.28, 0.01, 0.15, 0.02, 145, 22, 0.015, 0.005, 0.08, 0.015, 0.75]
    ], dtype=np.float32)

    fusion.fit(training_vectors)

    normalised_result = fusion.fuse(
        fusion_record,
        normalize=True
    )

    assert normalised_result["normalization_applied"]
    assert np.all(np.isfinite(normalised_result["features"]))

    print("Feature standardisation: PASSED")
    print("\nAll fusion tests completed successfully.")


if __name__ == "__main__":
    main()