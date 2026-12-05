import numpy as np


class MultimodalFeatureFusion:
    """
    Combines synchronised facial and voice measurements
    into a fixed-order numerical feature vector.

    Standardisation is fitted using training data only.
    """

    FACIAL_FEATURES = [
        "mean_ear_mean",
        "mean_ear_std",
        "mouth_aspect_ratio_mean",
        "head_movement_mean"
    ]

    VOICE_FEATURES = [
        "pitch_mean",
        "pitch_std",
        "rms_mean",
        "rms_std",
        "zcr_mean",
        "zcr_std",
        "voiced_ratio"
    ]

    def __init__(self):
        self.feature_names = (
            [f"facial_{name}" for name in self.FACIAL_FEATURES]
            + [f"voice_{name}" for name in self.VOICE_FEATURES]
        )

        self.mean = None
        self.std = None
        self.is_fitted = False

    @staticmethod
    def _safe_value(data, key):
        """Return a finite numerical value, or zero if unavailable."""
        if not isinstance(data, dict):
            return 0.0

        try:
            value = float(data.get(key, 0.0))
        except (TypeError, ValueError):
            return 0.0

        if not np.isfinite(value):
            return 0.0

        return value

    def extract_vector(self, fusion_record):
        """
        Extract features in a consistent order.

        Expected input:
        {
            "facial": {...},
            "voice": {...}
        }
        """

        if not isinstance(fusion_record, dict):
            raise ValueError("Fusion record must be a dictionary.")

        facial = fusion_record.get("facial", {})
        voice = fusion_record.get("voice", {})

        values = []

        for key in self.FACIAL_FEATURES:
            values.append(self._safe_value(facial, key))

        for key in self.VOICE_FEATURES:
            values.append(self._safe_value(voice, key))

        vector = np.asarray(values, dtype=np.float32)

        return vector

    def fit(self, training_vectors):
        """
        Learn mean and standard deviation from training data.

        training_vectors must have shape:
        (number_of_samples, number_of_features)
        """

        data = np.asarray(training_vectors, dtype=np.float32)

        if data.ndim != 2:
            raise ValueError("Training data must be a 2D array.")

        if data.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, "
                f"received {data.shape[1]}."
            )

        if data.shape[0] < 2:
            raise ValueError("At least two training samples are required.")

        if not np.all(np.isfinite(data)):
            raise ValueError("Training data contains invalid values.")

        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)

        # Avoid division by zero for constant features.
        self.std = np.where(self.std < 1e-8, 1.0, self.std)

        self.is_fitted = True

        return self

    def transform(self, vector):
        """Standardise a feature vector using training statistics."""

        vector = np.asarray(vector, dtype=np.float32)

        if vector.shape != (len(self.feature_names),):
            raise ValueError("Feature vector has an incorrect shape.")

        if not np.all(np.isfinite(vector)):
            raise ValueError("Feature vector contains invalid values.")

        if not self.is_fitted:
            raise RuntimeError(
                "Fusion module has not been fitted with training data."
            )

        return ((vector - self.mean) / self.std).astype(np.float32)

    def fuse(self, fusion_record, normalize=False):
        """
        Produce the combined feature representation.

        normalize=False returns raw measurements.
        normalize=True requires fitted training statistics.
        """

        vector = self.extract_vector(fusion_record)

        if normalize:
            vector = self.transform(vector)

        return {
            "feature_names": self.feature_names.copy(),
            "features": vector,
            "feature_count": len(vector),
            "normalization_applied": normalize
        }