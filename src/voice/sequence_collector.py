from collections import deque

import numpy as np


class VoiceSequenceCollector:
    """
    Collects 10 consecutive one-second voice feature segments.

    Output shape: (7, 10)

    Features:
        1. pitch_mean
        2. pitch_std
        3. rms_mean
        4. rms_std
        5. zcr_mean
        6. zcr_std
        7. voiced_ratio
    """

    FEATURE_NAMES = [
        "pitch_mean",
        "pitch_std",
        "rms_mean",
        "rms_std",
        "zcr_mean",
        "zcr_std",
        "voiced_ratio"
    ]

    def __init__(self, sequence_length=10):

        self.sequence_length = sequence_length

        self.history = deque(
            maxlen=sequence_length
        )

    def update(self, features):

        if features is None:
            return None

        try:
            segment = np.array(
                [
                    features[name]
                    for name in self.FEATURE_NAMES
                ],
                dtype=np.float32
            )

        except (KeyError, TypeError, ValueError):
            return None

        if not np.all(np.isfinite(segment)):
            return None

        self.history.append(segment)

        if len(self.history) < self.sequence_length:
            return None

        sequence = np.stack(
            self.history,
            axis=0
        )

        # Convert (10, 7) into (7, 10).
        return sequence.T.copy()

    def is_ready(self):

        return len(self.history) == self.sequence_length

    def reset(self):

        self.history.clear()


if __name__ == "__main__":

    collector = VoiceSequenceCollector(
        sequence_length=10
    )

    for i in range(10):

        test_features = {
            "pitch_mean": 120.0 + i,
            "pitch_std": 15.0,
            "rms_mean": 0.03,
            "rms_std": 0.01,
            "zcr_mean": 0.05,
            "zcr_std": 0.01,
            "voiced_ratio": 0.8
        }

        result = collector.update(test_features)

    print("VOICE SEQUENCE COLLECTOR TEST")
    print("-----------------------------")
    print("Ready:", collector.is_ready())
    print("Output shape:", result.shape)
    print("Data type:", result.dtype)

    assert result.shape == (7, 10)
    assert result.dtype == np.float32

    print("\nTEST PASSED")