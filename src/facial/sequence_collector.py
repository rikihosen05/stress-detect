
from collections import deque

import numpy as np


class FacialSequenceCollector:
    """
    Collects 30 consecutive facial feature frames.

    Output shape: (10, 30)
    """

    FEATURE_NAMES = [
        "left_ear",
        "right_ear",
        "mean_ear",
        "mouth_aspect_ratio",
        "left_brow_eye_distance",
        "right_brow_eye_distance",
        "facial_symmetry_error",
        "nose_position_x",
        "nose_position_y",
        "head_movement",
    ]

    def __init__(self, sequence_length=30):
        self.sequence_length = sequence_length
        self.history = deque(maxlen=sequence_length)

    def update(self, features):
        if features is None:
            return None

        try:
            frame = np.array(
                [features[name] for name in self.FEATURE_NAMES],
                dtype=np.float32
            )
        except (KeyError, TypeError, ValueError):
            return None

        if not np.all(np.isfinite(frame)):
            return None

        self.history.append(frame)

        if len(self.history) < self.sequence_length:
            return None

        sequence = np.stack(self.history, axis=0)

        # Convert (30, 10) to CNN input format (10, 30)
        return sequence.T.copy()

    def is_ready(self):
        return len(self.history) == self.sequence_length

    def reset(self):
        self.history.clear()
