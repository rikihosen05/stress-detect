from collections import deque
import numpy as np


class TemporalFacialAnalyzer:

    def __init__(self, window_size=30):

        self.window_size = window_size

        self.feature_history = {
            "mean_ear": deque(maxlen=window_size),
            "mouth_aspect_ratio": deque(maxlen=window_size),
            "left_brow_eye_distance": deque(maxlen=window_size),
            "right_brow_eye_distance": deque(maxlen=window_size),
            "facial_symmetry_error": deque(maxlen=window_size),
            "head_movement": deque(maxlen=window_size)
        }

    def update(self, features):

        if features is None:
            return None

        for name in self.feature_history:

            value = features.get(name)

            if value is not None and np.isfinite(value):
                self.feature_history[name].append(float(value))

        if not self.is_ready():
            return None

        return self.get_statistics()

    def is_ready(self):

        return all(
            len(values) == self.window_size
            for values in self.feature_history.values()
        )

    def get_statistics(self):

        statistics = {}

        for name, values in self.feature_history.items():

            data = np.array(values, dtype=np.float64)

            statistics[f"{name}_mean"] = float(np.mean(data))
            statistics[f"{name}_std"] = float(np.std(data))
            statistics[f"{name}_min"] = float(np.min(data))
            statistics[f"{name}_max"] = float(np.max(data))

        return statistics

    def reset(self):

        for values in self.feature_history.values():
            values.clear()