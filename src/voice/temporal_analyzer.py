from collections import deque
import numpy as np


class TemporalVoiceAnalyzer:

    def __init__(self, window_size=10):

        self.window_size = window_size

        self.history = {
            "pitch_mean": deque(maxlen=window_size),
            "pitch_std": deque(maxlen=window_size),
            "rms_mean": deque(maxlen=window_size),
            "rms_std": deque(maxlen=window_size),
            "zcr_mean": deque(maxlen=window_size),
            "zcr_std": deque(maxlen=window_size)
        }

    def update(self, features):

        if features is None:
            return None

        for name in self.history:

            value = features.get(name)

            if value is not None and np.isfinite(value):
                self.history[name].append(float(value))

        if not self.is_ready():
            return None

        return self.get_statistics()

    def is_ready(self):

        return all(
            len(values) == self.window_size
            for values in self.history.values()
        )

    def get_statistics(self):

        statistics = {}

        for name, values in self.history.items():

            data = np.array(values, dtype=np.float64)

            statistics[f"{name}_average"] = float(np.mean(data))
            statistics[f"{name}_variation"] = float(np.std(data))
            statistics[f"{name}_minimum"] = float(np.min(data))
            statistics[f"{name}_maximum"] = float(np.max(data))

        return statistics

    def reset(self):

        for values in self.history.values():
            values.clear()