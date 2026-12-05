import time
import numpy as np

from src.facial.sequence_collector import FacialSequenceCollector
from src.voice.sequence_collector import VoiceSequenceCollector


class MultimodalSequenceCollector:
    """
    Collects overlapping facial and voice observation windows.

    Facial: 10 features x 30 frames
    Voice:  7 features x 10 one-second segments

    Synchronization is based on observation-window overlap,
    not sequence processing completion times.
    """

    def __init__(
        self,
        duration_seconds=10.0,
        facial_samples=30,
        voice_segments=10,
        voice_segment_duration=1.0,
        max_center_difference=0.75,
        min_overlap_ratio=0.80
    ):

        self.duration_seconds = duration_seconds
        self.facial_samples = facial_samples
        self.voice_segments = voice_segments
        self.voice_segment_duration = voice_segment_duration
        self.max_center_difference = max_center_difference
        self.min_overlap_ratio = min_overlap_ratio

        self.face_interval = (
            duration_seconds / (facial_samples - 1)
        )

        self.facial_collector = FacialSequenceCollector(
            sequence_length=facial_samples
        )

        self.voice_collector = VoiceSequenceCollector(
            sequence_length=voice_segments
        )

        self.dropped_blocks = 0
        self.reset()

    def reset(self):

        self.facial_collector.reset()
        self.voice_collector.reset()

        self.block_start_time = None
        self.last_face_sample_time = None

        self.face_timestamps = []
        self.voice_centers = []

        self.facial_sequence = None
        self.voice_sequence = None

    @staticmethod
    def _valid_features(features, feature_names):

        if not isinstance(features, dict):
            return False

        try:
            values = np.asarray(
                [features[name] for name in feature_names],
                dtype=np.float32
            )
        except (KeyError, TypeError, ValueError):
            return False

        return bool(np.all(np.isfinite(values)))

    def _check_timeout(self, timestamp):

        if self.block_start_time is None:
            return

        if timestamp - self.block_start_time > self.duration_seconds + 3.0:

            self.dropped_blocks += 1
            self.reset()

    def update_face(self, features, timestamp=None):

        now = (
            time.monotonic()
            if timestamp is None else float(timestamp)
        )

        self._check_timeout(now)

        if self.facial_sequence is not None:
            return self._emit_if_ready()

        if not self._valid_features(
            features,
            FacialSequenceCollector.FEATURE_NAMES
        ):
            return None

        if self.block_start_time is None:
            self.block_start_time = now

        if self.last_face_sample_time is not None:

            elapsed = now - self.last_face_sample_time

            if elapsed < self.face_interval - 1e-6:
                return None

        previous_count = len(
            self.facial_collector.history
        )

        sequence = self.facial_collector.update(features)

        current_count = len(
            self.facial_collector.history
        )

        if current_count > previous_count:

            self.face_timestamps.append(now)
            self.last_face_sample_time = now

        if sequence is not None:

            self.facial_sequence = sequence

        return self._emit_if_ready()

    def update_voice(self, features, timestamp=None):

        center_time = (
            time.monotonic()
            if timestamp is None else float(timestamp)
        )

        self._check_timeout(center_time)

        if self.voice_sequence is not None:
            return self._emit_if_ready()

        if not self._valid_features(
            features,
            VoiceSequenceCollector.FEATURE_NAMES
        ):
            return None

        if self.block_start_time is None:
            self.block_start_time = center_time

        previous_count = len(
            self.voice_collector.history
        )

        sequence = self.voice_collector.update(features)

        current_count = len(
            self.voice_collector.history
        )

        if current_count > previous_count:
            self.voice_centers.append(center_time)

        if sequence is not None:
            self.voice_sequence = sequence

        return self._emit_if_ready()

    def _emit_if_ready(self):

        if (
            self.facial_sequence is None
            or self.voice_sequence is None
        ):
            return None

        if (
            len(self.face_timestamps) != self.facial_samples
            or len(self.voice_centers) != self.voice_segments
        ):
            self.dropped_blocks += 1
            self.reset()
            return None

        # Facial observation interval.
        face_start = self.face_timestamps[0]
        face_end = self.face_timestamps[-1]

        # Voice timestamps refer to segment centres.
        half_segment = self.voice_segment_duration / 2.0

        voice_start = self.voice_centers[0] - half_segment
        voice_end = self.voice_centers[-1] + half_segment

        # Calculate overlapping observation duration.
        overlap = max(
            0.0,
            min(face_end, voice_end)
            - max(face_start, voice_start)
        )

        face_duration = face_end - face_start
        voice_duration = voice_end - voice_start

        minimum_duration = min(
            face_duration,
            voice_duration
        )

        overlap_ratio = (
            overlap / minimum_duration
            if minimum_duration > 0 else 0.0
        )

        # Compare observation-window centres.
        face_center = (face_start + face_end) / 2.0
        voice_center = (voice_start + voice_end) / 2.0

        center_difference = abs(
            face_center - voice_center
        )

        if (
            center_difference > self.max_center_difference
            or overlap_ratio < self.min_overlap_ratio
        ):
            self.dropped_blocks += 1
            self.reset()
            return None

        result = {
            "facial": self.facial_sequence.copy(),
            "voice": self.voice_sequence.copy(),
            "started_at": min(face_start, voice_start),
            "completed_at": max(face_end, voice_end),
            "facial_window": (face_start, face_end),
            "voice_window": (voice_start, voice_end),
            "synchronization_difference": center_difference,
            "overlap_ratio": overlap_ratio
        }

        self.reset()

        return result


if __name__ == "__main__":

    collector = MultimodalSequenceCollector()

    facial_features = {
        "left_ear": 0.3,
        "right_ear": 0.3,
        "mean_ear": 0.3,
        "mouth_aspect_ratio": 0.2,
        "left_brow_eye_distance": 0.1,
        "right_brow_eye_distance": 0.1,
        "facial_symmetry_error": 0.02,
        "nose_position_x": 0.5,
        "nose_position_y": 0.5,
        "head_movement": 0.01
    }

    voice_features = {
        "pitch_mean": 120.0,
        "pitch_std": 15.0,
        "rms_mean": 0.03,
        "rms_std": 0.01,
        "zcr_mean": 0.05,
        "zcr_std": 0.01,
        "voiced_ratio": 0.8
    }

    events = []

    # 30 facial samples across 10 seconds.
    for i in range(30):
        timestamp = 100.0 + i * 10.0 / 29
        events.append((timestamp, "face"))

    # Ten voice segments, each covering one second.
    # Their timestamps are segment centres.
    for i in range(10):
        timestamp = 100.5 + i
        events.append((timestamp, "voice"))

    events.sort()

    result = None

    for timestamp, modality in events:

        if modality == "face":
            result = collector.update_face(
                facial_features,
                timestamp
            )
        else:
            result = collector.update_voice(
                voice_features,
                timestamp
            )

    assert result is not None

    print("MULTIMODAL WINDOW SYNCHRONIZATION TEST")
    print("--------------------------------------")
    print("Facial shape:", result["facial"].shape)
    print("Voice shape:", result["voice"].shape)

    print(
        "Synchronization difference:",
        round(result["synchronization_difference"], 4)
    )

    print(
        "Observation overlap:",
        round(result["overlap_ratio"] * 100, 2),
        "%"
    )

    assert result["facial"].shape == (10, 30)
    assert result["voice"].shape == (7, 10)
    assert result["overlap_ratio"] >= 0.80

    print("\nTEST PASSED")