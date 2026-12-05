import time
from copy import deepcopy


class MultimodalSynchronizer:
    """
    Matches facial and voice feature measurements using timestamps.

    Timestamps use time.monotonic() by default, so they are suitable
    for measuring time differences within a running application.
    """

    def __init__(self, tolerance_seconds=1.0):
        self.tolerance_seconds = tolerance_seconds

        self.latest_face = None
        self.latest_voice = None

        self.face_timestamp = None
        self.voice_timestamp = None

        self.face_sequence = 0
        self.voice_sequence = 0

        self.last_emitted_face_sequence = 0
        self.last_emitted_voice_sequence = 0

    def add_face(self, features, timestamp=None):
        """Store the latest facial feature measurements."""
        if features is None:
            return

        self.latest_face = deepcopy(features)
        self.face_timestamp = (
            time.monotonic() if timestamp is None else float(timestamp)
        )
        self.face_sequence += 1

    def add_voice(self, features, timestamp=None):
        """Store the latest voice feature measurements."""
        if features is None:
            return

        self.latest_voice = deepcopy(features)
        self.voice_timestamp = (
            time.monotonic() if timestamp is None else float(timestamp)
        )
        self.voice_sequence += 1

    def get_synchronized(self):
        """
        Return a combined record when both streams have fresh measurements
        within the configured time tolerance.

        Returns None if either stream is missing, either measurement is
        stale relative to the other, or no new pair is available.
        """
        if self.latest_face is None or self.latest_voice is None:
            return None

        # Require fresh measurements from both streams.
        if self.face_sequence <= self.last_emitted_face_sequence:
            return None

        if self.voice_sequence <= self.last_emitted_voice_sequence:
            return None

        time_difference = abs(self.face_timestamp - self.voice_timestamp)

        if time_difference > self.tolerance_seconds:
            return None

        self.last_emitted_face_sequence = self.face_sequence
        self.last_emitted_voice_sequence = self.voice_sequence

        return {
            "timestamp": max(self.face_timestamp, self.voice_timestamp),
            "face_timestamp": self.face_timestamp,
            "voice_timestamp": self.voice_timestamp,
            "time_difference": time_difference,
            "facial": deepcopy(self.latest_face),
            "voice": deepcopy(self.latest_voice),
        }

    def reset(self):
        """Clear stored measurements and sequence counters."""
        self.latest_face = None
        self.latest_voice = None

        self.face_timestamp = None
        self.voice_timestamp = None

        self.face_sequence = 0
        self.voice_sequence = 0

        self.last_emitted_face_sequence = 0
        self.last_emitted_voice_sequence = 0