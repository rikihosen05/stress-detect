
import threading
import time

from src.voice.audio_stream import AudioStream
from src.voice.feature_extractor import VoiceFeatureExtractor
from src.voice.temporal_analyzer import TemporalVoiceAnalyzer
from src.app.live_prediction_service import live_prediction_service


class VoiceStream:

    def __init__(self):

        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.thread = None
        self.microphone = None

        self.running = False
        self.error = None

        self.latest_features = None
        self.temporal_features = None

        self.processed_segments = 0

    def start(self):

        if self.thread and self.thread.is_alive():
            return True

        self.stop_event.clear()

        with self.lock:
            self.error = None
            self.latest_features = None
            self.temporal_features = None
            self.processed_segments = 0
            self.running = False

        self.thread = threading.Thread(
            target=self._audio_loop,
            daemon=True
        )

        self.thread.start()

        return True

    def stop(self):

        self.stop_event.set()

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)

        with self.lock:
            if not self.thread or not self.thread.is_alive():
                self.running = False

        return True

    def _audio_loop(self):

        microphone = None

        try:

            microphone = AudioStream(
                sample_rate=16000,
                block_size=1600
            )

            extractor = VoiceFeatureExtractor(
                sample_rate=16000
            )

            analyzer = TemporalVoiceAnalyzer(
                window_size=10
            )

            microphone.start()

            with self.lock:
                self.microphone = microphone
                self.running = True
                self.error = None

            audio_chunks = []

            while not self.stop_event.is_set():

                chunk = microphone.read(timeout=0.2)

                if chunk is None:
                    continue

                audio_chunks.append(chunk)

                # Ten 100 ms chunks = one second.
                if len(audio_chunks) < 10:
                    continue

                audio_segment = audio_chunks[:10]
                del audio_chunks[:10]

                import numpy as np

                import numpy as np
                audio = np.concatenate(audio_segment)

                features = extractor.extract(audio)

                if features is None:
                    continue

                temporal = analyzer.update(features)

                # Approximate the centre of this one-second audio segment.
                live_prediction_service.update_voice(
                    features,
                    timestamp=time.monotonic() - 0.5
                )

                with self.lock:

                    self.latest_features = features
                    self.temporal_features = temporal
                    self.processed_segments += 1

        except Exception as exc:

            with self.lock:
                self.error = str(exc)

        finally:

            if microphone is not None:
                try:
                    microphone.stop()
                except Exception:
                    pass

            with self.lock:
                self.running = False
                self.microphone = None

    def get_status(self):

        with self.lock:

            return {
                "running": self.running,
                "error": self.error,
                "features": self.latest_features,
                "temporal_features": self.temporal_features,
                "processed_segments": self.processed_segments
            }


voice_stream = VoiceStream()
