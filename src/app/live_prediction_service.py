import threading
import time

from src.fusion.multimodal_sequence_collector import (
    MultimodalSequenceCollector
)


class LivePredictionService:

    def __init__(self):
        self.lock = threading.Lock()
        self.collector = MultimodalSequenceCollector()
        self.predictor = None

        self.latest_prediction = None
        self.last_error = None
        self.predictions_count = 0
        self.last_prediction_time = None

    def _load_predictor(self):
        if self.predictor is None:
            from src.app.stress_predictor import (
                MultimodalStressPredictor
            )
            self.predictor = MultimodalStressPredictor()

    def update_face(self, features, timestamp=None):
        with self.lock:
            try:
                result = self.collector.update_face(
                    features,
                    timestamp=timestamp
                )
                self._process_result(result)
            except Exception as exc:
                self.last_error = str(exc)

    def update_voice(self, features, timestamp=None):
        with self.lock:
            try:
                result = self.collector.update_voice(
                    features,
                    timestamp=timestamp
                )
                self._process_result(result)
            except Exception as exc:
                self.last_error = str(exc)

    def _process_result(self, result):
        if result is None:
            return

        self._load_predictor()

        prediction = self.predictor.predict(
            result["facial"],
            result["voice"]
        )

        prediction.update({
            "timestamp": time.time(),
            "window_seconds": 10,
            "synchronization_difference":
                result["synchronization_difference"],
            "overlap_ratio": result["overlap_ratio"],
            "status": "prediction_available",
            "interpretation_notice":
                "Experimental demonstration based on 12 training samples. "
                "Not independently tested and not a clinical assessment."
        })

        self.latest_prediction = prediction
        self.last_prediction_time = time.time()
        self.predictions_count += 1
        self.last_error = None

    def get_status(self):
        with self.lock:
            return {
                "model": "MultimodalStressCNN",
                "running": True,
                "prediction_ready":
                    self.latest_prediction is not None,
                "latest_prediction": self.latest_prediction,
                "predictions_count": self.predictions_count,
                "last_prediction_time": self.last_prediction_time,
                "dropped_blocks": self.collector.dropped_blocks,
                "last_error": self.last_error,
                "training_samples": (
                    self.predictor.training_samples
                    if self.predictor else 12
                ),
                "independent_test_performed": False,
                "required_window_seconds": 10
            }


live_prediction_service = LivePredictionService()
