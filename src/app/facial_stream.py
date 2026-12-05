
import cv2
import threading
import time

from src.facial.face_detector import FaceDetector
from src.facial.feature_extractor import FacialFeatureExtractor
from src.facial.temporal_analyzer import TemporalFacialAnalyzer
from src.app.live_prediction_service import live_prediction_service


class FacialStream:

    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.thread = None
        self.latest_frame = None

        self.running = False
        self.face_detected = False
        self.error = None

        self.latest_features = None
        self.temporal_features = None

    def start(self):

        if self.thread and self.thread.is_alive():
            return True

        self.stop_event.clear()
        self.error = None

        self.thread = threading.Thread(
            target=self._camera_loop,
            daemon=True
        )

        self.thread.start()
        return True

    def stop(self):

        self.stop_event.set()

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)

        with self.lock:
            self.running = False

        return True

    def _camera_loop(self):

        camera = None
        detector = None

        try:
            camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

            if not camera.isOpened():
                raise RuntimeError(
                    "Could not access webcam. Check camera permissions."
                )

            detector = FaceDetector()
            extractor = FacialFeatureExtractor()

            analyzer = TemporalFacialAnalyzer(window_size=30)

            with self.lock:
                self.running = True
                self.error = None

            while not self.stop_event.is_set():

                success, frame = camera.read()

                if not success:
                    time.sleep(0.05)
                    continue

                frame = cv2.flip(frame, 1)

                annotated_frame = detector.process_frame(frame)

                landmarks = detector.last_landmarks

                features = None
                temporal = None

                if landmarks:
                    features = extractor.extract(
                        landmarks,
                        frame.shape
                    )

                    if features:
                        temporal = analyzer.update(features)

                        live_prediction_service.update_face(
                            features,
                            timestamp=time.monotonic()
                        )

                with self.lock:

                    self.face_detected = bool(
                        landmarks and features
                    )

                    if features:
                        self.latest_features = features

                    if temporal:
                        self.temporal_features = temporal

                # Encode webcam frame for browser streaming.
                success, buffer = cv2.imencode(
                    ".jpg",
                    annotated_frame
                )

                if success:
                    with self.lock:
                        self.latest_frame = buffer.tobytes()

        except Exception as exc:

            with self.lock:
                self.error = str(exc)

        finally:

            if camera is not None:
                camera.release()

            if detector is not None:
                detector.close()

            with self.lock:
                self.running = False
                self.face_detected = False

    def get_status(self):

        with self.lock:
            return {
                "running": self.running,
                "face_detected": self.face_detected,
                "error": self.error,
                "features": self.latest_features,
                "temporal_features": self.temporal_features
            }

    def get_frame(self):

        with self.lock:
            return self.latest_frame


facial_stream = FacialStream()
