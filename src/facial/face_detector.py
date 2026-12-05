
import cv2
import mediapipe as mp
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class FaceDetector:

    def __init__(self):
        self.last_landmarks = None
        project_root = Path(__file__).resolve().parents[2]

        model_path = (
            project_root
            / "models"
            / "facial"
            / "face_landmarker.task"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Face model not found: {model_path}"
            )

        base_options = python.BaseOptions(
            model_asset_path=str(model_path)
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = vision.FaceLandmarker.create_from_options(
            options
        )
        
        self.last_timestamp_ms = -1
        print("Face detector initialized successfully!")

    def process_frame(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        current_timestamp_ms = time.monotonic_ns() // 1_000_000

        timestamp_ms = max(
            current_timestamp_ms,
            self.last_timestamp_ms + 1
        )

        self.last_timestamp_ms = timestamp_ms

        results = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )
        
        self.last_landmarks = (
            results.face_landmarks[0]
            if results.face_landmarks
            else None
        )
        if results.face_landmarks:

            for face_landmarks in results.face_landmarks:

                height, width, _ = frame.shape

                x_coordinates = [
                    int(point.x * width)
                    for point in face_landmarks
                ]

                y_coordinates = [
                    int(point.y * height)
                    for point in face_landmarks
                ]

                x_min = max(0, min(x_coordinates))
                y_min = max(0, min(y_coordinates))
                x_max = min(width - 1, max(x_coordinates))
                y_max = min(height - 1, max(y_coordinates))

                # Draw face bounding box
                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (0, 255, 0),
                    2
                )

                # Draw facial landmarks
                for x, y in zip(
                    x_coordinates,
                    y_coordinates
                ):

                    cv2.circle(
                        frame,
                        (x, y),
                        1,
                        (0, 255, 255),
                        -1
                    )

                cv2.putText(
                    frame,
                    "Face Detected",
                    (x_min, max(25, y_min - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Landmarks: {len(face_landmarks)}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

        else:

            cv2.putText(
                frame,
                "No Face Detected",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        return frame

    def close(self):
        self.detector.close()


def main():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam")

    detector = FaceDetector()

    print("Webcam started.")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            # Mirror webcam image
            frame = cv2.flip(frame, 1)

            processed_frame = detector.process_frame(frame)

            cv2.imshow(
                "Live Facial Detection - Stress Detection System",
                processed_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        detector.close()
        cv2.destroyAllWindows()

        print("Webcam stopped.")


if __name__ == "__main__":
    main()
