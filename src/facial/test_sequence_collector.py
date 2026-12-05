
import cv2

from src.facial.face_detector import FaceDetector
from src.facial.feature_extractor import FacialFeatureExtractor
from src.facial.sequence_collector import FacialSequenceCollector


def main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam")

    detector = FaceDetector()
    extractor = FacialFeatureExtractor()
    collector = FacialSequenceCollector(sequence_length=30)

    print("Facial CNN input collection started.")
    print("Keep your face visible.")
    print("Press Q to exit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            processed_frame = detector.process_frame(frame)

            landmarks = detector.last_landmarks

            if landmarks is not None:
                features = extractor.extract(
                    landmarks,
                    frame.shape
                )

                sequence = collector.update(features)

                if sequence is not None:
                    cv2.putText(
                        processed_frame,
                        "CNN INPUT READY: (10, 30)",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        processed_frame,
                        f"Shape: {sequence.shape}",
                        (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                else:
                    cv2.putText(
                        processed_frame,
                        f"Collecting frames: {len(collector.history)}/30",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )
            else:
                cv2.putText(
                    processed_frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "Facial CNN Sequence Collection",
                processed_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

        print("Sequence collection stopped.")


if __name__ == "__main__":
    main()
