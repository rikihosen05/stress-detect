import cv2

from src.facial.face_detector import FaceDetector
from src.facial.feature_extractor import FacialFeatureExtractor
from src.facial.temporal_analyzer import TemporalFacialAnalyzer


def main():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam")

    detector = FaceDetector()
    extractor = FacialFeatureExtractor()

    analyzer = TemporalFacialAnalyzer(window_size=30)

    print("Temporal facial analysis started.")
    print("Keep your face visible for a few seconds.")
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

                statistics = analyzer.update(features)

                if statistics is not None:

                    display_items = [
                        f"EAR Average: {statistics['mean_ear_mean']:.3f}",
                        f"EAR Variation: {statistics['mean_ear_std']:.3f}",
                        f"MAR Average: {statistics['mouth_aspect_ratio_mean']:.3f}",
                        f"MAR Variation: {statistics['mouth_aspect_ratio_std']:.3f}",
                        f"Head Movement: {statistics['head_movement_mean']:.4f}"
                    ]

                    for i, item in enumerate(display_items):

                        cv2.putText(
                            processed_frame,
                            item,
                            (20, 70 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 255),
                            2
                        )

                else:

                    cv2.putText(
                        processed_frame,
                        "Collecting facial measurements...",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

            cv2.imshow(
                "Temporal Facial Analysis",
                processed_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        detector.close()
        cv2.destroyAllWindows()

        print("Temporal analysis stopped.")


if __name__ == "__main__":
    main()