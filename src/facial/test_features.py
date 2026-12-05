import cv2

from src.facial.face_detector import FaceDetector
from src.facial.feature_extractor import FacialFeatureExtractor


def main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam")

    detector = FaceDetector()
    extractor = FacialFeatureExtractor()

    print("Live facial feature extraction started.")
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
                features = extractor.extract(landmarks, frame.shape)

                if features is not None:
                    display_items = [
                        f"Mean EAR: {features['mean_ear']:.3f}",
                        f"Mouth MAR: {features['mouth_aspect_ratio']:.3f}",
                        f"Left Brow: {features['left_brow_eye_distance']:.3f}",
                        f"Right Brow: {features['right_brow_eye_distance']:.3f}",
                        f"Symmetry: {features['facial_symmetry_error']:.3f}",
                        f"Head Movement: {features['head_movement']:.4f}"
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

            cv2.imshow("Live Facial Feature Extraction", processed_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()
        print("Feature extraction stopped.")


if __name__ == "__main__":
    main()