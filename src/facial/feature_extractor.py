
import numpy as np


class FacialFeatureExtractor:
    """
    Extracts numerical facial measurements from
    MediaPipe Face Landmarker output.
    """

    # MediaPipe Face Mesh landmark indices
    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]

    LEFT_BROW = [336, 296, 334, 293, 300]
    RIGHT_BROW = [107, 66, 105, 63, 70]

    LEFT_UPPER_EYE = [386, 385, 384]
    RIGHT_UPPER_EYE = [159, 158, 157]

    SYMMETRY_PAIRS = [
        (33, 263),
        (133, 362),
        (61, 291),
        (78, 308),
        (105, 334),
        (159, 386),
        (145, 374)
    ]

    def __init__(self):
        self.previous_nose_position = None

    @staticmethod
    def _point(landmarks, index, width, height):
        point = landmarks[index]

        return np.array([
            point.x * width,
            point.y * height
        ], dtype=np.float64)

    @staticmethod
    def _distance(point1, point2):
        return float(np.linalg.norm(point1 - point2))

    def _eye_aspect_ratio(self, landmarks, indices, width, height):

        p1, p2, p3, p4, p5, p6 = [
            self._point(landmarks, i, width, height)
            for i in indices
        ]

        horizontal = self._distance(p1, p4)

        if horizontal < 1e-6:
            return 0.0

        vertical1 = self._distance(p2, p6)
        vertical2 = self._distance(p3, p5)

        return (vertical1 + vertical2) / (2.0 * horizontal)

    def _mouth_aspect_ratio(self, landmarks, width, height):

        upper_lip = self._point(landmarks, 13, width, height)
        lower_lip = self._point(landmarks, 14, width, height)

        left_corner = self._point(landmarks, 78, width, height)
        right_corner = self._point(landmarks, 308, width, height)

        mouth_width = self._distance(left_corner, right_corner)

        if mouth_width < 1e-6:
            return 0.0

        mouth_height = self._distance(upper_lip, lower_lip)

        return mouth_height / mouth_width

    def _eyebrow_eye_distance(
        self,
        landmarks,
        brow_indices,
        eye_indices,
        width,
        height,
        face_height
    ):

        brow_points = np.array([
            self._point(landmarks, i, width, height)
            for i in brow_indices
        ])

        eye_points = np.array([
            self._point(landmarks, i, width, height)
            for i in eye_indices
        ])

        brow_center = np.mean(brow_points, axis=0)
        eye_center = np.mean(eye_points, axis=0)

        distance = self._distance(brow_center, eye_center)

        return distance / max(face_height, 1e-6)

    def _facial_symmetry(self, landmarks, width, height, face_height):

        differences = []

        for left_index, right_index in self.SYMMETRY_PAIRS:

            left = self._point(
                landmarks, left_index, width, height
            )

            right = self._point(
                landmarks, right_index, width, height
            )

            # Compare vertical positions of corresponding points.
            difference = abs(left[1] - right[1])

            differences.append(difference / max(face_height, 1e-6))

        return float(np.mean(differences))

    def extract(self, landmarks, image_shape):

        if landmarks is None or len(landmarks) < 478:
            return None

        height, width = image_shape[:2]

        if width <= 0 or height <= 0:
            return None

        all_points = np.array([
            [point.x * width, point.y * height]
            for point in landmarks
        ])

        face_width = float(
            np.max(all_points[:, 0]) - np.min(all_points[:, 0])
        )

        face_height = float(
            np.max(all_points[:, 1]) - np.min(all_points[:, 1])
        )

        if face_width < 1 or face_height < 1:
            return None

        # Eye measurements
        left_ear = self._eye_aspect_ratio(
            landmarks, self.LEFT_EYE, width, height
        )

        right_ear = self._eye_aspect_ratio(
            landmarks, self.RIGHT_EYE, width, height
        )

        mean_ear = (left_ear + right_ear) / 2.0

        # Mouth measurement
        mar = self._mouth_aspect_ratio(
            landmarks, width, height
        )

        # Eyebrow measurements
        left_brow_distance = self._eyebrow_eye_distance(
            landmarks,
            self.LEFT_BROW,
            self.LEFT_UPPER_EYE,
            width,
            height,
            face_height
        )

        right_brow_distance = self._eyebrow_eye_distance(
            landmarks,
            self.RIGHT_BROW,
            self.RIGHT_UPPER_EYE,
            width,
            height,
            face_height
        )

        # Facial symmetry measurement
        symmetry_error = self._facial_symmetry(
            landmarks,
            width,
            height,
            face_height
        )

        # Nose position relative to detected face
        nose = self._point(landmarks, 1, width, height)

        x_min = np.min(all_points[:, 0])
        y_min = np.min(all_points[:, 1])

        nose_x = (nose[0] - x_min) / face_width
        nose_y = (nose[1] - y_min) / face_height

        current_nose_position = np.array([
            nose_x, nose_y
        ])

        # Relative movement between consecutive frames
        if self.previous_nose_position is None:
            head_movement = 0.0
        else:
            head_movement = float(
                np.linalg.norm(
                    current_nose_position -
                    self.previous_nose_position
                )
            )

        self.previous_nose_position = current_nose_position

        return {
            "left_ear": left_ear,
            "right_ear": right_ear,
            "mean_ear": mean_ear,
            "mouth_aspect_ratio": mar,
            "left_brow_eye_distance": left_brow_distance,
            "right_brow_eye_distance": right_brow_distance,
            "facial_symmetry_error": symmetry_error,
            "nose_position_x": float(nose_x),
            "nose_position_y": float(nose_y),
            "head_movement": head_movement
        }
