import cv2
import numpy as np
import time

from src.facial.face_detector import FaceDetector
from src.facial.feature_extractor import FacialFeatureExtractor
from src.facial.temporal_analyzer import TemporalFacialAnalyzer

from src.voice.audio_stream import AudioStream
from src.voice.feature_extractor import VoiceFeatureExtractor
from src.voice.temporal_analyzer import TemporalVoiceAnalyzer

from src.fusion.synchronizer import MultimodalSynchronizer


def main():

    # Webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam")

    # Facial pipeline
    face_detector = FaceDetector()
    facial_extractor = FacialFeatureExtractor()
    facial_analyzer = TemporalFacialAnalyzer(window_size=30)

    # Voice pipeline
    microphone = AudioStream(
        sample_rate=16000,
        block_size=1600
    )

    voice_extractor = VoiceFeatureExtractor(sample_rate=16000)
    voice_analyzer = TemporalVoiceAnalyzer(window_size=10)

    # Multimodal synchronizer
    synchronizer = MultimodalSynchronizer(
        tolerance_seconds=1.0
    )

    audio_chunks = []
    last_voice_statistics = None
    last_voice_features = None
    last_fusion_record = None

    print("MULTIMODAL LIVE MONITOR STARTED")
    print("Camera and microphone are active.")
    print("Facial and voice measurements will be synchronised.")
    print("Press Q to exit.")

    try:

        microphone.start()

        while True:

            # ---------------------------------
            # 1. Read webcam frame
            # ---------------------------------

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            processed_frame = face_detector.process_frame(frame)

            landmarks = face_detector.last_landmarks

            # ---------------------------------
            # 2. Facial feature analysis
            # ---------------------------------

            facial_statistics = None

            if landmarks is not None:

                facial_features = facial_extractor.extract(
                    landmarks,
                    frame.shape
                )

                if facial_features is not None:

                    facial_statistics = facial_analyzer.update(
                        facial_features
                    )

                    # Add latest facial measurements
                    synchronizer.add_face(
                        facial_statistics,
                        timestamp=time.monotonic()
                    )

            # ---------------------------------
            # 3. Collect continuous audio
            # ---------------------------------

            while True:

                chunk = microphone.read(timeout=0.001)

                if chunk is None:
                    break

                audio_chunks.append(chunk)

            # ---------------------------------
            # 4. Process 1-second audio segments
            # ---------------------------------

            while len(audio_chunks) >= 10:

                segment_chunks = audio_chunks[:10]
                del audio_chunks[:10]

                audio = np.concatenate(segment_chunks)

                voice_features = voice_extractor.extract(audio)

                if voice_features is not None:

                    last_voice_features = voice_features

                    last_voice_statistics = voice_analyzer.update(
                        voice_features
                    )

                    # Add latest voice measurements
                    synchronizer.add_voice(
                        voice_features,
                        timestamp=time.monotonic()
                    )

            # ---------------------------------
            # 5. Synchronise both modalities
            # ---------------------------------

            fusion_record = synchronizer.get_synchronized()

            if fusion_record is not None:

                last_fusion_record = fusion_record

            # ---------------------------------
            # 6. Display facial measurements
            # ---------------------------------

            y = 35

            cv2.putText(
                processed_frame,
                "FACIAL ANALYSIS",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            y += 35

            if facial_statistics is not None:

                facial_items = [
                    f"EAR: {facial_statistics['mean_ear_mean']:.3f}",
                    f"EAR Variation: {facial_statistics['mean_ear_std']:.3f}",
                    f"MAR: {facial_statistics['mouth_aspect_ratio_mean']:.3f}",
                    f"Head Movement: {facial_statistics['head_movement_mean']:.4f}"
                ]

                for item in facial_items:

                    cv2.putText(
                        processed_frame,
                        item,
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2
                    )

                    y += 27

            else:

                cv2.putText(
                    processed_frame,
                    "Collecting facial data...",
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

                y += 30

            # ---------------------------------
            # 7. Display voice measurements
            # ---------------------------------

            y += 10

            cv2.putText(
                processed_frame,
                "VOICE ANALYSIS",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 200, 0),
                2
            )

            y += 35

            if last_voice_features is not None:

                voice_items = [
                    (
                        f"Current Pitch: {last_voice_features['pitch_mean']:.2f}"
                        if last_voice_features['pitch_mean'] > 0
                        else "Current Pitch: No clear voice"
                    ),
                    f"RMS: {last_voice_features['rms_mean']:.5f}",
                    f"ZCR: {last_voice_features['zcr_mean']:.4f}",
                    f"Speech Ratio: {last_voice_features['voiced_ratio']:.2f}"
                ]

                for item in voice_items:

                    cv2.putText(
                        processed_frame,
                        item,
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 200, 0),
                        2
                    )

                    y += 27

                if last_voice_statistics is not None:

                    cv2.putText(
                        processed_frame,
                        f"Pitch Variation: {last_voice_statistics['pitch_mean_variation']:.2f}",
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 200, 0),
                        2
                    )

            else:

                cv2.putText(
                    processed_frame,
                    "Waiting for voice input...",
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 200, 0),
                    2
                )

            # ---------------------------------
            # 8. Display multimodal status
            # ---------------------------------

            y = processed_frame.shape[0] - 65

            if last_fusion_record is not None:

                status = "MULTIMODAL DATA: SYNCHRONISED"

                cv2.putText(
                    processed_frame,
                    status,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2
                )

                y += 27

                cv2.putText(
                    processed_frame,
                    f"Time Difference: {last_fusion_record['time_difference']:.3f}s",
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1
                )

            else:

                cv2.putText(
                    processed_frame,
                    "MULTIMODAL DATA: WAITING",
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2
                )

            # ---------------------------------
            # 9. Show combined monitor
            # ---------------------------------

            cv2.imshow(
                "Multimodal Stress Monitoring - Prototype",
                processed_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:

        print("Monitoring interrupted.")

    finally:

        microphone.stop()
        camera.release()
        face_detector.close()
        cv2.destroyAllWindows()

        print("Multimodal monitoring stopped.")


if __name__ == "__main__":
    main()