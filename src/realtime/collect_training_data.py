import cv2
import numpy as np
import time
import re

from pathlib import Path
from datetime import datetime, timezone

from src.facial.face_detector import FaceDetector
from src.facial.feature_extractor import FacialFeatureExtractor

from src.voice.audio_stream import AudioStream
from src.voice.feature_extractor import VoiceFeatureExtractor

from src.fusion.multimodal_sequence_collector import (
    MultimodalSequenceCollector
)


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "multimodal_samples"
)

SAMPLE_RATE = 16000
AUDIO_BLOCK_SIZE = 1600
AUDIO_SEGMENTS = 10

LABEL_NAMES = {
    0: "No Stress",
    1: "Low Stress",
    2: "High Stress"
}


# --------------------------------------------------
# SAVE TRAINING SAMPLE
# --------------------------------------------------

def save_sample(
    sample,
    label,
    participant_id,
    session_id,
    sample_number,
    output_dir
):
    """Save one synchronized and labelled feature sample."""

    filename = f"sample_{sample_number:04d}.npz"

    output_path = output_dir / filename

    temporary_path = (
        output_dir / f"sample_{sample_number:04d}.tmp"
    )

    with open(temporary_path, "wb") as file:

        np.savez_compressed(

            file,

            # Facial CNN input: (10, 30)
            facial=np.asarray(
                sample["facial"],
                dtype=np.float32
            ),

            # Voice CNN input: (7, 10)
            voice=np.asarray(
                sample["voice"],
                dtype=np.float32
            ),

            # Ground-truth label from participant
            label=np.asarray(
                label,
                dtype=np.int64
            ),

            label_name=np.asarray(
                LABEL_NAMES[label]
            ),

            participant_id=np.asarray(
                participant_id
            ),

            session_id=np.asarray(
                session_id
            ),

            # Synchronization quality
            synchronization_difference=np.asarray(
                sample["synchronization_difference"],
                dtype=np.float32
            ),

            overlap_ratio=np.asarray(
                sample["overlap_ratio"],
                dtype=np.float32
            ),

            facial_window=np.asarray(
                sample["facial_window"],
                dtype=np.float64
            ),

            voice_window=np.asarray(
                sample["voice_window"],
                dtype=np.float64
            ),

            collected_at_utc=np.asarray(
                datetime.now(timezone.utc).isoformat()
            )
        )

    temporary_path.replace(output_path)

    return output_path


# --------------------------------------------------
# DISPLAY TEXT
# --------------------------------------------------

def draw_text(
    frame,
    text,
    position,
    color=(255, 255, 255)
):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nMULTIMODAL TRAINING DATA COLLECTION")
    print("-----------------------------------")

    # ---------------------------------
    # Participant information
    # ---------------------------------

    participant_id = input(
        "Enter anonymous participant ID (example P001): "
    ).strip()

    participant_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        participant_id
    )

    if not participant_id:
        raise ValueError(
            "Participant ID cannot be empty."
        )

    consent = input(
        "Has the participant been informed and agreed "
        "to this data collection? (yes/no): "
    ).strip().lower()

    if consent not in ("yes", "y"):
        print("Collection cancelled. Consent is required.")
        return

    session_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        OUTPUT_ROOT / participant_id / session_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nOutput folder:", output_dir)

    # ---------------------------------
    # Label instructions
    # ---------------------------------

    print("\nSTRESS LABELS")
    print("-------------")
    print("0 = No Stress")
    print("1 = Low Stress")
    print("2 = High Stress")
    print("S = Skip sample")
    print("Q = Quit")

    print(
        "\nThe participant should report their perceived "
        "stress level during the preceding observation period."
    )

    print(
        "\nOnly numerical features will be saved. "
        "Raw webcam video and microphone audio will not be stored."
    )

    # ---------------------------------
    # Initialize camera
    # ---------------------------------

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError(
            "Unable to access webcam."
        )

    face_detector = FaceDetector()

    facial_extractor = FacialFeatureExtractor()

    # ---------------------------------
    # Initialize microphone
    # ---------------------------------

    microphone = AudioStream(
        sample_rate=SAMPLE_RATE,
        block_size=AUDIO_BLOCK_SIZE
    )

    voice_extractor = VoiceFeatureExtractor(
        sample_rate=SAMPLE_RATE
    )

    # ---------------------------------
    # Initialize synchronized collector
    # ---------------------------------

    sequence_collector = MultimodalSequenceCollector(

        duration_seconds=10.0,

        facial_samples=30,

        voice_segments=10,

        voice_segment_duration=1.0,

        max_center_difference=0.75,

        min_overlap_ratio=0.80
    )

    # ---------------------------------
    # Runtime variables
    # ---------------------------------

    audio_chunks = []

    pending_sample = None

    sample_count = 0

    class_counts = {
        0: 0,
        1: 0,
        2: 0
    }

    running = True

    try:

        microphone.start()

        print("\nCamera and microphone started.")
        print("Press Q to stop collection.")

        # =================================
        # MAIN COLLECTION LOOP
        # =================================

        while running:

            # ---------------------------------
            # 1. Read webcam frame
            # ---------------------------------

            success, frame = camera.read()

            if not success:

                print("Unable to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            processed_frame = (
                face_detector.process_frame(frame)
            )

            now = time.monotonic()

            # ---------------------------------
            # 2. Facial feature extraction
            # ---------------------------------

            if pending_sample is None:

                landmarks = face_detector.last_landmarks

                if landmarks is not None:

                    facial_features = facial_extractor.extract(
                        landmarks,
                        frame.shape
                    )

                    if facial_features is not None:

                        new_sample = (
                            sequence_collector.update_face(
                                facial_features,
                                timestamp=now
                            )
                        )

                        if new_sample is not None:

                            pending_sample = new_sample

                            # Discard audio buffered beyond
                            # the completed observation window.
                            audio_chunks.clear()

                            print(
                                "\nFacial and voice sequences ready. "
                                "Please assign a label."
                            )

            # ---------------------------------
            # 3. Read timestamped microphone data
            # ---------------------------------

            while True:

                item = microphone.read_with_timestamp(
                    timeout=0.001
                )

                if item is None:
                    break

                audio_chunk, capture_timestamp = item

                # Discard microphone data while waiting
                # for the participant to select a label.
                if pending_sample is None:

                    audio_chunks.append(
                        (audio_chunk, capture_timestamp)
                    )

            # ---------------------------------
            # 4. Process one-second audio segments
            # ---------------------------------

            while (
                len(audio_chunks) >= AUDIO_SEGMENTS
                and pending_sample is None
            ):

                segment_chunks = audio_chunks[
                    :AUDIO_SEGMENTS
                ]

                del audio_chunks[:AUDIO_SEGMENTS]

                # Combine audio samples.
                audio = np.concatenate([
                    chunk
                    for chunk, timestamp in segment_chunks
                ])

                # Capture-time timestamps.
                chunk_timestamps = np.asarray([
                    timestamp
                    for chunk, timestamp in segment_chunks
                ], dtype=np.float64)

                # ---------------------------------
                # Verify audio continuity
                # ---------------------------------

                expected_interval = (
                    AUDIO_BLOCK_SIZE / SAMPLE_RATE
                )

                timestamp_gaps = np.diff(
                    chunk_timestamps
                )

                if (
                    np.any(timestamp_gaps <= 0)
                    or np.any(
                        timestamp_gaps >
                        expected_interval * 1.5
                    )
                ):

                    print(
                        "Audio segment discarded: "
                        "missing or discontinuous chunks."
                    )

                    continue

                # ---------------------------------
                # Actual audio observation centre
                # ---------------------------------

                segment_center_timestamp = (
                    chunk_timestamps[0]
                    + len(audio) / (2.0 * SAMPLE_RATE)
                )

                # ---------------------------------
                # Extract voice features
                # ---------------------------------

                voice_features = voice_extractor.extract(
                    audio
                )

                if voice_features is not None:

                    new_sample = (
                        sequence_collector.update_voice(
                            voice_features,
                            timestamp=segment_center_timestamp
                        )
                    )

                    if new_sample is not None:

                        pending_sample = new_sample

                        # Discard remaining buffered audio
                        # after completing the observation.
                        audio_chunks.clear()

                        print(
                            "\nFacial and voice sequences ready. "
                            "Please assign a label."
                        )

            # ---------------------------------
            # 5. Display collection information
            # ---------------------------------

            draw_text(
                processed_frame,
                "MULTIMODAL TRAINING DATA COLLECTION",
                (20, 35),
                (0, 255, 255)
            )

            draw_text(
                processed_frame,
                f"Participant: {participant_id}",
                (20, 70)
            )

            draw_text(
                processed_frame,
                f"Saved samples: {sample_count}",
                (20, 105)
            )

            y = 150

            if pending_sample is not None:

                draw_text(
                    processed_frame,
                    "SAMPLE READY - SELECT SELF-REPORTED LABEL",
                    (20, y),
                    (0, 255, 255)
                )

                y += 40

                draw_text(
                    processed_frame,
                    "0 = No Stress",
                    (20, y)
                )

                y += 32

                draw_text(
                    processed_frame,
                    "1 = Low Stress",
                    (20, y)
                )

                y += 32

                draw_text(
                    processed_frame,
                    "2 = High Stress",
                    (20, y)
                )

                y += 32

                draw_text(
                    processed_frame,
                    "S = Skip",
                    (20, y)
                )

            else:

                draw_text(
                    processed_frame,
                    "Collecting synchronized facial and voice data...",
                    (20, y),
                    (0, 255, 255)
                )

            # ---------------------------------
            # 6. Display webcam
            # ---------------------------------

            cv2.imshow(
                "Multimodal Training Data Collection",
                processed_frame
            )

            # ---------------------------------
            # 7. Keyboard controls
            # ---------------------------------

            key = cv2.waitKey(1) & 0xFF

            # Quit
            if key == ord("q"):

                running = False

                break

            # ---------------------------------
            # Save labelled sample
            # ---------------------------------

            if pending_sample is not None:

                if key in (
                    ord("0"),
                    ord("1"),
                    ord("2")
                ):

                    label = int(chr(key))

                    sample_count += 1

                    saved_path = save_sample(
                        pending_sample,
                        label,
                        participant_id,
                        session_id,
                        sample_count,
                        output_dir
                    )

                    class_counts[label] += 1

                    print("\nSAMPLE SAVED")
                    print("-------------")
                    print("Label:", LABEL_NAMES[label])
                    print("File:", saved_path)

                    print(
                        "Synchronization difference:",
                        round(
                            pending_sample[
                                "synchronization_difference"
                            ],
                            4
                        )
                    )

                    print(
                        "Observation overlap:",
                        round(
                            pending_sample["overlap_ratio"] * 100,
                            2
                        ),
                        "%"
                    )

                    pending_sample = None

                    # Discard any remaining buffered audio.
                    audio_chunks.clear()

                    # Reset facial movement tracking.
                    facial_extractor.previous_nose_position = None

                # ---------------------------------
                # Skip sample
                # ---------------------------------

                elif key == ord("s"):

                    print("\nSample skipped.")

                    pending_sample = None

                    facial_extractor.previous_nose_position = None

                    sequence_collector.reset()

                    audio_chunks.clear()

    except KeyboardInterrupt:

        print("\nCollection interrupted.")

    finally:

        microphone.stop()

        camera.release()

        face_detector.close()

        cv2.destroyAllWindows()

        # ---------------------------------
        # Session summary
        # ---------------------------------

        print("\nCOLLECTION SESSION COMPLETED")
        print("----------------------------")

        print("Participant:", participant_id)

        print("Saved samples:", sample_count)

        print("\nCLASS DISTRIBUTION")

        for label, count in class_counts.items():

            print(
                f"{LABEL_NAMES[label]}: {count}"
            )

        print("\nOutput folder:", output_dir)


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    main()