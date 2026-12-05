import time
import numpy as np

from src.voice.audio_stream import AudioStream
from src.voice.feature_extractor import VoiceFeatureExtractor


def main():

    microphone = AudioStream(
        sample_rate=16000,
        block_size=1600
    )

    extractor = VoiceFeatureExtractor(
        sample_rate=16000
    )

    audio_buffer = []

    try:

        microphone.start()

        print("Speak normally for 10 seconds.")

        start_time = time.time()
        total_chunks = 0

        while time.time() - start_time < 10:

            chunk = microphone.read(timeout=2)

            if chunk is not None:

                audio_buffer.append(chunk)
                total_chunks += 1

        microphone.stop()

        if not audio_buffer:
            print("No audio received.")
            return

        audio = np.concatenate(audio_buffer)

        print("\nSTREAMING RESULTS")
        print("Chunks received:", total_chunks)
        print("Samples captured:", len(audio))
        print("Duration:", len(audio) / 16000, "seconds")

        features = extractor.extract(audio)

        if features is not None:

            print("\nEXTRACTED VOICE FEATURES")

            for name, value in features.items():

                if isinstance(value, list):
                    print(f"{name}: {np.round(value, 3)}")
                else:
                    print(f"{name}: {value:.4f}")

    except KeyboardInterrupt:
        print("\nTest interrupted.")

    finally:
        microphone.stop()


if __name__ == "__main__":
    main()