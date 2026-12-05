from src.voice.microphone import Microphone
from src.voice.feature_extractor import VoiceFeatureExtractor


def main():

    microphone = Microphone(
        sample_rate=16000,
        duration=3
    )

    extractor = VoiceFeatureExtractor(
        sample_rate=16000
    )

    print("Live voice feature extraction test")

    while True:

        input("\nPress ENTER to record, or Ctrl+C to stop.")

        audio = microphone.record()

        features = extractor.extract(audio)

        if features is None:
            print("Unable to extract features. Try recording again.")
            continue

        print("\nVOICE FEATURES")

        for name, value in features.items():

            if isinstance(value, list):
                print(f"{name}: {np.round(value, 3)}")
            else:
                print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    import numpy as np
    main()