from src.voice.microphone import Microphone
from src.voice.feature_extractor import VoiceFeatureExtractor
from src.voice.temporal_analyzer import TemporalVoiceAnalyzer


def main():

    microphone = Microphone(
        sample_rate=16000,
        duration=3
    )

    extractor = VoiceFeatureExtractor(
        sample_rate=16000
    )

    analyzer = TemporalVoiceAnalyzer(window_size=10)

    print("Temporal voice analysis started.")
    print("We need 10 recordings to fill the analysis window.")

    try:

        while True:

            input("\nPress ENTER to record (Ctrl+C to stop).")

            audio = microphone.record()

            features = extractor.extract(audio)

            statistics = analyzer.update(features)

            if statistics is None:
                collected = len(analyzer.history["pitch_mean"])
                print(f"Collecting recordings: {collected}/10")
                continue

            print("\nTEMPORAL VOICE ANALYSIS")

            print(f"Average Pitch: {statistics['pitch_mean_average']:.2f}")
            print(f"Pitch Variation: {statistics['pitch_mean_variation']:.2f}")
            print(f"Average RMS: {statistics['rms_mean_average']:.5f}")
            print(f"RMS Variation: {statistics['rms_mean_variation']:.5f}")
            print(f"Average ZCR: {statistics['zcr_mean_average']:.4f}")
            print(f"ZCR Variation: {statistics['zcr_mean_variation']:.4f}")

    except KeyboardInterrupt:
        print("\nTemporal voice analysis stopped.")

    finally:
        analyzer.reset()


if __name__ == "__main__":
    main()