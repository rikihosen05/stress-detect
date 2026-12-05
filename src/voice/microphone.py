import sounddevice as sd
import numpy as np


class Microphone:

    def __init__(self, sample_rate=16000, duration=3):

        self.sample_rate = sample_rate
        self.duration = duration

    def record(self):

        print("\nRecording... Speak now!")

        audio = sd.rec(
            int(self.duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        audio = audio.flatten()

        print("Recording completed.")

        return audio


def main():

    microphone = Microphone()

    print("Microphone test started.")
    print("Speak something after recording begins.")

    audio = microphone.record()

    print("\nRecording information:")
    print("Samples:", len(audio))
    print("Duration:", len(audio) / microphone.sample_rate, "seconds")
    print("Maximum amplitude:", np.max(np.abs(audio)))

    if np.max(np.abs(audio)) < 0.001:
        print("Warning: Very low microphone input.")
    else:
        print("Microphone is capturing audio successfully.")


if __name__ == "__main__":
    main()