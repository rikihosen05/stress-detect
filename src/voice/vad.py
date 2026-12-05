import numpy as np
import webrtcvad


class VoiceActivityDetector:

    def __init__(self, sample_rate=16000, aggressiveness=2):

        self.sample_rate = sample_rate
        self.frame_duration_ms = 30
        self.frame_size = int(
            sample_rate * self.frame_duration_ms / 1000
        )

        self.vad = webrtcvad.Vad(aggressiveness)

    def detect(self, audio):

        audio = np.asarray(audio, dtype=np.float32)

        # Convert float audio to 16-bit PCM.
        audio = np.clip(audio, -1.0, 1.0)

        pcm_audio = (audio * 32767).astype(np.int16)

        voiced_frames = []
        total_frames = 0

        for start in range(0, len(pcm_audio) - self.frame_size + 1,
                           self.frame_size):

            frame = pcm_audio[start:start + self.frame_size]

            try:
                is_speech = self.vad.is_speech(
                    frame.tobytes(),
                    self.sample_rate
                )
            except Exception:
                is_speech = False

            total_frames += 1

            if is_speech:
                voiced_frames.append(frame)

        if voiced_frames:
            speech_audio = np.concatenate(voiced_frames).astype(
                np.float32
            ) / 32768.0
        else:
            speech_audio = np.array([], dtype=np.float32)

        voiced_ratio = (
            len(voiced_frames) / total_frames
            if total_frames > 0
            else 0.0
        )

        return speech_audio, voiced_ratio