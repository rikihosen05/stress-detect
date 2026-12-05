import numpy as np
import librosa

from src.voice.vad import VoiceActivityDetector


class VoiceFeatureExtractor:

    def __init__(self, sample_rate=16000):

        self.sample_rate = sample_rate

        self.vad = VoiceActivityDetector(
            sample_rate=sample_rate,
            aggressiveness=2
        )

    def extract(self, audio):

        if audio is None or len(audio) == 0:
            return None

        audio = np.asarray(audio, dtype=np.float32)

        if not np.all(np.isfinite(audio)):
            return None

        if np.max(np.abs(audio)) < 1e-6:
            return None

        # Detect speech using WebRTC VAD.
        speech_audio, voiced_ratio = self.vad.detect(audio)

        # Calculate RMS and ZCR from original audio.
        rms = librosa.feature.rms(y=audio)[0]

        zcr = librosa.feature.zero_crossing_rate(y=audio)[0]

        # Estimate pitch only from speech frames.
        if len(speech_audio) >= 4096:

            f0 = librosa.yin(
                speech_audio,
                fmin=65,
                fmax=400,
                sr=self.sample_rate
            )

            valid_f0 = f0[
                np.isfinite(f0) &
                (f0 >= 65) &
                (f0 <= 400)
            ]

        else:
            valid_f0 = np.array([])

        if len(valid_f0) > 0:

            pitch_mean = float(np.mean(valid_f0))
            pitch_std = float(np.std(valid_f0))

        else:

            pitch_mean = 0.0
            pitch_std = 0.0

        # MFCC from speech when enough speech is available.
        mfcc_audio = (
            speech_audio
            if len(speech_audio) >= 4096
            else audio
        )

        mfcc = librosa.feature.mfcc(
            y=mfcc_audio,
            sr=self.sample_rate,
            n_mfcc=13
        )

        return {
            "pitch_mean": pitch_mean,
            "pitch_std": pitch_std,

            "rms_mean": float(np.mean(rms)),
            "rms_std": float(np.std(rms)),

            "zcr_mean": float(np.mean(zcr)),
            "zcr_std": float(np.std(zcr)),

            "voiced_ratio": float(voiced_ratio),

            "mfcc_mean": np.mean(mfcc, axis=1).tolist(),
            "mfcc_std": np.std(mfcc, axis=1).tolist(),

            "audio_duration": float(
                len(audio) / self.sample_rate
            ),

            "speech_duration": float(
                len(speech_audio) / self.sample_rate
            )
        }