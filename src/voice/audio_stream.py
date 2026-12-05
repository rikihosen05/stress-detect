import sounddevice as sd
import numpy as np
import queue
import time


class AudioStream:

    def __init__(self, sample_rate=16000, block_size=1600):

        self.sample_rate = sample_rate
        self.block_size = block_size

        self.audio_queue = queue.Queue(maxsize=50)
        self.stream = None

    def _audio_callback(self, indata, frames, time_info, status):

        audio_chunk = indata[:, 0].copy()

        # Estimate when the first sample in this chunk
        # entered the audio input buffer.
        callback_time = time.monotonic()

        try:
            current_time = float(time_info.currentTime)
            input_time = float(time_info.inputBufferAdcTime)

            sample_age = current_time - input_time

            if (
                np.isfinite(sample_age)
                and 0.0 <= sample_age <= 1.0
            ):
                capture_timestamp = callback_time - sample_age
            else:
                capture_timestamp = (
                    callback_time - frames / self.sample_rate
                )

        except (AttributeError, TypeError, ValueError):
            capture_timestamp = (
                callback_time - frames / self.sample_rate
            )

        item = (audio_chunk, capture_timestamp)

        try:
            self.audio_queue.put_nowait(item)

        except queue.Full:

            # Remove the oldest chunk if the queue is full.
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.audio_queue.put_nowait(item)
            except queue.Full:
                pass

    def start(self):

        if self.stream is not None:
            return

        self.audio_queue = queue.Queue(maxsize=50)

        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.block_size,
            callback=self._audio_callback
        )

        self.stream.start()

        print("Continuous microphone streaming started.")

    def read(self, timeout=2.0):
        """
        Backward-compatible method.
        Returns only the audio array.
        """

        try:
            audio_chunk, _ = self.audio_queue.get(
                timeout=timeout
            )

            return audio_chunk

        except queue.Empty:
            return None

    def read_with_timestamp(self, timeout=2.0):
        """
        Returns:
            (audio_chunk, capture_timestamp)
        """

        try:
            return self.audio_queue.get(timeout=timeout)

        except queue.Empty:
            return None

    def stop(self):

        if self.stream is not None:

            self.stream.stop()
            self.stream.close()
            self.stream = None

        print("Microphone streaming stopped.")