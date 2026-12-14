"""Misty's microphone, read from the audio in her video stream.

While Misty streams video, her own wake word and recording features get no audio,
so the demo listens to the stream instead. Stands in for sounddevice.InputStream.
"""
import threading
import time

import av
import numpy as np

SAMPLE_RATE = 16000        # what speech_listener records at
MAX_BUFFER_SEC = 2         # older audio is dropped
NO_AUDIO_TIMEOUT_SEC = 5


class StreamMic:
    def __init__(self, url):
        self.url = url
        self.buffer = np.zeros(0, dtype=np.float32)
        self.ready = threading.Condition()
        threading.Thread(target=self.receive, daemon=True).start()

    def receive(self):
        """Keep reading the stream, reconnecting if it drops."""
        while True:
            try:
                with av.open(self.url, options={"rtsp_transport": "tcp"}, timeout=10) as stream:
                    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
                    for frame in stream.decode(audio=0):
                        for out in resampler.resample(frame):
                            self.add(out.to_ndarray().reshape(-1))
            except Exception as error:
                print(f"Misty's audio stream failed, retrying: {error}")
            time.sleep(1)

    def add(self, samples):
        with self.ready:
            self.buffer = np.concatenate([self.buffer, samples])[-SAMPLE_RATE * MAX_BUFFER_SEC:]
            self.ready.notify_all()

    def __enter__(self):
        with self.ready:
            self.buffer = self.buffer[:0]  # don't hear what was said before now, such as Misty herself
        return self

    def __exit__(self, *exc):
        return False

    def read(self, count):
        with self.ready:
            if not self.ready.wait_for(lambda: len(self.buffer) >= count, NO_AUDIO_TIMEOUT_SEC):
                raise RuntimeError("No audio from Misty's stream")
            block, self.buffer = self.buffer[:count], self.buffer[count:]
        return block.reshape(-1, 1), False
