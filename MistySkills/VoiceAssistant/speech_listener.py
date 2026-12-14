import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
from faster_whisper import WhisperModel
import tempfile
import time
from pathlib import Path
from collections import deque

# Audio recording and speech recognition settings
SAMPLE_RATE = 16000
BLOCK_DURATION = 0.1
SILENCE_DURATION = 1.5
VOLUME_THRESHOLD = 0.008
MAX_RECORD_SECONDS = 20
PRE_ROLL_SECONDS = 1.0

print("Loading speech recognition model...")

model = WhisperModel(
    "small.en",
    device="cpu",
    compute_type="int8"
)


def record_audio(filename, timeout=None):
    block_size = int(SAMPLE_RATE * BLOCK_DURATION)

    audio_blocks = []

    # Keep a short audio buffer so the beginning of speech is not cut off
    pre_roll = deque(
        maxlen=int(PRE_ROLL_SECONDS / BLOCK_DURATION)
    )

    speech_started = False
    silence_time = 0
    start_time = None

    print("Listening...", flush=True)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=block_size
    ) as stream:

        # Optional limit on waiting for speech to begin
        waiting_since = time.monotonic()

        while True:
            if not speech_started and timeout is not None:
                if time.monotonic() - waiting_since >= timeout:
                    return False

            audio, overflowed = stream.read(block_size)

            # Calculate the volume of the current audio block
            volume = float(
                np.sqrt(np.mean(audio ** 2))
            )

            # Check if speech has started based on volume threshold
            if not speech_started:
                pre_roll.append(audio.copy())

                if volume > VOLUME_THRESHOLD:
                    speech_started = True
                    start_time = time.monotonic()

                    audio_blocks.extend(pre_roll)

                    print("Speech detected!", flush=True)

                continue

            audio_blocks.append(audio.copy())

            # Track how long the user has been silent
            if volume < VOLUME_THRESHOLD:
                silence_time += BLOCK_DURATION
            else:
                silence_time = 0

            # Stop recording if silence has been long enough or max time reached
            if silence_time >= SILENCE_DURATION:
                break

            # Stop recording if max recording time has been reached
            if time.monotonic() - start_time >= MAX_RECORD_SECONDS:
                break

    recording = np.concatenate(audio_blocks, axis=0)

    recording = np.clip(
        recording, -1.0, 1.0
    )

    recording = (recording * 32767).astype(np.int16)

    write(filename, SAMPLE_RATE, recording)

    print("Recording finished.")

    return True


# Convert recorded speech into text using Whisper
def transcribe_audio(filename):
    segments, info = model.transcribe(
        str(filename),
        language="en",
        vad_filter=True,
        initial_prompt="Misty is a friendly companion robot."
    )

    text = " ".join(
        segment.text for segment in segments
    )

    return text.strip()


def listen(timeout=None):
    # Store the recording temporarily and automatically delete it after use
    with tempfile.TemporaryDirectory() as folder:
        filename = Path(folder) / "question.wav"

        if not record_audio(filename, timeout=timeout):
            return ""

        return transcribe_audio(filename)


# Test speech recognition independently of Misty and Gemini
if __name__ == "__main__":
    print("Misty Speech Recognition")
    print("Press Ctrl+C to stop.")

    try:
        while True:
            question = listen()

            if question:
                print(f"You said: {question}\n")

    except KeyboardInterrupt:
        print("\nStopped listening.")