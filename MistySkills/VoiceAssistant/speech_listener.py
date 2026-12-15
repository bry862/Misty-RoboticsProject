import re
import threading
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
GIVE_UP_SECONDS = 25   # in a conversation: leave it if nothing understandable is heard for this long
PRE_ROLL_SECONDS = 1.0

print("Loading speech recognition model...")

model = WhisperModel(
    "small.en",
    device="cpu",
    compute_type="int8"
)


speech_started_at = None          # when the last speech that was recorded began
start_over = threading.Event()    # set to throw away what is being recorded (Misty was talking)
SETTLE_SEC = 0.5                  # then ignore this much, so the end of her sentence isn't recorded
deaf_until = 0.0                  # record nothing before this (she is saying something else)


def open_microphone(block_size):
    """This computer's microphone. The demo replaces this to listen through Misty."""
    return sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=block_size
    )


def record_audio(filename, timeout=None):
    global speech_started_at
    start_over.clear()
    ignore_blocks = 0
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

    with open_microphone(block_size) as stream:

        # Optional limit on waiting for speech to begin
        waiting_since = time.monotonic()

        while True:
            if not speech_started and timeout is not None:
                if time.monotonic() - waiting_since >= timeout:
                    return False

            audio, overflowed = stream.read(block_size)

            if start_over.is_set():
                start_over.clear()
                ignore_blocks = int(SETTLE_SEC / BLOCK_DURATION)
                audio_blocks.clear()
                pre_roll.clear()
                speech_started, silence_time = False, 0
            if time.monotonic() < deaf_until:
                audio_blocks.clear()
                pre_roll.clear()
                speech_started, silence_time = False, 0
                continue
            if ignore_blocks:
                ignore_blocks -= 1
                continue

            # Calculate the volume of the current audio block
            volume = float(
                np.sqrt(np.mean(audio ** 2))
            )

            # Check if speech has started based on volume threshold
            if not speech_started:
                pre_roll.append(audio.copy())

                if volume > VOLUME_THRESHOLD:
                    speech_started = True
                    start_time = speech_started_at = time.monotonic()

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


# Given to Whisper as a hint. On noise it sometimes "hears" the hint itself
WHISPER_HINT = "Misty is a friendly companion robot."


def clean_transcript(text):
    """Drop what Whisper tends to make up from noise: the hint, and a sentence said over and over."""
    sentences = []
    for sentence in re.findall(r"[^.!?]+[.!?]*", text):
        sentence = sentence.strip()
        key = sentence.lower().strip(" .!?")
        if not key or key == WHISPER_HINT.lower().strip("."):
            continue
        if sentences and key == sentences[-1].lower().strip(" .!?"):
            continue
        sentences.append(sentence)
    return " ".join(sentences)


# Convert recorded speech into text using Whisper
def transcribe_audio(filename):
    segments, info = model.transcribe(
        str(filename),
        language="en",
        vad_filter=True,
        initial_prompt=WHISPER_HINT,
        condition_on_previous_text=False  # makes it less likely to loop on noise
    )

    text = " ".join(
        segment.text for segment in segments
    )

    return clean_transcript(text)


def listen(timeout=None):
    # Store the recording temporarily and automatically delete it after use
    with tempfile.TemporaryDirectory() as folder:
        filename = Path(folder) / "question.wav"

        if not record_audio(filename, timeout=timeout):
            return ""

        return transcribe_audio(filename)


def listen_for_reply():
    """Keep listening until something is understood. "" after GIVE_UP_SECONDS of nothing:
    silence, or noise that doesn't turn into words."""
    deadline = time.monotonic() + GIVE_UP_SECONDS
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ""
        text = listen(timeout=remaining)
        if text:
            return text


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