import requests
import time
import tempfile
from pathlib import Path
from uuid import uuid4

from speech_listener import transcribe_audio

RECORD_SECONDS = 5


def record_misty_audio(ip, filename, duration=RECORD_SECONDS):
    base_url = f"http://{ip}/api"
    # Generate a unique filename for each recording
    audio_name = f"voice_{uuid4().hex}.wav"

    print("Starting Misty's microphone...")

    try:
        # Start recording through Misty's microphones
        response = requests.post(
            f"{base_url}/audio/record/start",
            json={"FileName": audio_name},
            timeout=10
        )
        response.raise_for_status()

        if response.json().get("result") is not True:
            raise RuntimeError("Misty could not start recording.")

        print("Listening through Misty's microphones...")
        time.sleep(duration)

    finally:
        response = requests.post(
            f"{base_url}/audio/record/stop",
            timeout=10
        )
        response.raise_for_status()

    print("Recording finished.")

    # Allow Misty to finish saving the recording
    time.sleep(1)

    # Download the recorded audio from Misty
    response = requests.get(
        f"{base_url}/audio",
        params={
            "FileName": audio_name,
            "Base64": "false"
        },
        timeout=15
    )
    response.raise_for_status()

    # Check that Misty returned a WAV-like audio file
    if not response.content.startswith(b"RIFF"):
        raise RuntimeError("Misty did not return a valid WAV file.")

    Path(filename).write_bytes(response.content)

    # Remove the temporary recording from Misty
    try:
        requests.delete(
            f"{base_url}/audio",
            json={"FileName": audio_name},
            timeout=5
        ).raise_for_status()
    except requests.RequestException:
        print("Warning: Could not delete recording from Misty.")

# Record audio through Misty and convert it to text
def listen_misty(ip):
    with tempfile.TemporaryDirectory() as folder:
        filename = Path(folder) / "question.wav"

        record_misty_audio(ip, filename)

        return transcribe_audio(filename)


# Test Misty's microphones without making Gemini API calls
if __name__ == "__main__":
    ip = input("Enter Misty's IP address: ").strip()

    while True:
        command = input("\nPress Enter to speak or type 'exit': ")

        if command.lower() == "exit":
            break

        try:
            question = listen_misty(ip)
            print(f"You said: {question}")
        except Exception as e:
            print(f"Error: {e}")
