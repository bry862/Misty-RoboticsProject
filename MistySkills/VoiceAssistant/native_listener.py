import json
import requests
import websocket
import tempfile
import time

from pathlib import Path
from uuid import uuid4
from speech_listener import transcribe_audio


# Listen using Misty's built-in speech capture
def listen_native(ip, wake_word=True):
    base_url = f"http://{ip}/api"
    event_name = f"VoiceAssistant_{uuid4().hex}"

    filename = (
        "capture_HeyMisty.wav"
        if wake_word
        else "capture_Dialogue.wav"
    )

    ws = websocket.create_connection(
        f"ws://{ip}/pubsub",
        timeout=40
    )

    try:
        # Subscribe to recording completion events
        ws.send(json.dumps({
            "Operation": "subscribe",
            "Type": "VoiceRecord",
            "DebounceMs": 0,
            "EventName": event_name
        }))

        # Wait for registration confirmation
        while True:
            data = json.loads(ws.recv())

            if data.get("eventName") == event_name:
                if isinstance(data.get("message"), str):
                    break

        settings = {
            "OverwriteExisting": True,
            "MaxSpeechLength": 15000,
            "SilenceTimeout": 10000
        }

        if wake_word:
            endpoint = "audio/keyphrase/start"
            settings["CaptureSpeech"] = True

            print("\nWaiting for 'Hey Misty'...")

        else:
            endpoint = "audio/speech/capture"
            settings["RequireKeyPhrase"] = False

            print("Listening for a follow-up...")

        response = requests.post(
            f"{base_url}/{endpoint}",
            json=settings,
            timeout=10
        )

        response.raise_for_status()

        if response.json().get("result") is not True:
            raise RuntimeError("Could not start speech capture.")

        # Wait for a completed recording
        while True:
            try:
                data = json.loads(ws.recv())

            except websocket.WebSocketTimeoutException:
                if wake_word:
                    continue

                print("Speech capture timed out.")
                return ""

            if data.get("eventName") != event_name:
                continue

            message = data.get("message")

            # Ignore registration messages
            if not isinstance(message, dict):
                continue

            if not message.get("success"):
                print(message.get("errorMessage", "No speech detected."))

                if wake_word:
                    continue

                return ""

            if message.get("filename") != filename:
                continue

            print("Recording finished.")
            break

        # Stop wake-word detection before Misty speaks
        if wake_word:
            requests.post(
                f"{base_url}/audio/keyphrase/stop",
                timeout=10
            ).raise_for_status()

        # Download the completed recording
        response = requests.get(
            f"{base_url}/audio",
            params={
                "FileName": filename,
                "Base64": "false"
            },
            timeout=15
        )

        response.raise_for_status()

        if not response.content.startswith(b"RIFF"):
            raise RuntimeError("Invalid WAV recording.")

        # Transcribe the recording using Whisper
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "question.wav"
            path.write_bytes(response.content)

            return transcribe_audio(path)

    finally:
        # Clean up wake-word detection when exiting
        try:
            if wake_word:
                requests.post(
                    f"{base_url}/audio/keyphrase/stop",
                    timeout=5
                )

        finally:
            ws.close()


# Test native speech recognition independently
if __name__ == "__main__":
    ip = input("Enter Misty's IP address: ").strip()

    try:
        question = listen_native(ip, wake_word=True)
        print(f"You: {question}")

        if question:
            input("Press Enter to test follow-up speech...")

            follow_up = listen_native(ip, wake_word=False)
            print(f"You: {follow_up}")

    except KeyboardInterrupt:
        print("\nStopped listening.")
