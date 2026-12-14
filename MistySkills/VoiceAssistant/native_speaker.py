import json
import requests
import websocket
import time

from uuid import uuid4


# Make Misty speak and wait until she finishes
def speak_native(ip, text):
    base_url = f"http://{ip}/api"

    utterance_id = uuid4().hex
    event_name = f"SpeechComplete_{utterance_id}"

    ws = websocket.create_connection(
        f"ws://{ip}/pubsub",
        timeout=10
    )

    try:
        # Subscribe to text-to-speech completion events
        ws.send(json.dumps({
            "Operation": "subscribe",
            "Type": "TextToSpeechComplete",
            "DebounceMs": 0,
            "EventName": event_name
        }))

        # Wait for registration confirmation
        while True:
            data = json.loads(ws.recv())

            if data.get("eventName") == event_name:
                message = data.get("message")

                if isinstance(message, str):
                    if "registered" in message.lower():
                        break

        # Send the text to Misty with a unique utterance ID
        response = requests.post(
            f"{base_url}/tts/speak",
            json={
                "Text": text,
                "UtteranceId": utterance_id,
                "Flush": False
            },
            timeout=10
        )

        response.raise_for_status()

        if response.json().get("result") is not True:
            raise RuntimeError("Misty could not speak.")

        # Wait for Misty to finish speaking
        deadline = time.monotonic() + 60

        while time.monotonic() < deadline:
            ws.settimeout(max(0.1, deadline - time.monotonic()))

            try:
                data = json.loads(ws.recv())

            except websocket.WebSocketTimeoutException:
                break

            if data.get("eventName") != event_name:
                continue

            message = data.get("message")

            if not isinstance(message, dict):
                continue

            # Match the event to our specific spoken response
            completed_id = message.get(
                "utteranceId",
                message.get("UtteranceId")
            )

            if completed_id == utterance_id:
                print("Speech completed.", flush=True)
                return

            print("Other speech event:", message)

        raise RuntimeError(
            "Timed out waiting for speech completion."
        )

    finally:
        ws.close()


# Test speech completion independently
if __name__ == "__main__":
    ip = input("Enter Misty's IP address: ").strip()

    print("Speaking...")

    speak_native(
        ip,
        "Hello Anna! I am ready to have a conversation with you."
    )

    print("Ready to listen!")
