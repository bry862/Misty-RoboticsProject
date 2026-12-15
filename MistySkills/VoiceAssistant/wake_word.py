import re
import subprocess

from speech_listener import listen, listen_for_reply


def extract_question(text):
    # Recognize the wake phrase and common transcription variations
    pattern = r"\bhey[\s,]+(?:misty|mister|mistie)\b"

    match = re.search(
        pattern,
        text,
        re.IGNORECASE
    )

    if match is None:
        return None

    # Remove the wake phrase from the text to isolate the question
    return text[match.end():].strip(" ,.!?")

# Use the Mac's text-to-speech as the default acknowledgment
def acknowledge():
    subprocess.run(["say", "Yes?"], check=True)


def wait_for_question(on_wake=None, invited=None):
    print("\nWaiting for 'Hey Misty'...")

    while True:
        text = listen()

        if not text:
            continue

        print(f"Heard: {text}")

        question = extract_question(text)

        if question is None:
            if invited is not None and invited():
                return text  # answering her greeting: no wake word needed
            continue

        print("Wake word detected!")

        # Wake word and question spoken together
        if question:
            return question

        # Use Misty's speakers when connected, otherwise use the Mac
        if on_wake is not None:
            on_wake()
        else:
            acknowledge()

        print("Ask your question...")

        return listen_for_reply() or None  # None: gave up, the conversation is over

# Test wake word detection without making Gemini API calls
if __name__ == "__main__":
    try:
        while True:
            question = wait_for_question()
            print(f"Question: {question}")

    except KeyboardInterrupt:
        print("\nStopped listening.")


