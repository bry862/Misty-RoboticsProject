import argparse
import re
import subprocess
import time

from native_listener import listen_native
from native_speaker import speak_native
from speech_listener import listen
from ai_responder import get_response
from wake_word import wait_for_question, extract_question
from voice_commands import detect_command


# Use Misty's speakers when connected, otherwise use the Mac
def speak(text, misty=None, ip=None):
    if misty is None:
        subprocess.run(["say", text], check=True)
    else:
        speak_native(ip, text)


# Maximum time to wait for a follow-up response
CONVERSATION_TIMEOUT = 10


# Check if the user wants to end the conversation
def is_goodbye(text):
    normalized = re.sub(r"[^a-z ]", " ", text.lower())
    normalized = " ".join(normalized.split())

    # A short sentence with a goodbye in it, so "Okay, bye Misty" or "Goodbye. Goodbye." count
    words = normalized.split()
    return len(words) <= 5 and (
        any(word in ("bye", "goodbye") for word in words)
        or "good bye" in normalized
        or "stop listening" in normalized
    )


# Keep the conversation going without requiring the wake word again
def run_conversation(
    misty,
    ip=None,
    use_misty_mic=False,
    on_command=None,
    on_start=None
):
    # A fresh history is created for each conversation
    history = []

    # on_start is called once Misty has been woken up, before she says anything
    def woken():
        if on_start is not None:
            on_start()

    def acknowledge():
        woken()
        speak("Yes?", misty, ip)

    # Select the microphone for initial activation
    if use_misty_mic:
        question = listen_native(ip, wake_word=True)
    else:
        question = wait_for_question(on_wake=acknowledge)

    if question:
        woken()

    while question:
        extracted = extract_question(question)

        if extracted is not None:
            question = extracted
            
        # Check for voice-controlled actions
        command = detect_command(question)

        if command == "GO_AWAY":
            print("Voice command detected: GO_AWAY")

            if on_command is not None:
                on_command(command)
            else:
                speak("Okay, I'll leave you alone.", misty, ip)

            break

        # Check if the user wants to end the conversation
        if is_goodbye(question):
            speak("Goodbye! It was nice talking to you.", misty, ip)
            break

        if question:
            print(f"You: {question}")
            print("Misty is thinking...")

            answer = get_response(question, history=history)

            if not answer:
                print("No AI response received.")
                break

            print(f"Misty: {answer}")
            speak(answer, misty, ip)

        # Listen for a follow-up using the selected microphone
        if use_misty_mic:
            question = listen_native(ip, wake_word=False)
        else:
            print("Listening for a follow-up (10 seconds)...")
            question = listen(timeout=CONVERSATION_TIMEOUT)

        if not question:
            print("No follow-up detected.")

    print("Conversation ended.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ip",
        help="Misty's IP address"
    )

    parser.add_argument(
        "--misty-mic",
        action="store_true",
        help="Use Misty's microphones"
    )

    parser.add_argument(
        "--wake-word",
        action="store_true",
        help="Activate by saying Hey Misty"
    )

    parser.add_argument(
        "--conversation",
        action="store_true",
        help="Keep listening for follow-up questions after activation"
    )

    args = parser.parse_args()

    # Conversational mode automatically enables wake-word detection
    if args.conversation:
        args.wake_word = True

    if args.misty_mic and not args.ip:
        parser.error("--misty-mic requires --ip")

    # Connect to Misty if an IP address is provided
    misty = None

    if args.ip:
        from mistyPy.Robot import Robot
        misty = Robot(args.ip)

        if args.misty_mic:
            print("Full robot mode")
        else:
            print("Hybrid mode")
    else:
        print("Local mode")

    print("\nMisty Voice Assistant")

    if args.conversation:
        print("Conversational mode enabled.")
        print("Say Goodbye, Misty to end a conversation.")

    if args.wake_word:
        print("Say 'Hey Misty' to activate.")
        print("Press Ctrl+C to stop.")
    else:
        print("Press Enter to speak or type 'exit' to stop.")

    try:
        while True:

            if not args.wake_word:
                command = input("\nReady: ")

                if command.lower() == "exit":
                    break

            try:
                # Run conversational mode if enabled
                if args.conversation:
                    run_conversation(
                        misty,
                        ip=args.ip,
                        use_misty_mic=args.misty_mic
                    )
                    continue

                # Select activation and microphone
                if args.wake_word:
                    if args.misty_mic:
                        question = listen_native(
                            args.ip,
                            wake_word=True
                        )
                    else:
                        question = wait_for_question(
                            on_wake=lambda: speak("Yes?", misty, args.ip)
                        )

                elif args.misty_mic:
                    from misty_audio import listen_misty
                    question = listen_misty(args.ip)

                else:
                    question = listen()

                if not question:
                    print("No speech detected.")
                    continue

                print(f"You: {question}")
                print("Misty is thinking...")

                # Send the question to Gemini and generate a response
                answer = get_response(question)

                if not answer:
                    print("No AI response received.")
                    continue

                print(f"Misty: {answer}")

                # Read the generated response aloud
                speak(answer, misty, args.ip)

            except Exception as e:
                print(f"Error: {e}")
                time.sleep(1)

    except KeyboardInterrupt:
        print("\nMisty Voice Assistant stopped.")


if __name__ == "__main__":
    main()
