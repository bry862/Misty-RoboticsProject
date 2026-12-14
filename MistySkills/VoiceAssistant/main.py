import argparse
import subprocess
import time

from speech_listener import listen
from ai_responder import get_response
from wake_word import wait_for_question

# Use Misty's speakers when connected, otherwise use the Mac
def speak(text, misty=None):
    if misty is None:
        subprocess.run(["say", text], check=True)
    else:
        response = misty.speak(text=text)
        response.raise_for_status()

        # Estimate speaking time to avoid recording Misty's own response
        time.sleep(max(2, len(text.split()) / 2))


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

    args = parser.parse_args()

    if args.misty_mic and not args.ip:
        parser.error("--misty-mic requires --ip")

    if args.misty_mic and args.wake_word:
        parser.error(
            "Wake-word mode currently requires the Mac microphone."
        )

    #Connect to Misty if an IP address is provided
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
                # Select activation and microphone
                if args.wake_word:
                    question = wait_for_question(
                        on_wake=lambda: speak("Yes?", misty)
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

                #Send the question to Gemini and generate a response
                answer = get_response(question)

                if not answer:
                    print("No AI response received.")
                    continue

                print(f"Misty: {answer}")

                # Read the generated response aloud
                speak(answer, misty)

            except Exception as e:
                print(f"Error: {e}")
                time.sleep(1)

    except KeyboardInterrupt:
        print("\nMisty Voice Assistant stopped.")


if __name__ == "__main__":
    main()




