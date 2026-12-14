import re

# Recognize commands asking Misty to leave
def detect_command(text):
    normalized = re.sub(r"[^a-z ]", " ", text.lower())
    normalized = " ".join(normalized.split())

    # Remove Misty's name and polite filler words
    words = normalized.split()
    words = [
        word for word in words
        if word not in {"hey", "misty", "please"}
    ]

    normalized = " ".join(words)

    if normalized in {
        "go away",
        "leave me alone",
        "you can go now",
        "go somewhere else",
        "give me some space"
    }:
        return "GO_AWAY"

    return None


# Test command recognition independently
if __name__ == "__main__":
    while True:
        text = input("Command: ")

        if text.lower() == "exit":
            break

        print(detect_command(text))