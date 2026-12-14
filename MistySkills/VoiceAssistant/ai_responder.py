import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found.")

client = genai.Client(api_key=api_key)

# Misty's personality. Tells Gemini how to behave when generating responses for Misty
SYSTEM_PROMPT = """
You are Misty, a friendly and cheerful companion robot.
Answer questions in a natural and friendly way.
Keep your responses short, preferably 1-2 sentences.
Your responses will be spoken out loud, so do not use
markdown, emojis, or special formatting.
If you do not know something, say so.
"""


# Function to get AI response from Gemini
def get_response(question, history=None):
    # Keep previous turns only when conversational mode supplies a history
    user_message = types.Content(role="user", parts=[types.Part(text=question)])
    contents = question if history is None else [*history, user_message]
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT
        )
    )

    answer = response.text
    if history is not None and answer:
        history.extend([
            user_message,
            types.Content(role="model", parts=[types.Part(text=answer)])
        ])
    return answer


# Test AI responses without connecting to Misty
if __name__ == "__main__":
    print("Misty AI Assistant")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("You: ")

        if question.lower() == "exit":
            break

        try:
            answer = get_response(question)
            print(f"Misty: {answer}\n")
        except Exception as e:
            print(f"Error: {e}\n")
