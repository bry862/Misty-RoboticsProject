"""LLM-backed reactions for PetPersonality.

get_reaction() returns a {"message", "emotion", "action"} dict in the same shape
as the presets, or None on any failure so the caller can use a preset instead.
"""
import json
import os
import random
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor

# Only names the presets already use, so Misty is never asked for something
# she can't do.
ALLOWED_EMOTIONS = {"happy", "playful", "curious"}
ALLOWED_ACTIONS = {"hug", "love", "cute", "admire", "admire2", "surprise", "surprise2"}
MAX_MESSAGE_WORDS = 12
# One is picked at random per touch so replies don't all sound alike
TOPICS = [
    "saying hello", "being glad to say hi", "being ready to help",
    "being in a good mood", "thanking them for saying hi",
]
# Too intimate for someone Misty may have only just met
PERSONAL_WORDS = re.compile(
    r"\b(special|moments?|forever|together|with you|miss\w*|need\w*|hearts?|"
    r"best|favou?rite|bud\w*|friends?\w*|lov(e|ing) (you|being)|mean\w*|"
    r"company|play\w*|games?)\b", re.IGNORECASE)
# Misty can't know any of this about the person or the place
UNKNOWABLE_WORDS = re.compile(
    r"\b(sounds?|noises?|hear\w*|see|saw|look\w*|face|smil\w*|voice|laugh\w*|"
    r"you (just )?(made|make|said|did|gave|are)|you're|your)\b|"
    r"\b(campus|college|hunter|school|class\w*|lab|lounge|hallway|exams?|tests?|"
    r"stud\w*|homework|projects?|paper|grades?|work\w*|break|battery|charg\w*|"
    r"weather|sunny|rain\w*|today|tonight|morning|afternoon|evening|day)\b",
    re.IGNORECASE)
# Lines about how a touch feels can sound suggestive, so they are rejected
BLOCKED_WORDS = re.compile(
    r"\b(feel\w*|touch\w*|tickl\w*|skin|body|fuzzy|tingl\w*|sensation\w*|"
    r"soft\w*|gentl\w*|rub\w*|strok\w*|pleasur\w*|delight\w*|warm\w*|"
    r"scratch\w*|ooh+|mmm+)\b", re.IGNORECASE)

SYSTEM_PROMPT = f"""You are Misty, a friendly and cheerful companion robot, and a person just patted you to say hi.
You are a companion, not a pet: talk the way a polite, warm person would. Your message is spoken out loud, so use plain words:
no markdown, emojis or special formatting. The person may be a stranger, so keep it
casual and light: nothing about friendship, closeness or how much they matter. You know nothing about this person or where
you are, so never guess what they are doing, how they are, or what is around you.
Never mention favorites, feelings or smiles.
Never use the words "day" or "today", not even in "all day long".
No school, exams, work, breaks, places, weather, time of day or battery.
Don't ask them to stay or to pet you more.
Never say what the person did, said, made or looks like. Only greet them or say
something about yourself.
Reply with ONLY a JSON object: {{"message": str, "emotion": str, "action": str}}
- message: what you say out loud, at most {MAX_MESSAGE_WORDS} words, upbeat and family-friendly
- emotion: one of {sorted(ALLOWED_EMOTIONS)}
- action: one of {sorted(ALLOWED_ACTIONS)}
Sound relaxed and natural, with contractions like "I'm" and "it's", never formal
like "I am fully prepared to assist you". Make sense on its own. No baby talk, no
sound effects, and nothing about circuits, sparks, glowing or head pats. Never describe how the petting
feels, and never mention your body or being touched. Don't count the pats.
Never reuse or lightly reword one of your recent messages."""


# The model is held to this shape, so the model can't invent new values
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "message": {"type": "string"},
        "emotion": {"type": "string", "enum": sorted(ALLOWED_EMOTIONS)},
        "action": {"type": "string", "enum": sorted(ALLOWED_ACTIONS)},
    },
    "required": ["message", "emotion", "action"],
}


class OllamaClient:
    """Minimal client for a local Ollama server (no API key needed)."""

    def __init__(self, model="llama3.2", url="http://localhost:11434",
                 keep_alive="30m"):
        self.model = model
        self.url = url
        # How long Ollama keeps the model in memory after a request
        # (its default is 5 minutes)
        self.keep_alive = keep_alive

    def warm_up(self, timeout=60):
        """Load the model now so the first touch doesn't wait for it."""
        import requests

        response = requests.post(
            f"{self.url}/api/chat",
            json={"model": self.model, "messages": [],
                  "keep_alive": self.keep_alive},
            timeout=timeout,
        )
        response.raise_for_status()

    def chat(self, system, user, timeout):
        import requests  # imported here so tests don't need it installed

        response = requests.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "format": REPLY_SCHEMA,
                "stream": False,
                "keep_alive": self.keep_alive,
                # Higher than the default of 0.8, for more varied wording
                "options": {"temperature": 1.1},
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


class GeminiClient:
    """Minimal Gemini client. Needs GEMINI_API_KEY in .env."""

    def __init__(self, model="gemini-3.5-flash-lite"):
        self.model = model
        self._client = None
        self._pool = ThreadPoolExecutor(max_workers=1)

    def warm_up(self):
        """Connect now so a bad key shows up at startup, not on a touch."""
        from dotenv import load_dotenv  # imported here, like requests above
        from google import genai
        from google.genai import types

        load_dotenv()
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is not set")
        self._client = genai.Client(
            api_key=key,
            # milliseconds; stops a hung request from lingering
            http_options=types.HttpOptions(timeout=10_000),
        )
        # Opens the connection, so the first touch doesn't pay for it
        self._client.models.get(model=self.model)

    def chat(self, system, user, timeout):
        if self._client is None:
            self.warm_up()

        request = self._pool.submit(
            self._client.models.generate_content,
            model=self.model,
            contents=user,
            config={
                "system_instruction": system,
                "response_mime_type": "application/json",
                "response_json_schema": REPLY_SCHEMA,
            },
        )
        # Give up after `timeout` seconds so a preset is used instead
        return request.result(timeout=timeout).text


class LLMResponder:
    def __init__(self, client=None, timeout=2.5):
        # client is anything with chat(system, user, timeout) -> str
        self.client = client or GeminiClient()
        self.timeout = timeout
        self.recent = deque(maxlen=5)

    def warm_up(self):
        """Return True if the model is loaded, False if it couldn't be."""
        try:
            self.client.warm_up()
        except Exception as error:
            print(f"LLM warm-up failed, presets will be used: {error!r}")
            return False
        print("LLM ready.")
        return True

    def get_reaction(self, location, context=None):
        context = context or {}
        user = f"Someone just patted your {location}."
        if context.get("head_pat_count"):
            user += f" That is head pat number {context['head_pat_count']} in a row."
        if context.get("last_message"):
            user += f' Your previous message was: "{context["last_message"]}".'
        if self.recent:
            user += f" Your recent messages: {json.dumps(list(self.recent))}."
        user += f" This time, say something about {random.choice(TOPICS)}."

        try:
            raw = self.client.chat(SYSTEM_PROMPT, user, self.timeout)
            reaction = json.loads(raw)
        except Exception as error:
            print(f"LLM fallback: {error!r}")
            return None

        if not self._valid(reaction, context.get("last_message")):
            print(f"LLM fallback: rejected reply {raw!r}")
            return None

        self.recent.append(reaction["message"].strip())

        return {
            "message": reaction["message"].strip(),
            "emotion": reaction["emotion"],
            "action": reaction["action"],
        }

    @staticmethod
    def _valid(reaction, last_message=None):
        if not isinstance(reaction, dict):
            return False
        message = reaction.get("message")
        if not isinstance(message, str) or not message.strip():
            return False
        if BLOCKED_WORDS.search(message) or UNKNOWABLE_WORDS.search(message):
            return False
        if PERSONAL_WORDS.search(message):
            return False
        if len(message.split()) > MAX_MESSAGE_WORDS:
            return False
        if message.strip() == last_message:
            return False
        return (
            reaction.get("emotion") in ALLOWED_EMOTIONS
            and reaction.get("action") in ALLOWED_ACTIONS
        )
