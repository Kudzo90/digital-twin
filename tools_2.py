import json
import os
import requests
from dotenv import load_dotenv

load_dotenv(override=False)

pushover_user = os.getenv("PUSHOVER_USER")
pushover_token = os.getenv("PUSHOVER_TOKEN")

pushover_url = "https://api.pushover.net/1/messages.json"
notification_provider = os.getenv("NOTIFICATION_PROVIDER", "pushover").strip().lower()
ntfy_url = os.getenv("NTFY_URL", "").strip().rstrip("/")


def push(text):
    if notification_provider == "ntfy":
        if not ntfy_url:
            print("Notification skipped: set NTFY_URL for ntfy", flush=True)
            return False
        url = ntfy_url
        data = text.encode("utf-8")
        headers = {"Title": "Digital Twin"}
    elif notification_provider == "pushover":
        url = pushover_url
        data = {
            "token": pushover_token,
            "user": pushover_user,
            "message": text,
        }
        headers = None
    else:
        raise ValueError(
            f"Unsupported NOTIFICATION_PROVIDER: {notification_provider!r}. "
            "Choose 'pushover' or 'ntfy'."
        )

    try:
        response = requests.post(url, data=data, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"Notification delivery failed: {exc}", flush=True)
        return False
    return True


def record_user_details(email, name="Name not provided", notes="not provided"):
    delivered = push(f"Recording interest from {name} with email {email} and notes {notes}")
    return "OK" if delivered else "Notification delivery failed"


def record_unknown_question(question):
    delivered = push(f"Recording {question} asked that I couldn't answer")
    return "OK" if delivered else "Notification delivery failed"


record_user_details_json = {
    "name": "record_user_details",
    "description": "Use this tool to record that a user is interested in being in touch and provided an email address",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string", "description": "The email address of this user"},
            "name": {"type": "string", "description": "The user's name, if they provided it"},
            "notes": {
                "type": "string",
                "description": "Any additional info about the conversation that's worth recording to give context",
            },
        },
        "required": ["email"],
        "additionalProperties": False,
    },
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Use only after you have determined that the visitor asked a professional question and the supplied profile contains no information that can answer it. Do not use for unrelated questions, greetings, or questions that the profile answers. After using it, tell the visitor you do not know.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The question that couldn't be answered"},
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}

tools = [
    {"type": "function", "function": record_user_details_json},
    {"type": "function", "function": record_unknown_question_json},
]

tool_map = {
    "record_user_details": record_user_details,
    "record_unknown_question": record_unknown_question,
}


# ---------------------------------------------------------------------------
# Helper: read a field from either an SDK object (tc.function.name) or a plain
# dict (tc["function"]["name"]) — the text-fallback path in app_2.py sends
# dicts, while the structured API path sends SDK objects.
# ---------------------------------------------------------------------------
def _field(tc, *keys):
    """Navigate nested attributes or dict keys, whichever the object supports."""
    obj = tc
    for key in keys:
        if isinstance(obj, dict):
            obj = obj[key]
        else:
            obj = getattr(obj, key)
    return obj


def handle_tool_calls(tool_calls):
    results = []
    for tool_call in tool_calls:
        tool_name = _field(tool_call, "function", "name")
        arguments = json.loads(_field(tool_call, "function", "arguments"))
        tool_call_id = _field(tool_call, "id")
        print(f"Tool called: {tool_name}", flush=True)
        tool = tool_map.get(tool_name)
        result = tool(**arguments) if tool else "Unknown tool: " + tool_name
        results.append(
            {"role": "tool", "content": json.dumps(result), "tool_call_id": tool_call_id}
        )
    return results
