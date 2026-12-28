import json
import os
import re

from openai import OpenAI
from context_2 import TWIN_SYSTEM_PROMPT
from tools_2 import tools, handle_tool_calls
from styles_2 import CSS, JS, EXAMPLES
from dotenv import load_dotenv
import gradio as gr

load_dotenv(override=False)

# ---------------------------------------------------------------------------
# Client — driven entirely by environment variables so the same code works
# with Ollama locally, Groq on Render, or any OpenAI-compatible endpoint.
#   LLM_BASE_URL  — e.g. https://api.groq.com/openai/v1
#   LLM_API_KEY   — provider API key
#   LLM_MODEL     — e.g. llama-3.3-70b-versatile (Groq) or llama3.2:latest (Ollama)
# ---------------------------------------------------------------------------
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "OLLAMA_API_KEY"),
)

MODEL_NAME = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "llama3.2:latest"))

system = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]


# ---------------------------------------------------------------------------
# Helper: strip Gradio-6 multi-part content so every provider gets plain text
# ---------------------------------------------------------------------------
def _clean_history(history):
    """Return only role + plain-text content, which every provider accepts."""
    cleaned = []
    for turn in history:
        content = turn.get("content")
        if isinstance(content, list):  # Gradio 6 may use [{"type": "text", "text": "..."}]
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if turn.get("role") in ("user", "assistant") and content:
            cleaned.append({"role": turn["role"], "content": content})
    return cleaned


# ---------------------------------------------------------------------------
# Helper: parse tool calls that some models emit as plain JSON text instead
# of a structured tool_calls response field.
# ---------------------------------------------------------------------------
def _text_tool_calls(content):
    """Extract the JSON tool-call form some Ollama models emit as plain text."""
    if not content:
        return [], ""

    calls = []
    # Accept either {"name": ..., "arguments": {...}} or the older
    # function-call shape {"name": ..., "parameters": {...}}.
    pattern = re.compile(
        r"\{\s*\"name\"\s*:\s*\"(record_[a-z_]+)\"\s*,\s*\"(?:arguments|parameters)\"\s*:",
        re.S,
    )
    matches = list(pattern.finditer(content))
    ranges = []
    for match in matches:
        start = match.start()
        brace = content.find("{", match.end())
        if brace < 0:
            continue
        depth = 0
        quoted = escaped = False
        end = None
        for index in range(brace, len(content)):
            char = content[index]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is None:
            continue
        try:
            payload = json.loads(content[start:end])
            calls.append({
                "function": {
                    "name": payload["name"],
                    "arguments": json.dumps(
                        payload.get("arguments", payload.get("parameters", {}))
                    ),
                },
                "id": f"text-call-{len(calls)}",
            })
            ranges.append((start, end))
        except (ValueError, KeyError, TypeError):
            continue

    for start, end in reversed(ranges):
        content = content[:start] + content[end:]
    return calls, content.strip()


# ---------------------------------------------------------------------------
# Core chat function
# ---------------------------------------------------------------------------
def chat(message, history):
    messages = system + _clean_history(history) + [{"role": "user", "content": message}]

    # Build kwargs — no provider-specific extras so the same code works with
    # Ollama, Groq, and standard OpenAI chat models.
    call_kwargs = dict(model=MODEL_NAME, messages=messages, tools=tools)

    try:
        response = client.chat.completions.create(**call_kwargs)
    except Exception as exc:
        err = str(exc)
        if "429" in err or "rate" in err.lower():
            return "I'm receiving too many requests right now — please try again in a moment."
        if "402" in err or "insufficient" in err.lower() or "quota" in err.lower():
            return "There's a billing or quota issue with the AI provider. Please check your API key and account balance."
        raise

    # Agentic tool-call loop
    while response.choices[0].finish_reason == "tool_calls":
        msg = response.choices[0].message
        tool_calls = msg.tool_calls
        results = handle_tool_calls(tool_calls)
        messages.append(msg)
        messages.extend(results)
        try:
            response = client.chat.completions.create(**call_kwargs | {"messages": messages})
        except Exception as exc:
            err = str(exc)
            if "429" in err or "rate" in err.lower():
                return "I'm receiving too many requests right now — please try again in a moment."
            raise

    final_message = response.choices[0].message
    text_calls, clean_text = _text_tool_calls(final_message.content or "")
    if text_calls:
        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": call["id"], "type": "function", "function": call["function"]}
                for call in text_calls
            ],
        })
        messages.extend(handle_tool_calls(text_calls))
        try:
            response = client.chat.completions.create(
                **call_kwargs | {"messages": messages, "tools": None}
            )
        except Exception as exc:
            err = str(exc)
            if "429" in err or "rate" in err.lower():
                return "I'm receiving too many requests right now — please try again in a moment."
            raise
        return (
            response.choices[0].message.content
            or "I'm sorry, I couldn't put together a response."
        )
    return clean_text or "I'm sorry, I couldn't put together a response."


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    with gr.Blocks(title="Digital Twin") as demo:
        gr.Markdown("# Digital Twin")
        gr.Markdown("Talk to my AI twin about my career")

        chatbot = gr.Chatbot(show_label=False)
        msg = gr.Textbox(placeholder="Ask me anything...")
        send = gr.Button("Send", variant="primary")

        gr.Examples(
            examples=EXAMPLES,
            inputs=msg,
            label=None,
        )

        def respond(message, history):
            if not message:
                return "", history
            reply = chat(message, history)
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ]
            return "", history

        msg.submit(respond, [msg, chatbot], [msg, chatbot])
        send.click(respond, [msg, chatbot], [msg, chatbot])

    demo.launch(
        css=CSS,
        js=JS,
        theme=gr.themes.Base(),
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))),
    )
