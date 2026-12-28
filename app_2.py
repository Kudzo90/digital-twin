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

# client = OpenAI(
#     base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
#     api_key=os.getenv("LLM_API_KEY", "OLLAMA_API_KEY"),
# )

# MODEL_NAME = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "llama3.2:latest"))

client = OpenAI(
    base_url="http://localhost:11434/v1",  # Point to local Ollama
    api_key="OLLAMA_API_KEY"               # Required but ignored by Ollama
)

# MODEL_NAME = "gpt-5.4-mini"
# llama3.2 often prints a tool request as prose instead of returning a
# structured tool call. Keep the model configurable for Ollama installs.
#MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2:latest")

system = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]


def _text_tool_calls(content):
    """Extract the JSON tool-call form some Ollama models emit as plain text."""
    if not content:
        return [], ""

    calls = []
    # Accept either {"name": ..., "arguments": {...}} or the older
    # function-call shape {"name": ..., "parameters": {...}}.
    pattern = re.compile(r"\{\s*\"name\"\s*:\s*\"(record_[a-z_]+)\"\s*,\s*\"(?:arguments|parameters)\"\s*:", re.S)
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
            calls.append({"function": {"name": payload["name"], "arguments": json.dumps(payload.get("arguments", payload.get("parameters", {})))}, "id": f"text-call-{len(calls)}"})
            ranges.append((start, end))
        except (ValueError, KeyError, TypeError):
            continue

    for start, end in reversed(ranges):
        content = content[:start] + content[end:]
    return calls, content.strip()

def _clean_history(history):
    """Keep only role + plain-text content, which every provider accepts."""
    cleaned = []
    for turn in history:
        content = turn.get("content")
        if isinstance(content, list):  # Gradio may use [{"type": "text", "text": "..."}]
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if turn.get("role") in ("user", "assistant") and content:
            cleaned.append({"role": turn["role"], "content": content})
    return cleaned

def chat(message, history):
    # history is a list of {"role": ..., "content": ...} dicts
    #messages = system + history + [{"role": "user", "content": message}]
    messages = system + _clean_history(history) + [{"role": "user", "content": message}]
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=tools,
        reasoning_effort="none",
    )
    while response.choices[0].finish_reason == "tool_calls":
        message = response.choices[0].message
        tool_calls = message.tool_calls
        results = handle_tool_calls(tool_calls)
        messages.append(message)
        messages.extend(results)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
            reasoning_effort="none",
        )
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
        response = client.chat.completions.create(model=MODEL_NAME, messages=messages)
        return response.choices[0].message.content or "I’m sorry, I couldn’t put together a response."
    return clean_text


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
