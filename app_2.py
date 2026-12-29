# import json
# import os
# import re

# from openai import OpenAI
# from context import TWIN_SYSTEM_PROMPT
# from tools import tools, handle_tool_calls
# from styles import CSS, JS, EXAMPLES
# from dotenv import load_dotenv
# import gradio as gr

# load_dotenv(override=True)

# # import spaces

# # @spaces.GPU
# # def _zerogpu_presence() -> str:
# #     """Satisfy ZeroGPU's startup check. Never actually called."""
# #     return "ok"

# client = OpenAI(
#     base_url="http://localhost:11434/v1",  # Point to local Ollama
#     api_key="OLLAMA_API_KEY"               # Required but ignored by Ollama
# )

# # MODEL_NAME = "gpt-5.4-mini"
# # llama3.2 often prints a tool request as prose instead of returning a
# # structured tool call. Keep the model configurable for Ollama installs.
# MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

# system = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]


# def _text_tool_calls(content):
#     """Extract the JSON tool-call form some Ollama models emit as plain text."""
#     if not content:
#         return [], ""

#     calls = []
#     # Accept either {"name": ..., "arguments": {...}} or the older
#     # function-call shape {"name": ..., "parameters": {...}}.
#     pattern = re.compile(r"\{\s*\"name\"\s*:\s*\"(record_[a-z_]+)\"\s*,\s*\"(?:arguments|parameters)\"\s*:", re.S)
#     matches = list(pattern.finditer(content))
#     ranges = []
#     for match in matches:
#         start = match.start()
#         brace = content.find("{", match.end())
#         if brace < 0:
#             continue
#         depth = 0
#         quoted = escaped = False
#         end = None
#         for index in range(brace, len(content)):
#             char = content[index]
#             if quoted:
#                 if escaped:
#                     escaped = False
#                 elif char == "\\":
#                     escaped = True
#                 elif char == '"':
#                     quoted = False
#             elif char == '"':
#                 quoted = True
#             elif char == "{":
#                 depth += 1
#             elif char == "}":
#                 depth -= 1
#                 if depth == 0:
#                     end = index + 1
#                     break
#         if end is None:
#             continue
#         try:
#             payload = json.loads(content[start:end])
#             calls.append({"function": {"name": payload["name"], "arguments": json.dumps(payload.get("arguments", payload.get("parameters", {})))}, "id": f"text-call-{len(calls)}"})
#             ranges.append((start, end))
#         except (ValueError, KeyError, TypeError):
#             continue

#     for start, end in reversed(ranges):
#         content = content[:start] + content[end:]
#     return calls, content.strip()


# def chat(message, history):
#     # history is a list of {"role": ..., "content": ...} dicts
#     messages = system + history + [{"role": "user", "content": message}]
#     response = client.chat.completions.create(
#         model=MODEL_NAME, messages=messages, tools=tools
#     )
#     while response.choices[0].finish_reason == "tool_calls":
#         message = response.choices[0].message
#         tool_calls = message.tool_calls
#         results = handle_tool_calls(tool_calls)
#         messages.append(message)
#         messages.extend(results)
#         response = client.chat.completions.create(
#             model=MODEL_NAME, messages=messages, tools=tools
#         )
#     final_message = response.choices[0].message
#     text_calls, clean_text = _text_tool_calls(final_message.content or "")
#     if text_calls:
#         messages.append({
#             "role": "assistant",
#             "content": None,
#             "tool_calls": [
#                 {"id": call["id"], "type": "function", "function": call["function"]}
#                 for call in text_calls
#             ],
#         })
#         messages.extend(handle_tool_calls(text_calls))
#         response = client.chat.completions.create(model=MODEL_NAME, messages=messages)
#         return response.choices[0].message.content or "I’m sorry, I couldn’t put together a response."
#     return clean_text


# if __name__ == "__main__":
#     with gr.Blocks(title="Digital Twin") as demo:
#         gr.Markdown("# Digital Twin")
#         gr.Markdown("Talk to my AI twin about my career")

#         chatbot = gr.Chatbot(show_label=False)
#         msg = gr.Textbox(placeholder="Ask me anything...")
#         send = gr.Button("Send", variant="primary")

#         gr.Examples(
#             examples=EXAMPLES,
#             inputs=msg,
#             label=None,
#         )

#         def respond(message, history):
#             if not message:
#                 return "", history
#             reply = chat(message, history)
#             history = history + [
#                 {"role": "user", "content": message},
#                 {"role": "assistant", "content": reply},
#             ]
#             return "", history

#         msg.submit(respond, [msg, chatbot], [msg, chatbot])
#         send.click(respond, [msg, chatbot], [msg, chatbot])

#     demo.launch(
#         css=CSS,
#         js=JS,
#         theme=gr.themes.Base(),
#     )


import json
import os
import re

from openai import OpenAI
from context import TWIN_SYSTEM_PROMPT
from tools import tools, handle_tool_calls
from styles import CSS, JS, EXAMPLES
from dotenv import load_dotenv
import gradio as gr

load_dotenv(override=True)

if os.getenv("SPACE_ID"):
    # On an actual Hugging Face Space, `spaces` must be importable — if it
    # isn't, let this raise loudly rather than silently falling back, so
    # the real problem shows up in the container logs instead of as a
    # cryptic "No @spaces.GPU function detected" error.
    import spaces
else:
    # Local development (Ollama) — `spaces` likely isn't installed, and
    # doesn't need to be. Fall back to a no-op decorator.
    try:
        import spaces
    except ImportError:
        class spaces:
            @staticmethod
            def GPU(func=None, **kwargs):
                if func is None:
                    return lambda f: f
                return func


@spaces.GPU
def _zerogpu_presence() -> str:
    """Satisfy ZeroGPU's startup check. Never actually called."""
    return "ok"

# Hugging Face Spaces sets SPACE_ID automatically for apps running there.
# Locally (no SPACE_ID), we talk to Ollama; on a Space, there's no Ollama
# server to connect to, so we point at a hosted OpenAI-compatible provider
# instead. Swap the base_url/model below for whichever provider you use.
IS_SPACE = bool(os.getenv("SPACE_ID"))

if IS_SPACE:
    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("GROQ_API_KEY"),
    )
    MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
else:
    client = OpenAI(
        base_url="http://localhost:11434/v1",  # Point to local Ollama
        api_key="ollama",                        # Required but ignored by Ollama
    )
    # llama3.2 often prints a tool request as prose instead of returning a
    # structured tool call. Keep the model configurable for Ollama installs.
    MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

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


def chat(message, history):
    # history is a list of {"role": ..., "content": ...} dicts
    history = [{"role": h["role"], "content": h["content"]} for h in history]
    
    messages = system + history + [{"role": "user", "content": message}]
    response = client.chat.completions.create(
        model=MODEL_NAME, messages=messages, tools=tools
    )
    while response.choices[0].finish_reason == "tool_calls":
        message = response.choices[0].message
        tool_calls = message.tool_calls
        results = handle_tool_calls(tool_calls)
        messages.append(message)
        messages.extend(results)
        response = client.chat.completions.create(
            model=MODEL_NAME, messages=messages, tools=tools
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
    )
