# Digital Twin

A conversational "digital twin" web app that lets visitors talk to an AI representation of **Wonder Ekpe** — a Lecturer at Mthashana TVET College and former Senior Research Assistant at the University of Cape Coast.

Built with **Gradio**, the **OpenAI Python SDK**, and **Groq** (for cloud hosting) or **Ollama** (for local development).

## Features

- **Conversational UI** — Gradio `Blocks` layout with a persistent chat history and clickable example prompts.
- **Dual-mode LLM backend** — Automatically uses **Groq** when running on Hugging Face Spaces and **local Ollama** during local development.
- **Tool calling** — Supports structured tool calls (`record_unknown_question`, `record_user_details`) with a text-fallback parser for local models that emit JSON as plain text.
- **Custom styling** — Dark/light theme via CSS variables, gold/blue/purple accents, and responsive layout for mobile and desktop.
- **Free to host** — Runs on Hugging Face Spaces (ZeroGPU) with a free Groq API key.

## Project Structure

```text
twin/
├── app.py           # Main Gradio app, chat loop, and tool-call handling
├── context.py       # System prompt defining the twin's persona and guardrails
├── tools.py         # Tool schemas and tool-call execution handler
├── styles.py        # CSS, JS, color constants, and example prompts
├── requirements.txt # Python dependencies
└── README.md        # This file
```

## Prerequisites

- Python 3.10+
- **Local development:** [Ollama](https://ollama.com) installed and running with a tool-capable model (e.g. `llama3.1:8b` or `qwen2.5:7b`).
- **Cloud deployment:** A free [Groq](https://console.groq.com) API key.

## Local Setup

1. **Clone the repository**

   ```bash
   git clone [https://github.com/Kudzo90/digital-twin-ollama.git](https://github.com/Kudzo90/digital-twin-ollama.git)
   cd digital-twin-ollama
   ```

2. **Create a virtual environment and install dependencies**

   ```bash
   uv venv
   source .venv/bin/activate
   uv pip install -r requirements.txt
   ```

3. **Pull a local model (Ollama)**

   ```bash
   ollama pull llama3.1:8b
   ```

4. **Configure environment variables**

   Create a `.env` file in the project root:

   ```env
   # Local development defaults (optional — app falls back to these)
   OLLAMA_MODEL=llama3.1:8b

   # Only needed if you simulate a Space locally
   GROQ_API_KEY=your_groq_api_key_here
   ```

   > **Note:** `.env` is in `.gitignore` and should never be committed.

5. **Run the app**

   ```bash
   python app.py
   ```

   Open `http://localhost:7860` in your browser.

## Cloud Deployment (Hugging Face Spaces)

The app automatically detects when it is running on a Hugging Face Space via the `SPACE_ID` environment variable and switches to the Groq backend.

1. **Create a Space** on [Hugging Face](https://huggingface.co/spaces) with the **Gradio** SDK.
2. **Add secrets** in the Space settings:
   - `GROQ_API_KEY` — your Groq API key.
   - Optionally `GROQ_MODEL` — defaults to `openai/gpt-oss-20b`.
3. **Push the code** to the Space repository:

   ```bash
   git remote add hf [https://huggingface.co/spaces/](https://huggingface.co/spaces/)<your-username>/<space-name>
   git push hf main
   ```

4. The Space will build and start automatically. Share the public URL — visitors only need a browser; no installation is required on their end.

### ZeroGPU Note

Hugging Face Spaces on the free ZeroGPU tier require at least one function decorated with `@spaces.GPU` at startup. The app includes a no-op `_zerogpu_presence()` function to satisfy this check without consuming GPU quota. Locally, `spaces` is not installed, so a fallback no-op decorator is used instead.

## Environment Variables Reference

| Variable | Required | Where | Description |
| --- | --- | --- | --- |
| `SPACE_ID` | Auto | HF Spaces | Set automatically by Hugging Face; triggers Groq mode |
| `GROQ_API_KEY` | Yes (Space) | HF Space secrets | Groq API key |
| `GROQ_MODEL` | No | HF Space variables | Groq model ID (default: `openai/gpt-oss-20b`) |
| `OLLAMA_MODEL` | No | `.env` | Local Ollama model (default: `llama3.1:8b`) |

## How It Works

1. The user sends a message through the Gradio chat interface.
2. `chat()` constructs the message list from the system prompt, conversation history, and the new user message.
3. The LLM is called with the available tools.
4. If the model returns a structured `tool_calls` response, the tools are executed and the result is fed back to the model for a final answer.
5. If a local model emits a tool call as plain-text JSON, `_text_tool_calls()` extracts it, executes the tool, and strips the JSON from the visible reply.
6. The final assistant text is appended to the chat history and displayed.

## License

This project is part of a personal learning exercise. Feel free to use and adapt it.
