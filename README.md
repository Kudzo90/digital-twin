# Digital Twin v2 deployment

This version keeps the original app files intact and supports either local
Ollama or an OpenAI-compatible hosted chat completion API.

## Run locally

Copy the values you need from `.env.example_2` into a `.env` file in this
directory. Set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` for your hosted
provider, or omit them to use the local Ollama defaults. Install and launch:

```bash
python -m pip install -r requirements_2.txt
python app_2.py
```

## Deploy on Render

Create a Python web service from the repository. Set the service root directory
to `1_foundations/twin`, then use:

- Build command: `pip install -r requirements_2.txt`
- Start command: `python app_2.py`

Add `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `NOTIFICATION_PROVIDER`, and
`NTFY_URL` (or the Pushover variables) in the Render environment settings.
Choose a model that supports function/tool calling. Render supplies `PORT`;
`app_2.py` binds Gradio to that port.

Keep `LinkedIn.pdf` and `summary.txt` in the service root alongside these files.
Use a hard-to-guess ntfy topic because the notification message can include
visitor contact details.
