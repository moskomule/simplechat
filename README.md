<div align="center">

# simplechat

**A small, fast, ChatGPT-style chat UI for your local [Ollama](https://ollama.com) models.**

No frontend build, no database, no account.<br>
One `uv run`, then chat from your laptop, or from your phone on the same Wi-Fi.

[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![htmx 2](https://img.shields.io/badge/htmx-2-3366CC?logo=htmx&logoColor=white)](https://htmx.org/)
[![Ollama](https://img.shields.io/badge/Ollama-local%20LLMs-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img src="docs/images/streaming.gif" alt="Asking a question: the model's thinking streams in, then its answer, formatted as Markdown (a table) as it arrives" width="800">

</div>

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/images/desktop-light.png" alt="A multi-turn chat with collapsed thoughts and version arrows"></td>
    <td width="50%"><img src="docs/images/desktop-dark.png" alt="Dark mode: asking a vision model about an attached chart"></td>
  </tr>
  <tr>
    <td align="center">Branching chats, collapsible thoughts</td>
    <td align="center">Dark mode and images for vision models</td>
  </tr>
</table>

<p align="center">
  <img src="docs/images/phone-light.png" alt="On a phone: a reply streaming, with the Stop button" width="260">
  &nbsp;&nbsp;
  <img src="docs/images/phone-dark.png" alt="On a phone in dark mode: a plan with the model's thoughts expanded" width="260">
</p>

## Features

- 📝 **Markdown replies:** headings, lists, tables and code blocks with a Copy button, formatted as the reply streams in.
- 🌿 **Edit and regenerate without losing anything.** Every version is kept; switch between them with ‹ 1 / 2 ›.
- 🧠 **Thinking models:** pick the thinking level for each chat (off, low, medium, high, as the model allows), and read the model's thoughts in a collapsible section.
- 🖼️ **Images for vision models:** attach them (on a phone, straight from the camera) or paste them, preview them before sending, and drop them when editing.
- 🎛️ **Per-chat settings:** model, thinking level, and a system prompt saved with an explicit Save button.
- 🎚️ **Sampling parameters:** temperature, top-p, top-k, min-p, presence and repeat penalties, seed and context length for each chat. A blank field keeps the model's own value, shown as its placeholder, and new chats start from the last ones you saved.
- 📱 **Made for phones too:** responsive layout, a slide-in chat list, and the address to open printed at startup.
 
Conversations live in memory, so they're gone when the server stops. That keeps the app simple, with nothing to set up or clean up.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and a running [Ollama](https://ollama.com) with at least one model.

```sh
ollama pull qwen3 # any model works; vision and thinking models unlock more features
ollama serve
uvx --from git+https://github.com/moskomule/simplechat simplechat
```

uv installs Python 3.14 and the dependencies on first run. Then open the address it prints:

```
SimpleChat: http://localhost:8000
On your local network: http://192.168.1.23:8000
```

### Use it from your phone

Open the second address on any device on the same network. On macOS, allow incoming connections if the firewall asks. Ollama itself can stay bound to `localhost`, because only simplechat talks to it.

To choose another port, or to keep it to this machine only:

```sh
uv run simplechat --port 8080
uv run simplechat --host 127.0.0.1
```

### Every sampling parameter

By default simplechat chats through Ollama's OpenAI-compatible API, which takes only temperature, top-p, presence penalty and seed, and silently ignores the rest. To also set top-k, min-p, repeat penalty and context length, chat through Ollama's native API instead:

```sh
uv run simplechat native
```

Changing the context length makes Ollama reload the model, and a longer one needs more memory.

## Keyboard

| Key | Where | Action |
|---|---|---|
| <kbd>Enter</kbd> | Message box | Send (on touch devices, a new line; send with the button) |
| <kbd>Shift</kbd>+<kbd>Enter</kbd> | Message box | New line |
| <kbd>Ctrl</kbd>/<kbd>⌘</kbd>+<kbd>Enter</kbd> | System prompt | Save |
| <kbd>Enter</kbd> | Parameters | Save |

Enter that confirms Japanese or other IME input never sends.

## Configuration

Environment variables. `native` or `openai`, `--host` and `--port` on the command line take precedence over `OLLAMA_API`, `HOST` and `PORT`.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server **root**, not its `/v1` URL. Chat uses the OpenAI-compatible API under `/v1` (or the native `/api/chat`, see `OLLAMA_API`); thinking levels, vision support, model defaults and freeing memory use Ollama's native API at the root |
| `OLLAMA_API` | `openai` | `native` chats through Ollama's native API, which takes every sampling parameter |
| `DEFAULT_MODEL` | first model Ollama lists | Model for new chats |
| `HOST` | `0.0.0.0` | Address to bind; `127.0.0.1` keeps it local |
| `PORT` | `8000` | Port to listen on |
| `OLLAMA_API_KEY` | `ollama` | Ignored by Ollama, but required by the OpenAI client |

Run a single server process: conversations live in its memory.

## Development

```sh
uv run pytest            # tests; Ollama is not needed
uv run ruff check --fix  # lint
uv run ruff format       # format
```

## License

[MIT](LICENSE)
