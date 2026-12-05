# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```sh
uv run simplechat                       # serve on 0.0.0.0:8000; prints the LAN URL
uv run simplechat --host 127.0.0.1 --port 8765
uv run simplechat native                # chat through Ollama's native /api/chat (all parameters)
uv run pytest                           # all tests
uv run pytest tests/test_routes.py::test_send_and_stream   # one test
uv run ruff check --fix
uv run ruff format
```

Needs Python 3.14 (see `.python-version`). A running Ollama is only needed to use the app, not for tests.
Configuration comes from environment variables in `config.py` (`OLLAMA_URL`, `OLLAMA_API`, `DEFAULT_MODEL`, `HOST`, `PORT`, …). CLI arguments override `OLLAMA_API` (`openai` or `native`), `HOST` and `PORT`.

## Architecture

A server-rendered chat UI: FastAPI returns HTML fragments, htmx swaps them into the page, and replies stream over Server-Sent Events. There is no frontend build step. htmx and its SSE extension are vendored in `static/` so phones on a LAN without internet still work.

### Message tree (`store.py`)

Conversations are in-memory `Conversation` objects, so everything is lost on restart and the server must run as **one process**. Each conversation is a tree of `Message`s under a dummy `root` message:

- A message's `children` are alternative versions of the next turn. `active_child` selects which one is shown. Following `active_child` from the root gives `active_path()`, which is what the UI renders.
- Editing a user message adds a sibling user message plus a new `pending` assistant reply. Regenerating adds a sibling assistant message. Nothing is overwritten, and `switch()` moves between siblings.
- The prompt for a reply is `ancestors(reply_id)`: its branch, not the active path.
- Every mutation raises `BusyError` while any message is `pending` or `streaming`. Routes turn that into a 409, and `app.js` makes the action buttons `inert` (blocking keyboard as well as pointer) and shows the Stop button in place of Send.
- The store is not thread-safe. **Every route and store-reading dependency is `async def`**, so it runs on the event loop and a busy check and the mutation after it can't interleave. Don't add `await` between them, and don't add plain `def` routes, which FastAPI would run in a thread pool.

### Streaming lifecycle (`generation.py`, `main.py`, `partials/message.html`)

1. A route that creates a reply (send, edit or regenerate) calls `Generations.start()`. That runs the model call as a background `asyncio` task, **not tied to any request**: it keeps going if every client disconnects, and it writes into the `Message` as chunks arrive.
2. The route returns HTML containing the busy assistant `<article>`. Only in that state does it carry `hx-ext="sse" sse-connect=".../stream/{mid}"`. A busy message renders **empty**, because the stream replays everything generated so far.
3. `GET /c/{cid}/stream/{mid}` follows the running `Generation`. `follow()` yields batches: first every chunk so far, then whatever arrived since the last batch. Each batch becomes at most one `thinking` event (HTML-escaped text, appended with `beforeend`) and one `content` event, which carries the **whole reply so far rendered as Markdown** and replaces the old one with `innerHTML`, since later text can change how earlier text renders. Between batches the route waits `render_delay()`: at least `RENDER_INTERVAL`, and longer as the reply grows (`RENDER_BUDGET` characters per second), so re-rendering a long reply costs bounded CPU and bytes per second rather than growing with its length. The wait ends as soon as the reply finishes (`Generation.wait_finished()`), so `done` is never held back. Any number of clients (a reconnect, a reload, a second device) can follow the same generation, and the model is called only once.
4. Only after the generation finishes does the stream send `done`, whose data is the whole re-rendered, finished message. The article is replaced via `sse-swap="done" hx-swap="outerHTML"`, and `sse-close="done"` stops the stream. A reply that already finished gets `done` right away. `done` must never carry a busy message, or the client would reconnect in a loop.
5. The stream endpoint must always answer 200 and end with `done`. The htmx SSE extension retries forever on error responses.
6. **Stop** (`POST /c/{cid}/stop` → `Generations.stop()`) cancels the task and keeps the text so far. Cleanup (status, `_running`, `finish()`) lives in the task's done-callback `_finish`, not in a `finally`: a task stopped before it starts never runs its body. Cancelling only stops Ollama if the HTTP stream is closed, so both backends' `stream_chat` read the response inside `async with`, and `_run` wraps the chunks in `aclosing()`.

In tests, the `client` fixture keeps one `TestClient` context (and so one event loop) open across requests, so background generations survive between requests. To check streamed chunks, hold the reply with `FakeBackend.released = False` and use `concurrently()`; to pause it partway, set `FakeBackend.stall_after` and later reset it to `None`. `events()` parses a stream body.

Edit, regenerate and switch return the whole `#thread` (`partials/thread.html`), because everything below the changed message can change. Sending returns only the new turn (`partials/turn.html`), plus an out-of-band swap of the sidebar so the title updates.

Jinja is configured with `trim_blocks` and `lstrip_blocks`. User messages and thinking are plain text: their `.content` and `.thinking-content` divs must keep their `{{ … }}` on one line, because CSS uses `white-space: pre-wrap` for them.

### Markdown (`markdown.py`)

Only assistant replies are rendered as Markdown, both on the server: by the `markdown` Jinja filter (`.content.markdown`) and in each streamed `content` event. `render_markdown` uses markdown-it-py (CommonMark plus tables and strikethrough, `breaks=True`):
- `html=False` escapes raw HTML in a reply, and markdown-it drops `javascript:`-style links. The output is inserted as HTML (and processed by htmx), so keep both.
- Images are disabled, so a reply can't make the browser load from arbitrary URLs. Links open in a new tab.
- Code blocks are wrapped in `.code-block` with a header showing the language and a Copy button. `app.js` handles Copy, with an `execCommand` fallback, since `navigator.clipboard` doesn't exist over plain HTTP on the LAN.

### Images

- User messages keep images in memory as `Message.images` (`store.Image`: bytes plus media type). `GET /c/{cid}/messages/{mid}/images/{i}` serves them with a long `immutable` cache header, because a message's images never change (an edit creates a new message). Never inline `data:` URLs in HTML, since the thread is re-rendered often.
- The composer posts `multipart/form-data`. `read_images` in `main.py` checks type, count and size, and must run before the busy check because it awaits. It skips the empty part a browser sends for an empty file input. Images for a model without `vision` get a 400. `ensure_vision` awaits `/api/show`, and the model can change meanwhile, so it refuses (409) if the model changed during the check. Call it last before the mutation.
- Images stay in memory until their chat is deleted, so `MAX_STORED_IMAGE_BYTES` caps the total across all chats (413 when full). `Store.image_bytes()` counts images shared between an original and its edit only once.
- The attach button (`partials/attach_button.html`) shows only for vision models. The settings route swaps it out of band next to the thinking picker (`partials/model_controls.html`).
- `app.js` keeps the selected files in an array and writes them back to the hidden file input with a `DataTransfer`, so the normal htmx submit sends them. The edit form sends a `keep` index per image. Removing an image's element drops that index.
- `build_chat_messages` sends a message with images as OpenAI content parts: `image_url` parts with `data:` URLs, then a text part. Messages without images keep plain string content.

### Sampling parameters (`parameters.py`)

`PARAMETERS` lists what a chat can set (temperature, top_p, top_k, min_p, presence_penalty, repeat_penalty, seed, num_ctx), each with its Ollama option name, bounds, and whether Ollama's OpenAI-compatible API forwards it (`openai`). Each backend's `parameters` says which ones it sends, and the panel (`partials/parameters.html`) shows only those, with a hint to start with `simplechat native` for the rest.
- `Conversation.parameters` holds only the values the user set; a missing one is left to the model's Modelfile, or else Ollama's default. Whole-number parameters are stored as `int`, because `/v1` decodes `seed` into a Go `int`.
- `POST /c/{cid}/parameters` validates every field with `parse_form` (422 and nothing saved on any error), answers 204, and re-renders nothing, like the system prompt. Fields the backend can't send are ignored.
- `Store.save_parameters()` also remembers them, and `Store.create()` starts new chats with a copy of the last saved ones (in memory only).
- The fields' placeholders show the model's own values (`ModelInfo.defaults`, parsed from `/api/show`'s `parameters` text). app.js fills them in from `#model-defaults` (`partials/model_defaults.html`). The settings route swaps only that element out of band, so switching models keeps unsaved values in the fields.
- app.js's `trackSaving()` handles both the system prompt and the parameters: a field's `defaultValue` is its saved value.

### Ollama backend (`llm.py`)

`ChatBackend` is a Protocol. Routes get it from `app.state` through dependencies, and tests inject `FakeBackend` (`tests/test_routes.py`) or an `httpx2.MockTransport` (`tests/test_llm.py`). `create_app()` is a factory that takes `settings`, `backend` and `store`, picks the backend class from `settings.api`, and creates the `Generations` registry. `run()` builds the app from the parsed settings and passes the app object itself to uvicorn.

There are two backends, chosen at launch:
- `OllamaBackend` (default, `openai`) chats through the OpenAI-compatible API at `{OLLAMA_URL}/v1`. Ollama forwards only temperature, top_p, presence_penalty, frequency_penalty, seed, stop and max_tokens from it, and silently drops any other field, so it sends only `OPENAI_PARAMETERS`.
- `NativeOllamaBackend` (`native`) subclasses it and only replaces `stream_chat`, which uses the native `POST /api/chat` with every parameter in `options`. It takes the same OpenAI-format messages as `build_chat_messages` builds and converts them (`_native_message`): text parts are joined, and image parts' `data:` URLs become plain base64 in `images`. The reply streams as NDJSON (`message.thinking`, `message.content`). Ollama reports failures as an error status with `{"error": ...}`, or as an `{"error": ...}` line partway, and both, like connection errors, become `ChatError`. Thinking is sent as `think`: `false` for `"none"`, the level name otherwise, and omitted for the model's default.

Ollama specifics that the code depends on:
- Thinking levels, capabilities and a model's default parameters come only from the native `POST /api/show`, which is why the setting is the server root rather than the `/v1` URL. `model_info()` reads them in one call: `capabilities` (e.g. `["completion", "vision", "thinking"]`) gives `ModelInfo.vision`, and the `parameters` text (one `name value` per line) gives `ModelInfo.defaults`.
- `/api/show` returns `thinking.values` like `[false, "low", "medium", "high"]`. `false` is mapped to `"none"`, which turns thinking off. On `/v1`, the level is sent as `extra_body={"reasoning_effort": ...}`, because level names are model-defined, and it's omitted for the model's default.
- On `/v1`, thinking text streams in the non-standard `delta.reasoning` field. Either way it is stored in `Message.thinking` and never sent back as history.
- `/v1/models` returns `"data": null` when no model is pulled.
- "Free memory" (`POST /free-memory` → `unload_models()`) lists loaded models with native `GET /api/ps`, then unloads each with `POST /api/generate {"model": ..., "keep_alive": 0}` (no prompt). That frees weights and KV cache together; Ollama has no way to drop only the KV cache. An idle model is gone from `/api/ps` as soon as that request returns (measured on Ollama 0.34), but one still answering another client stays loaded until its reply ends, so `/api/ps` is read again to report those as pending. These calls use a 30 s timeout, because Ollama can answer slowly while loading a model. The route refuses while any reply is generating, and answers every outcome with a 200 status text, since htmx does not swap error responses. Unloading and starting a generation both await, so they are serialized by `Generations.lock`: every route that calls `Generations.start()` must hold it from its last check through `start()`.

### Library versions

These are newer than many references, so check installed sources before assuming APIs:
- **FastAPI:** SSE is built in (`fastapi.sse.EventSourceResponse` / `ServerSentEvent`, with `raw_data` for non-JSON). PEP 695 `type X = Annotated[..., Depends(...)]` aliases work for dependencies.
- **Starlette `TestClient`:** uses `httpx2`, not `httpx`.
- **openai:** its clients are built on `httpx2` too.
- **htmx:** it's 2.x; 4.x is only a pre-release.
