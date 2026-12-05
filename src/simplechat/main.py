"""A ChatGPT-style chat UI for Ollama."""

import argparse
import dataclasses
import socket
from collections.abc import AsyncIterator
from html import escape
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from simplechat.config import APIS, Settings
from simplechat.generation import Generations
from simplechat.llm import (
    ChatBackend,
    LoadedModel,
    NativeOllamaBackend,
    OllamaBackend,
    UnloadError,
)
from simplechat.markdown import render_markdown
from simplechat.parameters import PARAMETERS, parse_form
from simplechat.store import BusyError, Conversation, Image, Message, Store

BASE_DIR = Path(__file__).parent
# Image types that Ollama's vision models read, and limits per message.
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
MAX_IMAGES = 10
MAX_IMAGE_BYTES = 20 * 2**20
# Images live in memory until their chat is deleted, so cap the total.
MAX_STORED_IMAGE_BYTES = 2**30
# A streaming reply is re-rendered as Markdown at most every RENDER_INTERVAL seconds,
# and less often as it grows: at most RENDER_BUDGET characters per second for each
# follower. Rendering takes about 1 ms per KB, so that caps the CPU time and bytes
# a long reply costs per second instead of letting them grow with its length.
RENDER_INTERVAL = 0.1
RENDER_BUDGET = 100_000
templates = Jinja2Templates(directory=BASE_DIR / "templates")
templates.env.trim_blocks = True
templates.env.lstrip_blocks = True
templates.env.filters["markdown"] = render_markdown
router = APIRouter()

# Every route and store-reading dependency is `async def` on purpose: FastAPI runs
# plain `def` ones in a thread pool, but the store is not thread-safe. On the event
# loop, a check such as "is a reply being generated?" and the mutation after it
# cannot interleave with another request, as long as there is no `await` between them.


# --- dependencies ---


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_store(request: Request) -> Store:
    return request.app.state.store


def get_backend(request: Request) -> ChatBackend:
    return request.app.state.backend


def get_generations(request: Request) -> Generations:
    return request.app.state.generations


type SettingsDep = Annotated[Settings, Depends(get_settings)]
type StoreDep = Annotated[Store, Depends(get_store)]
type BackendDep = Annotated[ChatBackend, Depends(get_backend)]
type GenerationsDep = Annotated[Generations, Depends(get_generations)]


async def get_conversation(cid: str, store: StoreDep) -> Conversation:
    if (conversation := store.get(cid)) is None:
        raise HTTPException(404, "Conversation not found")
    return conversation


type ConversationDep = Annotated[Conversation, Depends(get_conversation)]


async def get_message(mid: str, conversation: ConversationDep) -> Message:
    message = conversation.messages.get(mid)
    if message is None or message.role == "root":
        raise HTTPException(404, "Message not found")
    return message


type MessageDep = Annotated[Message, Depends(get_message)]


# --- helpers ---


async def pick_default_model(settings: Settings, backend: ChatBackend) -> str:
    if settings.default_model:
        return settings.default_model
    models = await backend.list_models()
    return models[0] if models else ""


def render_thread(request: Request, conversation: Conversation) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "partials/thread.html", {"conversation": conversation}
    )


async def read_images(uploads: list[UploadFile]) -> list[Image]:
    """Check and read uploaded images. Call before any busy check, since it awaits."""
    # Skip the empty part a browser sends for a file input with nothing selected.
    uploads = [upload for upload in uploads if upload.filename or upload.size]
    if len(uploads) > MAX_IMAGES:
        raise HTTPException(400, f"At most {MAX_IMAGES} images can be sent at once")
    images: list[Image] = []
    for upload in uploads:
        if upload.content_type not in IMAGE_TYPES:
            raise HTTPException(400, "Images must be PNG, JPEG, WebP or GIF")
        # The size is known once the form is parsed, before reading into memory.
        if upload.size is None or upload.size > MAX_IMAGE_BYTES:
            raise HTTPException(413, f"Images must be {MAX_IMAGE_BYTES // 2**20} MB or smaller")
        images.append(Image(data=await upload.read(), media_type=upload.content_type))
    return images


def render_delay(content: str) -> float:
    """Seconds to wait before rendering a streaming reply again (see RENDER_BUDGET)."""
    return max(RENDER_INTERVAL, len(content) / RENDER_BUDGET)


def describe_models(models: list[LoadedModel]) -> str:
    """e.g. "qwen3 (19.7 GB), llama3 (4.2 GB)", with sizes in decimal GB like `ollama ps`."""
    return ", ".join(f"{model.name} ({model.size / 1e9:.1f} GB)" for model in models)


async def ensure_vision(backend: ChatBackend, conversation: Conversation) -> None:
    """Check that the conversation's model can read images.

    Call it last before the mutation. Another request can switch the model while
    this awaits, so a model that changed in the meantime is refused, not trusted.
    """
    model = conversation.model
    if not (await backend.model_info(model)).vision:
        raise HTTPException(400, f"{model or 'This model'} cannot read images")
    if conversation.model != model:
        raise HTTPException(409, "The model was changed while sending; please try again")


# --- pages ---


@router.get("/")
async def index(store: StoreDep, settings: SettingsDep, backend: BackendDep) -> RedirectResponse:
    if conversations := store.recent():
        conversation = conversations[0]
    else:
        conversation = store.create(await pick_default_model(settings, backend))
    return RedirectResponse(f"/c/{conversation.id}", status_code=303)


@router.post("/c")
async def create_conversation(
    store: StoreDep, settings: SettingsDep, backend: BackendDep
) -> RedirectResponse:
    conversation = store.create(await pick_default_model(settings, backend))
    return RedirectResponse(f"/c/{conversation.id}", status_code=303)


@router.get("/c/{cid}", response_class=HTMLResponse)
async def show_conversation(
    request: Request, conversation: ConversationDep, store: StoreDep, backend: BackendDep
) -> HTMLResponse:
    info = await backend.model_info(conversation.model)
    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "conversation": conversation,
            "conversations": store.recent(),
            "models": await backend.list_models(),
            "thinking_options": info.thinking,
            "vision": info.vision,
            "parameters": backend.parameters,
            # Parameters this backend cannot send; the panel says how to get them.
            "native_only": [p for p in PARAMETERS if p not in backend.parameters],
            "model_defaults": info.defaults,
        },
    )


@router.delete("/c/{cid}")
async def delete_conversation(
    request: Request, cid: str, store: StoreDep, current: str = ""
) -> Response:
    store.delete(cid)
    if cid == current:
        return Response(headers={"HX-Redirect": "/"})
    return templates.TemplateResponse(
        request,
        "partials/sidebar.html",
        {"conversations": store.recent(), "current_id": current},
    )


@router.post("/c/{cid}/settings", response_class=HTMLResponse)
async def update_settings(
    request: Request,
    conversation: ConversationDep,
    backend: BackendDep,
    model: Annotated[str, Form()] = "",
    thinking: Annotated[str, Form()] = "",
) -> HTMLResponse:
    """Save the settings and return the thinking picker, whose levels depend on the model.

    The attach button, shown only for vision models, and the model's default
    parameters are swapped in out of band.
    """
    if model:
        conversation.model = model
    info = await backend.model_info(conversation.model)
    options = info.thinking
    # A level picked for the previous model may not exist for this one.
    conversation.thinking = thinking if options and thinking in options.levels else ""
    return templates.TemplateResponse(
        request,
        "partials/model_controls.html",
        {
            "conversation": conversation,
            "thinking_options": options,
            "vision": info.vision,
            "model_defaults": info.defaults,
        },
    )


@router.post("/free-memory", response_class=HTMLResponse)
async def free_memory(backend: BackendDep, generations: GenerationsDep) -> HTMLResponse:
    """Unload every model Ollama has loaded, freeing its weights and KV cache.

    The response is a short status text for the top bar, so every outcome is a
    200: htmx does not swap error responses, and the user should see why.
    """
    # Holding the lock keeps new replies from starting while models are unloaded;
    # a message sent meanwhile waits and then starts normally.
    async with generations.lock:
        if generations.any_running:
            return HTMLResponse("Wait for the reply to finish")
        try:
            result = await backend.unload_models()
        except UnloadError as e:
            return HTMLResponse(escape(str(e)))
    if not result.unloaded and not result.pending:
        return HTMLResponse("No models were loaded")
    parts = []
    if result.unloaded:
        parts.append(f"Unloaded {describe_models(result.unloaded)}.")
    if result.pending:
        # Another client is using them; Ollama unloads them once that reply ends.
        parts.append(f"{describe_models(result.pending)} will unload after its current reply.")
    return HTMLResponse(escape(" ".join(parts)))


@router.post("/c/{cid}/system-prompt", status_code=204)
async def update_system_prompt(
    conversation: ConversationDep, system_prompt: Annotated[str, Form()] = ""
) -> Response:
    """Save the system prompt; an empty one clears it.

    Nothing is re-rendered, so the textarea keeps its focus and cursor. app.js shows
    "Saved" when the request succeeds.
    """
    conversation.system_prompt = system_prompt
    return Response(status_code=204)


@router.post("/c/{cid}/parameters", status_code=204)
async def update_parameters(
    request: Request, conversation: ConversationDep, store: StoreDep, backend: BackendDep
) -> Response:
    """Save the sampling parameters; a blank field leaves its parameter to the model.

    New chats start with these too. Nothing is re-rendered, like the system prompt.
    """
    # The fields are the backend's parameters, so the form is read as a whole.
    form = {key: value for key, value in (await request.form()).items() if isinstance(value, str)}
    try:
        values = parse_form(backend.parameters, form)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    store.save_parameters(conversation, values)
    return Response(status_code=204)


# --- messages ---


@router.post("/c/{cid}/messages", response_class=HTMLResponse)
async def send_message(
    request: Request,
    conversation: ConversationDep,
    store: StoreDep,
    backend: BackendDep,
    generations: GenerationsDep,
    content: Annotated[str, Form()] = "",
    images: Annotated[list[UploadFile] | None, File()] = None,
) -> HTMLResponse:
    # Everything that awaits happens before `send`, which checks for a running reply.
    attached = await read_images(images or [])
    if not content.strip() and not attached:
        raise HTTPException(422, "Message is empty")
    async with generations.lock:
        if attached:
            await ensure_vision(backend, conversation)
            new_bytes = sum(len(image.data) for image in attached)
            if store.image_bytes() + new_bytes > MAX_STORED_IMAGE_BYTES:
                raise HTTPException(413, "Image storage is full; delete some chats to free space")
        try:
            user, reply = conversation.send(content, attached)
        except BusyError as e:
            raise HTTPException(409, str(e)) from e
        generations.start(backend, conversation, reply)
    return templates.TemplateResponse(
        request,
        "partials/turn.html",
        {
            "conversation": conversation,
            "new_messages": [user, reply],
            "conversations": store.recent(),
        },
    )


@router.get("/c/{cid}/messages/{mid}", response_class=HTMLResponse)
async def show_message(
    request: Request, conversation: ConversationDep, message: MessageDep
) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "partials/message.html", {"conversation": conversation, "message": message}
    )


@router.get("/c/{cid}/messages/{mid}/edit", response_class=HTMLResponse)
async def edit_form(
    request: Request, conversation: ConversationDep, message: MessageDep
) -> HTMLResponse:
    if message.role != "user":
        raise HTTPException(400, "Only user messages can be edited")
    return templates.TemplateResponse(
        request, "partials/edit_form.html", {"conversation": conversation, "message": message}
    )


@router.get("/c/{cid}/messages/{mid}/images/{index}")
async def show_image(message: MessageDep, index: int) -> Response:
    if not 0 <= index < len(message.images):
        raise HTTPException(404, "Image not found")
    image = message.images[index]
    # A message's images never change: editing creates a new message.
    return Response(
        image.data,
        media_type=image.media_type,
        headers={
            "Cache-Control": "private, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/c/{cid}/messages/{mid}/edit", response_class=HTMLResponse)
async def edit_message(
    request: Request,
    conversation: ConversationDep,
    message: MessageDep,
    backend: BackendDep,
    generations: GenerationsDep,
    content: Annotated[str, Form()] = "",
    keep: Annotated[list[int] | None, Form()] = None,
) -> HTMLResponse:
    """Add an edited version; `keep` lists the indexes of the images still attached."""
    indexes = sorted(set(keep or []))
    if not all(0 <= i < len(message.images) for i in indexes):
        raise HTTPException(400, "Image not found")
    images = [message.images[i] for i in indexes]
    if not content.strip() and not images:
        raise HTTPException(422, "Message is empty")
    async with generations.lock:
        if images:
            await ensure_vision(backend, conversation)
        try:
            reply = conversation.edit(message.id, content, images)
        except BusyError as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        generations.start(backend, conversation, reply)
    return render_thread(request, conversation)


@router.post("/c/{cid}/messages/{mid}/regenerate", response_class=HTMLResponse)
async def regenerate_message(
    request: Request,
    conversation: ConversationDep,
    message: MessageDep,
    backend: BackendDep,
    generations: GenerationsDep,
) -> HTMLResponse:
    async with generations.lock:
        try:
            reply = conversation.regenerate(message.id)
        except BusyError as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        generations.start(backend, conversation, reply)
    return render_thread(request, conversation)


@router.post("/c/{cid}/stop", status_code=204)
async def stop_reply(conversation: ConversationDep, generations: GenerationsDep) -> None:
    """Stop the reply being generated in this conversation, keeping its text so far.

    Nothing is returned: the reply's stream then sends `done` with the stopped
    message, like any finished reply.
    """
    for message in conversation.messages.values():
        if message.is_busy:
            generations.stop(message.id)


@router.post("/c/{cid}/messages/{mid}/switch", response_class=HTMLResponse)
async def switch_version(
    request: Request,
    conversation: ConversationDep,
    message: MessageDep,
    step: Annotated[int, Form(ge=-1, le=1)],
) -> HTMLResponse:
    try:
        conversation.switch(message.id, step)
    except BusyError as e:
        raise HTTPException(409, str(e)) from e
    return render_thread(request, conversation)


@router.get("/c/{cid}/stream/{mid}", response_class=EventSourceResponse)
async def stream_reply(
    conversation: ConversationDep, message: MessageDep, generations: GenerationsDep
) -> AsyncIterator[ServerSentEvent]:
    """Follow a reply's generation, then send the finished message as `done`.

    Generation runs in the background, started by the route that created the reply.
    Every client (a reconnect, a reload, a second device) replays the chunks from
    the start and then follows along, so `done` is only sent once the reply is
    really finished. A reply that has already finished gets `done` right away.

    Thinking is plain text, so its chunks are appended as they come. The content is
    Markdown, whose meaning can change with later text (a table, a closing fence),
    so each `content` event carries the whole reply so far, rendered, to replace
    the old one.
    """
    if (generation := generations.get(message.id)) is not None:
        content = ""
        async for chunks in generation.follow():
            thinking = "".join(text for kind, text in chunks if kind == "thinking")
            if thinking:
                yield ServerSentEvent(event="thinking", raw_data=escape(thinking))
            if new_content := "".join(text for kind, text in chunks if kind == "content"):
                content += new_content
                yield ServerSentEvent(event="content", raw_data=render_markdown(content))
            # Chunks that arrive meanwhile come as one batch. A finished reply
            # ends the wait, so `done` is not held back.
            await generation.wait_finished(render_delay(content))
    html = templates.get_template("partials/message.html").render(
        conversation=conversation, message=message
    )
    yield ServerSentEvent(event="done", raw_data=html)


# --- app ---


def create_app(
    settings: Settings | None = None,
    backend: ChatBackend | None = None,
    store: Store | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="SimpleChat")
    app.state.settings = settings
    backend_class = NativeOllamaBackend if settings.api == "native" else OllamaBackend
    app.state.backend = backend or backend_class(settings.ollama_url, settings.ollama_api_key)
    app.state.store = store or Store()
    app.state.generations = Generations()
    app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
    app.include_router(router)
    return app


def lan_address() -> str | None:
    """Best-effort guess of this machine's address on the local network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            # No packets are sent; this only asks the OS which interface it would use.
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return None


def parse_args(settings: Settings, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="simplechat", description=__doc__)
    parser.add_argument(
        "api",
        nargs="?",
        choices=APIS,
        default=settings.api,
        help="Ollama API to chat through: openai (OpenAI-compatible) or native, which also "
        "takes top-k, min-p, repeat penalty and context length (default: $OLLAMA_API or "
        "%(default)s)",
    )
    parser.add_argument(
        "--host",
        default=settings.host,
        help="address to bind; 127.0.0.1 keeps it local (default: $HOST or %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.port,
        help="port to listen on (default: $PORT or %(default)s)",
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> None:
    settings = Settings.from_env()
    args = parse_args(settings, argv)
    settings = dataclasses.replace(settings, api=args.api, host=args.host, port=args.port)
    print(f"SimpleChat: http://localhost:{args.port}", flush=True)
    if args.host == "0.0.0.0" and (address := lan_address()):
        print(f"On your local network: http://{address}:{args.port}", flush=True)
    if settings.api == "native":
        print("Chatting through Ollama's native API", flush=True)
    # The app itself, not an import string: it is built from the settings above,
    # and there is a single worker because conversations live in this process.
    uvicorn.run(create_app(settings), host=args.host, port=args.port)
