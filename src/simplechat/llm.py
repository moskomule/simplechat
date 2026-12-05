"""Talk to Ollama.

Chat goes through the OpenAI-compatible API by default (`OllamaBackend`), or
through the native `/api/chat` (`NativeOllamaBackend`), which also takes the
parameters the OpenAI-compatible API drops, such as top_k. Thinking levels,
capabilities such as vision and a model's default parameters are only listed by
Ollama's native `/api/show`, and loaded models can only be listed and unloaded
natively, so those calls use the native API either way.
"""

import json
import time
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx2
from openai import AsyncOpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from simplechat.parameters import OPENAI_PARAMETERS, PARAMETERS, Parameter

MODEL_CACHE_SECONDS = 30.0
# Ollama can answer slowly while it loads a model, so unloading waits longer than
# the 5 s default before giving up.
UNLOAD_TIMEOUT_SECONDS = 30.0
# The OpenAI client's default: a model can take a while to load before it answers.
CHAT_TIMEOUT = httpx2.Timeout(600, connect=5)

# Passed as `reasoning_effort` to turn thinking off.
THINKING_OFF = "none"

type ChunkKind = Literal["thinking", "content"]

# A generator, not just an iterator: stopping a reply closes it with `aclose()`,
# and that is what closes the connection so the model stops generating.
type ChatStream = AsyncGenerator[tuple[ChunkKind, str]]


@dataclass(frozen=True, slots=True)
class ThinkingOptions:
    """Thinking levels a model accepts, e.g. ["none", "low", "medium", "high"]."""

    levels: list[str]
    default: str | None


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """What a model supports: thinking levels (None if it cannot think) and images.

    `defaults` holds the parameter values its Modelfile sets, as Ollama writes
    them, e.g. {"top_k": "20"}.
    """

    thinking: ThinkingOptions | None = None
    vision: bool = False
    defaults: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """A model Ollama holds in memory, with its size in bytes (weights and KV cache)."""

    name: str
    size: int


@dataclass(frozen=True, slots=True)
class UnloadResult:
    """Models unloaded now, and ones that unload once their current reply finishes."""

    unloaded: list[LoadedModel]
    pending: list[LoadedModel]


class UnloadError(Exception):
    """Unloading failed; the message says why, in words fit for the user."""


class ChatError(Exception):
    """Generating a reply failed; the message says why, in words fit for the user."""


class ChatBackend(Protocol):
    # The sampling parameters this backend can send, in the order the UI lists them.
    parameters: tuple[Parameter, ...]

    async def list_models(self) -> list[str]: ...

    async def model_info(self, model: str) -> ModelInfo: ...

    async def unload_models(self) -> UnloadResult: ...

    def stream_chat(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        thinking: str = "",
        parameters: Mapping[str, int | float] | None = None,
    ) -> ChatStream: ...


class OllamaBackend:
    """Chats through Ollama's OpenAI-compatible API."""

    # Ollama's OpenAI-compatible API drops any other parameter without a word.
    parameters = OPENAI_PARAMETERS

    def __init__(
        self, url: str, api_key: str, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        self._native = httpx2.AsyncClient(base_url=url, transport=transport)
        self._client = AsyncOpenAI(
            base_url=f"{url}/v1",
            api_key=api_key,
            http_client=httpx2.AsyncClient(transport=transport) if transport else None,
        )
        self._models: list[str] = []
        self._models_fetched_at = 0.0

    async def list_models(self) -> list[str]:
        """Return available model names, or an empty list if Ollama is unreachable."""
        if time.monotonic() - self._models_fetched_at < MODEL_CACHE_SECONDS:
            return self._models
        try:
            page = await self._client.models.list()
        except OpenAIError:
            return []
        # Ollama answers `"data": null` rather than `[]` when no model is pulled.
        self._models = sorted(model.id for model in page.data or [])
        self._models_fetched_at = time.monotonic()
        return self._models

    async def model_info(self, model: str) -> ModelInfo:
        """Return what the model supports; nothing if it is unknown or Ollama errors."""
        if not model:
            return ModelInfo()
        try:
            response = await self._native.post("/api/show", json={"model": model})
            response.raise_for_status()
        except httpx2.HTTPError:
            return ModelInfo()
        info = response.json()
        # e.g. ["completion", "vision", "tools", "thinking"]
        capabilities = info.get("capabilities") or []
        return ModelInfo(
            thinking=_thinking_options(info) if "thinking" in capabilities else None,
            vision="vision" in capabilities,
            defaults=_parameter_defaults(info),
        )

    async def unload_models(self) -> UnloadResult:
        """Unload every model Ollama has in memory.

        A request with `keep_alive: 0` and no prompt unloads a model. An idle model
        is gone by the time that request returns, but one still answering another
        client stays loaded until its reply finishes, so the loaded models are
        listed again afterwards to tell the two apart.
        """
        try:
            loaded = await self._loaded_models()
            for model in loaded:
                unload = await self._native.post(
                    "/api/generate",
                    json={"model": model.name, "keep_alive": 0},
                    timeout=UNLOAD_TIMEOUT_SECONDS,
                )
                unload.raise_for_status()
            still_loaded = {model.name for model in await self._loaded_models()}
        except httpx2.TimeoutException as e:
            raise UnloadError("Ollama did not answer in time; it may be loading a model") from e
        except httpx2.HTTPError as e:
            raise UnloadError("Could not reach Ollama") from e
        return UnloadResult(
            unloaded=[model for model in loaded if model.name not in still_loaded],
            pending=[model for model in loaded if model.name in still_loaded],
        )

    async def _loaded_models(self) -> list[LoadedModel]:
        response = await self._native.get("/api/ps", timeout=UNLOAD_TIMEOUT_SECONDS)
        response.raise_for_status()
        return [
            LoadedModel(name=model["name"], size=model.get("size", 0))
            for model in response.json().get("models") or []
        ]

    async def stream_chat(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        thinking: str = "",
        parameters: Mapping[str, int | float] | None = None,
    ) -> ChatStream:
        """Yield ("thinking", text) and ("content", text) chunks as they arrive.

        `thinking` is a level from `model_info`; empty means the model's default.
        `parameters` maps names in `self.parameters` to values; a missing one is
        left to the model. Closing this generator early (a stopped reply) closes
        the connection, which makes Ollama stop generating.
        """
        parameters = parameters or {}
        stream = await self._client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            # Sent raw because level names are model-defined and may fall outside
            # the SDK's `reasoning_effort` literal type.
            extra_body={"reasoning_effort": thinking} if thinking else None,
            # Each name, e.g. top_p, is also the SDK's argument for it.
            **{p.name: parameters[p.name] for p in self.parameters if p.name in parameters},
        )
        async with stream:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                # Ollama streams thinking in a non-standard `reasoning` field.
                if reasoning := getattr(delta, "reasoning", None):
                    yield "thinking", reasoning
                if delta.content:
                    yield "content", delta.content


class NativeOllamaBackend(OllamaBackend):
    """Chats through Ollama's native `/api/chat`, which takes every parameter.

    Everything else (listing models, model info, unloading) is as in OllamaBackend.
    """

    parameters = PARAMETERS

    async def stream_chat(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        thinking: str = "",
        parameters: Mapping[str, int | float] | None = None,
    ) -> ChatStream:
        """Like `OllamaBackend.stream_chat`, but raises ChatError when Ollama fails.

        Ollama streams one JSON object per line, or an `{"error": ...}` line if
        generating fails partway.
        """
        body: dict[str, Any] = {
            "model": model,
            "messages": [_native_message(message) for message in messages],
            "stream": True,
            "options": dict(parameters or {}),
        }
        if thinking:
            body["think"] = False if thinking == THINKING_OFF else thinking
        try:
            async with self._native.stream(
                "POST", "/api/chat", json=body, timeout=CHAT_TIMEOUT
            ) as response:
                if response.is_error:
                    await response.aread()
                    raise ChatError(_error_message(response))
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise ChatError(chunk["error"])
                    message = chunk.get("message") or {}
                    if reasoning := message.get("thinking"):
                        yield "thinking", reasoning
                    if content := message.get("content"):
                        yield "content", content
        except httpx2.TimeoutException as e:
            raise ChatError("Ollama did not answer in time") from e
        except httpx2.HTTPError as e:
            raise ChatError("Could not reach Ollama") from e


def _native_message(message: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a message in the OpenAI format into Ollama's native one.

    Text parts are joined into `content`, and image parts, which hold `data:` URLs,
    become the base64 strings in `images`.
    """
    content = message["content"]
    if isinstance(content, str):
        return {"role": message["role"], "content": content}
    return {
        "role": message["role"],
        "content": "".join(part["text"] for part in content if part["type"] == "text"),
        "images": [
            part["image_url"]["url"].partition(",")[2]
            for part in content
            if part["type"] == "image_url"
        ],
    }


def _error_message(response: httpx2.Response) -> str:
    """Ollama's own message, e.g. "model 'x' not found", or else the HTTP status."""
    try:
        return response.json()["error"]
    except ValueError, KeyError, TypeError:
        return f"Ollama answered {response.status_code} {response.reason_phrase}"


def _parameter_defaults(info: dict[str, Any]) -> dict[str, str]:
    # One parameter per line, e.g. "top_k                          20". Only the
    # ones a chat can set are kept; `stop` may appear on several lines.
    names = {parameter.name for parameter in PARAMETERS}
    defaults = {}
    for line in (info.get("parameters") or "").splitlines():
        match line.split():
            case [name, value] if name in names:
                defaults[name] = value
    return defaults


def _thinking_options(info: dict[str, Any]) -> ThinkingOptions:
    # e.g. {"values": [false, "low", "medium", "high"], "default": "medium"}.
    # `false` means thinking can be turned off. `true` (on/off-only models) is
    # left out, since leaving the level at the default already turns it on.
    spec = info.get("thinking") or {}
    levels = [_level_name(v) for v in spec.get("values", [False]) if v is not True]
    default = spec.get("default")
    return ThinkingOptions(
        levels=levels,
        default=_level_name(default) if isinstance(default, str | bool) else None,
    )


def _level_name(value: str | bool) -> str:
    if value is False:
        return THINKING_OFF
    if value is True:
        return "on"
    return value
