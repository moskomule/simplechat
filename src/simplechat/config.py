import os
from dataclasses import dataclass
from typing import Literal, cast

# Which Ollama API chat goes through: the OpenAI-compatible one under /v1, or the
# native /api/chat, which also takes parameters such as top_k.
type Api = Literal["openai", "native"]
APIS: tuple[Api, ...] = ("openai", "native")


@dataclass(frozen=True, slots=True)
class Settings:
    ollama_url: str
    ollama_api_key: str
    default_model: str
    host: str
    port: int
    api: Api = "openai"

    @classmethod
    def from_env(cls) -> Settings:
        api = os.environ.get("OLLAMA_API", "openai")
        if api not in APIS:
            raise ValueError(f"OLLAMA_API must be one of {', '.join(APIS)}, not {api!r}")
        return cls(
            ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            # Ollama ignores the key, but the OpenAI client requires one.
            ollama_api_key=os.environ.get("OLLAMA_API_KEY", "ollama"),
            default_model=os.environ.get("DEFAULT_MODEL", ""),
            host=os.environ.get("HOST", "0.0.0.0"),
            port=int(os.environ.get("PORT", "8000")),
            api=cast(Api, api),
        )
