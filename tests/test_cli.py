import dataclasses

import pytest

from simplechat.config import Settings
from simplechat.llm import NativeOllamaBackend, OllamaBackend
from simplechat.main import create_app, parse_args

SETTINGS = Settings(
    ollama_url="http://unused",
    ollama_api_key="unused",
    default_model="",
    host="0.0.0.0",
    port=8000,
)


def test_defaults_come_from_settings() -> None:
    args = parse_args(SETTINGS, [])
    assert (args.host, args.port, args.api) == ("0.0.0.0", 8000, "openai")
    assert parse_args(dataclasses.replace(SETTINGS, api="native"), []).api == "native"


def test_flags_override_settings() -> None:
    args = parse_args(SETTINGS, ["--port", "8123", "--host", "127.0.0.1"])
    assert (args.host, args.port) == ("127.0.0.1", 8123)


def test_native_api_from_the_command_line() -> None:
    args = parse_args(SETTINGS, ["native", "--port", "8123"])
    assert (args.api, args.port) == ("native", 8123)
    assert parse_args(dataclasses.replace(SETTINGS, api="native"), ["openai"]).api == "openai"


def test_unknown_api_is_refused() -> None:
    with pytest.raises(SystemExit):
        parse_args(SETTINGS, ["v2"])


def test_api_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_API", "native")
    assert Settings.from_env().api == "native"
    monkeypatch.setenv("OLLAMA_API", "v2")
    with pytest.raises(ValueError, match="OLLAMA_API must be one of openai, native"):
        Settings.from_env()


def test_app_chats_through_the_chosen_api() -> None:
    assert type(create_app(SETTINGS).state.backend) is OllamaBackend
    native = create_app(dataclasses.replace(SETTINGS, api="native"))
    assert type(native.state.backend) is NativeOllamaBackend
