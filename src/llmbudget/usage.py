"""Read token counts from SDK responses without importing any SDK."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Usage:
    """Token counts for one call. `input_tokens` excludes cached input tokens."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        for name in ("input_tokens", "output_tokens", "cached_input_tokens"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cached_input_tokens


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _int(value: Any) -> int:
    return int(value) if isinstance(value, (int, float)) else 0


def extract_usage(response: Any) -> Usage:
    """Return the `Usage` of a response object or dict.

    Understands these shapes (as objects or plain dicts):

    - Anthropic Messages: ``usage.input_tokens``, ``usage.output_tokens``,
      ``usage.cache_read_input_tokens``, ``usage.cache_creation_input_tokens``
    - OpenAI Chat Completions: ``usage.prompt_tokens``, ``usage.completion_tokens``,
      ``usage.prompt_tokens_details.cached_tokens``
    - OpenAI Responses: ``usage.input_tokens``, ``usage.output_tokens``,
      ``usage.input_tokens_details.cached_tokens``
    """
    usage = _field(response, "usage")
    if usage is None:
        raise ValueError("Response has no 'usage' field")

    # Anthropic: input_tokens excludes cache reads. Cache writes are counted as normal
    # input here, which undercounts providers that charge a premium for them.
    cache_read = _field(usage, "cache_read_input_tokens")
    if cache_read is not None or _field(usage, "cache_creation_input_tokens") is not None:
        return Usage(
            input_tokens=_int(_field(usage, "input_tokens"))
            + _int(_field(usage, "cache_creation_input_tokens")),
            output_tokens=_int(_field(usage, "output_tokens")),
            cached_input_tokens=_int(cache_read),
        )

    # OpenAI: input/prompt tokens include the cached part.
    prompt = _field(usage, "prompt_tokens")
    if prompt is not None:
        cached = _int(_field(_field(usage, "prompt_tokens_details"), "cached_tokens"))
        return Usage(
            input_tokens=_int(prompt) - cached,
            output_tokens=_int(_field(usage, "completion_tokens")),
            cached_input_tokens=cached,
        )

    cached = _int(_field(_field(usage, "input_tokens_details"), "cached_tokens"))
    return Usage(
        input_tokens=_int(_field(usage, "input_tokens")) - cached,
        output_tokens=_int(_field(usage, "output_tokens")),
        cached_input_tokens=cached,
    )
