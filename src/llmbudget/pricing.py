"""Model prices, supplied by the user.

Prices change often, so llmbudget ships no built-in price list. You register
the prices you pay, in US dollars per million tokens, and keep them in your
own config.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PER_MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    """Price of one model in US dollars per million tokens."""

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None

    def __post_init__(self) -> None:
        for name in ("input_per_mtok", "output_per_mtok", "cached_input_per_mtok"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must not be negative, got {value}")

    def cost(self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
        """Cost in dollars. `input_tokens` excludes `cached_input_tokens`."""
        cached_rate = (
            self.cached_input_per_mtok
            if self.cached_input_per_mtok is not None
            else self.input_per_mtok
        )
        return (
            input_tokens * self.input_per_mtok
            + output_tokens * self.output_per_mtok
            + cached_input_tokens * cached_rate
        ) / _PER_MILLION


class PriceTable:
    """A lookup from model name to `Price`.

    Lookup is exact first, then by the longest registered prefix, so a price
    registered for ``"claude-sonnet-5-5"`` also covers dated variants such as
    ``"claude-sonnet-5-5-20261001"``.
    """

    def __init__(self, prices: Mapping[str, Price] | None = None) -> None:
        self._prices: dict[str, Price] = dict(prices or {})

    def set(self, model: str, price: Price) -> None:
        self._prices[model] = price

    def get(self, model: str) -> Price:
        if model in self._prices:
            return self._prices[model]
        matches = [name for name in self._prices if model.startswith(name)]
        if not matches:
            raise KeyError(f"No price registered for model {model!r}")
        return self._prices[max(matches, key=len)]

    def __contains__(self, model: object) -> bool:
        if not isinstance(model, str):
            return False
        try:
            self.get(model)
        except KeyError:
            return False
        return True

    def __len__(self) -> int:
        return len(self._prices)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PriceTable:
        """Build from ``{"model": {"input": 3.0, "output": 15.0, "cached_input": 0.3}}``.

        Keys starting with ``_`` (such as ``"_comment"``) are ignored.
        """
        table = cls()
        for model, entry in data.items():
            if model.startswith("_"):
                continue
            table.set(
                model,
                Price(
                    input_per_mtok=float(entry["input"]),
                    output_per_mtok=float(entry["output"]),
                    cached_input_per_mtok=(
                        float(entry["cached_input"]) if "cached_input" in entry else None
                    ),
                ),
            )
        return table

    @classmethod
    def from_json(cls, path: str | Path) -> PriceTable:
        with Path(path).open(encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
