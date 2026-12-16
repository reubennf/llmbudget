"""Record LLM calls and enforce a dollar limit."""

from __future__ import annotations

import csv
import functools
import io
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, ParamSpec, TypeVar

from .pricing import PriceTable
from .usage import Usage, extract_usage

P = ParamSpec("P")
R = TypeVar("R")


class BudgetExceeded(RuntimeError):
    """Raised when recorded spend goes over the budget's limit."""

    def __init__(self, spent: float, limit: float) -> None:
        super().__init__(f"Budget exceeded: spent ${spent:.4f} of ${limit:.4f}")
        self.spent = spent
        self.limit = limit


@dataclass(frozen=True)
class Record:
    """One recorded call."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost: float
    tag: str | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class ModelSummary:
    calls: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost: float


class Budget:
    """Tracks spend across calls and raises `BudgetExceeded` past `limit`.

    Thread safe. With ``limit=None`` it only tracks.
    """

    def __init__(self, prices: PriceTable, limit: float | None = None) -> None:
        if limit is not None and limit < 0:
            raise ValueError("limit must not be negative")
        self.prices = prices
        self.limit = limit
        self._records: list[Record] = []
        self._lock = threading.Lock()

    @property
    def spent(self) -> float:
        with self._lock:
            return sum(r.cost for r in self._records)

    @property
    def remaining(self) -> float | None:
        return None if self.limit is None else max(self.limit - self.spent, 0.0)

    @property
    def records(self) -> list[Record]:
        with self._lock:
            return list(self._records)

    def estimate(self, model: str, input_tokens: int, max_output_tokens: int) -> float:
        """Worst-case cost of a call, for checking before you send it."""
        return self.prices.get(model).cost(input_tokens, max_output_tokens)

    def can_afford(self, model: str, input_tokens: int, max_output_tokens: int) -> bool:
        if self.limit is None:
            return True
        return self.spent + self.estimate(model, input_tokens, max_output_tokens) <= self.limit

    def record(self, model: str, usage: Usage, tag: str | None = None) -> Record:
        """Record a finished call. Raises `BudgetExceeded` if spend is now over the limit.

        The call is recorded even when it pushes spend over the limit, because
        the money is already spent.
        """
        cost = self.prices.get(model).cost(
            usage.input_tokens, usage.output_tokens, usage.cached_input_tokens
        )
        rec = Record(
            model=model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cost=cost,
            tag=tag,
        )
        with self._lock:
            self._records.append(rec)
            spent = sum(r.cost for r in self._records)
        if self.limit is not None and spent > self.limit:
            raise BudgetExceeded(spent, self.limit)
        return rec

    def record_response(self, model: str, response: Any, tag: str | None = None) -> Record:
        """Record a call from an Anthropic or OpenAI SDK response (or an equivalent dict)."""
        return self.record(model, extract_usage(response), tag=tag)

    def track(
        self, model: str, tag: str | None = None
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """Decorator: record the usage of whatever response the function returns."""

        def decorator(func: Callable[P, R]) -> Callable[P, R]:
            @functools.wraps(func)
            def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                if self.limit is not None and self.spent >= self.limit:
                    raise BudgetExceeded(self.spent, self.limit)
                result = func(*args, **kwargs)
                self.record_response(model, result, tag=tag)
                return result

            return wrapper

        return decorator

    @contextmanager
    def scope(self, limit: float) -> Iterator[Budget]:
        """A child budget with its own limit; its spend also counts toward this one."""
        child = Budget(self.prices, limit=limit)
        try:
            yield child
        finally:
            with self._lock:
                self._records.extend(child.records)
            spent = self.spent
            if self.limit is not None and spent > self.limit:
                raise BudgetExceeded(spent, self.limit)

    def summary(self) -> dict[str, ModelSummary]:
        """Totals per model."""
        out: dict[str, ModelSummary] = {}
        for r in self.records:
            prev = out.get(r.model, ModelSummary(0, 0, 0, 0, 0.0))
            out[r.model] = ModelSummary(
                calls=prev.calls + 1,
                input_tokens=prev.input_tokens + r.input_tokens,
                output_tokens=prev.output_tokens + r.output_tokens,
                cached_input_tokens=prev.cached_input_tokens + r.cached_input_tokens,
                cost=prev.cost + r.cost,
            )
        return out

    def to_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=[f for f in Record.__dataclass_fields__])
        writer.writeheader()
        for r in self.records:
            writer.writerow(asdict(r))
        return buf.getvalue()

    def report(self) -> str:
        """A plain-text table of spend per model."""
        lines = [f"{'model':<32} {'calls':>6} {'in':>10} {'out':>10} {'cost $':>10}"]
        for model, s in sorted(self.summary().items()):
            lines.append(
                f"{model:<32} {s.calls:>6} {s.input_tokens + s.cached_input_tokens:>10} "
                f"{s.output_tokens:>10} {s.cost:>10.4f}"
            )
        total = f"total ${self.spent:.4f}"
        if self.limit is not None:
            total += f" of ${self.limit:.4f}"
        lines.append(total)
        return "\n".join(lines)
