"""Run with: uv run python examples/demo.py (no API key needed, responses are faked)."""

from pathlib import Path

from llmbudget import Budget, BudgetExceeded, PriceTable

prices = PriceTable.from_json(Path(__file__).with_name("prices.example.json"))
budget = Budget(prices, limit=0.05)


@budget.track("my-large-model", tag="summarize")
def summarize(text: str) -> dict:
    # Stand-in for client.messages.create(...) or client.chat.completions.create(...)
    return {"usage": {"input_tokens": len(text) * 4, "output_tokens": 300}}


try:
    for _ in range(20):
        summarize("some long document " * 50)
except BudgetExceeded as err:
    print(f"Stopped after {len(budget.records)} calls: {err}")

print(budget.report())
