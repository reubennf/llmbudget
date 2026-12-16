# llmbudget

[![CI](https://github.com/reubennf/llmbudget/actions/workflows/ci.yml/badge.svg)](https://github.com/reubennf/llmbudget/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Track the token usage and dollar cost of LLM API calls, and stop a script before it overspends.

```text
Stopped after 4 calls: Budget exceeded: spent $0.0636 of $0.0500
model                             calls         in        out     cost $
my-large-model                        4      15200       1200     0.0636
total $0.0636 of $0.0500
```

## Why

Batch jobs, evals and agent loops can make hundreds of LLM calls. One bug in a loop can burn through real money before you notice. `llmbudget` gives you a hard spending limit and a per-model cost report, with no dependencies and no SDK lock-in.

## Features

- **Hard limits:** raise `BudgetExceeded` as soon as spend goes over the limit, and refuse to start a tracked call once the limit is reached.
- **Pre-flight checks:** `can_afford()` estimates the worst-case cost of a call before you send it.
- **Works with any SDK:** reads token usage from Anthropic and OpenAI responses (objects or plain dicts) without importing either.
- **Prompt caching aware:** cached input tokens are counted separately and can have their own price.
- **Nested budgets:** give one step of a pipeline its own limit with `budget.scope()`.
- **Reports:** per-model summary, plain-text report and CSV export.
- **Thread safe**, fully typed, zero dependencies.

## Install

```bash
pip install llmbudget        # or: uv add llmbudget
```

## Quickstart

```python
from anthropic import Anthropic
from llmbudget import Budget, Price, PriceTable

# Prices change often, so you supply them (US dollars per million tokens).
prices = PriceTable({"claude-haiku-5-5": Price(input_per_mtok=1.0, output_per_mtok=5.0)})
budget = Budget(prices, limit=2.00)

client = Anthropic()

@budget.track("claude-haiku-5-5", tag="summarize")
def summarize(text: str):
    return client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=500,
        messages=[{"role": "user", "content": f"Summarize:\n\n{text}"}],
    )

for doc in documents:
    summarize(doc)          # raises BudgetExceeded once $2.00 is spent

print(budget.report())
```

The price numbers above are placeholders. Copy current prices from your provider's pricing page, or keep them in a JSON file and load it with `PriceTable.from_json("prices.json")` (see [examples/prices.example.json](examples/prices.example.json)).

### Without the decorator

```python
response = client.chat.completions.create(model="gpt-model", messages=messages)
budget.record_response("gpt-model", response, tag="classify")
```

### Check before you send

```python
if not budget.can_afford("claude-haiku-5-5", input_tokens=12_000, max_output_tokens=1_000):
    skip_or_use_a_cheaper_model()
```

### A separate limit for one step

```python
with budget.scope(limit=0.25) as step:
    for chunk in chunks:
        step.record_response("claude-haiku-5-5", call_model(chunk))
# The step's spend now also counts toward the outer budget.
```

## How costs are counted

| SDK response shape | Input | Cached input | Output |
| --- | --- | --- | --- |
| Anthropic Messages | `input_tokens` + `cache_creation_input_tokens` | `cache_read_input_tokens` | `output_tokens` |
| OpenAI Chat Completions | `prompt_tokens` minus cached | `prompt_tokens_details.cached_tokens` | `completion_tokens` |
| OpenAI Responses | `input_tokens` minus cached | `input_tokens_details.cached_tokens` | `output_tokens` |

Model lookup is exact first, then the longest registered prefix, so a price for `claude-haiku-5-5` also covers dated variants.

## Design decisions

- **No built-in price list.** Hard-coded prices go stale within months and would silently give wrong numbers.
- **A call that goes over the limit is still recorded.** The money is already spent, so the report should show it.
- **No SDK imports.** Usage is read by field name, so the library works with any SDK version and with raw HTTP responses parsed to dicts.

## Known limits

- Cache writes are billed at the normal input rate. Some providers charge a premium for them, so costs with heavy cache writes are slightly undercounted.
- Streaming responses: record the final message (which carries the usage) rather than individual chunks.
- Async functions are not yet supported by `@track`; use `record_response` for now.

## Development

```bash
uv sync
uv run pytest            # tests with coverage
uv run ruff check .      # lint
uv run mypy              # strict type check
uv run python examples/demo.py
```

## License

MIT
