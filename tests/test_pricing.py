import json

import pytest

from llmbudget import Price, PriceTable


def test_cost_per_million():
    price = Price(input_per_mtok=3.0, output_per_mtok=15.0)
    assert price.cost(1_000_000, 0) == pytest.approx(3.0)
    assert price.cost(1000, 1000) == pytest.approx(0.018)


def test_cached_rate_defaults_to_input_rate():
    assert Price(2.0, 8.0).cost(0, 0, 1_000_000) == pytest.approx(2.0)
    assert Price(2.0, 8.0, 0.2).cost(0, 0, 1_000_000) == pytest.approx(0.2)


def test_negative_price_rejected():
    with pytest.raises(ValueError):
        Price(-1.0, 1.0)


def test_prefix_lookup_prefers_longest():
    table = PriceTable({"model-a": Price(1, 1), "model-a-mini": Price(0.1, 0.1)})
    assert table.get("model-a-2026") == Price(1, 1)
    assert table.get("model-a-mini-2026") == Price(0.1, 0.1)
    assert "model-a-x" in table
    assert "other" not in table
    assert 5 not in table
    assert len(table) == 2


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        PriceTable().get("nope")


def test_from_json(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps({"_comment": "x", "m": {"input": 1, "output": 2, "cached_input": 0.1}})
    )
    table = PriceTable.from_json(path)
    assert table.get("m") == Price(1.0, 2.0, 0.1)
