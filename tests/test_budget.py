import threading

import pytest

from llmbudget import Budget, BudgetExceeded, Price, PriceTable, Usage

PRICES = PriceTable({"big": Price(10.0, 50.0), "small": Price(1.0, 5.0)})


def test_tracks_spend_and_remaining():
    b = Budget(PRICES, limit=1.0)
    b.record("small", Usage(100_000, 20_000))
    assert b.spent == pytest.approx(0.2)
    assert b.remaining == pytest.approx(0.8)


def test_raises_when_over_but_still_records():
    b = Budget(PRICES, limit=0.5)
    with pytest.raises(BudgetExceeded) as err:
        b.record("big", Usage(100_000, 0))
    assert err.value.spent == pytest.approx(1.0)
    assert len(b.records) == 1


def test_no_limit_only_tracks():
    b = Budget(PRICES)
    b.record("big", Usage(1_000_000, 1_000_000))
    assert b.remaining is None
    assert b.can_afford("big", 10**9, 10**9)


def test_negative_limit_rejected():
    with pytest.raises(ValueError):
        Budget(PRICES, limit=-1)


def test_can_afford_uses_worst_case():
    b = Budget(PRICES, limit=0.1)
    assert b.can_afford("small", 50_000, 10_000)
    assert not b.can_afford("small", 50_000, 20_000)


def test_track_decorator():
    b = Budget(PRICES, limit=1.0)

    @b.track("small", tag="summarize")
    def call():
        """Doc."""
        return {"usage": {"input_tokens": 1000, "output_tokens": 100}}

    call()
    assert call.__name__ == "call"
    assert b.records[0].tag == "summarize"
    assert b.spent == pytest.approx(0.0015)


def test_track_blocks_when_already_spent():
    b = Budget(PRICES, limit=0.0)
    calls = []

    @b.track("small")
    def call():
        calls.append(1)
        return {"usage": {"input_tokens": 1, "output_tokens": 1}}

    with pytest.raises(BudgetExceeded):
        call()
    assert calls == []


def test_scope_counts_toward_parent():
    b = Budget(PRICES, limit=1.0)
    with b.scope(0.5) as child:
        child.record("small", Usage(100_000, 0))
    assert b.spent == pytest.approx(0.1)


def test_scope_limit_enforced():
    b = Budget(PRICES)
    with pytest.raises(BudgetExceeded), b.scope(0.05) as child:
        child.record("small", Usage(100_000, 0))
    assert b.spent == pytest.approx(0.1)


def test_scope_pushes_parent_over():
    b = Budget(PRICES, limit=0.05)
    with pytest.raises(BudgetExceeded), b.scope(1.0) as child:
        child.record("small", Usage(100_000, 0))


def test_summary_report_csv():
    b = Budget(PRICES, limit=10)
    b.record("small", Usage(1000, 100))
    b.record("small", Usage(1000, 100, 500))
    b.record("big", Usage(10, 10))
    s = b.summary()
    assert s["small"].calls == 2
    assert s["small"].cached_input_tokens == 500
    report = b.report()
    assert "small" in report and "of $10.0000" in report
    csv_text = b.to_csv()
    assert csv_text.splitlines()[0].startswith("model,")
    assert len(csv_text.strip().splitlines()) == 4


def test_thread_safe():
    b = Budget(PRICES)

    def work():
        for _ in range(200):
            b.record("small", Usage(1, 1))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(b.records) == 1600
