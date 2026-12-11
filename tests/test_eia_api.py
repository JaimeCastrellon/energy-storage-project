from datetime import date

import pytest

from src.data_pipeline import eia_api


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    """Stands in for requests.Session: records each call and returns queued payloads."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params})
        return FakeResponse(self.payloads.pop(0))


def _payload(periods, total):
    data = [
        {"period": p, "series": "RNGWHHD", "value": "3.12", "units": "$/MMBTU"}
        for p in periods
    ]
    return {"response": {"total": str(total), "data": data}}


def test_fetch_sends_key_and_expected_params():

    session = FakeSession([_payload(["2025-09-18"], total=1)])

    df = eia_api.fetch_henry_hub(
        date(2025, 9, 18), date(2025, 9, 18),
        api_key="test-key", session=session, pause_seconds=0,
    )

    call = session.calls[0]
    assert call["url"] == "https://api.eia.gov/v2/natural-gas/pri/fut/data/"
    assert call["params"]["api_key"] == "test-key"
    assert call["params"]["frequency"] == "daily"
    assert call["params"]["facets[series][]"] == "RNGWHHD"
    assert call["params"]["start"] == "2025-09-18"
    assert call["params"]["offset"] == 0
    assert df["period"].tolist() == ["2025-09-18"]


def test_fetch_pages_with_offset_until_total(monkeypatch):

    monkeypatch.setattr(eia_api, "MAX_ROWS_PER_REQUEST", 2)
    session = FakeSession([
        _payload(["2025-09-18", "2025-09-19"], total=3),
        _payload(["2025-09-22"], total=3),
    ])

    df = eia_api.fetch_henry_hub(
        date(2025, 9, 18), date(2025, 9, 22),
        api_key="test-key", session=session, pause_seconds=0,
    )

    assert [c["params"]["offset"] for c in session.calls] == [0, 2]
    assert len(df) == 3


def test_fetch_raises_on_api_error_payload():

    session = FakeSession([{"error": "invalid api_key"}])

    with pytest.raises(RuntimeError, match="invalid api_key"):
        eia_api.fetch_henry_hub(
            date(2025, 9, 18), date(2025, 9, 18),
            api_key="bad-key", session=session, pause_seconds=0,
        )


def test_fetch_without_key_raises(monkeypatch):

    monkeypatch.delenv("EIA_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="EIA_API_KEY"):
        eia_api.fetch_henry_hub(date(2025, 9, 18), date(2025, 9, 18), session=FakeSession([]))
