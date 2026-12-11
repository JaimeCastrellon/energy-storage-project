from datetime import date

import pytest

from src.data_pipeline import pjm_api
from src.data_pipeline.pjm_api import date_windows


def test_date_windows_split_long_range_without_gaps_or_overlap():

    windows = date_windows(date(2024, 1, 1), date(2025, 12, 31))

    assert windows[0][0] == date(2024, 1, 1)
    assert windows[-1][1] == date(2025, 12, 31)
    for (_, prev_end), (next_start, _) in zip(windows, windows[1:]):
        assert (next_start - prev_end).days == 1
    for window_start, window_end in windows:
        assert (window_end - window_start).days + 1 <= pjm_api.MAX_DAYS_PER_REQUEST


def test_date_windows_single_day():

    assert date_windows(date(2025, 9, 18), date(2025, 9, 18)) == [
        (date(2025, 9, 18), date(2025, 9, 18))
    ]


def test_date_windows_rejects_reversed_range():

    with pytest.raises(ValueError):
        date_windows(date(2025, 9, 18), date(2025, 9, 17))


CSV_HEADER = "datetime_beginning_utc,datetime_beginning_ept,pnode_id,total_lmp_da\n"


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


class FakeSession:
    """Stands in for requests.Session: records each call and returns queued responses."""

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "params": params})
        return FakeResponse(self.texts.pop(0))


def test_fetch_sends_key_header_and_expected_params():

    body = CSV_HEADER + "9/18/2025 4:00:00 AM,9/18/2025 12:00:00 AM,51288,30.5\n"
    session = FakeSession([body])

    df = pjm_api.fetch_da_lmps(
        date(2025, 9, 18), date(2025, 9, 18),
        api_key="test-key", session=session, pause_seconds=0,
    )

    call = session.calls[0]
    assert call["url"] == "https://api.pjm.com/api/v1/da_hrl_lmps"
    assert call["headers"] == {"Ocp-Apim-Subscription-Key": "test-key"}
    assert call["params"]["pnode_id"] == 51288
    assert call["params"]["startRow"] == 1
    assert call["params"]["datetime_beginning_ept"] == "09-18-2025 00:00 to 09-18-2025 23:59"
    assert call["params"]["format"] == "csv"
    assert len(df) == 1
    assert df["total_lmp_da"].iloc[0] == 30.5


def test_fetch_pages_until_short_page(monkeypatch):

    monkeypatch.setattr(pjm_api, "MAX_ROWS_PER_REQUEST", 2)
    row = "9/18/2025 4:00:00 AM,9/18/2025 12:00:00 AM,51288,30.5\n"
    session = FakeSession([CSV_HEADER + row * 2, CSV_HEADER + row])

    df = pjm_api.fetch_da_lmps(
        date(2025, 9, 18), date(2025, 9, 18),
        api_key="test-key", session=session, pause_seconds=0,
    )

    assert [c["params"]["startRow"] for c in session.calls] == [1, 3]
    assert len(df) == 3


def test_fetch_one_request_per_date_window():

    row = "9/18/2025 4:00:00 AM,9/18/2025 12:00:00 AM,51288,30.5\n"
    session = FakeSession([CSV_HEADER + row, CSV_HEADER + row])

    pjm_api.fetch_da_lmps(
        date(2024, 1, 1), date(2024, 12, 31),
        api_key="test-key", session=session, pause_seconds=0,
    )

    assert len(session.calls) == 2


def test_fetch_empty_response_returns_empty_frame():

    session = FakeSession([""])

    df = pjm_api.fetch_da_lmps(
        date(2025, 9, 18), date(2025, 9, 18),
        api_key="test-key", session=session, pause_seconds=0,
    )

    assert df.empty


def test_fetch_waits_between_requests_but_not_before_first(monkeypatch):

    sleeps = []
    monkeypatch.setattr(pjm_api.time, "sleep", sleeps.append)
    row = "9/18/2025 4:00:00 AM,9/18/2025 12:00:00 AM,51288,30.5\n"
    session = FakeSession([CSV_HEADER + row, CSV_HEADER + row])

    pjm_api.fetch_da_lmps(
        date(2024, 1, 1), date(2024, 12, 31), api_key="test-key", session=session,
    )

    assert len(session.calls) == 2
    assert sleeps == [pjm_api.NON_MEMBER_SECONDS_BETWEEN_REQUESTS]


def test_default_pause_keeps_under_six_requests_per_minute():

    assert 60 / pjm_api.NON_MEMBER_SECONDS_BETWEEN_REQUESTS <= 6


def test_fetch_without_key_raises(monkeypatch):

    monkeypatch.delenv("PJM_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="PJM_API_KEY"):
        pjm_api.fetch_da_lmps(date(2025, 9, 18), date(2025, 9, 18), session=FakeSession([]))
