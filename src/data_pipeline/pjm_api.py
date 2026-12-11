"""Client for PJM Data Miner 2's day-ahead hourly LMP feed (da_hrl_lmps).

Docs: Data Miner API Guide (apiportal.pjm.com). Key facts used here:
- Base URL https://api.pjm.com/api/v1/<feed>
- API key sent in the "Ocp-Apim-Subscription-Key" header
- rowCount max 50,000 per request; startRow is one-based
- A date-range filter must span less than 366 days
- format=csv + download=true returns the same CSV layout as the website export
"""

import io
import os
import time
from datetime import date, timedelta

import pandas as pd
import requests

BASE_URL = "https://api.pjm.com/api/v1"
DA_LMP_FEED = "da_hrl_lmps"
WESTERN_HUB_PNODE_ID = 51288
MAX_ROWS_PER_REQUEST = 50_000
MAX_DAYS_PER_REQUEST = 365
API_KEY_ENV_VAR = "PJM_API_KEY"


def _get_api_key(api_key):
    key = api_key or os.environ.get(API_KEY_ENV_VAR)
    if not key:
        raise RuntimeError(
            f"No PJM API key found. Set the {API_KEY_ENV_VAR} environment variable."
        )
    return key


def date_windows(start: date, end: date, max_days: int = MAX_DAYS_PER_REQUEST):
    """Split [start, end] (inclusive) into consecutive windows of at most max_days days."""
    if end < start:
        raise ValueError("end must be on or after start")

    windows = []
    window_start = start
    while window_start <= end:
        window_end = min(window_start + timedelta(days=max_days - 1), end)
        windows.append((window_start, window_end))
        window_start = window_end + timedelta(days=1)
    return windows


def _ept_range(start: date, end: date) -> str:
    return f"{start:%m-%d-%Y} 00:00 to {end:%m-%d-%Y} 23:59"


def fetch_da_lmps(
    start: date,
    end: date,
    pnode_id: int = WESTERN_HUB_PNODE_ID,
    api_key: str = None,
    session=None,
    pause_seconds: float = 1.0,
) -> pd.DataFrame:
    """Download day-ahead hourly LMPs for one pnode between start and end (inclusive, EPT days)."""
    key = _get_api_key(api_key)
    http = session or requests.Session()
    url = f"{BASE_URL}/{DA_LMP_FEED}"
    headers = {"Ocp-Apim-Subscription-Key": key}

    frames = []
    for window_start, window_end in date_windows(start, end):
        start_row = 1
        while True:
            params = {
                "rowCount": MAX_ROWS_PER_REQUEST,
                "startRow": start_row,
                "datetime_beginning_ept": _ept_range(window_start, window_end),
                "pnode_id": pnode_id,
                "row_is_current": "true",
                "sort": "datetime_beginning_ept",
                "order": "asc",
                "format": "csv",
                "download": "true",
            }
            response = http.get(url, headers=headers, params=params, timeout=60)
            response.raise_for_status()

            if not response.text.strip():
                break
            page = pd.read_csv(io.StringIO(response.text))
            frames.append(page)

            if len(page) < MAX_ROWS_PER_REQUEST:
                break
            start_row += MAX_ROWS_PER_REQUEST
            time.sleep(pause_seconds)

        time.sleep(pause_seconds)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
