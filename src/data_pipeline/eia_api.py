"""Client for the EIA Open Data API v2: daily Henry Hub natural gas spot price.

Docs: https://www.eia.gov/opendata/documentation.php. Key facts used here:
- Data requests go to https://api.eia.gov/v2/<route>/data/
- API key is passed as the api_key query parameter
- At most 5,000 rows per JSON response; page with offset/length
- Values are returned as strings; response.total is the full row count

The route and series id below return "Henry Hub Natural Gas Spot Price" in $/MMBTU
(series RNGWHHD, process "Spot Price"). Only trading days are returned: no weekends
or holidays.
"""

import os
import time
from datetime import date

import pandas as pd
import requests

BASE_URL = "https://api.eia.gov/v2"
HENRY_HUB_ROUTE = "natural-gas/pri/fut"
HENRY_HUB_SERIES = "RNGWHHD"
MAX_ROWS_PER_REQUEST = 5_000
API_KEY_ENV_VAR = "EIA_API_KEY"


def _get_api_key(api_key):
    key = api_key or os.environ.get(API_KEY_ENV_VAR)
    if not key:
        raise RuntimeError(
            f"No EIA API key found. Set the {API_KEY_ENV_VAR} environment variable."
        )
    return key


def fetch_henry_hub(
    start: date,
    end: date,
    api_key: str = None,
    session=None,
    pause_seconds: float = 0.5,
) -> pd.DataFrame:
    """Download daily Henry Hub spot prices between start and end (inclusive)."""
    key = _get_api_key(api_key)
    http = session or requests.Session()
    url = f"{BASE_URL}/{HENRY_HUB_ROUTE}/data/"

    rows = []
    offset = 0
    while True:
        params = {
            "api_key": key,
            "frequency": "daily",
            "data[0]": "value",
            "facets[series][]": HENRY_HUB_SERIES,
            "start": f"{start:%Y-%m-%d}",
            "end": f"{end:%Y-%m-%d}",
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": MAX_ROWS_PER_REQUEST,
        }
        response = http.get(url, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()

        if "error" in payload:
            raise RuntimeError(f"EIA API error: {payload['error']}")

        body = payload["response"]
        page = body["data"]
        rows.extend(page)

        offset += len(page)
        if not page or offset >= int(body["total"]):
            break
        time.sleep(pause_seconds)

    return pd.DataFrame(rows)
