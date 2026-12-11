import warnings

import pandas as pd

EXPECTED_EMPTY_HUB_COLUMNS = ["voltage", "equipment", "zone"]

PJM_EXPORT_TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def _parse_pjm_utc(values: pd.Series) -> pd.Series:
    """Parse PJM UTC timestamps from the website export format or ISO 8601."""
    try:
        return pd.to_datetime(values, format=PJM_EXPORT_TIME_FORMAT, utc=True)
    except ValueError:
        return pd.to_datetime(values, format="ISO8601", utc=True)


def clean_pjm_lmp_data(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["datetime_beginning_utc"] = _parse_pjm_utc(df["datetime_beginning_utc"])

    df = df.sort_values("datetime_beginning_utc")

    n_dupes = df["datetime_beginning_utc"].duplicated().sum()
    if n_dupes:
        warnings.warn(
            f"Dropping {n_dupes} duplicate UTC timestamp row(s); keeping first occurrence."
        )
    df = df.drop_duplicates(subset=["datetime_beginning_utc"])

    df = df.set_index("datetime_beginning_utc")

    df = df.drop(columns = ["datetime_beginning_ept"], errors = "ignore")

    for col in EXPECTED_EMPTY_HUB_COLUMNS:
        if col in df.columns and df[col].isna().all():
            df = df.drop(columns = col)

    return df


def clean_henry_hub(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw EIA rows into a daily price table indexed by trade date.

    Output has one column, henry_hub_usd_mmbtu. Rows with no price are dropped.
    """
    out = pd.DataFrame({
        "date": pd.to_datetime(df["period"], format="%Y-%m-%d"),
        "henry_hub_usd_mmbtu": pd.to_numeric(df["value"], errors="coerce"),
    })

    out = out.dropna(subset=["henry_hub_usd_mmbtu"])
    out = out.sort_values("date").drop_duplicates(subset=["date"])

    return out.set_index("date")