import pandas as pd
import pytest
from src.data_pipeline.cleaning import clean_henry_hub, clean_pjm_lmp_data

def test_dst_fallback_hour_not_lost():

    raw = pd.DataFrame({
        "datetime_beginning_utc": ["11/2/2025 5:00:00 AM", "11/2/2025 6:00:00 AM"],
        "datetime_beginning_ept": ["11/2/2025 1:00:00 AM", "11/2/2025 1:00:00 AM"],
        "total_lmp_da": [44.15, 39.914945],
    })

    cleaned = clean_pjm_lmp_data(raw)

    assert len(cleaned) == 2


def test_empty_hub_columns_dropped_but_populated_kept():

    raw = pd.DataFrame({
        "datetime_beginning_utc": ["11/2/2025 5:00:00 AM", "11/2/2025 6:00:00 AM"],
        "datetime_beginning_ept": ["11/2/2025 1:00:00 AM", "11/2/2025 1:00:00 AM"],
        "voltage": [None, None],
        "equipment": [None, None],
        "zone": ["WEST", "WEST"],
        "total_lmp_da": [44.15, 39.914945],
    })

    cleaned = clean_pjm_lmp_data(raw)

    assert "voltage" not in cleaned.columns
    assert "equipment" not in cleaned.columns
    assert "datetime_beginning_ept" not in cleaned.columns
    assert "zone" in cleaned.columns


def test_input_dataframe_not_mutated():

    raw = pd.DataFrame({
        "datetime_beginning_utc": ["11/2/2025 6:00:00 AM", "11/2/2025 5:00:00 AM"],
        "datetime_beginning_ept": ["11/2/2025 1:00:00 AM", "11/2/2025 1:00:00 AM"],
        "total_lmp_da": [39.914945, 44.15],
    })
    original = raw.copy()

    clean_pjm_lmp_data(raw)

    pd.testing.assert_frame_equal(raw, original)


def test_index_is_sorted_utc():

    raw = pd.DataFrame({
        "datetime_beginning_utc": ["11/2/2025 6:00:00 AM", "11/2/2025 5:00:00 AM"],
        "total_lmp_da": [39.914945, 44.15],
    })

    cleaned = clean_pjm_lmp_data(raw)

    assert str(cleaned.index.tz) == "UTC"
    assert cleaned.index.is_monotonic_increasing
    assert cleaned["total_lmp_da"].tolist() == [44.15, 39.914945]


def test_duplicate_utc_rows_dropped_with_warning():

    raw = pd.DataFrame({
        "datetime_beginning_utc": ["11/2/2025 5:00:00 AM", "11/2/2025 5:00:00 AM"],
        "total_lmp_da": [44.15, 44.15],
    })

    with pytest.warns(UserWarning, match="duplicate"):
        cleaned = clean_pjm_lmp_data(raw)

    assert len(cleaned) == 1


def test_iso_and_export_formats_parse_to_same_index():

    export = pd.DataFrame({
        "datetime_beginning_utc": ["11/2/2025 5:00:00 AM", "11/2/2025 6:00:00 PM"],
        "total_lmp_da": [44.15, 39.914945],
    })
    iso = pd.DataFrame({
        "datetime_beginning_utc": ["2025-11-02T05:00:00", "2025-11-02T18:00:00"],
        "total_lmp_da": [44.15, 39.914945],
    })

    pd.testing.assert_frame_equal(clean_pjm_lmp_data(iso), clean_pjm_lmp_data(export))


def test_unparseable_timestamp_raises():

    raw = pd.DataFrame({
        "datetime_beginning_utc": ["not a date"],
        "total_lmp_da": [44.15],
    })

    with pytest.raises(ValueError):
        clean_pjm_lmp_data(raw)


def test_henry_hub_cleaned_to_sorted_numeric_daily_prices():

    raw = pd.DataFrame({
        "period": ["2025-09-19", "2025-09-18", "2025-09-18", "2025-09-22"],
        "series": ["RNGWHHD"] * 4,
        "value": ["3.05", "3.12", "3.12", None],
    })

    cleaned = clean_henry_hub(raw)

    assert list(cleaned.columns) == ["henry_hub_usd_mmbtu"]
    assert cleaned.index.tolist() == [pd.Timestamp("2025-09-18"), pd.Timestamp("2025-09-19")]
    assert cleaned["henry_hub_usd_mmbtu"].tolist() == [3.12, 3.05]
