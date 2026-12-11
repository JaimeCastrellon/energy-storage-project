from datetime import date

import pandas as pd

from src.data_pipeline.fetch import run


def fake_pjm_fetch(start, end):
    return pd.DataFrame({
        "datetime_beginning_utc": ["9/18/2025 4:00:00 AM", "9/18/2025 5:00:00 AM"],
        "datetime_beginning_ept": ["9/18/2025 12:00:00 AM", "9/18/2025 1:00:00 AM"],
        "total_lmp_da": [30.5, 28.25],
    })


def fake_eia_fetch(start, end):
    return pd.DataFrame({
        "period": ["2025-09-18", "2025-09-19"],
        "value": ["3.12", "3.05"],
    })


def test_run_writes_raw_csv_and_processed_parquet(tmp_path):

    outputs = run(
        date(2025, 9, 18), date(2025, 9, 19),
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed",
        pjm_fetch=fake_pjm_fetch, eia_fetch=fake_eia_fetch,
    )

    pjm_raw, pjm_processed = outputs["pjm"]
    eia_raw, eia_processed = outputs["eia"]

    assert pjm_raw.name == "pjm_western_hub_da_2025-09-18_to_2025-09-19.csv"
    assert eia_processed.name == "henry_hub_daily_2025-09-18_to_2025-09-19.parquet"

    pd.testing.assert_frame_equal(pd.read_csv(pjm_raw), fake_pjm_fetch(None, None))
    assert len(pd.read_parquet(pjm_processed)) == 2
    assert pd.read_parquet(eia_processed)["henry_hub_usd_mmbtu"].tolist() == [3.12, 3.05]
    assert eia_raw.exists()


def test_run_only_requested_source(tmp_path):

    def fail_eia_fetch(start, end):
        raise AssertionError("EIA should not be called")

    outputs = run(
        date(2025, 9, 18), date(2025, 9, 19), sources=("pjm",),
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed",
        pjm_fetch=fake_pjm_fetch, eia_fetch=fail_eia_fetch,
    )

    assert list(outputs) == ["pjm"]
