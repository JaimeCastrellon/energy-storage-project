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
