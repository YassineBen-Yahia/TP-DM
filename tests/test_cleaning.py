import pandas as pd

from src.cleaning_nyc_time import parse_hhmm_column


def test_2400_is_midnight_and_marked_for_next_day():
    clock, minutes, was_2400 = parse_hhmm_column(pd.Series([2359, 2400, 0]), "test_time")
    assert clock.tolist() == ["23:59", "00:00", "00:00"]
    assert minutes.tolist() == [1439, 0, 0]
    assert was_2400.tolist() == [False, True, False]
