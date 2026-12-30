"""Tests for the data-dictionary cleaner."""

import pandas as pd

from heloc_risk.preprocess import DataDictionaryCleaner

RANGES = {"score": (0, 100), "months": (0, None)}


def make_data() -> pd.DataFrame:
    """Return a small table with two special codes and one impossible value."""
    return pd.DataFrame({"score": [50, -9, 250], "months": [12, -7, 500]})


def test_codes_and_bad_values_become_missing() -> None:
    cleaned = DataDictionaryCleaner(RANGES).fit_transform(make_data())

    assert cleaned["score"].isna().tolist() == [False, True, True]
    assert cleaned["months"].isna().tolist() == [False, True, False]


def test_each_code_gets_a_flag() -> None:
    cleaned = DataDictionaryCleaner(RANGES).fit_transform(make_data())

    assert cleaned["score_is_9"].tolist() == [0, 1, 0]
    assert cleaned["months_is_7"].tolist() == [0, 1, 0]


def test_one_row_gets_the_same_columns_as_training() -> None:
    data = make_data()
    cleaner = DataDictionaryCleaner(RANGES).fit(data)

    one_row = cleaner.transform(data.head(1))

    assert list(one_row.columns) == list(cleaner.transform(data).columns)


def test_input_is_not_changed() -> None:
    data = make_data()

    DataDictionaryCleaner(RANGES).fit_transform(data)

    pd.testing.assert_frame_equal(data, make_data())
