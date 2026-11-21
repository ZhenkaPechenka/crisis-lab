import pandas as pd
import pytest

from crisislab.portfolio import validate

GOOD = {"ticker": "aapl ", "quantity": 10, "entry_price": 200.0, "currency": "usd", "entry_date": "2025-01-02"}


def test_clean_row_has_no_issues():
    out = validate(pd.DataFrame([GOOD]), known_tickers={"AAPL"})
    assert out.loc[0, "ticker"] == "AAPL" and out.loc[0, "issues"] == ""


@pytest.mark.parametrize("field,value,issue", [
    ("quantity", "abc", "quantity not a number"),
    ("entry_price", -1, "bad entry_price"),
    ("currency", "XYZ", "unknown currency"),
    ("entry_date", "not a date", "bad entry_date"),
])
def test_bad_fields_are_flagged(field, value, issue):
    out = validate(pd.DataFrame([{**GOOD, field: value}]))
    assert issue in out.loc[0, "issues"]


def test_duplicates_and_unknown_tickers_flagged_not_dropped():
    out = validate(pd.DataFrame([GOOD, GOOD, {**GOOD, "ticker": "NOPE"}]), known_tickers={"AAPL"})
    assert len(out) == 3
    assert "duplicate ticker" in out.loc[0, "issues"]
    assert "no market data" in out.loc[2, "issues"]


def test_missing_column_raises():
    with pytest.raises(ValueError):
        validate(pd.DataFrame([{"ticker": "AAPL"}]))


