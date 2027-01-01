"""Tests for recovering malformed SnappFood CSV rows."""

from persian_sentiment.data import _parse_broken_row


def test_parse_well_formed_row() -> None:
    parsed = _parse_broken_row(["0", "غذا عالی بود", "HAPPY", "0"])
    assert parsed == {"comment": "غذا عالی بود", "label": "HAPPY"}


def test_parse_row_with_comma_in_comment() -> None:
    parsed = _parse_broken_row(["12", "کیفیت خوب بود", " اما دیر رسید", "SAD", "1"])
    assert parsed is not None
    assert parsed["label"] == "SAD"
    assert "کیفیت خوب بود" in parsed["comment"]
    assert "دیر رسید" in parsed["comment"]
