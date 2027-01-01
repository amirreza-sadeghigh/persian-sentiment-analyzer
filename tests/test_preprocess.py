"""Tests for Persian normalization."""

from persian_sentiment.preprocess import normalize_persian


def test_arabic_letters_are_mapped_to_persian() -> None:
    assert "ی" in normalize_persian("خيلي")
    assert "ک" in normalize_persian("كتاب")
    assert "ي" not in normalize_persian("خيلي")
    assert "ك" not in normalize_persian("كتاب")


def test_whitespace_and_empty_input() -> None:
    assert normalize_persian("  سلام   دنیا  ") == "سلام دنیا"
    assert normalize_persian("") == ""
    assert normalize_persian("   ") == ""


def test_urls_are_removed() -> None:
    text = normalize_persian("عالی بود https://example.com خیلی خوب")
    assert "http" not in text
    assert "عالی" in text
