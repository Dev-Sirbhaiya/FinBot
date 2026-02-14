"""Tests for the API analysis routes — ticker validation and error handling."""

import pytest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from fastapi import FastAPI

from src.api.routes.analysis import router, validate_ticker, TICKER_PATTERN
from fastapi import HTTPException


class TestTickerValidation:
    def test_valid_simple_ticker(self):
        assert validate_ticker("AAPL") == "AAPL"

    def test_valid_lowercase_normalized(self):
        assert validate_ticker("aapl") == "AAPL"

    def test_valid_ticker_with_dot(self):
        assert validate_ticker("BRK.B") == "BRK.B"

    def test_valid_ticker_with_dash(self):
        assert validate_ticker("BRK-A") == "BRK-A"

    def test_valid_ticker_with_dollar(self):
        assert validate_ticker("$SPX") == "$SPX"

    def test_invalid_ticker_too_long(self):
        with pytest.raises(HTTPException) as exc_info:
            validate_ticker("TOOLONGX")
        assert exc_info.value.status_code == 400

    def test_invalid_ticker_numbers(self):
        with pytest.raises(HTTPException):
            validate_ticker("123")

    def test_invalid_ticker_special_chars(self):
        with pytest.raises(HTTPException):
            validate_ticker("AA@L")

    def test_invalid_empty(self):
        with pytest.raises(HTTPException):
            validate_ticker("")

    def test_whitespace_stripped(self):
        assert validate_ticker("  NVDA  ") == "NVDA"


class TestTickerPattern:
    """Validate the regex pattern directly."""

    @pytest.mark.parametrize(
        "ticker",
        ["A", "AA", "AAPL", "NVDA", "BRK.B", "BRK-A", "$SPX", "$VIX"],
    )
    def test_valid_tickers(self, ticker):
        assert TICKER_PATTERN.match(ticker) is not None

    @pytest.mark.parametrize(
        "ticker",
        ["", "123", "TOOLONGG", "A@B", "A B", "A..B", "AAPL.XYZ"],
    )
    def test_invalid_tickers(self, ticker):
        assert TICKER_PATTERN.match(ticker) is None
