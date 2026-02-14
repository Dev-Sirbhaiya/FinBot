"""Tests for src.core.json_utils — robust JSON parsing for LLM responses."""

import pytest
from src.core.json_utils import (
    extract_json_from_text,
    fix_common_json_issues,
    safe_parse_json,
    safe_parse_structured,
    JSONParseError,
)
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# extract_json_from_text
# ---------------------------------------------------------------------------
class TestExtractJson:
    def test_plain_json(self):
        assert extract_json_from_text('{"a": 1}') == '{"a": 1}'

    def test_json_in_markdown_code_block(self):
        text = '```json\n{"key": "value"}\n```'
        assert extract_json_from_text(text) == '{"key": "value"}'

    def test_json_in_generic_code_block(self):
        text = '```\n{"key": "value"}\n```'
        assert extract_json_from_text(text) == '{"key": "value"}'

    def test_json_surrounded_by_text(self):
        text = 'Here is the result:\n{"x": 42}\nDone.'
        result = extract_json_from_text(text)
        assert '"x"' in result

    def test_returns_none_for_no_json(self):
        assert extract_json_from_text("just plain text") is None

    def test_returns_none_for_empty(self):
        assert extract_json_from_text("") is None


# ---------------------------------------------------------------------------
# fix_common_json_issues
# ---------------------------------------------------------------------------
class TestFixCommonJsonIssues:
    def test_trailing_comma_in_object(self):
        bad = '{"a": 1, "b": 2,}'
        fixed = fix_common_json_issues(bad)
        assert fixed.rstrip().endswith("}")
        import json
        parsed = json.loads(fixed)
        assert parsed == {"a": 1, "b": 2}

    def test_trailing_comma_in_array(self):
        bad = '{"items": [1, 2, 3,]}'
        fixed = fix_common_json_issues(bad)
        import json
        parsed = json.loads(fixed)
        assert parsed["items"] == [1, 2, 3]

    def test_single_line_comments_removed(self):
        bad = '{"a": 1 // comment\n}'
        fixed = fix_common_json_issues(bad)
        import json
        parsed = json.loads(fixed)
        assert parsed == {"a": 1}


# ---------------------------------------------------------------------------
# safe_parse_json
# ---------------------------------------------------------------------------
class TestSafeParseJson:
    def test_valid_json(self):
        result = safe_parse_json('{"status": "ok"}')
        assert result == {"status": "ok"}

    def test_json_with_markdown_wrapper(self):
        text = '```json\n{"status": "ok"}\n```'
        result = safe_parse_json(text)
        assert result == {"status": "ok"}

    def test_returns_default_on_failure(self):
        default = {"fallback": True}
        result = safe_parse_json("not json at all", default=default)
        assert result == default

    def test_raises_on_failure_without_default(self):
        with pytest.raises(JSONParseError):
            safe_parse_json("not json at all")

    def test_handles_trailing_comma(self):
        text = '{"a": 1,}'
        result = safe_parse_json(text)
        assert result == {"a": 1}

    def test_handles_empty_string(self):
        default = {"empty": True}
        result = safe_parse_json("", default=default)
        assert result == default


# ---------------------------------------------------------------------------
# safe_parse_structured (Pydantic model)
# ---------------------------------------------------------------------------
class SampleModel(BaseModel):
    name: str
    score: float


class TestSafeParseStructured:
    def test_valid_structured(self):
        text = '{"name": "test", "score": 0.95}'
        result = safe_parse_structured(text, SampleModel)
        assert result.name == "test"
        assert result.score == 0.95

    def test_returns_none_on_invalid(self):
        result = safe_parse_structured("not json", SampleModel)
        assert result is None

    def test_returns_none_on_missing_fields(self):
        result = safe_parse_structured('{"name": "test"}', SampleModel)
        assert result is None
