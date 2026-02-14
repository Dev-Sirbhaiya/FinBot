"""Tests for src.core.error_sanitizer — error message sanitization."""

from src.core.error_sanitizer import sanitize_error_message


class TestSanitizeErrorMessage:
    def test_removes_windows_paths(self):
        error = "FileNotFoundError: C:\\Users\\admin\\project\\secret.py not found"
        sanitized = sanitize_error_message(error)
        assert "C:\\" not in sanitized
        assert "[path]" in sanitized

    def test_removes_unix_paths(self):
        error = "Error in /home/user/.config/secret.conf"
        sanitized = sanitize_error_message(error)
        assert "/home/" not in sanitized
        assert "[path]" in sanitized

    def test_redacts_api_keys(self):
        error = "AuthError: api_key=sk-abc123xyz"
        sanitized = sanitize_error_message(error)
        assert "sk-abc123xyz" not in sanitized
        assert "[redacted]" in sanitized

    def test_redacts_passwords(self):
        error = "Connection failed: password=super_secret_pw"
        sanitized = sanitize_error_message(error)
        assert "super_secret_pw" not in sanitized

    def test_truncates_long_messages(self):
        error = "x" * 500
        sanitized = sanitize_error_message(error)
        assert len(sanitized) <= 203  # 200 + "..."

    def test_handles_empty_string(self):
        result = sanitize_error_message("")
        assert result == "An internal error occurred"

    def test_handles_none_like_input(self):
        result = sanitize_error_message("")
        assert isinstance(result, str)

    def test_removes_tracebacks(self):
        error = (
            "Traceback (most recent call last):\n"
            '  File "/app/main.py", line 42\n'
            "    raise ValueError()\n"
            "ValueError: bad"
        )
        sanitized = sanitize_error_message(error)
        assert "Traceback" not in sanitized

    def test_removes_python_file_references(self):
        error = 'Error at File "src/module.py", line 42 in function'
        sanitized = sanitize_error_message(error)
        assert 'File "src/module.py"' not in sanitized

    def test_preserves_safe_message(self):
        error = "Analysis timed out after 120s"
        sanitized = sanitize_error_message(error)
        assert sanitized == error
