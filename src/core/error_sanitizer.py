"""
Error Sanitizer - Sanitize error messages to prevent information leakage.

Used by the API routes and orchestrator to strip file paths,
credentials, and internal details before sending to clients.
"""

from __future__ import annotations

import re


# Common patterns that should be redacted
_PATH_PATTERN_WIN = re.compile(r'[A-Z]:\\[^\s"\']+', re.IGNORECASE)
_PATH_PATTERN_UNIX = re.compile(r'/(?:home|usr|var|tmp|opt|etc|srv|mnt|app|root)[^\s"\']*')
_CREDENTIAL_PATTERN = re.compile(
    r'(key|token|secret|password|api_key|apikey|auth|bearer|access_token|refresh_token|conn(?:ection)?_str(?:ing)?)[=:\s]+\S+',
    re.IGNORECASE,
)
_TRACEBACK_PATTERN = re.compile(
    r'Traceback \(most recent call last\):.+?(?=\n\n|\Z)',
    re.DOTALL,
)
_MODULE_PATH_PATTERN = re.compile(r'(?:File\s+)?"[^"]+\.py",\s+line\s+\d+')
_DOCKER_ENV_PATTERN = re.compile(
    r'(POSTGRES_|REDIS_|DATABASE_|DB_|QDRANT_|OPENAI_|ANTHROPIC_|GOOGLE_|OLLAMA_)[A-Z_]+=\S+',
    re.IGNORECASE,
)
_CONNECTION_STRING_PATTERN = re.compile(
    r'(?:postgres(?:ql)?|redis|mysql|mongodb|amqp)://[^\s"\']+',
    re.IGNORECASE,
)

# Maximum length for sanitized error messages
MAX_ERROR_LENGTH = 200


def sanitize_error_message(error: str, max_length: int = MAX_ERROR_LENGTH) -> str:
    """
    Remove sensitive information from error messages before sending to clients.

    Strips:
    - Windows and Unix file paths
    - API keys, tokens, passwords
    - Full tracebacks
    - Python module paths with line numbers

    Args:
        error: Raw error message.
        max_length: Maximum length of the returned message.

    Returns:
        Sanitized error string safe for client consumption.
    """
    if not error:
        return "An internal error occurred"

    error = str(error)

    # Remove full tracebacks
    error = _TRACEBACK_PATTERN.sub("[internal error]", error)

    # Remove Python file/line references
    error = _MODULE_PATH_PATTERN.sub("[internal]", error)

    # Remove file paths
    error = _PATH_PATTERN_WIN.sub("[path]", error)
    error = _PATH_PATTERN_UNIX.sub("[path]", error)

    # Remove credentials
    error = _CREDENTIAL_PATTERN.sub(r"\1=[redacted]", error)

    # Remove Docker environment variables
    error = _DOCKER_ENV_PATTERN.sub("[env_var]", error)

    # Remove connection strings
    error = _CONNECTION_STRING_PATTERN.sub("[connection_string]", error)

    # Collapse whitespace
    error = re.sub(r'\s+', ' ', error).strip()

    # Truncate
    if len(error) > max_length:
        error = error[:max_length] + "..."

    return error
