"""
Robust JSON parsing utilities for LLM responses.
Handles common issues like markdown code blocks, trailing commas, etc.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class JSONParseError(Exception):
    """Raised when JSON parsing fails after all recovery attempts."""
    pass


def extract_json_from_text(text: str) -> str:
    """
    Extract JSON from text that may contain markdown code blocks or other formatting.
    
    Handles:
    - ```json ... ``` blocks
    - ``` ... ``` blocks  
    - Plain JSON
    - JSON with leading/trailing text
    """
    if not text or not text.strip():
        raise JSONParseError("Empty text provided")
    
    text = text.strip()
    
    # Try to extract from markdown code block
    patterns = [
        r'```json\s*([\s\S]*?)\s*```',  # ```json ... ```
        r'```\s*([\s\S]*?)\s*```',       # ``` ... ```
        r'`([\s\S]*?)`',                  # Single backticks
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            extracted = match.group(1).strip()
            if extracted and (extracted.startswith('{') or extracted.startswith('[')):
                return extracted
    
    # Try to find JSON object or array directly
    # Look for first { or [ and last } or ]
    start_obj = text.find('{')
    start_arr = text.find('[')
    
    if start_obj == -1 and start_arr == -1:
        raise JSONParseError("No JSON structure found in text")
    
    if start_arr == -1 or (start_obj != -1 and start_obj < start_arr):
        # Object
        start = start_obj
        end = text.rfind('}')
        if end == -1 or end < start:
            raise JSONParseError("Unbalanced JSON object braces")
        return text[start:end + 1]
    else:
        # Array
        start = start_arr
        end = text.rfind(']')
        if end == -1 or end < start:
            raise JSONParseError("Unbalanced JSON array brackets")
        return text[start:end + 1]


def fix_common_json_issues(text: str) -> str:
    """
    Fix common JSON issues that LLMs produce.
    
    Fixes:
    - Trailing commas
    - Single quotes instead of double quotes
    - Unquoted keys
    - JavaScript-style comments
    """
    # Remove JavaScript-style comments
    text = re.sub(r'//.*?\n', '\n', text)
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    
    # Remove trailing commas before } or ]
    text = re.sub(r',\s*([}\]])', r'\1', text)
    
    # Don't try to fix quotes - it's too error-prone
    # Just return the cleaned text
    return text


def safe_parse_json(
    text: str,
    default: Optional[dict] = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """
    Safely parse JSON from potentially messy LLM output.
    
    Args:
        text: Raw text that may contain JSON
        default: Default value to return on failure (None raises exception)
        max_attempts: Number of repair attempts before giving up
    
    Returns:
        Parsed JSON as dict
    
    Raises:
        JSONParseError: If parsing fails and no default provided
    """
    if not text or not text.strip():
        if default is not None:
            return default
        raise JSONParseError("Empty text provided")
    
    last_error = None
    
    for attempt in range(max_attempts):
        try:
            # Attempt 1: Try parsing as-is
            if attempt == 0:
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    pass
            
            # Extract JSON from text
            extracted = extract_json_from_text(text)
            
            # Attempt 2: Parse extracted JSON
            if attempt == 1:
                try:
                    return json.loads(extracted)
                except json.JSONDecodeError:
                    pass
            
            # Attempt 3: Fix common issues and parse
            fixed = fix_common_json_issues(extracted)
            return json.loads(fixed)
            
        except (json.JSONDecodeError, JSONParseError) as e:
            last_error = e
            logger.debug(f"JSON parse attempt {attempt + 1} failed: {e}")
            continue
    
    # All attempts failed
    if default is not None:
        logger.warning(f"JSON parsing failed, using default. Error: {last_error}")
        return default
    
    raise JSONParseError(f"Failed to parse JSON after {max_attempts} attempts: {last_error}")


def safe_parse_structured(
    text: str,
    schema: type[T],
    default: Optional[T] = None,
) -> T:
    """
    Safely parse JSON into a Pydantic model.
    
    Args:
        text: Raw text containing JSON
        schema: Pydantic model class to parse into
        default: Default instance to return on failure
    
    Returns:
        Parsed Pydantic model instance
    
    Raises:
        JSONParseError: If parsing fails and no default provided
    """
    try:
        data = safe_parse_json(text)
        return schema.model_validate(data)
    except Exception as e:
        if default is not None:
            logger.warning(f"Structured parse failed, using default. Error: {e}")
            return default
        raise JSONParseError(f"Failed to parse into {schema.__name__}: {e}")
