"""
Abstract base class for LLM providers.
All providers (Claude, Gemini, Ollama) implement this interface.
"""

from __future__ import annotations

import abc
import base64
from dataclasses import dataclass, field
from typing import Any, Optional, Type

from pydantic import BaseModel


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    raw_response: Any = None


class LLMProvider(abc.ABC):
    """Abstract LLM provider interface."""

    name: str
    model: str
    vision_model: str

    @abc.abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[list[bytes]] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        """Generate text completion, optionally with images."""
        ...

    @abc.abstractmethod
    async def generate_structured(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system_prompt: Optional[str] = None,
        images: Optional[list[bytes]] = None,
        temperature: float = 0.1,
    ) -> BaseModel:
        """Generate structured output matching a Pydantic schema."""
        ...

    async def analyze_image(
        self,
        image_data: bytes,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        """Analyze an image with a text prompt."""
        return await self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            images=[image_data],
        )

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """Check if the provider is available."""
        ...

    def _encode_image_base64(self, image_data: bytes) -> str:
        return base64.b64encode(image_data).decode("utf-8")

    def _detect_media_type(self, image_data: bytes) -> str:
        if image_data[:8] == b'\x89PNG\r\n\x1a\n':
            return "image/png"
        if image_data[:2] == b'\xff\xd8':
            return "image/jpeg"
        if image_data[:4] == b'GIF8':
            return "image/gif"
        if image_data[:4] == b'RIFF' and image_data[8:12] == b'WEBP':
            return "image/webp"
        return "image/png"
