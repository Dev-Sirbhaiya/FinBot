"""
Claude (Anthropic) LLM provider implementation.
Primary provider with best multimodal capabilities.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional, Type

import anthropic
from pydantic import BaseModel

from .provider import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        vision_model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 4096,
    ):
        self.model = model
        self.vision_model = vision_model
        self.max_tokens = max_tokens
        self.client = anthropic.AsyncAnthropic(api_key=api_key)

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[list[bytes]] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        content = []
        model = self.model

        if images:
            model = self.vision_model
            for img in images:
                media_type = self._detect_media_type(img)
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": self._encode_image_base64(img),
                    },
                })

        content.append({"type": "text", "text": prompt})

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": content}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = await self.client.messages.create(**kwargs)

        if not response.content:
            raise RuntimeError("Claude returned empty content")

        return LLMResponse(
            text=response.content[0].text,
            provider=self.name,
            model=model,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            raw_response=response,
        )

    async def generate_structured(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system_prompt: Optional[str] = None,
        images: Optional[list[bytes]] = None,
        temperature: float = 0.1,
    ) -> BaseModel:
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        structured_prompt = (
            f"{prompt}\n\n"
            f"Respond with valid JSON matching this schema:\n{schema_json}\n\n"
            f"Return ONLY the JSON, no other text."
        )

        response = await self.generate(
            prompt=structured_prompt,
            system_prompt=system_prompt,
            images=images,
            temperature=temperature,
        )

        text = response.text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        return schema.model_validate_json(text)

    async def health_check(self) -> bool:
        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=10,
                messages=[{"role": "user", "content": "ping"}],
            )
            return bool(response.content)
        except Exception as e:
            logger.warning(f"Claude health check failed: {e}")
            return False
