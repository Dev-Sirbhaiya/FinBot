"""
Google Gemini LLM provider implementation.
First fallback provider with strong multimodal capabilities.
"""

from __future__ import annotations

import io
import json
import logging
import threading
from typing import Any, Optional, Type

from pydantic import BaseModel

from .provider import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    name = "gemini"
    _configure_lock = threading.Lock()

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        vision_model: str = "gemini-2.0-flash",
        max_tokens: int = 4096,
    ):
        import google.generativeai as genai

        self.model = model
        self.vision_model = vision_model
        self.max_tokens = max_tokens
        self._api_key = api_key
        # Configure per-instance instead of global genai.configure()
        # to avoid process-wide state mutation with multiple API keys.
        self._genai = genai
        self._client = genai.configure(api_key=api_key)

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[list[bytes]] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        from PIL import Image

        model_name = self.vision_model if images else self.model
        model = self._genai.GenerativeModel(
            model_name=model_name,
            system_instruction=system_prompt if system_prompt else None,
        )

        generation_config = self._genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens or self.max_tokens,
        )

        parts = []
        opened_images = []
        if images:
            for img_data in images:
                img = Image.open(io.BytesIO(img_data))
                opened_images.append(img)
                parts.append(img)

        parts.append(prompt)

        try:
            response = await model.generate_content_async(
                parts,
                generation_config=generation_config,
            )
        finally:
            # H18: Close PIL Image objects to release file handles
            for img in opened_images:
                try:
                    img.close()
                except Exception:
                    pass

        # H17: Guard against safety filter blocking the response
        try:
            response_text = response.text
        except ValueError:
            # Safety filter blocked: response has no text
            block_reason = getattr(
                getattr(response, "prompt_feedback", None), "block_reason", "UNKNOWN"
            )
            raise RuntimeError(
                f"Gemini response blocked by safety filter (reason: {block_reason})"
            )

        return LLMResponse(
            text=response_text,
            provider=self.name,
            model=model_name,
            usage={
                "input_tokens": getattr(response.usage_metadata, "prompt_token_count", 0),
                "output_tokens": getattr(response.usage_metadata, "candidates_token_count", 0),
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
            model = self._genai.GenerativeModel(self.model)
            response = await model.generate_content_async("ping")
            return bool(response.text)
        except Exception as e:
            logger.warning(f"Gemini health check failed: {e}")
            return False
