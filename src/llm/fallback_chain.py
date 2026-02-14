"""
LLM Fallback Chain - Tries providers in order: Claude -> Gemini -> Ollama.
Automatically falls back on API errors, rate limits, or timeouts.
"""

from __future__ import annotations

import logging
from typing import Optional, Type

from pydantic import BaseModel

from config.settings import LLMProvider as LLMProviderEnum, get_llm_settings
from .provider import LLMProvider, LLMResponse
from .claude_provider import ClaudeProvider
from .gemini_provider import GeminiProvider
from .ollama_provider import OllamaProvider

logger = logging.getLogger(__name__)


class AllProvidersFailedError(Exception):
    """Raised when all LLM providers in the chain have failed."""
    pass


class FallbackLLM:
    """
    LLM with automatic fallback chain.
    Tries providers in order until one succeeds.
    """

    def __init__(self, providers: Optional[list[LLMProvider]] = None):
        if providers:
            self.providers = providers
        else:
            self.providers = self._build_default_chain()

    def _build_default_chain(self) -> list[LLMProvider]:
        settings = get_llm_settings()
        providers: list[LLMProvider] = []

        for provider_name in settings.fallback_chain:
            if provider_name == LLMProviderEnum.CLAUDE and settings.anthropic_api_key:
                providers.append(ClaudeProvider(
                    api_key=settings.anthropic_api_key,
                    model=settings.claude_model,
                    vision_model=settings.claude_vision_model,
                    max_tokens=settings.claude_max_tokens,
                ))
            elif provider_name == LLMProviderEnum.GEMINI and settings.google_api_key:
                providers.append(GeminiProvider(
                    api_key=settings.google_api_key,
                    model=settings.gemini_model,
                    vision_model=settings.gemini_vision_model,
                    max_tokens=settings.gemini_max_tokens,
                ))
            elif provider_name == LLMProviderEnum.OLLAMA:
                providers.append(OllamaProvider(
                    base_url=settings.ollama_base_url,
                    model=settings.ollama_model,
                    vision_model=settings.ollama_vision_model,
                    timeout=settings.ollama_timeout,
                ))

        if not providers:
            logger.warning("No LLM providers configured. Adding Ollama as default.")
            providers.append(OllamaProvider())

        return providers

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[list[bytes]] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        errors = []

        for provider in self.providers:
            try:
                logger.debug(f"Trying LLM provider: {provider.name}")
                result = await provider.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    images=images,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                )
                logger.info(f"LLM response from {provider.name} ({result.model})")

                # Archive the response for reproducibility
                try:
                    from src.core.response_archive import get_response_archive
                    get_response_archive().store(
                        provider=f"llm:{provider.name}",
                        query=prompt[:200],
                        response={
                            "text": result.text[:500],
                            "model": result.model,
                            "usage": result.usage,
                        },
                        params={
                            "temperature": temperature,
                            "max_tokens": max_tokens,
                            "has_images": bool(images),
                        },
                    )
                except Exception as e:
                    logger.debug(f"Archive write failed (best-effort): {e}")

                return result
            except Exception as e:
                error_msg = f"{provider.name} failed: {type(e).__name__}: {e}"
                logger.warning(error_msg)
                errors.append(error_msg)
                continue

        raise AllProvidersFailedError(
            f"All LLM providers failed. Errors:\n" + "\n".join(errors)
        )

    async def generate_structured(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system_prompt: Optional[str] = None,
        images: Optional[list[bytes]] = None,
        temperature: float = 0.1,
    ) -> BaseModel:
        errors = []

        for provider in self.providers:
            try:
                logger.debug(f"Trying structured generation with: {provider.name}")
                result = await provider.generate_structured(
                    prompt=prompt,
                    schema=schema,
                    system_prompt=system_prompt,
                    images=images,
                    temperature=temperature,
                )
                logger.info(f"Structured response from {provider.name}")
                return result
            except Exception as e:
                error_msg = f"{provider.name} structured generation failed: {type(e).__name__}: {e}"
                logger.warning(error_msg)
                errors.append(error_msg)
                continue

        raise AllProvidersFailedError(
            f"All providers failed for structured generation:\n" + "\n".join(errors)
        )

    async def analyze_image(
        self,
        image_data: bytes,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse:
        return await self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            images=[image_data],
        )

    async def health_check(self) -> dict[str, bool]:
        results = {}
        for provider in self.providers:
            results[provider.name] = await provider.health_check()
        return results

    @property
    def provider_names(self) -> list[str]:
        return [p.name for p in self.providers]

    async def close(self):
        """Close all providers that support cleanup."""
        for provider in self.providers:
            close_fn = getattr(provider, "close", None)
            if callable(close_fn):
                try:
                    await close_fn()
                except Exception:
                    pass
