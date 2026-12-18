"""LLM factory, failover chain, and retry classification.

Supports OpenAI (default: gpt-4.1-mini -> gpt-4o-mini) and Gemini via langchain,
with structured-output helpers and per-attempt timeout/failover.
"""
from __future__ import annotations

import asyncio
import logging
from functools import lru_cache
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_RETRYABLE_MARKERS = (
    "rate limit",
    "429",
    "timeout",
    "timed out",
    "connection",
    "502",
    "503",
    "504",
    "overloaded",
    "prefilling",
    "does not support model prefilling",
)


def _is_retryable(exc: Exception) -> bool:
    """Return True for transient network/provider errors or prefilling incompatibilities."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _RETRYABLE_MARKERS)


@lru_cache(maxsize=8)
def _cached_model(name: str, provider: str, temperature: float) -> BaseChatModel:
    if provider == "gemini" or name.startswith("gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=name,
            google_api_key=settings.google_api_key,
            temperature=temperature,
            timeout=settings.llm_call_timeout_seconds,
        )

    return ChatOpenAI(
        model=name,
        api_key=settings.openai_api_key,
        temperature=temperature,
        timeout=settings.llm_call_timeout_seconds,
    )


def build_chat_model(model_name: str | None = None, *, temperature: float = 0.2) -> BaseChatModel:
    """Instantiate or reuse a cached chat model for the configured provider."""
    name = (model_name or settings.llm_model).strip()
    provider = (settings.llm_provider or "openai").strip().lower()
    return _cached_model(name, provider, temperature)


async def invoke_structured(
    messages: list,
    schema: type[T],
    *,
    temperature: float = 0.1,
) -> T:
    """Call the LLM failover chain and parse output into a Pydantic schema."""
    last_err: Exception | None = None
    for model_name in settings.llm_model_list:
        try:
            llm = build_chat_model(model_name, temperature=temperature).with_structured_output(schema)
            return await asyncio.wait_for(
                llm.ainvoke(messages),
                timeout=settings.llm_call_timeout_seconds,
            )
        except Exception as exc:
            last_err = exc
            logger.warning("LLM structured call failed on %s: %s", model_name, exc)
            if not _is_retryable(exc):
                # Still try next fallback model if available, otherwise raise
                continue
    raise last_err or RuntimeError("No LLM models configured")


async def invoke_text(
    messages: list,
    *,
    temperature: float = 0.2,
    tools: list[Any] | None = None,
) -> Any:
    """Call the LLM failover chain for free-text or tool-calling responses."""
    last_err: Exception | None = None
    for model_name in settings.llm_model_list:
        try:
            llm: Any = build_chat_model(model_name, temperature=temperature)
            if tools:
                llm = llm.bind_tools(tools)
            return await asyncio.wait_for(
                llm.ainvoke(messages),
                timeout=settings.llm_call_timeout_seconds,
            )
        except Exception as exc:
            last_err = exc
            logger.warning("LLM text call failed on %s: %s", model_name, exc)
            continue
    raise last_err or RuntimeError("No LLM models configured")
