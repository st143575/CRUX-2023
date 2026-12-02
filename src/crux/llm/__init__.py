"""
Backend-agnostic LLM layer: request/response types, the OpenAI-compatible backend,
a fake client for tests, and the call cache.
"""

from .base import (
    CacheMiss,
    ContentPart,
    EndpointNotAllowed,
    FinishReason,
    ImagePart,
    JsonSchemaFormat,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMRequestRejected,
    LLMResponse,
    LLMUnavailable,
    Message,
    ModelSpec,
    OutputParseError,
    SamplingParams,
    TextPart,
    TokenCounter,
    Usage,
)
from .cache import CachedLLMClient, CacheMode, CacheStats, CallCache, cache_key
from .fake import FAKE_MODEL, FakeLLMClient, UnexpectedRequest
from .openai_compatible import EndpointPolicy, OpenAICompatibleClient, OpenAICompatibleConfig, ServerInfo

__all__ = [
    "CacheMiss", "ContentPart", "EndpointNotAllowed", "FinishReason", "ImagePart", "JsonSchemaFormat",
    "LLMClient", "LLMError", "LLMRequest", "LLMRequestRejected", "LLMResponse", "LLMUnavailable",
    "Message", "ModelSpec", "OutputParseError", "SamplingParams", "TextPart", "TokenCounter", "Usage",
    "CachedLLMClient", "CacheMode", "CacheStats", "CallCache", "cache_key",
    "FAKE_MODEL", "FakeLLMClient", "UnexpectedRequest",
    "EndpointPolicy", "OpenAICompatibleClient", "OpenAICompatibleConfig", "ServerInfo",
]
