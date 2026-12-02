"""
Backend-agnostic types and protocols for calling LLMs.

Nothing in this module performs I/O. The llm/ package does not depend on domain/:
it knows about messages, JSON schemas and sampling parameters, not about claims or KBs,
so that Task 1 and Task 2 can share it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from enum import StrEnum
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated, Any, Literal, Protocol, runtime_checkable


class Frozen(BaseModel):
    """
    Bytes (ImagePart.data) are written to and read from JSON as base64, so that
    requests and responses survive a round trip through the call cache.
    """
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def canonical_json(obj: Any) -> str:
    """
    Serialize a JSON-compatible object deterministically: 
    sorted keys, no whitespace, non-ASCII kept as is, NaN/Infinity rejected. 
    Equal objects always give equal strings.
    """
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


###############################################################################
#                                  Exceptions                                 #
###############################################################################

class LLMError(Exception):
    """Base class of all errors raised by the llm/ package."""


class EndpointNotAllowed(LLMError):
    """The configured server address is not on the allowed list."""


class LLMUnavailable(LLMError):
    """The server could not be reached or kept failing after all retries (timeouts, 5xx, 429)."""


class LLMRequestRejected(LLMError):
    """The server, or the client before sending, rejected the request (4xx, e.g. context too long). Not retried."""


class CacheMiss(LLMError):
    """A replay-only cache has no response for this request."""


class OutputParseError(LLMError):
    """The response text is not valid JSON, or was truncated."""


###############################################################################
#                              Model specification                            #
###############################################################################

class ModelSpec(Frozen):
    """
    Identity of a served model, read from configs/cfe/models/<model>.yaml.

    Attributes:
        served_name:        The model's name as exposed by the server (vLLM --served-model-name).
        weights_sha256:     SHA-256 over the model snapshot (weights, tokenizer and chat template),
                            computed offline by scripts/hash_weights.py. The same name may hide different weights.
        max_model_length:   The maximum total sequence length that a single request can use,
                            combining input prompt tokens and generated output tokens.
        supports_images:    Whether ImagePart may be sent to this model.
        thinking_kwarg:     Name of the chat-template switch for thinking mode (e.g. "enable_thinking"),
                            or None if the model has no such switch.
    """
    served_name: NonEmptyStr
    weights_sha256: Sha256Hex
    max_model_length: int = Field(ge=1)
    supports_images: bool = False
    thinking_kwarg: NonEmptyStr | None = None

    def fingerprint(self) -> str:
        """
        Part of the cache key. The server address is deliberately excluded.
        """
        return f"{self.served_name}@{self.weights_sha256}"

    
###############################################################################
#                                   Requests                                  #
###############################################################################

Role = Literal["system", "user", "assistant"]


class TextPart(Frozen):
    type: Literal["text"] = "text"
    text: str


class ImagePart(Frozen):
    type: Literal["image"] = "image"
    media_type: Annotated[str, StringConstraints(pattern=r"^image/[a-z0-9.+-]+$")]
    data: bytes = Field(min_length=1, repr=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]


class Message(Frozen):
    role: Role
    content: tuple[ContentPart, ...] = Field(min_length=1)

    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role="system", content=(TextPart(text=text),))

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role="user", content=(TextPart(text=text),))

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role="assistant", content=(TextPart(text=text),))

    @property
    def text(self) -> str:
        """Concatenation of all text parts (images are skipped)."""
        return "".join(p.text for p in self.content if isinstance(p, TextPart))

    @property
    def has_images(self) -> bool:
        return any(isinstance(p, ImagePart) for p in self.content)


class JsonSchemaFormat(Frozen):
    """
    Constrain the final answer to a JSON schema (structured output).
    """
    name: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
    json_schema: dict[str, Any]


class SamplingParams(Frozen):
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=4096, ge=1)
    seed: int = 0
    stop: tuple[str, ...] = ()


class LLMRequest(Frozen):
    """
    One call to a model.

    Attributes:
        messages:        The conversation, system prompt first (so the server's prefix cache can reuse it).
        response_format: JSON schema for the final answer, or None for free text.
        sampling:        Sampling parameters, including the seed.
        sample_index:    k-th sample for the same prompt (self-consistency); part of the cache key.
        thinking:        Turn the model's thinking mode on/off; None keeps the model's default.
        label:           Free text for logs and audit (e.g. the root_uid). NOT part of the fingerprint.
    """
    messages: tuple[Message, ...] = Field(min_length=1)
    response_format: JsonSchemaFormat | None = None
    sampling: SamplingParams = SamplingParams()
    sample_index: int = Field(default=0, ge=0)
    thinking: bool | None = None
    label: str = ""

    @property
    def has_images(self) -> bool:
        return any(m.has_images for m in self.messages)

    def fingerprint(self) -> str:
        """
        SHA-256 over everything that can change the model's output, i.e. all fields except `label`.
        Computed from canonical JSON, so it does not depend on dict ordering in the schema.
        """
        return sha256_hex(canonical_json(self.model_dump(mode="json", exclude={"label"})))


###############################################################################
#                                  Responses                                  #
###############################################################################

class FinishReason(StrEnum):
    STOP = "stop"          # natural end or stop sequence
    LENGTH = "length"      # hit max_tokens or the context limit: output is truncated
    OTHER = "other"        # anything else the server reports (abort, content filter, ...)


class Usage(Frozen):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# A response wrapped in a Markdown code fence, e.g. ```json\n{...}\n```
_CODE_FENCE = re.compile(r"^```[A-Za-z0-9_-]*\s*\n(?P<body>.*)\n\s*```$", re.DOTALL)


class LLMResponse(Frozen):
    """
    The raw result of one call. Only the raw text is stored; JSON is parsed on demand.

    latency_s and from_cache differ between runs: write them to the run manifest,
    never to frames.jsonl or output.tab, or the output stops being byte-for-byte reproducible.
    """
    text: str
    reasoning: str | None = None
    finish_reason: FinishReason
    usage: Usage = Usage()
    model_reported: str = ""
    latency_s: float = Field(default=0.0, ge=0.0)
    from_cache: bool = False

    @property
    def truncated(self) -> bool:
        return self.finish_reason == FinishReason.LENGTH

    def parse_json(self) -> Any:
        """
        Parse the answer text as JSON, handling code fences.

        Raises:
            OutputParseError:   Raised if the output was truncated or is not valid JSON. 
                                The message is short and contains no document text, so it can be fed back to the model in a repair prompt.
        """
        if self.truncated:
            raise OutputParseError("output was truncated")
        
        text = self.text.strip()
        match = _CODE_FENCE.match(text)
        if match:
            text = match.group("body").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise OutputParseError(f"invalid JSON at line {e.lineno}, column {e.colno}: {e.msg}") from None


###############################################################################
#                                  Protocols                                  #
###############################################################################

@runtime_checkable
class LLMClient(Protocol):
    """
    Anything that turns an LLMRequest into an LLMResponse. 
    Implementations must be thread-safe.
    """
    @property
    def model(self) -> ModelSpec: ...

    def generate(self, request: LLMRequest) -> LLMResponse: ...


@runtime_checkable
class TokenCounter(Protocol):
    """
    Counts the prompt tokens of a conversation, including the chat template.
    """
    def count_tokens(self, messages: Sequence[Message]) -> int: ...
