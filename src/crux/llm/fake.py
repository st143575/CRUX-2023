from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from .base import (
    FinishReason,
    LLMError,
    LLMRequest,
    LLMResponse,
    Message,
    ModelSpec,
    TextPart,
    Usage,
)


FAKE_MODEL = ModelSpec(
    served_name="fake-model",
    weights_sha256="0" * 64,
    max_model_length=32768,
    thinking_kwarg="enable_thinking",
)

Reply = str | LLMResponse
Responder = Reply | Mapping[str, Reply] | Callable[[LLMRequest], Reply]


class UnexpectedRequest(LLMError):
    """A strict FakeLLMClient received a request that has no registered reply."""


class FakeLLMClient:
    """
    Replays fixed replies.

    The responder decides the reply:
    - a str or LLMResponse: the same reply for every request;
    - a mapping from request fingerprint to reply (see add());
    - a function of the request. It may raise (e.g. LLMUnavailable) to simulate a failing server.

    With a mapping, an unregistered request raises UnexpectedRequest when strict is True
    (catches unintended prompt changes in tests), and returns `default` otherwise.

    Every request is recorded in `calls`, so tests can assert that a cached rerun made no call.
    """
    def __init__(
        self,
        responder: Responder | None = None,
        *,
        model: ModelSpec = FAKE_MODEL,
        strict: bool = True,
        default: Reply = "{}",
        chars_per_token: float = 4.0,
        tokens_per_message: int = 4,
    ):
        self._model = model
        self._responder = dict(responder) if isinstance(responder, Mapping) else (responder if responder is not None else {})
        self.strict = strict
        self.default = default
        if not chars_per_token > 0:
            raise ValueError(f"chars_per_token must be > 0, got {chars_per_token}")
        self.chars_per_token = chars_per_token
        if tokens_per_message < 0:
            raise ValueError(f"tokens_per_message must be >= 0, got {tokens_per_message}")
        self.tokens_per_message = tokens_per_message
        self.calls: list[LLMRequest] = []
        self._lock = threading.Lock()

    @property
    def model(self) -> ModelSpec:
        return self._model

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def add(self, request: LLMRequest, reply: Reply) -> None:
        """
        Register the reply for one request (mapping mode).
        
        Args:
            request: The request to register a reply for.
            reply: The reply to register.
        """
        if not isinstance(self._responder, dict):
            raise TypeError("add() needs a FakeLLMClient created with a mapping or no responder")
        self._responder[request.fingerprint()] = reply

    def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Generate a response for the given request.
        
        Args:
            request: The request to generate a response for.
            
        Returns:
            The generated response.
        """
        with self._lock:
            self.calls.append(request)
        return self._to_response(request, self._reply_for(request))

    def _reply_for(self, request: LLMRequest) -> Reply:
        r = self._responder
        if isinstance(r, (str, LLMResponse)):
            return r
        if isinstance(r, dict):
            key = request.fingerprint()
            if key in r:
                return r[key]
            if self.strict:
                raise UnexpectedRequest(f"no reply registered for request {key[:12]} (label={request.label!r})")
            return self.default
        return r(request)
    
    def _to_response(self, request: LLMRequest, reply: Reply) -> LLMResponse:
        if isinstance(reply, LLMResponse):
            return reply
        return LLMResponse(
            text=reply,
            finish_reason=FinishReason.STOP,
            usage=Usage(
                prompt_tokens=self.count_tokens(request.messages),
                completion_tokens=math.ceil(len(reply) / self.chars_per_token),
            ),
            model_reported=self._model.served_name,
        )

    def count_tokens(self, messages: Sequence[Message]) -> int:
        """
        ceil(text characters / chars_per_token) + tokens_per_message * number of messages.

        A test-only rule, not an estimate of any real tokenizer: the defaults (4 and 4) are the
        rule of thumb for English with OpenAI's tokenizers and undercount Russian, Spanish and
        Chinese text for the open models we serve. What tests can rely on is that the count is
        deterministic and grows with the text. Images are not counted.
        Real counts come from OpenAICompatibleClient.count_tokens() (vLLM /tokenize).
        """
        chars = sum(len(p.text) for m in messages for p in m.content if isinstance(p, TextPart))
        chars = math.ceil(chars / self.chars_per_token)
        return chars + self.tokens_per_message * len(messages)
