"""
A client for OpenAI-compatible chat servers, e.g., vLLM, llama.cpp server.
This is the only inference backend and the only place where network connections are opened.

Security measures:
- The server address must resolve to an allowed network (default: loopback only).
- The API key is read from an environment variable, never from a config file, and is never logged.
- Proxy environment variables are ignored (trust_env=False) and redirects are not followed,
  so a request can only go to the address that passed the check.
"""

from __future__ import annotations

import base64
import httpx
import ipaddress
import os
import socket
import time

from collections.abc import Callable, Iterable, Mapping, Sequence
from pydantic import Field, field_validator
from typing import Any
from urllib.parse import urlsplit
from .base import (
    EndpointNotAllowed,
    FinishReason,
    ImagePart,
    LLMError,
    LLMRequest,
    LLMRequestRejected,
    LLMResponse,
    LLMUnavailable,
    Message,
    ModelSpec,
    TextPart,
    Usage,
    Frozen,
)

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

# Loopback networks allowed for server connections.
LOOPBACK_NETWORKS: tuple[str, ...] = ("127.0.0.0/8", "::1/128")

# HTTP status codes that are worth retrying: the server is busy, restarting or timed out.
RETRYABLE_STATUS: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# Maximum number of error characters to include in logs.
_MAX_ERROR_CHARS = 300


###############################################################################
#                                Configuration                                #
###############################################################################

class OpenAICompatibleConfig(Frozen):
    """
    Connection settings, read from configs/cfe/models/<model>.yaml.

    Attributes:
        base_url:                       Server root, e.g. "http://127.0.0.1:8000" (no "/v1": vLLM's /tokenize lives at the root).
        api_key_env:                    Name of the environment variable holding the API key; None for a server without a key.
        timeout_s:                      Read timeout of one HTTP request. Long generations need a generous value.
        connect_timeout_s:              Connect timeout.
        max_retries:                    Retries after the first attempt, for timeouts, connection errors and RETRYABLE_STATUS.
        backoff_base_s, backoff_max_s:  Exponential backoff: min(base * 2**attempt, max).
        allowed_networks:               CIDR blocks the server address must lie in.
    """
    base_url: str
    api_key_env: str | None = "LLM_API_KEY"
    timeout_s: float = Field(default=600.0, gt=0.0)
    connect_timeout_s: float = Field(default=10.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    backoff_base_s: float = Field(default=2.0, ge=0)
    backoff_max_s: float = Field(default=60.0, ge=0)
    allowed_networks: tuple[str, ...] = Field(default=LOOPBACK_NETWORKS, min_length=1)

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, v: str) -> str:
        v = v.rstrip("/")
        parts = urlsplit(v)
        if parts.path or parts.query or parts.fragment:
            raise ValueError(f"base_url must be the server root without path, query or fragment: {v!r}")
        return v

    @field_validator("allowed_networks")
    @classmethod
    def _check_networks(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for net in v:
            ipaddress.ip_network(net)
        return v


class ServerInfo(Frozen):
    """
    What the server reports about the model it serves (GET /v1/models).
    
    Attributes:
        model_id:       Model identifier.
        root:           Root URL of the server.
        max_model_len:  Maximum sequence length supported by the model.
    """
    model_id: str
    root: str | None = None
    max_model_len: int | None = None


###############################################################################
#                                Endpoint check                               #
###############################################################################

Resolver = Callable[[str], Iterable[str]]


def _resolve_hostname(hostname: str) -> list[str]:
    """
    Resolve a hostname to IP addresses.
    
    Args:
        hostname: The hostname to resolve.
        
    Returns:
        A sorted list of unique IP addresses the hostname resolves to.
    """
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]) for info in infos})


class EndpointPolicy:
    """
    Policy for checking if an endpoint is allowed. Refuse any server address that does not lie in the allowed networks.

    Host names are resolved and EVERY address they resolve to must be allowed.
    Prefer IP literals (127.0.0.1) in configs: a name is resolved again when connecting.
    """
    def __init__(self, allowed_networks: Iterable[str] = LOOPBACK_NETWORKS, *, resolver: Resolver = _resolve_hostname):
        self._networks = tuple(ipaddress.ip_network(n) for n in allowed_networks)
        self._resolver = resolver

    def is_allowed(self, address: IPAddress) -> bool:
        """Check if an address is allowed."""
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        return any(address in net for net in self._networks)

    def check(self, url: str) -> None:
        """
        Check if a URL is allowed.
        
        Args:
            url: The URL to check.

        Raises:
            EndpointNotAllowed: if the URL is malformed, or has credentials in it, or cannot be resolved, or any of its addresses is outside the allowed networks.
        """
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            raise EndpointNotAllowed(f"unsupported scheme: {parts.scheme!r} in {url!r}")
        if parts.username is not None or parts.password is not None:
            raise EndpointNotAllowed("credentials must not be part of the server URL")
        
        host = parts.hostname
        if not host:
            raise EndpointNotAllowed(f"missing hostname in {url!r}")
        
        try:
            parts.port
        except ValueError as e:
            raise EndpointNotAllowed(f"invalid port in {url!r}: {e}") from e

        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            try:
                resolved = self._resolver(host)
            except OSError as e:
                raise EndpointNotAllowed(f"cannot resolve host {host!r}: {e}") from e
            # drop IPv6 zone ids
            addresses = [ipaddress.ip_address(address.split("%", 1)[0]) for address in resolved]

        if not addresses:
            raise EndpointNotAllowed(f"host {host!r} resolves to no address")

        rejected = [str(address) for address in addresses if not self.is_allowed(address)]
        if rejected:
            raise EndpointNotAllowed(f"host {host!r} resolves to addresses outside allowed networks: {rejected}")


###############################################################################
#                                    Client                                   #
###############################################################################

class OpenAICompatibleClient:
    """
    LLMClient and TokenCounter for an OpenAI-compatible server.

    Constructing the client checks the address but does not contact the server, so a client
    can be built for cache replay without a running server. Call verify_server() before a real run.

    Thread-safe: one instance can be shared by the pipeline's worker threads.
    """
    def __init__(
        self,
        config: OpenAICompatibleConfig,
        model: ModelSpec,
        *,
        environ: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        resolver: Resolver = _resolve_hostname,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """
        Args:
            config: Connection settings.
            model: The model this client talks to.
            environ: Where to read the API key from (default: os.environ). For tests.
            transport: httpx transport, e.g. httpx.MockTransport in tests.
            resolver: Host name resolver for the endpoint check. For tests.
            sleep: Called between retries. For tests.

        Raises:
            EndpointNotAllowed: if config.base_url is not allowed.
            LLMError: if config.api_key_env is set but the variable is missing or empty.
        """
        EndpointPolicy(config.allowed_networks, resolver=resolver).check(config.base_url)

        headers = {}
        if config.api_key_env is not None:
            api_key = (environ if environ is not None else os.environ).get(config.api_key_env, "")
            if not api_key.strip():
                raise LLMError(f"environment variable {config.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        self._config = config
        self._model = model
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=config.base_url,
            headers=headers,
            timeout=httpx.Timeout(config.timeout_s, connect=config.connect_timeout_s),
            trust_env=False,          # ignore HTTP(S)_PROXY, NO_PROXY, SSL_CERT_* from the environment
            follow_redirects=False,   # never leave the checked address
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(base_url={self._config.base_url!r}, model={self._model.served_name!r})"

    @property
    def model(self) -> ModelSpec:
        return self._model

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------- public -----------------------------------

    def verify_server(self) -> ServerInfo:
        """
        Check if the server serves this model with the expected context length.

        Raises:
            LLMError: on a mismatch; LLMUnavailable if the server cannot be reached.
        """
        data = self._request("GET", "/v1/models")
        entries = data.get("data") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise LLMError("unexpected response format from /v1/models")
        served = {e.get("id"): e for e in entries if isinstance(e, dict)}
        entry = served.get(self._model.served_name)
        if entry is None:
            raise LLMError(f"server does not serve {self._model.served_name!r}; it serves {sorted(map(str, served))}")
        info = ServerInfo(
            model_id=entry["id"],
            root=entry.get("root"),
            max_model_len=entry.get("max_model_len"),
        )
        if info.max_model_len is not None and info.max_model_len != self._model.max_model_length:
            raise LLMError(
                f"{info.model_id}: server max_model_len={info.max_model_len}, "
                f"config expects max_model_length={self._model.max_model_length}"
            )
        return info

    def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Generate a response from the model.
        
        Args:
            request: The request to generate a response for.
            
        Returns:
            The response from the model.

        Raises:
            LLMRequestRejected: the request is invalid for this model or the server rejected it (4xx).
            LLMUnavailable: the server kept failing after all retries.
            LLMError: the server answered with something that is not a chat completion.
        """
        payload = build_chat_payload(self._model, request)
        start = time.monotonic()
        response = self._request("POST", "/v1/chat/completions", payload)
        latency = time.monotonic() - start
        return parse_chat_response(response, latency_s=latency)
        

    def count_tokens(self, messages: Sequence[Message]) -> int:
        """
        Prompt tokens after applying the chat template, via vLLM's /tokenize endpoint
        (vLLM only: llama.cpp's /tokenize has a different interface).
        
        Args:
            messages: The messages to count the tokens for.
            
        Returns:
            The number of tokens in the messages.
        """
        payload = {
            "model": self._model.served_name,
            "messages": [_message_to_openai(m) for m in messages],
            "add_generation_prompt": True,
        }
        data = self._request("POST", "/tokenize", payload)
        count = data.get("count") if isinstance(data, dict) else None
        if not isinstance(count, int):
            raise LLMError("malformed /tokenize response")
        return count

    # ------------------------------- private -----------------------------------

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        """
        Send an HTTP request to the server and return the decoded JSON response.

        Args:
            method: The HTTP method to use.
            path: The path to send the request to.
            payload: The payload to send with the request.
            
        Returns:
            The decoded JSON response.

        Raises:
            LLMRequestRejected: the request is invalid for this model or the server rejected it (4xx).
            LLMUnavailable: the server kept failing after all retries.
            LLMError: the server answered with something that is not a chat completion.
        """
        cfg = self._config
        last_error = ""
        for attempt in range(cfg.max_retries + 1):
            if attempt:
                self._sleep(min(cfg.backoff_base_s * 2 ** (attempt - 1), cfg.backoff_max_s))
            try:
                response = self._http.request(method, path, json=payload)
            except httpx.TransportError as e:   # connect errors, timeouts, broken connections
                last_error = f"{type(e).__name__}"
                continue

            if response.status_code in RETRYABLE_STATUS:
                last_error = f"HTTP {response.status_code}"
                continue
            if response.is_redirect:
                raise LLMRequestRejected(f"{path}: server answered with a redirect (HTTP {response.status_code}); not followed")
            if response.is_error:
                raise LLMRequestRejected(f"{path}: HTTP {response.status_code}: {_error_message(response)}")
            try:
                return response.json()
            except ValueError as e:
                raise LLMError(f"{path}: response is not JSON") from e

        raise LLMUnavailable(f"{method} {path} failed after {cfg.max_retries + 1} attempt(s); last error: {last_error}")


###############################################################################
#                      Request/response translation (pure)                    #
###############################################################################

def _message_to_openai(message: Message) -> dict[str, Any]:
    """
    Convert a Message to the format expected by the OpenAI API.
    Text-only messages become a plain string. Messages with images become a list of parts.
    """
    if not message.has_images:
        return {"role": message.role, "content": message.text}
    parts: list[dict[str, Any]] = []
    for p in message.content:
        if isinstance(p, TextPart):
            parts.append({"type": "text", "text": p.text})
        elif isinstance(p, ImagePart):
            data_url = f"data:{p.media_type};base64,{base64.b64encode(p.data).decode('ascii')}"
            parts.append({"type": "image_url", "image_url": {"url": data_url}})
    return {"role": message.role, "content": parts}


def build_chat_payload(model: ModelSpec, request: LLMRequest) -> dict[str, Any]:
    """
    Translate an LLMRequest into a /v1/chat/completions body.
    Structured output uses the standard response_format (supported by vLLM and llama.cpp).

    Raises:
        LLMRequestRejected: images for a text-only model, or a thinking switch the model does not have.
    """
    if request.has_images and not model.supports_images:
        raise LLMRequestRejected(f"{model.served_name} does not accept images")

    s = request.sampling
    payload: dict[str, Any] = {
        "model": model.served_name,
        "messages": [_message_to_openai(m) for m in request.messages],
        "temperature": s.temperature,
        "top_p": s.top_p,
        "max_tokens": s.max_tokens,
        "seed": s.seed,
        "n": 1,
        "stream": False,
    }
    if s.stop:
        payload["stop"] = list(s.stop)
    if request.response_format is not None:
        rf = request.response_format
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": rf.name, "schema": rf.json_schema, "strict": True},
        }
    if request.thinking is not None:
        if model.thinking_kwarg is None:
            raise LLMRequestRejected(f"{model.served_name} has no thinking switch (thinking_kwarg is not set)")
        payload["chat_template_kwargs"] = {model.thinking_kwarg: request.thinking}
    return payload


_FINISH_REASONS = {"stop": FinishReason.STOP, "length": FinishReason.LENGTH}


def parse_chat_response(data: Any, *, latency_s: float = 0.0) -> LLMResponse:
    """
    Translate a /v1/chat/completions body into an LLMResponse.
    The thinking text is read from `reasoning_content` or `reasoning` (the field name varies by vLLM version).

    Raises:
        LLMError: if the body is not a chat completion.
    """
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError("malformed chat completion response") from e
    
    usage = data.get("usage") or {}
    return LLMResponse(
        text=message.get("content") or "",
        reasoning=message.get("reasoning_content") or message.get("reasoning") or None,
        finish_reason=_FINISH_REASONS.get(choice.get("finish_reason"), FinishReason.OTHER),
        usage=Usage(
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
        ),
        model_reported=data.get("model") or "",
        latency_s=max(latency_s, 0.0),
    )


def _error_message(response: httpx.Response) -> str:
    """
    A short error message from an error response. The body is truncated and never logged.
    """
    try:
        body = response.json()
    except ValueError:
        return response.text[:_MAX_ERROR_CHARS]
    if isinstance(body, dict):
        err = body.get("error", body)
        msg = err.get("message") if isinstance(err, dict) else err
        if msg is None:
            msg = body.get("detail", body)
        return str(msg)[:_MAX_ERROR_CHARS]
    return str(body)[:_MAX_ERROR_CHARS]