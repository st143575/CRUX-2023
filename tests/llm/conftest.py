"""
Shared fixtures for llm/ tests. All tests run without a server and without network access.
"""

import ipaddress
import socket

import pytest

from crux.llm import JsonSchemaFormat, LLMRequest, Message, SamplingParams


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    """Fail any test that tries to connect to a non-loopback address."""
    real_connect = socket.socket.connect

    def guarded_connect(sock, address):
        host = address[0] if isinstance(address, tuple) else None
        if host is not None:
            try:
                ip = ipaddress.ip_address(host.split("%", 1)[0])
            except ValueError:
                raise AssertionError(f"test tried to connect to unresolved host {host!r}")
            if not ip.is_loopback:
                raise AssertionError(f"test tried to connect to external address {host}")
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


@pytest.fixture
def request_factory():
    """Build a small synthetic request; keyword arguments override fields."""
    def make(**overrides) -> LLMRequest:
        fields = dict(
            messages=(Message.system("You extract claims."), Message.user("Synthetic document text.")),
            response_format=JsonSchemaFormat(
                name="claims",
                json_schema={"type": "object", "properties": {"claims": {"type": "array"}}, "required": ["claims"]},
            ),
            sampling=SamplingParams(temperature=0.0, max_tokens=256, seed=13),
            label="DOC_0001",
        )
        fields.update(overrides)
        return LLMRequest(**fields)
    return make
