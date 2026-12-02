import json

import httpx
import pytest

from crux.llm import (
    EndpointNotAllowed,
    EndpointPolicy,
    FinishReason,
    ImagePart,
    LLMError,
    LLMRequestRejected,
    LLMUnavailable,
    Message,
    ModelSpec,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
    TextPart,
)
from crux.llm.openai_compatible import build_chat_payload, parse_chat_response

MODEL = ModelSpec(served_name="qwen-test", weights_sha256="c" * 64, max_model_length=32768, thinking_kwarg="enable_thinking")
ENV = {"LLM_API_KEY": "secret-key"}


def completion(content='{"claims": []}', finish="stop", reasoning=None, reasoning_field="reasoning_content"):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message[reasoning_field] = reasoning
    return {
        "model": "qwen-test",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 7},
    }


class Server:
    """A scripted MockTransport: each call pops the next (status, body) and records the request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        return httpx.Response(status, json=body)


def make_client(server, **config_overrides):
    config = OpenAICompatibleConfig(base_url="http://127.0.0.1:8000", **config_overrides)
    sleeps = []
    client = OpenAICompatibleClient(config, MODEL, environ=ENV, transport=httpx.MockTransport(server), sleep=sleeps.append)
    return client, sleeps


class LLMRequestFactory:
    @staticmethod
    def simple(**kw):
        from crux.llm import LLMRequest
        return LLMRequest(messages=(Message.user("hi"),), **kw)


class TestEndpointPolicy:
    @pytest.mark.parametrize("url", ["http://127.0.0.1:8000", "http://[::1]:8000", "https://127.0.0.5"])
    def test_loopback_allowed(self, url):
        EndpointPolicy().check(url)

    @pytest.mark.parametrize("url", [
        "http://8.8.8.8:8000",
        "http://10.0.0.5:8000",
        "ftp://127.0.0.1",
        "http://user:pw@127.0.0.1:8000",
        "http://:8000",
        "http://127.0.0.1:99999",
    ])
    def test_rejected(self, url):
        with pytest.raises(EndpointNotAllowed):
            EndpointPolicy().check(url)

    def test_intranet_allowlist(self):
        EndpointPolicy(["10.0.0.0/8"]).check("http://10.0.0.5:8000")

    def test_all_resolved_addresses_must_be_allowed(self):
        policy = EndpointPolicy(resolver=lambda host: ["127.0.0.1", "93.184.216.34"])
        with pytest.raises(EndpointNotAllowed, match="93.184.216.34"):
            policy.check("http://gpu-box:8000")

    def test_hostname_resolving_to_loopback(self):
        EndpointPolicy(resolver=lambda host: ["127.0.0.1", "::1"]).check("http://localhost:8000")

    def test_unresolvable(self):
        def fail(host):
            raise OSError("no such host")
        with pytest.raises(EndpointNotAllowed, match="cannot resolve"):
            EndpointPolicy(resolver=fail).check("http://nowhere:8000")

    def test_ipv4_mapped_ipv6(self):
        EndpointPolicy().check("http://[::ffff:127.0.0.1]:8000")


class TestConstruction:
    def test_disallowed_address_refused(self):
        config = OpenAICompatibleConfig(base_url="http://8.8.8.8:8000")
        with pytest.raises(EndpointNotAllowed):
            OpenAICompatibleClient(config, MODEL, environ=ENV)

    def test_missing_api_key(self):
        config = OpenAICompatibleConfig(base_url="http://127.0.0.1:8000")
        with pytest.raises(LLMError, match="LLM_API_KEY"):
            OpenAICompatibleClient(config, MODEL, environ={})

    def test_no_key_needed_when_disabled(self):
        server = Server((200, completion()))
        config = OpenAICompatibleConfig(base_url="http://127.0.0.1:8000", api_key_env=None)
        client = OpenAICompatibleClient(config, MODEL, environ={}, transport=httpx.MockTransport(server))
        client.generate(LLMRequestFactory.simple())
        assert "authorization" not in server.requests[0].headers

    def test_base_url_with_path_rejected(self):
        with pytest.raises(ValueError):
            OpenAICompatibleConfig(base_url="http://127.0.0.1:8000/v1")

    def test_repr_hides_key(self):
        client, _ = make_client(Server())
        assert "secret" not in repr(client)


class TestGenerate:
    def test_request_shape(self, request_factory):
        server = Server((200, completion()))
        client, _ = make_client(server)
        client.generate(request_factory(thinking=False))

        sent = server.requests[0]
        assert sent.url.path == "/v1/chat/completions"
        assert sent.headers["authorization"] == "Bearer secret-key"
        body = json.loads(sent.content)
        assert body["model"] == "qwen-test"
        assert body["messages"][0] == {"role": "system", "content": "You extract claims."}
        assert body["seed"] == 13 and body["temperature"] == 0.0 and body["max_tokens"] == 256
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["schema"]["required"] == ["claims"]
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "DOC_0001" not in sent.content.decode()   # the label never leaves the client

    def test_response_parsed(self, request_factory):
        client, _ = make_client(Server((200, completion(reasoning="let me think"))))
        r = client.generate(request_factory())
        assert r.parse_json() == {"claims": []}
        assert r.reasoning == "let me think"
        assert r.finish_reason is FinishReason.STOP
        assert r.usage.prompt_tokens == 120 and r.usage.completion_tokens == 7
        assert not r.from_cache

    def test_reasoning_field_new_name(self, request_factory):
        client, _ = make_client(Server((200, completion(reasoning="hmm", reasoning_field="reasoning"))))
        assert client.generate(request_factory()).reasoning == "hmm"

    def test_length_means_truncated(self, request_factory):
        client, _ = make_client(Server((200, completion(content='{"cla', finish="length"))))
        assert client.generate(request_factory()).truncated

    def test_retry_then_success(self, request_factory):
        server = Server((503, {"error": {"message": "busy"}}), httpx.ConnectError("refused"), (200, completion()))
        client, sleeps = make_client(server, backoff_base_s=1.0)
        client.generate(request_factory())
        assert len(server.requests) == 3
        assert sleeps == [1.0, 2.0]

    def test_gives_up_after_retries(self, request_factory):
        server = Server(*[(500, {})] * 3)
        client, _ = make_client(server, max_retries=2)
        with pytest.raises(LLMUnavailable, match="HTTP 500"):
            client.generate(request_factory())
        assert len(server.requests) == 3

    def test_client_error_not_retried(self, request_factory):
        server = Server((400, {"error": {"message": "maximum context length is 32768 tokens"}}))
        client, _ = make_client(server)
        with pytest.raises(LLMRequestRejected, match="maximum context length"):
            client.generate(request_factory())
        assert len(server.requests) == 1

    def test_redirect_not_followed(self, request_factory):
        def handler(request):
            return httpx.Response(307, headers={"location": "http://8.8.8.8/v1/chat/completions"})
        config = OpenAICompatibleConfig(base_url="http://127.0.0.1:8000")
        client = OpenAICompatibleClient(config, MODEL, environ=ENV, transport=httpx.MockTransport(handler))
        with pytest.raises(LLMRequestRejected, match="redirect"):
            client.generate(request_factory())

    def test_malformed_response(self, request_factory):
        client, _ = make_client(Server((200, {"unexpected": True})))
        with pytest.raises(LLMError, match="malformed"):
            client.generate(request_factory())


class TestPayload:
    def test_images_refused_for_text_model(self):
        req = LLMRequestFactory.simple().model_copy(update={"messages": (
            Message(role="user", content=(TextPart(text="look"), ImagePart(media_type="image/png", data=b"x"))),
        )})
        with pytest.raises(LLMRequestRejected, match="images"):
            build_chat_payload(MODEL, req)

    def test_images_as_data_url(self):
        vision = MODEL.model_copy(update={"supports_images": True})
        req = LLMRequestFactory.simple().model_copy(update={"messages": (
            Message(role="user", content=(TextPart(text="look"), ImagePart(media_type="image/png", data=b"x"))),
        )})
        content = build_chat_payload(vision, req)["messages"][0]["content"]
        assert content[0] == {"type": "text", "text": "look"}
        assert content[1]["image_url"]["url"] == "data:image/png;base64,eA=="

    def test_thinking_without_switch(self):
        plain = MODEL.model_copy(update={"thinking_kwarg": None})
        with pytest.raises(LLMRequestRejected, match="thinking"):
            build_chat_payload(plain, LLMRequestFactory.simple(thinking=True))

    def test_no_optional_fields_by_default(self):
        body = build_chat_payload(MODEL, LLMRequestFactory.simple())
        assert "response_format" not in body and "chat_template_kwargs" not in body and "stop" not in body

    def test_unknown_finish_reason(self):
        assert parse_chat_response(completion(finish="abort")).finish_reason is FinishReason.OTHER


class TestServerChecks:
    def test_verify_server_ok(self):
        server = Server((200, {"data": [{"id": "qwen-test", "root": "/models/qwen", "max_model_len": 32768}]}))
        client, _ = make_client(server)
        info = client.verify_server()
        assert info.root == "/models/qwen"
        assert server.requests[0].url.path == "/v1/models"

    def test_verify_server_wrong_model(self):
        client, _ = make_client(Server((200, {"data": [{"id": "other"}]})))
        with pytest.raises(LLMError, match="does not serve"):
            client.verify_server()

    def test_verify_server_wrong_context(self):
        client, _ = make_client(Server((200, {"data": [{"id": "qwen-test", "max_model_len": 8192}]})))
        with pytest.raises(LLMError, match="max_model_len=8192"):
            client.verify_server()

    def test_count_tokens(self):
        server = Server((200, {"count": 42, "max_model_len": 32768, "tokens": []}))
        client, _ = make_client(server)
        assert client.count_tokens([Message.user("hi")]) == 42
        body = json.loads(server.requests[0].content)
        assert server.requests[0].url.path == "/tokenize"
        assert body["add_generation_prompt"] is True
