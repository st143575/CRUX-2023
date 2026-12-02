import pytest

from crux.llm import FAKE_MODEL, FakeLLMClient, LLMClient, LLMResponse, LLMUnavailable, Message, TokenCounter, UnexpectedRequest
from crux.llm.base import FinishReason


def test_satisfies_protocols():
    fake = FakeLLMClient("{}")
    assert isinstance(fake, LLMClient) and isinstance(fake, TokenCounter)
    assert fake.model == FAKE_MODEL


def test_fixed_reply_and_calls_recorded(request_factory):
    fake = FakeLLMClient('{"claims": []}')
    r = fake.generate(request_factory())
    assert r.parse_json() == {"claims": []}
    assert r.finish_reason is FinishReason.STOP
    assert fake.call_count == 1 and fake.calls[0].label == "DOC_0001"


def test_mapping_by_fingerprint(request_factory):
    req_a, req_b = request_factory(), request_factory(sample_index=1)
    fake = FakeLLMClient()
    fake.add(req_a, "A")
    fake.add(req_b, "B")
    assert fake.generate(req_a).text == "A"
    assert fake.generate(req_b).text == "B"
    # The label is not part of the fingerprint.
    assert fake.generate(request_factory(label="other")).text == "A"


def test_strict_rejects_unknown_request(request_factory):
    with pytest.raises(UnexpectedRequest):
        FakeLLMClient().generate(request_factory())


def test_non_strict_default(request_factory):
    assert FakeLLMClient({}, strict=False, default="[]").generate(request_factory()).text == "[]"


def test_callable_can_simulate_failure(request_factory):
    def flaky(request):
        raise LLMUnavailable("server down")
    with pytest.raises(LLMUnavailable):
        FakeLLMClient(flaky).generate(request_factory())


def test_llm_response_reply_passed_through(request_factory):
    truncated = LLMResponse(text='{"a"', finish_reason=FinishReason.LENGTH)
    assert FakeLLMClient(truncated).generate(request_factory()).truncated


def test_count_tokens_default_rule():
    fake = FakeLLMClient()
    assert fake.count_tokens([Message.user("a" * 40)]) == 10 + 4
    assert fake.count_tokens([Message.user("a" * 41)]) == 11 + 4   # rounds up


def test_count_tokens_configurable():
    fake = FakeLLMClient(chars_per_token=2, tokens_per_message=0)
    assert fake.count_tokens([Message.system("abcd"), Message.user("ef")]) == 3


def test_count_tokens_grows_with_text():
    fake = FakeLLMClient()
    assert fake.count_tokens([Message.user("a" * 100)]) < fake.count_tokens([Message.user("a" * 101 * 4)])


def test_usage_follows_the_same_rule(request_factory):
    fake = FakeLLMClient("x" * 9, chars_per_token=3, tokens_per_message=1)
    r = fake.generate(request_factory())
    assert r.usage.completion_tokens == 3
    assert r.usage.prompt_tokens == fake.count_tokens(request_factory().messages)


@pytest.mark.parametrize("kwargs", [dict(chars_per_token=0), dict(chars_per_token=-1), dict(tokens_per_message=-1)])
def test_invalid_token_rule(kwargs):
    with pytest.raises(ValueError):
        FakeLLMClient(**kwargs)
