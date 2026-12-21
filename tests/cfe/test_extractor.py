import json

import pytest

from crux.cfe.context import render_context
from crux.cfe.extractor import Extractor, PromptBuilder, SinglePassExtractor
from crux.cfe.schema import IdStyle
from crux.llm import CachedLLMClient, CallCache, FakeLLMClient, LLMResponse, LLMUnavailable, Message, SamplingParams
from crux.llm.base import FinishReason

GOOD = json.dumps({"claims": [{
    "evidence": [{"segment_id": "T1:segment-3", "quote": "garlic does not cure the disease"}],
    "template_id": "C302", "x_ent_id": "EntID_5", "claimer_ent_id": "EntID_4", "affiliation_ent_id": None,
    "epistemic_status": "false-certain", "sentiment_status": "negative", "claim_datetime": None,
    "location_ent_id": None, "medium_ent_id": None, "description": "Ana Ruiz says garlic does not cure COVID-19.",
}]})
SAMPLING = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1000, seed=13)


class Prompts:
    """Minimal PromptBuilder for tests (the real one lives in prompting.py)."""

    def messages(self, ctx, schema):
        return (Message.system("Extract claim frames."), Message.user(render_context(ctx)))

    def repair_message(self, error):
        return Message.user(f"Your answer was invalid: {error}. Answer again.")


def truncated(text='{"claims": ['):
    return LLMResponse(text=text, finish_reason=FinishReason.LENGTH)


def make(client, **kw):
    return SinglePassExtractor(client, Prompts(), SAMPLING, id_style=IdStyle.PLAIN, **kw)


def test_satisfies_protocols():
    assert isinstance(make(FakeLLMClient(GOOD)), Extractor)
    assert isinstance(Prompts(), PromptBuilder)


def test_happy_path(context):
    fake = FakeLLMClient(GOOD)
    result = make(fake).extract(context)
    assert result.ok and result.error is None and result.n_repairs == 0
    assert result.drafts[0].x_ent_id == "EntID_5"
    req = fake.calls[0]
    assert req.response_format.name == "claim_frames"
    assert req.label == "R0001#0"
    assert req.messages[0].role == "system"


def test_sample_index_sets_seed_and_key(context):
    fake = FakeLLMClient(GOOD)
    ex = make(fake)
    ex.extract(context, sample_index=0)
    ex.extract(context, sample_index=2)
    a, b = fake.calls
    assert (a.sampling.seed, b.sampling.seed) == (13, 15)
    assert (a.sample_index, b.sample_index) == (0, 2)
    assert a.fingerprint() != b.fingerprint()


def test_thinking_passed_through(context):
    fake = FakeLLMClient(GOOD)
    make(fake, thinking=False).extract(context)
    assert fake.calls[0].thinking is False


def test_empty_answer_is_ok(context):
    result = make(FakeLLMClient('{"claims": []}')).extract(context)
    assert result.ok and result.drafts == ()


def test_invalid_json_repaired_with_message(context):
    replies = iter(["not json", GOOD])
    fake = FakeLLMClient(lambda req: next(replies))
    result = make(fake).extract(context)
    assert result.ok and result.n_repairs == 1
    second = fake.calls[1]
    assert second.messages[-2] == Message.assistant("not json")
    assert second.messages[-1].text.startswith("Your answer was invalid: invalid JSON")
    assert second.sampling.max_tokens == SAMPLING.max_tokens


def test_truncation_retried_with_more_tokens(context):
    replies = iter([truncated(), LLMResponse(text=GOOD, finish_reason=FinishReason.STOP)])
    fake = FakeLLMClient(lambda req: next(replies))
    result = make(fake).extract(context)
    assert result.ok
    first, second = fake.calls
    assert second.sampling.max_tokens == 2 * first.sampling.max_tokens
    assert second.messages == first.messages        # no truncated text fed back


def test_truncation_stops_at_cap(context):
    fake = FakeLLMClient(truncated())
    result = make(fake, max_tokens_cap=1500).extract(context)
    assert not result.ok
    assert [c.sampling.max_tokens for c in fake.calls] == [1000, 1500]     # third attempt would repeat the second


def test_gives_up_after_max_retries(context):
    fake = FakeLLMClient('{"frames": []}')
    result = make(fake, max_retries=2).extract(context)
    assert not result.ok and result.drafts == ()
    assert len(result.attempts) == 3 and fake.call_count == 3
    assert "claims" in result.error


def test_no_repairs(context):
    result = make(FakeLLMClient("oops"), max_retries=0).extract(context)
    assert not result.ok and len(result.attempts) == 1


def test_llm_errors_propagate(context):
    def down(req):
        raise LLMUnavailable("server down")
    with pytest.raises(LLMUnavailable):
        make(FakeLLMClient(down)).extract(context)


def test_rerun_hits_cache(context, tmp_path):
    fake = FakeLLMClient(GOOD)
    with CallCache(tmp_path / "llm.sqlite") as store:
        client = CachedLLMClient(fake, store)
        first = make(client).extract(context)
        second = make(client).extract(context)
    assert fake.call_count == 1
    assert first.drafts == second.drafts
    assert second.attempts[0].response.from_cache


def test_invalid_settings():
    with pytest.raises(ValueError):
        make(FakeLLMClient(GOOD), max_retries=-1)
    with pytest.raises(ValueError):
        make(FakeLLMClient(GOOD), max_tokens_cap=10)
