import os
import stat
import threading

import pytest

from crux.llm import (
    CachedLLMClient,
    CacheMiss,
    CacheMode,
    CallCache,
    FakeLLMClient,
    LLMClient,
    LLMResponse,
    LLMUnavailable,
    cache_key,
)
from crux.llm.base import FinishReason
from crux.llm.fake import FAKE_MODEL


@pytest.fixture
def store(tmp_path):
    with CallCache(tmp_path / "cache" / "llm.sqlite") as s:
        yield s


def test_satisfies_protocol(store):
    assert isinstance(CachedLLMClient(FakeLLMClient("{}"), store), LLMClient)


def test_file_is_owner_only(tmp_path):
    path = tmp_path / "cache" / "llm.sqlite"
    CallCache(path).close()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_rerun_hits_cache(store, request_factory):
    fake = FakeLLMClient('{"claims": []}')
    client = CachedLLMClient(fake, store)
    first = client.generate(request_factory())
    second = client.generate(request_factory(label="relabelled"))
    assert fake.call_count == 1
    assert not first.from_cache and second.from_cache
    assert second.text == first.text and second.latency_s == first.latency_s
    assert store.stats().hits == 1 and store.stats().writes == 1 and len(store) == 1


def test_cache_persists_across_instances(tmp_path, request_factory):
    path = tmp_path / "llm.sqlite"
    with CallCache(path) as s:
        CachedLLMClient(FakeLLMClient("X"), s).generate(request_factory())
    with CallCache(path) as s:
        fake = FakeLLMClient("Y")
        assert CachedLLMClient(fake, s).generate(request_factory()).text == "X"
        assert fake.call_count == 0


def test_sample_index_is_a_different_entry(store, request_factory):
    fake = FakeLLMClient(lambda req: f"sample {req.sample_index}")
    client = CachedLLMClient(fake, store)
    assert client.generate(request_factory(sample_index=0)).text == "sample 0"
    assert client.generate(request_factory(sample_index=1)).text == "sample 1"
    assert fake.call_count == 2


def test_different_model_is_a_different_entry(store, request_factory):
    other_model = FAKE_MODEL.model_copy(update={"weights_sha256": "1" * 64})
    assert cache_key(FAKE_MODEL, request_factory()) != cache_key(other_model, request_factory())


def test_read_only_never_calls_model(store, request_factory):
    fake = FakeLLMClient("{}")
    with pytest.raises(CacheMiss):
        CachedLLMClient(fake, store, CacheMode.READ_ONLY).generate(request_factory())
    assert fake.call_count == 0

    CachedLLMClient(fake, store).generate(request_factory())
    assert CachedLLMClient(fake, store, CacheMode.READ_ONLY).generate(request_factory()).from_cache
    assert fake.call_count == 1


def test_refresh_overwrites(store, request_factory):
    CachedLLMClient(FakeLLMClient("old"), store).generate(request_factory())
    assert CachedLLMClient(FakeLLMClient("new"), store, CacheMode.REFRESH).generate(request_factory()).text == "new"
    assert CachedLLMClient(FakeLLMClient("unused"), store).generate(request_factory()).text == "new"


def test_off_bypasses_cache(store, request_factory):
    fake = FakeLLMClient("{}")
    client = CachedLLMClient(fake, store, CacheMode.OFF)
    client.generate(request_factory())
    client.generate(request_factory())
    assert fake.call_count == 2 and len(store) == 0


def test_failures_are_not_cached(store, request_factory):
    def down(req):
        raise LLMUnavailable("down")
    with pytest.raises(LLMUnavailable):
        CachedLLMClient(FakeLLMClient(down), store).generate(request_factory())
    assert len(store) == 0


def test_invalid_and_truncated_outputs_are_cached(store, request_factory):
    truncated = LLMResponse(text='{"cl', finish_reason=FinishReason.LENGTH)
    CachedLLMClient(FakeLLMClient(truncated), store).generate(request_factory())
    replay = CachedLLMClient(FakeLLMClient("{}"), store, CacheMode.READ_ONLY).generate(request_factory())
    assert replay.truncated


def test_stored_request_for_audit(store, request_factory):
    req = request_factory()
    CachedLLMClient(FakeLLMClient("{}"), store).generate(req)
    assert store.get_request(cache_key(FAKE_MODEL, req)) == req


def test_concurrent_same_request_returns_one_answer(store, request_factory):
    """Two threads miss at the same time; both must end up with the stored (first) answer."""
    barrier = threading.Barrier(2)
    counter = iter(range(100))

    def slow(req):
        n = next(counter)
        barrier.wait()   # both threads are inside the model call before either stores
        return f"answer {n}"

    client = CachedLLMClient(FakeLLMClient(slow), store)
    results = []
    threads = [threading.Thread(target=lambda: results.append(client.generate(request_factory().model_copy()).text)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(results)) == 1 and len(store) == 1
