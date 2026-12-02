import pytest
from pydantic import ValidationError

from crux.llm import (
    FinishReason,
    ImagePart,
    JsonSchemaFormat,
    LLMRequest,
    LLMResponse,
    Message,
    ModelSpec,
    OutputParseError,
    SamplingParams,
    TextPart,
)


def make_model(**overrides) -> ModelSpec:
    fields = dict(served_name="m", weights_sha256="a" * 64, max_model_length=32768)
    fields.update(overrides)
    return ModelSpec(**fields)


class TestModelSpec:
    def test_fingerprint_uses_name_and_weights(self):
        assert make_model().fingerprint() == "m@" + "a" * 64
        assert make_model().fingerprint() != make_model(weights_sha256="b" * 64).fingerprint()

    def test_fingerprint_ignores_context_length(self):
        assert make_model().fingerprint() == make_model(max_model_length=8192).fingerprint()

    @pytest.mark.parametrize("bad", ["", "abc", "A" * 64, "g" * 64])
    def test_rejects_malformed_hash(self, bad):
        with pytest.raises(ValidationError):
            make_model(weights_sha256=bad)


class TestContent:
    def test_content_part_discriminated_union_round_trip(self):
        msg = Message(role="user", content=(TextPart(text="hi"), ImagePart(media_type="image/png", data=b"\x89PNG\x00\xff")))
        again = Message.model_validate_json(msg.model_dump_json())
        assert again == msg
        assert isinstance(again.content[1], ImagePart)
        assert again.content[1].data == b"\x89PNG\x00\xff"

    def test_image_sha256(self):
        img = ImagePart(media_type="image/jpeg", data=b"abc")
        assert img.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    def test_message_text_skips_images(self):
        msg = Message(role="user", content=(TextPart(text="a"), ImagePart(media_type="image/png", data=b"x"), TextPart(text="b")))
        assert msg.text == "ab"
        assert msg.has_images

    def test_empty_message_rejected(self):
        with pytest.raises(ValidationError):
            Message(role="user", content=())

    def test_frozen(self):
        msg = Message.user("x")
        with pytest.raises(ValidationError):
            msg.role = "system"


class TestRequestFingerprint:
    def test_label_not_in_fingerprint(self, request_factory):
        assert request_factory(label="A").fingerprint() == request_factory(label="B").fingerprint()

    @pytest.mark.parametrize("override", [
        dict(sample_index=1),
        dict(thinking=False),
        dict(sampling=SamplingParams(temperature=0.7, max_tokens=256, seed=13)),
        dict(sampling=SamplingParams(temperature=0.0, max_tokens=256, seed=14)),
        dict(messages=(Message.system("You extract claims."), Message.user("Other text."))),
        dict(response_format=None),
    ])
    def test_output_relevant_fields_change_fingerprint(self, request_factory, override):
        assert request_factory().fingerprint() != request_factory(**override).fingerprint()

    def test_schema_key_order_does_not_matter(self, request_factory):
        a = JsonSchemaFormat(name="s", json_schema={"type": "object", "required": ["x"]})
        b = JsonSchemaFormat(name="s", json_schema={"required": ["x"], "type": "object"})
        assert request_factory(response_format=a).fingerprint() == request_factory(response_format=b).fingerprint()

    def test_fingerprint_is_hex_sha256(self, request_factory):
        fp = request_factory().fingerprint()
        assert len(fp) == 64 and all(c in "0123456789abcdef" for c in fp)

    def test_round_trip_keeps_fingerprint(self, request_factory):
        req = request_factory()
        assert LLMRequest.model_validate_json(req.model_dump_json()).fingerprint() == req.fingerprint()

    def test_schema_field_name(self):
        # `schema` would shadow a BaseModel attribute; the field is json_schema.
        assert "json_schema" in JsonSchemaFormat.model_fields


class TestResponse:
    def test_parse_json(self):
        r = LLMResponse(text=' {"claims": []} ', finish_reason=FinishReason.STOP)
        assert r.parse_json() == {"claims": []}

    def test_parse_json_strips_code_fence(self):
        r = LLMResponse(text='```json\n{"a": 1}\n```', finish_reason=FinishReason.STOP)
        assert r.parse_json() == {"a": 1}

    def test_truncated(self):
        r = LLMResponse(text='{"claims": [', finish_reason=FinishReason.LENGTH)
        assert r.truncated
        with pytest.raises(OutputParseError, match="truncated"):
            r.parse_json()

    def test_invalid_json_message_has_position(self):
        r = LLMResponse(text='{"a": }', finish_reason=FinishReason.STOP)
        with pytest.raises(OutputParseError, match="line 1, column"):
            r.parse_json()

    def test_round_trip(self):
        r = LLMResponse(text="{}", reasoning="thinking...", finish_reason=FinishReason.STOP, latency_s=1.5)
        assert LLMResponse.model_validate_json(r.model_dump_json()) == r
