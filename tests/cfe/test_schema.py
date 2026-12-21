import json
import re

import pytest

from crux.cfe.schema import (
    CLAIM_DATETIME_PATTERN,
    ClaimDraft,
    DraftParseError,
    IdStyle,
    build_claim_schema,
)
from crux.domain.claim import EpistemicStatus, SentimentStatus
from crux.domain.ldc_time import ClaimDatetime
from crux.llm.base import JsonSchemaFormat


def answer(**overrides):
    claim = {
        "evidence": [{"segment_id": "T1:segment-1", "quote": "the virus was created in a laboratory"}],
        "template_id": "C301: Government-X created SARS-CoV-2",
        "x_ent_id": "EntID_3: spokesman",
        "claimer_ent_id": "EntID_3: spokesman",
        "affiliation_ent_id": None,
        "epistemic_status": "true-certain",
        "sentiment_status": "neutral-unknown",
        "claim_datetime": "on 2020-03-xxTxx:xx:xx",
        "location_ent_id": None,
        "medium_ent_id": None,
        "description": "A spokesman claims the virus was made in a lab.",
    }
    claim.update(overrides)
    return {"claims": [claim]}


class TestSchemaShape:
    def test_enums_come_from_the_document(self, context):
        s = build_claim_schema(context, id_style=IdStyle.PLAIN)
        props = s.json_schema["properties"]["claims"]["items"]["properties"]
        assert props["template_id"]["enum"] == ["C302", "C303", "C301"]
        assert props["x_ent_id"]["enum"] == ["EntID_1", "EntID_2", "EntID_3", "EntID_4", "EntID_5"]
        assert props["affiliation_ent_id"]["enum"][-1] is None
        assert props["evidence"]["items"]["properties"]["segment_id"]["enum"] == [s.ref for s in context.segments]
        assert props["epistemic_status"]["enum"] == [e.value for e in EpistemicStatus]
        assert props["sentiment_status"]["enum"] == [e.value for e in SentimentStatus]

    def test_evidence_first_and_all_required(self, context):
        claim = build_claim_schema(context).json_schema["properties"]["claims"]["items"]
        assert list(claim["properties"])[0] == "evidence"
        assert claim["required"] == list(claim["properties"])
        assert claim["additionalProperties"] is False

    def test_labeled_values(self, context):
        s = build_claim_schema(context, id_style=IdStyle.LABELED)
        props = s.json_schema["properties"]["claims"]["items"]["properties"]
        assert "EntID_4: Ana Ruiz" in props["claimer_ent_id"]["enum"]
        assert "C302: X cures COVID-19" in props["template_id"]["enum"]

    def test_long_labels_truncated(self, context):
        from crux.domain.kb import KBEntry
        long = KBEntry(root_uid=context.root_uid, ent_id="EntID_9", entity_mention="word " * 50)
        ctx = context.model_copy(update={"kb": context.kb + (long,)})
        values = build_claim_schema(ctx).entity_values
        label = next(k for k, v in values.items() if v == "EntID_9")
        assert label.startswith("EntID_9: word") and len(label) <= len("EntID_9: ") + 80

    def test_max_claims(self, context):
        assert build_claim_schema(context, max_claims=5).json_schema["properties"]["claims"]["maxItems"] == 5
        assert "maxItems" not in build_claim_schema(context).json_schema["properties"]["claims"]
        with pytest.raises(ValueError):
            build_claim_schema(context, max_claims=0)

    def test_response_format_is_valid_and_serializable(self, context):
        rf = build_claim_schema(context).response_format()
        assert isinstance(rf, JsonSchemaFormat) and rf.name == "claim_frames"
        json.dumps(rf.json_schema)     # no non-JSON values

    @pytest.mark.parametrize("value", ["on 2020-03-14T00:00:00", "before xxxx-xx-xxTxx:xx:xx", "after 2021-xx-xxTxx:xx:xx"])
    def test_datetime_pattern_accepts_what_parse_accepts(self, value):
        assert re.fullmatch(CLAIM_DATETIME_PATTERN, value)
        ClaimDatetime.parse(value)      # does not raise

    @pytest.mark.parametrize("value", ["2020-03-14", "on 2020-3-14T00:00:00", "unknown"])
    def test_datetime_pattern_rejects_other_formats(self, value):
        assert not re.fullmatch(CLAIM_DATETIME_PATTERN, value)


class TestParse:
    def test_labels_mapped_back_to_ids(self, context):
        drafts = build_claim_schema(context).parse(answer())
        d = drafts[0]
        assert isinstance(d, ClaimDraft)
        assert d.template_id == "C301" and d.x_ent_id == "EntID_3" and d.claimer_ent_id == "EntID_3"
        assert d.affiliation_ent_id is None
        assert d.epistemic_status is EpistemicStatus.TRUE_CERTAIN
        assert d.evidence[0].segment_id == "T1:segment-1"

    def test_plain_style(self, context):
        drafts = build_claim_schema(context, id_style=IdStyle.PLAIN).parse(
            answer(template_id="C301", x_ent_id="EntID_3", claimer_ent_id="EntID_1"))
        assert drafts[0].claimer_ent_id == "EntID_1"

    def test_unknown_values_kept_for_validate(self, context):
        drafts = build_claim_schema(context).parse(answer(x_ent_id="EntID_99"))
        assert drafts[0].x_ent_id == "EntID_99"

    def test_empty_claim_list(self, context):
        assert build_claim_schema(context).parse({"claims": []}) == []

    def test_extra_keys_ignored(self, context):
        data = answer()
        data["claims"][0]["confidence"] = 0.9
        assert build_claim_schema(context).parse(data)[0].template_id == "C301"

    @pytest.mark.parametrize("data", [[], {"frames": []}, {"claims": "none"}, {"claims": [1]}])
    def test_wrong_shape(self, context, data):
        with pytest.raises(DraftParseError):
            build_claim_schema(context).parse(data)

    def test_missing_field_message_names_field_only(self, context):
        data = answer()
        del data["claims"][0]["claimer_ent_id"]
        with pytest.raises(DraftParseError, match=r"claims\[0\].*claimer_ent_id"):
            build_claim_schema(context).parse(data)
