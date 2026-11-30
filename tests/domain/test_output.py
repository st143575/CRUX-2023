import pytest
from pydantic import ValidationError

from crux.domain.kb import KBEntry
from crux.domain.ldc_time import ClaimDatetime
from crux.domain.output import OUTPUT_COLUMNS, OutputClaimFrame
from crux.domain.topic import ClaimTemplate

ROOT = "L0C0XXXXX"
TEMPLATE = ClaimTemplate(template_id="C308", topic="Curing/Preventing/Destroying the Virus",
                         subtopic="Curing the virus", template_text="X will cure COVID-19")


def entry(ent_id, mention, root_uid=ROOT):
    return KBEntry(root_uid=root_uid, ent_id=ent_id, entity_mention=mention)


def frame(**overrides):
    fields = dict(
        root_uid=ROOT, claim_id=f"CL{ROOT}.000001", claim_template=TEMPLATE,
        x_variable=entry("EntID_25", "the force"),
        claimer=entry("EntID_9", "Darth Sidious"),
        epistemic_status="true-certain",
        claimer_affiliation=entry("EntID_18", "Sith"),
        sentiment_status="neutral-unknown",
        claim_datetime=ClaimDatetime.parse("after 2020-02-xxTxx:xx:xx"),
        claim_location=None,
        claim_medium=entry("EntID_27", "HoloNet News"),
    )
    fields.update(overrides)
    return OutputClaimFrame(**fields)


def test_to_row_matches_column_order():
    row = frame().to_row()
    assert len(row) == len(OUTPUT_COLUMNS) == 12
    assert dict(zip(OUTPUT_COLUMNS, row)) == {
        "root_uid": ROOT,
        "claim_id": f"CL{ROOT}.000001",
        "topic": "Curing/Preventing/Destroying the Virus",
        "claim_template": "X will cure COVID-19",
        "x_variable": "the force",
        "claimer": "Darth Sidious",
        "epistemic_status": "true-certain",
        "claimer_affiliation": "Sith",
        "sentiment_status": "neutral-unknown",
        "claim_datetime": "after 2020-02-xxTxx:xx:xx",
        "claim_location": "EMPTY_NA",
        "claim_medium": "HoloNet News",
    }


def test_none_fields_written_as_empty_na():
    row = dict(zip(OUTPUT_COLUMNS, frame(claimer_affiliation=None, claim_datetime=None,
                                         claim_location=None, claim_medium=None).to_row()))
    for col in ("claimer_affiliation", "claim_datetime", "claim_location", "claim_medium"):
        assert row[col] == "EMPTY_NA"


def test_kb_entry_from_another_document_rejected():
    with pytest.raises(ValidationError):
        frame(claimer=entry("EntID_9", "Darth Sidious", root_uid="L0C0YYYYY"))


def test_missing_required_field_rejected():
    with pytest.raises(ValidationError):
        OutputClaimFrame(root_uid=ROOT, claim_id="CL1")


def test_frames_differing_only_in_claim_id_are_not_equal():
    # equality includes claim_id, so de-duplication needs a key without it
    assert frame(claim_id="A") != frame(claim_id="B")


@pytest.mark.parametrize("mention", ["default: document author", "author"])
def test_author_claimer_is_written_as_author(mention):
    # eval KBs call the author "default: document author" (EntID_200); gold uses "author"
    row = dict(zip(OUTPUT_COLUMNS, frame(claimer=entry("EntID_200", mention)).to_row()))
    assert row["claimer"] == "author"


def test_author_mapping_applies_to_claimer_only():
    # the mapping must not touch other KB-backed columns
    author = entry("EntID_200", "default: document author")
    row = dict(zip(OUTPUT_COLUMNS, frame(claimer=author, claim_medium=author).to_row()))
    assert row["claimer"] == "author"
    assert row["claim_medium"] == "default: document author"
