"""Tests for read_annotated_claim_frames, using small synthetic files (no LDC data)."""

from pathlib import Path

import pytest

from crux.domain.claim import EpistemicStatus
from crux.domain.ldc_time import ClaimDatetime
from crux.domain.topic import ClaimTemplate
from crux.ingestion.issues import IssueType
from crux.ingestion.read_claim_frames import REQUIRED_COLUMNS, read_annotated_claim_frames

TEMPLATES = (
    ClaimTemplate(template_id="C308", topic="Curing/Preventing/Destroying the Virus",
                  subtopic="Curing the virus", template_text="X will cure COVID-19"),
    ClaimTemplate(template_id="C319", topic="Origin of the Virus",
                  subtopic="Animals associated with the origin of the virus", template_text="Animal-X is associated/involved with the origin of COVID-19"),
)

BASE = {
    "root_uid": "R1", "claim_id": "CLR1.000001",
    "topic": "Curing/Preventing/Destroying the Virus", "subtopic": "Curing the virus", "claim_template": "X will cure COVID-19",
    "x_variable": "the force", "qnode_x_variable_identity": "NILQ1", "qnode_x_variable_type": "Q10987 | Q2095",
    "description": "the author says the force does not cure COVID-19", "claim_semantics": "VM1",
    "claimer": "author", "qnode_claimer_identity": "NILQ2", "qnode_claimer_type": "Q482980", "claimer_provenance": "EMPTY_NA",
    **{f"{c}{s}": "EMPTY_NA" for s in ("", "_1", "_2")
       for c in ("claimer_affiliation", "qnode_claimer_affiliation_identity", "qnode_claimer_affiliation_type")},
    "epistemic_status": "false-certain", "sentiment_status": "neutral-unknown", "claim_datetime": "on 2020-03-xxTxx:xx:xx",
    "claim_location": "EMPTY_NA", "qnode_claim_location_identity": "EMPTY_NA",
    "qnode_claim_location_type": "EMPTY_NA", "claim_location_provenance": "EMPTY_NA",
    "claim_medium": "EMPTY_NA", "qnode_claim_medium_identity": "EMPTY_NA",
    "qnode_claim_medium_type": "EMPTY_NA", "claim_medium_provenance": "EMPTY_NA",
    "associated_kes": "VM1,RM2",
}


def row(**overrides: str) -> dict[str, str]:
    return {**BASE, **overrides}


def write(tmp_path: Path, rows: list[dict[str, str]], columns: tuple[str, ...] = REQUIRED_COLUMNS) -> Path:
    p = tmp_path / "claim_frames.tab"
    lines = ["\t".join(columns)] + ["\t".join(r[c] for c in columns) for r in rows]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def read(tmp_path, *rows, **kwargs):
    return read_annotated_claim_frames(write(tmp_path, list(rows), **kwargs), TEMPLATES)


def test_header_has_35_columns():
    assert len(REQUIRED_COLUMNS) == len(set(REQUIRED_COLUMNS)) == 35


def test_minimal_row(tmp_path):
    (f,), issues = read(tmp_path, row())
    assert issues == []
    assert f.claim_template == TEMPLATES[0]
    assert f.x_variable.qnode_type_ids == ("Q10987", "Q2095")       # " | " separated
    assert f.claimer.provenance is None and f.claimer.affiliations == ()
    assert f.epistemic_status is EpistemicStatus.FALSE_CERTAIN
    assert f.claim_datetime == ClaimDatetime.parse("on 2020-03-xxTxx:xx:xx")
    assert (f.claim_location, f.claim_medium) == (None, None)
    assert f.associated_kes == ("VM1", "RM2")


def test_affiliations_location_medium(tmp_path):
    (f,), issues = read(tmp_path, row(
        claimer_affiliation="WHO", qnode_claimer_affiliation_identity="Q7817", qnode_claimer_affiliation_type="Q484652",
        claimer_affiliation_2="UN", qnode_claimer_affiliation_type_2="Q484652",       # identity EMPTY_NA
        claim_location="Geneva", qnode_claim_location_identity="Q71", qnode_claim_location_type="Q515",
        claim_medium="Twitter", qnode_claim_medium_identity="Q918", qnode_claim_medium_type="Q3220391",
        claim_medium_provenance="tweeted",
    ))
    assert issues == []
    assert [(a.name, a.qnode_identity_id) for a in f.claimer.affiliations] == [("WHO", "Q7817"), ("UN", None)]
    assert f.claim_location.name == "Geneva" and f.claim_location.provenance is None
    assert f.claim_medium.provenance == "tweeted"


def test_unknown_datetime_is_none(tmp_path):
    (f,), _ = read(tmp_path, row(claim_datetime="EMPTY_NA"))
    assert f.claim_datetime is None


def test_template_lookup_by_topic_and_text(tmp_path):
    frames, issues = read(tmp_path,
                          row(claim_id="A", topic="Origin of the Virus", subtopic="Animals associated with the origin of the virus",
                              claim_template="Animal-X is associated/involved with the origin of COVID-19"),
                          row(claim_id="B", claim_template="X cures covid-19"),          # not verbatim
                          row(claim_id="C", topic="Origin of the Virus"))                # wrong topic for the text
    assert [f.claim_template.template_id for f in frames] == ["C319"]
    assert [i.location for i in issues if i.issue_type is IssueType.ERROR] == ["line 3", "line 4"]


def test_subtopic_mismatch_is_an_error(tmp_path):
    frames, issues = read(tmp_path, row(subtopic="Cure"))
    assert frames == ()
    assert [(i.issue_type, i.location) for i in issues] == [(IssueType.ERROR, "line 2")]


def test_affiliation_qnodes_without_name_are_reported(tmp_path):
    # the affiliation is dropped, the frame is kept
    (f,), issues = read(tmp_path, row(qnode_claimer_affiliation_identity_1="Q7817"))
    assert f.claimer.affiliations == ()
    assert [i.issue_type for i in issues] == [IssueType.ERROR]


def test_empty_affiliation_slots_are_skipped(tmp_path):
    # a name in the third slot only: the empty first and second slots must not become affiliations
    (f,), issues = read(tmp_path, row(claimer_affiliation_2="WHO"))
    assert issues == []
    assert [a.name for a in f.claimer.affiliations] == ["WHO"]


@pytest.mark.parametrize("overrides", [
    {"claim_datetime": "sometime in 2020"},           # malformed datetime
    {"epistemic_status": "certain"},                  # not an EpistemicStatus
    {"qnode_claimer_type": "EMPTY_NA"},               # claimer needs a type Q node
    {"qnode_x_variable_type": "Q1 |"},                # empty piece
    {"claim_semantics": "VM9"},                       # not in associated_kes
    {"description": "EMPTY_NA"},                     # required fields must not take EMPTY_NA as a value
    {"claimer": "EMPTY_NA"},
])
def test_bad_row_is_skipped_with_an_error(tmp_path, overrides):
    frames, issues = read(tmp_path, row(**overrides), row(claim_id="CLR1.000002"))
    assert [f.claim_id for f in frames] == ["CLR1.000002"]
    assert [(i.issue_type, i.location) for i in issues] == [(IssueType.ERROR, "line 2")]
    assert issues[0].message.startswith("CLR1.000001")


def test_duplicate_claim_id(tmp_path):
    frames, issues = read(tmp_path, row(), row(x_variable="ginger"))
    assert [f.x_variable.name for f in frames] == ["the force"]
    assert "first at line 2" in issues[0].message


def test_wrong_field_count(tmp_path):
    p = write(tmp_path, [row()])
    p.write_text(p.read_text(encoding="utf-8") + "R1\tCLR1.000002\n", encoding="utf-8")
    frames, issues = read_annotated_claim_frames(p, TEMPLATES)
    assert len(frames) == 1
    assert [(i.location, i.message) for i in issues] == [("line 3", "missing required column value")]


def test_missing_column(tmp_path):
    frames, issues = read(tmp_path, row(), columns=REQUIRED_COLUMNS[:-1])
    assert frames == ()
    assert issues[0].location == "header" and "associated_kes" in issues[0].message
