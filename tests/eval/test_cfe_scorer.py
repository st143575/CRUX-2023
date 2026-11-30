from __future__ import annotations

from pathlib import Path

import pytest

from crux.domain.missing_value import EMPTY_NA
from crux.domain.output import OUTPUT_COLUMNS, OutputClaimFrameFields as Row
from crux.eval.base import PRF, Scorer
from crux.eval.cfe_scorer import (
    CLAIM_FIELDS_WEIGHTS,
    CFEReport,
    CFEScorer,
    ScoringInputError,
    normalize_claim_datetime,
    score_claim_frame_files,
)


def row(claim_id: str, root_uid: str = "D1", **fields: str) -> Row:
    values = dict(
        root_uid=root_uid, claim_id=claim_id,
        topic="Curing/Preventing/Destroying the Virus", claim_template="X will cure COVID-19",
        x_variable="the force", claimer="Darth Sidious",
        epistemic_status="true-certain", claimer_affiliation="Sith",
        sentiment_status="neutral-unknown", claim_datetime="on xxxx-04-04Txx:xx:xx",
        claim_location="Tatooine", claim_medium="HoloNet News",
    )
    values.update(fields)
    return Row(**values)


###############################################################################
#                                   Setup                                     #
###############################################################################

def test_weights_cover_scorable_fields_and_sum_to_one():
    assert set(CLAIM_FIELDS_WEIGHTS) == set(OUTPUT_COLUMNS) - {"root_uid", "claim_id"}
    assert sum(CLAIM_FIELDS_WEIGHTS.values()) == pytest.approx(1.0)


def test_cfe_scorer_satisfies_scorer_protocol():
    scorer: Scorer[Row, CFEReport] = CFEScorer()     # checked by the type checker
    assert isinstance(scorer.score([], []), CFEReport)


@pytest.mark.parametrize("kwargs", [
    {"weights": {"no_such_field": 1.0}},
    {"gate_fields": ("root_uid",)},
    {"weights": {"topic": -1.0, "claimer": 2.0}},
    {"weights": {"topic": 0.0}},
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        CFEScorer(**kwargs)


def test_prf_zero_division_is_zero():
    assert PRF(0, 0, 0).to_dict() == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": 0}


###############################################################################
#                              Primary metric                                 #
###############################################################################

def test_perfect_match():
    gold = [row("g1"), row("g2", x_variable="garlic"), row("g3", root_uid="D2")]
    pred = [g._replace(claim_id=f"p{i}") for i, g in enumerate(gold)]
    report = CFEScorer().score(pred, gold)
    assert (report.precision, report.recall, report.f1) == (1.0, 1.0, 1.0)
    assert report.weighted_accuracy == pytest.approx(1.0)


def test_duplicates_and_claims_in_unannotated_documents_are_false_positives():
    # Regression test for the official sample scorer, which scored this output P = R = F1 = 1.
    gold = [row("g1", x_variable="X1"), row("g2", x_variable="X2"), row("g3", root_uid="D2")]
    pred = [row(f"p{i}", x_variable="X1") for i in range(3)] + [row("p3", root_uid="D3"), row("p4", root_uid="D3")]
    report = CFEScorer().score(pred, gold)
    assert (report.claims.tp, report.claims.fp, report.claims.fn) == (1, 4, 2)
    assert report.precision == pytest.approx(0.2)
    assert report.recall == pytest.approx(1 / 3)
    assert report.f1 == pytest.approx(0.25)


@pytest.mark.parametrize("field", ["topic", "claim_template", "x_variable"])
def test_gate_field_mismatch_scores_zero(field):
    report = CFEScorer().score([row("p", **{field: "something else"})], [row("g")])
    assert report.claims.tp == 0
    assert report.f1 == 0.0
    assert report.weighted_accuracy == 0.0


@pytest.mark.parametrize(("field", "expected"), [
    ("claimer", 0.81), ("epistemic_status", 0.84), ("claimer_affiliation", 0.98),
    ("sentiment_status", 0.98), ("claim_datetime", 0.98), ("claim_location", 0.99), ("claim_medium", 0.99),
])
def test_other_field_mismatch_is_still_tp_but_lowers_accuracy(field, expected):
    value = "on 2020-01-01Txx:xx:xx" if field == "claim_datetime" else "something else"
    report = CFEScorer().score([row("p", **{field: value})], [row("g")])
    assert report.claims.tp == 1
    assert report.weighted_accuracy == pytest.approx(expected)


def test_claims_are_only_matched_within_the_same_document():
    report = CFEScorer().score([row("p", root_uid="D1")], [row("g", root_uid="D2")])
    assert report.claims.tp == 0


def test_alignment_is_one_to_one_and_prefers_the_better_pair():
    gold = [row("g")]
    pred = [row("p_worse", claimer="someone else"), row("p_better")]
    report = CFEScorer().score(pred, gold)
    assert report.claims.tp == 1
    assert [(a.pred_claim_id, a.gold_claim_id) for a in report.alignments] == [("p_better", "g")]
    assert report.weighted_accuracy == pytest.approx(1.0)


def test_alignment_maximizes_total_weight_across_pairs():
    # Pair weights: p1-g1 0.84, p1-g2 0.81, p2-g1 1.00, p2-g2 0.65.
    # Greedy in input order (p1 -> g1, p2 -> g2) totals 1.49; the optimum (p1 -> g2, p2 -> g1) totals 1.81.
    gold = [row("g1", claimer="A"), row("g2", claimer="B", epistemic_status="unknown")]
    pred = [row("p1", claimer="A", epistemic_status="unknown"), row("p2", claimer="A")]
    report = CFEScorer().score(pred, gold)
    assert {(a.pred_claim_id, a.gold_claim_id) for a in report.alignments} == {("p1", "g2"), ("p2", "g1")}
    assert report.weighted_accuracy == pytest.approx((0.81 + 1.0) / 2)


def test_empty_inputs():
    assert CFEScorer().score([], []).f1 == 0.0
    report = CFEScorer().score([row("p")], [])
    assert (report.claims.fp, report.precision) == (1, 0.0)
    report = CFEScorer().score([], [row("g")])
    assert (report.claims.fn, report.recall) == (1, 0.0)


###############################################################################
#                               Normalization                                 #
###############################################################################

@pytest.mark.parametrize(("raw", "expected"), [
    ("unknown", EMPTY_NA),
    ("EMPTY_NA", EMPTY_NA),
    ("", EMPTY_NA),
    ("on xxxx-xx-xxTxx:xx:xx", EMPTY_NA),
    (" after XXXX-04-13TXX:XX:XX ", "after xxxx-04-13Txx:xx:xx"),
    ("sometime in spring", "sometime in spring"),      # malformed: kept, not an exception
    ("on xxxx-02-30Txx:xx:xx", "on xxxx-02-30Txx:xx:xx"),  # invalid date: kept, not an exception
])
def test_normalize_claim_datetime(raw, expected):
    assert normalize_claim_datetime(raw) == expected


@pytest.mark.parametrize(("pred_fields", "gold_fields"), [
    ({"claim_datetime": "unknown"}, {"claim_datetime": "EMPTY_NA"}),
    ({"claim_datetime": "on XXXX-04-04TXX:XX:XX"}, {"claim_datetime": "on xxxx-04-04Txx:xx:xx"}),
    ({"claimer": "default: document author"}, {"claimer": "author"}),
    ({"claim_location": ""}, {"claim_location": "EMPTY_NA"}),
    ({"x_variable": " the force "}, {}),
])
def test_equivalent_spellings_match(pred_fields, gold_fields):
    report = CFEScorer().score([row("p", **pred_fields)], [row("g", **gold_fields)])
    assert report.weighted_accuracy == pytest.approx(1.0)


def test_without_normalization_raw_strings_are_compared():
    pred, gold = [row("p", claim_datetime="unknown")], [row("g", claim_datetime="EMPTY_NA")]
    report = CFEScorer(normalize=None).score(pred, gold)
    assert report.weighted_accuracy == pytest.approx(0.98)


###############################################################################
#                             Secondary metric                                #
###############################################################################

def test_secondary_metric_ignore_empty_na():
    gold = [row("g", claim_location=EMPTY_NA, claim_medium="CNN")]
    pred = [row("p", claim_location=EMPTY_NA, claim_medium=EMPTY_NA)]

    ignoring = CFEScorer(ignore_empty_na=True).score(pred, gold).fields
    assert ignoring["claim_location"] == PRF(tp=0, n_pred=0, n_gold=0)
    assert ignoring["claim_medium"] == PRF(tp=0, n_pred=0, n_gold=1)

    counting = CFEScorer(ignore_empty_na=False).score(pred, gold).fields
    assert counting["claim_location"] == PRF(tp=1, n_pred=1, n_gold=1)
    assert counting["claim_medium"] == PRF(tp=0, n_pred=1, n_gold=1)


def test_secondary_metric_uses_unique_values_per_document():
    gold = [row("g1", x_variable="garlic"), row("g2", x_variable="garlic", claimer="B"), row("g3", root_uid="D2", x_variable="ginger")]
    pred = [row("p1", x_variable="garlic"), row("p2", root_uid="D2", x_variable="garlic")]
    x = CFEScorer().score(pred, gold).fields["x_variable"]
    # gold: {(D1, garlic), (D2, ginger)}; pred: {(D1, garlic), (D2, garlic)}
    assert x == PRF(tp=1, n_pred=2, n_gold=2)


def test_secondary_metric_is_independent_of_alignment():
    # Same claimer value in the document, although the claim itself is not matched.
    report = CFEScorer().score([row("p", x_variable="other")], [row("g")])
    assert report.claims.tp == 0
    assert report.fields["claimer"].f1 == 1.0


###############################################################################
#                                 From files                                  #
###############################################################################

GOLD_DEV_SAMPLE = """\
root_uid\tclaim_id\ttopic\tsubtopic\tclaim_template\tx_variable\tclaimer\tepistemic_status\tclaimer_affiliation\tsentiment_status\tclaim_datetime\tclaim_location\tclaim_medium
L0C0XXXXX\tCLL0C0XXXXX.000001\tCuring/Preventing/Destroying the Virus\tCuring the virus\tX will cure COVID-19\tthe force\tYoda\tfalse-certain\tJedi\tneutral-unknown\tafter xxxx-04-13Txx:xx:xx\tEMPTY_NA\tHoloNet & Broadcasts
L0C0YYYYY\tCLL0C0YYYYY.000010\tOrigin of the Virus\tAnimals associated with the origin of the virus\tAnimal-X is associated/involved with the origin of COVID-19\tbats\tauthor\tunknown\tEMPTY_NA\tneutral-unknown\tEMPTY_NA\tEMPTY_NA\tEMPTY_NA
"""

PRED_HEADER = "\t".join(OUTPUT_COLUMNS)
PRED_ROWS = [
    "L0C0XXXXX\tsys1\tCuring/Preventing/Destroying the Virus\tX will cure COVID-19\tthe force\tYoda\tfalse-certain\tJedi\tneutral-unknown\tafter xxxx-04-13Txx:xx:xx\tEMPTY_NA\tHoloNet & Broadcasts",
    "L0C0YYYYY\tsys2\tOrigin of the Virus\tAnimal-X is associated/involved with the origin of COVID-19\tbats\tdefault: document author\tunknown\tEMPTY_NA\tneutral-unknown\tunknown\tEMPTY_NA\tEMPTY_NA",
]


@pytest.fixture
def gold_file(tmp_path: Path) -> Path:
    path = tmp_path / "gold.tab"
    path.write_text(GOLD_DEV_SAMPLE, encoding="utf-8")
    return path


@pytest.fixture
def scorer() -> CFEScorer:
    return CFEScorer()


def write_pred(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "pred.tab"
    path.write_text("\n".join([PRED_HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def test_score_files_with_dev_gold_format(tmp_path, gold_file, scorer):
    report, issues = score_claim_frame_files(write_pred(tmp_path, PRED_ROWS), gold_file, scorer)
    assert (report.precision, report.recall) == (1.0, 1.0)
    assert report.weighted_accuracy == pytest.approx(1.0)
    assert any("subtopic" in i.message for i in issues)     # extra gold column only warns


def test_score_files_strict_and_lenient(tmp_path, gold_file, scorer):
    pred_file = write_pred(tmp_path, [*PRED_ROWS, "L0C0YYYYY\tsys3\ttoo few columns"])
    with pytest.raises(ScoringInputError):
        score_claim_frame_files(pred_file, gold_file, scorer)

    report, _ = score_claim_frame_files(pred_file, gold_file, scorer, strict=False)
    assert report.n_pred_unparsed == 1
    assert (report.claims.tp, report.claims.fp, report.claims.fn) == (2, 1, 0)


def test_score_files_gold_errors_always_raise(tmp_path, gold_file, scorer):
    gold_file.write_text(GOLD_DEV_SAMPLE + "L0C0YYYYY\tbroken row\n", encoding="utf-8")
    with pytest.raises(ScoringInputError):
        score_claim_frame_files(write_pred(tmp_path, PRED_ROWS), gold_file, scorer, strict=False)


def test_score_files_unreadable_system_file_raises(tmp_path, gold_file, scorer):
    pred_file = tmp_path / "pred.tab"
    pred_file.write_text("root_uid\tclaim_id\n", encoding="utf-8")
    with pytest.raises(ScoringInputError):
        score_claim_frame_files(pred_file, gold_file, scorer, strict=False)


def test_score_files_restricted_to_documents(tmp_path, gold_file, scorer):
    report, _ = score_claim_frame_files(write_pred(tmp_path, PRED_ROWS), gold_file, scorer, root_uids=["L0C0YYYYY"])
    assert (report.claims.n_pred, report.claims.n_gold, report.claims.tp) == (1, 1, 1)
