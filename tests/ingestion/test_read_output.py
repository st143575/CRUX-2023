"""Tests for read_output, using small synthetic files (no LDC data)."""

from pathlib import Path

from crux.domain.output import OUTPUT_COLUMNS
from crux.ingestion.issues import IssueType
from crux.ingestion.read_output import read_output_claim_frames

ROW = ("R1", "CLR1.000001", "Curing/Preventing/Destroying the Virus", "X will cure COVID-19", "bier", "author",
       "false-certain", "EMPTY_NA", "neutral-unknown", "after 2020-02-xxTxx:xx:xx", "EMPTY_NA", "EMPTY_NA")


def write(tmp_path: Path, lines: list[tuple[str, ...]], header: tuple[str, ...] = OUTPUT_COLUMNS) -> Path:
    p = tmp_path / "R1.tab"
    p.write_text("\n".join("\t".join(r) for r in [header, *lines]) + "\n", encoding="utf-8")
    return p


def with_id(n: int) -> tuple[str, ...]:
    return (ROW[0], f"CLR1.{n:06d}", *ROW[2:])


def test_rows_are_kept_verbatim(tmp_path):
    odd = ("R1", "CLR1.000002", "T", 'X "quoted"', " spaced ", "Author", "true-certain", "", "neutral-unknown",
           "EMPTY_NA", "EMPTY_NA", "EMPTY_NA")
    rows, issues = read_output_claim_frames(write(tmp_path, [ROW, odd]))
    assert rows == (ROW, odd)                       # no stripping, no quote removal, no case change
    assert [(i.issue_type, i.location) for i in issues] == [(IssueType.WARNING, "line 3")]   # the empty cell


def test_columns_are_reordered_to_output_order(tmp_path):
    header = tuple(reversed(OUTPUT_COLUMNS))
    rows, issues = read_output_claim_frames(write(tmp_path, [tuple(reversed(ROW))], header=header))
    assert rows == (ROW,) and issues == []


def test_extra_column_is_ignored(tmp_path):
    rows, issues = read_output_claim_frames(write(tmp_path, [(*ROW, "0.9")], header=(*OUTPUT_COLUMNS, "score")))
    assert rows == (ROW,)
    assert [i.issue_type for i in issues] == [IssueType.WARNING]


def test_missing_column(tmp_path):
    rows, issues = read_output_claim_frames(write(tmp_path, [ROW[:-1]], header=OUTPUT_COLUMNS[:-1]))
    assert rows == ()
    assert issues[0].location == "header" and "claim_medium" in issues[0].message


def test_wrong_field_count_and_duplicate_claim_id(tmp_path):
    rows, issues = read_output_claim_frames(write(tmp_path, [with_id(1), ROW[:-1], with_id(1), with_id(2)]))
    assert [r[1] for r in rows] == ["CLR1.000001", "CLR1.000002"]
    assert [(i.issue_type, i.location) for i in issues] == [(IssueType.ERROR, "line 3"), (IssueType.ERROR, "line 4")]
    assert "first at line 2" in issues[1].message


def test_blank_lines_are_skipped_with_a_warning(tmp_path):
    p = tmp_path / "R1.tab"
    p.write_text("\t".join(OUTPUT_COLUMNS) + "\n" + "\t".join(ROW) + "\n\n", encoding="utf-8")
    rows, issues = read_output_claim_frames(p)
    assert rows == (ROW,)
    assert [(i.issue_type, i.message) for i in issues] == [(IssueType.WARNING, "empty row")]


def test_duplicate_column_names(tmp_path):
    rows, issues = read_output_claim_frames(write(tmp_path, [(*ROW, "x")], header=(*OUTPUT_COLUMNS, "topic")))
    assert rows == ()
    assert issues[0].location == "header" and "duplicate" in issues[0].message


def test_one_file_with_many_documents(tmp_path):
    # the gold is one .tab file for all documents
    other = ("R2", "CLR2.000001", *ROW[2:])
    rows, issues = read_output_claim_frames(write(tmp_path, [ROW, other]))
    assert [r[0] for r in rows] == ["R1", "R2"] and issues == []


def test_empty_file(tmp_path):
    p = tmp_path / "R1.tab"
    p.write_text("", encoding="utf-8")
    rows, issues = read_output_claim_frames(p)
    assert rows == ()
    assert [(i.issue_type, i.message) for i in issues] == [(IssueType.ERROR, "empty file")]


def test_header_only_file_has_no_rows_and_no_issues(tmp_path):
    # a system that outputs nothing for a document is valid
    assert read_output_claim_frames(write(tmp_path, [])) == ((), [])
