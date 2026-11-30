from pathlib import Path

from crux.ingestion.issues import IssueType
from crux.ingestion.read_topic_list import index_by_text, read_topic_list

HEADER = "ID\tsubtopic\ttopic\tTemplate\n"
GOOD = "C303\tWho contracts the virus\tContracting the virus\tX can catch COVID-19\n"


def write(tmp_path: Path, text: str, *, bom: bool = False) -> Path:
    p = tmp_path / "topic_list.txt"
    p.write_text(("﻿" if bom else "") + text, encoding="utf-8")
    return p


def test_reads_templates(tmp_path):
    p = write(tmp_path, HEADER + GOOD
              + "C311\tCharacterizations of coronavirus\tCharacterizations of the Virus\tSARS-CoV-2 is X\n")
    templates, issues = read_topic_list(p)
    assert issues == []
    assert [t.template_id for t in templates] == ["C303", "C311"]
    assert index_by_text(templates)[("Characterizations of the Virus", "SARS-CoV-2 is X")].template_id == "C311"


def test_bom_and_blank_lines(tmp_path):
    templates, issues = read_topic_list(write(tmp_path, HEADER + GOOD + "\n\t\t\t\n", bom=True))
    assert issues == [] and len(templates) == 1


def test_values_are_kept_verbatim(tmp_path):
    # "NA" must stay a string and quote characters must not be stripped
    templates, issues = read_topic_list(write(tmp_path, HEADER + 'C303\tNA\tContracting the virus\t"X" can catch COVID-19\n'))
    assert issues == []
    assert templates[0].subtopic == "NA"
    assert templates[0].template_text == '"X" can catch COVID-19'


def test_issues_report_file_line_numbers(tmp_path):
    text = (HEADER + GOOD                                                             # lines 1-2
            + "\n"                                                                    # line 3 (blank)
            + "C304\tWhat transmits\tTransmitting the virus\tCOVID-19 is transmitted\n"  # line 4: no X
            + "C305\ta\tb\tX c\textra\n")                                             # line 5: extra field
    templates, issues = read_topic_list(write(tmp_path, text))
    by_location = {i.location: i for i in issues}
    assert "exactly one X" in by_location["line 4"].message
    assert "extra fields" in by_location["line 5"].message
    assert all(i.issue_type is IssueType.ERROR and isinstance(i.source, str) for i in issues)


def test_duplicates_reported(tmp_path):
    dup = "C303\tWhat contracts the virus\tContracting the virus\tX may catch COVID-19\n"
    templates, issues = read_topic_list(write(tmp_path, HEADER + GOOD + dup))
    assert any("duplicate template_id" in i.message for i in issues)


def test_missing_column(tmp_path):
    p = write(tmp_path, "ID\ttopic\tTemplate\nC303\tContracting the virus\tX can catch COVID-19\n")
    templates, issues = read_topic_list(p)
    assert templates == ()
    assert issues[0].location == "header" and "missing columns" in issues[0].message


def test_header_only_file(tmp_path):
    templates, _ = read_topic_list(write(tmp_path, HEADER))
    assert templates == ()
