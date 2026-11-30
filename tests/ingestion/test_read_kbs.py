"""Tests for read_kbs, using small synthetic KB files (no LDC data)."""

from pathlib import Path

from crux.ingestion.issues import IssueType
from crux.ingestion.read_kbs import read_kb_file, read_kbs

HEADER = "entID,entity_mention\n"
AUTHOR_ROW = "EntID_200,default: document author\n"


def write_kb(directory: Path, root_uid: str, body: str, *, header: str = HEADER, bom: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / f"{root_uid}.csv"
    p.write_text(("\ufeff" if bom else "") + header + body, encoding="utf-8")
    return p


def errors(issues):
    return [i for i in issues if i.issue_type is IssueType.ERROR]


def test_reads_entries_in_file_order(tmp_path):
    p = write_kb(tmp_path, "R1", "EntID_0,Masks\nEntID_1,Spain\n" + AUTHOR_ROW)
    kb, issues = read_kb_file(p)
    assert issues == []
    assert kb is not None
    assert kb.root_uid == "R1"                      # taken from the file name
    assert [(e.ent_id, e.entity_mention) for e in kb.entries] == [
        ("EntID_0", "Masks"), ("EntID_1", "Spain"), ("EntID_200", "default: document author")]
    assert all(e.root_uid == "R1" for e in kb.entries)


def test_quoted_mention_with_comma(tmp_path):
    p = write_kb(tmp_path, "R1", 'EntID_0,"people, aged six and over"\n' + AUTHOR_ROW)
    kb, issues = read_kb_file(p)
    assert issues == []
    assert kb.entries[0].entity_mention == "people, aged six and over"


def test_mixed_script_mention_kept_verbatim(tmp_path):
    # Cyrillic С, Ш followed by a Latin A
    p = write_kb(tmp_path, "R1", "EntID_5,СШA\n" + AUTHOR_ROW, bom=True)
    kb, issues = read_kb_file(p)
    assert issues == []
    assert kb.entries[0].entity_mention == "СШA"


def test_duplicate_mentions_are_allowed(tmp_path):
    p = write_kb(tmp_path, "R1", "EntID_1,Spain\nEntID_16,Spain\n" + AUTHOR_ROW)
    kb, issues = read_kb_file(p)
    assert issues == []
    assert [e.ent_id for e in kb.entries if e.entity_mention == "Spain"] == ["EntID_1", "EntID_16"]


def test_duplicate_ent_id_keeps_first(tmp_path):
    p = write_kb(tmp_path, "R1", "EntID_1,Spain\nEntID_1,Portugal\n" + AUTHOR_ROW)
    kb, issues = read_kb_file(p)
    assert [e.entity_mention for e in kb.entries if e.ent_id == "EntID_1"] == ["Spain"]
    (err,) = errors(issues)
    assert err.location == "line 3" and "first at line 2" in err.message


def test_bad_rows_are_reported_with_line_numbers(tmp_path):
    p = write_kb(tmp_path, "R1",
                 "EntID_0,Masks\n"            # line 2
                 "EntID_1,\n"                 # line 3: empty mention
                 ",Spain\n"                   # line 4: empty entID
                 "EntID_2,a,b\n"              # line 5: extra field
                 + AUTHOR_ROW)
    kb, issues = read_kb_file(p)
    assert [e.ent_id for e in kb.entries] == ["EntID_0", "EntID_200"]
    assert {i.location for i in errors(issues)} == {"line 3", "line 4", "line 5"}


def test_missing_author_not_added_by_default(tmp_path):
    p = write_kb(tmp_path, "R1", "EntID_0,Masks\n")
    kb, issues = read_kb_file(p)
    assert [e.ent_id for e in kb.entries] == ["EntID_0"]
    assert issues == []


def test_missing_author_added_when_requested(tmp_path):
    p = write_kb(tmp_path, "R1", "EntID_0,Masks\n")
    kb, issues = read_kb_file(p, ensure_author=True)
    author = kb.entries[-1]
    assert (author.ent_id, author.entity_mention, author.is_author) == ("EntID_200", "default: document author", True)
    assert [i.issue_type for i in issues] == [IssueType.WARNING]


def test_added_author_collision_is_an_error_not_silent(tmp_path):
    # Not seen in the dev or eval KBs; if it ever happens, the KB is rejected with an error.
    p = write_kb(tmp_path, "R1", "EntID_0,Masks\nEntID_200,WHO\n")
    kb, issues = read_kb_file(p, ensure_author=True)
    assert kb is None
    assert any("duplicate" in i.message for i in errors(issues))


def test_read_kbs_missing_directory_is_an_error(tmp_path):
    kbs, issues = read_kbs(tmp_path / "no_such_dir")
    assert kbs == {}
    assert [(i.issue_type, i.message) for i in issues] == [(IssueType.ERROR, "directory not found")]


def test_dev_style_author_is_recognised(tmp_path):
    p = write_kb(tmp_path, "R1", "EntID_7,author\nEntID_0,Masks\n")
    kb, issues = read_kb_file(p, ensure_author=True)
    assert issues == []
    assert [e.ent_id for e in kb.entries if e.is_author] == ["EntID_7"]


def test_surrounding_whitespace_is_reported(tmp_path):
    p = write_kb(tmp_path, "R1", "EntID_0, Masks \n" + AUTHOR_ROW)
    kb, issues = read_kb_file(p)
    assert kb.entries[0].entity_mention == "Masks"
    assert [i.issue_type for i in issues] == [IssueType.WARNING]


def test_missing_column(tmp_path):
    p = write_kb(tmp_path, "R1", "EntID_0\n", header="entID\n")
    kb, issues = read_kb_file(p)
    assert kb is None
    assert issues[0].location == "header" and "missing columns" in issues[0].message


def test_empty_kb_is_a_warning(tmp_path):
    # e.g. a header-only file, or one whose rows were all rejected
    p = write_kb(tmp_path, "R1", "")
    kb, issues = read_kb_file(p)
    assert kb is not None and kb.entries == ()
    assert [(i.issue_type, i.message) for i in issues] == [(IssueType.WARNING, "KB has no entries")]


def test_read_kbs_all_files_sorted_and_found_recursively(tmp_path):
    write_kb(tmp_path / "b", "R2", "EntID_0,Masks\n" + AUTHOR_ROW)
    write_kb(tmp_path / "a" / "nested", "R1", "EntID_0,Spain\n" + AUTHOR_ROW)
    kbs, issues = read_kbs(tmp_path)
    assert issues == []
    assert list(kbs) == ["R1", "R2"]


def test_read_kbs_with_requested_root_uids(tmp_path):
    for r in ("R1", "R2", "R3"):
        write_kb(tmp_path, r, "EntID_0,Masks\n" + AUTHOR_ROW)
    kbs, issues = read_kbs(tmp_path, root_uids=["R2", "R1", "R9"])
    assert list(kbs) == ["R2", "R1"]                  # requested order
    assert any(i.issue_type is IssueType.ERROR and i.location == "R9" for i in issues)
    assert any(i.issue_type is IssueType.WARNING and "R3" in i.message for i in issues)


def test_read_kbs_duplicate_files(tmp_path):
    write_kb(tmp_path / "a", "R1", "EntID_0,Masks\n" + AUTHOR_ROW)
    write_kb(tmp_path / "b", "R1", "EntID_0,Spain\n" + AUTHOR_ROW)
    kbs, issues = read_kbs(tmp_path)
    assert kbs["R1"].entries[0].entity_mention == "Masks"    # the first file (sorted path) wins
    assert any("duplicate file" in i.message for i in errors(issues))
