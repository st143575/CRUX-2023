"""Tests for read_documents, using small synthetic LTF / RSD / parent_children files (no LDC data)."""

import hashlib
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from crux.domain.document import ImageChildAsset, TextChildAsset
from crux.ingestion.issues import IssueType
from crux.ingestion.read_documents import index_files, read_documents

COLUMNS = ("catalog_id", "version", "parent_uid", "child_uid", "url", "child_asset_type", "topic",
           "lang_id", "lang_manual", "rel_pos", "wrapped_md5", "unwrapped_md5",
           "download_date", "content_date", "status_in_corpus")
URL = "https://example.org/news/1"


def pc_row(child_uid, asset_type, rel_pos, *, parent="R1", lang="n/a", content_date="n/a",
           status="present", md5="m", url=URL):
    values = dict(catalog_id="LDC0000", version="V1", parent_uid=parent, child_uid=child_uid, url=url,
                  child_asset_type=asset_type, topic="C303", lang_id=lang, lang_manual=lang,
                  rel_pos=rel_pos, wrapped_md5="w", unwrapped_md5=md5, download_date="2021-03-02",
                  content_date=content_date, status_in_corpus=status)
    return "\t".join(values[c] for c in COLUMNS)


def write_text_asset(root: Path, child_uid: str, segments: list[str], *, lang="eng",
                     tamper_rsd=False, tamper_seg=False) -> str:
    """Write <child_uid>.ltf.xml and <child_uid>.rsd.txt; the text starts with "\n" like real RSD files."""
    text, spans = "\n", []
    for s in segments:
        spans.append((len(text), len(text) + len(s) - 1))
        text += s + "\n\n"
    seg_xml = "".join(
        f'<SEG id="segment-{i}" start_char="{a}" end_char="{b + (1 if tamper_seg and i == 0 else 0)}">'
        f"<ORIGINAL_TEXT>{escape(s)}</ORIGINAL_TEXT></SEG>\n"
        for i, (s, (a, b)) in enumerate(zip(segments, spans))
    )
    ltf = (f'<?xml version="1.0" encoding="UTF-8"?>\n<LCTL_TEXT lang="{lang}">\n'
           f'<DOC id="{child_uid}" lang="{lang}" raw_text_char_length="{len(text)}" '
           f'raw_text_md5="{hashlib.md5(text.encode("utf-8")).hexdigest()}">\n<TEXT>\n{seg_xml}</TEXT>\n</DOC>\n</LCTL_TEXT>\n')
    (root / "ltf").mkdir(exist_ok=True)
    (root / "rsd").mkdir(exist_ok=True)
    (root / "ltf" / f"{child_uid}.ltf.xml").write_text(ltf, encoding="utf-8")
    (root / "rsd" / f"{child_uid}.rsd.txt").write_text(text + ("x" if tamper_rsd else ""), encoding="utf-8", newline="")
    return text


def write_parent_children(root: Path, rows: list[str]) -> Path:
    p = root / "parent_children.tab"
    p.write_text("\t".join(COLUMNS) + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def read(root: Path, pc: Path, **kw):
    return read_documents(pc, root / "ltf", root / "rsd", **kw)


SEGMENTS = ["Coronavirus: US and China trade conspiracy theories",
            "— Lijian Zhao 赵立坚 (@zlj517) March 13, 2020",
            'He said "X & Y" <maybe>.']


def test_builds_document(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    pc = write_parent_children(tmp_path, [
        pc_row("I2", ".jpg.ldcc", "3.0", md5="abc"),
        pc_row("T1", ".ltf.xml", "1.0", lang="eng", content_date="2020-04-26"),
        pc_row("I1", ".png.ldcc", "2.0"),
    ])
    docs, issues = read(tmp_path, pc)
    assert issues == []
    (doc,) = docs
    assert doc.root_uid == "R1"
    assert doc.content_date == date(2020, 4, 26)
    assert doc.source_url == URL
    assert doc.language == "eng"
    # ordered by rel_pos
    assert [a.child_uid for a in doc.child_assets] == ["T1", "I1", "I2"]
    text = doc.text_assets[0]
    assert [text.segment_text(s) for s in text.segments] == SEGMENTS
    assert text.segments[0].seg_id == "T1:segment-0"
    img = doc.child_assets[2]
    assert isinstance(img, ImageChildAsset)
    assert (img.content.locator, img.content.media_type, img.content.md5) == ("I2.jpg.ldcc", "image/jpeg", "abc")


def test_offsets_are_characters_not_bytes(tmp_path):
    # the second segment contains non-ASCII characters; later segments must still line up
    write_text_asset(tmp_path, "T1", SEGMENTS)
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    t = doc.text_assets[0]
    assert t.segment_text(t.segments[2]) == SEGMENTS[2]


def test_rsd_not_matching_ltf_drops_text_asset(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS, tamper_rsd=True)
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    assert doc.text_assets == ()
    messages = " | ".join(i.message for i in issues)
    assert "raw_text_char_length" in messages and "md5" in messages


def test_segment_offset_mismatch_drops_text_asset(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS, tamper_seg=True)
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    assert doc.text_assets == ()
    assert any(i.location == "SEG segment-0" and i.issue_type is IssueType.ERROR for i in issues)


def test_missing_rsd_reported(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    (tmp_path / "rsd" / "T1.rsd.txt").unlink()
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    assert any("file not found" in i.message for i in issues)
    assert any("no usable text asset" in i.message for i in issues)


def test_skipped_children_are_reported(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    pc = write_parent_children(tmp_path, [
        pc_row("T1", ".ltf.xml", "1.0", lang="eng"),
        pc_row("I1", ".jpg.ldcc", "2.0", status="absent"),
        pc_row("X1", ".xyz.ldcc", "3.0"),
        pc_row("V1", ".mp4.ldcc", "4.0"),
    ])
    (doc,), issues = read(tmp_path, pc)
    assert [a.child_uid for a in doc.child_assets] == ["T1", "V1"]
    assert any(i.issue_type is IssueType.WARNING and "status_in_corpus='absent'" in i.message for i in issues)
    # unknown asset types are errors here, so that _MEDIA gets extended
    assert any(i.issue_type is IssueType.ERROR and "unknown child_asset_type" in i.message for i in issues)


def test_language_mismatch_is_a_warning(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS, lang="eng")
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="spa")])
    (doc,), issues = read(tmp_path, pc)
    assert doc.language == "eng"
    assert [i.issue_type for i in issues] == [IssueType.WARNING]


@pytest.mark.parametrize("raw,expected", [("", None), ("2020-04-26", date(2020, 4, 26)), ("n/a", None)])
def test_content_date(tmp_path, raw, expected):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng", content_date=raw)])
    (doc,), _ = read(tmp_path, pc)
    assert doc.content_date == expected


def test_selecting_root_uids(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    write_text_asset(tmp_path, "T2", SEGMENTS)
    pc = write_parent_children(tmp_path, [
        pc_row("T1", ".ltf.xml", "1.0", parent="R1", lang="eng"),
        pc_row("T2", ".ltf.xml", "1.0", parent="R2", lang="eng"),
    ])
    docs, issues = read(tmp_path, pc, root_uids=["R2", "R9"])
    assert [d.root_uid for d in docs] == ["R2"]
    assert any(i.location == "R9" and "not found" in i.message for i in issues)


def test_missing_column(tmp_path):
    p = tmp_path / "parent_children.tab"
    p.write_text("parent_uid\tchild_uid\nR1\tT1\n", encoding="utf-8")
    docs, issues = read(tmp_path, p)
    assert docs == () and "missing columns" in issues[0].message


def test_na_values_are_treated_as_missing_and_rows_are_kept(tmp_path):
    # parent_children.tab writes missing values as "n/a"; such rows must not be dropped
    write_text_asset(tmp_path, "T1", SEGMENTS)
    pc = write_parent_children(tmp_path, [
        pc_row("I1", ".jpg.ldcc", "2.0"),                                         # lang / content_date n/a
        pc_row("T1", ".ltf.xml", "n/a", lang="eng", content_date="2020-01-30"),   # rel_pos n/a on the text row
    ])
    (doc,), issues = read(tmp_path, pc)
    assert issues == []
    assert {a.child_uid for a in doc.child_assets} == {"T1", "I1"}
    assert doc.content_date == date(2020, 1, 30)
    assert doc.language == "eng"
    assert doc.child_assets[-1].child_uid == "T1"   # unknown rel_pos sorts last


def test_invalid_rel_pos_keeps_row_with_warning(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "abc", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    assert len(doc.text_assets) == 1
    assert [(i.issue_type, "invalid rel_pos" in i.message) for i in issues] == [(IssueType.WARNING, True)]


def test_child_shared_by_two_roots(tmp_path):
    # the same child asset can belong to several roots (e.g. one page, different #anchors)
    write_text_asset(tmp_path, "T1", SEGMENTS)
    pc = write_parent_children(tmp_path, [
        pc_row("T1", ".ltf.xml", "1.0", parent="R1", lang="eng"),
        pc_row("S1", ".svg.ldcc", "2.0", parent="R1", url=URL + "#a"),
        pc_row("S1", ".svg.ldcc", "2.0", parent="R2", url=URL + "#b"),
    ])
    docs, issues = read(tmp_path, pc)
    assert [d.root_uid for d in docs] == ["R1", "R2"]
    assert docs[1].image_assets[0].child_uid == "S1"


def test_files_are_found_in_subdirectories(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    for kind, suffix in (("ltf", ".ltf.xml"), ("rsd", ".rsd.txt")):
        nested = tmp_path / kind / "batch_01"
        nested.mkdir()
        (tmp_path / kind / f"T1{suffix}").rename(nested / f"T1{suffix}")
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    assert issues == [] and len(doc.text_assets) == 1


def test_duplicate_files_reported(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    (tmp_path / "ltf" / "copy").mkdir()
    (tmp_path / "ltf" / "copy" / "T1.ltf.xml").write_bytes((tmp_path / "ltf" / "T1.ltf.xml").read_bytes())
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    _, issues = read(tmp_path, pc)
    assert any("duplicate file for T1" in i.message for i in issues)


def test_crlf_inside_a_segment(tmp_path):
    # the XML parser turns "\r\n" in ORIGINAL_TEXT into "\n"; the RSD keeps "\r\n"
    segments = ["first line\r\nsecond line", "after the break"]
    write_text_asset(tmp_path, "T1", segments)
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    assert issues == []
    t = doc.text_assets[0]
    assert [t.segment_text(s) for s in t.segments] == segments   # offsets still point at the raw text


def test_malformed_offset_is_reported_not_raised(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    p = tmp_path / "ltf" / "T1.ltf.xml"
    p.write_text(p.read_text(encoding="utf-8").replace('start_char="1"', 'start_char="one"', 1), encoding="utf-8")
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    assert doc.text_assets == ()
    assert any("non-integer" in i.message for i in issues)


def test_non_utf8_rsd_is_reported_not_raised(tmp_path):
    write_text_asset(tmp_path, "T1", SEGMENTS)
    (tmp_path / "rsd" / "T1.rsd.txt").write_bytes(b"\n\xff\xfe broken")
    pc = write_parent_children(tmp_path, [pc_row("T1", ".ltf.xml", "1.0", lang="eng")])
    (doc,), issues = read(tmp_path, pc)
    assert doc.text_assets == ()
    assert any("not valid UTF-8" in i.message for i in issues)


def test_text_row_without_child_uid_is_a_warning(tmp_path):
    # e.g. dev roots whose text row is all "n/a": a data condition, not an error
    write_text_asset(tmp_path, "T1", SEGMENTS)
    pc = write_parent_children(tmp_path, [
        pc_row("I1", ".jpg.ldcc", "2.0", parent="R1"),
        pc_row("n/a", ".ltf.xml", "n/a", parent="R1", md5="n/a", status="n/a"),
    ])
    (doc,), issues = read(tmp_path, pc)
    assert [a.child_uid for a in doc.child_assets] == ["I1"]
    assert all(i.issue_type is IssueType.WARNING for i in issues)
    assert any("text asset not available" in i.message for i in issues)



def test_index_files_missing_directory_is_an_error(tmp_path):
    index, issues = index_files(tmp_path / "no_such_dir", ".ltf.xml")
    assert index == {}
    assert [i.message for i in issues] == ["directory not found"]
