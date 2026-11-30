import pytest
from pydantic import ValidationError

from crux.domain.document import (
    ChildAssetRef,
    Document,
    ImageChildAsset,
    Segment,
    TextChildAsset,
)


RSD = "\nCoronavirus: US and China trade conspiracy theories\n\n\nSpeculation about the origin of the virus has been rife online\n"
SEG0 = Segment(seg_id="segment-0", start=1, end=51)
SEG1 = Segment(seg_id="segment-1", start=55, end=116)


def text_asset(segments=(SEG0, SEG1), text=RSD, language="eng", child_uid="C1"):
    return TextChildAsset(child_uid=child_uid, url="https://example.org/a", asset_type=".ltf.xml",
                          language=language, text=text, segments=segments)


def image_asset(child_uid="I1"):
    return ImageChildAsset(child_uid=child_uid, url="https://example.org/i.jpg", asset_type=".jpg",
                           content=ChildAssetRef(locator="data/I1.jpg.ldcc"))


def test_segment_text_follows_ltf_convention():
    asset = text_asset()
    assert asset.segment_text(SEG0) == "Coronavirus: US and China trade conspiracy theories"
    assert asset.segment_text(SEG1) == "Speculation about the origin of the virus has been rife online"


@pytest.mark.parametrize("start,end", [
    (-1, 3),      # negative start
    (3, 2),       # start after end
    (0, 3),       # end == len(text) is out of range with an inclusive end
])
def test_segment_out_of_range_rejected(start, end):
    with pytest.raises(ValidationError):
        text_asset(segments=(Segment(seg_id="s", start=start, end=end),), text="abc")


def test_duplicate_segment_id_rejected():
    with pytest.raises(ValidationError):
        text_asset(segments=(SEG0, Segment(seg_id="segment-0", start=55, end=116)))


def test_document_json_roundtrip_keeps_asset_types():
    doc = Document(root_uid="L0C0XXXXX", content_date=None, source_url=None,
                   child_assets=(text_asset(), image_asset()))
    restored = Document.model_validate_json(doc.model_dump_json())
    assert restored == doc
    assert isinstance(restored.child_assets[0], TextChildAsset)
    assert isinstance(restored.child_assets[1], ImageChildAsset)


def test_asset_accessors_and_language():
    doc = Document(root_uid="R", content_date=None, source_url=None,
                   child_assets=(text_asset(), image_asset()))
    assert len(doc.text_assets) == 1 and len(doc.image_assets) == 1
    assert doc.video_assets == () and doc.audio_assets == ()
    assert doc.language == "eng"


def test_language_is_none_when_text_assets_disagree():
    doc = Document(root_uid="R", content_date=None, source_url=None,
                   child_assets=(text_asset(child_uid="C1"), text_asset(child_uid="C2", language="rus")))
    assert doc.language is None


def test_document_is_immutable_and_hashable():
    doc = Document(root_uid="R", content_date=None, source_url=None, child_assets=(text_asset(),))
    with pytest.raises(ValidationError):
        doc.root_uid = "other"
    assert isinstance(hash(doc), int)
