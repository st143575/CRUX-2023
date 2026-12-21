"""
Synthetic documents, KBs and templates for cfe/ tests. No LDC data.
"""

from datetime import date

import pytest

from crux.domain.document import ChildAssetRef, Document, ImageChildAsset, Segment, TextChildAsset
from crux.domain.kb import DocumentKB, KBEntry
from crux.domain.topic import ClaimTemplate

ROOT = "R0001"

SEGMENT_TEXTS = [
    "Officials dispute the origin of the virus",
    "A spokesman said the virus was created in a laboratory.",
    "Scientists reject this claim.",
    "Health minister Ana Ruiz said garlic does not cure the disease.",
    "The debate continues online.",
]


def make_text_asset(texts=SEGMENT_TEXTS, child_uid="C0001", language="eng"):
    text = "\n"
    segments = []
    for i, t in enumerate(texts):
        start = len(text)
        text += t
        segments.append(Segment(seg_id=f"segment-{i}", start=start, end=len(text) - 1))
        text += "\n\n"
    return TextChildAsset(child_uid=child_uid, url="https://example.org/a", asset_type=".ltf.xml",
                          language=language, text=text, segments=tuple(segments))


def make_image_asset(child_uid="I0001"):
    return ImageChildAsset(child_uid=child_uid, url="https://example.org/i.jpg", asset_type=".jpg",
                           content=ChildAssetRef(locator="data/I0001.jpg.ldcc"))


def make_document(assets=None, root=ROOT):
    return Document(root_uid=root, content_date=date(2020, 3, 14), source_url="https://news.example.org/story",
                    child_assets=tuple(assets if assets is not None else (make_text_asset(), make_image_asset())))


def make_kb(root=ROOT, with_author=True):
    entries = [
        KBEntry(root_uid=root, ent_id="EntID_2", entity_mention="SARS-CoV-2"),
        KBEntry(root_uid=root, ent_id="EntID_3", entity_mention="spokesman"),
        KBEntry(root_uid=root, ent_id="EntID_4", entity_mention="Ana Ruiz"),
        KBEntry(root_uid=root, ent_id="EntID_5", entity_mention="garlic"),
    ]
    if with_author:
        entries.insert(0, KBEntry(root_uid=root, ent_id="EntID_1", entity_mention="author"))
    return DocumentKB(root_uid=root, entries=tuple(entries))


def make_templates():
    return (
        ClaimTemplate(template_id="C302", topic="Cure", subtopic="Cures for COVID-19", template_text="X cures COVID-19"),
        ClaimTemplate(template_id="C301", topic="Origin of the Virus", subtopic="Who created the virus",
                      template_text="Government-X created SARS-CoV-2"),
        ClaimTemplate(template_id="C303", topic="Cure", subtopic="Prevention", template_text="X prevents COVID-19"),
    )


@pytest.fixture
def document():
    return make_document()


@pytest.fixture
def kb():
    return make_kb()


@pytest.fixture
def templates():
    return make_templates()


@pytest.fixture
def context(document, kb, templates):
    from crux.cfe.context import build_context
    ctx, issues = build_context(document, kb, templates)
    assert ctx is not None, issues
    return ctx
