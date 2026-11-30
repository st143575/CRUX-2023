import pytest
from pydantic import ValidationError

from crux.domain.kb import DocumentKB, KBEntry


def entry(ent_id, mention, root_uid="L0C0XXXXX"):
    return KBEntry(root_uid=root_uid, ent_id=ent_id, entity_mention=mention)


@pytest.mark.parametrize("mention,expected", [
    ("author", True),                     # dev KB samples
    ("default: document author", True),   # eval KBs (EntID_200)
    ("Darth Vader", False),
])
def test_is_author(mention, expected):
    assert entry("EntID_200", mention).is_author is expected


def test_duplicate_mentions_are_allowed():
    kb = DocumentKB(root_uid="L0C0XXXXX", entries=(entry("EntID_1", "Anakin Skywalker"), entry("EntID_16", "Anakin Skywalker")))
    assert kb.entries[0].entity_mention == kb.entries[1].entity_mention


def test_duplicate_ent_id_rejected():
    with pytest.raises(ValidationError):
        DocumentKB(root_uid="L0C0XXXXX", entries=(entry("EntID_1", "Anakin Skywalker"), entry("EntID_1", "Luke Skywalker")))


def test_entry_from_another_document_rejected():
    with pytest.raises(ValidationError):
        DocumentKB(root_uid="L0C0XXXXX", entries=(entry("EntID_1", "Anakin Skywalker", root_uid="L0C0YYYYY"),))


def test_mixed_script_mention_kept_verbatim():
    # "СШA" mixes Cyrillic С, Ш with Latin A; it must survive unchanged
    e = entry("EntID_5", "СШA")
    assert KBEntry.model_validate_json(e.model_dump_json()).entity_mention == "СШA"
