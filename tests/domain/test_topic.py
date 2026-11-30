import pytest
from pydantic import ValidationError

from crux.domain.topic import ClaimTemplate


def template(text, template_id="C1", topic="T", subtopic="S"):
    return ClaimTemplate(template_id=template_id, topic=topic, subtopic=subtopic, template_text=text)


@pytest.mark.parametrize("text,hint,filler,populated", [
    ("X can catch COVID-19", None, "bats", "bats can catch COVID-19"),
    ("SARS-CoV-2 is X", None, "a +ssRNA virus", "SARS-CoV-2 is a +ssRNA virus"),
    ("Animal-X is associated/involved with the origin of COVID-19", "Animal",
     "bat", "bat is associated/involved with the origin of COVID-19"),
    ("SARS-CoV-2 was created in location/GPE/org/facility-X", "location/GPE/org/facility",
     "a laboratory", "SARS-CoV-2 was created in a laboratory"),
    ("Wearing masks is required in location/GPE/facility-x", "location/GPE/facility",
     "train stations", "Wearing masks is required in train stations"),
])
def test_placeholder_hint_and_populate(text, hint, filler, populated):
    t = template(text)
    assert t.x_hint == hint
    assert t.populate(filler) == populated


@pytest.mark.parametrize("x", [r"vitamin C\D", r"drug \1", r"\g<0>"])
def test_populate_inserts_x_literally(x):
    assert template("X cures COVID-19").populate(x) == f"{x} cures COVID-19"


@pytest.mark.parametrize("text", ["COVID-19 is transmitted", "X and X will cure COVID-19"])
def test_template_must_contain_exactly_one_x(text):
    with pytest.raises(ValidationError):
        template(text)


@pytest.mark.parametrize("field", ["template_id", "topic", "subtopic"])
def test_empty_fields_rejected(field):
    kwargs = dict(template_id="C1", topic="T", subtopic="S", template_text="X will cure COVID-19")
    kwargs[field] = "  "
    with pytest.raises(ValidationError):
        ClaimTemplate(**kwargs)
