import pytest
from pydantic import ValidationError

from crux.domain.claim import AnnotatedClaimFrame, Claimer, XVariable
from crux.domain.topic import ClaimTemplate

TEMPLATE = ClaimTemplate(template_id="C308", topic="Curing/Preventing/Destroying the Virus",
                         subtopic="Curing the virus", template_text="X will cure COVID-19")


def annotated(**overrides):
    fields = dict(
        root_uid="R", claim_id="CLR.000001", claim_template=TEMPLATE,
        x_variable=XVariable(name="the force", qnode_identity_id="NILQ1", qnode_type_ids=("Q2",)),
        description="d",
        claim_semantics=("VM1",),
        claimer=Claimer(name="author", qnode_identity_id="NILQ3", qnode_type_ids=("Q5",), provenance=None),
        epistemic_status="false-certain", sentiment_status="neutral-unknown",
        claim_datetime=None, claim_location=None, claim_medium=None,
        associated_kes=("VM1", "RM2"),
    )
    fields.update(overrides)
    return AnnotatedClaimFrame(**fields)


def test_topic_and_subtopic_come_from_template():
    f = annotated()
    assert (f.topic, f.subtopic) == ("Curing/Preventing/Destroying the Virus", "Curing the virus")


def test_claim_semantics_must_be_in_associated_kes():
    with pytest.raises(ValidationError):
        annotated(claim_semantics=("VM9",))


@pytest.mark.parametrize("field,value", [
    ("claim_semantics", ("EM1",)),
    ("associated_kes", ("VM1", "EM2")),
])
def test_only_event_and_relation_kes_allowed(field, value):
    with pytest.raises(ValidationError):
        annotated(**{field: value})


def test_at_most_three_affiliations():
    from crux.domain.claim import ClaimerAffiliation
    affs = tuple(ClaimerAffiliation(name=f"A{i}", qnode_identity_id=None, qnode_type_ids=()) for i in range(4))
    with pytest.raises(ValidationError):
        Claimer(name="x", qnode_identity_id="Q", qnode_type_ids=("Q",), provenance=None, affiliations=affs)
