import pytest
from pydantic import TypeAdapter, ValidationError

from crux.domain.ke import KE, EventKE, RelationKE
from crux.domain.ldc_time import KEDate

KE_ADAPTER = TypeAdapter(KE)


def test_ke_union_dispatches_on_ke_type():
    ke = KE_ADAPTER.validate_python({
        "ke_type": "event", "root_uid": "R", "mention_id": "VM1", "description": "d",
        "qnode_type_ids": ["Q1"], "attributes": ["hedged"],
        "start_datetime": {"bound": "start", "type": "on", "year": 2020},
    })
    assert isinstance(ke, EventKE)
    assert ke.start_datetime.year == 2020


@pytest.mark.parametrize("field,raw", [
    ("start_datetime", "endon 2020-03-01"),     # an end date in the start slot
    ("end_datetime", "starton 2020-03-01"),     # a start date in the end slot
])
def test_wrong_bound_rejected_even_without_the_other_date(field, raw):
    with pytest.raises(ValidationError):
        RelationKE(root_uid="R", mention_id="RM1", description="d", qnode_type_ids=("Q1",),
                   attributes=(), **{field: KEDate.parse(raw)})
