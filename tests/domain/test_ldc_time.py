import pytest
from pydantic import ValidationError

from crux.domain.ldc_time import ClaimDatetime, ClaimDatetimeType, KEDate, KEDateBound


@pytest.mark.parametrize("raw", [
    "after 2020-02-xxTxx:xx:xx",     # forms seen in the gold claim frames
    "on 2020-03-13Txx:xx:xx",
    "before 2020-03-13Txx:xx:xx",
    "on 2020-09-02T10:30:00",
])
def test_claim_datetime_roundtrip(raw):
    assert str(ClaimDatetime.parse(raw)) == raw


def test_uppercase_placeholders_are_accepted_and_written_lowercase():
    assert str(ClaimDatetime.parse("on 2020-XX-XXTxx:xx:xx")) == "on 2020-xx-xxTxx:xx:xx"


@pytest.mark.parametrize("raw", ["EMPTY_NA", "unknown", "", "on xxxx-xx-xxTxx:xx:xx"])
def test_unknown_claim_datetime_is_none(raw):
    assert ClaimDatetime.parse(raw) is None


@pytest.mark.parametrize("raw", ["on 2020-03-13", "during 2020-03-13Txx:xx:xx", "on 2020/03/13Txx:xx:xx"])
def test_malformed_claim_datetime_raises(raw):
    with pytest.raises(ValueError):
        ClaimDatetime.parse(raw)


@pytest.mark.parametrize("year,month,day,ok", [
    (2020, 2, 29, True),     # leap year
    (2021, 2, 29, False),    # not a leap year
    (None, 2, 29, True),     # unknown year: could be a leap year
    (None, 2, 30, False),    # impossible in any year
    (None, 4, 31, False),
    (2020, None, 31, True),  # month unknown: nothing to check
])
def test_claim_datetime_date_validation(year, month, day, ok):
    make = lambda: ClaimDatetime(type=ClaimDatetimeType.ON, year=year, month=month, day=day)
    if ok:
        make()
    else:
        with pytest.raises(ValidationError):
            make()


def test_claim_datetime_with_no_known_part_rejected():
    with pytest.raises(ValidationError):
        ClaimDatetime(type=ClaimDatetimeType.ON)


def test_ke_date_parse():
    d = KEDate.parse("starton 2020-03-XX")
    assert (d.bound, d.type, d.year, d.month, d.day) == (KEDateBound.START, ClaimDatetimeType.ON, 2020, 3, None)
    e = KEDate.parse("endbefore 2020-xx-xx")
    assert (e.bound, e.type, e.year) == (KEDateBound.END, ClaimDatetimeType.BEFORE, 2020)


@pytest.mark.parametrize("raw", ["startunk", "endunk", "EMPTY_NA", "starton XXXX-XX-XX"])
def test_unknown_ke_date_is_none(raw):
    assert KEDate.parse(raw) is None


def test_ke_date_with_no_known_part_raises_validation_error():
    # must be a ValidationError, not an AttributeError
    with pytest.raises(ValidationError):
        KEDate(bound=KEDateBound.START, type=ClaimDatetimeType.ON)


def test_ke_date_invalid_day_rejected():
    with pytest.raises(ValidationError):
        KEDate(bound=KEDateBound.START, type=ClaimDatetimeType.ON, year=2020, month=2, day=30)
