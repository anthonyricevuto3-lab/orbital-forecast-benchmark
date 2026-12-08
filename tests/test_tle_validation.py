"""TLE field and element-set validation."""

import pytest

from app.models.tle_fields import TLEFieldError, parse_tle_scientific
from app.models.tle_parser import TLEParser


def test_implied_decimal_matches_norad_convention():
    assert parse_tle_scientific("12345-3") == pytest.approx(0.12345e-3)
    assert parse_tle_scientific(" 12345-3") == pytest.approx(0.12345e-3)
    assert parse_tle_scientific("+12345-3") == pytest.approx(0.12345e-3)
    assert parse_tle_scientific("-12345-3") == pytest.approx(-0.12345e-3)
    assert parse_tle_scientific("12345+3") == pytest.approx(0.12345e3)
    assert parse_tle_scientific("00000-0") == 0.0
    assert parse_tle_scientific("00000+0") == 0.0


def test_malformed_and_blank_scientific_fields_fail():
    with pytest.raises(TLEFieldError):
        parse_tle_scientific("   ")
    with pytest.raises(TLEFieldError):
        parse_tle_scientific("12345")
    with pytest.raises(TLEFieldError):
        parse_tle_scientific("12A45-3")


def test_published_bstar_is_not_shifted_by_one_digit():
    parser = TLEParser()
    text = open("benchmarks/fixture_catalog.tle", encoding="utf-8").read().split("\n\n")[0]
    parsed = parser.parse_tle_string(text)
    assert parsed["ok"], parsed["errors"]
    # Field 28098-4 is 0.28098e-4, not 2.8098e-4.
    assert parsed["derivatives"]["drag_term"] == pytest.approx(0.28098e-4)


def test_checksum_mismatch_is_reported():
    parser = TLEParser()
    text = open("benchmarks/fixture_catalog.tle", encoding="utf-8").read().split("\n\n")[-1]
    parsed = parser.parse_tle_string(text)
    assert not parsed["ok"]
    assert any("checksum" in error for error in parsed["errors"])


def test_catalog_mismatch_and_bad_epoch_and_range():
    parser = TLEParser()
    line1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    line2 = "2 00007  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
    parsed = parser.parse_tle_lines("MISMATCH", line1, line2)
    assert any("catalog mismatch" in error for error in parsed["errors"])

    bad_epoch = "1 00005U 58002B   00999.78495062  .00000023  00000-0  28098-4 0  4753"
    parsed = parser.parse_tle_lines("EPOCH", bad_epoch, "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667")
    assert not parsed["ok"]
    assert any("epoch" in error for error in parsed["errors"])

    from app.models.tle_fields import with_checksum
    steep = with_checksum("2 00005 190.0000 348.7242 1859667 331.7664  19.3264 10.8241915741366")
    parsed = parser.parse_tle_lines("RANGE", line1, steep)
    assert any("inclination" in error for error in parsed["errors"])
    non_leap = "1 00005U 58002B   01366.10000000  .00000023  00000-0  28098-4 0  4753"
    parsed = parser.parse_tle_lines("LEAP", non_leap, "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667")
    assert any("epoch day" in error for error in parsed["errors"])
