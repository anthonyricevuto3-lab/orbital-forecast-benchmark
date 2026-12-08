"""Propagation configuration checked against published Vallado/SGP4 vectors.

These vectors verify the SGP4 configuration (WGS-72, TEME, kilometers).
They are not observations of real satellites, so they do not validate the
model against independent tracking data.
"""

from datetime import datetime, timedelta, timezone

import pytest

from app.models.propagation import propagate, satellite_from_tle
from app.models.tle_parser import TLEParser

NEAR_1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
NEAR_2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
DEEP_1 = "1 04632U 70093B   04031.91070959 -.00000084  00000-0  10000-3 0  9955"
DEEP_2 = "2 04632  11.4628 273.1101 1450506 207.6000 143.9350  1.20231981 44145"

# tcppver.out, satellite 5, 0 and 360 minutes from epoch.
NEAR_0 = (
    (7022.46529266, -1400.08296755, 0.03995155),
    (1.893841015, 6.405893759, 4.534807250),
)
NEAR_360 = (
    (-7154.03120202, -3783.17682504, -3536.19412294),
    (4.741887409, -4.151817765, -2.093935425),
)
# tcppver.out, satellite 4632, 0 minutes. Mean motion is below 6.4 rev/day.
DEEP_0 = (
    (2334.11450085, -41920.44035349, -0.03867437),
    (2.826321032, -0.065091664, 0.570936053),
)


def _epoch(line1):
    parsed = TLEParser().parse_tle_lines("OBJ", line1, NEAR_2 if "00005" in line1 else DEEP_2)
    assert parsed["ok"], parsed["errors"]
    return parsed["epoch"]["datetime"]


REFERENCE_CASE = (
    "Vallado, Crawford, Hujsak, and Kelso, AIAA 2006-6753, file tcppver.out "
    "shipped with Python sgp4. Satellite 00005 at 0 minutes from the element "
    "epoch (2000-06-27). Position is kilometers and velocity is kilometers "
    "per second, TEME, WGS-72. Tolerances are 1e-4 km and 1e-6 km/s."
)


def test_published_near_earth_reference_at_epoch():
    assert "tcppver.out" in REFERENCE_CASE
    assert "kilometers" in REFERENCE_CASE
    epoch = _epoch(NEAR_1)
    assert (epoch.year, epoch.month, epoch.day) == (2000, 6, 27)
    position, velocity = propagate(satellite_from_tle(NEAR_1, NEAR_2), epoch)
    assert position == pytest.approx(NEAR_0[0], abs=1e-4)
    assert velocity == pytest.approx(NEAR_0[1], abs=1e-6)


def test_near_earth_and_deep_space_reference_vectors():
    near = satellite_from_tle(NEAR_1, NEAR_2)
    epoch = _epoch(NEAR_1)
    for minutes, expected in ((0, NEAR_0), (360, NEAR_360)):
        position, velocity = propagate(near, epoch + timedelta(minutes=minutes))
        assert position == pytest.approx(expected[0], abs=1e-4)
        assert velocity == pytest.approx(expected[1], abs=1e-6)
    deep_epoch = TLEParser().parse_tle_lines("DEEP", DEEP_1, DEEP_2)
    assert deep_epoch["ok"], deep_epoch["errors"]
    position, velocity = propagate(
        satellite_from_tle(DEEP_1, DEEP_2), deep_epoch["epoch"]["datetime"]
    )
    assert position == pytest.approx(DEEP_0[0], abs=1e-4)
    assert velocity == pytest.approx(DEEP_0[1], abs=1e-6)


def test_naive_datetime_is_treated_as_utc():
    aware = datetime(2000, 6, 27, 18, 50, 19, 733568, tzinfo=timezone.utc)
    naive = aware.replace(tzinfo=None)
    satellite = satellite_from_tle(NEAR_1, NEAR_2)
    assert propagate(satellite, aware)[0] == pytest.approx(propagate(satellite, naive)[0])


def test_sgp4_error_is_explicit(monkeypatch):
    from app.models import propagation as propagation_module
    from app.models.propagation import PropagationError

    def fail(*_args, **_kwargs):
        return 1, (0, 0, 0), (0, 0, 0)

    monkeypatch.setattr(propagation_module, "_call_sgp4", fail)
    satellite = satellite_from_tle(NEAR_1, NEAR_2)
    with pytest.raises(PropagationError):
        propagate(satellite, datetime(2000, 6, 27, tzinfo=timezone.utc))
