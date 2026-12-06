"""Fixed-width TLE field parsing.

TLE implied-decimal scientific fields (nddot/6 and B*) use a leading decimal
point that is not written. ``12345-3`` means ``0.12345 × 10^-3``.
"""

from __future__ import annotations

import math
from typing import Optional


class TLEFieldError(ValueError):
    """A TLE field is blank, malformed, or non-finite."""


def parse_tle_scientific(field: str) -> float:
    """Parse a TLE implied-decimal scientific field.

    The five-digit mantissa is interpreted as ``0.ddddd``. The final
    character pair is the signed exponent. Blank input, a missing exponent,
    non-digits, and non-finite results raise ``TLEFieldError``.
    ``00000-0`` and ``00000+0`` are zero.
    """
    if field is None:
        raise TLEFieldError("scientific field is missing")
    text = field.strip()
    if text == "":
        raise TLEFieldError("scientific field is blank")

    sign = 1.0
    if text[0] in "+-":
        if text[0] == "-":
            sign = -1.0
        text = text[1:]
        if text == "":
            raise TLEFieldError("scientific field is malformed")

    exponent_at: Optional[int] = None
    for index, character in enumerate(text):
        if character in "+-":
            exponent_at = index
            break
    if exponent_at is None:
        raise TLEFieldError("scientific field is missing an exponent")

    mantissa_text = text[:exponent_at]
    exponent_sign = text[exponent_at]
    exponent_text = text[exponent_at + 1 :]
    if (
        not mantissa_text.isdigit()
        or not exponent_text.isdigit()
        or len(mantissa_text) == 0
    ):
        raise TLEFieldError(f"scientific field is malformed: {field!r}")

    mantissa = sign * int(mantissa_text) / (10 ** len(mantissa_text))
    exponent = int(exponent_text)
    if exponent_sign == "-":
        exponent = -exponent
    value = mantissa * (10 ** exponent)
    if not math.isfinite(value):
        raise TLEFieldError("scientific field is non-finite")
    return float(value)


def parse_decimal(field: str, name: str) -> float:
    """Parse a fixed-width decimal field. Blank or non-finite values fail."""
    if field is None or field.strip() == "":
        raise TLEFieldError(f"{name} is blank")
    try:
        value = float(field)
    except ValueError as exc:
        raise TLEFieldError(f"{name} is malformed: {field!r}") from exc
    if not math.isfinite(value):
        raise TLEFieldError(f"{name} is non-finite")
    return value


def line_checksum(line: str) -> int:
    """NORAD checksum: digits plus one for each minus sign, modulo 10."""
    total = 0
    for character in line[:-1]:
        if character.isdigit():
            total += int(character)
        elif character == "-":
            total += 1
    return total % 10


def with_checksum(line_without_checksum: str) -> str:
    """Return a 69-character TLE line with a computed checksum."""
    body = line_without_checksum[:68].ljust(68)
    return body + str(line_checksum(body + "0"))
