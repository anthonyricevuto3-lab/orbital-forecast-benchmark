"""Orbital-element parsing, SGP4 propagation, and close-approach screening.

Machine-learning decay prediction is not part of authoritative analysis.
See ``experimental_decay`` for the disabled diagnostic demonstration.
"""

from .conjunction import SAMPLING_LIMITATION, screen_pair
from .propagation import PropagationError, propagate
from .tle_parser import OptimizedTLEParser, SourceOutage, TLEParser

def diagnose_targets(targets):
    """Lazy import so ordinary analysis does not load the experimental demo."""
    from .experimental_decay import diagnose_targets as _diagnose
    return _diagnose(targets)


def ExperimentalDecayDemo(*args, **kwargs):
    from .experimental_decay import ExperimentalDecayDemo as _Demo
    return _Demo(*args, **kwargs)

__all__ = [
    "ExperimentalDecayDemo",
    "OptimizedTLEParser",
    "PropagationError",
    "SAMPLING_LIMITATION",
    "SourceOutage",
    "TLEParser",
    "diagnose_targets",
    "propagate",
    "screen_pair",
]
