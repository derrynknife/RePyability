"""Values recorded on one machine, compared on another.

numpy and OpenBLAS choose their exponentials, FFTs and sums by the
processor they run on, and their last digits differ: a value worked out by
the same code, on the same versions, is not the same to the bit on a
processor with AVX-512 and on one without (CI's jobs get either). Measured
over the records compared here (numpy 2.5, as on five kinds of processor):
at most 7.6e-15 of the value. ``ROUNDING`` allows about ten times that,
far below what a change of method moves.
"""

import pytest

ROUNDING = 1e-13


def as_recorded(values):
    """``values``, to equal but for the digits another processor changes
    (a 0 is equal only to 0)."""
    return pytest.approx(values, rel=ROUNDING, abs=0.0)
