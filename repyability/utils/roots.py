"""The longest value within a limit, by bisection."""

import struct


def _bits(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", x))[0]


def _number(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<q", bits))[0]


def last_within(within, low: float, high: float) -> float:
    """The last number ``x`` in ``[low, high)`` with ``within(x)``, for a
    ``within`` that holds at ``low``, not at ``high``, and changes once
    between them (``0 <= low < high``). Bisection on the numbers' bits,
    which are in the numbers' order for those at or above 0: it halves
    the count of numbers between the ends, so it ends, on neighbouring
    numbers, in at most 64 steps however far apart they start, and
    ``low`` is always within."""
    a, b = _bits(low), _bits(high)
    while b - a > 1:
        middle = (a + b) // 2
        if within(_number(middle)):
            a = middle
        else:
            b = middle
    return _number(a)
