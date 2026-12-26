"""Work done, not seconds: a test that guards a route against blowing up
counts the Python calls a computation makes (deterministic, the same on a
loaded machine as on an idle one) at two sizes, and bounds how fast they
grow. The routes these tests guard against grow exponentially, so a bound
of a low power of the size tells them apart without timing anything."""

import sys
from typing import Any, Callable, Tuple


def python_calls(work: Callable[[], Any]) -> Tuple[int, Any]:
    """The number of Python function calls ``work()`` makes, and what it
    returns (calls into compiled code are not counted)."""
    count = 0
    before = sys.getprofile()

    def profile(frame, event, arg):
        nonlocal count
        if event == "call":
            count += 1

    sys.setprofile(profile)
    try:
        result = work()
    finally:
        sys.setprofile(before)
    return count, result


def growth(work: Callable[[int], Any], size: int) -> float:
    """How many times the calls of ``work(size)`` are those of
    ``work(size // 2)``: about 2 for a computation linear in the size,
    ``2 ** (size / 2)`` for one exponential in it. ``work(size)`` is run
    once first, uncounted, so that what is done once in a process (numba
    compiling a kernel, a module's caches) counts at neither size."""
    work(size)
    small, _ = python_calls(lambda: work(size // 2))
    large, _ = python_calls(lambda: work(size))
    return large / small
