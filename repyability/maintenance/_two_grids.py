"""Two grids and Richardson's step: the one driver of the dated models
worked out on a grid, a device tested at given times (UC-53,
``_finding_window``) and a part inspected for a warning (UC-90,
``_inspection_window``).

Each model is worked out on a grid of steps across the pieces of its
window (``solve(counts)``, ``counts`` the steps in each piece), whose
error falls with the square of the step. It is worked out again with
every piece's steps doubled, and every number is taken from the two by
Richardson's step (``fine + (fine - coarse) / 3``), their difference the
precision given. The steps are doubled until that is within the
tolerance, or until the next grid would take more than ``WORK``, when the
precision says how close the last one is.

Inside the window the two grids may be further apart than at its end: what
a few units that can fail come to in all is right on a grid too coarse to
say when. So the halving stops on the window's totals and on what any period
of it has (``PERIOD``), which is given a precision of its own
(``period_gap``).
"""

from typing import Callable, Tuple, TypeVar

import numpy as np

#: How close a model's numbers are worked out, as a share of each, by
#: default.
TOLERANCE = 1e-6
#: How close what any one period of the window has is worked out, as a share
#: of the whole window's.
PERIOD = 1e-5
#: Steps across the window at the coarsest grid.
STEPS = 32
#: The most work a grid may take, as each model measures it (UC-53: its
#: survival values; UC-90: its cells times its cells and inspections); a
#: finer grid is not tried, and the precision says how close the last
#: one is.
WORK = 4.0e7

Pass = TypeVar("Pass")


def extrapolated(fine, coarse):
    """Richardson's step from a grid and one twice as fine."""
    return fine + (fine - coarse) / 3.0


def period_gap(fine: np.ndarray, coarse: np.ndarray) -> float:
    """How far apart the two grids can be over any period of the window,
    from what each has accrued by the same times (the start's 0 among
    them): the range of their differences. A period's is one of them less
    another, and a present value weighs what accrues by a factor that
    only falls, from 1: neither differs by more."""
    return float(np.ptp(fine - coarse))


def refined(
    solve: Callable[[np.ndarray], Pass],
    counts: np.ndarray,
    close: Callable[[Pass, Pass], bool],
    work: Callable[[np.ndarray], float],
) -> Tuple[Pass, Pass]:
    """``solve`` on the grid of ``counts`` steps a piece and on each grid
    twice as fine, until ``close(fine, coarse)`` or the next grid's
    ``work`` passes ``WORK``: the last two, ``(fine, coarse)``."""
    coarse = solve(counts)
    while True:
        counts = 2 * counts
        fine = solve(counts)
        if close(fine, coarse) or work(2 * counts) > WORK:
            return fine, coarse
        coarse = fine
