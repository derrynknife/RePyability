"""One time and then another, both varying (a test's and then that of the
repair it calls for): their total is the life of a unit and a cold spare, and
is worked out as one (``_dependent_lifetimes.InTurnSurvival``)."""

import weakref
from typing import Any

from ._dependent_lifetimes import InTurnSurvival, TabulatedLife


class TwoTimes(TabulatedLife):
    """``first`` and then ``second`` (surpyval models), with a model's
    functions: the chances that they are over by a time since the first
    started (``ff``), and not (``sf``), and their density (``df``). It keeps
    the total and not the models."""

    def __init__(self, first, second):
        total = InTurnSurvival([first, second])
        self._worked_out = total._worked_out
        self.never_fails = total.never_fails


#: The totals made, by the first time's model and then the second's: a curve
#: asks for its own again and again.
_TOTALS: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()


def two_times(first, second) -> TwoTimes:
    """The total of ``first`` and then ``second``, kept while both live."""
    totals = _TOTALS.setdefault(first, weakref.WeakKeyDictionary())
    if second not in totals:
        totals[second] = TwoTimes(first, second)
    return totals[second]
