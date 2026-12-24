"""A time (a life, or a repair) as phases of its own, which a Markov chain
can carry.

A chain's states hold no clock, so a time that is not exponential is
written as phases: the time passes through them in turn, leaves each at
its rate, and on leaving one either ends (with that phase's probability)
or goes on to the next. An exponential time is one phase that always
ends, and an Erlang of ``k`` is ``k`` phases of one rate, ending from the
last: both are exact, and so is a delay of such phases and then a repair
of them.

Any other time has no phases of its own: ``_any_lives`` follows it, as a
sum of exponentials that are no phases (``_exponentials``).
"""

from typing import NamedTuple, Optional

import numpy as np

from repyability.rbd._common import _constant_rate
from repyability.rbd._model_utils import MODEL_ERRORS, distribution_name
from repyability.rbd._repair_delay import DelayedRepair

#: The most phases an Erlang is written out in.
_ERLANG = 64


class Phases(NamedTuple):
    """A time's phases: the rate each is left at, and the probability
    that the time ends on leaving it (otherwise the next phase follows; a
    time in the last phase of a run stays until it ends).

    ``fresh`` is the phase a time that starts in the chain's course
    starts in. It is 0 unless the time going on at the chain's start is
    another (a life at an age, a repair going on for a while): that one's
    phases then come first, from phase 0, and end where ``fresh`` starts.
    """

    rates: tuple
    ends: tuple
    fresh: int = 0

    def last(self, phase: int) -> bool:
        """Whether ``phase`` is the last of its run."""
        return phase + 1 == self.fresh or phase + 1 == len(self.rates)


def exponential(rate: float) -> Phases:
    """An exponential time's one phase."""
    return Phases((rate,), (1.0,))


def _erlang(model) -> Optional[Phases]:
    """The phases of a gamma time of a whole shape, or None."""
    if distribution_name(model) != "Gamma" or getattr(model, "extras", None):
        return None
    try:
        shape, rate = (float(value) for value in np.ravel(model.params))
    except MODEL_ERRORS:
        return None
    if shape != round(shape) or not 1 <= shape <= _ERLANG or rate <= 0.0:
        return None
    k = int(shape)
    return Phases((rate,) * k, (0.0,) * (k - 1) + (1.0,))


def exact(model) -> Optional[Phases]:
    """The phases of a time that has its own, or None."""
    if isinstance(model, DelayedRepair):
        delay, repair = exact(model.delay), exact(model.repair)
        if delay is None or repair is None:
            return None
        # Out of the delay's last phase, the repair's first follows.
        return Phases(
            delay.rates + repair.rates,
            (0.0,) * len(delay.rates) + repair.ends,
        )
    rate = _constant_rate(model)
    if rate is not None:
        return exponential(rate)
    return _erlang(model)


class Unaffordable(Exception):
    """A chain too large, or too long, to work out."""


class NotSettled(NotImplementedError):
    """The levels at which lives and repairs that have no phases of their own
    could be followed do not agree to the accuracy asked for."""
