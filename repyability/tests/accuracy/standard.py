"""The accuracy standard, version 2 (``docs/accuracy.md`` says it in full).

The promise: a result RePyability works out (its route is exact or
numerical), for a problem in the range below, is within 0.1% of the right
answer, or RePyability warns or refuses. Where every warning says how far off
the result may be, it is no more than ten times that. A simulated result comes
with its standard error, and the right answer lies where that error says, if
its simulations have seen what they count often enough.

The numbers here are the standard. They change only by the maintainer's
decision, between releases, with a new version and its date: never to let
a result pass.

A problem is a function that gives ``Answer``s: what RePyability says, and
the right answer worked out apart from it. ``problem`` registers one with
fixed numbers and ``drawn`` one that draws its numbers from the range,
with the random generator it is given. ``python -m
repyability.tests.accuracy`` runs them all.
"""

import inspect
import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
from scipy.integrate import IntegrationWarning
from scipy.optimize import OptimizeWarning

VERSION = 2

#: A result that is worked out is within this share of the right answer.
TOLERANCE = 1e-3

#: A result with a warning is off by at most this many times what the warning
#: says that it may be.
MISLED = 10.0

#: A right answer smaller than this (a probability of 1e-12) is held to
#: this size's share instead of its own: a time or an amount of money smaller
#: than this share of the whole it is a chance of (the window, the price), to
#: that.
SMALLEST = 1e-12

#: The same for a chance of being up, which is one less that of being down.
SMALLEST_UP = 1e-9

#: A simulated result is within this many of its own standard errors.
STANDARD_ERRORS = 5.0

#: How many events of a kind, expected over all the simulations of a run,
#: make its standard error say how far off it may be. (With few it is a guess
#: itself, and where none is seen it is 0.)
SEEN_OFTEN = 100

#: What the promise covers. Lives and tasks are given by their spread
#: (standard deviation over mean), and times by the longest-lived part's
#: mean life.
RANGE = {
    "spread of a life": (0.1, 3.0),
    "spread of a repair or a task": (0.0, 3.0),
    "share dead on arrival": (0.0, 0.5),
    "share that never fails": (0.0, 0.5),
    "mean repair or task, as a share of the mean life": (1e-5, 1.0),
    "planned interval, in mean lives": (0.01, 10.0),
    "time, in mean lives": (0.0, 100.0),
    "discount rate, a year": (0.0, 0.2),
    "planned cost, as a share of a failure's": (1e-4, 0.99),
}


#: How a warning says how far off a result may be: "agree to 5.1e-05
#: (relative)", "may be off by about 2%", "0.004 of itself".
_NUMBER = r"(\d[\d.]*(?:e[-+]?\d+)?)"
_FIGURES = re.compile(
    rf"{_NUMBER}(%?) (?:\(relative\)|of itself|of the value apart)"
    rf"|(?:moved by|off by about|may be|may be up to) {_NUMBER}%"
)


def named(warning: str) -> Optional[float]:
    """How far off the ``warning`` says that a result may be, as a share of
    itself (the largest it names), or None where it names no figure."""
    shares = [
        (
            float(share) / (100 if of_100 else 1)
            if share
            else float(percent) / 100
        )
        for share, of_100, percent in _FIGURES.findall(warning)
    ]
    return max(shares, default=None)


def often(count) -> bool:
    """Whether a run's simulations are expected to see so many events of a
    kind (``count``) that its standard error can be held to the standard."""
    return count >= SEEN_OFTEN


def within(rng, name: str) -> float:
    """A number drawn from the whole of the ``RANGE`` of ``name``: one time
    in ten one of its two ends, and otherwise evenly over the range or, as
    often, over its logarithm (of a range from 0, over the last three
    decades)."""
    low, high = RANGE[name]
    if rng.random() < 0.1:
        return float(rng.choice([low, high]))
    if rng.random() < 0.5:
        return float(rng.uniform(low, high))
    least = math.log(low or high / 1000)
    return min(high, math.exp(rng.uniform(least, math.log(high))))


@dataclass(frozen=True)
class Answer:
    """One result and the right answer.

    ``result`` names the analysis as ``"Class.method"`` (or the function's
    name), with the field after a space where it gives several
    (``"RepairableRBD.expected_events system_failures"``). ``given`` is
    what RePyability says, a number or an array, or better a function of
    no arguments that asks it: a refusal and a warning are then noted.
    ``right`` is the right answer. ``size`` is what an amount made of parts
    that cancel (a net value) is measured by: the sum of its parts' sizes.
    ``standard_error`` is a simulated result's own, a function of what was
    given where that holds it. ``whole`` is what a time or an amount of money
    is a chance of, the window's length or the price, which ``SMALLEST`` is a
    share of (one for each value, or one for all); a probability or a
    count is one of 1."""

    result: str
    given: Any
    right: Any
    size: Optional[Any] = None
    standard_error: Optional[Any] = None
    whole: Any = 1.0

    @property
    def method(self) -> str:
        """The analysis, without the field."""
        return self.result.partition(" ")[0]

    @property
    def least(self) -> float:
        """The size that a smaller right answer is held to."""
        if self.method.endswith("_availability"):
            return SMALLEST_UP
        return SMALLEST * self.whole

    def check(self) -> "Check":
        """Asks for the result and sets it against the right answer. (What
        numpy and SciPy say of their own arithmetic, an overflow, say, is no
        warning that a result may be off.)"""
        given, refused = self.given, ""
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            warnings.simplefilter("ignore", IntegrationWarning)
            warnings.simplefilter("ignore", OptimizeWarning)
            if callable(given):
                try:
                    with np.errstate(all="ignore"):
                        given = given()
                except NotImplementedError as refusal:
                    given, refused = None, str(refusal)
        error = self.standard_error
        if callable(error):
            error = None if refused else error(given)
        return Check(
            self, given, error, refused, [str(w.message) for w in said]
        )


@dataclass(frozen=True)
class Check:
    """An ``Answer`` checked: what was ``given``, ``refused`` (the reason
    given, or nothing) and what was ``warned``."""

    answer: Answer
    given: Any
    standard_error: Any
    refused: str
    warned: List[str]

    @property
    def simulated(self) -> bool:
        return self.answer.standard_error is not None

    @property
    def off(self) -> float:
        """How far off it is at worst: a share of the right answer, or for
        a simulated result a number of standard errors."""
        if self.refused:
            return 0.0
        right, size = self.answer.right, self.answer.size
        try:
            given, right = np.broadcast_arrays(
                np.asarray(self.given, float), np.asarray(right, float)
            )
        except ValueError:  # another number of them than there should be
            return np.inf
        size = np.abs(right if size is None else size)
        if self.simulated:
            size = np.asarray(self.standard_error, float)
        with np.errstate(invalid="ignore", divide="ignore"):
            apart = np.where(given == right, 0.0, np.abs(given - right))
            off = apart / np.maximum(size, self.answer.least)
        return float(np.where(np.isnan(off), np.inf, off).max(initial=0.0))

    @property
    def allowed(self) -> float:
        """How far off it may be. With a warning, that is as far as it is,
        but for a result worked out whose every warning says how far off it
        may be: then ``MISLED`` times the most they say."""
        if not self.warned:
            return STANDARD_ERRORS if self.simulated else TOLERANCE
        said = [named(each) for each in self.warned]
        figures = [each for each in said if each is not None]
        if self.simulated or len(figures) < len(said):
            return math.inf
        return max(TOLERANCE, MISLED * max(figures))

    @property
    def missed(self) -> bool:
        """Whether it breaks the promise: too far off, and nothing said, or
        far less than that."""
        return self.off > self.allowed

    def __str__(self) -> str:
        unit = " standard errors" if self.simulated else " of itself"
        return (
            f"{self.answer.result} is {self.off:.3g}{unit} off, where "
            f"{self.allowed:g} is allowed\n  given {self.given}\n"
            f"  right {self.answer.right}"
            + "".join(f"\n  warned {each}" for each in self.warned)
        )


@dataclass(frozen=True)
class Problem:
    """A registered problem: ``source`` says where its right answers come
    from, and ``answers()`` works them out beside RePyability's."""

    name: str
    about: str
    source: str
    run: Callable[..., Iterable[Answer]]
    is_drawn: bool = False

    def answers(self, seed: int = 0) -> List[Answer]:
        if self.is_drawn:
            return list(self.run(np.random.default_rng(seed)))
        return list(self.run())


PROBLEMS: Dict[str, Problem] = {}


def _registered(source: str, is_drawn: bool):
    def register(run):
        family = run.__module__.rpartition(".")[2]
        name = f"{family}.{run.__name__}"
        if name in PROBLEMS:
            raise ValueError(f"Two problems are named {name!r}.")
        about = " ".join((inspect.getdoc(run) or "").split())
        PROBLEMS[name] = Problem(name, about, source, run, is_drawn)
        return run

    return register


def problem(source: str):
    """Registers a problem with fixed numbers. ``source`` says where its
    right answers come from: ``"closed form"``, ``"published: ..."`` with
    the reference, or how they are worked out."""
    return _registered(source, False)


def drawn(source: str):
    """Registers a problem that draws its numbers from the range, with the
    generator it is called with: one problem for each seed."""
    return _registered(source, True)
