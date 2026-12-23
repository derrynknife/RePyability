"""How far a visit may move, and how long it may be left: the windows
(``Task(tolerance=)``, ``Package(window=)``) and limits (``limit=``) of
UC-193 to UC-195, and the points they are between: where work falls due
(``_Due``) and when it is done (``_Done``).

A window has two sides, early and late. Each is whole days, an amount of use
(``Usage(60, "hours")``) or a share of the interval (``"10%"``), and each of a
task's limits may have its own. ``of_each`` works out each limit's
(``_Window``), which says where something done lies: too early, inside, or
too late.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dateutil.relativedelta import relativedelta

from repyability.schedule._recurrence import UNITS, _is_whole


@dataclass(frozen=True)
class _Due:
    """One due point a limit gives: when (a ``datetime``; a calendar
    limit's at midnight) and which limit (its key: ``"every"``, ``"also"``,
    ``"also 2"``).
    ``reading`` is for a limit by use (the meter reading it is due at)."""

    moment: datetime
    limit: str
    reading: Optional[float] = None
    stop_after: Optional[datetime] = None
    meter: Optional[str] = None


@dataclass(frozen=True)
class _Done:
    """When something was done, and what a meter of ``forecast`` read then,
    where that is known exactly (done as the meter got there)."""

    moment: datetime
    reading: Optional[float] = None
    meter: Optional[str] = None
    forecast: Any = None


def _keeps(limit, done: _Done) -> bool:
    """Whether a bound limit goes on from its own due point, and not from
    when the task was done (``resets=``)."""
    resets = limit.limit.resets
    if not isinstance(resets, str):
        return not resets
    if limit.pending is None:
        return False
    place = limit.place(limit.pending, done)
    return place == 0 or (place > 0 and resets == "due")


def _unknown(name: str, needs: str) -> ValueError:
    return ValueError(
        f"Whether {name!r} was last done in its window is not known: give "
        f"{needs}."
    )


#: What a window's side may be, for its errors.
_SIDE = (
    "whole days, at least 0, an amount of use (Usage(60, 'hours')) or a "
    "share of the interval ('10%')"
)


def _usage(value) -> bool:
    from repyability.schedule._usage import Usage

    return isinstance(value, Usage)


def _plain_use(value, name: str) -> Any:
    """An amount of use, with nothing a limit by use has besides."""
    if value != type(value)(value.amount or 1.0, value.meter):
        raise ValueError(
            f"{name} takes an amount of use alone, such as "
            f"Usage(60, 'hours'); got {value.describe()}."
        )
    return value


def _share(text: str) -> Optional[Fraction]:
    """``"10%"`` as a share; None for any other text."""
    number = text.strip()
    if not number.endswith("%"):
        return None
    try:
        share = Fraction(number[:-1].strip()) / 100
    except (ValueError, ZeroDivisionError):
        return None
    return share if 0 <= share <= 1 else None


def _side(value, name: str) -> Any:
    """One side of a window, checked."""
    if _is_whole(value) and value >= 0:
        return int(value)
    if _usage(value):
        return _plain_use(value, name)
    if isinstance(value, str) and _share(value) is not None:
        return value.strip()
    raise ValueError(
        f"{name} must be {_SIDE}, or two of them, (early, late); got "
        f"{value!r}."
    )


def pair(value, name: str) -> Tuple[Any, Any]:
    """A window's two sides, early and late: one value is both."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(
                f"{name} must be {_SIDE}, or two of them, (early, late); got "
                f"{value!r}."
            )
        return _side(value[0], name), _side(value[1], name)
    side = _side(value, name)
    return side, side


def given(value, name: str) -> Any:
    """A window as it is kept: its two sides, or those of each limit, by the
    limit's name."""
    if isinstance(value, Mapping):
        return {key: pair(each, name) for key, each in value.items()}
    return pair(value, name)


def days(value) -> Optional[Tuple[int, int]]:
    """A kept window's days early and late; None for one that is not in days
    alone."""
    if isinstance(value, Mapping) or not all(map(_is_whole, value)):
        return None
    return value


def describe(value) -> str:
    """A kept window in words: ``"30 days early to 14 days late"``."""
    if isinstance(value, Mapping):
        return "; ".join(f"{k}: {describe(v)}" for k, v in value.items())

    def side(x) -> str:
        if _usage(x):
            return f"{x.amount:,.6g} {x.meter}"
        return f"{x} of the interval" if isinstance(x, str) else f"{x} days"

    early, late = value
    if early == late == 0:
        return "on the day only"
    return f"{side(early)} early to {side(late)} late"


def to_plain(value) -> Any:
    """A kept window as saved."""
    if isinstance(value, Mapping):
        return {key: to_plain(each) for key, each in value.items()}
    if isinstance(value, tuple):
        return [to_plain(side) for side in value]
    return value.to_dict() if _usage(value) else value


def from_plain(value) -> Any:
    """A saved window."""
    if isinstance(value, Mapping):
        if value.get("kind") == "usage":
            from repyability.schedule._usage import Usage

            return Usage.from_dict(dict(value))
        return {key: from_plain(each) for key, each in value.items()}
    if isinstance(value, list):
        return tuple(from_plain(side) for side in value)
    return value


# ------------------------------------------------------- a limit's window


@dataclass(frozen=True)
class _Window:
    """A limit's window: each side an ``int`` (days), a ``float`` (of the
    limit's meter) or a share of the interval that ends on the due date
    (``rule``'s)."""

    early: Any = 0
    late: Any = 0
    rule: Any = None

    @property
    def by_use(self) -> bool:
        """Whether a side is by use."""
        return any(isinstance(x, float) for x in (self.early, self.late))

    @property
    def by_days(self) -> bool:
        """Whether a side is in days, and is any."""
        return any(
            not isinstance(x, float) and x for x in (self.early, self.late)
        )

    def _side(self, side, due: date) -> Any:
        if isinstance(side, Fraction):
            return math.floor(side * self.rule._days_to(due))
        return side

    def sides(self, due: date) -> Tuple[Any, Any]:
        """Each side for the due date ``due``: days (``int``) or use."""
        return self._side(self.early, due), self._side(self.late, due)

    def place(
        self, due: date, on: Optional[int], used: Optional[float], near: float
    ) -> int:
        """Where work done ``on`` days and ``used`` of the meter past its due
        point lies: -1 too early, 0 inside, 1 too late. Uses within ``near``
        of each other are one. None for what is not known."""
        early, late = self.sides(due)

        def past(side) -> float:
            """How far past the due point, by this side's measure."""
            by = used if isinstance(side, float) else on
            if by is None:
                raise LookupError("use" if isinstance(side, float) else "days")
            return by

        def beyond(by: float, side) -> bool:
            return by > side + (near if isinstance(side, float) else 0)

        if beyond(-past(early), early):
            return -1
        return int(beyond(past(late), late))


def of_each(value, kinds: Sequence[Any], name: str) -> Dict[str, _Window]:
    """The window of each of a task's limits (``kinds``), by its key."""
    keys = [kind.key for kind in kinds]
    if not isinstance(value, Mapping):
        value = dict.fromkeys(keys, value)
    for key in value:
        if key not in keys:
            raise ValueError(
                f"{name} has a window for {key!r}, which is no limit of it: "
                f"they are {', '.join(map(repr, keys))}."
            )
    out = {}
    for kind in kinds:
        early, late = value.get(kind.key, (0, 0))
        out[kind.key] = _Window(
            _resolved(early, kind, name),
            _resolved(late, kind, name),
            getattr(kind, "rule", None),
        )
    return out


def _resolved(side, kind, name: str) -> Any:
    """A side as ``_Window`` keeps it, for one limit."""
    if _usage(side):
        if side.meter != kind.meter:
            raise ValueError(
                f"{name}: {side.amount:g} {side.meter} is no window for the "
                f"limit {kind.key!r} ({kind.describe()}), which does not go "
                f"by {side.meter!r}: give each limit its own, such as "
                "{'every': Usage(25, 'hours'), 'also': 14}."
            )
        return float(side.amount)
    if not isinstance(side, str):
        return side
    share = _share(side)
    assert share is not None
    if kind.meter is not None:
        amount = kind.usage.amount
        whole = amount is not None
    else:
        whole = kind.rule._has_length
    if not whole:
        raise ValueError(
            f"{name}: {side} is a share of an interval, and the limit "
            f"{kind.key!r} ({kind.describe()}) has none: give days"
            + (", or an amount of use." if kind.meter is not None else ".")
        )
    if kind.meter is None:
        return share
    # (As the amount is written: 10% of 0.7 is 0.07.)
    return float(math.floor(share * Fraction(repr(float(amount)))))


# --------------------------------------------- the most since the last time


def most(value, name: str = "limit") -> Tuple[Any, ...]:
    """``limit=`` as it is kept: each a number of a unit of the calendar,
    ``(13, "months")``, or an amount of use."""
    if value is None:
        return ()
    single = not isinstance(value, (list, tuple)) or (
        len(value) == 2 and isinstance(value[1], str)
    )
    found: List[Any] = []
    for each in [value] if single else value:
        if _usage(each):
            found.append(_plain_use(each, name))
            continue
        n, unit = each if isinstance(each, (list, tuple)) else (each, "days")
        unit = unit + "s" if f"{unit}s" in UNITS else unit
        if not _is_whole(n) or n < 1 or unit not in UNITS:
            raise ValueError(
                f"{name} must be the most there may be since it was last "
                "done: whole days (400), a number of a unit of the calendar "
                "((13, 'months')), an amount of use (Usage(600, 'hours')), "
                f"or a list of them; got {value!r}."
            )
        found.append((int(n), unit))
    return tuple(found)


def last_day(last: date, one: Tuple[int, str]) -> date:
    """The last date within ``(n, unit)`` of ``last``."""
    n, unit = one
    try:
        if unit in ("days", "weeks"):
            return last + timedelta(**{unit: n})
        months = n * (12 if unit == "years" else 1)
        return last + relativedelta(months=months)
    except (OverflowError, ValueError):
        return date.max


def describe_most(value: Sequence[Any]) -> str:
    """``limit=`` in words: ``"600 hours or 13 months"``."""
    return " or ".join(
        f"{x.amount:,.6g} {x.meter}" if _usage(x) else f"{x[0]} {x[1]}"
        for x in value
    )
