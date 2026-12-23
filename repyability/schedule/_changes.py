"""What has happened to a plan's visits (UC-196): some put off to another
date or reading, some left out, and a rhythm started again. The caller has the
records; ``_Changes`` is what they say of one task or package, checked, and
``Change`` what became of each in an answer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional, Sequence, Tuple, Union

from repyability.schedule._recurrence import (
    _date,
    _is_number,
    _midnight,
    _ScheduleResult,
    _whole,
)
from repyability.schedule._windows import _Done, _Due


@dataclass(frozen=True)
class Change(_ScheduleResult):
    """What became of a visit that was put off or left out, or of a rhythm
    started again: in ``TaskDue.changes`` and ``StrategyVisits.changes``.

    Attributes
    ----------
    status : str
        ``"deferred"``, ``"skipped"`` or ``"restarted"``.
    due : datetime.date or None
        When the visit was due before the change. For a restart, that of the
        visit it takes the place of; None where there was none.
    reading : float or None
        For a limit by use, the meter reading it was due at.
    date : datetime.date or None
        The date it is moved to: for a visit put off, when it is done; for a
        restart, when the next one is due (None where none is); None for one
        left out.
    """

    status: str
    due: Optional[date]
    reading: Optional[float]
    date: Optional[date]


#: A visit by the date or the reading it is due at.
_Which = Union[date, float]


def _which(value, name: str) -> _Which:
    return float(value) if _is_number(value) else _date(value, name)


@dataclass(frozen=True)
class _At:
    """A point given as a date, a meter's reading, or both (and more
    meters')."""

    day: Optional[date]
    readings: Tuple[Tuple[str, float], ...] = ()

    def done(self, forecast, start: date, whose: str) -> _Done:
        """The point as something done then. A reading the meter had got to
        before ``start`` with no date is taken as the day before."""
        if not self.readings:
            assert self.day is not None
            return _Done(_midnight(self.day))
        meter, reading = self.readings[0]
        if forecast is None or meter not in forecast.meters:
            raise ValueError(
                f"{whose} is at {reading:g} {meter}: give usage=, a forecast "
                "that has that meter."
            )
        if self.day is not None:
            moment = _midnight(self.day)
        else:
            at = forecast._crossing(meter, reading, forecast._start_s)
            if at.moment is not None:
                moment = at.moment.replace(tzinfo=None)
            elif at.already_reached:
                moment = _midnight(start - timedelta(days=1))
            else:
                raise ValueError(
                    f"{whose} is at {reading:,.6g} {meter}, which the usage "
                    "forecast does not reach: forecast further."
                )
        return _Done(moment, reading, meter, forecast)


def _at(value, meters: Sequence[str], name: str) -> _At:
    """A date, a reading of the one meter gone by, or ``{meter: reading}``
    (with ``"date"`` too)."""
    if _is_number(value):
        if len(meters) != 1:
            raise ValueError(
                f"{name} gives a meter reading, {value!r}: say whose, such "
                f"as {{'hours': {value!r}}}, or give a date."
            )
        value = {meters[0]: value}
    if not isinstance(value, Mapping):
        return _At(_date(value, name))
    readings = {k: x for k, x in value.items() if k != "date"}
    for meter, x in readings.items():
        if not _is_number(x) or x < 0:
            raise ValueError(
                f"{name}: the reading of {meter!r} must be a number, at "
                f"least 0; got {x!r}."
            )
    if not value:
        raise ValueError(f"{name} must be a date or a meter reading; got {{}}")
    day = value.get("date")
    return _At(
        None if day is None else _date(day, name),
        tuple((meter, float(x)) for meter, x in readings.items()),
    )


class _Changes:
    """What one task's or package's visits have met. ``meters`` are those it
    goes by, and ``who`` what an error calls it."""

    def __init__(
        self,
        who: str,
        meters: Sequence[str],
        deferred=None,
        skipped=None,
        restarted=None,
    ) -> None:
        self.who = who
        pairs = deferred.items() if isinstance(deferred, Mapping) else deferred
        self.moves: List[Tuple[_Which, Optional[_At]]] = []
        for pair in pairs or ():
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    "deferred must say where each visit goes, by when it was "
                    "due: {'2027-06-23': '2027-07-10'}, or a list of such "
                    f"pairs; got {pair!r}."
                )
            self.moves.append(
                (_which(pair[0], "deferred"), _at(pair[1], meters, "deferred"))
            )
        if isinstance(skipped, (str, date)) or _is_number(skipped):
            skipped = [skipped]
        self.moves += [(_which(x, "skipped"), None) for x in skipped or ()]
        named = [which for which, _ in self.moves]
        for which in named:
            if named.count(which) > 1:
                raise ValueError(
                    f"{who}: the visit due at {which} is deferred or skipped "
                    "twice."
                )
        self.restart: Optional[_At] = None
        self.number = 1
        if restarted is not None:
            if isinstance(restarted, (list, tuple)):
                if len(restarted) != 2:
                    raise ValueError(
                        "restarted must be a date or a reading, or that and "
                        "the number of the visit that comes next, "
                        f"('2027-04-01', 1); got {restarted!r}."
                    )
                restarted, number = restarted
                self.number = _whole(number, "restarted (the next visit)")
            self.restart = _at(restarted, meters, "restarted")

    def take(self, due: _Due) -> Optional[Tuple[_Which, Optional[_At]]]:
        """What the visit due at ``due`` has met, taken off the list. (A
        reading names the visit due within half a unit of it, as readings are
        written down.)"""
        for move in self.moves:
            which = move[0]
            if isinstance(which, date):
                here = due.moment.date() == which
            else:
                here = (
                    due.reading is not None and abs(due.reading - which) <= 0.5
                )
            if here:
                self.moves.remove(move)
                return move
        return None

    def left(self, start: date, end: date, dues: Sequence[_Due]) -> List[str]:
        """The notes on the visits named that were not met; an error for one
        that should have been, in the period."""
        out = []
        for which, _ in self.moves:
            if isinstance(which, date):
                name, inside = str(which), start <= which <= end
                known = [str(due.moment.date()) for due in dues]
            else:
                name = f"{which:,.6g}"
                read = [d.reading for d in dues if d.reading is not None]
                inside = bool(read) and min(read) < which < max(read)
                known = [f"{x:,.6g}" for x in read]
            if inside and self.restart is None:
                listed = ", ".join(known[:12])
                raise ValueError(
                    f"{self.who} has no visit due at {name} to defer or "
                    f"skip: it is due at {listed or 'no time in the period'}"
                    + (", ..." if len(known) > 12 else "")
                    + "."
                )
            out.append(
                f"{self.who} is not due at {name} in the period: the visit "
                "named there is left as it is."
            )
        return out


def changes_of(
    names: Mapping[str, Sequence[str]], deferred, skipped, restarted
) -> Dict[str, _Changes]:
    """The changes of each package, by its name; ``names`` has the meters each
    goes by."""
    given = dict(deferred=deferred, skipped=skipped, restarted=restarted)
    for arg, value in given.items():
        if value is None:
            continue
        if not isinstance(value, Mapping):
            raise TypeError(
                f"{arg} must be a dict by package, such as {{'Service': "
                f"...}}; got {value!r}."
            )
        for name in value:
            if name not in names:
                raise ValueError(
                    f"{arg} names {name!r}, which is not a package of the "
                    f"strategy (it has {', '.join(map(repr, names))})."
                )
    return {
        name: _Changes(
            f"Package {name!r}",
            meters,
            **{arg: (value or {}).get(name) for arg, value in given.items()},
        )
        for name, meters in names.items()
    }
