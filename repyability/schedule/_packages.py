"""Maintenance packages on one asset, and what happens when their visits
meet: ``Package``, ``PackageTask`` and ``Strategy``.

A **package** is tasks done together on one visit, on a shared clock (a
``Recurrence``, a ``Usage`` limit, or several, whichever comes first, as a
``Task``'s). A **strategy** is the packages of one asset read together,
with the links between them: a bigger package **covers** a smaller one
(the smaller's visit near it is not held), a package **joins** another's
visit near it, or **needs** another (it is only done at its visits).

``Strategy.visits`` works the packages out biggest first (a package
after those that cover it, that it joins and that it needs; the links
may not loop). Each package's due dates come from its own clock, a
``Task``'s (``_task._Clock``), through its own forecast of its meters. For
each due date ``d``, with a window of ``e`` days early and ``l`` days late
(one by use is read on its meter when the other's visit is done):

1. **Needs**: if the package needs another, it is done at that package's
   last held visit on or before ``d + l``, after it was last done; with
   none, held on ``d`` and marked ``"unplaced"``.
2. **Covered**: else, if a package that covers it has a held visit in
   ``[d - e, d + l]``, this visit is covered at the nearest such date
   (the earlier on a tie): not held, its tasks not done.
3. **Joined**: else, if a package it joins has a held visit in ``[d - e,
   d + l]``, it moves to the nearest such date, at the same stop.
4. **Held** on ``d`` otherwise.

No link takes a visit past the most there may be since it was last done
(``limit=``). A visit **put off** (``deferred=``) is done on the date it was
put off to, with a visit there that 1 to 3 name; one **left out**
(``skipped=``) is not done.

Then its clock counts on: a resetting limit (an interval or a limit by
use, by default) from the date the package was last done, a keeping
one (a pattern, by default) to its own next date after ``d``. That is the
date the visit happened, as a visit due by a resetting limit never moves
back to the date the package was last done, however wide its window; but
one due by a keeping limit may (one visit can cover several of its
dates), and a resetting limit beside it then counts on as it was.

An **overdue** first visit (due before the period, after it was last done)
follows the same rules from the period's start on: its window runs from
the start to ``d + l``, or is the start alone where that has passed, and
where it says "on ``d``" above, it is held on the start.

Visits on the same date are one **stop**: one visit cost (the largest),
out of use for the longest of them (or their sum). A visit's hours out of
use are its package's own and then its tasks', combined the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from repyability.schedule import _windows
from repyability.schedule._changes import Change, _Changes, changes_of
from repyability.schedule._meters import year_start_month
from repyability.schedule._recurrence import (
    LATEST,
    VERSION,
    Recurrence,
    _is_whole,
    _period,
    _ScheduleResult,
)
from repyability.schedule._task import (
    _MAX_DUES,
    PERIODS,
    Task,
    _also_from_dict,
    _amount,
    _Clock,
    _describe_limits,
    _done_at,
    _each_forecast,
    _forecast_covers,
    _later_from_dict,
    _limit_from_dict,
    _limits_to_dict,
    _periods,
    _rules,
    _when_last_done,
)
from repyability.schedule._windows import _Done, _Due

#: How the hours out of use of visits at one stop combine.
DOWNTIME = ("longest", "sum")

#: What a package's clock takes of it, all a ``Task``'s.
_CLOCK = (
    "every",
    "also",
    "which",
    "first_due",
    "resets",
    "last_done",
    "last_done_reading",
    "last_due",
    "last_due_reading",
    "limit",
)

#: The statuses of a visit that is done (its tasks done at its date).
_DONE = ("held", "joined", "needs", "unplaced", "deferred")

#: The tasks each task covers, all ``(package, name)`` (``_task_links``).
_TaskLinks = Dict[Tuple[str, str], List[Tuple[str, str]]]


def _names(value, what: str) -> Tuple[str, ...]:
    """Names of packages or tasks: one name, or a list of them."""
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(v, str) and v.strip() for v in value
    ):
        raise TypeError(
            f"{what} must be a name or a list of names; got {value!r}."
        )
    if len(set(value)) != len(value):
        raise ValueError(f"{what} names a name twice: {list(value)!r}.")
    return tuple(value)


def _name(value, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{what} must be text, not empty; got {value!r}.")
    return value


def _is_task(value) -> bool:
    """Whether ``value`` names a task: by its name, or by ``(package,
    name)``."""
    parts = value if isinstance(value, tuple) and len(value) == 2 else [value]
    return all(isinstance(part, str) and part.strip() for part in parts)


def _tasks_covered(value) -> Tuple[Union[str, Tuple[str, str]], ...]:
    """The tasks a task covers: one name, or a list of names and of
    ``(package, name)`` pairs, which JSON keeps as lists."""
    named = (value,) if isinstance(value, str) else value
    if not isinstance(named, (list, tuple)):
        named = (None,)
    named = tuple(tuple(v) if isinstance(v, list) else v for v in named)
    if not all(map(_is_task, named)):
        raise TypeError(
            "covers must be the name of a task, or a list of names and of "
            f"(package, task) pairs; got {value!r}."
        )
    if len(set(named)) != len(named):
        raise ValueError(f"covers names a task twice: {list(named)!r}.")
    return named


def _whole_days(value, name: str, low: int = 0) -> int:
    if not _is_whole(value) or value < low:
        raise ValueError(
            f"{name} must be a whole number, at least {low}; got {value!r}."
        )
    return int(value)


def _window(value) -> Tuple[int, int]:
    """The whole days early and late a task may be done (a ``TaskChoice``'s
    ``window``)."""
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(_is_whole(w) and w >= 0 for w in value)
    ):
        raise ValueError(
            "window must be two whole numbers of days, at least 0: "
            f"(days early, days late), such as (30, 14); got {value!r}."
        )
    return int(value[0]), int(value[1])


# ------------------------------------------------------------ inputs


@dataclass(frozen=True, init=False)
class PackageTask:
    """One task of a ``Package``: done on the package's visits, on every
    one, on every so many, or on those that fall on the dates of a rule.

    Parameters
    ----------
    name : str
        What the task is called.
    cost : float, optional
        What it costs each time it is done, at least 0; None (the
        default) when not given, so a cost never given is not taken as
        free.
    duration : float, optional
        The hours of labour each time, at least 0; None when not given.
    downtime : float, optional
        The hours the asset is out of use for it each time, at least 0,
        besides its package's own; None when not given.
    every_nth : int, optional
        On every ``every_nth``-th visit of its package, by default 1
        (every visit).
    first : int, optional
        The number of the first visit it is on, by default 1: with
        ``every_nth=3, first=2`` it is on visits 2, 5, 8, ... Visits are
        numbered by due date from 1, covered ones included; a date the
        rule's season leaves out is no visit, and takes no number.
    on : Recurrence, optional
        On the visits that fall due on this rule's dates, in place of every
        so many: ``Recurrence.monthly(weekday="Sat", nth=1)``, the first
        Saturday of the month, in a weekly package. A visit that is moved
        keeps its tasks.
    covers : str or sequence, optional
        The tasks of the strategy this one covers: at a stop where both
        are, they are left off (not done). A task of any package, by its
        name or, where more than one package has a task of that name, by
        the pair ``(package, name)``: ``covers=["Grease", ("Monthly",
        "Inspect")]``.

    Examples
    --------
    >>> from repyability.schedule import PackageTask
    >>> PackageTask("Sample the oil", every_nth=3, first=2).describe()
    'Sample the oil: on visit 2 and every 3rd visit after'
    """

    name: str
    cost: Optional[float]
    duration: Optional[float]
    downtime: Optional[float]
    every_nth: int
    first: int
    on: Optional[Recurrence]
    covers: Tuple[Union[str, Tuple[str, str]], ...]

    def __init__(
        self,
        name: str,
        *,
        cost=None,
        duration=None,
        downtime=None,
        every_nth=1,
        first=1,
        on=None,
        covers=(),
    ) -> None:
        covered = _tasks_covered(covers)
        if name in covered:
            raise ValueError(
                f"Task {name!r} covers itself. (Another package's task of "
                f"that name is named by the pair: covers=[(package, {name!r}"
                ")].)"
            )
        if on is not None and not isinstance(on, Recurrence):
            raise TypeError(
                "on must be a Recurrence, the dates of the visits it is on, "
                "such as Recurrence.monthly(weekday='Sat', nth=1); got "
                f"{on!r}."
            )
        if on is not None and (every_nth, first) != (1, 1):
            raise ValueError(
                f"Task {name!r} is on the visits on a rule's dates (on=), or "
                "on every so many (every_nth=, first=): give one of them."
            )
        values = dict(
            name=_name(name, "name"),
            cost=_amount(cost, "cost", "in your currency"),
            duration=_amount(duration, "duration", "hours of labour"),
            downtime=_amount(downtime, "downtime", "hours out of use"),
            every_nth=_whole_days(every_nth, "every_nth", 1),
            first=_whole_days(first, "first", 1),
            on=on,
            covers=covered,
        )
        for key, value in values.items():
            object.__setattr__(self, key, value)

    def on_visit(self, number: int, due=None) -> bool:
        """Whether the task is on visit ``number`` of its package.

        Parameters
        ----------
        number : int
            The visit's number, from 1.
        due : datetime.date or str, optional
            The date the visit is due, which a task ``on`` a rule's dates
            goes by.

        Returns
        -------
        bool
        """
        if self.on is not None:
            if due is None:
                raise ValueError(
                    f"Task {self.name!r} goes by the date a visit is due: "
                    "give due=."
                )
            return self.on.includes(due)
        return (
            number >= self.first
            and (number - self.first) % (self.every_nth) == 0
        )

    def describe(self) -> str:
        """The task in plain words.

        Returns
        -------
        str
        """
        if self.on is not None:
            text = f"{self.name}: on the visits due on {self.on.describe()}"
        elif self.every_nth == 1 and self.first == 1:
            text = f"{self.name}: on every visit"
        elif self.every_nth == 1:
            text = f"{self.name}: on visit {self.first} and every visit after"
        else:
            text = (
                f"{self.name}: on visit {self.first} and every "
                f"{_nth(self.every_nth)} visit after"
            )
        if self.covers:
            text += "; covers " + ", ".join(
                repr(c) if isinstance(c, str) else f"{c[1]!r} of {c[0]!r}"
                for c in self.covers
            )
        return text

    def to_dict(self) -> dict:
        """The task as plain data, for JSON (a ``"kind"`` and the options
        given; and a ``"version"`` with a ``downtime`` or an ``on``, which
        an earlier release would leave out).

        Returns
        -------
        dict
        """
        out: Dict[str, Any] = {"kind": "package_task", "name": self.name}
        if self.downtime is not None or self.on is not None:
            out["version"] = LATEST
        for key in ("cost", "duration", "downtime"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.every_nth != 1:
            out["every_nth"] = self.every_nth
        if self.first != 1:
            out["first"] = self.first
        if self.on is not None:
            out["on"] = self.on.to_dict()
        if self.covers:
            out["covers"] = [
                c if isinstance(c, str) else list(c) for c in self.covers
            ]
        return out

    @classmethod
    def from_dict(cls, data) -> "PackageTask":
        """A task from its ``to_dict()``.

        Parameters
        ----------
        data : dict
            The saved task.

        Returns
        -------
        PackageTask
        """
        _kind(data, "package_task", "a package's task")
        return cls(
            data["name"],
            cost=data.get("cost"),
            duration=data.get("duration"),
            downtime=data.get("downtime"),
            every_nth=data.get("every_nth", 1),
            first=data.get("first", 1),
            on=None if "on" not in data else Recurrence.from_dict(data["on"]),
            covers=data.get("covers", ()),
        )


def _nth(n: int) -> str:
    suffix = (
        "th"
        if 10 <= n % 100 <= 20
        else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    )
    return f"{n}{suffix}"


def _kind(data, kind: str, what: str) -> None:
    if not isinstance(data, dict) or data.get("kind") != kind:
        raise ValueError(
            f"This is not a saved {what} (no kind {kind!r}); got {data!r}."
        )
    version = data.get("version", VERSION)
    if not _is_whole(version) or version > LATEST:
        raise ValueError(
            f"This {what} was saved by a later version (format "
            f"{version!r}); upgrade RePyability to read it."
        )


@dataclass(frozen=True, init=False)
class Package:
    """Tasks done together on one visit to an asset, on one clock.

    Parameters
    ----------
    name : str
        What the package is called; packages of a strategy have names
        that differ.
    every : Recurrence or Usage
        When a visit falls due, as a ``Task``'s ``every``: an interval
        (``Recurrence.every``) counts from when the visit was held or
        covered; a pattern (``monthly``, ``yearly``, ``on``) keeps its own
        dates; a limit by use (``Usage(250, "hours")``) needs ``usage=``
        when the visits are worked out.
    also : Recurrence or Usage, or a list of them, optional
        A second limit, or more: due by whichever comes first.
    which : {"first", "last"}, optional
        Whether it is due by whichever of its limits comes first (the
        default) or last, as a ``Task``'s.
    first_due : datetime.date, str, float or dict, optional
        When a package not yet done is first due, a date or a meter reading,
        and then the rule, as a ``Task``'s. Its visits are numbered from that
        one, though it be before the period asked for.
    tasks : sequence of PackageTask, optional
        The tasks done at its visits, with names that differ. None (an
        empty package) is a dated list of stops others may be covered at.
    visit_cost : float, optional
        What a visit costs apart from its tasks (the call-out), at least
        0; None when not given.
    downtime : float, optional
        The hours the asset is out of use at each visit, at least 0,
        before those of its tasks that have a ``downtime`` of their own
        (to shut it down and make it safe, say); None when not given.
    window : tuple, int, Usage, str or dict, optional
        How far early and late a visit may move to meet another package's, by
        default ``(0, 0)``: the same day only. Whole days, an amount of use
        (``Usage(60, "hours")``) or a share of the interval (``"10%"``); one
        value is either side; as a ``Task``'s ``tolerance``.
    limit : int, tuple, Usage or list, optional
        The most there may be since it was last done, as a ``Task``'s. No
        link moves a visit past it, and one that is past it says so.
    resets : bool or str, optional
        Whether its clock counts again from the date a visit was held or
        covered. By default an interval and a limit by use do, and a
        pattern keeps its own dates. ``"window"`` or ``"due"``: from its due
        point, where it is done in its window (as ``Task.resets``).
    last_done : datetime.date or str, optional
        When it was last done. Without it, the first due date is the
        rule's first on or after the period's start.
    last_done_reading : float or dict, optional
        The meter reading when it was last done, for a limit by use; with
        limits on more than one meter, each one's (as a ``Task``'s).
    covers : str or sequence of str, optional
        The packages this one covers: a visit of theirs that falls due
        within its window of one of this package's held visits is not
        held.
    joins : str or sequence of str, optional
        The packages whose held visits this one joins: a visit of this
        package due within its window of one of theirs moves to it (the
        nearest) and is done there, at the same stop. A package with no
        tasks on given dates (``Recurrence.on``) is a list of known stops
        to join.
    needs : str or sequence of str, optional
        The packages this one is only done at (a shutdown): each visit is
        done at their last held visit on or before its due date plus its
        late window, after it was last done; with none, it is held on its
        due date and marked ``"unplaced"``. Several mean any of them.

    Examples
    --------
    >>> from repyability.schedule import Package, PackageTask, Recurrence
    >>> service = Package(
    ...     "Quarterly service",
    ...     every=Recurrence.every(3, "months", "2027-02-15"),
    ...     tasks=[PackageTask("Change the oil", cost=900.0)],
    ...     window=(30, 14),
    ... )
    >>> service.describe().split("; ")[1]
    '30 days early to 14 days late'
    """

    name: str
    every: Any
    also: Any
    which: str
    first_due: Any = field(hash=False)
    tasks: Tuple[PackageTask, ...]
    visit_cost: Optional[float]
    downtime: Optional[float]
    window: Any = field(hash=False)
    limit: Tuple[Any, ...]
    resets: Union[bool, str, None]
    last_done: Optional[date]
    last_done_reading: Any = field(hash=False)
    last_due: Optional[date]
    last_due_reading: Any = field(hash=False)
    covers: Tuple[str, ...]
    joins: Tuple[str, ...]
    needs: Tuple[str, ...]

    def __init__(
        self,
        name: str,
        *,
        every,
        also=None,
        which="first",
        first_due=None,
        tasks=(),
        visit_cost=None,
        downtime=None,
        window=(0, 0),
        limit=None,
        resets=None,
        last_done=None,
        last_done_reading=None,
        last_due=None,
        last_due_reading=None,
        covers=(),
        joins=(),
        needs=(),
    ) -> None:
        name = _name(name, "name")
        tasks = () if tasks is None else tasks
        if isinstance(tasks, PackageTask) or not all(
            isinstance(t, PackageTask) for t in tasks
        ):
            raise TypeError(
                f"tasks must be a list of PackageTask; got {tasks!r}."
            )
        tasks = tuple(tasks)
        names = [t.name for t in tasks]
        if len(set(names)) != len(names):
            raise ValueError(
                f"The tasks of package {name!r} need names that differ; got "
                f"{names!r}."
            )
        links = {
            "covers": _names(covers, "covers"),
            "joins": _names(joins, "joins"),
            "needs": _names(needs, "needs"),
        }
        for kind, linked in links.items():
            if name in linked:
                raise ValueError(f"Package {name!r} {kind} itself.")
        # Its clock, checked as a Task's.
        clock = Task(
            name,
            every=every,
            also=also,
            which=which,
            first_due=first_due,
            last_done=last_done,
            resets=resets,
            last_done_reading=last_done_reading,
            last_due=last_due,
            last_due_reading=last_due_reading,
            limit=limit,
        )
        window = _windows.given(window, "window")
        _windows.of_each(window, clock._limits(), "window")  # checks it
        values = dict(
            {key: getattr(clock, key) for key in _CLOCK},
            name=name,
            tasks=tasks,
            visit_cost=_amount(visit_cost, "visit_cost", "in your currency"),
            downtime=_amount(downtime, "downtime", "hours out of use"),
            window=window,
            **links,
        )
        for key, value in values.items():
            object.__setattr__(self, key, value)

    def _clock(self) -> Task:
        """The package's clock, as a ``Task`` (its limits, its window and
        last done)."""
        clock = {key: getattr(self, key) for key in _CLOCK}
        return Task(self.name, tolerance=self.window, **clock)

    def _links(self) -> Iterable[Tuple[str, Tuple[str, ...]]]:
        """Each kind of link and the packages it names."""
        yield "covers", self.covers
        yield "joins", self.joins
        yield "needs", self.needs

    def describe(self) -> str:
        """The package in plain words.

        Returns
        -------
        str
        """
        text = f"{self.name}: {_describe_limits(self._clock())}"
        text += f"; {_windows.describe(self.window)}"
        for kind, names in self._links():
            if names:
                text += f"; {kind} " + ", ".join(names)
        if self.tasks:
            text += "; tasks: " + ", ".join(t.name for t in self.tasks)
        return text

    def to_dict(self) -> dict:
        """The package as plain data, for JSON: a ``"kind"`` and a
        ``"version"``, its limits and tasks as their own ``to_dict()``,
        dates as ISO text, and the options given.

        Returns
        -------
        dict
        """
        out: Dict[str, Any] = {"kind": "package", "name": self.name}
        out.update(_limits_to_dict(self._clock()))
        if self.tasks:
            out["tasks"] = [t.to_dict() for t in self.tasks]
        for key in ("visit_cost", "downtime", "resets", "last_done_reading"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        if self.window != (0, 0):
            out["window"] = _windows.to_plain(self.window)
            if _windows.days(self.window) is None:
                out["version"] = LATEST
        if self.last_done is not None:
            out["last_done"] = self.last_done.isoformat()
        for kind, names in self._links():
            if names:
                out[kind] = list(names)
        return out

    @classmethod
    def from_dict(cls, data) -> "Package":
        """A package from its ``to_dict()``.

        Parameters
        ----------
        data : dict
            The saved package.

        Returns
        -------
        Package
        """
        _kind(data, "package", "package")
        return cls(
            data["name"],
            every=_limit_from_dict(data["every"]),
            also=_also_from_dict(data.get("also")),
            tasks=[PackageTask.from_dict(t) for t in data.get("tasks", ())],
            visit_cost=data.get("visit_cost"),
            downtime=data.get("downtime"),
            window=_windows.from_plain(data.get("window", [0, 0])),
            resets=data.get("resets"),
            last_done=data.get("last_done"),
            last_done_reading=data.get("last_done_reading"),
            **_later_from_dict(data),
            covers=data.get("covers", ()),
            joins=data.get("joins", ()),
            needs=data.get("needs", ()),
        )


# ------------------------------------------------------------ results


@dataclass(frozen=True)
class Visit(_ScheduleResult):
    """One due date of a package, and what became of it.

    Attributes
    ----------
    package : str
        The package's name.
    number : int
        Its visit number, from 1 at the first due date of the forecast (or
        at the package's ``first_due`` date before it), covered visits
        included.
    due : datetime.date
        When it fell due by the package's clock.
    date : datetime.date
        When it happens: the date it is held, or the date it is covered
        at.
    moved : int
        ``date - due`` in days: negative when early.
    status : str
        ``"held"`` (done on its date), ``"covered"`` (not held: another
        package covers it at ``date``), ``"joined"`` (done at another
        package's visit on ``date``), ``"needs"`` (done at a visit of a
        package it needs), ``"unplaced"`` (it needs another package,
        which had no visit for it: held on its date), ``"deferred"`` (put off,
        and held on ``date``) or ``"skipped"`` (left out: not done). One put
        off to a visit there that it needs, that covers it or that it joins
        has that status.
    by : str or None
        The package it was covered by, joined or done at; None otherwise.
    tasks : tuple of str
        Its tasks done at the visit (none when covered).
    left_off : tuple of str
        Its tasks on this visit that were not done: all of them when
        covered or skipped, else those another task at the stop covers.
    limit : str
        Which limit set the due date: ``"every"``, ``"also"``, or ``"also
        2"`` and on for the further limits of a list.
    reading : float or None
        For a limit by use, the meter reading it fell due at.
    overdue : bool
        Whether it fell due before the period's start (after it was last
        done). It is then held on the start, unless another package's
        visit there, or later within its window, covers it or is one it
        joins or needs.
    past_limit : bool
        Whether it is done past the package's ``limit``, the most there may
        be since it was last done.
    """

    package: str
    number: int
    due: date
    date: date
    moved: int
    status: str
    by: Optional[str]
    tasks: Tuple[str, ...]
    left_off: Tuple[str, ...]
    limit: str = "every"
    reading: Optional[float] = None
    overdue: bool = False
    past_limit: bool = False


@dataclass(frozen=True)
class Stop(_ScheduleResult):
    """One date the asset is attended: the visits held there and those
    covered at it.

    Attributes
    ----------
    date : datetime.date
        The date.
    held : tuple of Visit
        The visits done at the stop.
    covered : tuple of Visit
        The visits covered at it (not held).
    tasks : tuple of (str, str)
        The tasks done, each ``(package, task)``.
    left_off : tuple of (str, str)
        The tasks of visits held here that another task at the stop
        covers, each ``(package, task)``.
    visit_cost : float or None
        The largest visit cost of the packages held (one call-out); None
        when none of them has one.
    task_cost : float or None
        The tasks' costs summed, of those that have one (0 with no
        tasks); None when tasks are done and none has a cost.
    cost : float or None
        ``visit_cost`` plus ``task_cost``, of those that are given; None
        when nothing at the stop has a cost.
    hours : float or None
        The tasks' labour hours summed, as ``task_cost``.
    downtime : float or None
        The hours out of use: the longest of the visits held (or their
        sum), each its package's own and then those of its tasks done (the
        longest, or their sum); None when none of them has any.
    """

    date: date
    held: Tuple[Visit, ...]
    covered: Tuple[Visit, ...]
    tasks: Tuple[Tuple[str, str], ...]
    left_off: Tuple[Tuple[str, str], ...]
    visit_cost: Optional[float]
    task_cost: Optional[float]
    cost: Optional[float]
    hours: Optional[float]
    downtime: Optional[float]


@dataclass(frozen=True)
class StrategyTotals(_ScheduleResult):
    """The stops of a period, summed.

    Attributes
    ----------
    stops : int
        How many stops.
    visit_cost, task_cost, cost, hours, downtime : float or None
        The stops' values summed, of those that have one; None when no
        stop has one (0 when there are no stops).
    no_visit_cost, no_downtime : tuple of str
        The packages held with no visit cost (or no downtime, of their
        own or of a task), left out of the sums, so a total is not taken
        for the whole.
    no_cost, no_hours : tuple of (str, str)
        The tasks done with no cost (or labour hours), each ``(package,
        task)``, left out of the sums.
    """

    stops: int
    visit_cost: Optional[float]
    task_cost: Optional[float]
    cost: Optional[float]
    hours: Optional[float]
    downtime: Optional[float]
    no_visit_cost: Tuple[str, ...] = ()
    no_downtime: Tuple[str, ...] = ()
    no_cost: Tuple[Tuple[str, str], ...] = ()
    no_hours: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PackageSummary(_ScheduleResult):
    """One package's visits in a period, counted.

    Attributes
    ----------
    package : str
        The package's name.
    due : int
        Its visits in the period (by the date each happens).
    held, covered, joined, needs, unplaced : int
        How many were held on their own date, covered, joined to
        another's visit, done at a needed package's visit, or held on
        their date for want of one.
    most_early, most_late : int
        The most days any visit moved early, or late (0 when none did).
    longest_gap : int or None
        The most days between consecutive attended dates (held, joined,
        done at a needed visit or covered; ``last_done`` too, when
        given); None with fewer than two.
    past_limit : int
        How many were done past its ``limit``.
    deferred, skipped : int
        How many were put off and held on another date, or left out.
    """

    package: str
    due: int
    held: int
    covered: int
    joined: int
    needs: int
    unplaced: int
    most_early: int
    most_late: int
    longest_gap: Optional[int]
    past_limit: int = 0
    deferred: int = 0
    skipped: int = 0


@dataclass(frozen=True)
class StrategyByPeriod(_ScheduleResult):
    """A strategy's stops summed by calendar period: returned by
    ``StrategyVisits.by_period``.

    Attributes
    ----------
    period : str
        ``"day"``, ``"week"`` (Monday to Sunday), ``"month"``,
        ``"quarter"`` or ``"year"``.
    starts, ends : tuple of datetime.date
        Each period's first and last dates, both included; the first and
        last are cut to the period of the visits.
    strategy : tuple of StrategyTotals
        The strategy's stops in each period, summed (a stop in the period
        its date is in).
    separate : tuple of StrategyTotals
        The same with every package on its own.
    """

    period: str
    starts: Tuple[date, ...]
    ends: Tuple[date, ...]
    strategy: Tuple[StrategyTotals, ...]
    separate: Tuple[StrategyTotals, ...]


@dataclass(frozen=True)
class StrategyVisits(_ScheduleResult):
    """The visits of a strategy's packages in a period: returned by
    ``Strategy.visits``.

    Attributes
    ----------
    start, end : datetime.date
        The period's first and last dates, both included.
    stops : tuple of Stop
        Each date the asset is attended, in order.
    visits : dict
        Each package's visits in the period (by the date each happens),
        in order of due date, by name.
    totals : StrategyTotals
        The stops summed.
    separate : StrategyTotals
        The same with every package on its own: every due date held on
        its date, each its own stop, nothing covered or moved and no
        task covering another.
    packages : dict
        Each package's ``PackageSummary`` by name: its visits counted,
        the most days early and late, and its longest gap.
    next_due : dict
        Each package's first due date whose visit falls after ``end``, by
        name (None when its clock gives no more).
    downtime : str
        How the hours out of use of visits at one stop combine:
        ``"longest"`` or ``"sum"``.
    notes : tuple of str
        The rules applied, and what the package rules left out or moved.
    changes : dict
        What became of the visits put off or left out, and of the restarts, by
        package (those that have any): each a ``Change``, with its status, when
        it was due and the date it moved to.
    """

    start: date
    end: date
    stops: Tuple[Stop, ...]
    visits: Dict[str, Tuple[Visit, ...]]
    totals: StrategyTotals
    separate: StrategyTotals
    packages: Dict[str, PackageSummary]
    next_due: Dict[str, Optional[date]]
    downtime: str
    notes: Tuple[str, ...]
    changes: Dict[str, Tuple[Change, ...]] = field(default_factory=dict)

    def by_period(self, period, *, year_start=1) -> StrategyByPeriod:
        """The stops summed in each calendar period, for the strategy and
        for every package on its own.

        Parameters
        ----------
        period : {"day", "week", "month", "quarter", "year"}
            The periods (a week runs Monday to Sunday); the first and last
            are cut to the period of the visits.
        year_start : int or str, optional
            The month a year (and its quarters) starts in, as
            ``work_by_period``'s: ``7`` or ``"July"`` for financial years
            from 1 July, named by the year they end in. By default 1.

        Returns
        -------
        StrategyByPeriod
        """
        if period not in PERIODS:
            raise ValueError(
                f"period must be one of {', '.join(map(repr, PERIODS))}; "
                f"got {period!r}."
            )
        spans = _periods(
            self.start, self.end, period, year_start_month(year_start)
        )
        strategy = self.__dict__["_strategy"]

        def each(stops: Sequence[Stop]) -> Tuple[StrategyTotals, ...]:
            return tuple(
                _totals(strategy, [s for s in stops if a <= s.date <= b])
                for a, b in spans
            )

        return StrategyByPeriod(
            period=period,
            starts=tuple(a for a, _ in spans),
            ends=tuple(b for _, b in spans),
            strategy=each(self.stops),
            separate=each(self.__dict__["_separate"]),
        )


@dataclass(frozen=True)
class PairAlignment(_ScheduleResult):
    """How the visits of two packages meet, each on its own clock.

    Attributes
    ----------
    longer, shorter : str
        The package with fewer visits in the period (the first listed on
        a tie), and the other.
    dates : tuple of datetime.date
        The longer one's due dates in the period.
    offsets : tuple of int or None
        For each, the shorter one's nearest due date (the earlier on a
        tie) less it, in days; None when the shorter has no dates.
    same_day : int
        How many of ``dates`` the shorter is due on.
    within_window : int
        How many are within the shorter's window of one of its due dates
        (``d - early <= date <= d + late``), the same day included.
    nearest_miss : int or None
        The smallest of the offsets that is not 0, in days; None when
        every date meets (or there are none).
    """

    longer: str
    shorter: str
    dates: Tuple[date, ...]
    offsets: Tuple[Optional[int], ...]
    same_day: int
    within_window: int
    nearest_miss: Optional[int]


@dataclass(frozen=True)
class Alignment(_ScheduleResult):
    """How the strategy's packages meet, pair by pair, each on its own
    clock: returned by ``Strategy.alignment``.

    Attributes
    ----------
    start, end : datetime.date
        The period's first and last dates, both included.
    pairs : tuple of PairAlignment
        Every pair of packages, in the order listed.
    notes : tuple of str
        What was assumed.
    """

    start: date
    end: date
    pairs: Tuple[PairAlignment, ...]
    notes: Tuple[str, ...]


# ------------------------------------------------------------ the strategy


@dataclass(frozen=True, init=False)
class Strategy:
    """The packages of one asset, read together with the links between
    them.

    Parameters
    ----------
    packages : sequence of Package
        The packages, with names that differ. Their links name packages
        of the strategy, and may not loop (a package covering one that
        covers it).

    Examples
    --------
    >>> from repyability.schedule import Package, Recurrence, Strategy
    >>> monthly = Package("Monthly", every=Recurrence.monthly(day=1),
    ...                   window=(3, 3))
    >>> yearly = Package("Yearly", every=Recurrence.yearly(month=6, day=1),
    ...                  covers="Monthly")
    >>> plan = Strategy([monthly, yearly]).visits("2027-01-01", "2027-12-31")
    >>> plan.totals.stops, plan.separate.stops
    (12, 13)
    """

    packages: Tuple[Package, ...]

    def __init__(self, packages) -> None:
        given = tuple(packages) if isinstance(packages, Iterable) else None
        if given is None or not all(isinstance(p, Package) for p in given):
            raise TypeError(
                f"packages must be a list of Package; got {packages!r}."
            )
        packages = given
        if not packages:
            raise ValueError("A strategy needs at least one package.")
        names = [p.name for p in packages]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(
                "Each package needs its own name; "
                + ", ".join(map(repr, twice))
                + " is used more than once."
            )
        for p in packages:
            for kind, linked in p._links():
                for other in linked:
                    if other not in names:
                        raise ValueError(
                            f"Package {p.name!r} {kind} {other!r}, which is "
                            "not a package of the strategy (it has "
                            + ", ".join(map(repr, names))
                            + ")."
                        )
        _no_loop(
            {p.name: list(_waits_for(p, packages)) for p in packages},
            "package",
        )
        _no_loop(_task_links(packages), "task")
        object.__setattr__(self, "packages", packages)

    def _clocks(self) -> List[Task]:
        """Each package's clock."""
        return [p._clock() for p in self.packages]

    def _package(self, name: str) -> Package:
        return next(p for p in self.packages if p.name == name)

    def describe(self) -> str:
        """The strategy in plain words, a package a line.

        Returns
        -------
        str
        """
        return "\n".join(p.describe() for p in self.packages)

    def visits(
        self,
        start,
        end,
        usage=None,
        *,
        downtime="longest",
        deferred=None,
        skipped=None,
        restarted=None,
    ) -> StrategyVisits:
        """The visits of the packages from ``start`` to ``end``, **both
        included**, and the stops they make: what is held, what is
        covered and by what, what each stop costs and takes.

        Parameters
        ----------
        start, end : datetime.date or str
            The first and last dates of the period.
        usage : UsageForecast or dict, optional
            The map from dates to meter readings, for a package with a
            limit by use (see ``Task.due``); it should cover the period
            and the windows past its end. For packages on counters that run
            on their own (an engine's hours, a winch's cycles), each one's by
            its name: ``{"Engine service": engine, "Winch check": winch}``.
        downtime : {"longest", "sum"}, optional
            How the hours out of use of the visits at one stop, and of
            the tasks at one visit, combine: the longest of them (the
            default: the work goes on side by side) or their sum.
        deferred : dict, optional
            The visits put off, by package: each to a later date or reading,
            by when it was due, ``{"Service": {"2027-06-01": "2027-06-10"}}``,
            as [`Task.due`][repyability.schedule.Task.due] takes them. A
            smaller package's visit that it no longer covers is held on its
            own date.
        skipped : dict, optional
            The visits left out, by package: ``{"Service": ["2027-09-01"]}``.
            Each keeps its number.
        restarted : dict, optional
            The packages started again, each from a date or a reading, and the
            number of the visit that comes next: ``{"Service": (10_400, 1)}``.

        Returns
        -------
        StrategyVisits
        """
        start, end = _period(start, end)
        if downtime not in DOWNTIME:
            raise ValueError(
                f"downtime must be 'longest' or 'sum'; got {downtime!r}."
            )
        meters = {
            p.name: sorted({k.meter for k in p._clock()._limits() if k.meter})
            for p in self.packages
        }
        run, alone = (
            _Run(
                self,
                start,
                end,
                usage,
                linked,
                changes_of(meters, deferred, skipped, restarted),
            )
            for linked in (True, False)
        )
        visits: Dict[str, Tuple[Visit, ...]] = {}
        next_due: Dict[str, Optional[date]] = {}
        separate: List[Stop] = []
        for p in self.packages:
            visits[p.name], next_due[p.name] = run.resolve(p.name)
            own, _ = alone.resolve(p.name)
            separate.extend(_stops(self, own, downtime, cover_tasks=False))
        mine = [v for p in self.packages for v in visits[p.name]]
        stops = _stops(self, mine, downtime, cover_tasks=True)
        # The tasks a stop left off, onto their visits.
        visits = {
            name: tuple(_with_tasks(v, stops) for v in vs)
            for name, vs in visits.items()
        }
        stops = [_relinked(s, visits) for s in stops]
        notes = _notes(self, start, end, downtime, visits, usage)
        for p in self.packages:
            clock = run.resolver(p.name).clock
            notes += [f"{p.name!r}: {note}" for note in clock.notes(end)]
        result = StrategyVisits(
            start=start,
            end=end,
            stops=tuple(stops),
            visits=visits,
            totals=_totals(self, stops),
            separate=_totals(self, separate),
            packages={
                p.name: _summary(p, visits[p.name]) for p in self.packages
            },
            next_due=next_due,
            downtime=downtime,
            notes=tuple(notes),
            changes={
                p.name: tuple(run.resolver(p.name).clock.changes)
                for p in self.packages
                if run.resolver(p.name).clock.changes
            },
        )
        # What by_period sums again, kept off the result's fields.
        object.__setattr__(result, "_strategy", self)
        object.__setattr__(result, "_separate", tuple(separate))
        return result

    def alignment(self, start, end, usage=None) -> Alignment:
        """How often each pair of packages meets from ``start`` to
        ``end`` (both included), each on its own clock (every due date
        held on its date, no links applied): on the same day, within the
        shorter one's window, and the nearest miss.

        Parameters
        ----------
        start, end : datetime.date or str
            The first and last dates of the period.
        usage : UsageForecast or dict, optional
            The map from dates to meter readings, for a package with a
            limit by use, or each package's by its name, as ``visits``.

        Returns
        -------
        Alignment

        Examples
        --------
        >>> from repyability.schedule import Package, Recurrence, Strategy
        >>> monthly = Package("Monthly", every=Recurrence.monthly(day=1))
        >>> four = Package("4-weekly", window=(3, 3),
        ...                every=Recurrence.every(4, "weeks", "2027-01-01"))
        >>> (pair,) = Strategy([monthly, four]).alignment(
        ...     "2027-01-01", "2027-12-31").pairs
        >>> pair.same_day, pair.within_window, pair.nearest_miss
        (1, 4, 2)
        """
        start, end = _period(start, end)
        alone = _Run(self, start, end, usage, linked=False)
        past = end + timedelta(days=366)
        dates: Dict[str, List[date]] = {}
        for p in self.packages:
            r = alone.resolver(p.name)
            r.known_to(past)
            dates[p.name] = [v.date for v in r.visits]
        pairs = []
        for i, a in enumerate(self.packages):
            for b in self.packages[i + 1 :]:
                count = {
                    p.name: sum(start <= d <= end for d in dates[p.name])
                    for p in (a, b)
                }
                longer, shorter = (
                    (a, b) if count[a.name] <= count[b.name] else (b, a)
                )
                pairs.append(
                    _pair(
                        alone.resolver(longer.name),
                        alone.resolver(shorter.name),
                        start,
                        end,
                    )
                )
        return Alignment(
            start=start,
            end=end,
            pairs=tuple(pairs),
            notes=(
                "Each package on its own clock: every due date held on its "
                "date, no links applied.",
                "The longer of a pair has fewer visits in the period; its "
                "dates are met against the shorter one's nearest due date "
                "(the earlier on a tie) and window.",
                "The shorter one's dates run a year past the period's end; "
                "none before its start are known.",
            ),
        )

    def to_dict(self) -> dict:
        """The strategy as plain data, for JSON: a ``"kind"``, a
        ``"version"`` and its packages' ``to_dict()``.

        Returns
        -------
        dict
        """
        return {
            "kind": "strategy",
            "version": VERSION,
            "packages": [p.to_dict() for p in self.packages],
        }

    @classmethod
    def from_dict(cls, data) -> "Strategy":
        """A strategy from its ``to_dict()``.

        Parameters
        ----------
        data : dict
            The saved strategy.

        Returns
        -------
        Strategy
        """
        _kind(data, "strategy", "strategy")
        return cls([Package.from_dict(p) for p in data["packages"]])


def _pair(
    longer: "_Resolver", shorter: "_Resolver", start: date, end: date
) -> PairAlignment:
    """The visits of ``longer`` from ``start`` to ``end`` against
    ``shorter``'s due dates."""
    theirs = [due.moment.date() for due in shorter.clock.dues]
    visits = [at for at in longer.held if start <= at.moment.date() <= end]
    mine = [at.moment.date() for at in visits]
    offsets: List[Optional[int]] = []
    within = 0
    for at, t in zip(visits, mine):
        if theirs:
            nearest = min(theirs, key=lambda d: (abs((d - t).days), d))
            offsets.append((nearest - t).days)
        else:
            offsets.append(None)
        within += any(
            shorter.clock.limit_of(due).place(due, at) == 0
            for due in shorter.clock.dues
        )
    misses = [abs(o) for o in offsets if o]
    return PairAlignment(
        longer=longer.package.name,
        shorter=shorter.package.name,
        dates=tuple(mine),
        offsets=tuple(offsets),
        same_day=sum(o == 0 for o in offsets),
        within_window=within,
        nearest_miss=min(misses) if misses else None,
    )


def _waits_for(p: Package, packages: Sequence[Package]) -> Iterable[str]:
    """The packages ``p`` is worked out after: those that cover it, and
    those it joins or needs."""
    for q in packages:
        if p.name in q.covers:
            yield q.name
    yield from p.joins
    yield from p.needs


def _task_links(packages: Sequence[Package]) -> _TaskLinks:
    """The tasks each task covers, every one as ``(package, name)``."""
    tasks = {p.name: [t.name for t in p.tasks] for p in packages}
    out: _TaskLinks = {}
    for p in packages:
        for t in p.tasks:
            who = f"Task {t.name!r} of package {p.name!r} covers"
            out[p.name, t.name] = [
                _found_task(covered, tasks, who) for covered in t.covers
            ]
            if (p.name, t.name) in out[p.name, t.name]:
                raise ValueError(f"{who} itself.")
    return out


def _found_task(
    covered, tasks: Dict[str, List[str]], who: str
) -> Tuple[str, str]:
    """The task that ``covered`` names, as ``(package, name)``, ``tasks``
    being the names of each package's: a name alone is that of the one
    task that has it. ``who`` opens what a refusal says."""

    def listed(names) -> str:
        return ", ".join(map(repr, names)) or "none"

    if isinstance(covered, tuple):
        package, name = covered
        if package not in tasks:
            raise ValueError(
                f"{who} {name!r} of {package!r}, which is not a package of "
                f"the strategy (it has {listed(tasks)})."
            )
        if name not in tasks[package]:
            raise ValueError(
                f"{who} {name!r} of {package!r}, which has no such task (it "
                f"has {listed(tasks[package])})."
            )
        return package, name
    having = [p for p, names in tasks.items() if covered in names]
    if not having:
        text = f"{who} {covered!r}, which is not a task of the strategy."
        if covered in tasks:
            text += (
                " It is a package: name a task of it by the pair, "
                f"covers=[({covered!r}, ...)]."
            )
        raise ValueError(text)
    if len(having) > 1:
        raise ValueError(
            f"{who} {covered!r}, and more than one package has a task of "
            f"that name ({listed(having)}): say whose by the pair, "
            f"covers=[({having[0]!r}, {covered!r})], or a pair for each."
        )
    return having[0], covered


def _no_loop(edges: Mapping[Any, Sequence[Any]], what: str) -> None:
    """Refuse a loop in ``edges``, naming it."""
    state: Dict[Any, int] = {}

    def visit(node, path: list) -> None:
        state[node] = 1
        for nxt in edges.get(node, ()):
            if state.get(nxt) == 1:
                loop = path[path.index(nxt) :] + [nxt] if nxt in path else []
                raise ValueError(
                    f"The {what} links loop: "
                    + " -> ".join(map(repr, loop or [node, nxt]))
                    + f". Each {what} may only be worked out after the "
                    "ones it waits for (those covering it, joined or "
                    "needed), so the links may not come back round."
                )
            if state.get(nxt) is None:
                visit(nxt, path + [nxt])
        state[node] = 2

    for node in edges:
        if node not in state:
            visit(node, [node])


# ------------------------------------------------------------ the work


class _Resolver:
    """One package's visits in a ``_Run``, worked out lazily as far as
    asked: a smaller package asks a bigger one for its held visits near
    its own due dates."""

    def __init__(self, run: "_Run", package: Package) -> None:
        self.run, self.package = run, package
        self.clock = _Clock(
            package._clock(),
            run.start,
            run.end,
            {"usage": run.usage[package.name]},
            f" of package {package.name!r}",
            run.changes.get(package.name),
        )
        self.visits: List[Visit] = []
        self.held: List[_Done] = []

    def _last_done(self) -> Optional[date]:
        last = self.clock.last
        return None if last is None else last.date()

    def _restarts(self, due: _Due) -> bool:
        """Whether the limit that set ``due`` counts again from the date
        each visit happens."""
        return next(k.resets for k in self.clock.kinds if k.key == due.limit)

    def _settled(self, day: date) -> bool:
        """Whether every visit held on or before ``day`` is known: the
        next due date is so late that its window starts after it (or, for
        a package that needs another, it is due after ``day`` and was last
        done on or after it: its next visit is later than both)."""
        due = self.clock.pending()
        if due is None:
            return True
        p = self.package
        if not self.run.linked:
            return due.moment.date() > day
        if p.needs:
            last = self._last_done()
            return due.moment.date() > day and last is not None and last >= day
        return self.clock.limit_of(due).span(due)[0] > day

    def known_to(self, day: date) -> None:
        for _ in range(_MAX_DUES):
            if self._settled(day):
                return
            self._step()
        raise RuntimeError(
            f"Package {self.package.name!r} falls due more than "
            f"{_MAX_DUES} times in the period."
        )

    def held_in(self, first: date, last: date) -> List[_Done]:
        """When its visits are held from ``first`` to ``last``."""
        self.known_to(last)
        return [at for at in self.held if first <= at.moment.date() <= last]

    def _step(self) -> None:
        p, run = self.package, self.run
        due = self.clock.pending()
        assert due is not None
        d = due.moment.date()
        overdue = d < run.start
        status, on, by = "held", d, None
        limit = self.clock.limit_of(due)
        first, last = limit.span(due)
        if overdue:
            # It is done from the start on: there, unless its window runs on.
            on = first = run.start
            last = max(last, run.start)
        met, to = self.clock.move(due)
        own, by_use = on, limit.window.by_use

        def may(at: _Done) -> bool:
            """Whether a visit of another in those dates may take this one:
            by use, in its window (a visit by need, however early), and not
            past the most there may be since it was last done."""
            there = at.moment.date() == own
            if by_use and not (overdue and there):
                place = limit.place(due, at)
                if place > 0 or (place < 0 and not p.needs):
                    return False
            return there or not self.clock.past(at)

        found: Optional[Tuple[_Done, str]] = None
        done_last = self._last_done()
        if met:
            # Left out, or done on the date it was put off to: with a visit
            # there that it needs, that covers it or that it joins.
            status = met
            if to is not None:
                on = to.moment.date()
            for name, names in (
                ("needs", p.needs),
                ("covered", _covering(p, run.strategy)),
                ("joined", p.joins),
            ):
                if to is not None and run.linked and found is None:
                    found = run.nearest(names, on, on, on, lambda at: True)
                    status = met if found is None else name
        elif run.linked and p.needs:
            # Done at the needed package's last held visit in its window,
            # however early, after it was last done.
            found = run.latest(p.needs, last, done_last, may)
            status = "unplaced" if found is None else "needs"
        elif run.linked:
            if done_last is not None and self._restarts(due):
                first = max(first, min(done_last + timedelta(days=1), d))
            for status, names in (
                ("covered", _covering(p, run.strategy)),
                ("joined", p.joins),
            ):
                found = run.nearest(names, d, first, last, may)
                if found is not None:
                    break
            else:
                status = "held"
        if found is not None:
            on, by = found[0].moment.date(), found[1]
        done = to or _Done(_done_at(on, due.moment))
        if found is not None and by_use:
            done = found[0]
        self.visits.append(
            Visit(
                package=p.name,
                number=self.clock.number,
                due=d,
                date=on,
                moved=(on - d).days,
                status=status,
                by=by,
                tasks=(),
                left_off=(),
                limit=due.limit,
                reading=due.reading,
                overdue=overdue,
                past_limit=met != "skipped" and self.clock.past(done),
            )
        )
        if met == "skipped":
            self.clock.skip(due)
            return
        if status in _DONE:
            # (Done as it fell due, its meter read just that.)
            read = done.moment == due.moment and due.reading is not None
            self.held.append(
                _Done(done.moment, due.reading, due.meter, self.clock.forecast)
                if read
                else done
            )
        # (One overdue keeps on from the start, as a Task does.)
        kept = _done_at(run.start, due.moment) if overdue else due.moment
        self.clock.done(due, done, kept)


def _tasked(p: Package, visits: Iterable[Visit]) -> Tuple[Visit, ...]:
    """``p``'s ``visits`` with its tasks on each: done where the visit is
    held, left off where it is covered. (No date depends on the tasks.)"""
    if not p.tasks:
        return tuple(visits)
    out = []
    for v in visits:
        on = tuple(t.name for t in p.tasks if t.on_visit(v.number, v.due))
        done = v.status in _DONE
        out.append(
            replace(v, tasks=on if done else (), left_off=() if done else on)
        )
    return tuple(out)


def _covering(p: Package, strategy: Strategy) -> List[str]:
    return [q.name for q in strategy.packages if p.name in q.covers]


class _Run:
    """One call's packages, each resolved lazily; ``linked=False`` for
    each package on its own."""

    def __init__(
        self,
        strategy,
        start,
        end,
        usage,
        linked,
        changes: Mapping[str, _Changes] = {},
    ) -> None:
        self.strategy, self.start, self.end = strategy, start, end
        self.usage = _each_forecast(strategy._clocks(), usage, "package")
        self.linked = linked
        self.changes = changes
        self.resolvers: Dict[str, _Resolver] = {}

    def resolver(self, name: str) -> _Resolver:
        if name not in self.resolvers:
            package = self.strategy._package(name)
            self.resolvers[name] = _Resolver(self, package)
        return self.resolvers[name]

    def nearest(
        self, names: Sequence[str], d: date, first: date, last: date, may
    ) -> Optional[Tuple[_Done, str]]:
        """The held visit of any of ``names`` nearest ``d`` from ``first``
        to ``last``, of those that ``may`` (the earlier on a tie, then the
        first package named), with its package; None when there is none."""
        best: Optional[Tuple[Tuple[int, date], _Done, str]] = None
        for name in names:
            for at in filter(may, self.resolver(name).held_in(first, last)):
                day = at.moment.date()
                key = (abs((day - d).days), day)
                if best is None or key < best[0]:
                    best = (key, at, name)
        return None if best is None else (best[1], best[2])

    def latest(
        self, names: Sequence[str], last: date, after: Optional[date], may
    ) -> Optional[Tuple[_Done, str]]:
        """The latest held visit of any of ``names`` on or before ``last``
        and after ``after`` (None: any), of those that ``may``, with its
        package (the first named on a tie); None when there is none."""
        best: Optional[Tuple[_Done, str]] = None
        first = self.start if after is None else after + timedelta(days=1)
        for name in names:
            for at in filter(may, self.resolver(name).held_in(first, last)):
                if best is None or at.moment.date() > best[0].moment.date():
                    best = (at, name)
        return best

    def resolve(self, name: str) -> Tuple[Tuple[Visit, ...], Optional[date]]:
        """A package's visits in the period, and its first due date whose
        visit falls after it."""
        r = self.resolver(name)
        r.known_to(self.end)
        # One more, past the end, for the next due date.
        if not any(v.date > self.end for v in r.visits):
            if r.clock.pending() is not None:
                r._step()
        later = [v for v in r.visits if v.date > self.end]
        inside = (v for v in r.visits if self.start <= v.date <= self.end)
        return _tasked(r.package, inside), (later[0].due if later else None)


# ------------------------------------------------------------ stops


def _stops(
    strategy: Strategy,
    visits: Sequence[Visit],
    downtime: str,
    cover_tasks: bool,
) -> List[Stop]:
    """The stops the visits make: one a date, or (``cover_tasks`` False:
    each package on its own) one a visit."""
    groups: Dict[Any, List[Visit]] = {}
    for i, v in enumerate(visits):
        if v.status == "skipped":
            continue
        key = v.date if cover_tasks else (v.date, i)
        groups.setdefault(key, []).append(v)
    order = [p.name for p in strategy.packages]
    covers = _task_links(strategy.packages) if cover_tasks else {}
    out = []
    for key in sorted(groups):
        here = sorted(
            groups[key], key=lambda v: (order.index(v.package), v.number)
        )
        held = [v for v in here if v.status in _DONE]
        out.append(_stop(strategy, here[0].date, held, here, downtime, covers))
    return out


def _stop(strategy, day, held, here, downtime, covers: _TaskLinks) -> Stop:
    packages = {p.name: p for p in strategy.packages}
    on = [(v.package, t) for v in held for t in v.tasks]
    left = _left_off(covers, on)
    done = [x for x in on if x not in left]
    found = {(p.name, t.name): t for p in strategy.packages for t in p.tasks}
    tasks = [found[x] for x in done]
    visit_costs = [packages[v.package].visit_cost for v in held]
    hours_out = []
    for v in held:
        own = packages[v.package].downtime
        mine = [(v.package, name) for name in v.tasks]
        work = _out_of_use(
            [found[x].downtime for x in mine if x not in left], downtime
        )
        if own is not None or work is not None:
            hours_out.append((own or 0.0) + (work or 0.0))
    visit_cost = _largest(visit_costs)
    task_cost = _summed([t.cost for t in tasks])
    return Stop(
        date=day,
        held=tuple(held),
        covered=tuple(v for v in here if v.status == "covered"),
        tasks=tuple(done),
        left_off=tuple(left),
        visit_cost=visit_cost,
        task_cost=task_cost,
        cost=(
            (visit_cost or 0.0) + (task_cost or 0.0)
            if visit_cost is not None or any(t.cost is not None for t in tasks)
            else None
        ),
        hours=_summed([t.duration for t in tasks]),
        downtime=_out_of_use(hours_out, downtime),
    )


def _left_off(
    covers: _TaskLinks, on: List[Tuple[str, str]]
) -> List[Tuple[str, str]]:
    """The tasks at a stop that another task done there covers (those each
    ``covers``). A task left off covers nothing; the links do not loop, so
    this settles."""
    memo: Dict[Tuple[str, str], bool] = {}
    covering = [y for y in on if covers.get(y)]

    def left(x: Tuple[str, str]) -> bool:
        if x not in memo:
            memo[x] = any(x in covers[y] and not left(y) for y in covering)
        return memo[x]

    return [x for x in on if left(x)]


def _with_tasks(v: Visit, stops: Sequence[Stop]) -> Visit:
    """``v`` with the tasks its stop left off moved to ``left_off``."""
    if v.status not in _DONE:
        return v
    stop = next(s for s in stops if s.date == v.date)
    gone = {t for (p, t) in stop.left_off if p == v.package}
    if not gone:
        return v
    return Visit(
        **{
            **{k: getattr(v, k) for k in v},
            "tasks": tuple(t for t in v.tasks if t not in gone),
            "left_off": tuple(t for t in v.tasks if t in gone),
        }
    )


def _relinked(stop: Stop, visits: Dict[str, Tuple[Visit, ...]]) -> Stop:
    """``stop`` holding the visits with their tasks settled."""

    def again(v: Visit) -> Visit:
        # (A restart numbers its visits again: by when it was due, too.)
        this = v.number, v.due, v.reading
        return next(
            w
            for w in visits[v.package]
            if (w.number, w.due, w.reading) == this
        )

    return Stop(
        **{
            **{k: getattr(stop, k) for k in stop},
            "held": tuple(again(v) for v in stop.held),
            "covered": tuple(again(v) for v in stop.covered),
        }
    )


def _largest(values: Sequence[Optional[float]]) -> Optional[float]:
    given = [x for x in values if x is not None]
    return max(given) if given else None


def _out_of_use(
    hours: Sequence[Optional[float]], downtime: str
) -> Optional[float]:
    """The hours out of use of tasks at one visit, or of visits at one stop:
    the longest, or their sum; None when none is given."""
    if downtime == "longest":
        return _largest(hours)
    given = [x for x in hours if x is not None]
    return sum(given) if given else None


def _summed(values: Sequence[Optional[float]]) -> Optional[float]:
    """The values given, summed; 0 for none at all, None when every one
    is missing."""
    if not values:
        return 0.0
    given = [x for x in values if x is not None]
    return float(sum(given)) if given else None


def _totals(strategy: Strategy, stops: Sequence[Stop]) -> StrategyTotals:
    """``stops`` summed, naming what was not given."""

    def total(key: str) -> Optional[float]:
        values = [getattr(s, key) for s in stops]
        given = [x for x in values if x is not None]
        if values and not given:
            return None
        return float(sum(given))

    packages = {p.name: p for p in strategy.packages}
    tasks = {(p.name, t.name): t for p in strategy.packages for t in p.tasks}
    held = {v.package for s in stops for v in s.held}
    done = {x for s in stops for x in s.tasks}
    order = [p.name for p in strategy.packages]
    in_order = sorted(done, key=lambda x: (order.index(x[0]), x[1]))
    return StrategyTotals(
        stops=len(stops),
        visit_cost=total("visit_cost"),
        task_cost=total("task_cost"),
        cost=total("cost"),
        hours=total("hours"),
        downtime=total("downtime"),
        no_visit_cost=tuple(
            n for n in order if n in held and packages[n].visit_cost is None
        ),
        no_downtime=tuple(
            n
            for n in order
            if n in held
            and packages[n].downtime is None
            and all(t.downtime is None for t in packages[n].tasks)
        ),
        no_cost=tuple(x for x in in_order if tasks[x].cost is None),
        no_hours=tuple(x for x in in_order if tasks[x].duration is None),
    )


def _summary(p: Package, visits: Sequence[Visit]) -> PackageSummary:
    """A package's visits counted, with its days early and late and its
    longest gap."""
    count = dict.fromkeys((*_DONE, "covered", "skipped"), 0)
    for v in visits:
        count[v.status] += 1
    attended = [v for v in visits if v.status != "skipped"]
    days = sorted({v.date for v in attended})
    if p.last_done is not None and (not days or p.last_done < days[0]):
        days.insert(0, p.last_done)
    gaps = [(b - a).days for a, b in zip(days, days[1:])]
    return PackageSummary(
        package=p.name,
        due=len(visits),
        **count,
        most_early=max([-v.moved for v in attended] + [0]),
        most_late=max([v.moved for v in attended] + [0]),
        longest_gap=max(gaps) if gaps else None,
        past_limit=sum(v.past_limit for v in visits),
    )


def _notes(strategy, start, end, downtime, visits, usage) -> List[str]:
    out = [
        "Packages are worked out biggest first: each after the packages "
        "that cover it, that it joins and that it needs.",
        "A visit of a package that needs another is done at the needed "
        "package's last held visit on or before its due date plus its "
        "late window, after it was last done; with none, it is held on "
        "its due date and marked unplaced. It is never covered or joined.",
        "A visit is covered when a package that covers it is held within "
        "its window (days early to days late of its due date): at the "
        "nearest such date, the earlier on a tie; it is not held, and its "
        "tasks are not done. A covered visit covers nothing itself. On a "
        "clock that counts again from each visit, none moves back to the "
        "date of the last, however wide the window.",
        "Else a visit joins the nearest held visit (the earlier on a tie) "
        "of a package it joins within its window, and is done there, at "
        "the same stop. A held visit is one that is done: held, joined or "
        "done at a needed visit.",
        "Visits are numbered by due date from 1 at the first due date of "
        "the forecast, covered ones included, so every-Nth tasks keep "
        "their rhythm.",
        "Visits on the same date are one stop: one visit cost (the "
        "largest of the packages held there), out of use for the "
        + ("longest of them." if downtime == "longest" else "sum of them."),
        "Windows are whole days; (0, 0) is the same day only. Each visit "
        "is assumed done on the date these rules put it.",
    ]
    clocks = {p.name: p._clock() for p in strategy.packages}
    if any(w.by_use for c in clocks.values() for w in c._windows().values()):
        out.append(
            "A window by use is read on the package's meter when the other's "
            "visit is done: one by use at its reading, one by the calendar "
            "at the start of its day."
        )
    if any(p.limit for p in strategy.packages):
        out.append(
            "No visit is covered, joined or done at a needed visit past the "
            "most there may be since it was last done (limit=): one that "
            "would be is done on its own date."
        )
    if any(t.downtime is not None for p in strategy.packages for t in p.tasks):
        out.append(
            "A visit's hours out of use are its package's own and then "
            + ("the longest" if downtime == "longest" else "the sum")
            + " of its tasks'."
        )
    if isinstance(usage, Mapping):
        for name, one in usage.items():
            found = _forecast_covers(clocks[name]._limits(), start, end, one)
            out += [f"{name!r}: {note}" for note in found]
    else:
        every = [k for clock in clocks.values() for k in clock._limits()]
        out += _forecast_covers(every, start, end, usage)
    for p in strategy.packages:
        kinds = p._clock()._limits()
        resets = [k.resets for k in kinds]
        if isinstance(p.resets, str):
            how = (
                "counts on from each due point where the visit is in its "
                "window"
                + (" or late" if p.resets == "due" else "")
                + ", and else again from the date it happens"
            )
        elif all(resets):
            how = (
                "counts again from the date each visit is held, covered, "
                "joined or done at a needed visit"
            )
        elif not any(resets):
            how = "keeps its own dates, whatever happens to a visit"
        elif len(kinds) == 2:
            how = (
                "counts again from each visit by its resetting limit, and "
                "keeps the other's dates"
            )
        else:
            how = (
                "counts again from each visit by its resetting limits, and "
                "keeps the others' dates"
            )
        out.append(f"{p.name!r}: its clock {how}.")
        set_by = {v.limit for v in visits[p.name]}
        if len(kinds) > 1 and set_by:
            for kind in kinds:
                if kind.key not in set_by:
                    out.append(
                        f'{p.name!r}: the limit "{kind.describe()}" set '
                        "none of its due dates in the period."
                    )
        for v in visits[p.name]:
            if v.overdue:
                how = {
                    "covered": f"covered by {v.by!r}",
                    "joined": f"joined to {v.by!r}",
                    "needs": f"done at {v.by!r}",
                }.get(v.status, "held")
                out.append(
                    f"{p.name!r} was overdue at {start}: due on {v.due}, "
                    f"{_when_last_done(p._clock())}; {how} on {v.date}."
                )
            if v.past_limit:
                out.append(
                    f"{p.name!r} due on {v.due} is past its limit (at most "
                    f"{_windows.describe_most(p.limit)} since it was last "
                    f"done) on {v.date}."
                )
            if v.status == "unplaced":
                out.append(
                    f"{p.name!r} due on {v.due}: no visit of "
                    + ", ".join(map(repr, p.needs))
                    + " on or before its window's end, after it was last "
                    f"done; held on {v.date} (unplaced)."
                )
        for rule in _rules(kinds):
            out.extend(f"{p.name!r}: {t}" for t in rule.notes(start, end).text)
    return out
