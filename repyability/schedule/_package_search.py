"""Which tasks to do together, and how often: ``best_packages`` (UC-120 of
this package's ``README.md``).

A strategy here is each task put in one of the packages offered, and those
that hold a task (with any that are ``fixed``) held by the rules of
``Strategy.visits``, which prices it: its stops, their costs and their
hours. What the failures a task leaves then cost is ``task_value``'s, on the
dates the task is done.

**No date depends on the tasks**, only on which packages are held. So with
the same packages held, what a task adds to a strategy's costs in one of them
does not depend on where the others are, and nor does what it adds to the
hours, where the hours at a stop are added up. The least that a set of
packages can cost is then its visits with nothing done at them, and each task
where it adds the least: a bound, and the answer itself unless something ties
the tasks to each other (a limit on the hours, tasks kept apart). Where the
work at a stop goes on side by side, its hours are the longest task's, which
more tasks never shorten: the least hours are then at least those with any one
task where it adds the least.

A small problem is priced strategy by strategy, all of them. A bigger one
takes the sets of packages in order of their bounds, until none is better than
the best strategy found; for each, the tasks go in one at a time, each where
the strategy is then the best, and then one is moved, or two change places,
for as long as that improves it. The least of the bounds says how far the best
found may be from the best there is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from itertools import combinations, product
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from repyability.utils import checks
from repyability.utils.own_models import owns_models

from . import _windows
from ._does import Finds, Inspects, Replaces
from ._packages import (
    DOWNTIME,
    Package,
    PackageTask,
    Strategy,
    StrategyVisits,
    Visit,
    _names,
    _Run,
    _stops,
    _tasked,
    _totals,
    _waits_for,
    _window,
)
from ._recurrence import Recurrence, _period, _ScheduleResult
from ._service import Services, simulates
from ._task import Task, _amount
from ._usage import UsageForecast
from ._value import task_value

#: What a strategy may be the best by.
LEAST = ("cost", "downtime")

#: The most sets of packages a bigger problem is searched by.
MOST_SETS = 2**10

#: How close, as a share, two values summed in different orders are taken as
#: the same.
_ROUNDING = 1e-9


@owns_models
@dataclass(frozen=True)
class TaskChoice:
    """A task to put in one of an asset's packages, and what is known of it:
    where it may go, and what it does to a life. Plain data for
    [`best_packages`][repyability.schedule.best_packages].

    Parameters
    ----------
    task : PackageTask
        The task, with its ``cost`` each time, the hours the asset is out of
        use for it (``downtime``) and its hours of labour (``duration``).
    packages : str or sequence of str, optional
        The names of the packages it may go in: those held often enough for
        it. By default any of ``packages=`` (and none of ``fixed=``, but for
        those it ``needs``).
    window : (int, int), optional
        The most whole days early and late it may be done: it then goes only
        in a package whose ``window`` is no wider. By default any will do.
    needs : str or sequence of str, optional
        The ``fixed`` packages it is only done at (a shutdown), by name: it
        then goes in one of them, or in an offered package that ``needs``
        them.
    does : Replaces, Finds, Inspects or Services, optional
        What the task does, where a life is known: the failures it leaves on
        the dates it is done (or covered) are then in the costs, as
        [`task_value`][repyability.schedule.task_value] works them out. By
        default no failure is counted.
    age : float, optional
        How old the part, device or unit is when the period starts, in
        ``unit``; by default 0.
    unit : str, optional
        The unit its life is in, as ``task_value``'s: by default the one its
        model's label names, else hours.
    failure_downtime : float, optional
        The hours the asset is out of use at each of those failures, at least
        0; None when not given. (What a test or an inspection finds is
        repaired at no hours.)

    Examples
    --------
    >>> from repyability.schedule import PackageTask, TaskChoice
    >>> oil = TaskChoice(PackageTask("Change the oil", cost=250.0),
    ...                  packages=["Monthly", "Quarterly"], window=(7, 7))
    >>> oil.packages
    ('Monthly', 'Quarterly')
    """

    task: PackageTask
    packages: Optional[Tuple[str, ...]] = None
    window: Optional[Tuple[int, int]] = field(default=None, kw_only=True)
    needs: Tuple[str, ...] = field(default=(), kw_only=True)
    does: Any = field(default=None, kw_only=True)
    age: float = field(default=0.0, kw_only=True)
    unit: Optional[str] = field(default=None, kw_only=True)
    failure_downtime: Optional[float] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.task, PackageTask):
            raise TypeError(
                f"TaskChoice takes a PackageTask; got {self.task!r}."
            )
        whose, does = f"Task {self.task.name!r}", self.does
        put = object.__setattr__
        if self.packages is not None:
            put(self, "packages", _names(self.packages, "packages"))
            if not self.packages:
                raise ValueError(
                    f"{whose} may go in no package (packages=[]): name one, "
                    "or leave packages out for any."
                )
        put(self, "needs", _names(self.needs, "needs"))
        if self.window is not None:
            put(self, "window", _window(self.window))
        hours = _amount(self.failure_downtime, "failure_downtime", "hours")
        put(self, "failure_downtime", hours)
        if does is None:
            if hours is not None:
                raise ValueError(
                    f"{whose} has a failure_downtime and no does=, which "
                    "says what fails: give does=, or leave it out."
                )
            return
        if not isinstance(does, (Replaces, Finds, Inspects, Services)):
            raise TypeError(
                "does must say what the task does: Replaces(part), "
                "Finds(device, ...), Inspects(part, ...) or Services(plan, "
                f"effect); got {does!r}."
            )
        if self.task.cost is None:
            raise ValueError(
                f"{whose} has a does= and no cost: give PackageTask(..., "
                "cost=) (0.0 if it is free)."
            )
        if isinstance(does, Services) and does.no_effect:
            raise ValueError(
                f"{whose} has no stated effect on its unit's failures, which "
                "are then the same in any package: give Services an effect=, "
                "or leave does out."
            )
        if isinstance(does, Services) and simulates(does, 0):
            raise NotImplementedError(
                f"{whose} is a service whose failures are simulated, and the "
                "search compares strategies by values that are worked out: "
                "price the strategies you have in mind with Strategy.visits, "
                "and the service on the dates of each with task_value."
            )


@dataclass(frozen=True)
class BestPackages(_ScheduleResult):
    """The best packages found for an asset's tasks: returned by
    [`best_packages`][repyability.schedule.best_packages].

    Attributes
    ----------
    packages : dict
        The names of the tasks in each package held, by the package's name.
    strategy : Strategy
        The packages themselves, to save, or to ask for the visits of
        another period.
    visits : StrategyVisits
        Their visits in the period, as ``strategy.visits`` gives them: the
        stops, the totals, and each package on its own (``separate``).
    cost : float or None
        What the strategy costs over the period: its stops
        (``visits.totals.cost``) and the failures in ``failure_cost``. None
        when nothing has a cost.
    downtime : float or None
        The hours out of use over the period, at its stops
        (``visits.totals.downtime``) and at those failures. None when nothing
        has any.
    failure_cost : dict
        For each task with a ``does``, by its name, the expected cost over the
        period of the failures it leaves and of repairing or replacing what
        it finds (undiscounted).
    failures : dict
        And how many failures are expected (``task_value``'s
        ``failures_with``).
    least : str
        What it was chosen by: ``"cost"`` or ``"downtime"``.
    downtime_limit : float or None
        The most hours out of use allowed.
    proven : bool
        Whether no strategy allowed has less of it.
    bound : float or None
        What no strategy allowed has less than, of ``least``: the strategy's
        own value when it is ``proven``. None where none is worked out (some
        task covers another).
    tried : int
        How many strategies were priced.
    notes : tuple of str
        How it was searched, and what was assumed.
    """

    packages: Dict[str, Tuple[str, ...]]
    strategy: Strategy
    visits: StrategyVisits
    cost: Optional[float]
    downtime: Optional[float]
    failure_cost: Dict[str, float]
    failures: Dict[str, float]
    least: str
    downtime_limit: Optional[float]
    proven: bool
    bound: Optional[float]
    tried: int
    notes: Tuple[str, ...]


def best_packages(
    tasks,
    packages,
    start,
    end,
    usage=None,
    *,
    fixed=(),
    least="cost",
    downtime_limit=None,
    together=(),
    apart=(),
    most=None,
    downtime="longest",
    tries=2000,
) -> BestPackages:
    """Which tasks to do together, and how often: the packages, of those
    offered, that cost an asset the least over a period, or keep it out of
    use the least.

    In plain terms: every visit costs a call-out and some hours out of use,
    so tasks are worth doing together, and a task done more often than it
    needs to be costs more, unless it prevents failures. This puts each task
    in one of the packages it may go in, prices the visits that makes
    (``Strategy.visits``) and the failures they leave (``task_value``), and
    gives the best. A small problem is searched in full. A bigger one may
    not be: the result then says so (``proven``), and what no strategy can do
    better than (``bound``).

    Parameters
    ----------
    tasks : sequence of PackageTask or TaskChoice
        The asset's tasks, with names that differ. A ``TaskChoice`` says more
        of a task: which packages it may go in, how far it may move, what it
        needs, and what it does to a life.
    packages : sequence of Package
        The packages offered, without tasks: when each falls due, what a
        visit costs (``visit_cost``) and takes (``downtime``) before its
        tasks, how far it may move (``window``), and those it ``joins`` or
        ``needs``. One that is given no task is not held, and links to it fall
        away.
    start, end : datetime.date or str
        The first and last dates of the period, both included.
    usage : UsageForecast, optional
        The map from dates to meter readings, for a package with a limit by
        use (see ``Task.due``) and for the lives of the tasks that have one,
        which are on the calendar without it.
    fixed : sequence of Package, optional
        Packages held whatever is chosen (the site's shutdowns, an overhaul),
        with the tasks they have. The others may join or need them, and a task
        may go in one that its ``packages`` or its ``needs`` names. One that
        ``covers`` an offered package does the work of whatever tasks are put
        in it.
    least : {"cost", "downtime"}, optional
        What the best strategy has the least of; of strategies equal by it,
        the one with the least of the other. By default ``"cost"``.
    downtime_limit : float, optional
        The most hours out of use over the period.
    together : sequence of sequences of str, optional
        Tasks that go in one package, by name: ``[("Drain", "Refill")]``.
    apart : sequence of sequences of str, optional
        Tasks never done at the same stop, in one package or in two that
        meet.
    most : int, optional
        The most of ``packages`` to hold; by default any number.
    downtime : {"longest", "sum"}, optional
        How the hours out of use of the tasks at one visit, and of the visits
        at one stop, combine: the longest of them (the default: the work goes
        on side by side) or their sum.
    tries : int, optional
        The most strategies to price, by default 2,000: a problem with no more
        is searched in full.

    Returns
    -------
    BestPackages

    Raises
    ------
    ValueError
        If an argument is out of range or names no task or package; if a cost
        (or, with ``least="downtime"`` or a limit, the hours out of use) is
        not given; if a bigger problem has more than 1,024 sets of packages
        to hold (ten packages, or more with ``most``); or if no strategy found
        keeps to ``downtime_limit`` and ``apart``.
    TypeError
        If ``tasks``, ``packages`` or ``fixed`` hold anything else.

    Examples
    --------
    Greasing at least every 6 weeks and an oil change at least every quarter,
    a visit costing 400: the oil is changed on visits of its own, but for the
    one the two have in common.

    >>> from repyability.schedule import (
    ...     Package, PackageTask, Recurrence, TaskChoice, best_packages)
    >>> six_weekly = Package("6-weekly", visit_cost=400.0,
    ...     every=Recurrence.every(6, "weeks", "2027-01-04"))
    >>> quarterly = Package("Quarterly", visit_cost=400.0,
    ...     every=Recurrence.every(3, "months", "2027-01-04"))
    >>> best = best_packages(
    ...     [TaskChoice(PackageTask("Grease", cost=60.0), "6-weekly"),
    ...      PackageTask("Change the oil", cost=450.0)],
    ...     [six_weekly, quarterly], "2027-01-01", "2027-12-31")
    >>> best.packages
    {'6-weekly': ('Grease',), 'Quarterly': ('Change the oil',)}
    >>> best.cost, best.visits.totals.stops, best.proven
    (7140.0, 12, True)
    """
    if usage is not None and not isinstance(usage, UsageForecast):
        raise TypeError(
            "usage must be one UsageForecast, which the packages and the "
            f"lives of their tasks are read from; got {usage!r}."
        )
    checks.one_of("least", least, LEAST)
    checks.one_of("downtime", downtime, DOWNTIME)
    search = _Search(
        _choices(tasks),
        _packages(packages, "packages"),
        _packages(fixed, "fixed"),
        *_period(start, end),
        usage,
        _groups(together, "together"),
        _groups(apart, "apart"),
        None if most is None else checks.whole_number(most, "most"),
        downtime,
        least,
        _amount(downtime_limit, "downtime_limit", "hours out of use"),
        checks.whole_number(tries, "tries"),
    )
    return search.result()


def _choices(tasks) -> Tuple[TaskChoice, ...]:
    """``tasks`` as ``TaskChoice``s, a plain task one that may go in any of
    the packages offered."""
    if isinstance(tasks, (PackageTask, TaskChoice)):
        tasks = (tasks,)
    found = []
    for task in tasks:
        if isinstance(task, PackageTask):
            task = TaskChoice(task)
        if not isinstance(task, TaskChoice):
            raise TypeError(
                "tasks must be a list of PackageTask or TaskChoice; got "
                f"{task!r}."
            )
        found.append(task)
    if not found:
        raise ValueError("tasks is empty: give at least one task.")
    return tuple(found)


def _packages(packages, name: str) -> Tuple[Package, ...]:
    if isinstance(packages, Package):
        packages = (packages,)
    packages = tuple(packages)
    if not all(isinstance(p, Package) for p in packages):
        raise TypeError(f"{name} must be a list of Package; got {packages!r}.")
    return packages


def _groups(groups, name: str) -> List[Tuple[str, ...]]:
    """``together`` or ``apart``: groups of two tasks' names or more."""
    groups = [] if groups is None else groups
    if isinstance(groups, str) or not all(
        isinstance(g, (list, tuple)) and len(g) > 1 for g in groups
    ):
        raise ValueError(
            f"{name} must be a list of groups of two tasks or more, by name, "
            f"such as [('Drain', 'Refill')]; got {groups!r}."
        )
    return [_names(g, name) for g in groups]


#: The visits of each package held, by its name.
_Dates = Dict[str, Tuple[Visit, ...]]


class _Priced(NamedTuple):
    """A strategy priced: its stops and the failures it leaves, summed."""

    places: Dict[int, str]  # the package each group of tasks is in
    meet: int  # the stops where tasks to be kept apart meet
    cost: float
    stopped: float  # hours out of use at the stops
    failed: float  # and at the failures
    left: Dict[str, Tuple[float, float]]  # each task's: their cost and count


class _Search:
    """One call: its tasks, in the groups that go together, the packages, and
    each strategy priced."""

    def __init__(
        self,
        choices: Sequence[TaskChoice],
        packages: Sequence[Package],
        fixed: Sequence[Package],
        start: date,
        end: date,
        usage: Optional[UsageForecast],
        together: Sequence[Tuple[str, ...]],
        apart: Sequence[Tuple[str, ...]],
        most: Optional[int],
        downtime: str,
        least: str,
        limit: Optional[float],
        tries: int,
    ) -> None:
        self.start, self.end, self.usage = start, end, usage
        self.downtime, self.least, self.limit = downtime, least, limit
        self.tries = tries
        self.packages = {p.name: p for p in (*fixed, *packages)}
        self.fixed = frozenset(p.name for p in fixed)
        self.offered = frozenset(p.name for p in packages)
        self.most = len(packages) if most is None else most
        self.tasks = {c.task.name: c for c in choices}
        theirs = [t for p in fixed for t in p.tasks]
        self._check_names(choices, packages, fixed, theirs)
        self._check_given(choices)
        known = {*self.tasks, *(t.name for t in theirs)}
        for name, groups, names in (
            ("together", together, set(self.tasks)),
            ("apart", apart, known),
        ):
            for other in (n for group in groups for n in group):
                if other not in names:
                    raise ValueError(
                        f"{name} names {other!r}, which is not one of the "
                        f"tasks ({_listed(sorted(names))})."
                    )
        self.groups = _joined(list(self.tasks), together)
        self.apart = {
            frozenset(pair) for g in apart for pair in combinations(g, 2)
        }
        for group in self.groups:
            for a, b in combinations(group, 2):
                if frozenset((a, b)) in self.apart:
                    raise ValueError(
                        f"together and apart both name tasks {a!r} and {b!r}: "
                        "leave them out of one."
                    )
        self.options = [self._options(group) for group in self.groups]
        #: Whether some task leaves another off, so that what one adds depends
        #: on where the others are.
        self.covering = any(
            t.covers for t in (*theirs, *(c.task for c in choices))
        )
        self._dates: Dict[Tuple[str, FrozenSet[str]], Tuple[Visit, ...]] = {}
        self._adds: Dict[Tuple[int, str, FrozenSet[str]], _Priced] = {}
        self._left: Dict[Tuple[str, Tuple[date, ...]], tuple] = {}
        self._found: Dict[Tuple[str, ...], _Priced] = {}
        self._lived: Optional[UsageForecast] = None

    # -- what is given -------------------------------------------------------

    def _check_names(self, choices, packages, fixed, theirs) -> None:
        """Refuse names used twice, and links to what may not be there."""
        ours = [c.task.name for c in choices]
        for kind, names in (
            ("package", [p.name for p in (*fixed, *packages)]),
            ("task", [*ours, *{t.name for t in theirs}]),
        ):
            twice = sorted({n for n in names if names.count(n) > 1})
            if twice:
                raise ValueError(
                    f"Each {kind} needs its own name; {_listed(twice)} is "
                    "used more than once."
                )
        for p in packages:
            if p.tasks:
                raise ValueError(
                    f"Package {p.name!r} is offered with tasks in it: put "
                    "them in tasks=, or the package in fixed=, to be held as "
                    "it is."
                )
            if p.covers:
                raise ValueError(
                    f"Package {p.name!r} covers {_listed(p.covers)}: the "
                    "tasks of a covered visit are not done, and those the "
                    "search puts in this one do not do their work. Give "
                    "joins= instead, and both are done at one stop; or the "
                    "package with the tasks that do it all, in fixed=."
                )
        for p in (*fixed, *packages):
            for kind, linked in p._links():
                unknown = [n for n in linked if n not in self.packages]
                if unknown:
                    raise ValueError(
                        f"Package {p.name!r} {kind} {_listed(unknown)}, not "
                        f"one of the packages ({_listed(self.packages)})."
                    )
        for whose, needs in (
            *((f"Package {p.name!r}", p.needs) for p in (*fixed, *packages)),
            *((f"Task {c.task.name!r}", c.needs) for c in choices),
        ):
            missing = [n for n in needs if n not in self.fixed]
            if missing:
                raise ValueError(
                    f"{whose} needs {_listed(missing)}, which may not be "
                    "held: what others need goes in fixed=."
                )
        for t in (*theirs, *(c.task for c in choices)):
            for named in t.covers:
                if isinstance(named, tuple) and named[1] in self.tasks:
                    raise ValueError(
                        f"Task {t.name!r} covers {named!r}, and which package "
                        f"{named[1]!r} is in is what is looked for: name the "
                        "task alone."
                    )

    def _check_given(self, choices) -> None:
        """Refuse what the search adds up and was not given."""
        wanted = []
        if self.least == "cost":
            wanted.append(("visit_cost", "cost", "in your currency"))
        if self.least == "downtime" or self.limit is not None:
            wanted.append(("downtime", "downtime", "in hours"))
        for of_package, of_task, unit in wanted:
            for whose, thing, name in (
                *(
                    (f"Package {p.name!r}", p, of_package)
                    for p in self.packages.values()
                ),
                *((f"Task {c.task.name!r}", c.task, of_task) for c in choices),
            ):
                if getattr(thing, name) is None:
                    raise ValueError(
                        f"{whose} has no {name}, which the search adds up: "
                        f"give {type(thing).__name__}(..., {name}=), {unit} "
                        "(0.0 if none)."
                    )
        for c in choices:
            hours = c.does is None or c.failure_downtime is not None
            if not hours and any(of == "downtime" for of, _, _ in wanted):
                raise ValueError(
                    f"Task {c.task.name!r} leaves failures, and the search "
                    "adds up the hours out of use: give TaskChoice(..., "
                    "failure_downtime=), in hours at each (0.0 if none)."
                )

    def _options(self, group: Tuple[str, ...]) -> Tuple[str, ...]:
        """The packages that may have every task of ``group``."""
        for name in group:
            for other in self.tasks[name].packages or ():
                if other not in self.packages:
                    raise ValueError(
                        f"Task {name!r} may go in {other!r}, which is not one "
                        f"of the packages ({_listed(self.packages)})."
                    )
        found = tuple(
            p.name
            for p in self.packages.values()
            if all(self._may_have(p, self.tasks[name]) for name in group)
        )
        if not found:
            raise ValueError(
                (
                    f"Task {group[0]!r} may go in none of the packages"
                    if len(group) == 1
                    else f"Tasks {_listed(group)} go together, and none of "
                    "the packages may have them all"
                )
                + f" ({_listed(self.packages)}): offer one that suits, or "
                "see its packages=, window= and needs=."
            )
        return found

    def _may_have(self, p: Package, choice: TaskChoice) -> bool:
        """Whether ``choice`` may go in ``p``: a package it names (by default
        one offered, or one it needs), at what it needs, that moves no further
        than it may."""
        if choice.packages is not None:
            named = p.name in choice.packages
        else:
            named = p.name in self.offered or p.name in choice.needs
        there = p.name in choice.needs or (
            bool(p.needs) and set(p.needs) <= set(choice.needs)
        )
        named = named and (there or not choice.needs)
        if not named or choice.window is None:
            return named
        window = _windows.days(p.window)
        if window is None:
            raise ValueError(
                f"Task {choice.task.name!r} has a window in days, and package "
                f"{p.name!r} moves by {_windows.describe(p.window)}: name the "
                "packages it may go in (packages=), and leave its window out."
            )
        return window[0] <= choice.window[0] and window[1] <= choice.window[1]

    # -- one strategy --------------------------------------------------------

    def strategy(
        self, held: Iterable[str], places: Dict[int, str]
    ) -> Strategy:
        """The packages ``held``, with the tasks ``places`` puts in them, each
        linked to what is there."""
        placed = {
            n: name for i, name in places.items() for n in self.groups[i]
        }
        inside: Dict[str, List[PackageTask]] = {name: [] for name in held}
        for n, choice in self.tasks.items():
            if n in placed:
                inside[placed[n]].append(choice.task)

        def here(names: Tuple[str, ...]) -> Tuple[str, ...]:
            return tuple(n for n in names if n in inside)

        def linked(t: PackageTask) -> PackageTask:
            if not t.covers:
                return t
            waiting = set(self.tasks) - set(placed)
            covers = tuple(n for n in t.covers if n not in waiting)
            return replace(t, covers=covers)

        return Strategy(
            [
                replace(
                    p,
                    tasks=tuple(map(linked, (*p.tasks, *inside[p.name]))),
                    covers=here(p.covers),
                    joins=here(p.joins),
                    needs=here(p.needs),
                )
                for p in self.packages.values()
                if p.name in inside
            ]
        )

    def waited(self, name: str, held: FrozenSet[str]) -> FrozenSet[str]:
        """``name``, and those of ``held`` that have a say in its dates: the
        packages it waits for, those they wait for, and so on."""
        there = [self.packages[n] for n in self.packages if n in held]
        found: Set[str] = set()
        new = {name}
        while new:
            found |= new
            new = {
                n
                for p in there
                if p.name in new
                for n in _waits_for(p, there)
                if n in held
            } - found
        return frozenset(found)

    def dates(self, held: FrozenSet[str]) -> _Dates:
        """The visits of the packages ``held``: the same whatever tasks are in
        them."""
        found = {}
        for name in held:
            key = name, self.waited(name, held)
            if key not in self._dates:
                run = _Run(
                    self.strategy(key[1], {}),
                    self.start,
                    self.end,
                    self.usage,
                    linked=True,
                )
                self._dates[key] = run.resolve(name)[0]
            found[name] = self._dates[key]
        return found

    def price(self, places: Dict[int, str]) -> _Priced:
        """The strategy with every group in its place, ``places``."""
        key = tuple(places[i] for i in range(len(self.groups)))
        if key not in self._found:
            held = self.fixed | self.offered.intersection(key)
            self._found[key] = self.part(places, self.dates(held))
        return self._found[key]

    def part(self, places: Dict[int, str], dates: _Dates) -> _Priced:
        """The strategy of the packages with ``dates``, and the groups of
        ``places`` alone in them: priced by ``Strategy.visits``' rules, and
        the failures by ``task_value``."""
        strategy = self.strategy(dates, places)
        visits = [
            v for p in strategy.packages for v in _tasked(p, dates[p.name])
        ]
        stops = _stops(strategy, visits, self.downtime, cover_tasks=True)
        totals = _totals(strategy, stops)
        done: Dict[str, List[date]] = {}
        meet = 0
        for stop in stops:
            names = {name for _, name in stop.tasks}
            meet += any(pair <= names for pair in self.apart)
            # One that is covered is as good as done: what covers it is.
            covered = {name for _, name in stop.left_off}
            covered.update(n for v in stop.covered for n in v.left_off)
            for name in names | covered:
                done.setdefault(name, []).append(stop.date)
        left = {
            name: self.left(self.tasks[name], tuple(done.get(name, ())))
            for i in sorted(places)
            for name in self.groups[i]
            if self.tasks[name].does is not None
        }
        cost = [totals.cost or 0.0, *(lost for lost, _ in left.values())]
        failed = [
            count * (self.tasks[name].failure_downtime or 0.0)
            for name, (_, count) in left.items()
        ]
        return _Priced(
            dict(places),
            meet,
            math.fsum(cost),
            totals.downtime or 0.0,
            math.fsum(failed),
            left,
        )

    def adds(self, i: int, name: str, held: FrozenSet[str]) -> _Priced:
        """What group ``i`` adds to a strategy with ``held`` held, in package
        ``name``: to its costs, and to its hours where they are summed. That
        is what it adds to the package's visits alone."""
        key = i, name, self.waited(name, held)
        if key not in self._adds:
            own = {name: self.dates(held)[name]}
            bare, done = self.part({}, own), self.part({i: name}, own)
            self._adds[key] = done._replace(
                cost=done.cost - bare.cost, stopped=done.stopped - bare.stopped
            )
        return self._adds[key]

    def left(self, choice: TaskChoice, dates: Tuple[date, ...]):
        """What the failures the task leaves over the period cost, done on
        ``dates``, and how many are expected."""
        name, day = choice.task.name, timedelta(days=1)
        if (name, dates) not in self._left:
            if self._lived is None:
                span = self.start, self.end + day
                self._lived = (
                    UsageForecast.calendar(*span)
                    if self.usage is None
                    else self.usage.plan.forecast(
                        *span,
                        readings=self.usage.readings or None,
                        read_at=self.usage.read_at,
                    )
                )
            # (On no date in the period: due on the first after it.)
            every = Recurrence.on(dates or (self.end + day,))
            total = task_value(
                Task(name, every=every, cost=choice.task.cost),
                choice.does,
                self._lived,
                period="year",
                unit=choice.unit,
                age=choice.age,
            ).total
            self._left[name, dates] = (
                total["cost_with"] - total["task_cost"],
                total["failures_with"],
            )
        return self._left[name, dates]

    # -- the search ----------------------------------------------------------

    def order(self, found: _Priced) -> Tuple[float, float, float, float]:
        """Strategies from the best: those not allowed last, by how far they
        are from it; then by what is to be the least; then by the other. (To
        ten figures, so that equal sums are equal.)"""
        hours = found.stopped + found.failed
        over = 0.0 if self.limit is None else max(hours - self.limit, 0.0)
        if over <= _ROUNDING * hours:
            over = 0.0
        first, then = found.cost, hours
        if self.least == "downtime":
            first, then = then, first
        return found.meet, over, float(f"{first:.10g}"), float(f"{then:.10g}")

    def value(self, found: _Priced) -> float:
        """What is to be the least."""
        if self.least == "cost":
            return found.cost
        return found.stopped + found.failed

    def result(self) -> BestPackages:
        count = math.prod(len(names) for names in self.options)
        if count <= self.tries:
            best, bound = self._every(), None
            how = f"Every strategy allowed was priced ({len(self._found):,})."
        else:
            best, bound = self._by_sets()
            how = (
                f"There are {count:,} ways to put the tasks in the packages, "
                f"more than tries={self.tries:,}. For each set of packages "
                "held, taken by the least it could come to, each task was put "
                "where the strategy was then the best, and then moved, or two "
                "changed places, while that improved it "
                f"({len(self._found):,} priced)."
            )
        self._check_allowed(best, count <= self.tries)
        value = self.value(best)
        proven = count <= self.tries or (
            bound is not None and value <= bound + _ROUNDING * abs(bound)
        )
        less = "costs less" if self.least == "cost" else "takes fewer hours"
        if proven:
            bound = value
            says = f"No strategy allowed {less}."
        elif bound is None:
            says = (
                "Another may be better: by how much at most is not worked out "
                "where a task covers another."
            )
        else:
            says = (
                f"Another may be better, but none allowed {less} than "
                f"{bound:,.6g}: this one is at most {value / bound - 1.0:.2%} "
                "above the best."
                if bound > 0.0
                else "Another may be better."
            )
        return self._told(best, proven, bound, [f"{how} {says}"])

    def _check_allowed(self, best: _Priced, every: bool) -> None:
        """Refuse a best strategy that is not allowed."""
        meet, over, *_ = self.order(best)
        none = "No strategy" if every else "No strategy found"
        more = "" if every else ", or more tries="
        if meet:
            stops = "1 stop" if meet == 1 else f"{meet} stops"
            raise ValueError(
                f"{none} keeps the tasks of apart= apart: in the best, two of "
                f"them are done together at {stops}. Offer packages whose "
                f"dates do not meet, or leave some out of apart={more}."
            )
        if over:
            raise ValueError(
                f"{none} keeps to downtime_limit={self.limit:g}: the best has "
                f"{best.stopped + best.failed:,.6g} hours out of use. Allow "
                f"more, or offer packages held less often{more}."
            )

    def _every(self) -> _Priced:
        """The best of every strategy there is."""
        best = None
        for names in product(*self.options):
            if len(self.offered.intersection(names)) > self.most:
                continue
            found = self.price(dict(enumerate(names)))
            if best is None or self.order(found) < self.order(best):
                best = found
        if best is None:
            raise self._too_few()
        return best

    def _too_few(self) -> ValueError:
        return ValueError(
            f"No {self.most} of the packages (most=) may have all the tasks: "
            "allow more, or offer packages that suit more of them."
        )

    def _by_sets(self) -> Tuple[_Priced, Optional[float]]:
        """The best strategy found by the packages held, and what none has
        less than."""
        names = sorted(self.offered)
        sizes = range(min(self.most, len(names)) + 1)
        if sum(math.comb(len(names), size) for size in sizes) > MOST_SETS:
            raise ValueError(
                f"{len(names)} packages are offered, and a problem with more "
                "strategies than tries= is searched by the sets of them that "
                f"may be held, at most {MOST_SETS}: offer fewer, hold fewer "
                "(most=), or raise tries."
            )
        sets = []
        for held in (
            self.fixed.union(some)
            for size in sizes
            for some in combinations(names, size)
        ):
            options = [[n for n in may if n in held] for may in self.options]
            if all(options):
                sets.append((self._least(held, options), held, options))
        if not sets:
            raise self._too_few()
        sets.sort(key=lambda s: (s[0], sorted(s[1])))
        best = None
        for least, held, options in sets:
            if best is not None and (
                len(self._found) >= self.tries
                or not self.covering
                and self.order(best) < (0, *least)
            ):
                break
            found = self._placed(held, options)
            if best is None or self.order(found) < self.order(best):
                best = found
        assert best is not None
        return best, None if self.covering else sets[0][0][1]

    def _least(self, held: FrozenSet[str], options) -> Tuple[float, float]:
        """What no strategy that holds ``held`` has less of: hours over the
        limit, and what is to be the least. (An estimate, where a task covers
        another.)"""
        dates = self.dates(held)
        bare = self.part({}, dates)
        adds = [
            [self.adds(i, name, held) for name in may]
            for i, may in enumerate(options)
        ]
        cost = bare.cost + math.fsum(
            min(a.cost for a in ways) for ways in adds
        )
        hours = bare.stopped
        if self.downtime == "sum":
            hours += math.fsum(
                min(a.stopped + a.failed for a in ways) for ways in adds
            )
        elif self.least == "downtime" or self.limit is not None:
            stopped: Dict[tuple, float] = {}

            def alone(i: int, name: str) -> float:
                """The hours with group ``i`` alone, in ``name``: those of
                any other group that takes as long, as often."""
                tasks = [self.tasks[n].task for n in self.groups[i]]
                alike = [(t.downtime, t.every_nth, t.first) for t in tasks]
                key = name, *alike
                if key not in stopped:
                    stopped[key] = self.part({i: name}, dates).stopped
                return stopped[key]

            hours = max(
                min(alone(i, name) for name in may)
                for i, may in enumerate(options)
            ) + math.fsum(min(a.failed for a in ways) for ways in adds)
        _, over, first, _ = self.order(
            bare._replace(cost=cost, stopped=hours, failed=0.0)
        )
        return over, first

    def _placed(self, held: FrozenSet[str], options) -> _Priced:
        """The best strategy found of those with the tasks in ``held``: the
        tasks put in one at a time, those that keep the asset out of use the
        longest first, and then moved."""

        def hours(i: int) -> float:
            tasks = [self.tasks[name].task for name in self.groups[i]]
            return max(t.downtime or 0.0 for t in tasks)

        dates = self.dates(held)
        places: Dict[int, str] = {}
        for i in sorted(range(len(options)), key=hours, reverse=True):
            ways = [self.part({**places, i: n}, dates) for n in options[i]]
            places = min(ways, key=self.order).places
        best = self.price(places)
        while len(self._found) < self.tries:
            better = (
                found
                for found in map(self.price, _near(best.places, options))
                if self.order(found) < self.order(best)
            )
            found = next(better, None)
            if found is None:
                break
            best = found
        return best

    # -- the answer ----------------------------------------------------------

    def _told(self, best, proven, bound, notes) -> BestPackages:
        held = self.offered.intersection(best.places.values())
        strategy = self.strategy(self.fixed | held, best.places)
        visits = strategy.visits(
            self.start, self.end, self.usage, downtime=self.downtime
        )
        cost, hours = visits.totals.cost, visits.totals.downtime
        if best.left:
            cost = best.cost
            notes.append(
                "The failures a task leaves are task_value's on the dates it "
                "is done, over the period from the age given, undiscounted "
                "as the visits are."
            )
            given = {n: self.tasks[n].failure_downtime for n in best.left}
            if any(given.values()):
                hours = best.stopped + best.failed
            missing = [n for n, each in given.items() if each is None]
            if missing and hours is not None:
                notes.append(
                    "The hours out of use at the failures of "
                    f"{_listed(missing)} are not given (failure_downtime=), "
                    "and are left out."
                )
        notes.append(
            "The dates are Strategy.visits' of the packages held: one with no "
            "task in it is not, and links to it fall away."
        )
        return BestPackages(
            packages={
                p.name: tuple(t.name for t in p.tasks)
                for p in strategy.packages
            },
            strategy=strategy,
            visits=visits,
            cost=cost,
            downtime=hours,
            failure_cost={n: lost for n, (lost, _) in best.left.items()},
            failures={n: count for n, (_, count) in best.left.items()},
            least=self.least,
            downtime_limit=self.limit,
            proven=proven,
            bound=bound,
            tried=len(self._found),
            notes=tuple(notes),
        )


def _near(places: Dict[int, str], options) -> Iterator[Dict[int, str]]:
    """The strategies one move from ``places``: a group in another package,
    or two in each other's."""
    for i, may in enumerate(options):
        for name in may:
            if name != places[i]:
                yield {**places, i: name}
    for i, j in combinations(range(len(options)), 2):
        a, b = places[i], places[j]
        if a != b and b in options[i] and a in options[j]:
            yield {**places, i: b, j: a}


def _joined(
    names: Sequence[str], together: Sequence[Tuple[str, ...]]
) -> List[Tuple[str, ...]]:
    """The tasks in the groups that go in one package: those of ``together``
    that share a task are one, and any other task is on its own."""
    group = {name: {name} for name in names}
    for tied in together:
        whole = set().union(*(group[name] for name in tied))
        for name in whole:
            group[name] = whole
    found: List[Tuple[str, ...]] = []
    for name in names:
        if not any(name in g for g in found):
            found.append(tuple(n for n in names if n in group[name]))
    return found


def _listed(names: Iterable[str]) -> str:
    return ", ".join(map(repr, names)) or "none"
