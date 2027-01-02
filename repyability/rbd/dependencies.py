"""Dependencies: components that need others to work, or that wear faster
without them.

A pump needs its power supply, and a sensor its network switch: a
[`FunctionalDependency`][repyability.FunctionalDependency] says so for a
block diagram, wherever the components are drawn in it, and says what the
loss of the trigger (the supply) does to its dependents (the pumps). A
pump whose partner is down carries the whole flow, and a drive runs hot
without its fan: a [`Cascade`][repyability.Cascade] says how much faster
the lives of its dependents then run. These are the rules, which the
structure, the exact methods and the simulations all take from here:

- A component is *out* while it is down itself (failed, under repair, or off
  line for planned work), or while something it needs is out: fewer of a
  functional dependency's triggers than it needs are not out. Through
  others too, and round a ring: a component is out only for something that
  is down.
- The system has a component only while it is not out. So a functional
  dependency is a matter of structure: what a component needs is in series
  with it, wherever it is drawn (``written``). A cascade puts nothing out.
- What becomes of a dependent while its trigger is out is the functional
  dependency's ``effect``. It ``"runs"``: its life and its repairs go on as
  if the trigger were there (the functional dependency gate of fault
  trees). It ``"stops"``: its life stands still at the age it has, while a
  repair under way goes on; one repaired meanwhile waits, as new. It
  ``"fails"``: the same, but one that was running fails at the instant its
  trigger goes out unplanned (``Ties.struck``), after it, and needs its own
  repair.
- While a cascade's trigger is out, its dependents' lives run ``factor``
  times as fast: an hour uses up ``factor`` hours of a life, whatever its
  distribution, and what is used stays used. (An exponential life's failure
  rate is ``factor`` times as high.) Several cascades multiply, and a life
  that stands still stands still. Repairs go on as ever.
- At one instant failures come first, then planned stops, then
  restorations, as everywhere: a dependent whose own failure is due at the
  instant its trigger is lost fails.

A component's own numbers (its availability, its failures, its downtime)
are of its own state: while it is out for its trigger alone it is not down,
and that time is the trigger's.
"""

import math
from typing import (
    Any,
    Collection,
    Dict,
    Hashable,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from repyability.rbd.ccf import Shocks
from repyability.rbd.helper_classes import PerfectReliability
from repyability.rbd.shocks import places, written_shocks
from repyability.utils.checks import is_whole, one_of, positive

#: What the loss of its trigger does to a dependent.
EFFECTS = ("stops", "fails", "runs")

Edges = List[Tuple[Hashable, Hashable]]


class _Dependency:
    """What a functional dependency and a cascade have in common: the
    ``triggers``, how many of them (``k``) must not be out for the
    ``dependents`` to go on as ever, and what they do without."""

    def __init__(
        self, trigger: Any, dependents: Collection[Hashable], k: Optional[int]
    ):
        several = isinstance(trigger, (list, set, frozenset))
        triggers = tuple(trigger) if several else (trigger,)
        if isinstance(dependents, (str, bytes)) or not isinstance(
            dependents, Collection
        ):
            raise ValueError(
                "dependents must be a collection of component names, not one "
                f"name: give [{dependents!r}]."
            )
        dependents = tuple(dependents)
        for what, names in (("trigger", triggers), ("dependents", dependents)):
            if not names:
                raise ValueError(
                    f"{what} names no component: name at least one."
                )
            if len(set(names)) != len(names):
                raise ValueError(
                    f"{what} names a component twice: {list(names)!r}."
                )
        own = [name for name in dependents if name in triggers]
        if own:
            raise ValueError(
                f"Component {own[0]!r} is among both the triggers and the "
                "dependents: a component does not depend on itself. Leave it "
                "out of one."
            )
        if k is None:
            k = len(triggers)
        if not is_whole(k) or not 1 <= k <= len(triggers):
            raise ValueError(
                "k, how many of the triggers the dependents need, must be a "
                f"whole number from 1 to {len(triggers)} (the triggers "
                f"given), got {k!r}."
            )
        #: The components needed, one or several.
        self.triggers = triggers
        self.dependents = dependents
        self.k = int(k)

    def names(self) -> Tuple[Hashable, ...]:
        """The components it names: the triggers, then the dependents."""
        return (*self.triggers, *self.dependents)

    @property
    def _speed(self) -> float:
        """How fast a dependent's life runs without the trigger."""
        raise NotImplementedError

    def _renamed(self, name) -> "_Dependency":
        """It for components each called ``name`` of what it is here."""
        raise NotImplementedError

    def _exchanged(self, other: dict) -> tuple:
        """What it says, with each of the names ``other`` has as another."""
        triggers, dependents = (
            frozenset(other.get(name, name) for name in names)
            for names in (self.triggers, self.dependents)
        )
        what = getattr(self, "effect", None), self._speed
        return type(self), what, triggers, dependents, self.k

    def _written(self, what: str) -> str:
        """It as given, with ``what`` its loss does."""
        one = len(self.triggers) == 1
        trigger = self.triggers[0] if one else list(self.triggers)
        return (
            f"{type(self).__name__}(trigger={trigger!r}, "
            f"dependents={list(self.dependents)!r}, {what}"
            + ("" if one else f", k={self.k}")
            + ")"
        )


class FunctionalDependency(_Dependency):
    """Components that need another one to work: a power supply's loads.

    Give a diagram its dependencies as ``dependencies=[...]``. While the
    trigger is out (down, or itself without something it needs), its
    dependents are of no use to the system, wherever they are drawn; they
    are back with it, unless they are down themselves. The trigger need not
    be drawn: a component that only feeds others is given a model, and named
    here.

    In a [`NonRepairableRBD`][repyability.NonRepairableRBD] that is all
    there is to say, whatever the ``effect``. In a
    [`RepairableRBD`][repyability.RepairableRBD] the ``effect`` says what
    becomes of a dependent meanwhile.

    Parameters
    ----------
    trigger : hashable, or list of hashable
        The component the dependents need, or a list of several (see
        ``k``).
    dependents : collection of hashable
        The components that need it.
    effect : str, optional
        What the loss of the trigger does to a dependent of a
        ``RepairableRBD``:

        - ``"stops"`` (the default): it stops with the trigger, does not
          age while it stands still, and is back with it at the age it had.
          A repair under way goes on, and a dependent repaired before its
          trigger waits for it, as new.
        - ``"fails"``: a dependent that is running when the trigger fails
          fails with it, and needs a repair of its own. (Planned work on
          the trigger stops it, and does not fail it.)
        - ``"runs"``: it goes on ageing, failing and being repaired as if
          the trigger were there: the functional dependency gate of fault
          trees.
    k : int, optional
        How many of the triggers the dependents need, of a list of them; by
        default every one. A pump that either of two boards can feed has
        ``trigger=["board A", "board B"], k=1``.

    Raises
    ------
    ValueError
        If a component is named twice, ``dependents`` names none or is one
        name, a component is its own trigger, ``effect`` is not one of the
        above, or ``k`` is not a whole number from 1 to the number of
        triggers.

    Notes
    -----
    A component's own values (its ``node_availability``, its failures, its
    downtime costs) are of its own state. While it is out only because its
    trigger is, it is not down: that time is the trigger's.

    Two components may need each other: when one is down both are out, and
    both are back once it is repaired.

    Examples
    --------
    Two pumps, either of which is enough, each on a board of its own. The
    boards are not drawn:

    >>> import surpyval as surv
    >>> from repyability import FunctionalDependency, NonRepairableRBD
    >>> pump = surv.FixedEventProbability.from_params(0.1)
    >>> board = surv.FixedEventProbability.from_params(0.05)
    >>> edges = [("in", "p1"), ("in", "p2"), ("p1", "out"), ("p2", "out")]
    >>> models = {"p1": pump, "p2": pump, "b1": board, "b2": board}
    >>> rbd = NonRepairableRBD(
    ...     edges,
    ...     models,
    ...     dependencies=[
    ...         FunctionalDependency("b1", ["p1"]),
    ...         FunctionalDependency("b2", ["p2"]),
    ...     ],
    ... )
    >>> round(rbd.ff(), 6)  # (1 - 0.95 * 0.9) ** 2
    0.021025
    """

    def __init__(
        self,
        trigger: Any,
        dependents: Collection[Hashable],
        effect: str = "stops",
        k: Optional[int] = None,
    ):
        super().__init__(trigger, dependents, k)
        one_of("effect", effect, EFFECTS)
        self.effect = effect

    @property
    def _speed(self) -> float:
        return 1.0 if self.effect == "runs" else 0.0

    def _renamed(self, name) -> "FunctionalDependency":
        return FunctionalDependency(
            [name(trigger) for trigger in self.triggers],
            [name(dependent) for dependent in self.dependents],
            self.effect,
            self.k,
        )

    def __repr__(self) -> str:
        return self._written(f"effect={self.effect!r}")


class Cascade(_Dependency):
    """Components that wear faster while another one is down: a pump that is
    left to carry the whole flow, a drive without its fan.

    Given to a [`RepairableRBD`][repyability.RepairableRBD] beside its
    functional dependencies, as ``dependencies=[...]``. While the trigger is
    out (down for any reason, or itself without something it needs), the
    lives of its dependents run ``factor`` times as fast. They still work:
    where they do not, that is a
    [`FunctionalDependency`][repyability.FunctionalDependency]. The trigger
    need not be drawn: a component whose loss does nothing else is given a
    model, and named here.

    Parameters
    ----------
    trigger : hashable, or list of hashable
        The component whose loss the dependents feel, or a list of several
        (see ``k``).
    dependents : collection of hashable
        The components whose lives it changes. Each is a life and a repair
        of its own, and no more.
    factor : float
        How many times as fast their lives run while the trigger is out:
        an hour then uses up ``factor`` hours of a life. More than 1 for
        those that carry its load, and less than 1 for those that its loss
        relieves.
    k : int, optional
        How many of the triggers keep the dependents at their own speed, of
        a list of them; by default every one. Drives that run hot only once
        both of their fans are down have ``trigger=["fan 1", "fan 2"],
        k=1``.

    Raises
    ------
    ValueError
        If a component is named twice, ``dependents`` names none or is one
        name, a component is its own trigger, ``factor`` is not a finite
        number above 0, or ``k`` is not a whole number from 1 to the number
        of triggers.

    Notes
    -----
    The factor is on the *speed* of a life, which makes sense for any
    distribution: what is used of a life stays used when the trigger is
    back. An exponential life's failure rate is ``factor`` times as high
    meanwhile. (A Weibull life of shape ``b`` that runs so from new has
    ``factor ** b`` times its hazard at each age.) Factors of several
    cascades on one component multiply.

    Examples
    --------
    Two pumps, either of which is enough, each failing every 1,000 hours and
    repaired in 50. One left alone fails three times as fast:

    >>> import surpyval as surv
    >>> from repyability import Cascade, RepairableRBD
    >>> pump = {
    ...     "reliability": surv.Exponential.from_params([1 / 1000]),
    ...     "repairability": surv.Exponential.from_params([1 / 50]),
    ... }
    >>> edges = [("in", "a"), ("in", "b"), ("a", "out"), ("b", "out")]
    >>> apart = RepairableRBD(edges, {"a": pump, "b": pump})
    >>> pair = RepairableRBD(
    ...     edges,
    ...     {"a": pump, "b": pump},
    ...     dependencies=[Cascade("a", ["b"], 3), Cascade("b", ["a"], 3)],
    ... )
    >>> round(8760 * apart.mean_unavailability(), 1)  # hours a year
    19.9
    >>> round(8760 * pair.mean_unavailability(), 1)
    59.3
    """

    def __init__(
        self,
        trigger: Any,
        dependents: Collection[Hashable],
        factor: float,
        k: Optional[int] = None,
    ):
        super().__init__(trigger, dependents, k)
        self.factor = positive(factor, "factor")

    @property
    def _speed(self) -> float:
        return self.factor

    def _with_factor(self, factor: float) -> "Cascade":
        """It with another factor."""
        return Cascade(list(self.triggers), self.dependents, factor, self.k)

    def _renamed(self, name) -> "Cascade":
        return Cascade(
            [name(trigger) for trigger in self.triggers],
            [name(dependent) for dependent in self.dependents],
            self.factor,
            self.k,
        )

    def __repr__(self) -> str:
        return self._written(f"factor={self.factor!r}")


#: Either, as a diagram takes them.
Dependency = Union[FunctionalDependency, Cascade]


def as_dependencies(dependencies) -> List[Dependency]:
    """A diagram's ``dependencies`` as a list: none for None, and one for
    a single one."""
    if dependencies is None:
        return []
    if isinstance(dependencies, _Dependency):
        return [dependencies]  # type: ignore[list-item]
    if isinstance(dependencies, (str, bytes)) or not isinstance(
        dependencies, Collection
    ):
        raise ValueError(
            "dependencies must be a FunctionalDependency, a Cascade or a "
            f"list of them, got {dependencies!r}."
        )
    out = list(dependencies)
    for dependency in out:
        if not isinstance(dependency, _Dependency):
            raise ValueError(
                "dependencies must hold FunctionalDependency and Cascade "
                f"objects, got {dependency!r}."
            )
    return out


def functional(
    dependencies: Iterable[Dependency],
) -> List[FunctionalDependency]:
    """Those of the ``dependencies`` that say what needs what."""
    return [d for d in dependencies if isinstance(d, FunctionalDependency)]


def by_dependent(
    dependencies: Iterable[Dependency],
) -> Dict[Hashable, List[Dependency]]:
    """Each dependent's dependencies."""
    needs: Dict[Hashable, List[Dependency]] = {}
    for dependency in dependencies:
        for dependent in dependency.dependents:
            needs.setdefault(dependent, []).append(dependency)
    return needs


def needed_by(
    node: Hashable, needs: Dict[Hashable, List[Dependency]]
) -> List[Hashable]:
    """Every component that ``node`` depends on, through others too
    (itself, in a ring of components that need each other), given each
    one's ``needs``."""
    found: Dict[Hashable, None] = {}
    ahead = [node]
    while ahead:
        for dependency in needs.get(ahead.pop(), ()):
            new = [t for t in dependency.triggers if t not in found]
            found.update(dict.fromkeys(new))
            ahead.extend(new)
    return list(found)


class Written(NamedTuple):
    """A diagram with its dependencies written into its structure (see
    ``written``): its ``edges``; the component each node added stands for
    (``repeats``); and the ``votes`` added, junctions each with how many of
    its inputs must work."""

    edges: Edges
    repeats: Dict[Hashable, Hashable]
    votes: Dict[Hashable, int]


def written(
    edges: Iterable[Tuple[Hashable, Hashable]],
    drawn: Dict[Hashable, List[Hashable]],
    needs: Dict[Hashable, List[Dependency]],
    beside: Iterable[Hashable] = (),
) -> Written:
    """The diagram with what each component ``needs`` (see
    ``by_dependent``) in series with it, wherever it is drawn (``drawn``:
    each component's places in the ``edges``, none for one not drawn).

    Each trigger is put after the component that needs it, and what the
    trigger needs after it: a node that repeats the trigger or, the first
    time a trigger that is not drawn is needed, the trigger itself. What is
    in series there already is not put in again, so a ring of components
    that need each other comes to an end. Several triggers of which fewer
    are needed are in parallel, joined by a vote. One not drawn that is
    never missed, as what needs it has enough without it, is put beside a
    line that passes it by, and so are those ``beside`` that are not drawn
    yet, which nothing needs."""
    out = Written(list(edges), {}, {})
    taken = {node for edge in out.edges for node in edge}
    undrawn = {name for name, spots in drawn.items() if not spots}

    def named(*parts) -> tuple:
        while parts in taken:
            parts = (*parts, "again")
        taken.add(parts)
        return parts

    def put(spot: Hashable, last: Hashable, trigger: Hashable, here: set):
        """``trigger`` after ``last``, with what it needs after it: the
        last node put in."""
        if trigger in undrawn:
            undrawn.discard(trigger)
            taken.add(trigger)
            node = trigger
        else:
            node = named(spot, "needs", trigger)
            out.repeats[node] = trigger
        out.edges.append((last, node))
        here.add(trigger)
        return supplied(spot, node, trigger, here)

    def supplied(spot: Hashable, last: Hashable, node: Hashable, here: set):
        """What ``node`` needs after ``last``, where the components
        ``here`` are in series already (added to): the last node put in."""
        for dependency in needs.get(node, ()):
            wanted = [t for t in dependency.triggers if t not in here]
            short = dependency.k - len(dependency.triggers) + len(wanted)
            if short <= 0:
                continue
            if short == len(wanted):
                for trigger in wanted:
                    if trigger not in here:
                        last = put(spot, last, trigger, here)
                continue
            vote = named(spot, "needs", short, "of", tuple(wanted))
            out.votes[vote] = short
            for trigger in wanted:
                end = put(spot, last, trigger, set(here))
                out.edges.append((end, vote))
            last = vote
        return last

    def cut_after(spot: Hashable) -> list:
        """Cut the edges from ``spot``: the nodes that it fed."""
        fed = [to for a, to in out.edges if a == spot]
        out.edges[:] = [edge for edge in out.edges if edge[0] != spot]
        return fed

    for node in needs:
        for spot in drawn.get(node, ()):
            fed = cut_after(spot)
            last = supplied(spot, spot, node, {node})
            out.edges.extend((last, to) for to in fed)
    unmissed = [
        (spot, name, {node})
        for node in needs
        for spot in drawn.get(node, ())[:1]
        for name in needed_by(node, needs)
    ]
    unmissed += [
        (spot, name, set()) for spot, _ in out.edges[:1] for name in beside
    ]
    for spot, name, here in unmissed:
        if name not in undrawn:
            continue
        fed = cut_after(spot)
        join = named(spot, "needs", 0, "of", (name,))
        out.votes[join] = 1
        out.edges.append((put(spot, spot, name, here), join))
        out.edges.append((spot, join))
        out.edges.extend((join, to) for to in fed)
    return out


class Need(NamedTuple):
    """What a component depends on: ``k`` of the components at the places
    ``triggers``. Without them it is out, if it ``needs`` them; it fails as
    they are lost, if it ``fails`` with them; and its life runs at the
    ``speed`` (0: it stands still)."""

    triggers: Tuple[int, ...]
    k: int
    needs: bool
    fails: bool
    speed: float

    def lost(self, out: Sequence[bool]) -> bool:
        """Whether too few of the triggers are not out."""
        return sum(not out[t] for t in self.triggers) < self.k


class Ties:
    """The module's rules for ``nodes``, in the diagram's order, each known
    by its place among them: given which of them are down, which are out,
    how fast each one's life runs, and which fail with one that fails.
    (Whatever else the dependencies name, a junction or a component held
    working, is never down, but for those ``broken``, held down.)"""

    def __init__(
        self,
        nodes: Sequence[Hashable],
        dependencies: Sequence[Dependency],
        broken: Collection[Hashable] = (),
    ):
        self.nodes = tuple(nodes)
        named = [name for d in dependencies for name in d.names()]
        place = {n: i for i, n in enumerate(dict.fromkeys([*nodes, *named]))}
        #: Those of the nodes that the dependencies name.
        self.named = frozenset(named) & frozenset(nodes)
        #: Whether each one that is not among the nodes is down.
        self._others = [name in broken for name in list(place)[len(nodes) :]]
        self.needs: Dict[int, List[Need]] = {}
        for dependency in dependencies:
            effect = None  # (a cascade's dependents need nothing)
            if isinstance(dependency, FunctionalDependency):
                effect = dependency.effect
            need = Need(
                tuple(place[trigger] for trigger in dependency.triggers),
                dependency.k,
                effect is not None,
                effect == "fails",
                dependency._speed,
            )
            for dependent in dependency.dependents:
                self.needs.setdefault(place[dependent], []).append(need)
        #: The places of the components whose own lives depend on others.
        self.tied = tuple(
            i
            for i, on in sorted(self.needs.items())
            if i < len(self.nodes) and any(need.speed != 1.0 for need in on)
        )

    def key(self) -> tuple:
        """What tells these from others for the same nodes."""
        needs = tuple((i, *on) for i, on in self.needs.items())
        return needs, tuple(self._others)

    def out(self, down: Sequence[bool]) -> List[bool]:
        """Which are out, given which are ``down``: these, and then those
        without something they need, until there are no more."""
        out = [bool(value) for value in down] + self._others
        found = True
        while found:
            found = False
            for i, on in self.needs.items():
                if not out[i] and any(n.needs and n.lost(out) for n in on):
                    out[i] = found = True
        return out

    def speeds(self, out: Sequence[bool]) -> List[float]:
        """How fast each one's life runs while it is up, given which are
        ``out``: 1 by itself, and 0 while it stands still for want of a
        trigger."""
        speeds = [1.0] * len(self.nodes)
        for i in self.tied:
            for need in self.needs[i]:
                if need.speed != 1.0 and need.lost(out):
                    speeds[i] *= need.speed
        return speeds

    def failing(self, before: Sequence[bool], out: Sequence[bool]) -> set:
        """Those that fail, if they were running, when a component goes
        down unplanned, which takes those ``out`` from ``before``."""
        return {
            i
            for i in self.tied
            if any(
                n.fails and n.lost(out) and not n.lost(before)
                for n in self.needs[i]
            )
        }

    def struck(self, first: Iterable[int], down: Sequence[bool]) -> List[int]:
        """Those that fail at the instant the ones at ``first`` do, the
        others being up or ``down``: these, and each that was running and
        fails with a trigger that this takes out. In the order they fail
        in, one after another, as the simulation's queue takes them: of
        those due, the first in the diagram's order."""
        after = [bool(value) for value in down]
        now = self.out(after)
        speeds = self.speeds(now)
        running = {j for j in self.tied if speeds[j] and not after[j]}
        order: List[int] = []
        due = set(first)
        while due:
            i = min(due)
            order.append(i)
            after[i] = True
            before, now = now, self.out(after)
            due |= self.failing(before, now) & running
            due.difference_update(order)
        return order


def within(
    node: Hashable, dependencies: Iterable[Dependency]
) -> List[Dependency]:
    """The ``dependencies`` of a sub-system drawn in the place of ``node``,
    each of its components named ``(node, component)``."""
    return [d._renamed(lambda name: (node, name)) for d in dependencies]


def untied(dependencies: Iterable[Dependency]) -> List[Dependency]:
    """The ``dependencies`` with every dependent's life running as ever
    without its triggers, which ties no component to another."""
    return [
        (
            FunctionalDependency(list(d.triggers), d.dependents, "runs", d.k)
            if isinstance(d, FunctionalDependency)
            else d._with_factor(1.0)
        )
        for d in dependencies
    ]


def tied(dependencies: Iterable[Dependency]) -> set:
    """The components whose own lives depend on others: those that stop,
    fail or run at another speed without a trigger."""
    return {
        dependent
        for dependency in dependencies
        if dependency._speed != 1.0
        for dependent in dependency.dependents
    }


def speed_range(
    node: Hashable, dependencies: Iterable[Dependency]
) -> Tuple[float, float]:
    """The slowest and the fastest that the life of ``node`` may run, while
    it runs."""
    given = [d._speed for d in dependencies if node in d.dependents]
    return (
        math.prod(min(speed, 1.0) for speed in given if speed > 0.0),
        math.prod(max(speed, 1.0) for speed in given),
    )


def clusters(
    nodes: Sequence[Hashable], dependencies: Sequence[Dependency]
) -> List[Tuple[Hashable, ...]]:
    """The sets of ``nodes`` whose lives are tied together, each in the
    diagram's order: a component that is ``tied`` with everything it
    depends on, through others too, and with any set they are in."""
    sets: List[set] = []
    needs = by_dependent(dependencies)
    for node in tied(dependencies) & set(nodes):
        joined = {node, *needed_by(node, needs)} & set(nodes)
        for other in [s for s in sets if s & joined]:
            sets.remove(other)
            joined |= other
        sets.append(joined)
    order = {node: i for i, node in enumerate(nodes)}
    members = [tuple(sorted(s, key=order.__getitem__)) for s in sets]
    return sorted(members, key=lambda s: order[s[0]])


def written_edges(edges: Edges, dependencies: Sequence[Dependency]) -> Written:
    """A ``RepairableRBD``'s ``edges``, each of whose components is drawn
    once, with its dependencies written in (see ``written``): what a
    cascade alone names is of no use to the system, but is in it."""
    in_edges = {node for edge in edges for node in edge}
    named = [name for d in dependencies for name in d.names()]
    return written(
        edges,
        {name: [name] if name in in_edges else [] for name in named},
        by_dependent(functional(dependencies)),
        [n for d in dependencies if isinstance(d, Cascade) for n in d.names()],
    )


def written_out(
    args: Dict[str, Any], unneeded: Collection[Hashable] = ()
) -> Dict[str, Any]:
    """A ``NonRepairableRBD``'s arguments with its dependencies, and the
    shocks that strike its components, written into its structure as nodes:
    the diagram as if it were drawn so. What the components ``unneeded``
    need, and the shocks that strike them alone, are left out (for a phase
    of a mission that takes them as working)."""
    nodes = dict(args["reliabilities"])
    dependencies = args["dependencies"] or []
    for dependency in dependencies:
        if isinstance(dependency, Cascade):
            raise ValueError(
                f"{dependency!r}: a NonRepairableRBD takes no Cascade, as "
                "its components' lives are independent. Draw the system as "
                "a RepairableRBD, whose first_failure_sf() is its "
                "reliability (with repairs that take far longer than its "
                "mission, where nothing is repaired); units that share one "
                "load may be one LoadSharingModel node here."
            )
    check_names(dependencies, nodes, "reliabilities")
    for dependency in dependencies:
        for name in dependency.names():
            if not hasattr(nodes[name], "sf"):
                raise ValueError(
                    f"{dependency!r}: node {name!r} repeats {nodes[name]!r}. "
                    "Name the component it repeats: what it needs, it needs "
                    "wherever it is drawn."
                )
    in_edges = {node for edge in args["edges"] for node in edge}
    out = written(
        args["edges"],
        {
            name: [place for place in places(name, nodes) if place in in_edges]
            for dependency in dependencies
            for name in dependency.names()
        },
        {
            dependent: needs
            for dependent, needs in by_dependent(dependencies).items()
            if dependent not in unneeded
        },
    )
    nodes.update(out.repeats)
    nodes.update(dict.fromkeys(out.votes, PerfectReliability))
    groups = args["ccf_groups"]
    shocks = [group for group in groups if isinstance(group.model, Shocks)]
    edges, nodes = written_shocks(out.edges, nodes, shocks, unneeded)
    return {
        **args,
        "edges": edges,
        "reliabilities": nodes,
        "k": {**(args["k"] or {}), **out.votes} or None,
        "ccf_groups": [group for group in groups if group not in shocks],
        "dependencies": None,
    }


def check_names(
    dependencies: Sequence[Dependency],
    components: Dict[Any, Any],
    given_in: str,
) -> None:
    """Refuse a dependency that names what is not one of a diagram's
    ``components``, given in its argument ``given_in``."""
    for dependency in dependencies:
        for name in dependency.names():
            if name not in components:
                raise ValueError(
                    f"{dependency!r}: {name!r} is not a component of the "
                    f"diagram. Give its model in {given_in} (one that others "
                    "only depend on need not be in an edge)."
                )


def more_than_a_unit(
    rbd, node: Hashable, causes: bool = True
) -> Optional[str]:
    """What a component of a built ``RepairableRBD`` is, in words, if it is
    more than a life and a repair of its own (and, with ``causes``, if it is
    in a common-cause group); None if it is not."""
    from repyability.rbd._covariate_schedule import scheduled
    from repyability.rbd.repairable_rbd import RepairableRBD

    component = rbd.components[node]
    if isinstance(component, RepairableRBD):
        return "is a nested RBD"
    if node in rbd._standby:
        return f"is {rbd._standby[node].what}"
    for kinds, what in (
        (rbd._upgrades, "is upgraded"),
        (rbd._preventive, "has scheduled maintenance"),
        (rbd._inspection, "has hidden failures and tests"),
        (rbd._imperfect, "is repaired imperfectly"),
        (rbd._member_group, "is in a maintenance group"),
    ):
        if node in kinds:
            return what
    if scheduled(component) is not None:
        return "has a life that changes with the time on the clock"
    if causes and any(node in group.members for group in rbd.ccf_groups):
        return "is in a common-cause group"
    return None


def check_tied(rbd) -> None:
    """Refuse a component of a built ``RepairableRBD`` whose life depends
    on others and that is more than a plain unit: what a life of its own
    does then is what the rules say, and all they say."""
    for dependency in rbd.dependencies:
        for node in dependency.dependents:
            if dependency._speed == 1.0 or node not in rbd.components:
                continue
            what = more_than_a_unit(rbd, node)
            if what is None:
                continue
            raise ValueError(
                f"{dependency!r}: component {node!r} {what}, and only a "
                "component with a life and a repair of its own, and no "
                "more, is taken as "
                + (
                    "stopping or failing for want of another. Give the "
                    "dependency effect='runs' (its life then goes on without "
                    "what it needs)."
                    if isinstance(dependency, FunctionalDependency)
                    else "wearing faster or slower while another is down. "
                    "Leave it out of the cascade's dependents."
                )
            )


def check_repaired(
    dependencies: Sequence[FunctionalDependency],
    repaired: Collection[Hashable],
    what: str,
) -> None:
    """Refuse a dependency whose dependents stop or fail for want of what
    is among the ``repaired`` of ``what`` (a mission, whose blocks age on
    whatever they have lost): that is as they do where what is lost never
    comes back, and only there."""
    needs = by_dependent(dependencies)
    for dependency in dependencies:
        if dependency.effect == "runs":
            continue
        for trigger in dependency.triggers:
            for name in (trigger, *needed_by(trigger, needs)):
                if name in repaired:
                    raise ValueError(
                        f"{dependency!r}: in {what} {name!r} may come back "
                        "from a failure, and its blocks age on whatever they "
                        "have lost meanwhile. Give the dependency "
                        "effect='runs' if its dependents do."
                    )


def check_capacities(
    dependencies: Sequence[Dependency],
    given: Collection[Hashable],
    own: Collection[Hashable],
) -> None:
    """Refuse a trigger with a capacity, ``given`` in the diagram's
    ``capacity`` or its model's ``own``: written after what it supplies, it
    would limit what passes there."""
    for dependency in functional(dependencies):
        for trigger in dependency.triggers:
            if trigger not in given and trigger not in own:
                continue
            raise ValueError(
                f"{dependency!r}: {trigger!r} has a capacity"
                + (" from its model" if trigger in own else "")
                + ", which would limit what passes the components that need "
                "it. "
                + (
                    "Give it a model with no capacities."
                    if trigger in own
                    else "Where it is drawn, give the capacity to a junction "
                    "(PerfectReliability) after it instead."
                )
            )
