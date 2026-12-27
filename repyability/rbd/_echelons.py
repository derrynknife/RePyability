"""Repairable spares over two echelons: bases, and a depot behind them.

A fleet's systems run from bases. A failed part is swapped for one from
its base's shelf (a system with none to fit waits: a backorder) and is
repaired, at the base with probability ``r`` and at the depot otherwise;
a part sent to the depot is ordered from it at once, and arrives an
order-and-ship time after the depot has one to send. Every shelf is
replenished one for one, so a site's stock is its shelf, its parts in
repair and those on order, less what it owes.

The model is Sherbrooke's (*Optimal Inventory Modeling of Systems*, 2nd
ed., 2004, ch. 2 and 3). With Poisson demand a shop's parts in repair are
Poisson with mean the demand times the mean repair time, whatever the
repair times' distribution (Palm's theorem):

- the depot's pipeline has mean ``m0 T0``, ``m0`` the demand the bases
  send it; with ``s0`` held its backorders have mean ``EBO0`` and
  variance ``VBO0``, and an order waits ``EBO0 / m0`` on average;
- a base's pipeline (in its repair, or on order) has mean ``m [r T + (1
  - r)(O + EBO0 / m0)]``. METRIC takes it as Poisson. VARI-METRIC gives
  it its variance, ``m [r T + (1 - r) O] + f (1 - f) EBO0 + f^2 VBO0``
  with ``f`` the base's share of the depot's demand, and a negative
  binomial of that mean and variance (``_base_pipeline``, one statement
  for both);
- a base's backorders with ``s`` held are ``B = (X - s)+``, of mean
  ``EBO``, and each of the part's ``P = N Z`` places there is empty with
  chance ``EBO / P``;
- a base's availability is the diagram's chance of working (``_up``;
  with parts taken from systems already down, ``_Fleet.gathered``).
  A place the system needs is taken on its own, as the textbook takes
  it: where every part is needed, the product over parts of ``(1 - EBO
  / P)^Z``. A part's places that stand in for each other are taken
  together (``_together``): the base's ``min(B, P)`` holes are in places
  drawn evenly from the ``P``, so a set of ``j`` places is empty with
  chance ``E[B (B - 1) ... (B - j + 1)] / (P (P - 1) ... (P - j + 1))``,
  not ``(EBO / P)^j`` (``_holes``, a pair's both with ``E[B (B - 1)] /
  (P (P - 1))``): backorders vary more than their mean says, and two
  holes at once are likelier for it.

A base's demand, repair fraction, repair time and ship time may each be its
own (``_Part`` keeps them per base).

A part with emergency orders has no backorders of this kind: a base with
none on its shelf is sent one, and how long its systems wait depends on
the other bases' stock (``_supply.met``, ``_Joint``).

A part repaired by changing a module in it (two indentures) has the same
pipelines, longer by the units whose repairs wait for a module
(``_delayed``, the one statement of a pipeline's mean and variance). A
module is a part of its own: a base's demand for it is the share of the
unit's repairs there that need it, and the depot's what the bases send it
and what its own shop needs. Of what a source owes, a pipeline has each
with the chance ``f`` that it is its own, so it adds ``f E`` to the mean
and ``f (1 - f) E + f^2 V`` to the variance: the depot's backorders of the
unit to a base's pipeline (above), those of a module to the depot's shop,
and a base's of a module, all of them (``f = 1``), to its pipeline of the
unit (Sherbrooke, ch. 5; Muckstadt's MOD-METRIC of 1973 with METRIC's
variance).

The front (``spares_front``) is the textbook's marginal analysis: for
each part, the least loss of each count held in all (``_counts``), the
lower convex hull of those (``_Curve``), and the parts' hull steps taken
in the order of loss removed per unit of spend. The loss is the bases'
expected backorders (``objective="backorders"``, a part's own whatever
the others hold) or the fleet availability the part's holes cost
(``"availability"``, ``_Fleet.losses``, which changes with the other
parts' stocks, so each part's hull is drawn again from the count it has
reached after every step). Where a base waits for two parts in every place
it has, neither's spares alone raise its availability, and the front takes a
step of several parts at once (``_several``).
"""

import copy
import functools
import itertools
import math
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from repyability.rbd import _crews, _spares, _supply
from repyability.rbd.results import SparesAllocation
from repyability.utils.checks import is_number, one_of, whole_number
from repyability.utils.wrappers import outside_level

#: The methods: the pipeline's distribution at a base.
METHODS = ("vari-metric", "metric")
#: A pipeline's distribution is kept to a tail of ``_TAIL``.
_TAIL = 1e-18
#: What systems that wait for a part go on asking for: every part, every
#: one but those they wait for, or (a system being down) none.
WAITING_DEMANDS = ("full", "part", "system")
#: What the front removes per unit of spend.
OBJECTIVES = ("auto", "backorders", "availability", "log-availability")
#: A sum's rounding: a loss of availability within it is none, and one
#: loss within it of another is no less.
_NOISE = 8.0 * float(np.finfo(float).eps)
#: What a base that is never up counts for among the logarithms of the
#: bases' availabilities: more than any that is up (the log of ``_NOISE`` is
#: -34).
_DOWN = 1e9
#: The most of a part's places in a system taken together: the chance of
#: working given each number of holes among them comes from as many values
#: of the diagram, through a matrix whose condition number grows about
#: 2.6-fold a place (3.6e6 at 16), so an availability is within 1e-9.
MOST_TOGETHER = 16
#: The spec's keys that may differ by base.
_BY_BASE = (
    "demand_rate",
    "demand_factor",
    "base_repair_fraction",
    "base_repair_time",
    "ship_time",
)
#: What a part's spec may hold.
_KEYS = (
    "price",
    "demand_rate",
    "demand_factor",
    "quantity",
    "nodes",
    "base_repair_fraction",
    "base_repair_time",
    "depot_repair_time",
    "ship_time",
    "emergency_time",
    "emergency_cost",
    "depot_emergency_time",
    "depot_emergency_cost",
    "transfer_time",
    "transfer_cost",
    "modules",
)
#: What a module's may.
_MODULE_KEYS = (
    "price",
    "share",
    "base_repair_fraction",
    "base_repair_time",
    "depot_repair_time",
    "ship_time",
)
#: What the crews' refusal says (as ``_spares._STOCK_CREWS``).
_CREWS = (
    "the spares' demand assumes",
    "the stock over echelons has no simulation to fall back on; the "
    "diagram without the limit (repair_crews=None) gives it when a crew "
    "is always free, or give each part's demand_rate.",
)


class _Waiting(NamedTuple):
    """The units of a part whose repairs wait for a module: their mean
    and variance in the depot's shop, and at each base."""

    shop: Tuple[float, float]
    bases: Tuple[Tuple[float, float], ...]


class _Part(NamedTuple):
    """A part: its price, how many a system has, each base's demand per
    unit time, the chance a failure is repaired at each base, the mean
    times of each base's repair, of a depot repair and of each base's
    order from the depot, the diagram's components it is (none: a part
    every system needs), and the time and the cost of an emergency order
    from outside, of one from the depot and of a spare that one base sends
    another of its pool (None: none is).

    ``pools`` are the bases (their places) that send each other the part,
    together, and each other base on its own; empty where none does.

    ``modules`` are the parts inside it, one of which a repair of it may
    need. A module's demand is the units' repairs that need it, those in
    the depot's own shop ``shop_demand``; ``waiting`` is what the units'
    repairs wait for with the modules at some stock."""

    name: Hashable
    price: float
    quantity: int
    demand: np.ndarray
    fraction: np.ndarray
    base_time: np.ndarray
    depot_time: float
    ship_time: np.ndarray
    nodes: Tuple[Hashable, ...] = ()
    emergency: Optional[Tuple[float, float]] = None
    depot_emergency: Optional[Tuple[float, float]] = None
    transfer: Optional[Tuple[float, float]] = None
    pools: Tuple[List[int], ...] = ()
    modules: Tuple[Any, ...] = ()
    shop_demand: float = 0.0
    waiting: Optional[_Waiting] = None

    @property
    def groups(self) -> Sequence[List[int]]:
        """The pools, or each base on its own."""
        return self.pools or [[base] for base in range(len(self.demand))]


# -- the model ---------------------------------------------------------------


def _pipeline(mean: float, variance: float) -> np.ndarray:
    """The chance that more than ``0, 1, 2, ...`` parts are in a pipeline
    of that mean and variance, to a tail of ``_TAIL``: a negative
    binomial's, or a Poisson's when the variance is the mean."""
    from scipy import stats

    if mean <= 0.0:
        return np.zeros(1)
    law: Any = stats.poisson
    shape: Tuple[float, ...] = (mean,)
    if variance > mean * (1.0 + 1e-12):
        p = mean / variance
        law, shape = stats.nbinom, (mean * p / (1.0 - p), p)
    size = 64
    while True:
        more = law.sf(np.arange(size), *shape)
        if more[-1] < _TAIL:
            return more[: int(np.argmax(more < _TAIL)) + 1]
        size *= 2


def _backorders(more: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The mean and variance of the backorders ``(X - s)+`` at each stock
    ``s = 0, 1, ...``, from ``more[k] = P(X > k)``: the mean is the sum of
    ``more`` from ``s`` on, and the second moment that of ``(2 (k - s) +
    1) more[k]``."""
    mean = np.cumsum(more[::-1])[::-1]
    beyond = np.concatenate((np.cumsum(mean[:0:-1])[::-1], [0.0]))
    return mean, np.maximum(2.0 * beyond + mean - mean**2, 0.0)


def _at(values: np.ndarray, stock: int) -> float:
    """A stock's value: 0 past the pipeline's tail."""
    return float(values[stock]) if stock < len(values) else 0.0


class _Depot(NamedTuple):
    """A part's depot: its demand, and its backorders' mean and variance
    at each stock."""

    demand: float
    mean: np.ndarray
    variance: np.ndarray


def _owed(depot: _Depot, stock: int) -> Tuple[float, float]:
    """The mean and variance of what a depot owes with a stock held."""
    return _at(depot.mean, stock), _at(depot.variance, stock)


def _sent(part: _Part) -> float:
    """The rate at which the bases send a part to the depot."""
    if np.all(part.fraction == part.fraction[0]):
        # One fraction for every base: the fleet's demand times it.
        return float(part.demand.sum()) * (1.0 - float(part.fraction[0]))
    return float((part.demand * (1.0 - part.fraction)).sum())


def _delayed(
    own: float, sources: Sequence[Tuple[float, float, float]], method: str
) -> Tuple[float, float]:
    """The mean and variance of a pipeline: its ``own`` work, Poisson of
    that mean, and what it waits for from each source, ``(share, mean,
    variance)``: of the parts the source owes, of that mean and variance,
    each is this pipeline's with chance ``share``. METRIC's variance is
    the mean (a Poisson pipeline)."""
    mean = variance = own
    for share, owed, spread in sources:
        mean += share * owed
        variance += share * (1.0 - share) * owed
        variance += share**2 * spread
    return (mean, mean) if method == "metric" else (mean, variance)


def _depot(part: _Part, method: str = "vari-metric") -> _Depot:
    demand = _sent(part) + part.shop_demand
    waiting = [] if part.waiting is None else [(1.0, *part.waiting.shop)]
    pipeline = _delayed(demand * part.depot_time, waiting, method)
    return _Depot(demand, *_backorders(_pipeline(*pipeline)))


def _own_and_share(
    part: _Part, depot: _Depot, base: Union[int, List[int]]
) -> Tuple[float, float]:
    """The mean of a base's pipeline of a part with nothing owed it (its
    own repairs, and its orders on their way), and its share of what the
    depot owes. With the ``base`` a list, those of a pool, all
    together."""
    demand, fraction = part.demand[base], part.fraction[base]
    own = float(
        np.sum(
            demand
            * (
                fraction * part.base_time[base]
                + (1.0 - fraction) * part.ship_time[base]
            )
        )
    )
    if depot.demand <= 0.0:
        return own, 0.0
    return own, float(np.sum(demand * (1.0 - fraction))) / depot.demand


def _base_pipeline(
    part: _Part,
    depot: _Depot,
    base: Union[int, List[int]],
    depot_stock: int,
    method: str,
) -> Tuple[float, float]:
    """The mean and variance of a base's pipeline of a part with
    ``depot_stock`` held at the depot: its own repairs, and its orders
    from the depot, delayed by the depot's backorders and by the modules
    its repairs wait for. With the ``base`` a list, those of a pool, the
    pipeline of them all together."""
    own, share = _own_and_share(part, depot, base)
    sources = [(share, *_owed(depot, depot_stock))]
    if part.waiting is not None:
        for one in np.atleast_1d(base):
            sources.append((1.0, *part.waiting.bases[one]))
    return _delayed(own, sources, method)


def _base_pipelines(
    part: _Part, depot: _Depot, depot_stock: int, method: str
) -> List[np.ndarray]:
    """Each base's pipeline of a part with ``depot_stock`` at the depot
    (or each pool's): the chance that more than ``0, 1, ...`` are in
    it."""
    return [
        _pipeline(*_base_pipeline(part, depot, group, depot_stock, method))
        for group in part.groups
    ]


def _base_backorders(
    part: _Part, depot: _Depot, depot_stock: int, method: str
) -> List[np.ndarray]:
    """Each base's expected backorders of a part at each stock of its
    own, with ``depot_stock`` at the depot."""
    return [
        _backorders(more)[0]
        for more in _base_pipelines(part, depot, depot_stock, method)
    ]


def _at_depot(depot: _Depot, stock: int) -> Tuple[float, float]:
    """What a depot owes with a stock held, and how long a base's order
    waits there, on average."""
    owed = _at(depot.mean, stock)
    return owed, owed / depot.demand if depot.demand > 0.0 else 0.0


def _shared(more: np.ndarray, share: float, moving: float) -> np.ndarray:
    """The chance that a base waits for more than ``0, 1, ...``: of those
    its pool waits for (``more`` the pool's chances) each with chance
    ``share``, and a Poisson number of mean ``moving`` on their way to it.

    The ``b + 1``st that the pool waits for takes the base past ``k`` where
    it is the base's and so are ``k`` of the ``b`` before it: a sum of
    chances, none a difference of others."""
    from scipy import stats

    count = np.arange(len(more))
    kept = share * stats.binom.pmf(count[:, None], count, share) @ more
    sent = _pipeline(moving, moving)
    out = np.convolve(kept, stats.poisson.pmf(np.arange(len(sent)), moving))
    out[: len(sent)] += sent
    return out


# -- places that stand in for each other -------------------------------------


def _together(drawn, part: _Part) -> Tuple[Hashable, ...]:
    """The components of a part whose holes are taken together: those
    the system can do without, where there are two or more (each a whole
    number of the part's places). A component the system needs is taken
    on its own, as every place of a series system is."""
    if drawn is None or len(part.nodes) < 2:
        return ()
    if part.quantity % len(part.nodes):
        return ()
    held = dict.fromkeys(drawn.nodes, 1.0)
    spare = tuple(
        node
        for node in part.nodes
        if float(np.ravel(drawn.system_probability({**held, node: 0.0}))[0])
        > 0.0
    )
    if len(spare) < 2:
        return ()
    places = len(spare) * (part.quantity // len(part.nodes))
    if places > MOST_TOGETHER:
        raise NotImplementedError(
            f"Part {part.name!r} has {places} places in a system that "
            "stand in for each other, and their holes are worked out "
            f"together for up to {MOST_TOGETHER}. Give its components as "
            "parts of their own (each with its 'nodes', price and "
            "times): their holes are then taken as independent, which "
            "understates the chance of several missing at once."
        )
    return spare


def _holes(more: np.ndarray, places: int, drawn: int) -> np.ndarray:
    """The chance of ``0, 1, ..., drawn`` holes among ``drawn`` places
    of a base's ``places``, at each stock ``s = 0, 1, ...`` (a row each,
    and a last row for a stock past the pipeline's tail: no hole), from
    the pipeline's ``more[k] = P(X > k)``: the ``min((X - s)+, places)``
    holes are in places drawn evenly, so those among ``drawn`` of them
    are hypergeometric given the backorders.

    Summed by parts over the backorders ``b``, ``P(B >= b)`` times the
    hypergeometric's change from ``b - 1`` to ``b``, so that no small
    chance is a difference of large ones."""
    from scipy.special import comb

    most = min(places, len(more))
    empty = np.arange(most + 1)[:, None]
    among = np.arange(drawn + 1)[None, :]
    given = (
        comb(empty, among)
        * comb(places - empty, drawn - among)
        / comb(places, drawn)
    )
    change = np.diff(given, axis=0)
    padded = np.concatenate((more, np.zeros(most)))
    out = np.zeros((len(more) + 1, drawn + 1))
    out[:, 0] = 1.0
    for holes in range(drawn + 1):
        out[:-1, holes] += np.correlate(padded, change[:, holes], "valid")[
            : len(more)
        ]
    return out


class _Waited(NamedTuple):
    """How many of a part a base waits for: ``more[k]`` the chance that
    more than ``k`` are in its pipeline, and the ``stock`` it holds (a
    number, or an array of them)."""

    more: np.ndarray
    stock: Any

    def at_most(self, room: np.ndarray) -> np.ndarray:
        """The chance that no more than each of ``room`` are waited for
        (a row for each stock)."""
        beyond = np.add.outer(self.stock, room)
        return (
            1.0 - np.append(self.more, 0.0)[np.minimum(beyond, len(self.more))]
        )


class _Law(NamedTuple):
    """A part's places taken together at a base: the components, how
    many places each is, and the chance of each number of holes among
    them all (a row, or a row for each stock)."""

    nodes: Tuple[Hashable, ...]
    each: int
    holes: np.ndarray


@functools.cache
def _given_holes(count: int) -> np.ndarray:
    """What turns a function's values with each of ``count`` places
    empty on its own with chance ``k / count``, ``k = 0, ..., count``,
    into its means given ``0, ..., count`` of them empty, drawn evenly:
    the inverse of the binomial chances of each number of holes at each
    of those chances (a function of the places' states is a polynomial
    of degree ``count`` in the chance, and those are its coefficients on
    the binomials')."""
    from scipy import stats

    chance = np.arange(count + 1) / count
    return np.linalg.inv(
        stats.binom.pmf(np.arange(count + 1)[None, :], count, chance[:, None])
    )


# -- one part's best stocks --------------------------------------------------


class _Held(NamedTuple):
    """The best split of a count of a part: the loss left (the bases'
    backorders in all, or the availability the part's holes cost), the
    depot's stock and each base's."""

    loss: float
    depot: int
    bases: Tuple[int, ...]


def _spread(owed: Sequence[np.ndarray], room: int) -> List[Tuple[int, ...]]:
    """The best split among the bases of each count up to ``room``, from
    each base's loss at each stock of its own.

    Where each spare more at a base removes less than the one before, the
    spares go in the order of what each removes. A base that is never up
    until it has several is not such a one (its first spares gain it
    nothing): there every split of each count is weighed, a base at a
    time."""
    bases = range(len(owed))
    losses = np.zeros((len(owed), room + 1))
    for loss, row in zip(owed, losses):
        kept = loss[: room + 1]
        row[: len(kept)] = kept
    removed = -np.diff(losses)
    more = np.diff(removed) - 1e-12 * losses[:, :1]
    if room < 2 or np.max(more) <= 4.0 * _NOISE:
        steps = sorted(
            (
                (float(removed[base, s]), base)
                for base in bases
                for s in range(room)
            ),
            key=lambda step: -step[0],
        )
        held = [0] * len(owed)
        out = [tuple(held)]
        for _, base in steps[:room]:
            held[base] += 1
            out.append(tuple(held))
        return out
    count = np.arange(room + 1)
    left = count[:, None] - count  # what the bases before have, of a count
    least, mine = losses[0], [count]
    for row in losses[1:]:
        each = np.where(left >= 0, least[left] + row, math.inf)
        mine.append(np.argmin(each, axis=1))
        least = each[count, mine[-1]]
    out = []
    for total in range(room + 1):
        held = []
        for best in reversed(mine):
            held.append(int(best[total]))
            total -= held[-1]
        out.append(tuple(reversed(held)))
    return out


def _counts(
    losses: Callable[[int], List[np.ndarray]],
    most: int,
    shop: Callable[[int], float] = lambda depot_stock: 0.0,
) -> List[_Held]:
    """The least loss of ``0, 1, ..., most`` of a part held in all, and
    the split that gives each; ``losses(depot_stock)`` is each base's
    loss at each stock of its own, and ``shop(depot_stock)`` the depot's
    own shop's. The best split among the bases (``_spread``) with the least
    over the depot stocks is the best of all."""
    best: List[Optional[_Held]] = [None] * (most + 1)
    for depot_stock in range(most + 1):
        owed, own = losses(depot_stock), shop(depot_stock)
        for added, held in enumerate(_spread(owed, most - depot_stock)):
            # Summed afresh, so that no loss left is exactly 0.
            loss = math.fsum([own, *map(_at, owed, held)])
            found = best[depot_stock + added]
            if found is None or loss < found.loss:
                best[depot_stock + added] = _Held(loss, depot_stock, held)
    return [held for held in best if held is not None]


def _counts_jointly(
    loss: Callable[[int, int, Tuple[int, ...]], float],
    groups: Sequence[List[int]],
    most: int,
) -> List[_Held]:
    """As ``_counts``, for a part whose loss at a base depends on what the
    others of its group hold: ``loss(depot_stock, group, stocks)`` is that
    of the group's bases together. For each depot stock, one spare at a
    time to the base where it removes the most."""
    best: List[Optional[_Held]] = [None] * (most + 1)
    for depot_stock in range(most + 1):

        def left(group: int, stocks: Tuple[int, ...]):
            return loss(depot_stock, group, stocks), stocks

        def after(group: int, stocks: Tuple[int, ...]):
            """A group with one more, where it leaves the least."""
            return min(
                (
                    left(
                        group, stocks[:j] + (stocks[j] + 1,) + stocks[j + 1 :]
                    )
                    for j in range(len(stocks))
                ),
                key=lambda each: each[0],
            )

        held = [left(j, (0,) * len(group)) for j, group in enumerate(groups)]
        then: List[Any] = [None] * len(groups)
        for count in range(depot_stock, most + 1):
            total = math.fsum(each[0] for each in held)
            found = best[count]
            if found is None or total < found.loss:
                stock = {
                    base: number
                    for group, (_, stocks) in zip(groups, held)
                    for base, number in zip(group, stocks)
                }
                bases = tuple(stock[base] for base in sorted(stock))
                best[count] = _Held(total, depot_stock, bases)
            if count < most:
                then = [
                    each or after(j, held[j][1]) for j, each in enumerate(then)
                ]
                removed = [now[0] - next[0] for now, next in zip(held, then)]
                taken = removed.index(max(removed))
                held[taken], then[taken] = then[taken], None
    return [held for held in best if held is not None]


#: What a step gains per unit of spend, and where it leads.
_Step = Tuple[float, Any]


class _Curve:
    """A part's efficient counts: the lower convex hull of its least
    loss against the count held. Counts are worked out as far as asked
    (``most``, doubled as needed); a step of the hull is given once no
    count further on can change it: a loss is never negative, so none
    can lie below the step's line where that has reached zero.

    The loss is the bases' backorders, or with a ``fleet`` the
    availability the part's holes cost at the other parts' stocks: the
    hull is then drawn from the count reached (``_hull``, again whenever
    another part's stock changes). A module's is the units that wait for
    one, at the bases and in the depot's own shop."""

    def __init__(self, part: _Part, method: str):
        self.part = part
        self.method = method
        self.depot = _depot(part, method)
        self.fleet: Optional["_Fleet"] = None
        self._more: Dict[int, List[np.ndarray]] = {}
        self._owed: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
        self._holes: Dict[Tuple[int, int], np.ndarray] = {}
        self._joint: Optional[Tuple[Hashable, ...]] = None
        self.most = 8
        self.at = 0

    def more(self, depot_stock: int) -> List[np.ndarray]:
        """Each base's pipeline: the chance of more than ``0, 1, ...``."""
        if depot_stock not in self._more:
            self._more[depot_stock] = _base_pipelines(
                self.part, self.depot, depot_stock, self.method
            )
        return self._more[depot_stock]

    def backorders(
        self, depot_stock: int
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """The mean and variance of each base's backorders at each stock
        of its own."""
        if depot_stock not in self._owed:
            self._owed[depot_stock] = [
                _backorders(more) for more in self.more(depot_stock)
            ]
        return self._owed[depot_stock]

    def owed(self, depot_stock: int) -> List[np.ndarray]:
        """Each base's expected backorders at each stock of its own."""
        return [mean for mean, _ in self.backorders(depot_stock)]

    def law(
        self,
        drawn,
        fleets: np.ndarray,
        base: int,
        depot_stock: Optional[int] = None,
    ) -> Optional[_Law]:
        """The holes among the part's places that stand in for each
        other in a system at a base (None: it has none): at the stock
        reached, or with ``depot_stock`` at each stock of the base's own
        (a row each, and a last one for none owed)."""
        if self._joint is None:
            self._joint = _together(drawn, self.part)
        if not self._joint:
            return None
        each = self.part.quantity // len(self.part.nodes)
        at = self.held().depot if depot_stock is None else depot_stock
        if (at, base) not in self._holes:
            self._holes[at, base] = _holes(
                self.more(at)[base],
                int(fleets[base]) * self.part.quantity,
                each * len(self._joint),
            )
        holes = self._holes[at, base]
        if depot_stock is None:
            holes = holes[min(self.held().bases[base], len(holes) - 1)]
        return _Law(self._joint, each, holes)

    def waited(self, base: int, depot_stock: Optional[int] = None) -> _Waited:
        """How many of the part a base waits for: at the stock reached,
        or with ``depot_stock`` at each stock of the base's own, and last
        with none waited for."""
        if depot_stock is None:
            held = self.held()
            return _Waited(self.more(held.depot)[base], held.bases[base])
        more = self.more(depot_stock)[base]
        return _Waited(more, np.arange(len(more) + 1))

    def _losses(self, depot_stock: int) -> List[np.ndarray]:
        if self.fleet is None:
            return self.owed(depot_stock)
        return self.fleet.losses(self, depot_stock)

    def _split(self) -> List[_Held]:
        """The best split of each count up to ``most``."""
        return _counts(
            self._losses,
            self.most,
            lambda depot_stock: self.shop_waits(depot_stock)[0],
        )

    @functools.cached_property
    def counts(self) -> List[_Held]:
        """The best split of each count up to ``most``, worked out when
        first asked for."""
        return self._split()

    @functools.cached_property
    def hull(self) -> List[int]:
        """The counts on the losses' lower convex hull, from the one
        reached."""
        hull = [self.at]
        for count in range(self.at + 1, self.most + 1):
            while len(hull) > 1 and self._above(hull[-2], hull[-1], count):
                hull.pop()
            hull.append(count)
        return hull

    def _hull(self) -> None:
        """Draw the curve again: ``most`` has changed, or another part's
        stock."""
        self.counts = self._split()
        self.__dict__.pop("hull", None)

    def hold(self, stocks: Mapping[Hashable, _Held]) -> None:
        """Stay at a stock given (by the part's name)."""
        self.counts, self.at = [stocks[self.part.name]], 0

    def _above(self, a: int, b: int, c: int) -> bool:
        """Whether count ``b`` lies above the line from ``a`` to ``c``."""
        owed = [self.counts[k].loss for k in (a, b, c)]
        return (owed[1] - owed[0]) * (c - a) > (owed[2] - owed[0]) * (b - a)

    def held(self) -> _Held:
        """The stock at the count reached."""
        return self.counts[self.at]

    def spend(self) -> float:
        """What the stock reached costs."""
        held = self.held()
        return self.part.price * (held.depot + sum(held.bases))

    def stocked(self) -> Tuple["_Curve", ...]:
        """What is stocked, each at the stock reached: the part."""
        return (self,)

    def short(self, base: int) -> float:
        """A base's expected backorders at the stock reached."""
        held = self.held()
        return _at(self.owed(held.depot)[base], held.bases[base])

    def shop_waits(self, depot_stock: int) -> Tuple[float, float]:
        """The mean and variance of the units that wait for this module
        in the depot's own shop, which is owed its share of what the
        depot owes."""
        if self.part.shop_demand <= 0.0:
            return 0.0, 0.0
        share = self.part.shop_demand / self.depot.demand
        owed = _owed(self.depot, depot_stock)
        return _delayed(0.0, [(share, *owed)], "vari-metric")

    def waits(self) -> _Waiting:
        """The units that wait for this module at the stock reached."""
        held = self.held()
        owed = self.backorders(held.depot)
        return _Waiting(
            self.shop_waits(held.depot),
            tuple(
                (_at(mean, stock), _at(variance, stock))
                for stock, (mean, variance) in zip(held.bases, owed)
            ),
        )

    def at_depot(self) -> Tuple[float, float]:
        """What the depot owes at the stock reached, and how long a
        base's order waits there, on average."""
        return _at_depot(self.depot, self.held().depot)

    def step(
        self, fits: Callable[[float], bool] = lambda own: True
    ) -> Optional[_Step]:
        """The next step of the hull from the count reached: the loss it
        removes per unit of spend, and the count it leads to; None when
        no loss is left to remove. Where what is held there would cost more
        than ``fits``, the hull's over the counts that do not."""
        while True:
            here = self.counts[self.at].loss
            if here <= 0.0:
                return None
            after = self.hull[self.hull.index(self.at) + 1 :]
            if after:
                then = after[0]
                removed = here - self.counts[then].loss
                slope = removed / (then - self.at)
                # The step's line has reached zero by the last count
                # worked out: no count past it lies below the line.
                if here - slope * (self.most - self.at) <= 0.0:
                    if fits(self.part.price * then):
                        return slope / self.part.price, then
                    break
            self.most *= 2
            self._hull()
        best: Optional[_Step] = None
        for count in range(self.at + 1, then):
            if not fits(self.part.price * count):
                break
            slope = (here - self.counts[count].loss) / (count - self.at)
            if slope > 0.0 and (best is None or slope > best[0]):
                best = slope, count
        return best and (best[0] / self.part.price, best[1])

    def take(self, count: Any) -> None:
        self.at = count
        if count not in self.__dict__.get("hull", ()):
            self.__dict__.pop("hull", None)  # drawn again from there

    def place(self, held: _Held) -> None:
        """Hold the count reached so."""
        self.counts[self.at] = held


class _Joint(_Curve):
    """The curve of a part whose bases' waits depend on one another's
    stock: every base's with emergency orders (``_supply.met``, through
    the depot), or each pool's (``_pooled``). ``groups`` are the bases
    that matter to one another."""

    def __init__(self, part: _Part, method: str):
        super().__init__(part, method)
        self.groups = part.groups
        if part.emergency is not None:
            self.groups = [list(range(len(part.demand)))]
        self._places = {
            base: (j, place)
            for j, group in enumerate(self.groups)
            for place, base in enumerate(group)
        }
        self._met: Dict[Tuple[int, int, Tuple[int, ...]], _supply.Met] = {}

    def met(
        self, depot_stock: int, group: int, stocks: Tuple[int, ...]
    ) -> _supply.Met:
        """How the demands at a group's bases are met with that stock."""
        at = depot_stock, group, stocks
        if at not in self._met:
            self._met[at] = (
                self._pooled(*at)
                if self.part.emergency is None
                else _supply.met(self.part, depot_stock, stocks)
            )
        return self._met[at]

    def _pooled(
        self, depot_stock: int, group: int, stocks: Tuple[int, ...]
    ) -> _supply.Met:
        """How a pool's demands are met where a system waits when none of
        its bases has one.

        A pool's spares go to its system that has waited longest,
        whichever base they come back to, so it is one shelf of all its
        stock: how often it has none and how many of its systems wait come
        from its bases' pipelines taken together. Which bases those are,
        and how many are sent another base's part in the end, is
        ``_supply.queued``'s. A base waits for those on their way to it
        too."""
        part, pool, held = self.part, self.groups[group], sum(stocks)
        assert part.transfer is not None
        demand = part.demand[pool]
        loads = [
            _base_pipeline(part, self.depot, base, depot_stock, "metric")[0]
            for base in pool
        ]
        more = self.more(depot_stock)[group]
        none = _at(more, held - 1) if held else 1.0
        lent = (1.0 - none) * _supply.lent(loads, stocks)
        waits, late = _supply.queued(held, tuple(loads), tuple(demand))
        moved = lent + none * late
        moving = demand * moved * part.transfer[0]
        nothing = np.zeros(len(pool))
        shares = {
            "shelf": 1.0 - none - lent,
            "pool": lent,
            "depot": nothing,
            "outside": nothing,
            "wait": nothing + none,
        }
        beyond = np.append(more[held:], 0.0)
        return _supply.Met(
            *_at_depot(self.depot, depot_stock),
            shares,
            moved,
            waits * _at(self.owed(depot_stock)[group], held) + moving,
            functools.cache(
                lambda j: _shared(beyond, float(waits[j]), float(moving[j]))
            ),
        )

    def _split(self) -> List[_Held]:
        return _counts_jointly(self._loss, self.groups, self.most)

    def _loss(
        self, depot_stock: int, group: int, stocks: Tuple[int, ...]
    ) -> float:
        met = self.met(depot_stock, group, stocks)
        if self.fleet is None:
            return math.fsum(met.short)
        return self.fleet.lost(self, self.groups[group], met)

    def reached(self, base: int) -> Tuple[_supply.Met, int]:
        """How the demands at a base's group are met at the stock reached,
        and the base's place in it."""
        _, depot, bases = self.held()
        group, place = self._places[base]
        stocks = tuple(bases[other] for other in self.groups[group])
        return self.met(depot, group, stocks), place

    def short(self, base: int) -> float:
        met, place = self.reached(base)
        return float(met.short[place])

    def at_depot(self) -> Tuple[float, float]:
        return self.reached(0)[0][:2]

    def waited(self, base, depot_stock=None) -> _Waited:
        return self.waited_of(*self.reached(base))._replace(stock=0)

    def waited_of(self, met: _supply.Met, place: int) -> _Waited:
        """As ``waited``, for the base of that place in a group whose
        demands are met as ``met`` has them, and last with none waited
        for."""
        more = met.waited(place)
        return _Waited(more, np.array([0, len(more)]))

    def law(self, drawn, fleets, base, depot_stock=None) -> Optional[_Law]:
        law = self.law_of(drawn, fleets, base, *self.reached(base))
        return law and law._replace(holes=law.holes[0])

    def law_of(self, drawn, fleets, base, met, place) -> Optional[_Law]:
        """As ``law``, for ``waited_of``: a row, and one for none waited
        for."""
        if self._joint is None:
            self._joint = _together(drawn, self.part)
        if not self._joint:
            return None
        each = self.part.quantity // len(self.part.nodes)
        holes = _holes(
            met.waited(place),
            int(fleets[base]) * self.part.quantity,
            each * len(self._joint),
        )
        return _Law(self._joint, each, holes[[0, -1]])


class _Slowed(_Joint):
    """The curve of a part whose waiting places ask for no more of it, so
    that a base's demand falls as it waits for more (a place is one of a
    system's, or with ``alone`` a system: one that waits for a part asks for
    nothing).

    With ``c(k) = 1 - (k - s)+ / P`` of a base's ``P`` places not waiting
    when ``k`` are in its pipeline, its demand is ``c(k)`` of the full one.
    Where parts come back independently of one another, a pipeline whose
    chances are ``p(k)`` at the full demand then has chances in proportion to
    ``p(k) c(0) c(1) ... c(k - 1)``, whatever the times' distributions (a
    machine repairman's, with ample repairers). That is taken of METRIC's and
    VARI-METRIC's pipelines too, whose parts wait for each other at the
    depot.

    The depot is asked for less by each base as it waits. How much less is
    its mean, but a base's own demand is the full one in its own pipeline,
    which the ``c(k)`` slow already. The bases' means rest on one another, and
    are repeated until they stay as they are.

    ``free`` is the share of each base's systems that wait for no other part,
    where those that do ask for nothing (``_settle``)."""

    def __init__(self, part: _Part, method: str, fleets, alone: bool = False):
        super().__init__(part, method)
        self.groups = [list(range(len(fleets)))]
        self._places = {base: (0, base) for base in range(len(fleets))}
        self.systems = fleets
        self.places = fleets if alone else fleets * part.quantity
        self.free = np.ones(len(fleets))

    def met(
        self, depot_stock: int, group: int, stocks: Tuple[int, ...]
    ) -> _supply.Met:
        at = depot_stock, group, stocks
        if at not in self._met:
            self._met[at] = self._slowed(depot_stock, stocks)
        return self._met[at]

    def _slowed(self, depot_stock: int, stocks: Tuple[int, ...]):
        bases = range(len(stocks))
        full = self.part._replace(demand=self.part.demand * self.free)

        def waiting(base: int, asks: np.ndarray) -> np.ndarray:
            """The chances of ``0, 1, ...`` in a base's pipeline."""
            before = asks.copy()
            before[base] = 1.0
            depot = _depot(full._replace(demand=full.demand * before))
            mean, variance = _base_pipeline(
                full, depot, base, depot_stock, self.method
            )
            return _thinned(mean, variance, stocks[base], self.places[base])

        def asked(asks: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
            """The share of its demand that each base still asks for, and its
            pipeline, with each other base's ``asks``."""
            laws = [waiting(base, asks) for base in bases]
            return (
                np.array(
                    [
                        law @ _still(len(law), stock, places)
                        for law, stock, places in zip(
                            laws, stocks, self.places
                        )
                    ]
                ),
                laws,
            )

        asks, laws = _until_it_stays(asked, np.ones(len(stocks)))
        depot = _depot(full._replace(demand=full.demand * asks))
        beyond = [
            np.append(np.cumsum(law[:0:-1])[::-1], 0.0)[stock:]
            for law, stock in zip(laws, stocks)
        ]
        shelf = np.array(
            [
                float(law[:stock].sum()) / ask if ask > 0.0 else 0.0
                for law, stock, ask in zip(laws, stocks, asks)
            ]
        )
        nothing = np.zeros(len(stocks))
        return _supply.Met(
            *_at_depot(depot, depot_stock),
            {
                "shelf": shelf,
                "pool": nothing,
                "depot": nothing,
                "outside": nothing,
                "wait": 1.0 - shelf,
            },
            nothing,
            np.array([float(more.sum()) for more in beyond]),
            beyond.__getitem__,
        )


def _still(count: int, stock: int, places: float) -> np.ndarray:
    """The share of a base's places that do not wait, with ``0, 1, ...,
    count - 1`` in its pipeline."""
    return 1.0 - np.maximum(np.arange(count) - stock, 0) / places


def _thinned(
    mean: float, variance: float, stock: int, places: float
) -> np.ndarray:
    """The chances of ``0, 1, ...`` in a pipeline of that mean and variance
    at a full demand (``_pipeline``), where the demand falls with the places
    that wait (``_Slowed``): there are no more than ``stock + places``.

    A Poisson's or a negative binomial's chances are each the one before
    times ``(a + b k) / (k + 1)``."""
    if mean <= 0.0:
        return np.eye(1, stock + int(places) + 1)[0]
    a, b = mean, 0.0
    if variance > mean * (1.0 + 1e-12):
        a, b = mean * (mean / variance), 1.0 - mean / variance
    k = np.arange(stock + int(places))
    each = np.log((a + b * k) / (k + 1.0) * _still(len(k), stock, places))
    logs = np.append(0.0, np.cumsum(each))
    law = np.exp(logs - logs.max())
    return law / law.sum()


def _until_it_stays(step, start: np.ndarray):
    """``step(x)`` (its first value the next ``x``) where ``x`` stays as it
    is: repeated from ``start``, half way each time once the change has not
    fallen, and where that is slow by a root finder from there."""
    from scipy.optimize import root

    def change(x: np.ndarray) -> np.ndarray:
        return (
            step(x.reshape(start.shape))[0] - x.reshape(start.shape)
        ).ravel()

    x, last, share = start, math.inf, 1.0
    for _ in range(100):
        found = step(x)
        now = float(np.max(np.abs(found[0] - x)))
        if now <= 1e-13:
            return found
        if now >= last:
            share = 0.5
        x, last = x + share * (found[0] - x), now
    x = root(change, x.ravel(), options={"xtol": 1e-13}).x
    last = float(np.max(np.abs(change(x))))
    if not last <= 1e-10:
        warnings.warn(
            "How much less the systems ask for while they wait has not "
            f"settled: it still changes by {last:.2g} of the full demand. "
            "Leave waiting_demand out (the demand then goes on).",
            stacklevel=outside_level(),
        )
    return step(x.reshape(start.shape))


def _settle(curves: Sequence["_Slowed"]) -> None:
    """Take each part's demand from the systems that wait for no other, at
    the stocks the curves have reached. A system that waits asks for nothing,
    so it waits for one part alone.

    Of a base's ``N`` systems ``H`` then wait for a part for every ``l`` that
    are up, and ``N - H`` do not wait for it, a share ``f`` of them up: ``l =
    H / ((N - H) f)``, and ``f`` is ``1 / (1 + the others' l)``. Where none
    is held an ``l`` does not depend on ``f`` at all."""
    systems = curves[0].systems

    def free(now: np.ndarray) -> Tuple[np.ndarray]:
        for curve, share in zip(curves, now):
            curve.free = share
            curve._met.clear()
        short = np.array(
            [[c.short(base) for base in range(len(systems))] for c in curves]
        )
        each = short / ((systems - short) * now)
        return (1.0 / (1.0 + each.sum(axis=0) - each),)

    _until_it_stays(free, np.ones((len(curves), len(systems))))


def _curve(part: _Part, method: str) -> "_Stock":
    """A part's curve."""
    if part.modules:
        return _Family(part, method)
    apart = part.emergency is None and part.transfer is None
    return (_Curve if apart else _Joint)(part, method)


def _next(
    curves: Sequence["_Stock"], within: float = math.inf
) -> Optional[Tuple[float, "_Stock", Any]]:
    """The step that removes the most loss per unit of spend, of the next
    one of each curve that leaves the spend in all ``within`` that: its
    gain, the curve and where it leads there; None when no curve has one."""
    best: Optional[Tuple[float, "_Stock", Any]] = None
    spends = [curve.spend() for curve in curves]
    for i, curve in enumerate(curves):
        others = spends[:i] + spends[i + 1 :]
        step = curve.step(lambda own: math.fsum([*others, own]) <= within)
        if step is not None and (best is None or step[0] > best[0]):
            best = (step[0], curve, step[1])
    return best


# -- a part and its modules --------------------------------------------------


class _Kit(NamedTuple):
    """A part's modules at one stock: what it costs, each module's curve
    held there, and the units' curve with what their repairs then wait
    for."""

    spend: float
    modules: Tuple[_Curve, ...]
    units: _Curve


class _Family:
    """The stocks of a part and of its modules, by marginal analysis as
    in MOD-METRIC (Muckstadt 1973).

    The modules' own front comes first: a spare module at a time, where
    it keeps the most units from waiting for one per unit of spend. With
    each of these *kits* the units' curve is the part's, its pipelines
    holding what the kit leaves waiting, and the step taken is the best
    over the kits: a kit and a count of units. A unit that waits where a
    spare one covers it matters less than the kits count it, so modules
    are then moved from site to site for as long as that leaves less loss
    (``_moved``)."""

    def __init__(self, part: _Part, method: str):
        self.part = part
        self.method = method
        self.fleet: Optional["_Fleet"] = None
        self.modules = [_Curve(module, method) for module in part.modules]
        self._made: Dict[Tuple[_Held, ...], _Kit] = {}
        self._path: List[_Kit] = []
        self.take((self._kit([curve.held() for curve in self.modules]), 0))

    def _kit(self, stocks: Sequence[_Held]) -> _Kit:
        """The kit of a stock of each module."""
        key = tuple(held._replace(loss=0.0) for held in stocks)
        if key not in self._made:
            kept = []
            for curve, held in zip(self.modules, key):
                # A copy shares what its curve has worked out.
                kept.append(copy.copy(curve))
                kept[-1].hold({curve.part.name: held})
            waits = [curve.waits() for curve in kept]
            waiting = _Waiting(
                _summed([each.shop for each in waits]),
                tuple(map(_summed, zip(*(each.bases for each in waits)))),
            )
            units = _Curve(self.part._replace(waiting=waiting), self.method)
            units.fleet = self.fleet
            spend = sum(curve.spend() for curve in kept)
            self._made[key] = _Kit(spend, tuple(kept), units)
        return self._made[key]

    def _kits(self) -> Iterator[_Kit]:
        """The modules' front: none held, then a step at a time until no
        unit waits for a module."""
        yield from self._path
        while True:
            if self._path:
                step = _next(self.modules)
                if step is None:
                    return
                step[1].take(step[2])
            self._path.append(
                self._kit([curve.held() for curve in self.modules])
            )
            yield self._path[-1]

    def _moved(self, kit: _Kit, held: _Held) -> _Kit:
        """The kit with its modules moved from site to site, one at a
        time, for as long as that leaves less loss with the units as
        ``held``."""

        def loss(kit: _Kit) -> float:
            losses = kit.units._losses(held.depot)
            return math.fsum(map(_at, losses, held.bases))

        least = loss(kit)
        while True:
            stocks = [curve.held() for curve in kit.modules]
            tried = [
                self._kit(stocks[:i] + [moved] + stocks[i + 1 :])
                for i, stock in enumerate(stocks)
                for moved in _moves(stock)
            ]
            left = [loss(each) for each in tried]
            if not left or min(left) >= least * (1.0 - _NOISE):
                return kit
            least = min(left)
            kit = tried[left.index(least)]

    def _one_more(self) -> Iterator[Tuple[_Kit, int]]:
        """The stock reached with one unit more, and with one of each module
        more at each site."""
        kit, count = self.at
        if count == kit.units.most:
            kit.units.most *= 2
            kit.units._hull()
        yield kit, count + 1
        stocks = [curve.held() for curve in kit.modules]
        for i, stock in enumerate(stocks):
            sites = (stock.depot, *stock.bases)
            for j in range(len(sites)):
                held = [each + (k == j) for k, each in enumerate(sites)]
                more = self._kit(
                    stocks[:i]
                    + [_Held(0.0, held[0], tuple(held[1:]))]
                    + stocks[i + 1 :]
                )
                while count > more.units.most:
                    more.units.most *= 2
                    more.units._hull()
                yield more, count

    def _hull(self) -> None:
        for kit in self._made.values():
            kit.units.fleet = self.fleet
            if kit is self.at[0]:
                kit.units._hull()
            else:  # drawn again if it is asked for
                kit.units.__dict__.pop("counts", None)

    def hold(self, stocks: Mapping[Hashable, _Held]) -> None:
        kit = self._kit([stocks[curve.part.name] for curve in self.modules])
        kit.units.hold(stocks)
        self.at = (kit, 0)

    def held(self) -> _Held:
        return self.at[0].units.held()

    def spend(self) -> float:
        kit = self.at[0]
        return kit.spend + kit.units.spend()

    def stocked(self) -> Tuple[_Curve, ...]:
        kit = self.at[0]
        return (kit.units, *kit.modules)

    def short(self, base: int) -> float:
        return self.at[0].units.short(base)

    def at_depot(self) -> Tuple[float, float]:
        return self.at[0].units.at_depot()

    def law(self, drawn, fleets, base, depot_stock=None) -> Optional[_Law]:
        return self.at[0].units.law(drawn, fleets, base, depot_stock)

    def waited(self, base, depot_stock=None) -> _Waited:
        return self.at[0].units.waited(base, depot_stock)

    def step(
        self, fits: Callable[[float], bool] = lambda own: True
    ) -> Optional[_Step]:
        """The stock further on that removes the most loss per unit of
        spend from the one reached, of those whose cost ``fits``: a kit, and
        a count of units with it.
        A loss is never negative, so nothing at a spend where even none
        left would gain less than the best found can be better."""
        here, spent = self.held().loss, self.spend()
        if here <= 0.0:
            return None

        def gain(kit: _Kit, count: int) -> float:
            more = kit.spend + self.part.price * count - spent
            return (here - kit.units.counts[count].loss) / more

        best: Optional[Tuple[float, Tuple[_Kit, int]]] = None
        for kit in self._kits():
            units, count = kit.units, 0
            more = kit.spend - spent
            while (best is None or here > best[0] * more) and fits(
                kit.spend + self.part.price * count
            ):
                if count > units.most:
                    units.most *= 2
                    units._hull()
                if more > 0.0 and (best is None or gain(kit, count) > best[0]):
                    best = gain(kit, count), (kit, count)
                count += 1
                more = kit.spend + self.part.price * count - spent
            if count == 0:
                break  # and every kit further on costs more
        if best is None or best[0] <= 0.0:
            # No stock along the modules' front fits and gains anything, but
            # one spare more than is held may.
            best = max(
                (
                    (gain(kit, count), (kit, count))
                    for kit, count in self._one_more()
                    if fits(kit.spend + self.part.price * count)
                ),
                key=lambda each: each[0],
                default=None,
            )
            if best is None or best[0] <= 0.0:
                return None
        kit, count = best[1]
        kit = self._moved(kit, kit.units.counts[count])
        while count > kit.units.most:
            kit.units.most *= 2
            kit.units._hull()
        return gain(kit, count), (kit, count)

    def take(self, at: Any) -> None:
        self.at = at
        at[0].units.at = at[1]

    def place(self, held: _Held) -> None:
        self.at[0].units.place(held)


def _summed(waits: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """The mean and variance of independent numbers' sum, from each's."""
    means, variances = zip(*waits)
    return math.fsum(means), math.fsum(variances)


def _moves(held: _Held) -> Iterator[_Held]:
    """The stocks with one spare moved to another site."""
    sites = (held.depot, *held.bases)
    for a, there in enumerate(sites):
        for b in range(len(sites)):
            if there and a != b:
                after = list(sites)
                after[a] -= 1
                after[b] += 1
                yield _Held(0.0, after[0], tuple(after[1:]))


#: A part's curve, or that of a part and its modules.
_Stock = Union[_Curve, _Family]


# -- a stock's values --------------------------------------------------------


def _working(part: _Part, base: int, fleets: np.ndarray, short):
    """The chance that a place of a part at a base holds one, from the
    base's expected backorders of it (a number, or an array of them)."""
    places = fleets[base] * part.quantity
    return np.maximum(1.0 - short / places, 0.0)


def _up(
    drawn,
    parts: Sequence[_Part],
    working: Sequence,
    laws: Optional[Sequence[Optional[_Law]]] = None,
):
    """The chance that a system works, ``working[i]`` the chance that a
    place of ``parts[i]`` holds one (numbers, or arrays of one length):
    the diagram ``drawn`` at each component's chance, times that of
    every part it does not draw. With no diagram every part is needed,
    and it is the product over the parts.

    Each place is taken on its own, but those of a part with a law
    (``laws[i]``, its places that stand in for each other): the diagram
    is worked out with each of those empty on its own at a chance ``k /
    count`` for every ``k``, which gives its chance of working given
    each number of holes among them (``_given_holes``), and that is
    weighed by the law. With several such parts, at every combination
    of their chances."""
    needed = 1.0
    chances: Optional[Dict[Hashable, Any]] = (
        None if drawn is None else dict.fromkeys(drawn.nodes, 1.0)
    )
    for part, chance in zip(parts, working):
        if chances is None or not part.nodes:
            needed = needed * chance**part.quantity
            continue
        each = chance ** (part.quantity / len(part.nodes))
        for node in part.nodes:
            chances[node] = each
    if chances is None:
        return needed
    length = max(np.size(chance) for chance in chances.values())
    joint = [law for law in laws or () if law is not None]
    if not joint:
        return needed * drawn.system_probability(
            {n: np.broadcast_to(c, (length,)) for n, c in chances.items()}
        )
    length = max([length] + [len(np.atleast_2d(law.holes)) for law in joint])
    counts = [law.each * len(law.nodes) + 1 for law in joint]
    for axis, law in enumerate(joint):
        shape = [1] * (len(joint) + 1)
        shape[axis] = counts[axis]
        filled = 1.0 - np.arange(counts[axis]) / (counts[axis] - 1)
        for node in law.nodes:
            chances[node] = (filled**law.each).reshape(shape)
    whole = (*counts, length)
    up = drawn.system_probability(
        {n: np.broadcast_to(c, whole).ravel() for n, c in chances.items()}
    ).reshape(whole)
    for law, count in zip(joint, counts):
        given = np.tensordot(_given_holes(count - 1), up, 1)
        holes = np.broadcast_to(np.atleast_2d(law.holes), (length, count))
        up = np.einsum("lh,h...l->...l", holes, given)
    return needed * up


def _needed(rbd, parts: Sequence[_Part]) -> List[int]:
    """How many of each part's places a system needs, whatever it has of
    the others: every one in a series system, and on any other diagram
    the fewest in a path set, where one path set has the fewest of them
    all."""
    if _every_part_needed(rbd):
        return [part.quantity for part in parts]
    for part in parts:
        if part.quantity % max(len(part.nodes), 1):
            raise ValueError(
                f"Part {part.name!r}: with cannibalise=True its quantity "
                f"({part.quantity}) must be a whole number for each of its "
                f"{len(part.nodes)} components, so that the parts a system "
                "needs can be counted."
            )
    counts = {
        tuple(sum(node in path for node in part.nodes) for part in parts)
        for path in _Apart(rbd).min_path_sets()
    }
    fewest = tuple(map(min, zip(*counts)))
    if fewest not in counts:
        ways = " or ".join(
            ", ".join(f"{n} of {part.name!r}" for part, n in zip(parts, way))
            for way in sorted(counts)[:2]
        )
        raise NotImplementedError(
            "cannibalise=True counts the systems that a base's parts make "
            "up, a system needing so many of each part whatever it has of "
            f"the others, and this one works with {ways}: leave cannibalise "
            "out (each hole then stays in the system it opened in)."
        )
    return [
        n * (part.quantity // len(part.nodes)) if part.nodes else part.quantity
        for part, n in zip(parts, fewest)
    ]


class _Fleet:
    """The bases' systems, the diagram (None: every part needed) and
    every part's curve: a base's availability at the stocks reached, and
    what a part's holes cost of it.

    With ``needed``, how many of each part's places a system needs, a
    base's holes are gathered into as few of its systems as can be
    (``gathered``); without, each stays where it fell (``in_place``).

    With ``logs``, a weight for each base, what a part's holes cost is not
    the availability but its logarithm, weighed so over the bases: a sum
    over the parts where every one is needed. A base never up costs
    ``_DOWN``.

    With ``one_each`` no system waits for two parts, as one that waits asks
    for nothing (``_settle``)."""

    def __init__(
        self,
        fleets: np.ndarray,
        drawn,
        curves: Sequence[_Stock],
        needed: Optional[Sequence[int]] = None,
        logs: Optional[np.ndarray] = None,
        one_each: bool = False,
    ):
        self.fleets = fleets
        self.drawn = drawn
        self.curves = curves
        self.needed = needed
        self.logs = logs
        self.one_each = one_each
        self.parts = [curve.part for curve in curves]

    def in_place(self, base: int, name: Hashable = None, short=None, law=None):
        """A base's availability with its holes where they fell; or, for
        each of ``short`` of the part of that ``name`` waited for there,
        the other parts at the stocks they have reached (``law``: the
        holes among its places that stand in for each other, a row for
        each)."""
        if self.one_each:
            waiting = math.fsum(curve.short(base) for curve in self.curves)
            return 1.0 - waiting / self.fleets[base]
        working = [
            _working(
                curve.part,
                base,
                self.fleets,
                short if curve.part.name == name else curve.short(base),
            )
            for curve in self.curves
        ]
        laws = [
            (
                law
                if curve.part.name == name
                else curve.law(self.drawn, self.fleets, base)
            )
            for curve in self.curves
        ]
        return _up(self.drawn, self.parts, working, laws)

    def gathered(
        self,
        base: int,
        name: Hashable = None,
        waited: Optional[_Waited] = None,
    ):
        """A base's availability with parts taken from its systems that
        are down to fill the others' holes, as often as that helps; or,
        for each stock of ``waited``, the part of that ``name``'s.

        ``u`` systems can be up when each part has the places for them:
        ``u K`` of its ``N Z`` filled, so no more than ``N Z - u K``
        waited for. The parts are waited for independently, so that is
        the product of the parts' chances, and the mean number up is
        their sum over ``u = 1, ..., N``."""
        assert self.needed is not None
        systems = int(self.fleets[base])
        up = np.ones(systems)
        for curve, needed in zip(self.curves, self.needed):
            if needed:
                room = systems * curve.part.quantity
                each = (
                    waited
                    if waited is not None and curve.part.name == name
                    else curve.waited(base)
                )
                up = up * each.at_most(
                    room - needed * np.arange(1, systems + 1)
                )
        return np.mean(up, axis=-1)

    def up(self) -> np.ndarray:
        """Each base's availability at the stocks reached."""
        at = self.in_place if self.needed is None else self.gathered
        every = range(len(self.fleets))
        return np.array([float(np.ravel(at(base))[0]) for base in every])

    def stuck(self) -> bool:
        """Whether a base is never up at the stocks reached, whichever one
        part there were enough of."""
        without = [
            _Fleet(
                self.fleets,
                self.drawn,
                [*self.curves[:i], *self.curves[i + 1 :]],
                self.needed and [*self.needed[:i], *self.needed[i + 1 :]],
            )
            for i in range(len(self.curves))
        ]
        never = [each.up() <= _NOISE for each in (self, *without)]
        return bool(np.any(np.all(never, axis=0)))

    def losses(self, curve: _Curve, depot_stock: int) -> List[np.ndarray]:
        """Each base's share of the fleet availability lost to a part's
        holes at each stock of its own there, the other parts at the
        stocks they have reached."""
        return [
            self._lost(
                curve,
                base,
                owed,
                curve.law(self.drawn, self.fleets, base, depot_stock),
                (
                    None
                    if self.needed is None
                    else curve.waited(base, depot_stock)
                ),
            )
            for base, owed in enumerate(curve.owed(depot_stock))
        ]

    def lost(
        self, curve: _Joint, group: Sequence[int], met: _supply.Met
    ) -> float:
        """The same over a group of bases, whose demands for a part are
        met as ``met`` has them."""
        lost = [
            self._lost(
                curve,
                base,
                met.short[[place]],
                curve.law_of(self.drawn, self.fleets, base, met, place),
                None if self.needed is None else curve.waited_of(met, place),
            )[0]
            for place, base in enumerate(group)
        ]
        if self.logs is None:
            return math.fsum(lost)
        # How far a base never up is from being so, of one stock alone.
        never = np.array(lost) >= _DOWN * self.logs[group]
        return math.fsum(lost * (1.0 + never * met.short))

    def _lost(
        self,
        curve: _Curve,
        base: int,
        owed: np.ndarray,
        law: Optional[_Law],
        waited: Optional[_Waited],
    ) -> np.ndarray:
        """A base's share of the fleet availability lost with each of
        ``owed`` of a part waited for there (``law`` and ``waited``: a row
        for each and a last one for none): the availability with none,
        less that with each (or, with ``logs``, the logarithm of their
        ratio)."""
        name = curve.part.name  # a family's units have a curve for each kit
        if self.needed is None:
            up = self.in_place(base, name, np.append(owed, 0.0), law)
        else:
            up = self.gathered(base, name, waited)
        up = np.broadcast_to(up, (len(owed) + 1,))
        if self.logs is not None:
            down = up[:-1] <= _NOISE * up[-1]
            lost = np.where(down, 0.0, 1.0 - up[:-1] / up[-1])
            lost = np.where(lost > _NOISE, -np.log1p(-lost), 0.0)
            return self.logs[base] * np.where(down, _DOWN, lost)
        lost = self.fleets[base] / self.fleets.sum() * (up[-1] - up[:-1])
        return np.where(lost > _NOISE, lost, 0.0)


def _stocks(curves: Sequence[_Stock]) -> List[Tuple[Any, _Held]]:
    """Where each curve is, and the split there, for ``_go``."""
    return [(curve.at, curve.held()) for curve in curves]


def _go(curves: Sequence[_Stock], to: Sequence[Tuple[Any, _Held]]) -> None:
    """Hold what each curve is given: where it is, and the split there."""
    for curve, (at, held) in zip(curves, to):
        curve.take(at)
        curve.place(held)


def _spent(curves: Sequence[_Stock]) -> float:
    """What the stocks reached cost."""
    return math.fsum(curve.spend() for curve in curves)


class _Several(NamedTuple):
    """A step of several parts at once: the availability it gains per unit
    of spend (0: there is none), the availability there, what the stocks cost
    in all, and where it takes each curve, with the split there."""

    gain: float
    up: float
    spend: float
    held: List[Tuple[Any, _Held]]


def _several(
    curves: Sequence[_Stock], fleet: _Fleet, within: float, target: float
) -> _Several:
    """The best step of several parts at once, for a base that is never up.
    It spends ``within`` or less in all, and goes no further past the
    ``target`` than it must.

    At a base that waits for two parts in every place it has, a system has
    the one or the other missing whichever of the two it is sent. For each
    such base, the way there and on is the front of the logarithms
    (``_Fleet.logs``) over it and the bases that are up, each part taken with
    the others all there. Where every part is needed the logs add up over
    them, and that is the best way on. Of the stocks along all of these the
    step leads to the one that gains the most availability per unit of spend.
    No stock gains more than all that is lost, so none past the spend at which
    even that would be less per unit can be better."""
    systems = fleet.fleets

    def reached() -> Tuple[float, float]:
        up = float(systems @ fleet.up() / systems.sum())
        return min(up, target), _spent(curves)

    def start(fleets: Sequence[_Fleet]) -> None:
        """Back to the stocks the front has reached, in these fleets."""
        _go(curves, from_here)
        for curve, each in zip(curves, fleets):
            curve.fleet = each
        for curve in curves:
            curve._hull()

    first, spent = reached()
    working = fleet.up() > _NOISE
    from_here = _stocks(curves)
    best = _Several(0.0, first, spent, from_here)
    for base in np.flatnonzero(~working):
        logs = np.where(working, systems, 0.0) / systems.sum()
        logs[base] = systems[base] / systems.sum()
        start(
            [
                _Fleet(
                    systems,
                    fleet.drawn,
                    [curve],
                    fleet.needed and [fleet.needed[i]],
                    logs,
                )
                for i, curve in enumerate(curves)
            ]
        )
        while (step := _next(curves, within)) is not None:
            step[1].take(step[2])
            up, spend = reached()
            if up - first > best.gain * (spend - spent):
                best = _Several(
                    (up - first) / (spend - spent),
                    up,
                    spend,
                    _stocks(curves),
                )
            if best.gain > 0.0 and 1.0 - first <= best.gain * (spend - spent):
                break
    start([fleet] * len(curves))
    return best


def _allocation(
    sites: Sequence[Hashable],
    fleets: np.ndarray,
    curves: Sequence[_Stock],
    method: str,
    drawn=None,
    objective: str = "backorders",
    needed: Optional[Sequence[int]] = None,
    one_each: bool = False,
) -> SparesAllocation:
    """The result for the stock each part's curve has reached
    (``needed``: with holes gathered, and ``one_each``: see ``_Fleet``)."""
    spend = 0.0
    depot_stock: Dict[Hashable, int] = {}
    depot_backorders: Dict[Hashable, float] = {}
    depot_delay: Dict[Hashable, float] = {}
    stock: Dict[Hashable, Dict[Hashable, int]] = {site: {} for site in sites}
    owed: Dict[Hashable, Dict[Hashable, float]] = {site: {} for site in sites}
    met_from: Dict[Hashable, Dict[Hashable, Dict[str, float]]] = {
        site: {} for site in sites
    }
    emergencies: Dict[Hashable, Dict[Hashable, float]] = {
        site: {} for site in sites
    }
    transfers: Dict[Hashable, Dict[Hashable, float]] = {
        site: {} for site in sites
    }
    supply_cost = 0.0
    for item in [item for curve in curves for item in curve.stocked()]:
        name, held = item.part.name, item.held()
        spend += item.spend()
        depot_stock[name] = held.depot
        depot_backorders[name], depot_delay[name] = item.at_depot()
        for j, site in enumerate(sites):
            stock[site][name] = held.bases[j]
            owed[site][name] = item.short(j)
    for curve in curves:
        part = curve.part
        if isinstance(curve, _Joint):
            for base, site in enumerate(sites):
                met, place = curve.reached(base)
                demand = float(part.demand[base])
                shares = {
                    way: float(share[place])
                    for way, share in met.shares.items()
                }
                met_from[site][part.name] = shares
                moved = float(met.moved[place])
                supply_cost += demand * _supply_cost(part, shares, moved)
                if part.emergency is not None:
                    emergencies[site][part.name] = demand * (
                        shares["depot"] + shares["outside"]
                    )
                if part.transfer is not None:
                    transfers[site][part.name] = demand * moved
    fleet = _Fleet(fleets, drawn, curves, needed, one_each=one_each)
    up = fleet.up()
    in_place = up if needed is None else _Fleet(fleets, drawn, curves).up()
    return SparesAllocation(
        spend=spend,
        availability=float(fleets @ up / fleets.sum()),
        backorders=float(
            sum(sum(o[p.name] for p in fleet.parts) for o in owed.values())
        ),
        depot_stock=depot_stock,
        base_stock=stock,
        base_availability={site: float(a) for site, a in zip(sites, up)},
        base_backorders=owed,
        depot_backorders=depot_backorders,
        depot_delay=depot_delay,
        method=method,
        objective=objective,
        models={
            curve.part.name: _model(curve.part, method)
            + (", waiting demand slowed" if isinstance(curve, _Slowed) else "")
            for curve in curves
        },
        met_from=met_from,
        emergency_rate=emergencies,
        transfer_rate=transfers,
        supply_cost_rate=supply_cost,
        availability_in_place=(
            None if needed is None else float(fleets @ in_place / fleets.sum())
        ),
    )


def _reached(
    sites,
    fleets,
    curves: Sequence[_Stock],
    valued: Sequence[_Slowed],
    method: str,
    drawn,
    objective: str,
    needed: Optional[Sequence[int]],
) -> SparesAllocation:
    """As ``_allocation``, by the curves they are ``valued`` by together,
    where there are any (``_waiting``)."""
    if valued:
        for curve, slowed in zip(curves, valued):
            slowed.hold({curve.part.name: curve.held()})
        _settle(valued)
    return _allocation(
        sites,
        fleets,
        valued or curves,
        method,
        drawn,
        objective,
        needed,
        bool(valued),
    )


def _model(part: _Part, method: str) -> str:
    """The approximation a part's waits come from."""
    joint = [
        name
        for name, way in (
            ("lateral supply", part.transfer),
            ("emergency orders", part.emergency),
        )
        if way is not None
    ]
    return " and ".join(joint) or method


def _supply_cost(part: _Part, shares: Dict[str, float], moved: float) -> float:
    """What a part's emergency orders and transfers cost for each demand
    at a base, met in those ``shares``."""
    return math.fsum(
        way[1] * share
        for way, share in (
            (part.emergency, shares["outside"]),
            (part.depot_emergency, shares["depot"]),
            (part.transfer, moved),
        )
        if way is not None
    )


def _number(value, name: str, low: float, high: float = math.inf) -> float:
    """``value`` as a float in ``[low, high]`` (finite), or a
    ``ValueError`` naming it."""
    if not is_number(value) or not low <= float(value) <= high:
        bound = (
            f"at least {low:g}"
            if high == math.inf
            else (f"from {low:g} to {high:g}")
        )
        raise ValueError(f"{name} must be a number, {bound}, got {value!r}.")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return float(value)


def _fleets(bases) -> Tuple[List[Hashable], np.ndarray]:
    if not isinstance(bases, Mapping) or not bases:
        raise ValueError(
            "bases must be a dict of each base's number of systems, such "
            f"as {{'north': 12, 'south': 8}}, got {bases!r}."
        )
    sites = list(bases)
    return sites, np.array(
        [
            whole_number(bases[site], f"The systems at base {site!r}")
            for site in sites
        ],
        dtype=float,
    )


def _spec(parts, keys: Sequence[str] = _KEYS) -> Dict[Hashable, Mapping]:
    if not isinstance(parts, Mapping) or not parts:
        raise ValueError(
            "parts must be a dict of each part's spec, such as {'pump': "
            "{'price': 1200.0, 'base_repair_time': 48.0}}, got "
            f"{parts!r}."
        )
    for name, spec in parts.items():
        if not isinstance(spec, Mapping):
            raise ValueError(
                f"The spec of part {name!r} must be a dict, got {spec!r}."
            )
        unknown = [key for key in spec if key not in keys]
        if unknown:
            raise ValueError(
                f"The spec of part {name!r} has unknown keys {unknown}: "
                f"it takes {', '.join(map(repr, keys))}."
            )
    return dict(parts)


def _module_specs(
    name: Hashable, spec: Mapping, keys: Sequence[str] = _MODULE_KEYS
) -> Dict[Hashable, Mapping]:
    """The specs of the modules of the part of that name (none: empty)."""
    given = spec.get("modules")
    if given is None:
        return {}
    if not isinstance(given, Mapping) or not given:
        raise ValueError(
            f"Part {name!r}: modules must be a dict of each module's "
            "spec, such as {'seal': {'price': 300.0, 'share': 0.4, "
            f"'base_repair_time': 24.0}}}}, got {given!r}."
        )
    for module, each in given.items():
        what = f"Part {name!r}, module {module!r}:"
        if not isinstance(each, Mapping):
            raise ValueError(f"{what} its spec must be a dict, got {each!r}.")
        unknown = [key for key in each if key not in keys]
        if unknown:
            raise ValueError(
                f"{what} its spec has unknown keys {unknown}: it takes "
                f"{', '.join(map(repr, keys))}."
            )
    return dict(given)


def _by_base(
    value, name: str, sites, low: float, high: float = math.inf
) -> np.ndarray:
    """A number for every base, or ``{base: number}`` naming each, as an
    array over the bases."""
    if not isinstance(value, Mapping):
        return np.full(len(sites), _number(value, name, low, high))
    if set(value) != set(sites):
        raise ValueError(
            f"{name} by base must name every base once ({list(sites)}), "
            f"got {list(value)}: give one number for every base, or "
            "{base: number}."
        )
    return np.array(
        [
            _number(value[site], f"{name} at base {site!r}", low, high)
            for site in sites
        ]
    )


def _pools(pools, sites) -> Tuple[List[int], ...]:
    """The places of the bases that send each other spares, together, and
    of each other base on its own; none of them without ``pools``."""
    if pools is None:
        return ()
    kinds = (list, tuple)
    if (
        not isinstance(pools, kinds)
        or not pools
        or not all(isinstance(pool, kinds) for pool in pools)
    ):
        raise ValueError(
            "pools must be a list of the groups of bases that send each "
            f"other spares, such as [['north', 'south']], got {pools!r}."
        )
    places = {site: place for place, site in enumerate(sites)}
    seen: List[Hashable] = []
    for pool in pools:
        if len(pool) < 2:
            raise ValueError(
                f"A pool is two bases or more, got {list(pool)}: leave a "
                "base that no other sends to out of pools."
            )
        for base in pool:
            if base not in places:
                raise ValueError(
                    f"pools names {base!r}, not among the bases ({sites})."
                )
            if base in seen:
                raise ValueError(
                    f"Base {base!r} is in pools twice: a base is in one "
                    "pool, all of whose bases send each other spares."
                )
            seen.append(base)
    return (
        *([places[base] for base in pool] for pool in pools),
        *([place] for site, place in places.items() if site not in seen),
    )


class _Apart:
    """A diagram with its sub-systems (nested ``RepairableRBD``s) taken
    apart: their components among its own, each as ``(node, component)``, to
    any depth. (A sub-system's ``component`` may be such a pair itself.)"""

    def __init__(self, rbd):
        self.rbd = rbd
        self.inner = {
            node: _Apart(rbd.components[node]) for node in _spares._nested(rbd)
        }
        self.components: Dict[Hashable, Any] = self._among(
            rbd.components, lambda inner: inner.components
        )
        self.nodes = list(
            self._among(
                dict.fromkeys(rbd.nodes),
                lambda inner: dict.fromkeys(inner.nodes),
            )
        )

    def _among(self, own: Mapping, of: Callable) -> Dict[Hashable, Any]:
        """The diagram's ``own``, a sub-system's in the place of it."""
        out: Dict[Hashable, Any] = {}
        for node, value in own.items():
            if node in self.inner:
                theirs = of(self.inner[node])
                out.update({(node, c): v for c, v in theirs.items()})
            else:
                out[node] = value
        return out

    def _home(self, node) -> Tuple["_Apart", Hashable]:
        """The diagram a component is drawn in, and its name there."""
        if node in self.rbd.components:
            return self, node
        return self.inner[node[0]]._home(node[1])

    def levels(self) -> Iterator["_Apart"]:
        """The diagram and every one inside it."""
        yield self
        for inner in self.inner.values():
            yield from inner.levels()

    def replacements(self, node):
        """What a component's replacements follow in the long run."""
        home, name = self._home(node)
        return _spares._replacements(home.rbd, name, True)

    def system_probability(self, chances: Mapping[Hashable, Any]):
        own = {n: chances[n] for n in self.rbd.nodes if n not in self.inner}
        for node, inner in self.inner.items():
            own[node] = inner.system_probability(
                {c: chances[node, c] for c in inner.nodes}
            )
        size = max(map(np.size, own.values()))
        return self.rbd.system_probability(
            {n: np.broadcast_to(p, (size,)) for n, p in own.items()}
            if self.inner
            else own
        )

    def min_path_sets(self) -> Iterator[FrozenSet[Hashable]]:
        """Every minimal path set, of the components."""
        for path in self.rbd.get_min_path_sets(include_in_out_nodes=False):
            ways: List[Iterable] = [[path - set(self.inner)]]
            for node in path & set(self.inner):
                ways.append(
                    frozenset((node, c) for c in way)
                    for way in self.inner[node].min_path_sets()
                )
            for way in itertools.product(*ways):
                yield frozenset().union(*way)

    def every_part_needed(self) -> bool:
        """Whether it is a series system: one missing any part is down."""
        return all(map(_in_series, (each.rbd for each in self.levels())))


def _nodes(rbd: _Apart, name, spec) -> List[Hashable]:
    """The diagram's components a part is: its ``nodes``, or the
    component of its name; none for a part with a ``demand_rate`` that
    the diagram does not draw (every system needs it)."""
    given = spec.get("nodes")
    if given is None:
        if spec.get("demand_rate") is not None and name not in rbd.components:
            return []
        given = [name]
    elif isinstance(given, (str, bytes)) or not isinstance(
        given, (list, tuple, set, frozenset)
    ):
        raise ValueError(
            f"The nodes of part {name!r} must be a list of the diagram's "
            f"components, got {given!r}."
        )
    nodes = list(dict.fromkeys(given))
    for node in nodes:
        if node in rbd.inner:
            raise ValueError(
                f"Part {name!r}: {node!r} is a sub-system, which is not a "
                "part itself: name those of its components that are, each as "
                f"({node!r}, component), in the part's 'nodes'."
            )
        if node not in rbd.components:
            raise ValueError(
                f"Part {name!r}: {node!r} is not a component of the "
                "diagram. Name the part's components with its 'nodes', "
                "or give its 'demand_rate' (failures per system per "
                "unit time)."
            )
    return nodes


def _drawn(
    rbd: _Apart, specs: Mapping[Hashable, Mapping]
) -> Dict[Hashable, Any]:
    """The diagram's components each part is: a component is one part's,
    and where its replacements are the part's demand, ones that are
    counted (``require``)."""
    drawn = {name: _nodes(rbd, name, spec) for name, spec in specs.items()}
    seen: Dict[Hashable, Hashable] = {}
    for name, nodes in drawn.items():
        for node in nodes:
            if node in seen:
                raise ValueError(
                    f"Component {node!r} is in parts {seen[node]!r} and "
                    f"{name!r}: a component is one part's."
                )
            seen[node] = name
    _require(
        rbd,
        [
            node
            for node, name in seen.items()
            if specs[name].get("demand_rate") is None
        ],
    )
    return drawn


def _in_series(rbd) -> bool:
    from repyability.rbd.routes import Refused

    try:
        rbd._require_series()
    except Refused:
        return False
    return True


def _every_part_needed(rbd) -> bool:
    """Whether the diagram is a series system, its sub-systems too: a system
    missing any part is down."""
    return _Apart(rbd).every_part_needed()


def require(rbd) -> None:
    """Raise unless the diagram is one the stock over echelons is worked
    out for, each component a part."""
    apart = _Apart(rbd)
    _require(apart, list(apart.components))


def _require(apart: _Apart, chosen: Sequence[Hashable]) -> None:
    """Raise unless the stock over echelons is worked out for the diagram: a
    structure worked out unless every component is needed, and the
    replacements of the ``chosen`` components those of a demand that goes on,
    with a crew always free."""
    if not apart.every_part_needed():
        for each in apart.levels():
            meshed = each.rbd._too_meshed()
            if meshed is not None:
                raise NotImplementedError(
                    "The stock over echelons takes a base's availability "
                    "from the diagram at each part's chance of a hole. "
                    f"{meshed}"
                )
    if chosen:
        for each in apart.levels():
            _crews._require_unlimited_crews(each.rbd, *_CREWS)
    for node in chosen:
        apart.replacements(node)


def _way(
    spec, what: str, kind: str, each: str
) -> Optional[Tuple[float, float]]:
    """The time and the cost of a way to have a part (its spec's
    ``{kind}_time`` and ``{kind}_cost``), or None without one; ``each`` is
    what one is called."""
    time, cost = spec.get(f"{kind}_time"), spec.get(f"{kind}_cost")
    if time is None and cost is not None:
        raise ValueError(
            f"{what} {kind}_cost is what each {each} costs: give its "
            f"{kind}_time (how long one takes) too."
        )
    if time is None:
        return None
    return (
        _number(time, f"{what} {kind}_time", 0.0),
        _number(0.0 if cost is None else cost, f"{what} {kind}_cost", 0.0),
    )


def _transfer(spec, what: str, pools) -> Optional[Tuple[float, float]]:
    """The time and the cost of a spare sent from one base of a pool to
    another."""
    way = _way(spec, what, "transfer", "transfer")
    if way is None:
        return None
    if not pools:
        raise ValueError(
            f"{what} transfer_time is how long a spare takes from one base "
            "to another: give pools, the groups of bases that send each "
            "other spares, such as pools=[['north', 'south']]."
        )
    if way[0] <= 0.0:
        raise ValueError(
            f"{what} transfer_time must be above 0, got {way[0]:g}: with "
            "none, it would not matter which base holds a spare (give a "
            "short time for one that hardly does)."
        )
    return way


def _emergencies(
    spec, what: str, depot: bool
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """The time and the cost of a part's emergency orders from outside
    and from the depot, each None where none is placed."""
    outside, nearer = (
        _way(spec, what, kind, "emergency order")
        for kind in ("emergency", "depot_emergency")
    )
    if nearer is not None and outside is None:
        raise ValueError(
            f"{what} give its 'emergency_time' beside its "
            "'depot_emergency_time': where an emergency order goes when "
            "the depot has none to send."
        )
    if nearer is not None and not depot:
        raise ValueError(
            f"{what} depot_emergency_time is for a part the depot repairs, "
            "and every base repairs all of its own (base_repair_fraction "
            "is 1): give its 'emergency_time' alone."
        )
    return outside, nearer


def _require_sooner(part: _Part, what: str, sites) -> None:
    """Raise unless a part's emergency orders, and transfers within a
    pool, take less time than each base's ordinary supply does when the
    depot has one to send."""
    ordinary = _supply.resupply(part, 0.0)
    every = range(len(sites))
    sent = [base for pool in part.pools if len(pool) > 1 for base in pool]
    for key, given, bases in (
        ("emergency_time", part.emergency, every),
        ("depot_emergency_time", part.depot_emergency, every),
        ("transfer_time", part.transfer, sent),
    ):
        for base in bases:
            site, usual = sites[base], ordinary[base]
            if given is not None and not given[0] < usual:
                raise ValueError(
                    f"{what} {key} must be less than the {usual:g} that "
                    f"base {site!r} takes to get one back on its shelf when "
                    "the depot has one to send (its repair, or its order), "
                    f"on average, got {given[0]:g}."
                )


def _price(spec, what: str) -> float:
    if "price" not in spec:
        raise ValueError(
            f"{what} give its 'price', what one spare costs (in "
            "any unit: the front's spend is in it)."
        )
    price = _number(spec["price"], f"{what} price", 0.0)
    if price <= 0.0:
        raise ValueError(f"{what} price must be above 0, got {price!r}.")
    return price


def _repairs(
    spec, what: str, sites, shop: bool = False, bases: bool = True
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """How a part is repaired: the chance that a base repairs it, and the
    mean times of a base's repair, of the depot's and of an order, as its
    spec gives them. ``shop``: the depot's own shop fails some too;
    ``bases``: a base fails any (a time that nothing takes may be left
    out)."""
    fraction = _by_base(
        spec.get("base_repair_fraction", 1.0),
        f"{what} base_repair_fraction",
        sites,
        0.0,
        1.0,
    )
    said = spec.get("base_repair_fraction", 1.0)
    said = dict(said) if isinstance(said, Mapping) else f"{said:g}"
    kept, ordered = (
        bases and bool(np.any(some))
        for some in (fraction > 0.0, fraction < 1.0)
    )
    times: List[Any] = []
    for key, needed, why in (
        ("base_repair_time", kept, "a base repairs it"),
        ("depot_repair_time", ordered or shop, "the depot repairs it"),
        ("ship_time", ordered, "a base orders it from the depot"),
    ):
        if spec.get(key) is None:
            if needed:
                raise ValueError(
                    f"{what} give its {key!r} (a mean time, in the "
                    f"models' unit), as {why} (base_repair_fraction "
                    f"is {said})."
                )
            times.append(np.zeros(len(sites)) if key in _BY_BASE else 0.0)
        elif key in _BY_BASE:
            times.append(
                _by_base(spec[key], f"{what} {key}", sites, 0.0, math.inf)
            )
        elif isinstance(spec[key], Mapping):
            raise ValueError(
                f"{what} {key} is the depot's, one number, got "
                f"{spec[key]!r}; {', '.join(_BY_BASE[:-1])} and "
                f"{_BY_BASE[-1]} may differ by base."
            )
        else:
            times.append(_number(spec[key], f"{what} {key}", 0.0))
    base, depot, ship = times
    return fraction, base, depot, ship


def _modules(spec, part: _Part, sites) -> Tuple[_Part, ...]:
    """The modules of a part: each a part of its own, named ``(part,
    module)``, whose demand is the share of the units' repairs that need
    it."""
    given = _module_specs(part.name, spec)
    if not given:
        return ()
    for key, way, said in (
        ("emergency_time", part.emergency, "emergency orders"),
        ("transfer_time", part.transfer, "spares sent from base to base"),
    ):
        if way is not None:
            raise NotImplementedError(
                f"Part {part.name!r}: {said} are not worked out for a part "
                f"with modules. Give it without its {key!r}, or without its "
                "'modules', its repair times with the wait for a module in "
                "them."
            )
    out, total = [], 0.0
    for name, module in given.items():
        what = f"Part {part.name!r}, module {name!r}:"
        if "share" not in module:
            raise ValueError(
                f"{what} give its 'share', the chance that a repair of the "
                "part changes it."
            )
        share = _number(module["share"], f"{what} share", 0.0, 1.0)
        total += share
        shop = share * _sent(part)
        out.append(
            _Part(
                (part.name, name),
                _price(module, what),
                1,
                part.demand * part.fraction * share,
                *_repairs(
                    module,
                    what,
                    sites,
                    shop > 0.0,
                    bool(np.any(part.fraction > 0.0)),
                ),
                shop_demand=shop,
            )
        )
    if total > 1.0 + 1e-9:
        raise ValueError(
            f"Part {part.name!r}: the shares of its modules come to "
            f"{total:g}, more than 1. A repair is taken to change one of "
            "them at most."
        )
    return tuple(out)


def _say_at_once(name) -> None:
    """Warn that a part's units ask for spares on the same dates."""
    warnings.warn(
        f"Part {name!r} is replaced or tested on the same dates in every "
        "system, so a base's systems ask for their spares all at once. Over "
        "several sites they are taken to ask one at a time, at the long-run "
        "rate, which holds too little for a date. spares_stock counts one "
        "site's shelf for a fleet on the same dates. Where each system has "
        "dates of its own, give the part's long-run rate as its "
        "'demand_rate'.",
        stacklevel=outside_level(),
    )


def _parts(
    rbd,
    fleets: np.ndarray,
    parts,
    sites=None,
    pools: Tuple[List[int], ...] = (),
) -> List[_Part]:
    if sites is None:
        sites = list(range(len(fleets)))
    specs = _spec(parts)
    if pools and not any(
        spec.get("transfer_time") is not None for spec in specs.values()
    ):
        raise ValueError(
            "pools are for parts with a 'transfer_time', how long a spare "
            "takes from one base of a pool to another, and none has one."
        )
    apart = _Apart(rbd)
    drawn = _drawn(apart, specs)
    out = []
    for name, spec in specs.items():
        what = f"Part {name!r}:"
        nodes = drawn[name]
        if spec.get("demand_rate") is None:
            units = [apart.replacements(node) for node in nodes]
            rate: Any = sum(map(_spares.rate, units))
            if (
                any(map(_spares._dates, units))
                and max(fleets) * len(nodes) > 1
            ):
                _say_at_once(name)
        else:
            rate = _by_base(
                spec["demand_rate"], f"{what} demand_rate", sites, 0.0
            )
        if spec.get("demand_factor") is not None:
            rate = rate * _by_base(
                spec["demand_factor"], f"{what} demand_factor", sites, 0.0
            )
        quantity = whole_number(
            spec.get("quantity", max(len(nodes), 1)), f"{what} quantity"
        )
        price = _price(spec, what)
        repairs = _repairs(spec, what, sites)
        outside, nearer = _emergencies(
            spec, what, bool(np.any(repairs[0] < 1.0))
        )
        transfer = _transfer(spec, what, pools)
        part = _Part(
            name,
            price,
            quantity,
            fleets * rate,
            *repairs,
            nodes=tuple(nodes),
            emergency=outside,
            depot_emergency=nearer,
            transfer=transfer,
            pools=() if transfer is None else pools,
        )
        _require_sooner(part, what, sites)
        out.append(part._replace(modules=_modules(spec, part, sites)))
    return out


def _limits(budget, target_availability) -> Tuple[float, float]:
    if budget is None and target_availability is None:
        raise ValueError(
            "Give a budget (the most to spend), a target_availability, "
            "or both: the front goes on until one is reached."
        )
    most = math.inf
    if budget is not None:
        most = _number(budget, "budget", 0.0)
    target = math.inf
    if target_availability is not None:
        target = (
            float(target_availability)
            if is_number(target_availability)
            else math.nan
        )
        if not 0.0 < target < 1.0:
            raise ValueError(
                "target_availability must be in (0, 1), got "
                f"{target_availability!r}."
            )
    return most, target


# -- the front ---------------------------------------------------------------


def spares_front(
    rbd,
    bases,
    parts,
    *,
    budget,
    target_availability,
    method: str,
    objective: str,
    cannibalise: bool = False,
    pools=None,
    waiting_demand: str = "full",
    spend_all: bool = False,
) -> List[SparesAllocation]:
    """See ``RepairableRBD.spares_front``. With ``spend_all`` it goes on, from
    where the front's best step costs more than what is left of the budget,
    with the best steps that do not, until none gains anything."""
    one_of("method", method, METHODS)
    one_of("objective", objective, OBJECTIVES)
    sites, fleets = _fleets(bases)
    most, target = _limits(budget, target_availability)
    given = _parts(rbd, fleets, parts, sites, _pools(pools, sites))
    drawn = None if _every_part_needed(rbd) else _Apart(rbd)
    curves, valued = _waiting(
        waiting_demand, given, method, fleets, drawn, cannibalise
    )
    needed = _gathering(rbd, curves, cannibalise)
    if objective == "auto":
        plain = drawn is None and needed is None
        objective = "backorders" if plain else "availability"
    fleet = None
    if objective == "availability":
        fleet = _Fleet(fleets, drawn, curves, needed)
        for curve in curves:
            curve.fleet = fleet
            curve._hull()
    logs = objective == "log-availability"
    if logs:
        _require_a_sum(curves, drawn, needed)
    elif (
        fleet is not None
        and len(sites) == 1
        and _why_no_sum(curves, drawn, needed) is None
        and fleet.stuck()
    ):
        # By its logarithm the front is sure to be the best, and gets past
        # a base that is never up.
        logs, fleet = True, None
    if logs:
        for curve in curves:
            # A loss of its own, whatever is held of the others.
            curve.fleet = _Fleet(
                fleets, drawn, [curve], logs=fleets / fleets.sum()
            )
            curve._hull()

    def point() -> SparesAllocation:
        return _reached(
            sites, fleets, curves, valued, method, drawn, objective, needed
        )

    def on(front: List[SparesAllocation], within: float):
        """Add the points on from the stocks reached to ``front``, by steps
        that leave the spend ``within`` that, and give the first place where
        a step past the budget was the best: how many points there were, and
        the stocks."""
        several: Optional[_Several] = None
        turned: Optional[Tuple[int, List[Tuple[Any, _Held]]]] = None
        while front[-1].availability < target:
            here = len(front), _stocks(curves)
            best = _next(curves, within)
            if several is not None and several.up <= front[-1].availability:
                several = None  # the steps of one part have passed it
            if several is None and fleet is not None and fleet.stuck():
                found = _several(curves, fleet, within, target)
                if found.gain > 0.0:
                    several = found
                    if several.spend > most:
                        turned = turned or here
            if best is not None:
                best[1].take(best[2])
            elif several is None:
                break
            if several is not None and (
                best is None or _spent(curves) >= several.spend
            ):
                # The steps of one part that cost less were points on the
                # way, and none of them is as available.
                _go(curves, several.held)
                several = None
            if fleet is not None:
                # Every part's loss is at the others' stocks: drawn again.
                for curve in curves:
                    curve._hull()
            reached = point()
            if reached.spend > most:
                return turned or here
            # By the logarithms a front's points have every base up. What is
            # left of a budget may be too little for that, and is spent on
            # those that it brings up.
            if (
                not logs
                or min(reached.base_availability.values()) > 0.0
                or (
                    math.isfinite(within)
                    and reached.availability > front[-1].availability
                )
            ):
                front.append(reached)
        return turned or (len(front), _stocks(curves))

    front = [point()]
    points, stocks = on(front, math.inf)
    if spend_all and front[-1].availability < target:
        _go(curves, stocks)
        if fleet is not None:
            for curve in curves:
                curve._hull()
        rest = front[:points]
        on(rest, most)
        # Where they part before the front's end, the front may do better.
        if fleet is None or rest[-1].availability >= front[-1].availability:
            front = rest
    return front


def _why_no_sum(curves: Sequence[_Stock], drawn, needed) -> Optional[str]:
    """Why the logarithm of a base's availability is not a sum over the
    parts, each part's the least that its count can leave, or None."""
    others = "the front by objective='availability' takes it."
    if drawn is not None:
        return (
            "objective='log-availability' is for a system that needs every "
            "part, whose availability is a product over the parts, and this "
            f"one can run without some: {others}"
        )
    if needed is not None:
        return (
            "With cannibalise=True a base's availability is not a product "
            "over the parts, which objective='log-availability' takes it "
            f"for: {others}"
        )
    for curve in curves:
        if type(curve) is not _Curve:
            return (
                f"Part {curve.part.name!r}: objective='log-availability' is "
                "sure to give the best stocks, and with modules, emergency "
                "orders, a transfer_time or a waiting_demand the best split "
                f"of a part's spares is not sure to be found: {others}"
            )
    return None


def _require_a_sum(curves: Sequence[_Stock], drawn, needed) -> None:
    """Raise unless the front by the logarithm is sure (``_why_no_sum``)."""
    reason = _why_no_sum(curves, drawn, needed)
    if reason is not None:
        raise NotImplementedError(reason)


def _waiting(
    waiting_demand, parts: Sequence[_Part], method: str, fleets, drawn, gather
) -> Tuple[List[_Stock], List[_Slowed]]:
    """Each part's curve, with the demand that goes on while systems wait;
    and where a system that waits asks for nothing, the curves by which the
    stocks chosen on the first are valued, the parts together."""
    one_of("waiting_demand", waiting_demand, WAITING_DEMANDS)
    if waiting_demand == "full":
        return [_curve(part, method) for part in parts], []
    for part in parts:
        for given, said in (
            (part.modules, "'modules'"),
            (part.emergency, "'emergency_time'"),
            (part.transfer, "'transfer_time'"),
        ):
            if given:
                raise NotImplementedError(
                    f"Part {part.name!r}: waiting_demand={waiting_demand!r} "
                    f"is not worked out for a part with {said}. Leave "
                    "waiting_demand out: the demand then goes on while a "
                    "system waits, which asks for more spares and not fewer."
                )
    if gather is True:
        raise NotImplementedError(
            f"waiting_demand={waiting_demand!r} is not worked out with "
            "cannibalise=True, which moves the parts that a system waits "
            "for to another: leave one of them out."
        )
    if waiting_demand == "system" and drawn is not None:
        raise NotImplementedError(
            "waiting_demand='system' is for a system that needs every part, "
            "and is down while it waits for any: this one can run without "
            "some. Take waiting_demand='part', where it goes on asking for "
            "the parts it does not wait for."
        )
    curves: List[_Stock] = [_Slowed(part, method, fleets) for part in parts]
    if waiting_demand == "part":
        return curves, []
    return curves, [_Slowed(part, method, fleets, True) for part in parts]


def _gathering(
    rbd, curves: Sequence[_Stock], cannibalise
) -> Optional[List[int]]:
    """How many of each part's places a system needs, for holes gathered
    by cannibalising; None without."""
    if not isinstance(cannibalise, bool):
        raise ValueError(
            f"cannibalise must be True or False, got {cannibalise!r}."
        )
    if not cannibalise:
        return None
    return _needed(rbd, [curve.part for curve in curves])


def _stock(given, names, what: str) -> Dict[Hashable, int]:
    """A site's stock of each part, checked: none of a part left out."""
    if not isinstance(given, Mapping):
        raise ValueError(
            f"{what} must be a dict of each part's spares there, got "
            f"{given!r}."
        )
    unknown = [name for name in given if name not in names]
    if unknown:
        raise ValueError(
            f"{what} names {unknown}, not among the parts ({list(names)})."
        )
    return {
        name: whole_number(given.get(name, 0), f"{what} of {name!r}", 0)
        for name in names
    }


def _valued(
    rbd,
    bases,
    parts,
    depot_stock,
    base_stock,
    method: str,
    cannibalise,
    pools,
    waiting_demand,
) -> SparesAllocation:
    """What a stock already held gives."""
    one_of("method", method, METHODS)
    sites, fleets = _fleets(bases)
    given = _parts(rbd, fleets, parts, sites, _pools(pools, sites))
    items = [item for part in given for item in (part, *part.modules)]
    names = [item.name for item in items]
    at_depot = _stock(
        {} if depot_stock is None else depot_stock, names, "depot_stock"
    )
    shelves = {} if base_stock is None else base_stock
    if not isinstance(shelves, Mapping) or set(shelves) - set(sites):
        raise ValueError(
            "base_stock must be a dict of each base's stock, {base: {part: "
            f"spares}}}}, for the bases {sites}, got {base_stock!r}."
        )
    at_base = {
        site: _stock(shelves.get(site, {}), names, f"base_stock at {site!r}")
        for site in sites
    }
    for item in items:
        if at_depot[item.name] and _depot(item).demand <= 0.0:
            raise ValueError(
                f"depot_stock holds {at_depot[item.name]} of part "
                f"{item.name!r}, and the depot sends them none: every "
                "base repairs its own (base_repair_fraction is 1), or "
                "none fails (demand_rate is 0)."
            )
    stocks = {
        name: _Held(
            math.nan,
            at_depot[name],
            tuple(at_base[site][name] for site in sites),
        )
        for name in names
    }
    drawn = None if _every_part_needed(rbd) else _Apart(rbd)
    curves, valued = _waiting(
        waiting_demand, given, method, fleets, drawn, cannibalise
    )
    for curve in curves:
        curve.hold(stocks)
    needed = _gathering(rbd, curves, cannibalise)
    return _reached(
        sites, fleets, curves, valued, method, drawn, "given", needed
    )


def spares_allocation(
    rbd,
    bases,
    parts,
    *,
    budget,
    target_availability,
    method: str,
    objective: str,
    depot_stock=None,
    base_stock=None,
    cannibalise: bool = False,
    pools=None,
    waiting_demand: str = "full",
) -> SparesAllocation:
    """See ``RepairableRBD.spares_allocation``."""
    if depot_stock is not None or base_stock is not None:
        if budget is not None or target_availability is not None:
            raise ValueError(
                "Give the stock held (depot_stock, base_stock) for what it "
                "gives, or a target_availability or budget for one to be "
                "chosen, not both."
            )
        return _valued(
            rbd,
            bases,
            parts,
            depot_stock,
            base_stock,
            method,
            cannibalise,
            pools,
            waiting_demand,
        )
    front = spares_front(
        rbd,
        bases,
        parts,
        budget=budget,
        target_availability=target_availability,
        method=method,
        objective=objective,
        cannibalise=cannibalise,
        pools=pools,
        waiting_demand=waiting_demand,
        spend_all=True,
    )
    chosen = front[-1]
    if (
        target_availability is not None
        and chosen.availability < target_availability
    ):
        raise ValueError(
            f"No stock found within the budget of {budget!r} "
            f"reaches an availability of {target_availability!r}: the "
            f"best within it gives {chosen.availability:.6g} for "
            f"{chosen.spend:g}. Raise the budget, or lower the target "
            "(spares_front gives every point within the budget)."
        )
    return chosen


__all__: List[Any] = []
