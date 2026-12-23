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
- a base's availability is the diagram's chance of working (``_up``).
  A place the system needs is taken on its own, as the textbook takes
  it: where every part is needed, the product over parts of ``(1 - EBO
  / P)^Z``. A part's places that stand in for each other are taken
  together (``_together``): the base's ``min(B, P)`` holes are in places
  drawn evenly from the ``P``, so a set of ``j`` places is empty with
  chance ``E[B (B - 1) ... (B - j + 1)] / (P (P - 1) ... (P - j + 1))``,
  not ``(EBO / P)^j`` (``_holes``, a pair's both with ``E[B (B - 1)] /
  (P (P - 1))``): backorders vary more than their mean says, and two
  holes at once are likelier for it.

A base's repair fraction, repair time and ship time may each be its own
(``_Part`` keeps them per base).

A part with emergency orders has no backorders of this kind: a base with
none on its shelf is sent one, and how long its systems wait depends on
the other bases' stock (``_supply.met``, ``_Joint``).

The front (``spares_front``) is the textbook's marginal analysis: for
each part, the least loss of each count held in all (``_counts``), the
lower convex hull of those (``_Curve``), and the parts' hull steps taken
in the order of loss removed per unit of spend. The loss is the bases'
expected backorders (``objective="backorders"``, a part's own whatever
the others hold) or the fleet availability the part's holes cost
(``"availability"``, ``_Fleet.losses``, which changes with the other
parts' stocks, so each part's hull is drawn again from the count it has
reached after every step).
"""

import math
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd import _crews, _spares, _supply
from repyability.rbd.results import SparesAllocation
from repyability.utils.checks import is_number, one_of, whole_number

#: The methods: the pipeline's distribution at a base.
METHODS = ("vari-metric", "metric")
#: A pipeline's distribution is kept to a tail of ``_TAIL``.
_TAIL = 1e-18
#: What the front removes per unit of spend.
OBJECTIVES = ("auto", "backorders", "availability")
#: An availability's rounding: a loss of availability within it is none.
_NOISE = 8.0 * float(np.finfo(float).eps)
#: The most of a part's places in a system taken together: the chance of
#: working given each number of holes among them comes from as many values
#: of the diagram, through a matrix whose condition number grows about
#: 2.6-fold a place (3.6e6 at 16), so an availability is within 1e-9.
MOST_TOGETHER = 16
#: The spec's keys that may differ by base.
_BY_BASE = ("base_repair_fraction", "base_repair_time", "ship_time")
#: What a part's spec may hold.
_KEYS = (
    "price",
    "demand_rate",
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
)
#: What the crews' refusal says (as ``_spares._STOCK_CREWS``).
_CREWS = (
    "the spares' demand assumes",
    "the stock over echelons has no simulation to fall back on; the "
    "diagram without the limit (repair_crews=None) gives it when a crew "
    "is always free, or give each part's demand_rate.",
)


class _Part(NamedTuple):
    """A part: its price, how many a system has, each base's demand per
    unit time, the chance a failure is repaired at each base, the mean
    times of each base's repair, of a depot repair and of each base's
    order from the depot, the diagram's components it is (none: a part
    every system needs), and the time and the cost of an emergency order
    from outside and of one from the depot (None: none is placed)."""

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


# -- the model ---------------------------------------------------------------


def _pipeline(mean: float, variance: float) -> np.ndarray:
    """The chance that more than ``0, 1, 2, ...`` parts are in a pipeline
    of that mean and variance, to a tail of ``_TAIL``: a negative
    binomial's, or a Poisson's when the variance is the mean."""
    from scipy import stats

    if mean <= 0.0:
        return np.zeros(1)
    if variance <= mean * (1.0 + 1e-12):
        law = stats.poisson(mean)
    else:
        p = mean / variance
        law = stats.nbinom(mean * p / (1.0 - p), p)
    size = 16
    while True:
        more = law.sf(np.arange(size))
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


def _depot(part: _Part) -> _Depot:
    if np.all(part.fraction == part.fraction[0]):
        # One fraction for every base: the fleet's demand times it.
        demand = float(part.demand.sum()) * (1.0 - float(part.fraction[0]))
    else:
        demand = float((part.demand * (1.0 - part.fraction)).sum())
    pipeline = demand * part.depot_time
    return _Depot(demand, *_backorders(_pipeline(pipeline, pipeline)))


def _base_pipeline(
    part: _Part, depot: _Depot, base: int, depot_stock: int, method: str
) -> Tuple[float, float]:
    """The mean and variance of a base's pipeline of a part with
    ``depot_stock`` held at the depot: its own repairs, and its orders
    from the depot, each delayed by the depot's backorders. METRIC's
    variance is the mean (a Poisson pipeline)."""
    demand = float(part.demand[base])
    fraction = float(part.fraction[base])
    own = demand * (
        fraction * float(part.base_time[base])
        + (1.0 - fraction) * float(part.ship_time[base])
    )
    if depot.demand <= 0.0:
        return own, own
    share = demand * (1.0 - fraction) / depot.demand
    owed = _at(depot.mean, depot_stock)
    mean = own + share * owed
    if method == "metric":
        return mean, mean
    spread = _at(depot.variance, depot_stock)
    return mean, own + share * (1.0 - share) * owed + share**2 * spread


def _base_pipelines(
    part: _Part, depot: _Depot, depot_stock: int, method: str
) -> List[np.ndarray]:
    """Each base's pipeline of a part with ``depot_stock`` at the depot:
    the chance that more than ``0, 1, ...`` are in it."""
    return [
        _pipeline(*_base_pipeline(part, depot, base, depot_stock, method))
        for base in range(len(part.demand))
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


class _Law(NamedTuple):
    """A part's places taken together at a base: the components, how
    many places each is, and the chance of each number of holes among
    them all (a row, or a row for each stock)."""

    nodes: Tuple[Hashable, ...]
    each: int
    holes: np.ndarray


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


def _counts(
    losses: Callable[[int], List[np.ndarray]], bases: int, most: int
) -> List[_Held]:
    """The least loss of ``0, 1, ..., most`` of a part held in all, and
    the split that gives each; ``losses(depot_stock)`` is each base's
    loss at each stock of its own. For a depot stock the bases' spares
    go in the order of the loss each removes, which is the best split
    among them where a base's loss is convex in its stock (its
    backorders are; the availability its holes cost is where the system
    needs the part, and need not be where several of it stand in for
    each other); the least over the depot stocks is the best of all."""
    best: List[Optional[_Held]] = [None] * (most + 1)
    for depot_stock in range(most + 1):
        room = most - depot_stock
        owed = losses(depot_stock)
        steps = sorted(
            (
                (_at(owed[base], s) - _at(owed[base], s + 1), base)
                for base in range(bases)
                for s in range(room)
            ),
            key=lambda step: -step[0],
        )
        held = [0] * bases
        for added in range(room + 1):
            count = depot_stock + added
            # Summed afresh, so that no loss left is exactly 0.
            loss = math.fsum(_at(o, s) for o, s in zip(owed, held))
            found = best[count]
            if found is None or loss < found.loss:
                best[count] = _Held(loss, depot_stock, tuple(held))
            if added < room:
                held[steps[added][1]] += 1
    return [held for held in best if held is not None]


def _counts_jointly(
    loss: Callable[[int, Tuple[int, ...]], float], bases: int, most: int
) -> List[_Held]:
    """As ``_counts``, for a part whose loss at one base depends on what
    the others hold, ``loss(depot_stock, base_stocks)`` in all: for each
    depot stock, one spare at a time to the base where it leaves the
    least."""
    best: List[Optional[_Held]] = [None] * (most + 1)
    for depot_stock in range(most + 1):
        held = (0,) * bases
        left = loss(depot_stock, held)
        for count in range(depot_stock, most + 1):
            found = best[count]
            if found is None or left < found.loss:
                best[count] = _Held(left, depot_stock, held)
            if count < most:
                tried = [
                    held[:base] + (held[base] + 1,) + held[base + 1 :]
                    for base in range(bases)
                ]
                after = [loss(depot_stock, stocks) for stocks in tried]
                least = after.index(min(after))
                held, left = tried[least], after[least]
    return [held for held in best if held is not None]


class _Curve:
    """A part's efficient counts: the lower convex hull of its least
    loss against the count held. Counts are worked out as far as asked
    (``most``, doubled as needed); a step of the hull is given once no
    count further on can change it: a loss is never negative, so none
    can lie below the step's line where that has reached zero.

    The loss is the bases' backorders, or with a ``fleet`` the
    availability the part's holes cost at the other parts' stocks: the
    hull is then drawn from the count reached (``_hull``, again whenever
    another part's stock changes).

    With a stock ``given`` it stays there, and no hull is drawn."""

    def __init__(
        self, part: _Part, method: str, given: Optional[_Held] = None
    ):
        self.part = part
        self.method = method
        self.depot = _depot(part)
        self.fleet: Optional["_Fleet"] = None
        self._more: Dict[int, List[np.ndarray]] = {}
        self._owed: Dict[int, List[np.ndarray]] = {}
        self._holes: Dict[Tuple[int, int], np.ndarray] = {}
        self._joint: Optional[Tuple[Hashable, ...]] = None
        self.most = 8
        self.at = 0
        if given is None:
            self._hull()
        else:
            self.counts = [given]

    def more(self, depot_stock: int) -> List[np.ndarray]:
        """Each base's pipeline: the chance of more than ``0, 1, ...``."""
        if depot_stock not in self._more:
            self._more[depot_stock] = _base_pipelines(
                self.part, self.depot, depot_stock, self.method
            )
        return self._more[depot_stock]

    def owed(self, depot_stock: int) -> List[np.ndarray]:
        """Each base's expected backorders at each stock of its own."""
        if depot_stock not in self._owed:
            self._owed[depot_stock] = [
                _backorders(more)[0] for more in self.more(depot_stock)
            ]
        return self._owed[depot_stock]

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

    def _losses(self, depot_stock: int) -> List[np.ndarray]:
        if self.fleet is None:
            return self.owed(depot_stock)
        return self.fleet.losses(self, depot_stock)

    def _split(self) -> List[_Held]:
        """The best split of each count up to ``most``."""
        return _counts(self._losses, len(self.part.demand), self.most)

    def _hull(self) -> None:
        self.counts = self._split()
        start = 0 if self.fleet is None else self.at
        hull = [start]
        for count in range(start + 1, self.most + 1):
            while len(hull) > 1 and self._above(hull[-2], hull[-1], count):
                hull.pop()
            hull.append(count)
        self.hull = hull

    def _above(self, a: int, b: int, c: int) -> bool:
        """Whether count ``b`` lies above the line from ``a`` to ``c``."""
        owed = [self.counts[k].loss for k in (a, b, c)]
        return (owed[1] - owed[0]) * (c - a) > (owed[2] - owed[0]) * (b - a)

    def held(self) -> _Held:
        """The stock at the count reached."""
        return self.counts[self.at]

    def short(self, base: int) -> float:
        """A base's expected backorders at the stock reached."""
        held = self.held()
        return _at(self.owed(held.depot)[base], held.bases[base])

    def at_depot(self) -> Tuple[float, float]:
        """What the depot owes at the stock reached, and how long a
        base's order waits there, on average."""
        owed = _at(self.depot.mean, self.held().depot)
        demand = self.depot.demand
        return owed, owed / demand if demand > 0.0 else 0.0

    def step(self) -> Optional[Tuple[float, int]]:
        """The next step of the hull from the count reached: the loss it
        removes per part added, and the count it leads to; None when no
        loss is left to remove."""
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
                    return slope, then
            self.most *= 2
            self._hull()

    def take(self, count: int) -> None:
        self.at = count


class _Joint(_Curve):
    """The curve of a part whose bases' waits depend on one another's
    stock (``_supply.met``)."""

    def __init__(
        self, part: _Part, method: str, given: Optional[_Held] = None
    ):
        self._met: Dict[Tuple[int, Tuple[int, ...]], _supply.Met] = {}
        super().__init__(part, method, given)

    def met(self, held: Optional[_Held] = None) -> _supply.Met:
        """How the part's demands are met, by default at the stock
        reached."""
        _, depot, bases = self.held() if held is None else held
        if (depot, bases) not in self._met:
            self._met[depot, bases] = _supply.met(self.part, depot, bases)
        return self._met[depot, bases]

    def _split(self) -> List[_Held]:
        return _counts_jointly(self._loss, len(self.part.demand), self.most)

    def _loss(self, depot_stock: int, stocks: Tuple[int, ...]) -> float:
        met = self.met(_Held(math.nan, depot_stock, stocks))
        if self.fleet is None:
            return math.fsum(met.short)
        return self.fleet.lost(self, met)

    def short(self, base: int) -> float:
        return float(self.met().short[base])

    def at_depot(self) -> Tuple[float, float]:
        met = self.met()
        return met.owed, met.wait

    def law(self, drawn, fleets, base, depot_stock=None) -> Optional[_Law]:
        law = self.law_of(drawn, fleets, base, self.met())
        return law and law._replace(holes=law.holes[0])

    def law_of(self, drawn, fleets, base, met) -> Optional[_Law]:
        """As ``law``, with the demands met as ``met`` has them: a row,
        and one for none waited for."""
        if self._joint is None:
            self._joint = _together(drawn, self.part)
        if not self._joint:
            return None
        each = self.part.quantity // len(self.part.nodes)
        waiting = _pipeline(float(met.short[base]), float(met.spread[base]))
        holes = _holes(
            waiting,
            int(fleets[base]) * self.part.quantity,
            each * len(self._joint),
        )
        return _Law(self._joint, each, holes[[0, -1]])


def _curve(part: _Part, method: str, given: Optional[_Held] = None) -> _Curve:
    """A part's curve, or with a stock ``given``, that stock's."""
    kind = _Curve if part.emergency is None else _Joint
    return kind(part, method, given)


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


class _Fleet:
    """The availability a part's holes cost: the bases' systems, the
    diagram (None: every part needed) and every part's curve."""

    def __init__(self, fleets: np.ndarray, drawn, curves: Sequence[_Curve]):
        self.fleets = fleets
        self.drawn = drawn
        self.curves = curves
        self.parts = [curve.part for curve in curves]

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
            )
            for base, owed in enumerate(curve.owed(depot_stock))
        ]

    def lost(self, curve: _Joint, met: _supply.Met) -> float:
        """The same over every base, for a part whose demands are met as
        ``met`` has them."""
        return math.fsum(
            self._lost(
                curve,
                base,
                met.short[[base]],
                curve.law_of(self.drawn, self.fleets, base, met),
            )[0]
            for base in range(len(self.fleets))
        )

    def _lost(
        self, curve: _Curve, base: int, owed: np.ndarray, law: Optional[_Law]
    ) -> np.ndarray:
        """A base's share of the fleet availability lost with each of
        ``owed`` of a part waited for there (``law``: the holes among its
        places that stand in for each other, a row for each and a last one
        for none): the availability with none, less that with each."""
        working = [
            _working(
                other.part,
                base,
                self.fleets,
                np.append(owed, 0.0) if other is curve else other.short(base),
            )
            for other in self.curves
        ]
        laws = [
            (
                law
                if other is curve
                else other.law(self.drawn, self.fleets, base)
            )
            for other in self.curves
        ]
        up = np.broadcast_to(
            _up(self.drawn, self.parts, working, laws), (len(owed) + 1,)
        )
        lost = self.fleets[base] / self.fleets.sum() * (up[-1] - up[:-1])
        return np.where(lost > _NOISE, lost, 0.0)


def _allocation(
    sites: Sequence[Hashable],
    fleets: np.ndarray,
    curves: Sequence[_Curve],
    method: str,
    drawn=None,
    objective: str = "backorders",
) -> SparesAllocation:
    """The result for the stock each part's curve has reached."""
    spend = 0.0
    depot_stock: Dict[Hashable, int] = {}
    depot_backorders: Dict[Hashable, float] = {}
    depot_delay: Dict[Hashable, float] = {}
    stock: Dict[Hashable, Dict[Hashable, int]] = {site: {} for site in sites}
    owed: Dict[Hashable, Dict[Hashable, float]] = {site: {} for site in sites}
    working: List[List[float]] = [[] for _ in sites]
    laws: List[List[Optional[_Law]]] = [[] for _ in sites]
    met_from: Dict[Hashable, Dict[Hashable, Dict[str, float]]] = {
        site: {} for site in sites
    }
    emergencies: Dict[Hashable, Dict[Hashable, float]] = {
        site: {} for site in sites
    }
    supply_cost = 0.0
    for curve in curves:
        part, held = curve.part, curve.held()
        spend += part.price * (held.depot + sum(held.bases))
        depot_stock[part.name] = held.depot
        depot_backorders[part.name], depot_delay[part.name] = curve.at_depot()
        if isinstance(curve, _Joint):
            met = curve.met()
            supply_cost += _supply_cost(part, met)
            for j, site in enumerate(sites):
                met_from[site][part.name] = {
                    "shelf": float(met.shelf[j]),
                    "depot": float(met.depot[j]),
                    "outside": float(met.outside[j]),
                }
                emergencies[site][part.name] = float(
                    part.demand[j] * (met.depot[j] + met.outside[j])
                )
        for j, site in enumerate(sites):
            stock[site][part.name] = held.bases[j]
            short = curve.short(j)
            owed[site][part.name] = short
            working[j].append(_working(part, j, fleets, short))
            laws[j].append(curve.law(drawn, fleets, j))
    parts = [curve.part for curve in curves]
    up = np.array(
        [
            float(np.ravel(_up(drawn, parts, each, law))[0])
            for each, law in zip(working, laws)
        ]
    )
    return SparesAllocation(
        spend=spend,
        availability=float(fleets @ up / fleets.sum()),
        backorders=float(sum(sum(o.values()) for o in owed.values())),
        depot_stock=depot_stock,
        base_stock=stock,
        base_availability={site: float(a) for site, a in zip(sites, up)},
        base_backorders=owed,
        depot_backorders=depot_backorders,
        depot_delay=depot_delay,
        method=method,
        objective=objective,
        models={
            curve.part.name: (
                "emergency orders" if isinstance(curve, _Joint) else method
            )
            for curve in curves
        },
        met_from=met_from,
        emergency_rate=emergencies,
        supply_cost_rate=supply_cost,
    )


def _supply_cost(part: _Part, met: _supply.Met) -> float:
    """What a part's emergency orders cost per unit of time."""
    return math.fsum(
        cost * float(part.demand @ share)
        for (_, cost), share in (
            (part.emergency or (0.0, 0.0), met.outside),
            (part.depot_emergency or (0.0, 0.0), met.depot),
        )
    )


# -- the inputs --------------------------------------------------------------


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


def _spec(parts) -> Dict[Hashable, Mapping]:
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
        unknown = [key for key in spec if key not in _KEYS]
        if unknown:
            raise ValueError(
                f"The spec of part {name!r} has unknown keys {unknown}: "
                f"it takes {', '.join(map(repr, _KEYS))}."
            )
    return dict(parts)


def _by_base(value, name: str, sites, low: float, high: float) -> np.ndarray:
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


def _nodes(rbd, name, spec) -> List[Hashable]:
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
        if node not in rbd.components:
            raise ValueError(
                f"Part {name!r}: {node!r} is not a component of the "
                "diagram. Name the part's components with its 'nodes', "
                "or give its 'demand_rate' (failures per system per "
                "unit time)."
            )
    return nodes


def _every_part_needed(rbd) -> bool:
    """Whether the diagram is a series system: a system missing any part
    is down."""
    from repyability.rbd.routes import Refused

    try:
        rbd._require_series()
    except Refused:
        return False
    return True


def require(rbd, nodes: Optional[Sequence[Hashable]] = None) -> None:
    """Raise unless the diagram is one the stock over echelons is worked
    out for: no sub-system, a structure worked out unless every
    component is needed, and the replacements of ``nodes`` (by default
    every component's) those of a demand that goes on, with a crew
    always free."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            raise NotImplementedError(
                f"Node {node!r} is a sub-system, whose parts are not "
                "weighed over echelons yet: draw its components in the "
                "diagram itself."
            )
    if not _every_part_needed(rbd):
        meshed = rbd._too_meshed()
        if meshed is not None:
            raise NotImplementedError(
                "The stock over echelons takes a base's availability "
                f"from the diagram at each part's chance of a hole. {meshed}"
            )
    chosen = list(rbd.components) if nodes is None else list(nodes)
    if chosen:
        _crews._require_unlimited_crews(rbd, *_CREWS)
    for node in chosen:
        _spares._replacements(rbd, node, True)


def _emergencies(
    spec, what: str, depot: bool
) -> Tuple[Optional[Tuple[float, float]], ...]:
    """The time and the cost of a part's emergency orders from outside
    and from the depot, each None where none is placed."""
    out = []
    for prefix in ("", "depot_"):
        time, cost = (
            spec.get(f"{prefix}emergency_{key}") for key in ("time", "cost")
        )
        if time is None and cost is not None:
            raise ValueError(
                f"{what} {prefix}emergency_cost is what each emergency "
                f"order costs: give its {prefix}emergency_time (how long "
                "one takes) too."
            )
        out.append(
            None
            if time is None
            else (
                _number(time, f"{what} {prefix}emergency_time", 0.0),
                _number(
                    0.0 if cost is None else cost,
                    f"{what} {prefix}emergency_cost",
                    0.0,
                ),
            )
        )
    outside, nearer = out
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
    return tuple(out)


def _require_sooner(part: _Part, what: str, sites) -> None:
    """Raise unless a part's emergency orders take less time than each
    base's ordinary supply does when the depot has one to send."""
    ordinary = _supply.resupply(part, 0.0)
    for key, given in (
        ("emergency_time", part.emergency),
        ("depot_emergency_time", part.depot_emergency),
    ):
        for site, usual in zip(sites, ordinary):
            if given is not None and not given[0] < usual:
                raise ValueError(
                    f"{what} {key} must be less than the {usual:g} that "
                    f"base {site!r} takes to get one back on its shelf when "
                    "the depot has one to send (its repair, or its order), "
                    f"on average, got {given[0]:g}."
                )


def _parts(rbd, fleets: np.ndarray, parts, sites=None) -> List[_Part]:
    if sites is None:
        sites = list(range(len(fleets)))
    specs = _spec(parts)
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
    require(
        rbd,
        [
            node
            for node, name in seen.items()
            if specs[name].get("demand_rate") is None
        ],
    )
    out = []
    for name, spec in specs.items():
        what = f"Part {name!r}:"
        nodes = drawn[name]
        if spec.get("demand_rate") is None:
            rate = sum(
                _spares.rate(_spares._replacements(rbd, node, True))
                for node in nodes
            )
        else:
            rate = _number(spec["demand_rate"], f"{what} demand_rate", 0.0)
        quantity = whole_number(
            spec.get("quantity", max(len(nodes), 1)), f"{what} quantity"
        )
        if "price" not in spec:
            raise ValueError(
                f"{what} give its 'price', what one spare costs (in "
                "any unit: the front's spend is in it)."
            )
        price = _number(spec["price"], f"{what} price", 0.0)
        if price <= 0.0:
            raise ValueError(f"{what} price must be above 0, got {price!r}.")
        fraction = _by_base(
            spec.get("base_repair_fraction", 1.0),
            f"{what} base_repair_fraction",
            sites,
            0.0,
            1.0,
        )
        said = spec.get("base_repair_fraction", 1.0)
        said = dict(said) if isinstance(said, Mapping) else f"{said:g}"
        times: Dict[str, Any] = {}
        for key, needed, why in (
            ("base_repair_time", np.any(fraction > 0.0), "a base repairs it"),
            (
                "depot_repair_time",
                np.any(fraction < 1.0),
                "the depot repairs it",
            ),
            (
                "ship_time",
                np.any(fraction < 1.0),
                "a base orders it from the depot",
            ),
        ):
            if spec.get(key) is None:
                if needed:
                    raise ValueError(
                        f"{what} give its {key!r} (a mean time, in the "
                        f"models' unit), as {why} (base_repair_fraction "
                        f"is {said})."
                    )
                times[key] = np.zeros(len(sites)) if key in _BY_BASE else 0.0
            elif key in _BY_BASE:
                times[key] = _by_base(
                    spec[key], f"{what} {key}", sites, 0.0, math.inf
                )
            elif isinstance(spec[key], Mapping):
                raise ValueError(
                    f"{what} {key} is the depot's, one number, got "
                    f"{spec[key]!r}; base_repair_fraction, "
                    "base_repair_time and ship_time may differ by base."
                )
            else:
                times[key] = _number(spec[key], f"{what} {key}", 0.0)
        part = _Part(
            name,
            price,
            quantity,
            fleets * rate,
            fraction,
            times["base_repair_time"],
            times["depot_repair_time"],
            times["ship_time"],
            tuple(nodes),
            *_emergencies(spec, what, bool(np.any(fraction < 1.0))),
        )
        _require_sooner(part, what, sites)
        out.append(part)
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
) -> List[SparesAllocation]:
    """See ``RepairableRBD.spares_front``."""
    one_of("method", method, METHODS)
    one_of("objective", objective, OBJECTIVES)
    sites, fleets = _fleets(bases)
    most, target = _limits(budget, target_availability)
    curves = [
        _curve(part, method) for part in _parts(rbd, fleets, parts, sites)
    ]
    drawn = None if _every_part_needed(rbd) else rbd
    if objective == "auto":
        objective = "backorders" if drawn is None else "availability"
    fleet = None
    if objective == "availability":
        fleet = _Fleet(fleets, drawn, curves)
        for curve in curves:
            curve.fleet = fleet
            curve._hull()

    def point() -> SparesAllocation:
        return _allocation(sites, fleets, curves, method, drawn, objective)

    front = [point()]
    while front[-1].availability < target:
        best: Optional[Tuple[float, _Curve, int]] = None
        for curve in curves:
            step = curve.step()
            if step is not None:
                gain = step[0] / curve.part.price
                if best is None or gain > best[0]:
                    best = (gain, curve, step[1])
        if best is None:
            _require_a_step(front[-1], objective)
            break
        _, curve, count = best
        before = curve.at
        curve.take(count)
        if fleet is not None:
            # Every part's loss is at the others' stocks: drawn again.
            for other in curves:
                other._hull()
        reached = point()
        if reached.spend > most:
            curve.take(before)
            break
        front.append(reached)
    return front


def _require_a_step(point: SparesAllocation, objective: str) -> None:
    """Raise if the front by availability has ended at a base that is
    never up: with two parts each owed more than the base has places, no
    one part's spares raise its availability, so no step is found."""
    stuck = [base for base, up in point.base_availability.items() if up <= 0.0]
    if objective == "availability" and stuck:
        raise ValueError(
            f"At base {stuck[0]!r} more than one part is owed in every "
            "place it has (the demand in a resupply time is more than "
            "the base's systems hold), so no one part's spares raise its "
            "availability and the front by availability ends at "
            f"{point.spend:g}: objective='backorders' gives the front "
            "by the backorders removed."
        )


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
    rbd, bases, parts, depot_stock, base_stock, method: str
) -> SparesAllocation:
    """What a stock already held gives."""
    one_of("method", method, METHODS)
    sites, fleets = _fleets(bases)
    held = _parts(rbd, fleets, parts, sites)
    names = [part.name for part in held]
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
    for part in held:
        if at_depot[part.name] and not np.any(part.fraction < 1.0):
            raise ValueError(
                f"depot_stock holds {at_depot[part.name]} of part "
                f"{part.name!r}, which the bases repair themselves "
                "(base_repair_fraction is 1): the depot sends them none."
            )
    curves = [
        _curve(
            part,
            method,
            _Held(
                math.nan,
                at_depot[part.name],
                tuple(at_base[site][part.name] for site in sites),
            ),
        )
        for part in held
    ]
    drawn = None if _every_part_needed(rbd) else rbd
    return _allocation(sites, fleets, curves, method, drawn, "given")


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
) -> SparesAllocation:
    """See ``RepairableRBD.spares_allocation``."""
    if depot_stock is not None or base_stock is not None:
        if budget is not None or target_availability is not None:
            raise ValueError(
                "Give the stock held (depot_stock, base_stock) for what it "
                "gives, or a target_availability or budget for one to be "
                "chosen, not both."
            )
        return _valued(rbd, bases, parts, depot_stock, base_stock, method)
    front = spares_front(
        rbd,
        bases,
        parts,
        budget=budget,
        target_availability=target_availability,
        method=method,
        objective=objective,
    )
    chosen = front[-1]
    if (
        target_availability is not None
        and chosen.availability < target_availability
    ):
        raise ValueError(
            f"No stock on the front within the budget of {budget!r} "
            f"reaches an availability of {target_availability!r}: the "
            f"best within it gives {chosen.availability:.6g} for "
            f"{chosen.spend:g}. Raise the budget, or lower the target "
            "(spares_front gives every point within the budget)."
        )
    return chosen


__all__: List[Any] = []
