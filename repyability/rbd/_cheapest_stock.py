"""The stock of a part and its modules that costs the least with the
waiting it leaves, a price put on that (``_repair_levels``).

The front's marginal analysis (``_echelons._Family``) is near the least
and not proven it: a module more may pay only with a unit fewer beside
it. Here every stock is weighed, most of them many at a time. A *box* is
all the stocks from one to another, and the box that may hold the
cheapest is halved until it is one stock (``_least``). Once the depot's
stock is given, what a base holds matters to no other, so the boxes are
of the depot's stocks, and each base's best beside them comes from a
search of its own over the modules it holds (``_Search``).

What a box costs at least comes from pipelines that owe no more than any
in it does. A pipeline (``_echelons._pipeline``) is a Poisson number
whose mean is itself drawn from a gamma, so what it owes

- rises with its *scale* (its variance over its mean, less 1) at one
  mean, as the gamma then varies more; and
- rises with its mean at one scale, by at least ``d P(X >= s)`` for a mean
  ``d`` more with ``s`` held: it is then that pipeline and another of mean
  ``d`` beside it, each of whose units is owed where the ``s`` are out.

So a box is no cheaper than with the least mean in it, at a scale of the
least that a variance in it is over its mean divided by the greatest
mean. For one stock that is its own pipeline.
"""

import heapq
import math
import operator
from typing import Callable, List, NamedTuple, Sequence, Tuple

import numpy as np

from repyability.rbd import _echelons

#: So many of each of some things.
_Counts = Tuple[int, ...]


def _least(
    prices: Sequence[float],
    most: Sequence[int],
    beside: Callable[[_Counts, _Counts], Tuple[float, float]],
) -> Tuple[float, _Counts]:
    """The least that so many of some things cost, up to ``most`` of each,
    at their ``prices`` and with what comes beside that; and how many.

    ``beside(low, high)``, of all the counts between those two, gives two
    numbers: no more than what comes beside the price of any of them, and
    no more than that with the price of what it has over ``low``. Of one
    count, both are what comes beside its price.

    Branch and bound, the box with the lowest bound always the next to be
    halved, along the thing whose counts in it differ by the most money.
    A half's own bound is worked out when its turn comes; until then the
    whole's stands for it."""

    def price(counts: _Counts) -> float:
        return math.fsum(map(operator.mul, prices, counts))

    # What a box costs at least, whether that is its own bound, its ends,
    # and the least that comes beside the price of any in it.
    boxes: List[Tuple[float, bool, _Counts, _Counts, float]] = [
        (0.0, False, (0,) * len(prices), tuple(most), 0.0)
    ]
    while True:
        least, own, low, high, alone = heapq.heappop(boxes)
        if not own:
            alone, above = beside(low, high)
            least = max(least, price(low) + above)
            heapq.heappush(boxes, (least, True, low, high, alone))
            continue
        if low == high:
            return least, low
        widths = [(p * (b - a), b - a) for p, a, b in zip(prices, low, high)]
        at = widths.index(max(widths))
        middle = (low[at] + high[at]) // 2
        for first, last in ((low[at], middle), (middle + 1, high[at])):
            a = (*low[:at], first, *low[at + 1 :])
            b = (*high[:at], last, *high[at + 1 :])
            bound = max(least, price(a) + alone)
            heapq.heappush(boxes, (bound, False, a, b, alone))


def _shortest(mean: float, variance: float, longest: float) -> np.ndarray:
    """A pipeline that owes no more than any whose mean is from ``mean`` to
    ``longest`` and whose variance is over it by at least as much as
    ``variance`` is over ``mean``."""
    scale = (variance - mean) / longest if longest > 0.0 else 0.0
    return _echelons._pipeline(mean, mean * (1.0 + scale))


def _waits(owed: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """What a base owes of a module at each stock of the depot's (a row
    each) and of its own, up to one that leaves none owed whatever the
    depot's: the mean, and how much the variance is over it."""
    size = 1 + max(int(np.count_nonzero(mean)) for mean, _ in owed)
    out = np.zeros((2, len(owed), size))
    for row, (mean, variance) in enumerate(owed):
        mean, variance = mean[:size], variance[:size]
        out[:, row, : len(mean)] = mean, variance - mean
    return out


class _Owed(NamedTuple):
    """The units that the depot owes, over a box of its stocks: no fewer
    than ``least`` on average, their variance over that by no more than
    any is over its own, and no more than ``most``."""

    least: float
    variance: float
    most: float


class _Search:
    """The cheapest stock of a part and its modules (``family``, both's
    curves), a unit always waited for costing ``worth``. A stock of the
    depot's, or a corner of a box of them, is so many units and so many
    of each module."""

    def __init__(self, family: _echelons._Family, worth: float):
        part, curves = family.part, family.modules
        self.method, self.worth = family.method, worth
        self.prices = [part.price, *(curve.part.price for curve in curves)]
        depot = _echelons._depot(part, family.method)
        self.repair = depot.demand * part.depot_time
        self.own = [
            _echelons._own_and_share(part, depot, base)
            for base in range(len(part.demand))
        ]
        most = [int(np.count_nonzero(curve.depot.mean)) for curve in curves]
        #: The units that wait for each module in the depot's shop, at each
        #: of its stocks there: their mean, how much their variance is over
        #: it, and the scale of the depot's pipeline with them alone. With
        #: every module's, that is no more than the sum of those.
        self.shop = []
        self.waits = []
        for curve, count in zip(curves, most):
            rows = []
            for held in range(count + 1):
                waits = curve.shop_waits(held)
                mean, variance = self._in_shop([waits])
                scale = variance / mean - 1.0 if mean > 0.0 else 0.0
                rows.append((waits[0], waits[1] - waits[0], scale))
            self.shop.append(np.array(rows))
            each = [curve.backorders(held) for held in range(count + 1)]
            self.waits.append([_waits(bases) for bases in zip(*each)])
        waited = [curve.shop_waits(0) for curve in curves]
        units = _echelons._pipeline(*self._in_shop(waited))
        self.most = (int(np.count_nonzero(units)), *most)

    def _in_shop(
        self, waits: Sequence[Tuple[float, float]]
    ) -> Tuple[float, float]:
        """The mean and variance of the depot's pipeline of units, those
        of the units that wait for each module there given."""
        sources = [(1.0, *each) for each in waits]
        return _echelons._delayed(self.repair, sources, self.method)

    def paid(self, short: np.ndarray) -> np.ndarray:
        """What each number of units held costs with those it leaves
        ``short``."""
        return self.prices[0] * np.arange(len(short)) + self.worth * short

    def owed(self, low: _Counts, high: _Counts) -> _Owed:
        """The units that the depot owes, over a box of its stocks."""
        shop = [
            waits[a : b + 1]
            for waits, a, b in zip(self.shop, low[1:], high[1:])
        ]
        least = [waits.min(axis=0) for waits in shop]
        most = [waits.max(axis=0) for waits in shop]
        mean, variance = self._in_shop([(m, m + over) for m, over, _ in least])
        longest, _ = self._in_shop([(m, m) for m, _, _ in most])
        few = _echelons._backorders(_shortest(mean, variance, longest))
        fewest, spread = (_echelons._at(each, high[0]) for each in few)
        if low == high:
            return _Owed(fewest, spread, fewest)
        scale = 1.0 + sum(steep for _, _, steep in most)
        many, _ = _echelons._backorders(
            _echelons._pipeline(longest, longest * scale)
        )
        top = _echelons._at(many, low[0])
        # E[B (B - 1)] rises as E[B] does, and of what is owed the
        # variance, E[B (B - 1)] + E[B] - E[B]^2, is no less than the mean.
        over = max(spread + fewest**2 - fewest - top**2, 0.0)
        return _Owed(fewest, fewest + over, top)

    def at_base(
        self, base: int, low: _Counts, high: _Counts, owed: _Owed
    ) -> Tuple[float, _Counts]:
        """The least that a base's spares cost with the waiting they leave,
        over a box of the depot's stocks that owes so many units, and how
        many of each module it then holds."""
        shelf = _Shelf(self, base, low, high, owed)
        return _least(self.prices[1:], shelf.most, shelf.beside)

    def beside(self, low: _Counts, high: _Counts) -> Tuple[float, float]:
        """The least that the bases' spares cost with the waiting they
        leave, over a box of the depot's stocks."""
        owed = self.owed(low, high)
        bases = range(len(self.own))
        cost = math.fsum(
            self.at_base(base, low, high, owed)[0] for base in bases
        )
        return cost, cost


class _Shelf:
    """What a base holds beside a box of the depot's stocks (from ``low``
    to ``high``) that owes so many units: boxes of so many of each module,
    each with the best number of units."""

    def __init__(
        self,
        search: _Search,
        base: int,
        low: _Counts,
        high: _Counts,
        owed: _Owed,
    ):
        self.search, self.owed = search, owed
        self.own, self.share = search.own[base]
        waits = [
            table[base][:, a : b + 1]
            for table, a, b in zip(search.waits, low[1:], high[1:])
        ]
        #: At each number of a module held here, the units that wait for
        #: one: on average at least and at most, and how much their
        #: variance is over that at least.
        self.least = [mean.min(axis=0) for mean, _ in waits]
        self.longest = [mean.max(axis=0) for mean, _ in waits]
        self.over = [over.min(axis=0) for _, over in waits]
        self.most = [len(mean) - 1 for mean in self.least]

    def pipeline(self, low: _Counts, high: _Counts) -> np.ndarray:
        """A pipeline of units that owes no more than any with so many of
        each module held: of one stock, its own."""
        owed, method = self.owed, self.search.method
        least = [(self.share, owed.least, owed.variance)]
        most = [(self.share, owed.most, owed.most)]
        for mean, longest, over, a, b in zip(
            self.least, self.longest, self.over, low, high
        ):
            least.append((1.0, mean[b], mean[b] + over[a : b + 1].min()))
            most.append((1.0, longest[a], longest[a]))
        mean, variance = _echelons._delayed(self.own, least, method)
        longest, _ = _echelons._delayed(self.own, most, method)
        return _shortest(mean, variance, longest)

    def beside(self, low: _Counts, high: _Counts) -> Tuple[float, float]:
        """The least that the units and the waiting cost, with so many of
        each module held; and that with the price of the modules held over
        ``low``, a unit's wait more for each that waits for one."""
        search = self.search
        more = self.pipeline(low, high)
        cost = search.paid(_echelons._backorders(more)[0])
        alone = float(cost.min())
        # With so many units held, the chance that all are out.
        out = np.append(1.0, more[:-1])
        for price, mean, a, b in zip(search.prices[1:], self.least, low, high):
            held = price * np.arange(b - a + 1)
            longer = search.worth * (mean[a : b + 1] - mean[b])
            cost = cost + (held + np.outer(out, longer)).min(axis=1)
        return alone, float(cost.min())


def settle(family: _echelons._Family, worth: float) -> None:
    """Hold the stock of a part and its modules that costs the least with
    the waiting it leaves, a unit always waited for costing ``worth``."""
    search = _Search(family, worth)
    _, depot = _least(search.prices, search.most, search.beside)
    owed = search.owed(depot, depot)
    here = [
        search.at_base(base, depot, depot, owed)[1]
        for base in range(len(search.own))
    ]
    units, *modules = depot
    stocks = {
        curve.part.name: _echelons._Held(math.nan, there, bases)
        for curve, there, bases in zip(family.modules, modules, zip(*here))
    }

    def hold(bases: _Counts) -> None:
        held = _echelons._Held(math.nan, units, bases)
        family.hold({**stocks, family.part.name: held})

    hold((0,) * len(here))
    short = family.stocked()[0].owed(units)
    hold(tuple(int(search.paid(each).argmin()) for each in short))
