"""A part's stocks at every site worked out together: emergency orders,
and bases that send each other spares.

Where a base with an empty shelf sends for a part instead of waiting for
its own (``_echelons`` has what a backorder waits for), a base's demand on
the depot falls as its shelf runs out, so that what one base waits for
depends on every other base's stock. ``met`` works a stock at every site
out at once: how each base's demands are met, how long its systems wait,
and what the depot owes.

An *emergency order* takes the place of the ordinary one: the failed part
goes to where the emergency part came from, so no shelf's stock changes
and a base has no more on order than its stock. It comes from the depot by
a faster way, where the depot has one, and from outside otherwise. The
approximation is that of Özkan, van Houtum and Serin (2015):

- a base's shelf is an Erlang loss system, its pipeline as in METRIC: it
  is empty with chance ``L(s, m T)``, ``T`` the mean time to get a part
  back (its repair, or its order with the wait ``W`` at the depot);
- the depot's stock less what it owes is a birth and death process: down
  by one at the bases' ordinary orders, and while it has one to send at
  their emergency orders on it too; up by one at each repair's end. It
  owes at most the bases' stocks;
- ``W`` is what the depot owes over the ordinary orders' rate (Little's
  law), which the bases' shelves depend on in turn: the wait at which the
  two agree is found by Brent's method, no order waiting longer than a
  depot repair on average.

The depot's stock and a base's are taken as independent. They are not
quite (a base is empty more often when the depot is), so the share of
emergencies met by the depot is overstated with few bases: by up to 0.08
in the paper's 64 symmetric cases, where a base's fill rate is within
0.032 of the simulated one (0.0067 on average).

The bases of a *pool* send each other the part: one with none on its shelf
asks the others in turn, from the one after it. Whichever base's shelf a
system is served from, the failed part is repaired as its own base's, and
makes good that shelf, so that the pool has on order what one shelf of its
stock for all of its demand would: it has a spare exactly as often as that
shelf (``met`` here; ``_echelons._Joint._pooled`` where a system waits for
the next to come back, with ``queued`` for whose that is). How often a
base's own shelf has one is approximate, after Axsäter (1990) as Kranenburg
(2006) adapted it (``lent``).
"""

import functools
import math
from typing import Callable, Dict, List, NamedTuple, Sequence, Tuple

import numpy as np

from repyability.rbd._mean_lifetime import _integrate


class Met(NamedTuple):
    """How a part's demands are met with a stock at every site: what the
    depot owes and how long a base's order waits there, on average; the
    ``shares`` of each base's demands met from its own ``"shelf"``, by
    another base of its ``"pool"``, by the ``"depot"``'s emergency orders
    and by those from ``"outside"``, and left to ``"wait"`` for one to come
    back; how many a base is sent by the others, for each demand there
    (``moved``); how many each base's systems wait for on average
    (``short``), and the chance that those of a base wait for more than
    ``0, 1, ...`` (``waited(base)``)."""

    owed: float
    delay: float
    shares: Dict[str, np.ndarray]
    moved: np.ndarray
    short: np.ndarray
    waited: Callable[[int], np.ndarray]


def lost(stock: int, load: float) -> float:
    """Erlang's loss formula: the chance that all of ``stock`` parts are
    in the pipeline, of mean ``load`` were none turned away."""
    empty = 1.0
    for held in range(1, stock + 1):
        empty = load * empty / (held + load * empty)
    return empty


def lent(loads: Sequence[float], stocks: Sequence[int]) -> np.ndarray:
    """Of the demands that a pool's shelves meet, the share of each base's
    that another base's shelf does; ``loads`` are the means of the bases'
    own pipelines and ``stocks`` what they hold.

    The approximation of Kranenburg (*Spare Parts Inventory Control under
    System Availability Constraints*, PhD thesis, Eindhoven, 2006, Algorithm
    6.2), adapted from Axsäter's (1990): each shelf is an Erlang loss system
    on its own, its demand Poisson, its own base's and what the others ask
    of it while it has one. A base asks for its demands that find its own
    shelf empty and the pool's not, of each other in turn with the chance
    that those before it have none.

    That every shelf is empty is the pool's own, exactly: a loss system of
    all the stock and load. One shelf is empty at least as often, which the
    approximation can miss for a quiet base beside a busy one, so that is
    put in. The thesis substitutes the loads until they stay as they are,
    which is slow where a pool is mostly empty: a root finder is tried from
    each point on the way."""
    from scipy.optimize import root

    bases = range(len(loads))
    none = lost(sum(stocks), math.fsum(loads))
    if len(loads) == 1 or none == 1.0 or math.fsum(loads) == 0.0:
        return np.zeros(len(loads))

    def bare(seen: np.ndarray) -> List[float]:
        """Each shelf's chance of being empty."""
        return [max(lost(s, load), none) for s, load in zip(stocks, seen)]

    def asked(seen: np.ndarray) -> np.ndarray:
        """The load on each shelf while it has one."""
        empty, out = bare(seen), list(loads)
        for base in bases:
            others = [*bases[base + 1 :], *bases[:base]]
            first = [1.0]  # that the others before each have none
            for other in others:
                first.append(first[-1] * empty[other])
            if first[-1] < 1.0:
                sent = loads[base] * (empty[base] - none) / (1.0 - first[-1])
                for other, chance in zip(others, first):
                    out[other] += sent * chance
        return np.array(out)

    seen = np.asarray(loads, dtype=float)
    while True:
        seen = asked(seen)
        # A shelf that nobody asks (yet) has no logarithm.
        used = seen > 0.0

        def whole(x: np.ndarray) -> np.ndarray:
            out = np.zeros(len(used))
            out[used] = np.exp(x)
            return out

        def later(x: np.ndarray) -> np.ndarray:
            """How much the logarithm of each load changes in a step."""
            return np.log(asked(whole(x))[used]) - x

        with np.errstate(over="ignore", invalid="ignore"):
            found = root(later, np.log(seen[used]), options={"xtol": 1e-13})
        end = whole(found.x)
        if np.max(np.abs(found.fun)) <= 1e-10 and not asked(end)[~used].any():
            empty = np.array(bare(end))
            return (empty - none) / (1.0 - none)


@functools.lru_cache(maxsize=4096)
def queued(
    stock: int, loads: Tuple[float, ...], demand: Tuple[float, ...]
) -> Tuple[np.ndarray, np.ndarray]:
    """Of a pool's systems that wait with ``stock`` held, each base's share
    of them; and of a base's own, the share sent another base's part in
    the end, not one of its own base's.

    Each base has ``demand`` a unit of time and ``loads`` of its parts on
    order on average, taken as back after exponential times of its mean. A
    system is sent the very part it failed where that comes back as many
    others are on order as the pool holds: ``stock`` more of those on order
    at the failure still out than of those ordered since are back, each a
    Poisson number. How many of the systems that wait are a base's follows,
    their own parts out for the base's own mean time: exactly, all of them
    being the pool's own number (Palm's theorem). Of a base's parts, as
    many go to systems that waited as it has such systems, so those left
    by the systems sent their own are shared among the rest in proportion,
    which is exact for bases of one mean time."""
    from scipy import stats

    rates, out = np.array(demand), np.array(loads)
    own = rates / (rates.sum() or 1.0)
    load = math.fsum(loads)
    late = stats.poisson.sf(stock - 1, load)
    if late == 0.0 or load == 0.0:
        return own, 1.0 - own
    used = out > 0.0
    out = out[used]
    times = out / rates[used]

    def level(t: np.ndarray) -> np.ndarray:
        """The chance that the others on order are ``stock`` by each
        time."""
        since = t[:, None] / times
        still = np.exp(-since) @ out
        back = (since + np.expm1(-since)) @ out
        return stats.skellam.pmf(stock, still, back)

    again = np.zeros(len(own))
    # A piece of an integral ends where any base's parts are one, four and
    # twelve of its means out; past 40 of its own nothing is left.
    ends = np.outer((1.0, 4.0, 12.0, 40.0), times).ravel()
    for base, time in zip(np.flatnonzero(used), times):
        edges = np.unique(np.concatenate(([0.0], ends[ends <= 40.0 * time])))
        again[base] = _integrate(
            lambda t: np.exp(-t) * level(t * time), edges / time
        )
    waiting = load * late - stock * stats.poisson.sf(stock, load)
    kept = np.array(loads) * again
    left = rates * (1.0 - again / late)
    return (
        own + (kept - own * kept.sum()) / waiting,
        (1.0 - again / late) * (1.0 - left / (left.sum() or 1.0)),
    )


def _depot_state(
    stock: int, room: int, time: float, ordinary: float, urgent: float
) -> Tuple[float, float]:
    """The chance that the depot has a part to send, and the mean number
    it owes, with ``stock`` held: ``ordinary`` orders a unit of time, of
    which it owes at most ``room``, and ``urgent`` ones that it takes only
    while it has one to send; each part back after ``time`` on average."""
    from scipy.special import gammaln, xlogy

    on_order = np.arange(stock + room + 1)
    owed = np.maximum(on_order - stock, 0)
    weight = (
        xlogy(on_order - owed, (ordinary + urgent) * time)
        + xlogy(owed, ordinary * time)
        - gammaln(on_order + 1.0)
    )
    chance = np.exp(weight - weight.max())
    chance /= chance.sum()
    return float(chance[:stock].sum()), float(owed @ chance)


def resupply(part, wait: float) -> np.ndarray:
    """The mean time each base takes to get a part back on its shelf,
    its orders waiting ``wait`` at the depot: a base's pipeline
    (``_echelons._base_pipeline``) of one demand a unit of time."""
    from repyability.rbd._echelons import _base_pipeline, _Depot

    bases = len(part.demand)
    one = part._replace(demand=np.ones(bases))
    delay = _Depot(1.0, np.array([wait]), np.zeros(1))
    return np.array(
        [_base_pipeline(one, delay, j, 0, "metric")[0] for j in range(bases)]
    )


def met(part, depot_stock: int, stocks: Sequence[int]) -> Met:
    """How the demands of a part with emergency orders are met with
    ``depot_stock`` at the depot and ``stocks`` at the bases, those of a
    pool sending each other one first."""
    from scipy.optimize import brentq

    from repyability.rbd._echelons import _pipeline

    sent = part.demand * (1.0 - part.fraction)

    def empty(wait: float) -> np.ndarray:
        """Each base's chance that no shelf of its pool has one."""
        loads = part.demand * resupply(part, wait)
        out = np.empty(len(loads))
        for pool in part.groups:
            held = sum(stocks[base] for base in pool)
            out[pool] = lost(held, math.fsum(loads[pool]))
        return out

    def depot(wait: float) -> Tuple[float, float, float]:
        """The depot's chance of having one, what it owes and the
        ordinary orders' rate, at the bases' stocks with that wait."""
        out = empty(wait)
        ordinary = float(sent @ (1.0 - out))
        urgent = 0.0
        if part.depot_emergency is not None:
            urgent = float(part.demand @ out)
        ready, owed = _depot_state(
            depot_stock, sum(stocks), part.depot_time, ordinary, urgent
        )
        return ready, owed, ordinary

    def later(wait: float) -> float:
        """How much longer orders wait than the wait taken."""
        _, owed, ordinary = depot(wait)
        return (owed / ordinary if ordinary > 0.0 else 0.0) - wait

    wait = 0.0
    if part.depot_time > 0.0 and sent.any():
        # At most the repair time, which it is with nothing held there.
        wait = float(brentq(later, 0.0, 2.0 * part.depot_time, xtol=1e-300))
    ready, owed, _ = depot(wait)
    out = empty(wait)
    urgent_time, _ = part.emergency
    nearer = np.zeros(len(out))
    waiting = np.zeros(len(out))
    if part.depot_emergency is not None:
        # The depot has one: then no order waits there.
        nearer = ready * empty(0.0)
        waiting = nearer * part.depot_emergency[0]
    outside = out - nearer
    moved = np.zeros(len(out))
    if part.transfer is not None:
        moved = (1.0 - out) * lent_by_pool(
            part, stocks, part.demand * resupply(part, wait)
        )
        waiting = waiting + moved * part.transfer[0]
    short = part.demand * (waiting + outside * urgent_time)
    shares = {
        "shelf": 1.0 - out - moved,
        "pool": moved,
        "depot": nearer,
        "outside": outside,
        "wait": np.zeros(len(out)),
    }
    return Met(
        owed,
        wait,
        shares,
        moved,
        short,
        functools.cache(lambda base: _pipeline(short[base], short[base])),
    )


def lent_by_pool(part, stocks: Sequence[int], loads: np.ndarray) -> np.ndarray:
    """Every base's share that is ``lent``, pool by pool."""
    out = np.zeros(len(loads))
    for pool in part.groups:
        out[pool] = lent(loads[pool], [stocks[base] for base in pool])
    return out
