"""A part's stocks at every site worked out together: emergency orders.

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
"""

from typing import NamedTuple, Sequence, Tuple

import numpy as np


class Met(NamedTuple):
    """How a part's demands are met with a stock at every site: how long a
    base's order waits at the depot on average and how many it owes; the
    share of each base's demands met from its own shelf, by the depot's
    emergency orders and by those from outside; and the mean and variance
    of the systems' parts each base is waiting for."""

    wait: float
    owed: float
    shelf: np.ndarray
    depot: np.ndarray
    outside: np.ndarray
    short: np.ndarray
    spread: np.ndarray


def lost(stock: int, load: float) -> float:
    """Erlang's loss formula: the chance that all of ``stock`` parts are
    in the pipeline, of mean ``load`` were none turned away."""
    empty = 1.0
    for held in range(1, stock + 1):
        empty = load * empty / (held + load * empty)
    return empty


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
    ``depot_stock`` at the depot and ``stocks`` at the bases."""
    from scipy.optimize import brentq

    sent = part.demand * (1.0 - part.fraction)

    def empty(wait: float) -> np.ndarray:
        """Each base's chance of an empty shelf."""
        loads = part.demand * resupply(part, wait)
        return np.array([lost(s, load) for s, load in zip(stocks, loads)])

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
    short = part.demand * (waiting + outside * urgent_time)
    return Met(wait, owed, 1.0 - out, nearer, outside, short, short)
