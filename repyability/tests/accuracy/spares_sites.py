"""Spares over several sites: emergency orders at a shelf and at bases
behind a depot."""

import numpy as np
import surpyval as surv

from repyability import RepairableRBD
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.standard import Answer, drawn, problem

EXPONENTIAL = surv.Exponential.from_params


def one_part(rate=1e-3):
    """A system of one part, replaced in no time."""
    unit = {"reliability": EXPONENTIAL([rate]), "repairability": "instant"}
    return RepairableRBD([("s", "part"), ("part", "t")], {"part": unit})


# -- emergency orders --------------------------------------------------------


@drawn("every state followed (chain.Chain), each order in its own stage")
def emergency_orders(rng):
    """Up to four units of a constant failure rate on a shelf of up to two,
    each time (an ordinary order's until an emergency one would be as
    soon, and an emergency's) in one stage or two."""
    units, stock = int(rng.integers(1, 5)), int(rng.integers(0, 3))
    rate, lead = 1e-3, 1000 * 10 ** rng.uniform(-2, 0.7)
    urgent = lead * rng.uniform(0.01, 0.95)
    late, soon = int(rng.integers(1, 3)), int(rng.integers(1, 3))
    speeds = [late / (lead - urgent)] * late + [soon / urgent] * soon

    def moves(orders):
        on_order = sum(orders)
        waiting = max(on_order - stock, 0)
        if waiting < units:
            sent_for = sum(orders[:late]) == stock
            counts = {
                "demands": 1.0,
                "filled": float(on_order < stock),
                "emergencies": float(sent_for),
            }
            grown = list(orders)
            grown[late if sent_for else 0] += 1
            yield rate * (units - waiting), tuple(grown), counts
        for stage, there in enumerate(orders):
            if there:
                after = list(orders)
                after[stage] -= 1
                if stage + 1 < len(speeds):
                    after[stage + 1] += 1
                yield there * speeds[stage], tuple(after), {}

    chain = Chain(
        {(0,) * len(speeds): 1.0},
        moves,
        lambda orders: {"empty": float(sum(orders) >= stock)},
    )
    right = chain.long_run()
    found = one_part(rate).spares_stock(
        lead, fill_rate=0.5, fleet=units, emergency_time=urgent
    )["part"]
    said = "RepairableRBD.spares_stock "
    yield Answer(
        said + "emergency_probability",
        lambda: found.emergency_probability_for(stock),
        right["emergencies"] / right["demands"],
    )
    yield Answer(
        said + "emergency_rate",
        lambda: found.emergency_rate_for(stock),
        right["emergencies"],
    )
    yield Answer(
        said + "fill_rate with emergencies",
        lambda: found.fill_rate_for(stock),
        right.get("filled", 0.0) / right["demands"],
    )
    yield Answer(
        said + "stockout_probability with emergencies",
        lambda: found.stockout_probability_for(stock),
        right["empty"],
    )


#: Rows of the paper's Table 3 whose numbers have four places that say
#: them within 0.1%: the bases, each one's failures a day, the days of a
#: depot repair and of an order, the depot's and each base's stock, and
#: the method's shares of a base's demands.
ROWS = [
    (2, 0.04, 20, 3, 3, 1, 0.8595, 0.0855, 0.0550),
    (2, 0.1, 5, 3, 2, 1, 0.7445, 0.1744, 0.0812),
    (4, 0.1, 5, 3, 2, 1, 0.7094, 0.1082, 0.1825),
    (10, 0.04, 20, 3, 10, 1, 0.8671, 0.0807, 0.0521),
    (20, 0.1, 5, 3, 10, 1, 0.7480, 0.1350, 0.1170),
    (20, 0.1, 20, 3, 40, 1, 0.7457, 0.1613, 0.0930),
]


@problem(
    "published: Özkan, van Houtum and Serin, A new approximate evaluation "
    "method for two-echelon inventory systems with emergency shipments, "
    "Annals of Operations Research 224, 2015, Table 3 (method M2)"
)
def published_emergency_orders():
    """The shares of the bases' demands met from their shelves, by the
    depot and from outside, for six of the paper's cases."""
    for bases, rate, depot, ship, held, each, *shares in ROWS:
        names = range(bases)
        point = one_part().spares_allocation(
            dict.fromkeys(names, 1),
            {
                "part": {
                    "price": 1.0,
                    "demand_rate": rate,
                    "base_repair_fraction": 0.0,
                    "depot_repair_time": float(depot),
                    "ship_time": float(ship),
                    "emergency_time": 1.0,
                    "depot_emergency_time": 0.5,
                }
            },
            depot_stock={"part": held},
            base_stock={name: {"part": each} for name in names},
        )
        for source, right in zip(("shelf", "depot", "outside"), shares):
            yield Answer(
                f"RepairableRBD.spares_allocation met_from {source}",
                [point.met_from[name]["part"][source] for name in names],
                np.full(bases, right),
            )


@drawn("the published method's equations, by plain substitution")
def emergency_orders_over_bases(rng):
    """Two to four bases of their own systems and stock, each repairing a
    share of its failures itself, behind a depot that may send emergency
    orders too."""
    bases = int(rng.integers(2, 5))
    systems = rng.integers(1, 20, bases)
    rate = 1e-3 * 10 ** rng.uniform(-1.5, 0.0)
    demand = systems * rate
    share = float(rng.choice([0.0, rng.uniform(0.1, 0.9)]))
    base, ship = 1000 * 10 ** rng.uniform(-2, 0, 2)
    depot = 1000 * 10 ** rng.uniform(-1, 0.5)
    usual = share * base + (1 - share) * ship
    urgent, faster = usual * rng.uniform(0.05, 0.9, 2)
    near = bool(rng.random() < 0.5)
    held, each = int(rng.integers(0, 5)), rng.integers(0, 4, bases)

    def empty(wait):
        """Each base's chance of an empty shelf, term by term."""
        out = []
        for flow, stock in zip(demand, each):
            load, term, total = flow * (usual + (1 - share) * wait), 1.0, 1.0
            for k in range(1, stock + 1):
                term *= load / k
                total += term
            out.append(term / total)
        return np.array(out)

    # The wait at the depot, from halfway between the last two tried.
    wait, change = 0.0, np.inf
    while change > 1e-13 * depot:
        out = empty(wait)
        low = (1 - share) * demand @ (1 - out)
        high = low + (demand @ out if near else 0.0)
        term, weight = 1.0, [1.0]
        for k in range(1, held + int(each.sum()) + 1):
            term *= (high if k <= held else low) * depot / k
            weight.append(term)
        owed = sum((k - held) * w for k, w in enumerate(weight) if k > held)
        then = owed / sum(weight) / low if low else 0.0
        wait, change = (wait + then) / 2, abs(then - wait)
    ready = sum(weight[:held]) / sum(weight) if near else 0.0
    out, sent = empty(wait), ready * empty(0.0)
    part = {
        "price": 1.0,
        "demand_rate": rate,
        "base_repair_fraction": share,
        "base_repair_time": base,
        "depot_repair_time": depot,
        "ship_time": ship,
        "emergency_time": urgent,
        "emergency_cost": 5.0,
    }
    if near:
        part |= {"depot_emergency_time": faster, "depot_emergency_cost": 2.0}
    names = range(bases)
    point = one_part().spares_allocation(
        {name: int(systems[name]) for name in names},
        {"part": part},
        depot_stock={"part": held},
        base_stock={name: {"part": int(each[name])} for name in names},
    )
    said = "RepairableRBD.spares_allocation "
    yield Answer(
        said + "base_backorders with emergencies",
        [point.base_backorders[name]["part"] for name in names],
        demand * (sent * faster + (out - sent) * urgent),
    )
    yield Answer(
        said + "emergency_rate",
        [point.emergency_rate[name]["part"] for name in names],
        demand * out,
    )
    yield Answer(
        said + "supply_cost_rate",
        point.supply_cost_rate,
        demand @ (2.0 * sent + 5.0 * (out - sent)),
    )
