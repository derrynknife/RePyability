"""Spares over several sites: emergency orders at a shelf and at bases
behind a depot, parts within parts, parts taken from systems already down,
and spares sent from base to base."""

import functools
import itertools
import math
from typing import Any, Dict, Hashable, List, Optional, Tuple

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


def at_bases(found, names, field, *keys):
    """Asks for the part's ``field`` at each base, of a result that
    ``found()`` gives."""

    def ask():
        out = []
        for name in names:
            value = found()[field][name]["part"]
            for key in keys:
                value = value[key]
            out.append(value)
        return out

    return ask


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
    found = functools.cache(
        lambda: one_part(rate).spares_stock(
            lead, fill_rate=0.5, fleet=units, emergency_time=urgent
        )["part"]
    )
    said = "RepairableRBD.spares_stock "
    yield Answer(
        said + "emergency_probability",
        lambda: found().emergency_probability_for(stock),
        right["emergencies"] / right["demands"],
    )
    yield Answer(
        said + "emergency_rate",
        lambda: found().emergency_rate_for(stock),
        right["emergencies"],
    )
    yield Answer(
        said + "fill_rate with emergencies",
        lambda: found().fill_rate_for(stock),
        right.get("filled", 0.0) / right["demands"],
    )
    yield Answer(
        said + "stockout_probability with emergencies",
        lambda: found().stockout_probability_for(stock),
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
        point = functools.cache(
            functools.partial(
                one_part().spares_allocation,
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
        )
        for source, right in zip(("shelf", "depot", "outside"), shares):
            yield Answer(
                f"RepairableRBD.spares_allocation met_from {source}",
                at_bases(point, names, "met_from", source),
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
    point = functools.cache(
        lambda: one_part().spares_allocation(
            {name: int(systems[name]) for name in names},
            {"part": part},
            depot_stock={"part": held},
            base_stock={name: {"part": int(each[name])} for name in names},
        )
    )
    said = "RepairableRBD.spares_allocation "
    yield Answer(
        said + "base_backorders with emergencies",
        at_bases(point, names, "base_backorders"),
        demand * (sent * faster + (out - sent) * urgent),
    )
    yield Answer(
        said + "emergency_rate",
        at_bases(point, names, "emergency_rate"),
        demand * out,
    )
    yield Answer(
        said + "supply_cost_rate",
        lambda: point().supply_cost_rate,
        demand @ (2.0 * sent + 5.0 * (out - sent)),
    )


# -- parts within parts ------------------------------------------------------


@functools.lru_cache(maxsize=None)
def in_pipeline(mean, variance):
    """The chances of 0, 1, ..., 399 in a pipeline: Poisson, or negative
    binomial of that mean and variance, each term from the last."""
    if mean == 0.0:
        return (1.0,)
    if variance <= mean * (1 + 1e-12):
        chances, ratio = [math.exp(-mean)], lambda k: mean / k
    else:
        p = mean / variance
        r = mean * p / (1 - p)
        chances, ratio = [p**r], lambda k: (r + k - 1) / k * (1 - p)
    for k in range(1, 400):
        chances.append(chances[-1] * ratio(k))
    return tuple(chances)


def owed(pipeline, stock):
    """The mean and variance of ``(X - stock)+``, ``X`` in a pipeline of
    that mean and variance, summed term by term."""
    first = second = 0.0
    for k, chance in enumerate(in_pipeline(*pipeline)):
        if k > stock:
            first += (k - stock) * chance
            second += (k - stock) ** 2 * chance
    return first, second - first**2


def pipelines(systems, rate, unit, stock, method="vari-metric"):
    """The mean and variance of each base's pipeline of a unit repaired by
    changing a module in it, from Sherbrooke's equations for two echelons
    and two indentures (*Optimal Inventory Modeling of Systems*, 2nd ed.,
    2004, ch. 5; with METRIC's variance, Muckstadt's MOD-METRIC); ``unit``
    is a part's spec with lists for what differs by base, ``stock[module]
    = (depot, bases)`` and the unit's own under None."""

    def at(spec, key, base):
        value = spec.get(key, 1.0 if key == "base_repair_fraction" else 0.0)
        return value[base] if isinstance(value, (list, tuple)) else value

    def pipeline(own, sources):
        mean = own + sum(f * e for f, e, _ in sources)
        spread = own + sum(f * (1 - f) * e + f * f * v for f, e, v in sources)
        return (mean, mean) if method == "metric" else (mean, spread)

    def work(spec, demand, base):
        r = at(spec, "base_repair_fraction", base)
        return demand * (
            r * at(spec, "base_repair_time", base)
            + (1 - r) * at(spec, "ship_time", base)
        )

    demand = [count * rate for count in systems]
    kept = [at(unit, "base_repair_fraction", j) for j in range(len(demand))]
    sent = [m * (1 - r) for m, r in zip(demand, kept)]
    shop: List[Tuple[float, ...]] = []
    waits: List[List[Tuple[float, ...]]] = [[] for _ in demand]
    for name, module in unit.get("modules", {}).items():
        q, (held, shelves) = module["share"], stock[name]
        here = [m * r * q for m, r in zip(demand, kept)]
        orders = [
            m * (1 - at(module, "base_repair_fraction", j))
            for j, m in enumerate(here)
        ]
        total = sum(orders) + q * sum(sent)
        load = total * module.get("depot_repair_time", 0.0)
        short = owed((load, load), held)
        if total:
            shop.append((q * sum(sent) / total, *short))
        for j, m in enumerate(here):
            sources = [(orders[j] / total, *short)] if total else []
            pipe = pipeline(work(module, m, j), sources)
            waits[j].append((1.0, *owed(pipe, shelves[j])))
    load = sum(sent) * unit.get("depot_repair_time", 0.0)
    short = owed(pipeline(load, shop), stock[None][0])
    out = []
    for j, m in enumerate(demand):
        sources = [(sent[j] / sum(sent), *short)] if sum(sent) else []
        out.append(pipeline(work(unit, m, j), sources + waits[j]))
    return out


def two_levels(systems, rate, unit, stock, method="vari-metric"):
    """Each base's backorders of the unit of ``pipelines``."""
    each = pipelines(systems, rate, unit, stock, method)
    return [owed(p, held)[0] for p, held in zip(each, stock[None][1])]


def held_at(bases, unit, stock, method="vari-metric", rate=1.0):
    """The package's result for a stock written as ``two_levels`` has it,
    the unit's spec with ``{base: value}`` for what differs by base."""

    def name(module):
        return "part" if module is None else ("part", module)

    return one_part().spares_allocation(
        dict(bases),
        {"part": {**unit, "demand_rate": rate}},
        depot_stock={name(k): depot for k, (depot, _) in stock.items()},
        base_stock={
            base: {name(k): each[j] for k, (_, each) in stock.items()}
            for j, base in enumerate(bases)
        },
        method=method,
    )


@problem(
    "closed form: Little's law on the units, Palm's theorem on the "
    "modules at the depot"
)
def modules_with_no_unit_held():
    """The mean number of units missing with none held, their modules
    stocked at the depot alone: exact whatever the times' distributions."""
    bases, rate = {"north": 12, "south": 8}, 1 / 2000
    modules = {"cartridge": (0.6, 500.0), "motor": (0.3, 700.0)}
    unit = {
        "price": 12_000.0,
        "base_repair_fraction": 0.3,
        "base_repair_time": 12.0,
        "depot_repair_time": 120.0,
        "ship_time": 72.0,
        "modules": {
            name: {
                "price": 1.0,
                "share": share,
                "base_repair_fraction": 0.0,
                "depot_repair_time": repair,
                "ship_time": 48.0,
            }
            for name, (share, repair) in modules.items()
        },
    }
    demand = rate * np.array(list(bases.values()))
    for counts in ((0, 0), (3, 1), (5, 3)):
        stock: Dict[Optional[str], tuple] = {None: (0, (0, 0))}
        # Each unit's own work and moves, and its module's order.
        right = demand * (0.3 * 12.0 + 0.7 * (72.0 + 120.0) + 0.3 * 0.9 * 48.0)
        for (name, (share, repair)), held in zip(modules.items(), counts):
            stock[name] = (held, (0, 0))
            load = share * demand.sum() * repair
            short = load - sum(
                1.0
                - sum(
                    math.exp(-load) * load**k / math.factorial(k)
                    for k in range(n + 1)
                )
                for n in range(held)
            )
            right = right + short * demand / demand.sum()
        for method in ("vari-metric", "metric"):
            found = functools.partial(
                held_at, bases, unit, stock, method, rate
            )
            yield Answer(
                "RepairableRBD.spares_allocation base_backorders with modules",
                at_bases(functools.cache(found), bases, "base_backorders"),
                right,
            )


@drawn("Sherbrooke's equations for two indentures, by plain substitution")
def modules_over_bases(rng):
    """One to three bases of their own systems, times and stock; one to
    three modules in the unit, the units repaired at the bases, the depot
    or both, and the modules too; both methods."""
    count = int(rng.integers(1, 4))
    systems = [int(n) for n in rng.integers(1, 20, count)]
    rate = 1e-3 * 10 ** rng.uniform(-1.0, 0.3)

    def each(low, high):
        """One value, or one for each base."""
        if rng.random() < 0.5:
            return float(rng.uniform(low, high))
        return [float(x) for x in rng.uniform(low, high, count)]

    within = int(rng.integers(1, 4))
    unit = {
        "price": 10.0,
        "base_repair_fraction": float(rng.choice([0.0, 0.3, 0.8, 1.0])),
        "base_repair_time": each(1.0, 50.0),
        "depot_repair_time": float(rng.uniform(5.0, 200.0)),
        "ship_time": each(10.0, 200.0),
        "modules": {
            f"m{i}": {
                "price": 1.0,
                "share": float(share),
                "base_repair_fraction": each(0.0, 1.0),
                "base_repair_time": each(10.0, 300.0),
                "depot_repair_time": float(rng.uniform(50.0, 900.0)),
                "ship_time": each(10.0, 200.0),
            }
            for i, share in enumerate(rng.dirichlet(np.ones(within + 1))[:-1])
        },
    }
    stock = {
        name: (
            int(rng.integers(0, 4)),
            tuple(int(n) for n in rng.integers(0, 3, count)),
        )
        for name in [None, *unit["modules"]]
    }
    if unit["base_repair_fraction"] == 1.0:
        stock[None] = (0, stock[None][1])  # no unit reaches the depot
    names = range(count)

    def by_base(spec):
        return {
            key: (
                {name: by_base(module) for name, module in value.items()}
                if key == "modules"
                else (
                    dict(zip(names, value))
                    if isinstance(value, list)
                    else value
                )
            )
            for key, value in spec.items()
        }

    for method in ("vari-metric", "metric"):
        right = np.array(two_levels(systems, rate, unit, stock, method))
        fleet = dict(zip(names, systems))
        found = functools.cache(
            functools.partial(
                held_at, fleet, by_base(unit), stock, method, rate
            )
        )
        said = "RepairableRBD.spares_allocation "
        yield Answer(
            said + "base_backorders with modules",
            at_bases(found, names, "base_backorders"),
            right,
        )
        yield Answer(
            said + "availability with modules",
            lambda found=found: found().availability,
            float(np.maximum(systems - right, 0.0).sum() / sum(systems)),
        )


# -- parts taken from systems already down -----------------------------------


def made_up(systems, needs, laws):
    """The mean number of a base's ``systems`` that the parts it has can
    make up, every number of holes of each part taken with every other's:
    ``needs[i]`` the places of a part in a system and how many of them it
    needs, and ``laws[i][b]`` the chance of ``b`` holes at the base."""
    total = 0.0
    for holes in itertools.product(*(range(len(law)) for law in laws)):
        there = [
            (systems * places - b) // needed
            for (places, needed), b in zip(needs, holes)
        ]
        chance = math.prod(law[b] for law, b in zip(laws, holes))
        total += chance * min(systems, *there)
    return total


def holes(pipeline, stock, places):
    """The chance of each number of holes in a base's ``places``, from its
    pipeline's mean and variance."""
    law = [0.0] * (places + 1)
    for k, chance in enumerate(in_pipeline(*pipeline)):
        law[min(max(k - stock, 0), places)] += chance
    return law


@problem("closed form: half of a Poisson number of holes, rounded up")
def two_in_each_system():
    """A part with two in each system and none held, at a base with many
    more systems than are ever down: the holes gathered, ``X`` of them
    ground ``ceil(X / 2)`` systems, ``E[X] / 2 + P(X odd) / 2``."""
    for load in (0.02, 0.5, 3.0, 6.0):
        part = {
            "price": 1.0,
            "demand_rate": 1e-3,
            "quantity": 2,
            "base_repair_time": 1000 * load / 25,
        }
        odd = (1 - math.exp(-2 * load)) / 2
        yield Answer(
            "RepairableRBD.spares_allocation availability by cannibalising",
            lambda part=part: one_part()
            .spares_allocation(
                {"base": 25}, {"part": part}, base_stock={}, cannibalise=True
            )
            .availability,
            1 - (load / 2 + odd / 2) / 25,
        )


@drawn("every joint number of holes counted, the pipelines by hand")
def holes_gathered(rng):
    """One or two bases and one to three parts, each with one or two in a
    system, of which it needs one or both."""
    systems = [int(n) for n in rng.integers(1, 9, int(rng.integers(1, 3)))]
    count = int(rng.integers(1, 4))
    edges, nodes, last = [], {}, ["s"]
    parts: Dict[Hashable, Dict[str, Any]] = {}
    stocks, needs = {}, []
    laws: List[List[List[float]]] = [[] for _ in systems]
    for i in range(count):
        name, places = f"part{i}", int(rng.integers(1, 3))
        nodes[name] = [f"{name}.{z}" for z in range(places)]
        needed = int(rng.integers(1, places + 1))
        if needed == places:  # in series
            for node in nodes[name]:
                edges += [(there, node) for there in last]
                last = [node]
        else:
            edges += [(there, n) for there in last for n in nodes[name]]
            last = nodes[name]
        rate = 1e-3 * 10 ** rng.uniform(-1.0, 0.3)
        parts[name] = {
            "price": 1.0,
            "demand_rate": rate,
            "base_repair_fraction": float(rng.choice([0.0, 0.4, 1.0])),
            "base_repair_time": float(rng.uniform(5.0, 100.0)),
            "depot_repair_time": float(rng.uniform(50.0, 700.0)),
            "ship_time": float(rng.uniform(20.0, 200.0)),
        }
        sends = parts[name]["base_repair_fraction"] < 1.0
        stocks[name] = (
            int(rng.integers(0, 4)) if sends else 0,
            tuple(int(n) for n in rng.integers(0, 3, len(systems))),
        )
        needs.append((places, needed))
        each = pipelines(systems, rate, parts[name], {None: stocks[name]})
        for j, pipe in enumerate(each):
            shelf, whole = stocks[name][1][j], systems[j] * places
            laws[j].append(holes(pipe, shelf, whole))
        parts[name]["nodes"] = nodes[name]
    edges += [(there, "t") for there in last]
    unit = {"reliability": EXPONENTIAL([1e-3]), "repairability": "instant"}
    diagram = RepairableRBD(
        edges, {node: unit for each in nodes.values() for node in each}
    )
    found = functools.cache(
        lambda: diagram.spares_allocation(
            dict(enumerate(systems)),
            parts,
            depot_stock={name: depot for name, (depot, _) in stocks.items()},
            base_stock={
                j: {name: each[j] for name, (_, each) in stocks.items()}
                for j in range(len(systems))
            },
            cannibalise=True,
        )
    )
    right = [made_up(n, needs, laws[j]) for j, n in enumerate(systems)]
    yield Answer(
        "RepairableRBD.spares_allocation availability by cannibalising",
        lambda: found().availability,
        sum(right) / sum(systems),
    )
    yield Answer(
        "RepairableRBD.spares_allocation base_availability by cannibalising",
        lambda: [found().base_availability[j] for j in range(len(systems))],
        np.array(right) / systems,
    )


# -- spares sent from base to base -------------------------------------------

#: Cases of the thesis's Tables 6.1 to 6.3 (pages 138 to 140): each base's
#: demands a year, its stock, and the share of them met from its own shelf
#: by the approximate evaluation; those of 0.6 or more, which three places
#: say within 0.1%. A part is back after 0.04 years.
POOLS = [
    ((5, 5), (1, 1), (0.811, 0.811)),
    ((10, 10), (1, 1), (0.660, 0.660)),
    ((10, 10), (2, 2), (0.941, 0.941)),
    ((5, 5, 5, 5), (1, 1, 1, 1), (0.802, 0.802, 0.802, 0.802)),
    ((10, 10, 10, 10), (1, 1, 1, 1), (0.623, 0.623, 0.623, 0.623)),
    ((10, 10, 10, 10), (2, 2, 2, 2), (0.940, 0.940, 0.940, 0.940)),
    ((1, 5), (1, 1), (0.934, 0.832)),
    ((5, 10), (1, 1), (0.765, 0.695)),
    ((5, 10), (1, 2), (0.819, 0.938)),
    ((1, 5, 5, 10), (1, 1, 1, 1), (0.852, 0.816, 0.807, 0.692)),
    ((1, 5, 5, 10), (1, 1, 1, 2), (0.936, 0.830, 0.810, 0.936)),
    ((1, 5, 5, 10), (1, 1, 2, 2), (0.941, 0.831, 0.978, 0.945)),
    ((5, 5, 5, 5), (1, 1, 1, 2), (0.829, 0.810, 0.804, 0.976)),
]


def pooled(systems, part, stock, depot=0, **options):
    """The package's result for one part and one pool of all the bases."""
    names = range(len(systems))
    return one_part().spares_allocation(
        {name: int(systems[name]) for name in names},
        {"part": {"price": 1.0, **part}},
        depot_stock={"part": depot},
        base_stock={name: {"part": int(stock[name])} for name in names},
        pools=[list(names)],
        **options,
    )


@problem(
    "published: Kranenburg, Spare Parts Inventory Control under System "
    "Availability Constraints, PhD thesis, Eindhoven University of "
    "Technology, 2006, Tables 6.1 to 6.3 (approximate evaluation)"
)
def published_pools():
    """The share of each base's demands met from its own shelf, in pools
    of two and four bases that ask each other in a cycle and send outside
    for a part when none has one."""
    for demand, stock, right in POOLS:
        part = {
            "demand_rate": 1.0,
            "base_repair_time": 0.04,
            "transfer_time": 0.001,
            "emergency_time": 0.004,
        }
        found = functools.cache(functools.partial(pooled, demand, part, stock))
        yield Answer(
            "RepairableRBD.spares_allocation met_from shelf in a pool",
            at_bases(found, range(len(stock)), "met_from", "shelf"),
            right,
        )


def split(loads, stocks):
    """The share of each base's demands that another shelf of its pool
    meets where every demand is met by one: the thesis's Algorithm 6.2 by
    plain substitution, with a shelf empty at least as often as them all."""
    count, before = len(loads), None

    def lost(stock, load):
        term = total = 1.0
        for k in range(1, stock + 1):
            term *= load / k
            total += term
        return term / total

    none, seen = lost(sum(stocks), sum(loads)), list(loads)
    while seen != before:
        before = seen
        empty = [max(lost(s, load), none) for s, load in zip(stocks, seen)]
        seen = list(loads)
        for j in range(count):
            others = [(j + i) % count for i in range(1, count)]
            sent = 1 - math.prod(empty[other] for other in others)
            for i, other in enumerate(others):
                if sent:
                    seen[other] += (
                        loads[j]
                        * (empty[j] - none)
                        / sent
                        * math.prod(empty[first] for first in others[:i])
                    )
        if all(
            math.isclose(a, b, rel_tol=1e-12) for a, b in zip(seen, before)
        ):
            break
    if none == 1.0:
        return np.zeros(count)
    return np.array([(e - none) / (1 - none) for e in empty])


def own_back(stock, load):
    """The chance that a system finds none of ``stock`` left and is sent,
    in the end, the part it failed: each part is back after an exponential
    time of mean 1, in which ``load`` fail. By what happens next, with ``x``
    others on order and the ``k``th to come back its own to have."""
    most = 40 + int(4 * load) + stock
    chance = np.zeros((most + 2, most + 2))
    for k in range(1, most + 1):
        for x in range(most, -1, -1):
            chance[k, x] = (
                load * chance[k, x + 1]
                + (x * chance[k - 1, x - 1] if x else 0.0)
                + (k == 1)
            ) / (load + x + 1)
    law = in_pipeline(load, load)
    return sum(law[x] * chance[x + 1 - stock, x] for x in range(stock, most))


@drawn("Palm's theorem, and first steps for whose part comes back")
def spares_at_one_base_of_a_pool(rng):
    """Two to four bases with every spare of the pool on one shelf, each
    part back after an exponential time of one mean, whoever sent it: how
    the demands are met, how many wait and how many are sent are exact."""
    count = int(rng.integers(2, 5))
    systems = rng.integers(1, 20, count)
    repair = 100 * 10 ** rng.uniform(-1.0, 1.0)
    load = 10 ** rng.uniform(-1.0, 0.9)
    rate = load / repair / systems.sum()
    demand, share = systems * rate, systems / systems.sum()
    held, shelf = int(rng.integers(0, 6)), int(rng.integers(count))
    stock = np.where(np.arange(count) == shelf, held, 0)
    transfer = repair * rng.uniform(0.01, 0.9)
    part = {
        "demand_rate": rate,
        "base_repair_time": repair,
        "transfer_time": transfer,
        "transfer_cost": 3.0,
    }
    found = functools.cache(lambda: pooled(systems, part, stock))
    law = in_pipeline(load, load)
    none = 1.0 if held == 0 else math.fsum(law[held:])
    there = math.fsum(law[:held])
    later = (none - own_back(held, load)) * (1 - share)
    moved = np.where(stock > 0, 0.0, there) + later
    said = "RepairableRBD.spares_allocation "
    names = range(count)
    for way, right in (
        ("shelf", np.where(stock > 0, there, 0.0)),
        ("pool", np.where(stock > 0, 0.0, there)),
        ("wait", np.full(count, none)),
    ):
        yield Answer(
            said + f"met_from {way} in a pool",
            at_bases(found, names, "met_from", way),
            right,
        )
    yield Answer(
        said + "base_backorders in a pool",
        at_bases(found, names, "base_backorders"),
        share * owed((load, load), held)[0] + demand * moved * transfer,
    )
    yield Answer(
        said + "transfer_rate",
        at_bases(found, names, "transfer_rate"),
        demand * moved,
    )
    yield Answer(
        said + "supply_cost_rate with transfers",
        lambda: found().supply_cost_rate,
        3.0 * demand @ moved,
    )


def queue_followed(demand, times, stock, most):
    """A pool with ``stock`` held at one base, state by state: whose parts
    are on order, each back after an exponential time of its base's own
    mean, and whose systems wait, in turn (up to ``most``). How many of
    each base's wait on average, and how many a unit of time are sent
    another base's part in the end."""
    bases = range(len(demand))

    def moves(state):
        order, queue = state
        for base, rate in enumerate(demand):
            after = tuple(n + (j == base) for j, n in enumerate(order))
            if sum(order) < stock:
                yield rate, (after, ()), {}
            elif len(queue) < most:
                yield rate, (after, (*queue, base)), {}
        for base, there in enumerate(order):
            if there:
                after = tuple(n - (j == base) for j, n in enumerate(order))
                sent = {("sent", j): 1.0 for j in queue[:1] if j != base}
                yield there / times[base], (after, queue[1:]), sent

    chain = Chain(
        {((0,) * len(demand), ()): 1.0},
        moves,
        lambda state: {("waits", j): state[1].count(j) for j in bases},
    )
    found = chain.long_run()
    return (
        np.array([found[("waits", j)] for j in bases]),
        np.array([found[("sent", j)] for j in bases]),
    )


@drawn("a Markov chain of whose parts are on order and whose systems wait")
def waiting_in_a_pool_of_unlike_bases(rng):
    """Two bases whose parts are back after exponential times of means up
    to ten times apart: how many of each one's systems wait is exact."""
    systems = rng.integers(1, 10, 2)
    times = 100 * 10 ** rng.uniform(-0.5, 0.5, 2)
    load = 10 ** rng.uniform(-2.0, -0.6)
    rate = load / float(systems @ times)
    held = int(rng.integers(0, 3))
    part = {
        "demand_rate": rate,
        "base_repair_time": {0: float(times[0]), 1: float(times[1])},
        # So short that those on their way count for nothing.
        "transfer_time": 1e-9 * float(times.min()),
    }
    found = functools.cache(lambda: pooled(systems, part, [held, 0]))
    yield Answer(
        "RepairableRBD.spares_allocation base_backorders in a pool",
        at_bases(found, (0, 1), "base_backorders"),
        queue_followed(systems * rate, times, held, 4)[0],
    )


@drawn("the published approximations' equations, by plain substitution")
def pools_over_bases(rng):
    """A pool of two to four bases of their own systems, times and stock:
    behind a depot, its pipeline Sherbrooke's of all of them together; or
    sending outside when none has one. Each shelf's share is Kranenburg's
    either way."""
    count = int(rng.integers(2, 5))
    systems = rng.integers(1, 20, count)
    rate = 1e-3 * 10 ** rng.uniform(-1.5, 0.0)
    demand, share = systems * rate, systems / systems.sum()
    behind = bool(rng.random() < 0.7)
    fraction = rng.uniform(0.0, 0.9, count) if behind else np.ones(count)
    repair, ship = rng.uniform(20.0, 300.0, (2, count))
    alike = bool(rng.random() < 0.5)
    if alike:
        for each in fraction, repair, ship:
            each[:] = each[0]
    depot = float(rng.uniform(50.0, 900.0))
    usual = fraction * repair + (1 - fraction) * ship
    transfer, urgent = usual.min() * rng.uniform(0.01, 0.9, 2)
    held = int(rng.integers(0, 6)) if behind else 0
    stock = rng.integers(0, 4, count)
    method = str(rng.choice(["vari-metric", "metric"]))

    sent = demand * (1 - fraction)
    load = sent.sum() * depot
    waiting, spread = owed((load, load), held) if behind else (0.0, 0.0)
    each = sent / sent.sum() if behind else sent
    loads = demand * usual + each * waiting
    f, own = each.sum(), float(demand @ usual)
    mean = own + f * waiting
    variance = own + f * (1 - f) * waiting + f * f * spread
    pipe = (mean, mean if method == "metric" else variance)
    total = int(stock.sum())
    if behind:
        law = in_pipeline(*pipe)
        none = 1.0 if total == 0 else math.fsum(law[total:])
        waits = math.fsum(in_pipeline(mean, mean)[total:])
        later = none * (1 - own_back(total, mean) / waits) * (1 - share)
        short = share * owed(pipe, total)[0]
    else:
        # Erlang's loss formula: no more on order than the pool holds.
        law = in_pipeline(mean, mean)[: total + 1]
        none, later = law[-1] / math.fsum(law), 0.0
        short = demand * none * urgent
    lent = (1 - none) * split(list(loads), [int(s) for s in stock])
    moved = lent + later

    names = range(count)
    by_base = {
        "base_repair_fraction": dict(zip(names, map(float, fraction))),
        "base_repair_time": dict(zip(names, map(float, repair))),
        "ship_time": dict(zip(names, map(float, ship))),
    }
    part = {
        "demand_rate": rate,
        **by_base,
        "depot_repair_time": depot,
        "transfer_time": transfer,
        "transfer_cost": 3.0,
    }
    if not behind:
        part |= {"emergency_time": urgent, "emergency_cost": 7.0}
    found = functools.cache(
        lambda: pooled(systems, part, stock, held, method=method)
    )
    kind = "" if behind else " with emergencies"
    said = "RepairableRBD.spares_allocation "
    rates = at_bases(found, names, "transfer_rate")
    yield Answer(
        said + "met_from shelf in a pool" + kind,
        at_bases(found, names, "met_from", "shelf"),
        1 - none - lent,
    )
    yield Answer(
        said + "backorders in a pool but those on their way" + kind,
        lambda: found().backorders - sum(rates()) * transfer,
        short.sum(),
    )
    if behind and not alike:
        return  # whose systems wait: the chain above
    yield Answer(
        said + "base_backorders in a pool" + kind,
        at_bases(found, names, "base_backorders"),
        short + demand * moved * transfer,
    )
    yield Answer(said + "transfer_rate" + kind, rates, demand * moved)
    cost = 3.0 * demand @ moved
    if not behind:
        cost += 7.0 * demand.sum() * none
    yield Answer(
        said + "supply_cost_rate with transfers" + kind,
        lambda: found().supply_cost_rate,
        cost,
    )
