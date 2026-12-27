"""Repair-level analysis: whether each part of a fleet, and each module in
it, is repaired at the base, repaired at the depot or thrown away
(``RepairableRBD.repair_levels``).

What a level costs a part over the horizon is its own but for the
equipment: the work, the transport, the new ones bought, the spares held
and the systems that wait for one. The spares are ``_echelons``' (a part
thrown away is one that the depot has back once a new one is delivered),
those that cost the least with the waiting they leave
(``_cheapest_stock``, for a part with modules). The equipment a level
needs is bought once for all the parts that need it there, which is what
makes the parts' levels one question (Basten, Schutten and van der Heijden
2009): ``_cheapest`` answers it exactly, by branch and bound on what is
bought.

A module is handled no nearer the systems than the part it is in, and goes
with a part thrown away.
"""

import itertools
import math
from functools import partial
from typing import (
    Any,
    Dict,
    Hashable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd import (
    _cheapest_stock,
    _echelons,
    _requirements,
    _spares,
)
from repyability.rbd._common import (
    _discount_rate,
    _horizons,
    _present_horizon,
)
from repyability.rbd.results import RepairLevels
from repyability.utils.checks import one_of

#: What can be done with a failed part, from the systems outwards.
LEVELS = ("base", "depot", "discard")
#: The kinds of cost of a part beside the equipment.
KINDS = ("work", "transport", "new", "spares", "waiting")
#: The most branches the search follows before it gives up.
MOST_BRANCHES = 500_000
#: The time in a part's spec that opens each level to it.
_OPENED_BY = {
    "base": "base_repair_time",
    "depot": "depot_repair_time",
    "discard": "lead_time",
}
#: What a part's spec (or a module's) holds here beside its stock's.
_OWN_KEYS = (
    "lead_time",
    "base_repair_cost",
    "depot_repair_cost",
    "discard_cost",
    "ship_cost",
    "base_needs",
    "depot_needs",
    "discard_needs",
)

#: A piece of equipment at a site: its name, and the base's place (the
#: depot's after the last).
_Need = Tuple[Hashable, int]
#: What a way to handle a part costs beside the equipment, and what it
#: needs of that.
_Option = Tuple[float, Sequence[_Need]]


# -- the cheapest levels together --------------------------------------------


def _cheapest(
    options: Sequence[Sequence[_Option]], prices: Mapping[Hashable, float]
) -> Tuple[float, List[int]]:
    """What the parts' cheapest options together cost, each piece of
    equipment they need bought once for its site, and which they are.

    Branch and bound on the equipment: a piece is bought, ruled out or
    still open. Whatever is chosen costs at least what is bought and, for
    each part, the least of its options that need nothing ruled out, with
    the price of an open piece shared among the parts that may still want
    it. Where the options that give that least need no open piece, or that
    least is no less than a choice already found, there is no better one
    along the branch; otherwise it divides on the dearest open piece they
    need."""
    every = [option for part in options for option in part]
    ends = list(itertools.accumulate(map(len, options)))
    starts = [0, *ends[:-1]]
    own = np.array([cost for cost, _ in every])
    wanted = list(dict.fromkeys(need for _, needs in every for need in needs))
    # Pieces that the very same options need are bought together or not at
    # all: one lot.
    needs, lot = np.unique(
        np.array(
            [[need in each for need in wanted] for _, each in every], bool
        ).reshape(len(every), len(wanted)),
        axis=1,
        return_inverse=True,
    )
    price = np.zeros(needs.shape[1])
    np.add.at(price, lot.ravel(), [prices[name] for name, _ in wanted])

    best: Tuple[float, List[int]] = (math.inf, [])
    none = np.zeros(len(price), bool)
    branches, followed = [(none, none)], 0
    while branches:
        bought, out = branches.pop()
        followed += 1
        if followed > MOST_BRANCHES:
            raise NotImplementedError(
                f"The search has followed {MOST_BRANCHES:,} choices of what "
                "equipment to buy without a proof of the cheapest: leave out "
                "the levels that are out of the question (a part's "
                "base_repair_time, depot_repair_time and lead_time each open "
                "one), or analyse parts that share no equipment apart."
            )
        left = np.logical_not(needs[:, out].any(axis=1))
        if not np.logical_or.reduceat(left, starts).all():
            continue
        users = np.logical_or.reduceat(needs & left[:, None], starts).sum(0)
        share = np.where(bought, 0.0, price / np.maximum(users, 1))
        least = np.where(left, own + needs @ share, math.inf)
        picks = [a + int(np.argmin(least[a:b])) for a, b in zip(starts, ends)]
        needed = needs[picks].any(axis=0)
        cost = math.fsum([*own[picks], *price[needed]])
        if cost < best[0]:
            best = cost, picks
        more = needed & ~bought
        if more.any() and math.fsum([*least[picks], *price[bought]]) < best[0]:
            dearest = np.arange(len(price)) == np.argmax(
                np.where(more, price, -1.0)
            )
            branches.append((bought | dearest, out))
            branches.append((bought, out | dearest))
    return best[0], [pick - start for pick, start in zip(best[1], starts)]


# -- what a way costs --------------------------------------------------------


class _Prices(NamedTuple):
    """What each failure of a part (or a module) costs: a repair at each
    base and at the depot, throwing one away (beside the new one), and
    sending one between each base and the depot, one way; and the
    equipment that the work at each level needs."""

    base: np.ndarray
    depot: float
    discard: float
    ship: np.ndarray
    needs: Dict[str, Tuple[Hashable, ...]]


class _Way(NamedTuple):
    """One way to handle a part: its level and its modules', what each
    costs over the horizon beside the equipment (by ``KINDS``), the
    equipment that takes, and the stock held."""

    levels: Dict[Hashable, str]
    costs: Dict[Hashable, Dict[str, float]]
    needs: List[_Need]
    stock: Any

    @property
    def option(self) -> _Option:
        """What it costs beside the equipment, and what it needs of
        that."""
        return (
            math.fsum(
                c for kinds in self.costs.values() for c in kinds.values()
            ),
            self.needs,
        )


def _open(spec: Mapping, nearest: str = LEVELS[0]) -> List[str]:
    """The levels a part (or a module) can be at, from the nearest on:
    those whose time its spec gives."""
    return [
        level
        for level in LEVELS[LEVELS.index(nearest) :]
        if spec.get(_OPENED_BY[level]) is not None
    ]


def _together(
    name: Hashable, spec: Mapping, modules: Mapping[Hashable, Mapping]
) -> Iterator[Dict[Hashable, str]]:
    """Every way the levels of a part and of its modules can go
    together."""
    for level in _open(spec):
        each = [
            [level] if level == "discard" else _open(module, level)
            for module in modules.values()
        ]
        for levels in itertools.product(*each):
            yield {
                name: level,
                **{(name, m): at for m, at in zip(modules, levels)},
            }


def _stocked_as(spec: Mapping, level: str) -> Dict[str, Any]:
    """The spec of a part (or a module) at a level, for its stock."""
    kept = {
        key: value
        for key, value in spec.items()
        if key not in _OWN_KEYS and key != "modules"
    }
    if level != "base":
        kept["base_repair_fraction"] = 0.0
    if level == "discard":
        # The depot has one back once a new one is delivered.
        kept["depot_repair_time"] = spec["lead_time"]
    return kept


def _handled(
    curve: _echelons._Curve, level: str, prices: _Prices
) -> Tuple[Dict[str, float], List[_Need]]:
    """What a part (or a module) costs per unit of time at a level beside
    its stock, by kind, and the equipment that takes, at each site its
    work is done at."""
    item, depot = curve.part, curve.depot.demand
    here = item.demand * item.fraction
    trips = float(item.demand * (1.0 - item.fraction) @ prices.ship)
    shop = [len(here)]
    if level == "discard":
        # Thrown away where it is found, and a new one sent there.
        found = [*np.flatnonzero(item.demand)]
        found += shop if item.shop_demand else []
        return (
            {
                "work": depot * prices.discard,
                "transport": trips,
                "new": depot * item.price,
            },
            [(name, site) for name in prices.needs[level] for site in found],
        )
    at = {"base": [*np.flatnonzero(here)], "depot": shop if depot else []}
    return (
        {
            "work": float(here @ prices.base) + depot * prices.depot,
            "transport": 2.0 * trips,
        },
        [
            (name, site)
            for where, sites in at.items()
            for name in prices.needs[where]
            for site in sites
        ],
    )


def _hold(curve: Any, worth: float) -> float:
    """Hold the spares that cost the least with the waiting they leave,
    where a part always waited for costs ``worth``, and give what that
    waiting costs."""
    if worth > 0.0 and curve.part.modules:
        _cheapest_stock.settle(curve, worth)
    elif worth > 0.0:
        # Each spare that saves more waiting than it costs.
        while (step := curve.step()) is not None and step[0] * worth > 1.0:
            curve.take(step[1])
    return worth * math.fsum(map(curve.short, range(len(curve.part.demand))))


# -- the input ---------------------------------------------------------------


def _specs(parts) -> Dict[Hashable, Mapping]:
    """The parts' specs, their keys checked."""
    specs = _echelons._spec(parts, _echelons._KEYS + _OWN_KEYS)
    for name, spec in specs.items():
        for key, said in (
            ("emergency_time", "emergency orders"),
            ("transfer_time", "spares sent from base to base"),
        ):
            if spec.get(key) is not None:
                raise NotImplementedError(
                    f"Part {name!r}: {said} are not weighed with the levels "
                    f"of repair: leave its {key!r} out here, and give it to "
                    "spares_front with the level found."
                )
    return specs


def _prices(
    spec: Mapping, what: str, sites, equipment: Mapping[Hashable, float]
) -> _Prices:
    """What a part (or a module) costs each time one fails, checked."""
    levels = _open(spec)
    if not levels:
        raise ValueError(
            f"{what} give the time of each level it can be at: its "
            "'base_repair_time', its 'depot_repair_time' or its 'lead_time' "
            "(how long the depot waits for a new one, in place of one "
            "thrown away)."
        )
    for level in ("base", "depot"):
        key = f"{level}_repair_cost"
        if level in levels and spec.get(key) is None:
            raise ValueError(
                f"{what} give its {key!r}, what one repair there costs (0 "
                f"for nothing), beside its {_OPENED_BY[level]!r}."
            )
    needs = {}
    for level in LEVELS:
        given = spec.get(f"{level}_needs")
        given = () if given is None else given
        if not isinstance(given, (list, tuple)):
            raise ValueError(
                f"{what} {level}_needs must be a list of pieces of "
                f"equipment, such as ['bench'], got {given!r}."
            )
        unknown = [name for name in given if name not in equipment]
        if unknown:
            raise ValueError(
                f"{what} {level}_needs names {unknown}, not in equipment "
                f"({list(equipment)}): give what one costs there."
            )
        needs[level] = tuple(dict.fromkeys(given))

    def or_nothing(key: str):
        return 0.0 if spec.get(key) is None else spec[key]

    def number(key: str) -> float:
        return _echelons._number(or_nothing(key), f"{what} {key}", 0.0)

    def by_base(key: str) -> np.ndarray:
        return _echelons._by_base(
            or_nothing(key), f"{what} {key}", sites, 0.0, math.inf
        )

    return _Prices(
        by_base("base_repair_cost"),
        number("depot_repair_cost"),
        number("discard_cost"),
        by_base("ship_cost"),
        needs,
    )


def _equipment(equipment, present: float) -> Dict[Hashable, float]:
    """What one of each piece of equipment costs over the horizon."""
    if equipment is None:
        return {}
    if not isinstance(equipment, Mapping):
        raise ValueError(
            "equipment must be a dict of what each piece costs, such as "
            "{'bench': {'price': 60000.0, 'cost_rate': 0.5}}, got "
            f"{equipment!r}."
        )
    keys, out = ("price", "cost_rate"), {}
    for name, spec in equipment.items():
        if not isinstance(spec, Mapping) or not spec or set(spec) - set(keys):
            raise ValueError(
                f"Equipment {name!r}: give a dict of its 'price' (to buy "
                "one for a site), its 'cost_rate' (to keep one, per unit "
                f"of time) or both, got {spec!r}."
            )
        price, rate = (
            _echelons._number(
                spec.get(key, 0.0), f"Equipment {name!r}: {key}", 0.0
            )
            for key in keys
        )
        out[name] = price + rate * present
    return out


def _present(rbd, horizon, discount_rate) -> float:
    """What 1 per unit of time comes to over the horizon, at its present
    value."""
    rate = _discount_rate(discount_rate)
    if np.ndim(horizon) != 0:
        raise ValueError(
            f"horizon must be one number for repair_levels, got {horizon!r}."
        )
    return float(
        _present_horizon(
            _horizons(horizon, rate),
            rate,
            partial(_requirements._mean_lives, rbd),
        )
    )


def _require_apart(rbd) -> None:
    """Raise where the diagram has sub-systems, or where a system's downtime
    is priced and a part waited for need not put one down: what its waits
    cost would depend on the others'."""
    for node in _spares._nested(rbd):
        raise NotImplementedError(
            f"Node {node!r} is a sub-system, whose parts' levels are not "
            "weighed yet: draw its components in the diagram itself."
        )
    if rbd.downtime_cost_rate and not _echelons._every_part_needed(rbd):
        raise NotImplementedError(
            "repair_levels takes each part waited for as a system down, at "
            "the diagram's downtime_cost_rate, and this diagram can do "
            "without some of its parts: leave out its downtime_cost_rate, "
            "and give the components a 'downtime_cost', what one missing "
            "costs per unit of time."
        )


def require(rbd) -> None:
    """Raise unless the levels of the diagram's parts can be weighed."""
    _require_apart(rbd)
    _echelons.require(rbd)


def _waiting_cost(rbd, part: _echelons._Part) -> float:
    """What a part waited for costs per unit of time: a system down, and
    the component's own (the mean over the components it is)."""
    own = [
        rbd.costs.get(node, {}).get("downtime_cost", 0.0)
        for node in part.nodes
    ]
    return rbd.downtime_cost_rate + math.fsum(own) / max(len(own), 1)


# -- the analysis ------------------------------------------------------------


def repair_levels(
    rbd, bases, parts, horizon, *, equipment, discount_rate, method: str
) -> RepairLevels:
    """See ``RepairableRBD.repair_levels``."""
    one_of("method", method, _echelons.METHODS)
    sites, fleets = _echelons._fleets(bases)
    present = _present(rbd, horizon, discount_rate)
    pieces = _equipment(equipment, present)
    specs = _specs(parts)
    _require_apart(rbd)
    _echelons._drawn(_echelons._Apart(rbd), specs)

    def ways(name: Hashable, spec: Mapping) -> List[_Way]:
        """Every way to handle a part."""
        modules = _echelons._module_specs(
            name, spec, _echelons._MODULE_KEYS + _OWN_KEYS
        )
        prices = {name: _prices(spec, f"Part {name!r}:", sites, pieces)}
        for module, each in modules.items():
            prices[name, module] = _prices(
                each, f"Part {name!r}, module {module!r}:", sites, pieces
            )
        out = []
        for levels in _together(name, spec, modules):
            stocked = _stocked_as(spec, levels[name])
            if modules and levels[name] != "discard":
                stocked["modules"] = {
                    module: _stocked_as(each, levels[name, module])
                    for module, each in modules.items()
                }
            (part,) = _echelons._parts(rbd, fleets, {name: stocked}, sites)
            worth = present * _waiting_cost(rbd, part)
            costs = {item: dict.fromkeys(KINDS, 0.0) for item in levels}
            stock = _echelons._curve(part, method)
            costs[name]["waiting"] = _hold(stock, worth)
            needs: List[_Need] = []
            for curve in stock.stocked():
                item = curve.part.name
                rates, needed = _handled(curve, levels[item], prices[item])
                for kind, rate in rates.items():
                    costs[item][kind] = present * rate
                costs[item]["spares"] = curve.spend()
                needs += needed
            out.append(_Way(levels, costs, needs, stock))
        if not out:
            raise ValueError(
                f"Part {name!r}: a module is repaired where the part is or "
                "beyond, or thrown away, and at none of the part's levels "
                "is every module's time given for one of those: give their "
                "'depot_repair_time' or 'lead_time'."
            )
        return out

    every = [ways(name, spec) for name, spec in specs.items()]

    options = [[way.option for way in each] for each in every]
    total, picks = _cheapest(options, pieces)
    chosen = [each[pick] for each, pick in zip(every, picks)]
    alternatives: Dict[Hashable, Dict[str, float]] = {}
    for i, each in enumerate(every):
        for item in each[0].levels:
            alternatives[item] = {
                level: _cheapest(
                    [*options[:i], there, *options[i + 1 :]], pieces
                )[0]
                for level in LEVELS
                if (
                    there := [
                        way.option for way in each if way.levels[item] == level
                    ]
                )
            }
    bought = {need for way in chosen for need in way.needs}
    held = [
        [name for name in pieces if (name, site) in bought]
        for site in range(len(sites) + 1)
    ]
    return RepairLevels(
        levels={i: level for w in chosen for i, level in w.levels.items()},
        total_cost=total,
        alternatives=alternatives,
        part_costs={i: kinds for w in chosen for i, kinds in w.costs.items()},
        equipment_costs={
            name: number * cost
            for name, cost in pieces.items()
            if (number := sum(name in there for there in held))
        },
        base_equipment=dict(zip(sites, held)),
        depot_equipment=held[-1],
        stock=_echelons._allocation(
            sites,
            fleets,
            [way.stock for way in chosen],
            method,
            None if _echelons._every_part_needed(rbd) else rbd,
            "cost",
        ),
    )
