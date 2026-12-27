"""Shelves of spares and sub-systems (the maintenance README's UC-236): a
sub-system's own tasks, tests and crews with a shelf, a shelf any number of
levels down, and one drawn on at several levels, each against the same system
drawn flat."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd import _shelves

E = surv.Exponential.from_params
W = surv.Weibull.from_params
FIXED = surv.ExactEventTime.from_params
PLAIN = {"control_variate": False, "conditional": False}


def in_series(parts, **options):
    names = list(parts)
    return RepairableRBD(
        list(zip(["s", *names], [*names, "t"])), parts, **options
    )


def inside(parts, name="q"):
    """The sub-system of ``parts`` as a component, and what its components
    are called above it."""
    return {name: in_series(parts)}, {part: (name, part) for part in parts}


def shelved(rbd, of, stock, lead):
    names = set(of.values())
    return _shelves.shelved(
        rbd,
        _shelves.Shelves({n: _shelves.shelf(stock, lead) for n in names}, of),
    )


def changes(rbd, horizon):
    """The one history of a system whose times are all fixed."""
    lines = rbd.simulate_timelines(horizon, mc_samples=1, seed=0)
    return [round(float(t), 6) for t in lines.system[0].changes]


# -- histories, exactly ------------------------------------------------------


def fixed_parts(rng, kind):
    """Three units of fixed lives and repairs, no two of whose dates fall at
    one time but by chance, under a kind of maintenance."""

    def unit(**more):
        return {
            "reliability": FIXED(float(rng.uniform(300, 1200))),
            "repairability": FIXED(float(rng.uniform(5, 60))),
            **more,
        }

    def task(**more):
        return {
            "duration": FIXED(float(rng.uniform(2, 20))),
            "interval": float(rng.uniform(250, 900)),
            **more,
        }

    options = {}
    if kind == "plain":
        parts = {n: unit() for n in "abc"}
    elif kind == "by age and on dates":
        parts = {
            "a": unit(preventive=task()),
            "b": unit(preventive=task(policy="block")),
            "c": unit(),
        }
    elif kind == "on condition":
        parts = {
            "a": unit(preventive=task(policy="condition", threshold=0.5)),
            "b": unit(),
            "c": unit(preventive=task(policy="condition", threshold=0.5)),
        }
    elif kind == "tested":
        parts = {
            "a": unit(inspection=task()),
            "b": unit(inspection={"interval": 330.0}),
            "c": unit(),
        }
    elif kind == "tested, one crew":
        parts = {
            "a": unit(inspection=task()),
            "b": unit(inspection={"interval": 330.0}),
            "c": unit(),
        }
        options = {"repair_crews": 1}
    elif kind == "a group":
        early = {"opportunity": 150.0}
        parts = {
            "a": unit(preventive=task(**early), group="g"),
            "b": unit(preventive=task(**early), group="g"),
            "c": unit(group="g"),
        }
        options = {"maintenance_groups": {"g": {}}}
    return parts, options


KINDS = [
    "plain",
    "by age and on dates",
    "on condition",
    "tested",
    "tested, one crew",
    "a group",
]


@pytest.mark.parametrize("kind", KINDS)
def test_a_sub_system_s_shelves_are_the_flat_system_s(kind):
    # Three units in a sub-system, and again two levels down, with a shelf
    # of their own each or one for all of them.
    seen = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        parts, options = fixed_parts(rng, kind)
        stock, lead = int(rng.integers(0, 3)), float(rng.uniform(50, 600))
        each = bool(seed % 2)
        of = {n: n if each else "all" for n in parts}
        flat = in_series(parts, **options)
        found = changes(shelved(flat, of, stock, lead), 6000.0)
        seen += len(found)
        once = in_series({"q": in_series(parts, **options)})
        above = {("q", n): shelf for n, shelf in of.items()}
        assert changes(shelved(once, above, stock, lead), 6000.0) == found
        twice = in_series({"r": once})
        above = {("r", key): shelf for key, shelf in above.items()}
        assert changes(shelved(twice, above, stock, lead), 6000.0) == found
    assert seen > 150


@pytest.mark.parametrize("kind", KINDS)
def test_a_shelf_across_levels_is_the_flat_system_s(kind):
    # The three units in a sub-system, one more at the top, one more in
    # another sub-system and one two levels down, all off one shelf: each
    # demand is met in its turn.
    waited = 0
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        parts, options = fixed_parts(rng, kind)
        others = {
            n: {
                "reliability": FIXED(float(rng.uniform(300, 1200))),
                "repairability": FIXED(float(rng.uniform(5, 60))),
            }
            for n in "xyz"
        }
        crewed = options.pop("repair_crews", None)
        stock, lead = int(rng.integers(1, 4)), float(rng.uniform(50, 600))
        limit = {} if crewed is None else {"repair_crews": crewed}
        nested = in_series(
            {
                "x": others["x"],
                "q": in_series(parts, **options, **limit),
                "r": in_series(
                    {"y": others["y"], "u": in_series({"z": others["z"]})}
                ),
            }
        )
        of = {
            "x": "all",
            **{("q", n): "all" for n in parts},
            ("r", "y"): "all",
            ("r", ("u", "z")): "all",
        }
        if crewed is not None:
            # A crew for the three alone, which one diagram cannot say: the
            # sub-system beside the others drawn flat, off the same shelf.
            alone = in_series(
                {"x": others["x"], "q": in_series(parts, **options, **limit)}
                | {n: others[n] for n in "yz"}
            )
            theirs = {n: "all" for n in "xyz"}
            theirs |= {("q", n): "all" for n in parts}
        else:
            alone = in_series({**parts, **others}, **options)
            theirs = dict.fromkeys(alone.components, "all")
        if seed % 2:
            # y has spares enough: of its sub-system z alone, a level further
            # down, draws on the shelf.
            del of[("r", "y")], theirs["y"]
        flat = changes(shelved(alone, theirs, stock, lead), 6000.0)
        assert changes(shelved(nested, of, stock, lead), 6000.0) == flat
        waited += flat != changes(shelved(alone, theirs, 99, lead), 6000.0)
    assert waited > 6


@pytest.mark.parametrize("kind", ["by age and on dates", "tested", "a group"])
def test_the_planned_downtime_of_a_sub_system_in_step(kind):
    # Told apart from the unplanned as in the flat system, a level down and
    # two.
    planned = 0.0
    for seed in range(25):
        rng = np.random.default_rng(200 + seed)
        parts, options = fixed_parts(rng, kind)
        x = {
            "reliability": FIXED(float(rng.uniform(300, 1200))),
            "repairability": FIXED(20.0),
        }
        flat = in_series({"x": x, **parts}, **options)
        nested = in_series({"x": x, "q": in_series(parts, **options)})
        deeper = in_series(
            {"x": x, "r": in_series({"q": in_series(parts, **options)})}
        )
        found = [
            shelved(rbd, of, 1, 400.0).availability(
                5000.0, mc_samples=1, seed=0, **PLAIN
            )
            for rbd, of in (
                (flat, dict.fromkeys(flat.components, "all")),
                (nested, {"x": "all", **{("q", n): "all" for n in parts}}),
                (
                    deeper,
                    {"x": "all", **{("r", ("q", n)): "all" for n in parts}},
                ),
            )
        ]
        a = found[0]
        for b in found[1:]:
            assert a.system_uptime == pytest.approx(b.system_uptime, rel=1e-12)
            assert a.system_unplanned_downtime == pytest.approx(
                b.system_unplanned_downtime, rel=1e-9
            )
        planned += a.system_planned_downtime
    assert planned > 500.0


def test_demands_at_one_instant_by_hand():
    # x, at the top, and a, in a sub-system, both last 1,000 h, with one
    # spare: x's failure is taken first, and a waits 300 h. Two sub-systems'
    # are taken in the diagram's order.
    unit = {"reliability": FIXED(1000.0), "repairability": "instant"}
    rbd = in_series({"q": in_series({"a": unit}), "x": unit})
    lines = shelved(rbd, {"x": "s", ("q", "a"): "s"}, 1, 300.0)
    lines = lines.simulate_timelines(1500.0, mc_samples=1, seed=0)
    assert list(lines.components["q"][0].changes) == [1000.0, 1300.0]
    assert lines.components["x"][0].downtime == 0.0
    rbd = in_series({"r": in_series({"a": unit}), "q": in_series({"a": unit})})
    lines = shelved(rbd, {("q", "a"): "s", ("r", "a"): "s"}, 1, 300.0)
    lines = lines.simulate_timelines(1500.0, mc_samples=1, seed=0)
    assert lines.components["r"][0].downtime == 0.0
    assert list(lines.components["q"][0].changes) == [1000.0, 1300.0]


# -- lives that vary ---------------------------------------------------------


def drawn_parts(kind):
    unit = {"reliability": W([1000.0, 2.0]), "repairability": E([0.05])}
    task = {"interval": 400.0, "duration": E([0.2])}
    early = {**task, "interval": 600.0, "opportunity": 200.0}
    looked = {"interval": 100.0, "policy": "condition", "threshold": 0.05}
    return {
        "plain": ({"a": unit, "b": unit}, {}),
        "by age": ({"a": {**unit, "preventive": task}, "b": unit}, {}),
        "on condition": ({"a": {**unit, "preventive": looked}, "b": unit}, {}),
        "tested, one crew": (
            {
                "a": {**unit, "inspection": {**task, "interval": 100.0}},
                "b": unit,
            },
            {"repair_crews": 1},
        ),
        "a group": (
            {
                "a": {**unit, "preventive": early, "group": "g"},
                "b": {**unit, "group": "g"},
            },
            {"maintenance_groups": {"g": {}}},
        ),
        "standby": (
            {"a": {**unit, "standby": {"units": 2, "k": 1}}, "b": unit},
            {},
        ),
        "dead on arrival, and some never fail": (
            {
                "a": {
                    **unit,
                    "reliability": W([800.0, 1.5], f0=0.1, lfp_p=0.9),
                },
                "b": {**unit, "repairability": "instant"},
            },
            {},
        ),
    }[kind]


VARIED = [
    "plain",
    "by age",
    "on condition",
    "tested, one crew",
    "a group",
    "standby",
    "dead on arrival, and some never fail",
]


@pytest.mark.parametrize("kind", VARIED)
def test_lives_that_vary(kind):
    parts, options = drawn_parts(kind)
    x = {"reliability": W([900.0, 1.5]), "repairability": E([0.1])}
    how = {"mc_samples": 400, "seed": 3, **PLAIN}
    nested = in_series({"x": x, "q": in_series(parts, **options)})
    inner = {("q", "a"): "s"}
    # Alone on its shelf, a sub-system runs ahead of its parent; made to go
    # in step (by a demand from outside that never comes), it gives the very
    # same runs.
    never = {**x, "reliability": E([1e-300])}
    beside = in_series({"x": x, "n": never, "q": nested.components["q"]})
    ahead = shelved(beside, inner, 1, 500.0).availability(8000.0, **how)
    in_step = shelved(beside, {**inner, "n": "s"}, 1, 500.0)
    assert np.array_equal(
        ahead.uptimes, in_step.availability(8000.0, **how).uptimes
    )
    # Off one shelf with the top's, against the system drawn flat, within 5
    # standard errors.
    if "repair_crews" in options:
        return  # (a crew of the sub-system's own, which flat it has not)
    flat = in_series({"x": x, **parts}, **options)
    ours, theirs = (
        np.asarray(
            shelved(rbd, of, 1, 500.0)
            .availability(8000.0, **{**how, "mc_samples": 2000, "seed": seed})
            .uptimes
        )
        for rbd, of, seed in (
            (nested, {**inner, "x": "s"}, 5),
            (flat, {"a": "s", "x": "s"}, 6),
        )
    )
    error = math.sqrt((ours.var(ddof=1) + theirs.var(ddof=1)) / 2000)
    assert abs(ours.mean() - theirs.mean()) < 5 * error


# -- the stock to hold, and the spec's own -----------------------------------


def test_the_stock_of_a_part_used_at_two_levels():
    # Nothing ordered comes in the window: a part's demands are the exact
    # count of its three units', at whatever level.
    unit = {"reliability": E([1e-3]), "repairability": "instant"}
    skid = in_series({"p1": unit, "p2": unit})
    rbd = in_series({"p": unit, "skid": skid})
    part = {"pump": ["p", ("skid", "p1"), ("skid", "p2")]}
    found = rbd.spares_stock(
        1e6,
        method="simulate",
        horizon=1000.0,
        no_stockout=0.9,
        parts=part,
        mc_samples=4000,
        seed=2,
    )["pump"]
    used = rbd.spares_demand(1000.0, parts=part)["pump"]
    assert found.members == tuple(part["pump"])
    for stock, values in found.by_stock.items():
        right = used.covered(stock)
        assert abs(values["no_stockout"] - right) < 5 * math.sqrt(
            right * (1 - right) / 4000
        )
    # Poisson of mean 3: six are enough for 0.9665, five for 0.9161.
    assert used.covered(5) == pytest.approx(0.9161, abs=1e-4)
    assert found.stock == 5


def test_a_spec_s_shelf_any_number_of_levels_down():
    unit = {"reliability": E([1e-3]), "repairability": E([0.1])}
    held = {
        **unit,
        "spares": {"stock": 0, "lead_time": 200.0},
        "inspection": {"interval": 50.0},
    }
    inner = in_series({"a": held, "b": unit}, repair_crews=1)
    rbd = in_series({"r": in_series({"q": inner}), "x": unit})
    assert _shelves.of(rbd).of == {
        ("r", ("q", "a")): _shelves.Own(("r", ("q", "a")))
    }
    how = {"mc_samples": 300, "seed": 4}
    run = rbd.availability(5000.0, **how)
    back = RepairableRBD.from_json(rbd.to_json())
    assert np.array_equal(
        back.availability(5000.0, **how).uptimes, run.uptimes
    )
    with pytest.raises(NotImplementedError, match="shelf of spares"):
        rbd.mean_availability()
    # And its stock is sized by name.
    sized = rbd.spares_stock(
        200.0,
        method="simulate",
        horizon=1000.0,
        fill_rate=0.5,
        mc_samples=200,
        seed=1,
    )
    assert ("r", ("q", "a")) in sized
