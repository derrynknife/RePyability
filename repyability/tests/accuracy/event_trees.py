"""Event trees: every state of the events counted, each along its path."""

import functools
import itertools
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import scipy.stats as st
import surpyval as surv

from repyability import EventTree, FaultTree
from repyability.tests.accuracy import any_life, repairable, unrepaired
from repyability.tests.accuracy.standard import (
    Answer,
    drawn,
    problem,
    within,
)
from repyability.tests.accuracy.systems import System, Unit
from repyability.tests.accuracy.transform import Repaired, agreed
from repyability.tests.accuracy.unrepaired import slopes_beside

S, F = "success", "failure"
EXPONENTIAL = surv.Exponential.from_params

NASA = (
    "Probabilistic Risk Assessment Procedures Guide for NASA Managers and "
    "Practitioners, NASA/SP-2011-3421, second edition, December 2011"
)
REPAIR = "mean repair or task, as a share of the mean life"
COUNTED = "every state of the events counted, in exact fractions"


# -- the right answers --------------------------------------------------------


def holds(formula, occurred) -> bool:
    """Whether a formula holds once the events ``occurred`` have: an
    event's name, or a gate, ``("or" | "and" | "not", inputs)`` or
    ``("vote", k, inputs)``."""
    if isinstance(formula, str):
        return formula in occurred
    kind, *k, inputs = formula
    true = sum(holds(x, occurred) for x in inputs)
    if kind == "not":
        return not true
    return true >= (k[0] if k else {"or": 1, "and": len(inputs)}[kind])


def counted(formulas, paths, chances) -> dict:
    """``{path: probability}``: every state of the events, from each one's
    chances ``(of not occurring, of occurring)``, counted on the paths on
    which each heading does as its formula says (or is not asked). The
    chances are fractions, or arrays of them, one for each time."""
    found = dict.fromkeys(paths, Fraction(0))
    for state in itertools.product((False, True), repeat=len(chances)):
        weight = math.prod(
            each[occurs] for each, occurs in zip(chances.values(), state)
        )
        occurred = {e for e, occurs in zip(chances, state) if occurs}
        fails = [holds(formula, occurred) for formula in formulas]
        for path in paths:
            if all(b is None or (b == F) == f for b, f in zip(path, fails)):
                found[path] = found[path] + weight
    return found


def by_outcome(sequences, paths) -> dict:
    """``{outcome: value}``, the sum of its sequences'."""
    found = dict.fromkeys(paths.values(), Fraction(0))
    for path, value in sequences.items():
        found[paths[path]] = found[paths[path]] + value
    return found


def both(q) -> tuple:
    """The chances of an event of probability ``q``."""
    return 1 - Fraction(q), Fraction(q)


def values(found) -> list:
    return [float(x) for x in found.values()]


def own_size(right, parts):
    """What a difference of two parts is held to: its own size,
    or its parts' where they cancel to 0 and only their rounding is left."""
    return np.where(right, np.abs(right), parts)


# -- trees drawn --------------------------------------------------------------


def a_formula(rng, events, depth=2):
    """A gate over two or three of the ``events`` (one, for a NOT), some of
    its inputs gates of their own."""
    names = rng.choice(events, size=rng.integers(2, 4), replace=False)
    inputs = [
        (
            a_formula(rng, events, depth - 1)
            if depth > 1 and rng.random() < 0.4
            else str(name)
        )
        for name in names
    ]
    kind = str(
        rng.choice(["or", "and", "vote", "not"], p=[0.4, 0.3, 0.2, 0.1])
    )
    if kind == "not":
        return (kind, inputs[:1])
    return ("vote", 2, inputs) if kind == "vote" else (kind, inputs)


def events_of(formulas) -> list:
    """The events the formulas ask about, in order."""

    def of(formula):
        if isinstance(formula, str):
            return {formula}
        return set().union(*map(of, formula[-1]))

    return sorted(set().union(*map(of, formulas)))


def fault_tree(formula, models, uncertainty=None) -> FaultTree:
    """The fault tree of a formula, its gates numbered."""
    gates: dict = {}

    def gate(formula) -> str:
        name = f"G{len(gates)}"
        gates[name] = ()  # keeps its number
        *kind, inputs = formula
        gates[name] = (
            *kind,
            [x if isinstance(x, str) else gate(x) for x in inputs],
        )
        return name

    top = gate(formula)
    events = {e: models[e] for e in events_of([formula])}
    return FaultTree(gates, events, top, uncertainty=uncertainty)


def paths_over(rng, n) -> dict:
    """Paths over ``n`` headings, each heading in turn asked or passed by,
    to three outcomes: drawn again until every heading is asked on some
    path, and the paths do not all end alike."""

    def on(path):
        if len(path) == n:
            return [path]
        if rng.random() < 0.25:
            return on((*path, None))
        return on((*path, S)) + on((*path, F))

    while True:
        paths = {path: str(rng.choice(["A", "B", "C"])) for path in on(())}
        if all(map(any, zip(*paths))) and len(set(paths.values())) > 1:
            return paths


class Drawn:
    """An event tree of two to four headings, each a fault tree of OR, AND,
    VOTE and NOT gates over the same few events or a probability of its
    own, with consequences of some outcomes; and its frequencies, with
    every state of its events counted."""

    def __init__(self, rng):
        events = [f"e{i}" for i in range(rng.integers(3, 7))]
        q = {e: float(10 ** rng.uniform(-6, -0.2)) for e in events}
        self.formulas, headings = [], []
        for i in range(rng.integers(2, 5)):
            name = f"H{i}"
            if rng.random() < 0.25:
                q[name] = float(10 ** rng.uniform(-4, -0.2))
                self.formulas.append(name)
                headings.append((name, q[name]))
            else:
                self.formulas.append(a_formula(rng, events))
                headings.append((name, fault_tree(self.formulas[-1], q)))
        self.q = {e: Fraction(q[e]) for e in events_of(self.formulas)}
        self.chances = {e: both(q) for e, q in self.q.items()}
        self.paths = paths_over(rng, len(headings))
        ends = list(dict.fromkeys(self.paths.values()))
        costs = {
            end: float(10 ** rng.uniform(-1, 3))
            for end in ends
            if end == ends[0] or rng.random() < 0.7
        }
        self.costs = {end: Fraction(costs.get(end, 0.0)) for end in ends}
        rate = float(10 ** rng.uniform(-6, 0))
        self.rate = Fraction(rate)
        self.tree = EventTree(rate, headings, self.paths, costs)

    def sequences(self, **held) -> dict:
        """``{path: frequency}``, the events ``held`` at a probability
        given."""
        held = {e: both(q) for e, q in held.items()}
        found = counted(self.formulas, self.paths, {**self.chances, **held})
        return {path: self.rate * p for path, p in found.items()}

    def outcomes(self, **held) -> dict:
        return by_outcome(self.sequences(**held), self.paths)

    def an_outcome(self, rng) -> tuple:
        """An outcome that comes about, its frequency, and that with each
        event certain and with it impossible."""
        frequencies = self.outcomes()
        outcome = str(rng.choice([o for o, f in frequencies.items() if f]))
        one, none = (
            {e: self.outcomes(**{e: at})[outcome] for e in self.q}
            for at in (1, 0)
        )
        return outcome, frequencies[outcome], one, none


# -- published ----------------------------------------------------------------


@problem(f"published: {NASA}, Table 3-1 (p. 3-7); each sequence by hand")
def hydrazine_leak():
    """A leak of a thruster's hydrazine, once in 100 missions, which a
    controller and two transducers detect and two valves isolate, unless it
    is upstream of them: how often it loses the vehicle. The event tree is
    the guide's Figure 3-7 (p. 3-16), and the fault trees, which share the
    controller, its Figure 3-9 (p. 3-18)."""
    detection = FaultTree(
        {
            "not detected": ("or", ["controller", "common cause", "both"]),
            "both": ("and", ["transducer 1", "transducer 2"]),
        },
        {
            "controller": 1e-4,
            "common cause": 1e-4,
            "transducer 1": 1e-3,
            "transducer 2": 1e-3,
        },
    )
    isolation = FaultTree(
        {
            "not isolated": ("or", ["upstream", "downstream"]),
            "downstream": ("and", ["not upstream", "valves"]),
            "not upstream": ("not", ["upstream"]),
            "valves": ("or", ["controller", "valve 1", "valve 2"]),
        },
        {
            "upstream": 0.1,
            "controller": 1e-4,
            "valve 1": 1e-3,
            "valve 2": 1e-3,
        },
    )
    tree = EventTree(
        1e-2,
        [
            ("detection", detection),
            ("isolation", isolation),
            ("avionics, leak isolated", 1e-5),
            ("avionics, leak not isolated", 0.1),
        ],
        {
            (S, S, S, None): "vehicle kept",
            (S, S, F, None): "vehicle lost",
            (S, F, None, S): "vehicle kept",
            (S, F, None, F): "vehicle lost",
            (F, None, None, S): "vehicle kept",
            (F, None, None, F): "vehicle lost",
        },
    )
    yield Answer(
        "EventTree.outcome_frequencies",
        tree.outcome_frequencies().frequencies["vehicle lost"],
        1.02e-4,
    )
    # Where the leak is detected the controller works: only a valve fails.
    detected = 1e-2 * (1 - 1e-4) ** 2 * (1 - 1e-3**2)
    missed = 1e-2 - detected
    isolated = 0.9 * (1 - 1e-3) ** 2
    yield Answer(
        "EventTree.sequence_frequencies",
        values(tree.sequence_frequencies().frequencies),
        [
            detected * isolated * (1 - 1e-5),
            detected * isolated * 1e-5,
            detected * (1 - isolated) * 0.9,
            detected * (1 - isolated) * 0.1,
            missed * 0.9,
            missed * 0.1,
        ],
    )


@problem(f"published: {NASA}, Table 13-5 (p. 13-16)")
def two_systems():
    """An initiating event after which two systems fail: the frequency by
    the sequence's minimal cut sets, added up as the guide does, as it is
    and with each event certain and impossible. The probabilities are its
    Table 12-1 (p. 12-8) and the cut sets its equation 13-18 (p. 13-15)."""
    system_a = FaultTree(
        {
            "A": ("or", ["ACC", "trains"]),
            "trains": ("and", ["train 1", "train 2"]),
            "train 1": ("or", ["A11", "A12"]),
            "train 2": ("or", ["A21", "A22"]),
        },
        {"ACC": 3e-3, "A11": 1e-2, "A12": 3e-2, "A21": 2e-2, "A22": 3e-2},
    )
    system_b = FaultTree(
        {"B": ("or", ["B11", "B12"])}, {"B11": 2e-2, "B12": 4e-2}
    )
    tree = EventTree(1e-3, [("System A", system_a), ("System B", system_b)])
    cut_sets = [
        cut.occurred for cut in tree.sequence_tree((F, F)).prime_implicants()
    ]
    yield Answer("EventTree.sequence_tree cut_sets", len(cut_sets), 10)

    def frequency(tree):
        return tree.frequency * sum(
            math.prod(tree.events[e] for e in cut) for cut in cut_sets
        )

    yield Answer("EventTree.sequence_tree cut_sets", frequency(tree), 3.00e-7)
    printed = {
        "A11": (3.27e-6, 2.70e-7),
        "A12": (3.21e-6, 2.10e-7),
        "A21": (2.65e-6, 2.52e-7),
        "A22": (2.63e-6, 2.28e-7),
        "B11": (5.20e-6, 2.00e-7),
        "ACC": (6.01e-5, 1.20e-7),
        "B12": (5.10e-6, 1.00e-7),
    }
    yield Answer(
        "EventTree.with_levers",
        [
            [frequency(tree.with_levers({(e, "p"): p})) for p in (1.0, 0.0)]
            for e in printed
        ],
        list(printed.values()),
    )


# -- every state counted ------------------------------------------------------


@drawn(COUNTED)
def frequencies(rng):
    """The probability and the frequency of each sequence and the frequency
    of each outcome, of the tree and of the one its Open-PSA file reads
    as; and a sequence's frequency as other tools have it, its headings
    taken as independent, or without the ones that succeed."""
    x = Drawn(rng)
    right = x.sequences()
    yield Answer(
        "EventTree.sequence_probabilities",
        values(x.tree.sequence_probabilities().probabilities),
        [float(f / x.rate) for f in right.values()],
    )
    yield Answer(
        "EventTree.sequence_frequencies",
        values(x.tree.sequence_frequencies().frequencies),
        values(right),
    )
    read = EventTree.from_open_psa(x.tree.to_open_psa())
    for result, tree in (
        ("EventTree.outcome_frequencies", x.tree),
        ("EventTree.from_open_psa", read),
    ):
        given = tree.outcome_frequencies().frequencies
        yield Answer(
            result, [given[end] for end in x.costs], values(x.outcomes())
        )
    fails = [counted([f], [(F,)], x.chances)[F,] for f in x.formulas]
    failures = {
        path: tuple(b if b == F else None for b in path) for path in x.paths
    }
    together = counted(x.formulas, set(failures.values()), x.chances)
    for approximation, approximate in (
        (
            "independent",
            [
                math.prod(
                    q if b == F else 1 - q for q, b in zip(fails, path) if b
                )
                for path in x.paths
            ],
        ),
        ("rare_event", [together[failures[path]] for path in x.paths]),
    ):
        yield Answer(
            f"EventTree.sequence_frequencies {approximation}",
            values(
                x.tree.sequence_frequencies(
                    approximation=approximation
                ).frequencies
            ),
            [float(x.rate * p) for p in approximate],
        )


@drawn(COUNTED)
def importances(rng):
    """Every measure of each event's importance to an outcome, by its
    definition, from the outcome's frequency with the event certain and
    with it impossible."""
    x = Drawn(rng)
    outcome, f, one, none = x.an_outcome(rng)
    table = x.tree.importances(outcome).measures
    for name, measure in {
        "birnbaum_importance": lambda e: one[e] - none[e],
        "improvement_potential": lambda e: f - none[e],
        "risk_achievement_worth": lambda e: one[e] / f,
        "risk_reduction_worth": lambda e: f / none[e] if none[e] else math.inf,
        "criticality_importance": lambda e: (one[e] - none[e]) * x.q[e] / f,
        "fussell_vesely": lambda e: (f - none[e]) / f,
    }.items():
        right = [float(measure(e)) for e in x.q]
        given = getattr(x.tree, name)(outcome)
        yield Answer(f"EventTree.{name}", [given[e] for e in x.q], right)
        yield Answer(
            f"EventTree.importances {name}",
            [table[name][e] for e in x.q],
            right,
        )


@drawn(COUNTED)
def levers(rng):
    """How an outcome's frequency moves with the initiating event's
    frequency and each event's probability: its slopes, its ends with each
    a tenth less and a tenth more, and what halving one of them does."""
    x = Drawn(rng)
    outcome, f, one, none = x.an_outcome(rng)
    slopes = x.tree.parameter_sensitivity(outcome)
    given = [float(x.rate) * slopes[None]["frequency"]]
    given += [float(q) * slopes[e]["p"] for e, q in x.q.items()]
    right = [f, *(q * (one[e] - none[e]) for e, q in x.q.items())]
    right = np.array(right, dtype=float)
    yield Answer(
        "EventTree.parameter_sensitivity",
        given,
        right,
        size=slopes_beside(right, float(f)),
    )

    def at(event, share):
        """The frequency with a number at a ``share`` of what it is."""
        if event is None:
            return f * share
        q = min(x.q[event] * share, 1)
        return q * one[event] + (1 - q) * none[event]

    rows = x.tree.tornado(outcome).rows
    yield Answer(
        "EventTree.tornado",
        [[row.value_low, row.value_high] for row in rows],
        [
            [float(at(row.key, Fraction(tenths, 10))) for tenths in (9, 11)]
            for row in rows
        ],
    )
    event = str(rng.choice(list(x.q)))
    half = x.q[event] / 2
    halved = x.tree.with_levers({(event, "p"): float(half)})
    given = halved.outcome_frequencies().frequencies
    yield Answer(
        "EventTree.with_levers",
        [given[end] for end in x.costs],
        values(x.outcomes(**{event: half})),
    )
    after = at(event, Fraction(1, 2))
    yield Answer(
        "EventTree.compare",
        x.tree.compare(halved, outcome).estimate,
        float(f - after),
        size=own_size(float(f - after), float(f + after)),
    )


@drawn(COUNTED)
def consequences(rng):
    """What the outcomes cost: the expected consequence, each outcome's
    part and share of it, and how often it is as much or more."""
    x = Drawn(rng)
    right = x.outcomes()
    parts = {end: right[end] * cost for end, cost in x.costs.items()}
    total = sum(parts.values())
    risk = x.tree.expected_consequence()
    yield Answer("EventTree.expected_consequence total", risk.total, total)
    yield Answer(
        "EventTree.expected_consequence contributions",
        [risk.contributions[end] for end in x.costs],
        values(parts),
    )
    if total:
        yield Answer(
            "EventTree.expected_consequence shares",
            [risk.shares[end] for end in x.costs],
            [float(part / total) for part in parts.values()],
        )
    curve = x.tree.exceedance_frequencies()
    levels = sorted({cost for cost in x.costs.values() if cost})
    between = [level * Fraction(9, 10) for level in levels]
    for asked, given in (
        (levels, curve.frequencies),
        (between, curve.at([float(level) for level in between])),
    ):
        yield Answer(
            "EventTree.exceedance_frequencies",
            given,
            [
                float(sum(right[o] for o, c in x.costs.items() if c >= level))
                for level in asked
            ],
        )


# -- over time ----------------------------------------------------------------


def over_time(rng, formulas, models, chances, moved, times, started=(1, 1)):
    """A tree of the ``formulas`` over events of these ``models``: how often
    each path is taken at the ``times``, and an outcome's slope with each
    number of ``moved``, for a change in proportion to its value, so the
    same in any unit. ``started`` is the initiating event, and how often it
    happens.

    The right answers count every state of the events, from each one's own
    ``chances`` at the times (of not having occurred, and of having) and
    ``moved``: ``{(event, name): (value, slope)}``, the slope of the event's
    chance times the value."""
    paths = paths_over(rng, len(formulas))
    outcome = str(rng.choice(list(paths.values())))
    initiator, rate = started
    tree = EventTree(
        initiator,
        [(f"H{i}", fault_tree(f, models)) for i, f in enumerate(formulas)],
        paths,
    )

    def frequencies():
        found = tree.sequence_frequencies(times).frequencies
        return [found[path] for path in paths]

    def slopes():
        found = tree.parameter_sensitivity(outcome, times)
        return [
            value * found[event][name]
            for (event, name), (value, _) in moved.items()
        ]

    def floats(x):
        return np.asarray(x, float) * np.ones(len(times))

    exact = {
        e: tuple(np.array([Fraction(x) for x in each]) for each in two)
        for e, two in chances.items()
    }
    sequences = counted(formulas, paths, exact)
    yield Answer(
        "EventTree.sequence_frequencies",
        frequencies,
        [rate * floats(p) for p in sequences.values()],
    )
    right = []
    for (event, _), (_, slope) in moved.items():
        one, none = (
            by_outcome(
                counted(formulas, paths, {**exact, event: held}), paths
            )[outcome]
            for held in ((0, 1), (1, 0))
        )
        right.append(rate * floats(one - none) * slope)
    if moved:
        often = rate * floats(by_outcome(sequences, paths)[outcome])
        yield Answer(
            "EventTree.parameter_sensitivity",
            slopes,
            right,
            size=slopes_beside(right, often),
        )


@drawn("every state of the events counted, each life's formula written out")
def lives(rng):
    """Headings that share events with a life of any kind in the range (at
    times with some dead on arrival, some that never fail or a time before
    which none does), from a ten-thousandth of a mean life to a hundred."""
    formulas = [a_formula(rng, list("abcd")) for _ in range(3)]
    each = {e: unrepaired.a_life(rng) for e in events_of(formulas)}
    longest = max(life.mean for life in each.values())
    times = unrepaired.drawn_times(rng, longest)
    moved = {}
    for e, life in each.items():
        for name in life.names:
            # A LogNormal's mu is the log of a time already.
            value = 1.0 if name == "mu" else life.number(name)
            moved[e, name] = value, -value * life.slope(name, times)
    yield from over_time(
        rng,
        formulas,
        {e: life.model() for e, life in each.items()},
        {
            e: (life.lasts(times), life.fails(times))
            for e, life in each.items()
        },
        moved,
        times,
    )


def followed(unit, step, times) -> tuple:
    """The chances that a unit is up and that it is down at the ``times``,
    whole numbers of steps, by its chain of states."""
    system = System({"it": unit}, [("s", "it"), ("it", "t")], step=step)
    at = system.chain().follow(times, step, system.schedule(max(times)))
    return tuple(
        at.probability(lambda state: system.working(state) == up)
        for up in (True, False)
    )


def numbers_of(unit, step) -> dict:
    """The numbers of a unit that can be moved: ``{name: (value, the unit
    with this number so many times as large)}``."""

    def faster(part, by):
        """The unit with the rate of its life or its repair moved."""
        time = getattr(unit, part)
        ((share, stages, rate),) = time.routes
        moved = replace(time, routes=((share, stages, rate * by),))
        return replace(unit, **{part: moved})

    def rarer(by):
        every = round(unit.tested[0] * by)
        return replace(unit, tested=(every, every, *unit.tested[2:]))

    found = {}
    for part, name in ("life", "reliability"), ("repair", "repairability"):
        ((_, stages, rate),) = getattr(unit, part).routes
        name += ".failure_rate" if stages == 1 else ".beta"
        found[name] = rate, functools.partial(faster, part)
    if unit.tested:
        found["inspection.interval"] = unit.tested[0] * step, rarer
    return found


@drawn(
    "every state of a unit followed (chain.Chain), its rules from the "
    "guide, and every state of the events counted"
)
def repaired_units(rng):
    """Headings that share a repaired unit, its failures seen at once or by
    the next test, after an initiating event that is a fault tree of two
    more units; and an outcome's slope with the rates of the unit's life
    and of its repair, and with its test interval."""
    step, mean = 1e-3, 1000 * math.exp(rng.uniform(-1, 1))
    every = int(mean * within(rng, "planned interval, in mean lives") / step)
    is_tested = rng.random() < 0.5
    unit = Unit(
        repairable.a_life(rng, mean, 4, one=True),
        repairable.a_time(rng, mean * within(rng, REPAIR), 3, one=True),
        tested=(every, every, None, 1.0, 1) if is_tested else None,
    )
    times = unrepaired.drawn_times(rng, mean / step, 4, last=10.0)
    if is_tested:
        # Between the tests: a change of the interval moves one that falls
        # at a time itself to before it or after.
        times = every * (rng.integers(0, 10, 4) + rng.uniform(0.01, 0.99, 4))
    times = np.unique(times.astype(int))
    up, down = chances = followed(unit, step, times)

    def slope(moved) -> np.ndarray:
        """The slope of the unit's chance of being down, by the differences
        of four points, of the smaller of its two, which keeps its digits."""

        def over(steps):
            by = steps * max(1, every // 100000) / every
            (up1, down1), (up0, down0) = (
                followed(moved(1 + x), step, times) for x in (by, -by)
            )
            return np.where(down < up, down1 - down0, up0 - up1) / (2 * by)

        return (4 * over(1) - over(2)) / 3

    moved = {
        ("a", name): (value, slope(moved))
        for name, (value, moved) in numbers_of(unit, step).items()
    }
    q = {e: float(10 ** rng.uniform(-3, -0.3)) for e in "bc"}
    steady = np.ones(len(times))
    kind = str(rng.choice(["or", "and"]))
    formulas = [(kind, ["a", "b"]), a_formula(rng, list("abc"))]
    # The initiating event, and the diagram of its two units.
    kind, edges = {
        "or": ("or", [("s", "d"), ("d", "e"), ("e", "t")]),
        "and": ("and", [("s", "d"), ("s", "e"), ("d", "t"), ("e", "t")]),
    }[str(rng.choice(["or", "and"]))]
    pair = {
        name: Unit(
            repairable.a_time(rng, mean, 3, one=True),
            repairable.a_time(
                rng, mean / 10 ** rng.uniform(0, 4), 2, one=True
            ),
        )
        for name in "de"
    }
    yield from over_time(
        rng,
        formulas,
        {"a": unit.spec(step), **q},
        {
            "a": chances,
            **{e: ((1 - p) * steady, p * steady) for e, p in q.items()},
        },
        moved,
        times * step,
        started=(
            FaultTree(
                {"starts": (kind, ["d", "e"])},
                {name: each.spec(step) for name, each in pair.items()},
            ),
            System(pair, edges).chain().long_run()["failures"],
        ),
    )


@drawn(any_life.HOW + ", and every state of the events counted")
def units_of_any_lives(rng):
    """Headings that share a repaired unit whose life and repair have any
    shape, some dead on arrival, never failing or with an offset."""
    mean = 1000 * math.exp(rng.uniform(-1, 1))
    repair, mend = any_life.a_repair(rng, mean * within(rng, REPAIR))
    model, life = any_life.a_life(rng, mean, at_once=mend is not None)
    times, unit = mean * 10 ** rng.uniform(-3, 1, 4), Repaired(life, mend)
    down = agreed(
        unit.values(times)[0], unit.values(times, True)[0], rtol=1e-5
    ) * bool(mend)
    keep = np.isfinite(down)  # those it can say
    if not keep.any():
        return
    times, down = times[keep], down[keep]
    q = {e: float(10 ** rng.uniform(-3, -0.3)) for e in "bc"}
    steady = np.ones(len(times))
    yield from over_time(
        rng,
        [
            (str(rng.choice(["or", "and"])), ["a", "b"]),
            a_formula(rng, [*"abc"]),
        ],
        {"a": {"reliability": model, "repairability": repair}, **q},
        {
            "a": (1 - down, down),
            **{e: ((1 - p) * steady, p * steady) for e, p in q.items()},
        },
        {},
        times,
    )


# -- how sure the frequencies are ---------------------------------------------


@problem("closed form: a product of lognormals is a lognormal")
def lognormal_band():
    """Two pumps that both stop with their one power supply, and an
    operator, after an initiating event, each number known to a lognormal:
    the band on how often they all fail, with the supply's number in it
    once."""
    known = {
        None: st.lognorm(0.4, scale=0.2),
        "power": st.lognorm(0.7, scale=1e-3),
        "operator": st.lognorm(0.5, scale=0.02),
    }
    pump = FaultTree({"stops": ("or", ["power"])}, {"power": 1e-3})
    tree = EventTree(
        0.2, [("pump A", pump), ("pump B", pump), ("operator", 0.02)]
    )
    right = st.lognorm(math.sqrt(0.4**2 + 0.7**2 + 0.5**2), scale=4e-6)
    shares = np.array([0.05, 0.5, 0.95])
    for sampling in "random", "sobol":
        band = tree.sequence_frequencies_uncertainty(
            uncertainty={
                event: {"p" if event else "frequency": spread}
                for event, spread in known.items()
            },
            n_draws=2**14,
            seed=1,
            sampling=sampling,
        ).frequencies[F, F, F]
        result = f"EventTree.sequence_frequencies_uncertainty {sampling}"
        yield Answer(result, band.nominal, 4e-6)
        yield Answer(
            result,
            band.mean,
            right.mean(),
            standard_error=band.std / math.sqrt(band.n_draws),
        )
        low, high = band.interval(0.9)
        at = right.ppf(shares)
        yield Answer(
            result,
            [low, band.median, high],
            at,
            standard_error=np.sqrt(shares * (1 - shares) / band.n_draws)
            / right.pdf(at),
        )


@drawn("closed form: linear in each number, so its mean is at their means")
def uncertain_events(rng):
    """The events' probabilities known to beta distributions and the
    initiating event's frequency to a gamma, given to the method or carried
    by the trees: an outcome's frequency is a straight line in each, so over
    the draws it averages what it is at their means, with every state
    counted there."""
    formulas = [a_formula(rng, list("abcd")) for _ in range(2)]
    paths = paths_over(rng, 2)
    known = {}
    for e in events_of(formulas):
        shape = float(rng.uniform(1, 5))
        known[e] = st.beta(shape, shape * float(10 ** rng.uniform(0, 2)))
    q = {e: float(spread.mean()) for e, spread in known.items()}
    rate, shape = float(10 ** rng.uniform(-3, 0)), float(rng.uniform(1, 5))
    started = {None: {"frequency": st.gamma(shape, scale=rate / shape)}}
    events = {e: {"p": spread} for e, spread in known.items()}
    carried = rng.random() < 0.5
    tree = EventTree(
        rate,
        [
            (
                f"H{i}",
                fault_tree(
                    f,
                    q,
                    (
                        {e: events[e] for e in events_of([f])}
                        if carried
                        else None
                    ),
                ),
            )
            for i, f in enumerate(formulas)
        ],
        paths,
        uncertainty=started if carried else None,
    )
    bands = tree.outcome_frequencies_uncertainty(
        uncertainty=None if carried else {**started, **events},
        n_draws=2000,
        seed=int(rng.integers(2**31)),
    ).frequencies
    chances = {e: both(p) for e, p in q.items()}
    right = by_outcome(counted(formulas, paths, chances), paths)
    for outcome, band in bands.items():
        frequency = rate * float(right[outcome])
        yield Answer(
            "EventTree.outcome_frequencies_uncertainty",
            band.nominal,
            frequency,
        )
        yield Answer(
            "EventTree.outcome_frequencies_uncertainty",
            band.mean,
            frequency,
            standard_error=band.std / math.sqrt(band.n_draws),
        )


@drawn("closed form: a product of lognormals is lognormal")
def a_risk_known_roughly(rng):
    """The total risk of an initiating event and headings known by
    lognormals, each heading with an event of its own. Where only the last
    outcome costs anything, the total is a product of lognormals; where
    each does, its mean is that at each one's mean; and a share of two
    outcomes rises with the one chance between them."""
    n_draws = 2000

    def known(low, high):
        """A lognormal with its median between two powers of ten."""
        return st.lognorm(
            float(rng.uniform(0.1, 0.8)),
            scale=float(10 ** rng.uniform(low, high)),
        )

    def spread(names, costs):
        """The risk of a tree of the headings ``names``, each path an
        outcome with one of the ``costs``."""
        paths = [(S,) + (None,) * (len(names) - 1)]
        paths += [
            (F,) * i + (S,) + (None,) * (len(names) - 1 - i)
            for i in range(1, len(names))
        ]
        paths.append((F,) * len(names))
        return EventTree(
            float(rate.mean()),
            [(name, float(chances[name].mean())) for name in names],
            {path: str(i) for i, path in enumerate(paths)},
            {str(i): cost for i, cost in enumerate(costs)},
        ).expected_consequence_uncertainty(
            uncertainty={
                None: {"frequency": rate},
                **{name: {"p": chances[name]} for name in names},
            },
            n_draws=n_draws,
            seed=int(rng.integers(2**31)),
        )

    def quantiles(result, band, right, density):
        """A band's median and 95th percentile."""
        for q in (0.5, 0.95):
            yield Answer(
                result,
                float(np.quantile(band.samples, q)),
                right(q),
                standard_error=math.sqrt(q * (1 - q) / n_draws)
                / density(right(q)),
            )

    rate = known(-3, 0)
    chances = {f"H{i}": known(-4, -2) for i in range(rng.integers(1, 5))}
    names = list(chances)
    said = "EventTree.expected_consequence_uncertainty "

    cost = float(10 ** rng.uniform(-2, 4))
    worst = spread(names, [0.0] * len(names) + [cost])
    each = [rate, *chances.values()]
    total = st.lognorm(
        math.hypot(*(law.args[0] for law in each)),
        scale=cost * math.prod(law.kwds["scale"] for law in each),
    )
    at_means = cost * math.prod(float(law.mean()) for law in each)
    yield Answer(said + "total", worst.total.nominal, at_means)
    yield from quantiles(said + "total", worst.total, total.ppf, total.pdf)

    costs = [float(10 ** rng.uniform(-2, 4)) for _ in range(len(names) + 1)]
    mean, left = 0.0, float(rate.mean())
    for name, cost in zip(names, costs):
        fails = float(chances[name].mean())
        mean += left * (1 - fails) * cost
        left *= fails
    mean += left * costs[-1]
    several = spread(names, costs).total
    yield Answer(said + "total", several.nominal, mean)
    yield Answer(
        said + "total",
        several.mean,
        mean,
        standard_error=several.std / math.sqrt(n_draws),
    )

    first, last = costs[0], costs[-1]
    p = chances["H0"]

    def share(q):
        return last * p.ppf(q) / (last * p.ppf(q) + first * (1 - p.ppf(q)))

    def density(part):
        """That of the share: of the chance it is at, by how fast that
        changes with the share."""
        at = first * part / (last * (1 - part) + first * part)
        by = first * last / (last * (1 - part) + first * part) ** 2
        return p.pdf(at) * by

    yield from quantiles(
        said + "shares",
        spread(["H0"], [first, last]).shares["1"],
        share,
        density,
    )


@drawn("closed form: a repaired unit's failures and downtime, integrated")
def uncertain_initiator(rng):
    """An initiating event that is either of two repaired units failing
    while the other works, the first's failure rate known to lie between
    two: the frequency falls or rises with the rate all the way, so its
    percentiles are at the rate's, and its mean is an integral of
    ``1 / (rate + repair rate)``."""
    repair, other, others = (float(10 ** rng.uniform(-3, 1)) for _ in "abc")
    low = repair * float(10 ** rng.uniform(-3, 1))
    high = low * float(rng.uniform(1.5, 5))
    unit = {
        "reliability": EXPONENTIAL([(low + high) / 2]),
        "repairability": EXPONENTIAL([repair]),
    }
    second = {
        "reliability": EXPONENTIAL([other]),
        "repairability": EXPONENTIAL([others]),
    }
    q = float(rng.uniform(0.1, 0.9))
    tree = EventTree(
        FaultTree(
            {"stops": ("or", ["a", "b"])},
            {"a": unit, "b": second},
            uncertainty={
                "a": {
                    "reliability": {
                        "failure_rate": st.uniform(low, high - low)
                    }
                }
            },
        ),
        [("barrier", q)],
    )
    band = tree.sequence_frequencies_uncertainty(
        n_draws=400, seed=int(rng.integers(2**31)), sampling="random"
    ).frequencies[(F,)]
    up, failing = others / (other + others), other * others / (other + others)

    def frequency(works):
        """The barrier failing as either unit does, with the first working
        a share of the time: it then fails as often as it is repaired."""
        return q * (repair * (1 - works) * up + failing * works)

    def at(share):
        return frequency(repair / (low + share * (high - low) + repair))

    works = repair * math.log((high + repair) / (low + repair)) / (high - low)
    result = "EventTree.sequence_frequencies_uncertainty initiator"
    yield Answer(result, band.nominal, at(0.5))
    yield Answer(
        result,
        band.mean,
        frequency(works),
        standard_error=band.std / math.sqrt(band.n_draws),
    )
    yield Answer(
        result,
        band.median,
        at(0.5),
        standard_error=abs(at(0.501) - at(0.499))
        / 0.002
        * math.sqrt(0.25 / band.n_draws),
    )
