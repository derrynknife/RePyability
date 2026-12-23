"""Event trees: every state of the events counted, each along its path."""

import itertools
import math
from fractions import Fraction

import mpmath
import numpy as np
import scipy.stats as st
import surpyval as surv

from repyability import EventTree, FaultTree
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.standard import Answer, drawn, problem

S, F = "success", "failure"

NASA = (
    "Probabilistic Risk Assessment Procedures Guide for NASA Managers and "
    "Practitioners, NASA/SP-2011-3421, second edition, December 2011"
)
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


def counted(formulas, paths, q) -> dict:
    """``{path: probability}``: every state of the events, of probabilities
    ``q``, counted on the paths on which each heading does as its formula
    says (or is not asked)."""
    found = dict.fromkeys(paths, Fraction(0))
    for state in itertools.product((False, True), repeat=len(q)):
        weight = math.prod(
            p if occurs else 1 - p for p, occurs in zip(q.values(), state)
        )
        if not weight:
            continue
        occurred = {e for e, occurs in zip(q, state) if occurs}
        fails = [holds(formula, occurred) for formula in formulas]
        for path in paths:
            if all(b is None or (b == F) == f for b, f in zip(path, fails)):
                found[path] += weight
    return found


def by_outcome(sequences, paths) -> dict:
    """``{outcome: value}``, the sum of its sequences'."""
    found = dict.fromkeys(paths.values(), Fraction(0))
    for path, value in sequences.items():
        found[paths[path]] += value
    return found


def values(found) -> list:
    return [float(x) for x in found.values()]


def own_size(right, parts):
    """What a slope, the difference of two parts, is held to: its own size,
    or its parts' where they cancel to 0 and only their rounding is left."""
    return np.where(right, np.abs(right), parts)


def worked(by, numbers, sizes, times) -> tuple:
    """An event's probability ``by(t, *numbers)`` at each of the ``times``,
    to 40 digits, and its slope in each number times the number's size."""
    with mpmath.workdps(40):
        times = [mpmath.mpf(t) for t in times]
        chances = [mpmath.nstr(by(t, *numbers), 40) for t in times]
        slopes = [
            [
                size
                * float(
                    mpmath.diff(
                        lambda x: by(t, *numbers[:i], x, *numbers[i + 1 :]),
                        numbers[i],
                    )
                )
                for t in times
            ]
            for i, size in enumerate(sizes)
        ]
    return chances, slopes


def over_time(formulas, paths, outcome, events) -> tuple:
    """Each path's probability at each time, from ``{event: (its
    probabilities, its slopes)}``; the slope of the ``outcome``'s in each
    number of the events; and the size of the two parts it is the
    difference of."""
    sequences, slopes, parts = [], [], []
    for k in range(len(next(iter(events.values()))[0])):
        q = {e: Fraction(chances[k]) for e, (chances, _) in events.items()}
        sequences.append(values(counted(formulas, paths, q)))
        moved = []
        for e, (_, own) in events.items():
            one, none = (
                by_outcome(
                    counted(formulas, paths, {**q, e: Fraction(held)}), paths
                )[outcome]
                for held in (1, 0)
            )
            moved += [
                (at[k] * float(one - none), abs(at[k]) * float(one + none))
                for at in own
            ]
        slopes.append([value for value, _ in moved])
        parts.append([size for _, size in moved])
    return np.array(sequences), np.array(slopes), np.array(parts)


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


def fault_tree(formula, models) -> FaultTree:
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
    return FaultTree(gates, {e: models[e] for e in events_of([formula])}, top)


def paths_over(rng, n) -> dict:
    """Paths over ``n`` headings, each heading in turn asked or passed by
    (one at least is asked), to three outcomes."""

    def on(path):
        if len(path) == n:
            return [path]
        if (any(path) or len(path) < n - 1) and rng.random() < 0.25:
            return on((*path, None))
        return on((*path, S)) + on((*path, F))

    return {path: str(rng.choice(["A", "B", "C"])) for path in on(())}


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
        found = counted(self.formulas, self.paths, {**self.q, **held})
        return {path: self.rate * p for path, p in found.items()}

    def outcomes(self, **held) -> dict:
        return by_outcome(self.sequences(**held), self.paths)

    def an_outcome(self, rng) -> tuple:
        """An outcome that comes about, its frequency, and that with each
        event certain and with it impossible."""
        frequencies = self.outcomes()
        outcome = str(rng.choice([o for o, f in frequencies.items() if f]))
        one, none = (
            {e: self.outcomes(**{e: Fraction(at)})[outcome] for e in self.q}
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
    fails = [counted([f], [(F,)], x.q)[F,] for f in x.formulas]
    failures = {
        path: tuple(b if b == F else None for b in path) for path in x.paths
    }
    together = counted(x.formulas, set(failures.values()), x.q)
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
    each = float(f / x.rate)
    right = [each, *(float(one[e] - none[e]) for e in x.q)]
    parts = [each, *(float(one[e] + none[e]) for e in x.q)]
    yield Answer(
        "EventTree.parameter_sensitivity",
        [slopes[None]["frequency"], *(slopes[e]["p"] for e in x.q)],
        right,
        size=own_size(right, parts),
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


def weibull(t, alpha, beta):
    return -mpmath.expm1(-((t / alpha) ** beta))


#: Each kind of life: its model, the names ``levers()`` has for its numbers,
#: and the probability of failing by ``t`` at them.
LIVES = {
    "exponential": (
        surv.Exponential.from_params,
        ["failure_rate"],
        lambda t, rate: -mpmath.expm1(-rate * t),
    ),
    "weibull": (surv.Weibull.from_params, ["alpha", "beta"], weibull),
    "lognormal": (
        surv.LogNormal.from_params,
        ["mu", "sigma"],
        lambda t, mu, sigma: mpmath.ncdf((mpmath.log(t) - mu) / sigma),
    ),
    # Some dead on arrival (f0), and some that never fail (1 less lfp_p).
    "weibull of a flawed batch": (
        lambda x: surv.Weibull.from_params(x[:2], lfp_p=x[2], f0=x[3]),
        ["alpha", "beta", "lfp_p", "f0"],
        lambda t, alpha, beta, p, f0: f0 + (p - f0) * weibull(t, alpha, beta),
    ),
}


def frequencies_at(times, tree, paths, right) -> Answer:
    """A tree's sequence frequencies at the times."""
    found = tree.sequence_frequencies(times).frequencies
    given = np.transpose([found[path] for path in paths])
    return Answer("EventTree.sequence_frequencies", given, right)


def slopes_at(times, tree, outcome, sizes, right, held_to) -> Answer:
    """An outcome's slopes at the times, each times its number's size, from
    ``{event: {name: size}}``, so that no answer depends on the units."""
    moved = tree.parameter_sensitivity(outcome, times)
    given = [
        size * moved[e][name]
        for e, numbers in sizes.items()
        for name, size in numbers.items()
    ]
    return Answer(
        "EventTree.parameter_sensitivity",
        np.transpose(given),
        right,
        size=held_to,
    )


@drawn("the states of the events counted, their lives worked to 40 digits")
def lives(rng):
    """Headings that share events with lives of every spread in the range,
    from a ten-thousandth of a typical life to a hundred of them; and an
    outcome's slope with each number of the lives."""
    scale = 1000.0

    def numbers(kind):
        life = float(scale * np.exp(rng.uniform(-1, 1)))
        shape = float(np.exp(rng.uniform(math.log(0.42), math.log(12))))
        return {
            "exponential": [1 / life],
            "weibull": [life, shape],
            "lognormal": [math.log(life), float(rng.uniform(0.1, 1.5))],
            "weibull of a flawed batch": [
                life,
                shape,
                float(rng.uniform(0.5, 1)),
                float(rng.uniform(0, 0.5)),
            ],
        }[kind]

    formulas = [a_formula(rng, list("abcd")) for _ in range(3)]
    kinds = {e: str(rng.choice(list(LIVES))) for e in events_of(formulas)}
    given = {e: numbers(kind) for e, kind in kinds.items()}
    models = {e: LIVES[k][0](given[e]) for e, k in kinds.items()}
    # A LogNormal's mu is the log of a time: the time doubles as mu gains
    # log 2, whatever mu is.
    sizes = {
        e: {
            name: 1.0 if name == "mu" else number
            for name, number in zip(LIVES[k][1], given[e])
        }
        for e, k in kinds.items()
    }
    paths = paths_over(rng, 3)
    tree = EventTree(
        1.0,
        [(f"H{i}", fault_tree(f, models)) for i, f in enumerate(formulas)],
        paths,
    )
    times = scale * 10 ** np.sort(rng.uniform(-4, 2, 6))
    outcome = str(rng.choice(list(paths.values())))
    events = {
        e: worked(LIVES[k][2], given[e], sizes[e].values(), times)
        for e, k in kinds.items()
    }
    right, slopes, parts = over_time(formulas, paths, outcome, events)
    held_to = own_size(slopes, parts)
    yield frequencies_at(times, tree, paths, right)
    yield slopes_at(times, tree, outcome, sizes, slopes, held_to)


@drawn("closed form: a / (a + b) (1 - exp(-(a + b) t)), and states counted")
def repairs(rng):
    """Headings over units with exponential lives (rate a) and repairs (rate
    b), after an initiating event that is a fault tree of two more such
    units, at the frequency it settles to; and an outcome's slope with each
    rate."""
    fail = np.exp(rng.uniform(-1, 1, 5)) / 1000
    mend = fail * 10 ** rng.uniform(0, 5, 5)
    rates = dict(zip("abcde", zip(fail.tolist(), mend.tolist())))
    units = {
        e: {
            "reliability": surv.Exponential.from_params([a]),
            "repairability": surv.Exponential.from_params([b]),
        }
        for e, (a, b) in rates.items()
    }
    kind = str(rng.choice(["or", "and"]))
    formulas = [a_formula(rng, list("abc")) for _ in range(2)]
    paths = paths_over(rng, 2)
    tree = EventTree(
        fault_tree((kind, ["d", "e"]), units),
        [(f"H{i}", fault_tree(f, units)) for i, f in enumerate(formulas)],
        paths,
    )
    # It starts as either fails with both up, or as one fails with the
    # other down: as often as it ends, by either's repair with both down.
    a, b = fail[3:], mend[3:]
    each = b / (a + b) if kind == "or" else a / (a + b)
    frequency = each.prod() * (a if kind == "or" else b).sum()
    yield Answer("EventTree.frequency", tree.frequency, frequency)

    def down(t, a, b):
        return -a / (a + b) * mpmath.expm1(-(a + b) * t)

    times = 1000 * 10 ** np.sort(rng.uniform(-4, 2, 6))
    outcome = str(rng.choice(list(paths.values())))
    names = "reliability.failure_rate", "repairability.failure_rate"
    sizes = {e: dict(zip(names, rates[e])) for e in events_of(formulas)}
    events = {e: worked(down, rates[e], rates[e], times) for e in sizes}
    right, slopes, parts = (
        frequency * x for x in over_time(formulas, paths, outcome, events)
    )
    held_to = own_size(slopes, parts)
    yield frequencies_at(times, tree, paths, right)
    yield slopes_at(times, tree, outcome, sizes, slopes, held_to)


def followed(life, repair, tests, times, step) -> tuple:
    """The probabilities that a unit is down, and that it is up, at each of
    the ``times`` (in steps): its life and its repair in stages, ``(how
    many, the rate of each)``, and its failures seen as they happen, or by
    the next of the ``tests`` every so many steps."""
    (ages, wear), (jobs, mend) = life, repair
    failed = ("unseen", 0) if tests else ("down", 0)

    def moves(state):
        kind, k = state
        if kind == "up":
            after = (kind, k + 1) if k + 1 < ages else failed
            return [(wear, after, {})]
        if kind == "down":
            after = (kind, k + 1) if k + 1 < jobs else ("up", 0)
            return [(mend, after, {})]
        return []

    def test(state):
        return [(1.0, ("down", 0) if state == failed else state, {})]

    chain = Chain({("up", 0): 1.0}, moves, tasks={"test": test})
    due = range(tests, max(times) + 1, tests) if tests else ()
    path = chain.follow(times, step=step, schedule=[(k, "test") for k in due])
    return tuple(
        path.probability(lambda state: (state[0] == "up") == up)
        for up in (False, True)
    )


@drawn("a chain of the unit's stages followed, and the states counted")
def wearing_out(rng):
    """Headings over a unit that wears out and takes a while to repair, each
    in stages (an Erlang time), its failures seen at once or by the next
    test, and over events with a probability of their own; and an outcome's
    slope with the unit's failure rate and with its test interval."""
    ages, jobs = (int(rng.choice([1, 2, 4, 10, 30])) for _ in range(2))
    wear, step = ages / 1000, 1e-3
    mend = jobs / 1000 * float(10 ** rng.uniform(0, 5))
    unit = {
        "reliability": surv.Gamma.from_params([ages, wear]),
        "repairability": surv.Gamma.from_params([jobs, mend]),
    }
    sizes = {"reliability.beta": wear}
    if rng.random() < 0.5:
        tests = int(10 ** rng.uniform(5, 6.5))
        unit["inspection"] = {"interval": tests * step}
        sizes["inspection.interval"] = tests * step
        # Between the tests: a change of the interval moves one that falls
        # at a time itself to before it or after.
        times = tests * (rng.integers(0, 10, 4) + rng.uniform(0.01, 0.99, 4))
    else:
        tests = 0
        times = 10 ** rng.uniform(3, 7, 4)
    times = np.sort(times.astype(int)).tolist()

    def at(faster=0.0, later=0) -> tuple:
        life = ages, wear * (1 + faster)
        return followed(life, (jobs, mend), tests + later, times, step)

    down, up = at()

    def moved(name, change, size) -> np.ndarray:
        """The slope of the unit's probability of being down in one number,
        times its ``size``, by the differences of four points, of the
        smaller of down and up, whose digits they keep."""

        def over(k):
            (down1, up1), (down0, up0) = (at(**{name: x}) for x in (k, -k))
            return np.where(down < up, down1 - down0, up0 - up1) / (2 * k)

        return size * (4 * over(change) - over(2 * change)) / 3

    slopes = [moved("faster", 1e-5, 1)]
    if tests:
        slopes.append(moved("later", tests // 100000, tests))
    q = {e: float(10 ** rng.uniform(-3, -0.3)) for e in "bc"}
    events = {"unit": (down, [*slopes, np.minimum(down, up)])}
    events.update({e: ([p] * len(times), []) for e, p in q.items()})
    formulas = [
        (str(rng.choice(["or", "and"])), ["unit", "b"]),
        a_formula(rng, ["unit", "b", "c"]),
    ]
    paths = paths_over(rng, 2)
    tree = EventTree(
        1.0,
        [
            (f"H{i}", fault_tree(f, {"unit": unit, **q}))
            for i, f in enumerate(formulas)
        ],
        paths,
    )
    outcome = str(rng.choice(list(paths.values())))
    right, slopes, parts = over_time(formulas, paths, outcome, events)
    times = [t * step for t in times]
    yield frequencies_at(times, tree, paths, right)
    if rng.random() < 0.5:
        return  # a slope works the unit out some twenty times over
    # A unit that fails sooner is back sooner, and its slope is the net of
    # the two: where it is less than what the unit's being down (or up, if
    # that is less) adds to the outcome, it is held to that.
    held_to = np.maximum(own_size(slopes, parts), np.abs(slopes[:, -1:]))
    yield slopes_at(
        times,
        tree,
        outcome,
        {"unit": sizes},
        slopes[:, :-1],
        held_to[:, :-1],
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
    initiating event's frequency to a gamma: an outcome's frequency is a
    straight line in each, so over the draws it averages what it is at
    their means, with every state counted there."""
    formulas = [a_formula(rng, list("abcd")) for _ in range(2)]
    paths = paths_over(rng, 2)
    known = {}
    for e in events_of(formulas):
        shape = float(rng.uniform(1, 5))
        known[e] = st.beta(shape, shape * float(10 ** rng.uniform(0, 2)))
    q = {e: float(spread.mean()) for e, spread in known.items()}
    rate, shape = float(10 ** rng.uniform(-3, 0)), float(rng.uniform(1, 5))
    tree = EventTree(
        rate,
        [(f"H{i}", fault_tree(f, q)) for i, f in enumerate(formulas)],
        paths,
    )
    bands = tree.outcome_frequencies_uncertainty(
        uncertainty={
            None: {"frequency": st.gamma(shape, scale=rate / shape)},
            **{e: {"p": spread} for e, spread in known.items()},
        },
        n_draws=2000,
        seed=int(rng.integers(2**31)),
    ).frequencies
    exact = {e: Fraction(p) for e, p in q.items()}
    right = by_outcome(counted(formulas, paths, exact), paths)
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
