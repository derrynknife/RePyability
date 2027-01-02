"""The tables of ``docs/nodes.md``: every node a diagram can hold, and
whether its values are exact, numerical or simulated.

What each cell says comes from ``analysis_routes()``, on a diagram with
that node (the catalogue's); only the words about how are written here.
``test_node_table.py`` checks that the page holds what this makes, and that
no kind of node is left out of it.

Run ``python -m repyability.tests.node_table`` to write them into the page,
between its ``nodes`` markers."""

import functools
import pathlib
import warnings
from typing import Callable, Dict, List, Tuple, Union

import surpyval as surv

from repyability import (
    DegradingNode,
    NonRepairableRBD,
    PerfectReliability,
    PerfectUnreliability,
    StandbyModel,
)
from repyability.rbd import routes
from repyability.tests import catalogue

START = "<!-- nodes:start -->"
END = "<!-- nodes:end -->"

WORDS = {
    routes.EXACT: "Exact",
    routes.NUMERICAL: "Numerical",
    routes.SIMULATED: "**Simulated**",
}
#: There is no such value, or no analysis gives it.
NONE = "—"

#: One group of rows: its heading, and each row's label, the catalogue's
#: names for the diagrams it speaks for (which must all agree), and how they
#: are worked out.
Kinds = Union[str, Tuple[str, ...]]
Group = Tuple[str, List[Tuple[str, Kinds, str]]]

#: How what wears is worked out where it depends on other parts.
_FOLLOWED = (
    "The same chain, with how far each life and repair has gone: for a few "
    "parts, else simulated"
)

UNREPAIRED: List[Group] = [
    (
        "A single part",
        [
            (
                "A life from surpyval (Weibull, lognormal, exponential, ...)",
                ("plain", "fitted"),
                "The distribution's own formula",
            ),
            (
                "A life with units dead on arrival, or that never fail",
                "fitted shares",
                "The same, with those shares",
            ),
            (
                "A mixture of lives (`MixtureModel`)",
                "mixture",
                "The sum of its parts' formulas",
            ),
            (
                "A Royston-Parmar fit",
                "Royston-Parmar fit",
                "The spline's own formula",
            ),
            (
                "A degradation process, as the time to its threshold",
                "degradation process",
                "The process's own formula",
            ),
            (
                "A Bayesian fit (`PosteriorPredictive`)",
                "Bayesian fit",
                "The formula, averaged over the fit's own draws of its "
                "parameters (which are the same every time)",
            ),
            (
                "A regression at fixed covariates, or in steps "
                "(`RegressionNode`)",
                ("a regression along steps", "regression"),
                "The regression's own formula",
            ),
            (
                "A regression along a covariate path (`RegressionNode`)",
                "a regression along a path",
                "Its hazard, integrated along the path",
            ),
            (
                "A joint model's unit, given its readings (`JointNode`)",
                "joint",
                "An integral over where its marker may go",
            ),
            (
                "A probability of failing (on demand)",
                "fixed",
                "The probability itself",
            ),
            (
                "`PerfectReliability`, `PerfectUnreliability`",
                "perfect",
                "1 and 0",
            ),
            (
                "A Markov component that is not repaired (`MarkovComponent`)",
                "Markov life",
                "A Markov chain of its states",
            ),
            (
                "A degrading part, exponential stages (`DegradingNode`)",
                "degrading, exponential",
                "A Markov chain of its stages",
            ),
            (
                "A degrading part, any other stages (`DegradingNode`)",
                "degrading",
                "An integral over when each stage ends",
            ),
        ],
    ),
    (
        "Standby (`StandbyModel`), cold or warm, with switches and starts "
        "that may fail",
        [
            (
                "Every unit exponential",
                "standby, a chain",
                "A Markov chain of its units (a formula where they are alike)",
            ),
            (
                "Hot spares that always switch in, any lives",
                "standby, hot",
                "*k*-out-of-*n* of the units' own lives",
            ),
            (
                "One unit running, any lives",
                ("standby, one at a time", "convolved standby"),
                "An integral over when each unit is called on",
            ),
            (
                "Several running, spares alike, any lives",
                "standby, two running, warm",
                "An integral over the units' lives, one place at a time",
            ),
            (
                "Several running, up to five spares that differ, any lives",
                "standby, four running, spares that differ",
                "An integral over when each unit that has failed did",
            ),
            (
                "Two or three running, more spares that differ (up to 16 with "
                "three)",
                "standby, three running, six that differ",
                "Each life written as a sum of exponentials, or an integral",
            ),
            (
                "Four or more running, over five spares that differ",
                "standby, four running, six that differ",
                "No exact or numerical method yet",
            ),
            (
                "Three or more running, spares that differ, one with a life "
                "that starts or stops all at once (a uniform's)",
                ("standby, only simulated", "simulated standby"),
                "No exact or numerical method yet",
            ),
            (
                "Copies of one part on standby (`RepeatedStandbyNode`)",
                "repeated standby",
                "As the standby it stands for",
            ),
        ],
    ),
    (
        "Load sharing (`LoadSharingModel`)",
        [
            (
                "Every unit exponential",
                ("sharing a load, different, a chain", "load sharing"),
                "A Markov chain of its units (a formula where they are alike)",
            ),
            (
                "Units alike, any lives",
                "sharing a load, alike",
                "An integral over the ages at which its units fail",
            ),
            (
                "Units that differ, up to five of which can be lost",
                "sharing a load, different",
                "An integral over when each unit that has failed did",
            ),
            (
                "Units that differ, more than five of which can be lost",
                "sharing a load, different and only simulated",
                "No exact or numerical method yet",
            ),
        ],
    ),
    (
        "Structure",
        [
            (
                "Series, parallel, bridges, any mesh, with capacities or none",
                ("plain", "capacities"),
                "The diagram's logic, evaluated exactly",
            ),
            (
                "A junction, *k*-out-of-*n* or plain",
                ("junction vote", "junction in series"),
                "The diagram's logic, evaluated exactly",
            ),
            (
                "Copies of one part in series or parallel (`RepeatedNode`)",
                "repeated",
                "Its part's reliability, to the power of the copies",
            ),
            (
                "A diagram inside a diagram (`NonRepairableRBD`)",
                "nested, worked out",
                "As its own parts are",
            ),
            (
                "A diagram inside a diagram, with a part that is simulated",
                "nested",
                "As that part is",
            ),
            (
                "Common-cause groups (`BetaFactor`, `MGL`, `AlphaFactor`)",
                (
                    "common cause, MGL",
                    "common cause",
                    "common cause, alpha factor",
                ),
                "Summed over what each group's causes may do",
            ),
            (
                "Common shocks (`Shocks`)",
                "shocks",
                "The shocks written into the diagram",
            ),
            (
                "Parts that need others (`FunctionalDependency`)",
                "dependencies",
                "What each needs written into the diagram",
            ),
            (
                "A diagram too cross-linked to work out",
                "too meshed",
                "Rare: its logic has more steps than the limit",
            ),
        ],
    ),
]

REPAIRED: List[Group] = [
    (
        "Life and repair",
        [
            (
                "Any life, any repair time (as a spec, a `UnitPlan` or a "
                "`NonRepairable`)",
                "costed_pairs",
                "Long run from the mean times; over time a renewal equation "
                "(the textbook formula, where both rates are constant)",
            ),
            (
                "A fitted life, a mixture, a Bayesian or Royston-Parmar fit, "
                "or a degradation process",
                (
                    "mixture life",
                    "fitted life",
                    "Bayesian fit life",
                    "Royston-Parmar life",
                    "degradation process life",
                ),
                "The same",
            ),
            (
                "A life at a regression's covariates",
                "life at a regression's covariates",
                "The same",
            ),
            (
                "A standby or load-sharing life that is worked out",
                "a life that is a diagram",
                "The same, of the life above",
            ),
            (
                "A standby or load-sharing life that is only simulated",
                "simulated standby life",
                "As the life is",
            ),
            (
                "A delay before the repair",
                "a delay before the repair",
                "The same, the delay and the repair as one time",
            ),
            (
                "A Markov component (`MarkovComponent`)",
                ("Markov component", "Markov component, capacities"),
                "A Markov chain of its states",
            ),
            (
                "A degrading part (`DegradingNode`)",
                "degrading capacity",
                "As any life and repair",
            ),
        ],
    ),
    (
        "Called on",
        [
            (
                "Fails on demand, at a rate of demands",
                ("demand", "life with a demand mode"),
                "As an exponential life, beside its own life if it has one",
            ),
            (
                "Fails on demand, at set times",
                ("demand times", "life with demands at set times"),
                "Demand by demand; no long run, as the demands end",
            ),
            (
                "Fails on demand, on a plan that changes",
                ("demand plan", "life with a demand plan"),
                "A renewal equation on the plan's own clock",
            ),
            (
                "Fails at once or never, with no demands given",
                "fixed probability",
                "Give it a rate of demands, and it is worked out",
            ),
        ],
    ),
    (
        "Repairs that do not make it new",
        [
            (
                "Minimal repair, in no time (Crow-AMSAA too)",
                ("minimal repair in no time", "fitted Crow-AMSAA process"),
                "Its life's hazard; no long run, as it goes on wearing",
            ),
            (
                "Minimal repair that takes time",
                "minimal repair, repairs that take time",
                "Its age followed; no long run, as it goes on wearing",
            ),
            (
                "Imperfect repair, Kijima I",
                ("imperfect repair", "mixture life, imperfect repair"),
                "Its age followed; no long run, as it goes on wearing",
            ),
            (
                "Minimal repair, replaced at a set number of failures",
                "fitted Crow-AMSAA process, replaced at its third failure",
                "One cycle, from new to its replacement: a formula for a "
                "Weibull life, numerical for any other",
            ),
            (
                "Kijima I, replaced at a set number of failures",
                "imperfect repair, replaced at its failures",
                "One cycle, from new to its replacement",
            ),
            (
                "Imperfect repair, Kijima II",
                "imperfect repair that settles",
                "Its age after many repairs: a formula for a Weibull life, "
                "numerical for any other",
            ),
            (
                "A fitted G1, ARA or ARI process",
                "fitted ARA process",
                "Stepped by surpyval, one failure after another",
            ),
        ],
    ),
    (
        "Planned replacement and service",
        [
            (
                "Replaced at an age",
                "age replacement, priced",
                "One cycle; over time a renewal equation",
            ),
            (
                "Replaced on fixed dates (block)",
                "block replacement",
                "Followed from one date to the next",
            ),
            (
                "Replaced at given times",
                "replaced at given times",
                "Followed from one time to the next; no long run, as they end",
            ),
            (
                "Replaced on condition, by age or by level",
                ("replaced on condition by level", "replaced on condition"),
                "Followed from one inspection to the next",
            ),
            (
                "Serviced at an age, which restores it partly",
                "maintenance restores partly, by age",
                "Its age after each service is known: one cycle",
            ),
            (
                "Serviced on dates, which restores it partly",
                "maintenance restores partly, on condition",
                "No exact or numerical method yet",
            ),
            (
                "Replaced on a calendar policy",
                "replaced on a calendar policy",
                "No exact or numerical method yet",
            ),
            (
                "Replaced early when others stop (opportunistic)",
                "opportunistic maintenance",
                "No exact or numerical method yet",
            ),
            (
                "Planned work done together (a maintenance group)",
                "grouped block replacements",
                "Followed from one date to the next",
            ),
            (
                "Shutdowns of the system, or of a block",
                (
                    "shutdown of the line, tasks at it",
                    "shutdown of some blocks, idle ones paused",
                ),
                "Followed from one shutdown to the next (no first failure "
                "with them yet)",
            ),
        ],
    ),
    (
        "Hidden failures",
        [
            (
                "Tested, constant failure rate, tests in no time",
                "tested, constant rate",
                "The textbook formula",
            ),
            (
                "Tested, any life",
                "tested, Weibull",
                "Followed from one test to the next",
            ),
            (
                "Tests that take time, or may miss a failure",
                ("tested, taking time", "tested, missing"),
                "Followed from one test to the next",
            ),
            (
                "Tests that may last as long as the interval between them",
                "tested, as long as the interval",
                "No exact or numerical method yet, but for the first failure",
            ),
        ],
    ),
    (
        "Upgrades",
        [
            (
                "Another life from a set time",
                "upgraded at a time",
                "The old life up to then, and the new one from then on",
            ),
            (
                "The same, with planned replacement or tests, or the unit in "
                "service kept until it fails",
                (
                    "upgraded at a time, tested",
                    "upgraded at a time, age-replaced",
                    "upgraded at a time, block-replaced",
                    "upgraded at a time, tests that take time",
                    "upgraded at a time, tests of varying length",
                    "upgraded at a time, the unit in service kept",
                    "upgraded at a time, block-replaced, the unit in service "
                    "kept",
                    "upgraded at a time, tested, the unit in service kept",
                    "upgraded at a time, tests that take time, the unit kept",
                ),
                "The same",
            ),
        ],
    ),
    (
        "Standby and shared load, with repair",
        [
            (
                "A standby group, exponential units",
                "standby group",
                "A Markov chain of its units",
            ),
            (
                "A standby group, any lives",
                "standby group, Weibull",
                "For a pair, integrals over its cycles; for more units, a "
                "chain of stages",
            ),
            (
                "A load-sharing group, exponential units",
                "load-sharing group",
                "A Markov chain of its units",
            ),
            (
                "A load-sharing group, any lives",
                "load-sharing group, Weibull",
                "A chain of stages",
            ),
            (
                "Identical units given as one block, exponential",
                "identical units, parallel",
                "A Markov chain of its units",
            ),
            (
                "Identical units given as one block, that wear",
                "identical units, series, Weibull",
                "Draw them as components of their own, and they are worked "
                "out",
            ),
        ],
    ),
    (
        "Parts that affect each other",
        [
            (
                "Common-cause groups, exponential members",
                (
                    "common cause, revealed",
                    "common cause, tested",
                    "common cause, alpha factor",
                ),
                "A Markov chain of the group",
            ),
            (
                "Common-cause groups, exponential members, tests or repairs "
                "of any length",
                (
                    "common cause, tests and repairs of any length",
                    "common cause, timed tests and repairs",
                ),
                "The same chain, followed from one test to the next",
            ),
            (
                "Common-cause groups, exponential members, revealed "
                "failures, repairs of any length",
                "common cause, log-normal repairs",
                _FOLLOWED,
            ),
            (
                "Common-cause groups, members that wear",
                "common cause, Weibull",
                "Refused, as a rate cannot be split between causes then: use "
                "`Shocks`",
            ),
            (
                "Common shocks (`Shocks`), exponential members",
                "shocks, exponential",
                "A Markov chain of the group",
            ),
            (
                "Common shocks (`Shocks`), members that wear",
                "shocks, revealed",
                _FOLLOWED,
            ),
            (
                "Parts that stop, fail or run on without others "
                "(`FunctionalDependency`), exponential",
                (
                    "dependents that stop",
                    "dependents that fail, one repair crew",
                    "dependents that run on",
                ),
                "A Markov chain of the parts tied together",
            ),
            (
                "Parts that fail with others, that wear",
                "dependents that fail, Weibull",
                _FOLLOWED,
            ),
            (
                "Parts loaded by others' failures (`Cascade`), exponential",
                (
                    "failures that load others",
                    "failures that load others, one repair crew",
                ),
                "A Markov chain of the parts tied together",
            ),
            (
                "Parts loaded by others' failures (`Cascade`), that wear",
                (
                    "failures that load others, Weibull",
                    "failures that load others, Weibull, one repair crew",
                ),
                _FOLLOWED,
            ),
        ],
    ),
    (
        "Crews and spares",
        [
            (
                "Fewer crews than jobs, exponential lives and repairs",
                "one repair crew, exponential",
                "A Markov chain of the parts and the queue",
            ),
            (
                "Fewer crews than jobs, more than 200,000 states (nine "
                "parts or more)",
                "ten units, two repair crews",
                "The same chain without its longest queues, where that "
                "leaves next to nothing out; else simulated",
            ),
            (
                "Fewer crews than jobs, parts that wear, repairs all at one "
                "rate",
                "one repair crew, lives that wear",
                "In the long run only the mean of each life counts",
            ),
            (
                "Fewer crews than jobs, parts that wear",
                "one repair crew",
                _FOLLOWED,
            ),
            (
                "Crews that take time to come",
                "a repair crew with a delay",
                "The same chain, with the delay in it",
            ),
            (
                "Fewer crews than jobs, asked for only after a delay",
                "a delay before a limited crew",
                "No exact or numerical method yet",
            ),
            (
                "Crews that work shifts",
                "repair crews on shifts",
                "No exact or numerical method yet",
            ),
            (
                "A shelf of spares that may be empty",
                "a shelf of spares",
                "No exact or numerical method yet",
            ),
        ],
    ),
    (
        "Load and duty that change with time",
        [
            (
                "Runs part of the time, on a pattern that repeats",
                (
                    "operated part of the time",
                    "operated part of the time, maintained by running hours",
                ),
                "Its running time as its clock",
            ),
            (
                "A duty plan that changes",
                "on a duty plan that changes, repaired over a time",
                "A renewal equation on the plan's own clock",
            ),
            (
                "A load or covariates that change",
                "covariate path, proportional hazards",
                "A renewal equation, each unit's life by when it is put in",
            ),
            (
                "Any of those with planned replacement",
                "covariate schedule, proportional hazards, maintained",
                "No exact or numerical method yet",
            ),
        ],
    ),
    (
        "Structure",
        [
            (
                "Series, parallel, *k*-out-of-*n*, bridges, any mesh, with "
                "capacities or none",
                ("koon", "capacities"),
                "The diagram's logic, evaluated exactly on the parts' values",
            ),
            (
                "A diagram inside a diagram (`NonRepairableRBD`, "
                "`RepairableRBD`)",
                "nested_one_level",
                "As its own parts are",
            ),
            (
                "A junction (`PerfectReliability`)",
                "junction, bought",
                "It never fails",
            ),
            (
                "A diagram too cross-linked to work out",
                "too meshed",
                "Rare: its logic has more steps than the limit",
            ),
        ],
    ),
]

#: The components with nothing to settle to, so with no long run to simulate.
NO_LONG_RUN = {
    "demand times",
    "life with demands at set times",
    "fitted Crow-AMSAA process",
    "mixture life, imperfect repair",
    "replaced at given times",
    "minimal repair in no time",
    "minimal repair, repairs that take time",
    "imperfect repair",
}


#: The diagrams, each kind built once.
_LIVES = functools.cache(catalogue.life_kinds)
_UNREPAIRED = functools.cache(catalogue.nonrepairable_kinds)
_REPAIRED = functools.cache(catalogue.repairable_kinds)


def _all(kinds: Kinds) -> Tuple[str, ...]:
    """The names a row speaks for."""
    return (kinds,) if isinstance(kinds, str) else kinds


def _alone(node) -> NonRepairableRBD:
    """A diagram of the ``node`` alone."""
    return NonRepairableRBD([("s", "a"), ("a", "t")], {"a": node})


def _own_kinds() -> Dict[str, Callable]:
    """The nodes that the catalogue has no diagram of, each made on call."""
    units = [surv.Weibull.from_params([100.0 + i, 2.0]) for i in range(10)]
    steady = surv.Exponential.from_params([0.01])
    in_turn = [("s", "a"), ("a", "b"), ("b", "t")]
    return {
        "perfect": lambda: NonRepairableRBD(
            in_turn, {"a": PerfectReliability, "b": PerfectUnreliability}
        ),
        "degrading, exponential": lambda: _alone(
            DegradingNode([(1.0, steady), (0.5, steady)])
        ),
        "standby, four running, spares that differ": lambda: _alone(
            StandbyModel(units[:9], k=4)
        ),
        "standby, four running, six that differ": lambda: _alone(
            StandbyModel(units, k=4)
        ),
        "standby, three running, six that differ": lambda: _alone(
            StandbyModel(units[:9], k=3)
        ),
    }


def _unrepaired_cells(kind: str) -> List[str]:
    """Whether the reliability at a time and the mean life of the diagram
    are exact, numerical or simulated."""
    own = _own_kinds()
    if kind in own:
        rbd = own[kind]()
    elif kind in _LIVES():
        rbd = _alone(_LIVES()[kind])
    else:
        rbd = _UNREPAIRED()[kind]
    report = rbd.analysis_routes()
    # (Where it is refused, what takes the diagram at all draws its lives.)
    drawn = report["sf"].route == routes.REFUSED
    return [
        WORDS.get(report["random" if drawn else method].route, NONE)
        for method in ("sf", "mean")
    ]


def _repaired_cells(kind: str) -> List[str]:
    """Whether the long run, the values over time and the first failure of
    the diagram are exact, numerical or simulated."""
    rbd = _REPAIRED()[kind]
    report = rbd.analysis_routes()
    drawn = WORDS.get(report["availability"].route, NONE)
    cells = [
        WORDS.get(report[method].route, drawn)
        for method in ("mean_availability", "point_availability")
    ]
    if kind in NO_LONG_RUN:
        assert report["mean_availability"].route == routes.REFUSED, kind
        cells[0] = NONE
    first = report["first_failure_sf"].route
    if first != routes.REFUSED:
        return cells + [WORDS[first]]
    try:
        rbd.first_failure_sf(1.0, method="simulate", mc_samples=2, seed=1)
    except (NotImplementedError, routes.Refused):
        return cells + [NONE]
    return cells + [WORDS[routes.SIMULATED]]


def _table(head: List[str], groups: List[Group], cells: Callable) -> str:
    """The ``groups``' rows, each with its ``cells``, under the ``head``."""
    lines = [
        "| " + " | ".join(head) + " |",
        "|---|" + "---|" * (len(head) - 1),
    ]
    for title, rows in groups:
        lines.append(f"| **{title}** |" + " |" * (len(head) - 1))
        for label, kinds, how in rows:
            found = {kind: tuple(cells(kind)) for kind in _all(kinds)}
            assert len(set(found.values())) == 1, (label, found)
            each = next(iter(found.values()))
            lines.append("| " + " | ".join([label, *each, how]) + " |")
    return "\n".join(lines)


def tables() -> str:
    """The page's tables, between their markers."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unrepaired = _table(
            ["Node", "Reliability at a time", "Mean life", "How"],
            UNREPAIRED,
            _unrepaired_cells,
        )
        repaired = _table(
            [
                "Component",
                "Long run",
                "Over time",
                "First failure",
                "How",
            ],
            REPAIRED,
            _repaired_cells,
        )
    return "\n\n".join(
        [
            START,
            "## Diagrams that are not repaired",
            unrepaired,
            "## Repairable diagrams",
            repaired,
            END,
        ]
    )


def write(path: pathlib.Path) -> None:
    """Put ``tables()`` into the page at ``path``, between its markers."""
    text = path.read_text()
    start, end = text.index(START), text.index(END) + len(END)
    path.write_text(text[:start] + tables() + text[end:])


if __name__ == "__main__":
    write(pathlib.Path(__file__).resolve().parents[2] / "docs" / "nodes.md")
