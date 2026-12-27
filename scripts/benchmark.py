"""Measure where RePyability's time goes, on workloads sized like real use.

    python scripts/benchmark.py                  # the table of workloads
    python scripts/benchmark.py -k tornado       # those whose name has it
    python scripts/benchmark.py --repeat 7       # best of 7 (default 5)
    python scripts/benchmark.py --profile "repairable: tornado(x)"
    python scripts/benchmark.py --digest         # a digest of each
                                                 # workload's value
    python scripts/benchmark.py --docs           # every statement of the
                                                 # docs' examples, slowest
                                                 # first
    python scripts/benchmark.py --docs maintenance schedule

The table's workloads are two diagrams whose size is given (``--pairs``,
``--bridges``): a repairable line of redundant pairs (Weibull lives,
lognormal repairs, seven kinds of unit) and a non-repairable chain of
bridges, each asked what a study asks (values over time, long-run values,
importance measures, sensitivities, both simulation engines, a priced run),
a small meshed repairable diagram (a bridge feeding a 2-out-of-3 vote
and four units in series) for the analyses that rebuild the diagram with
a lever moved, and small ones of the other kinds: repair crews,
common-cause groups, an interval search, a phased mission, a campaign, a
network and a calendar of tasks. Each is run ``--repeat`` times after a
first call (which pays imports and numba's compiling, several minutes the
first time ever on a machine, and is reported apart), and its best,
median and worst times are given: the spread says how far to trust them,
as does the machine's load average, printed first; on a busy machine the
least processor time (``cpu best``) is the steadier figure. Compare trees by
running it in each (``PYTHONPATH=<tree>``), and their values with
``--digest``: an md5 of each workload's whole result with every float
written as its hex, so two trees give one digest only if they agree to the
last bit (the simulations are seeded).

``--docs`` runs the code blocks of ``docs/`` and ``README.md`` as written
(crews, common-cause groups, phased missions, networks, campaigns,
schedules, interval searches and the rest, at the sizes the guide shows)
and times each top-level statement once: where a page's time goes.

A measurement, not a test: nothing here is asserted, and no test may
assert a wall time (``test_evaluation_costs.py`` counts evaluations
instead).
"""

import argparse
import ast
import cProfile
import hashlib
import importlib.util
import json
import os
import pstats
import re
import statistics
import textwrap
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import surpyval as surv
from scipy import stats

import repyability
from repyability import (
    BetaFactor,
    Campaign,
    CCFGroup,
    Leg,
    Network,
    NonRepairable,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RepairableRBD,
)
from repyability.schedule import Recurrence, Task, work_by_period

ROOT = Path(__file__).resolve().parent.parent
Weibull = surv.Weibull.from_params
LogNormal = surv.LogNormal.from_params
Exponential = surv.Exponential.from_params


def unit(i: int) -> dict:
    """One of seven kinds of repairable unit."""
    return {
        "reliability": Weibull([400.0 + 50.0 * (i % 7), 1.8]),
        "repairability": LogNormal([2.0, 0.5]),
        "repair_cost": 100.0 + 10.0 * (i % 7),
    }


def pairs(n: int) -> RepairableRBD:
    """``n`` redundant pairs in series: ``2 n`` components."""
    edges: list = []
    nodes: dict = {}
    before = "s"
    for i in range(n):
        a, b, after = f"a{i}", f"b{i}", f"j{i}"
        edges += [(before, a), (before, b), (a, after), (b, after)]
        nodes[a], nodes[b] = unit(2 * i), unit(2 * i + 1)
        nodes[after] = PerfectReliability()
        before = after
    edges.append((before, "t"))
    return RepairableRBD(edges, nodes, downtime_cost_rate=50.0)


def meshed() -> RepairableRBD:
    """A bridge feeding a 2-out-of-3 vote and four units in series: 12
    components."""
    edges = [
        ("s", "a"),
        ("s", "b"),
        ("a", "c"),
        ("b", "c"),
        ("a", "d"),
        ("c", "d"),
        ("b", "e"),
        ("c", "e"),
        ("d", "m"),
        ("e", "m"),
        ("m", "v1"),
        ("m", "v2"),
        ("m", "v3"),
        ("v1", "v"),
        ("v2", "v"),
        ("v3", "v"),
        ("v", "x1"),
        ("x1", "x2"),
        ("x2", "x3"),
        ("x3", "x4"),
        ("x4", "t"),
    ]
    names = ["a", "b", "c", "d", "e", "v1", "v2", "v3"]
    names += ["x1", "x2", "x3", "x4"]
    nodes: dict = {name: unit(i) for i, name in enumerate(names)}
    nodes["m"] = nodes["v"] = PerfectReliability()
    return RepairableRBD(edges, nodes, k={"v": 2})


def bridges(n: int) -> NonRepairableRBD:
    """``n`` bridges in series: ``5 n`` components."""
    edges: list = []
    nodes: dict = {}
    before = "s"
    for i in range(n):
        a, b, c, d, e, after = (f"{x}{i}" for x in "abcdej")
        edges += [(before, a), (before, b), (a, c), (b, c), (a, d)]
        edges += [(c, d), (b, e), (c, e), (d, after), (e, after)]
        for k, name in enumerate((a, b, c, d, e)):
            nodes[name] = (
                Weibull([1000.0 + 100.0 * ((i + k) % 5), 1.5 + 0.1 * (k % 3)])
                if k % 2
                else LogNormal([7.0 + 0.1 * (i % 3), 0.6])
            )
        nodes[after] = PerfectReliability()
        before = after
    edges.append((before, "t"))
    return NonRepairableRBD(edges, nodes)


def series(n: int) -> RepairableRBD:
    """``n`` units in series."""
    names = [f"u{i}" for i in range(n)]
    edges = list(zip(["s"] + names, names + ["t"]))
    return RepairableRBD(edges, {x: unit(i) for i, x in enumerate(names)})


def maintained(n: int) -> RepairableRBD:
    """``n`` units in series, each replaced at an age."""
    names = [f"u{i}" for i in range(n)]
    edges = list(zip(["s"] + names, names + ["t"]))
    nodes = {
        name: {
            "reliability": Weibull([1000.0 + 100.0 * i, 2.5]),
            "repairability": LogNormal([3.0, 0.5]),
            "replace_cost": 5000.0,
            "preventive": {
                "interval": 600.0,
                "policy": "age",
                "duration": Weibull([8.0, 3.0]),
                "cost": 1000.0,
            },
        }
        for i, name in enumerate(names)
    }
    return RepairableRBD(edges, nodes, downtime_cost_rate=500.0)


def crewed(n: int, **options) -> RepairableRBD:
    """``n`` redundant pairs of exponential units in series, with
    ``options``."""
    edges: list = []
    nodes: dict = {}
    before = "s"
    for i in range(n):
        a, b, after = f"a{i}", f"b{i}", f"j{i}"
        edges += [(before, a), (before, b), (a, after), (b, after)]
        for name in (a, b):
            nodes[name] = {
                "reliability": Exponential([1.0 / (400.0 + 50.0 * i)]),
                "repairability": Exponential([1.0 / (8.0 + i)]),
            }
        nodes[after] = PerfectReliability()
        before = after
    edges.append((before, "t"))
    return RepairableRBD(edges, nodes, **options)


def shared_cause(n: int) -> RepairableRBD:
    """``crewed(n)`` with a beta-factor group on each pair."""
    groups = [CCFGroup([f"a{i}", f"b{i}"], BetaFactor(0.1)) for i in range(n)]
    return crewed(n, ccf_groups=groups)


def aircraft() -> Dict[str, NonRepairableRBD]:
    """The diagrams of a twin-engined aircraft's phases."""
    models = {
        "e1": Weibull([2000.0, 1.5]),
        "e2": Weibull([2000.0, 1.5]),
        "g1": Exponential([1 / 600.0]),
        "g2": Exponential([1 / 600.0]),
        "nav": Exponential([1 / 2500.0]),
    }

    def diagram(edges):
        used = {n for edge in edges for n in edge} - {"s", "t"}
        return NonRepairableRBD(edges, {n: models[n] for n in used})

    both = [("s", "e1"), ("e1", "e2"), ("e2", "g1"), ("e2", "g2")]
    both += [("g1", "t"), ("g2", "t")]
    either = [("s", "e1"), ("s", "e2"), ("e1", "g1"), ("e1", "g2")]
    either += [("e2", "g1"), ("e2", "g2"), ("g1", "nav"), ("g2", "nav")]
    either += [("nav", "t")]
    return {"both": diagram(both), "either": diagram(either)}


def mission(legs: int) -> PhasedMission:
    """A flight of ``legs`` legs: ``3 legs`` phases."""
    phases = aircraft()
    return PhasedMission(
        [
            (f"{name} {i}", hours, phases[which])
            for i in range(legs)
            for name, hours, which in (
                ("take-off", 0.2, "both"),
                ("cruise", 5.5, "either"),
                ("landing", 0.3, "both"),
            )
        ]
    )


def deployment() -> Campaign:
    """Three aircraft ferried out, flown for sixty days and ferried
    home, with no spares."""
    phases = aircraft()
    ferry = mission(1)
    sortie = PhasedMission(
        [
            ("take-off", 0.2, phases["both"]),
            ("task", 2.0, phases["either"]),
            ("recovery", 0.8, phases["both"]),
        ]
    )
    return Campaign(
        [
            Leg("ferry out", ferry, count=3, spares=False),
            Leg("deployed", sortie, count=60, every=24.0),
            Leg("ferry home", ferry, count=3, spares=False),
        ],
        members={
            "A": {"e1": 300.0, "e2": 300.0, "g1": 100.0, "g2": 400.0},
            "B": {"e1": 1200.0, "e2": 50.0, "nav": 2000.0},
            "C": {"g1": 800.0, "g2": 800.0},
        },
    )


def mesh(n: int) -> Network:
    """An ``n`` by ``n`` grid of links, corner to corner."""
    cable = Exponential([0.05])
    links = {}
    for i in range(n):
        for j in range(n):
            if j + 1 < n:
                links[f"h{i}{j}"] = ((i, j), (i, j + 1), cable)
            if i + 1 < n:
                links[f"v{i}{j}"] = ((i, j), (i + 1, j), cable)
    return Network(links, source=(0, 0), target=(n - 1, n - 1))


def bearing() -> NonRepairable:
    """A part replaced at an age or on failure."""
    return NonRepairable(
        Weibull([1000.0, 2.5]), planned_cost=1.0, unplanned_cost=5.0
    )


def tasks() -> list:
    """A site's recurring tasks."""
    return [
        Task(
            f"task {i}",
            every=Recurrence.every(1 + i % 5, "weeks", "2026-07-15"),
            duration=1.0 + i % 3,
            cost=100.0 + 10.0 * i,
        )
        for i in range(40)
    ]


def workloads(n_pairs: int, n_bridges: int) -> Dict[str, Callable]:
    """Each workload by name: a function building what it measures and
    returning the call to time (so a call never finds what the one before
    it kept on the diagram)."""
    hours = np.linspace(0.0, 5000.0, 201)
    numba = importlib.util.find_spec("numba") is not None

    def of(build: Callable, call: Callable) -> Callable:
        def made():
            diagram = build()
            return lambda: call(diagram)

        return made

    def line(call):
        return of(lambda: pairs(n_pairs), call)

    def small(call):
        return of(meshed, call)

    def chain(call):
        return of(lambda: bridges(n_bridges), call)

    def simulated(engine: str, runs: int, **options):
        return line(
            lambda r: r.availability(
                t_simulation=2000.0,
                mc_samples=runs,
                seed=1,
                engine=engine,
                **options,
            )
        )

    found = {
        "repairable: build": lambda: lambda: pairs(n_pairs),
        "repairable: mean_availability": line(lambda r: r.mean_availability()),
        "repairable: point_availability(201 times)": line(
            lambda r: r.point_availability(hours)
        ),
        "repairable: mission_availability": line(
            lambda r: r.mission_availability(5000.0)
        ),
        "repairable: expected_failures": line(
            lambda r: r.expected_failures(5000.0)
        ),
        "repairable: expected_cost": line(lambda r: r.expected_cost(5000.0)),
        "repairable: mean_time_to_first_failure": of(
            lambda: series(12), lambda r: r.mean_time_to_first_failure()
        ),
        "repairable: importances()": line(lambda r: r.importances()),
        "repairable: importances(x)": small(lambda r: r.importances(x=500.0)),
        "repairable: importances(window)": small(
            lambda r: r.importances(window=500.0)
        ),
        "repairable: parameter_sensitivity()": line(
            lambda r: r.parameter_sensitivity()
        ),
        "repairable: parameter_sensitivity(x)": small(
            lambda r: r.parameter_sensitivity(x=500.0)
        ),
        "repairable: tornado()": line(lambda r: r.tornado()),
        "repairable: tornado(x)": small(lambda r: r.tornado(x=500.0)),
        "repairable: tornado(window)": small(
            lambda r: r.tornado(window=500.0)
        ),
        "repairable: point_availability_uncertainty": small(
            lambda r: r.point_availability_uncertainty(
                500.0,
                {"a": {"alpha": stats.uniform(350.0, 100.0)}},
                n_draws=50,
                seed=1,
            )
        ),
        "repairable: simulate, python, 200 runs": simulated("python", 200),
        "repairable: npv_distribution, 10,000 runs": small(
            lambda r: r.npv_distribution(
                8760.0, discount_rate=1e-5, mc_samples=10_000, seed=1
            )
        ),
        "repairable: optimal_replacement_intervals": of(
            lambda: maintained(4),
            lambda r: r.optimal_replacement_intervals(),
        ),
        "crews: mean_availability, one crew": of(
            lambda: crewed(3, repair_crews=1),
            lambda r: r.mean_availability(),
        ),
        "crews: point_availability(201 times), one crew": of(
            lambda: crewed(3, repair_crews=1),
            lambda r: r.point_availability(hours),
        ),
        "common cause: point_availability(201 times)": of(
            lambda: shared_cause(4), lambda r: r.point_availability(hours)
        ),
        "common cause: importances()": of(
            lambda: shared_cause(4), lambda r: r.importances()
        ),
        "mission: unreliability, 12 phases": of(
            lambda: mission(4), lambda m: m.unreliability()
        ),
        "mission: parameter_sensitivity, 12 phases": of(
            lambda: mission(4), lambda m: m.parameter_sensitivity()
        ),
        "mission: reliability_interval, 100,000 runs": of(
            lambda: mission(4),
            lambda m: m.reliability_interval(100_000, seed=1),
        ),
        "campaign: completion": of(deployment, lambda c: c.completion()),
        "network: sf, 6 by 6 grid": of(lambda: mesh(6), lambda n: n.sf(1.0)),
        "network: mean, 6 by 6 grid": of(lambda: mesh(6), lambda n: n.mean()),
        "network: importances, 6 by 6 grid": of(
            lambda: mesh(6), lambda n: n.birnbaum_importance(1.0)
        ),
        "part: optimal_replacement_policy": of(
            bearing, lambda p: p.optimal_replacement_policy()
        ),
        "schedule: work_by_period, 40 tasks, 5 years": of(
            tasks,
            lambda t: work_by_period(t, "month", "2026-11-16", "2031-11-15"),
        ),
        "non-repairable: build": lambda: lambda: bridges(n_bridges),
        "non-repairable: sf(201 times)": chain(lambda r: r.sf(hours)),
        "non-repairable: mean": chain(lambda r: r.mean()),
        "non-repairable: bx_life": chain(lambda r: r.bx_life(10)),
        "non-repairable: importances": chain(lambda r: r.importances(500.0)),
        "non-repairable: joint_importance": chain(
            lambda r: r.joint_importance(500.0)
        ),
        "non-repairable: parameter_sensitivity": chain(
            lambda r: r.parameter_sensitivity(500.0)
        ),
        "non-repairable: tornado": chain(lambda r: r.tornado(500.0)),
        "non-repairable: random, 100,000 draws": chain(
            lambda r: r.random(100_000, seed=1)
        ),
    }
    if numba:
        found["repairable: simulate, numba, 20,000 runs"] = simulated(
            "numba", 20_000
        )
        found["repairable: simulate, numba, 20,000 runs, plain"] = simulated(
            "numba", 20_000, control_variate=False
        )
    return found


def timed(made: Callable, repeat: int) -> Tuple[float, List[float], float]:
    """The first call's time, each of ``repeat`` more, every one on a
    diagram built for it, and the least processor time of those (this
    process's and its threads': what a busy machine changes least)."""
    times, processor = [], []
    for _ in range(repeat + 1):
        call = made()
        start, used = time.perf_counter(), time.process_time()
        call()
        times.append(time.perf_counter() - start)
        processor.append(time.process_time() - used)
    return times[0], times[1:], min(processor[1:])


def table(found: Dict[str, Callable], repeat: int) -> None:
    print(
        f"{'workload':52s} {'first':>9s} {'best':>9s} {'median':>9s} "
        f"{'worst':>9s} {'cpu best':>9s}   (seconds, of {repeat})"
    )
    for name, made in found.items():
        try:
            first, times, processor = timed(made, repeat)
        except Exception as error:  # a measurement: report and go on
            print(f"{name:52s} {type(error).__name__}: {str(error)[:60]}")
            continue
        print(
            f"{name:52s} {first:9.4f} {min(times):9.4f} "
            f"{statistics.median(times):9.4f} {max(times):9.4f} "
            f"{processor:9.4f}",
            flush=True,
        )


def profile(made: Callable, rows: int) -> None:
    made()()  # imports and compiling, not what is measured
    call = made()
    profiler = cProfile.Profile()
    profiler.enable()
    call()
    profiler.disable()
    pstats.Stats(profiler).sort_stats("cumulative").print_stats(rows)


def hexed(value):
    """``value`` with every float as its hex, for a digest."""
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if isinstance(value, np.ndarray):
        return [hexed(x) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(key): hexed(x) for key, x in value.items()}
    if isinstance(value, (list, tuple)):
        return [hexed(x) for x in value]
    if isinstance(value, (str, int, bool, type(None))):
        return value
    if hasattr(value, "__dict__"):
        return hexed(vars(value))
    return repr(value)


def digests(found: Dict[str, Callable]) -> None:
    """An md5 of each workload's value (less the engine a run names:
    the engines agree)."""
    from repyability.rbd.results import plain

    for name, made in found.items():
        value = made()()
        try:
            value = plain(value)
        except Exception:  # not a result object: as it is
            pass
        if isinstance(value, dict):
            value.pop("engine", None)
        text = json.dumps(hexed(value), sort_keys=True, default=repr)
        print(f"{name:52s} {hashlib.md5(text.encode()).hexdigest()}")


def docs(only: List[str], slowest: int) -> None:
    """Time each top-level statement of the docs' python blocks, a page's
    blocks sharing one namespace, and print the slowest."""
    pages = [
        page
        for page in sorted((ROOT / "docs").rglob("*.md"))
        if ".lake" not in page.parts  # the libraries Lean keeps
    ] + [ROOT / "README.md"]
    block = re.compile(r"^([ \t]*)```python\n(.*?)^[ \t]*```", re.S | re.M)
    rows = []
    for page in pages:
        where = str(page.relative_to(ROOT))
        if only and not any(part in where for part in only):
            continue
        text = page.read_text()
        namespace: dict = {"__name__": "__docs__"}
        started = time.perf_counter()
        for match in block.finditer(text):
            source = textwrap.dedent(match.group(2))
            first = text[: match.start(2)].count("\n") + 1
            try:
                tree = ast.parse(source)
            except SyntaxError:  # a fragment, not for running
                continue
            for node in tree.body:
                code = compile(ast.Module([node], []), where, "exec")
                start = time.perf_counter()
                try:
                    exec(code, namespace)
                except Exception:  # an example of a refusal, or a fragment
                    pass
                taken = time.perf_counter() - start
                text_of = ast.get_source_segment(source, node) or ""
                rows.append((taken, where, first + node.lineno - 1, text_of))
        print(f"{where:50s} {time.perf_counter() - started:8.1f}", flush=True)
    print()
    for taken, where, line, source in sorted(rows, reverse=True)[:slowest]:
        shown = " ".join(source.split())[:80]
        print(f"{taken:8.2f}  {where}:{line}  {shown}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-k", default="", help="workloads whose name has it")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=35)
    parser.add_argument("--bridges", type=int, default=10)
    parser.add_argument("--profile", metavar="NAME")
    parser.add_argument("--rows", type=int, default=40)
    parser.add_argument("--docs", nargs="*", metavar="PAGE")
    parser.add_argument("--digest", action="store_true")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    load = ", ".join(f"{value:.2f}" for value in os.getloadavg())
    print(
        f"repyability {repyability.__version__} from "
        f"{Path(repyability.__file__).parent}; load average {load} on "
        f"{os.cpu_count()} cores"
    )
    if args.docs is not None:
        docs(args.docs, args.rows)
        return
    found = workloads(args.pairs, args.bridges)
    if args.profile:
        profile(found[args.profile], args.rows)
        return
    chosen = {n: m for n, m in found.items() if args.k in n}
    if args.digest:
        digests(chosen)
        return
    table(chosen, args.repeat)


if __name__ == "__main__":
    main()
