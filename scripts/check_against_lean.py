"""Run RePyability's reliabilities beside a calculator proven in Lean.

    python scripts/check_against_lean.py            # all of it, minutes
    python scripts/check_against_lean.py --quick    # a tenth of it

For a person to run before a release. It draws random diagrams from fixed
seeds and works each one out with ``NonRepairableRBD`` and with the
calculator of ``docs/proofs/lean``, which is exact and proven right. It
compares three things:

- **The reliability and the unreliability**, to a relative 1e-12. Both are
  given the very same numbers: every chance is a multiple of 2**-52, which a
  float holds exactly together with its complement.
- **The minimal path sets and cut sets**: that the lists are the same, the
  counts that are made without listing, and the cut sets up to a size.
- **Common causes**: the reliability and the unreliability with groups of
  parts drawn at random, of every model, to a relative 1e-12. The calculator
  is given what each group's causes may do and how often, worked out here
  from what the guide says of each model, to 60 digits.

Each diagram is worked out in every way that RePyability has: its core's
steps made from the graph (``"bdd"``) and, where there are not too many of
them, from the path sets (``"paths"``); and, with numba installed, with the
search and the replay compiled as well as in Python. Then once more with
some of its parts always working and folded out (``modular.fold``, as a
``RepairableRBD`` does with its junctions). Common causes are conditioned on
and, where several groups share a part of the diagram, written out as parts of
their own, whichever RePyability would choose.
It also makes sure that no rule is left to use when the reduction stops. The
proof takes that as given where one vertex is left; elsewhere a rule left
over changes no answer, but leaves the core larger than it need be.

It needs Lean (``lake`` on the path; see docs/proofs/lean/README.md). It
ends with an error if there is no Lean, if any two answers differ, or if a
diagram could not be compared (as one refused as too meshed).
"""

import argparse
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import warnings
from collections import Counter
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import combinations
from math import comb, prod
from pathlib import Path

import numpy as np
from surpyval import FixedEventProbability

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    NonRepairableRBD,
    Shocks,
)
from repyability.rbd import _ccf_modules, _compiled, bdd, modular
from repyability.rbd.rbd_graph import RBDGraph

LEAN = Path(__file__).resolve().parent.parent / "docs" / "proofs" / "lean"
CALCULATOR = LEAN / ".lake" / "build" / "bin" / "calculator"

BITS = 52
ONE = 2**BITS
#: How close the answers must be, each relative to the exact one.
TOLERANCE = Fraction(1, 10**12)
#: The most ways through a core (``modular._path_count``) for which its
#: steps are made from its path sets too: listing more takes too long.
MOST_PATHS = 1500
#: How many diagrams of each kind, each from a seed of its own.
COUNTS = {
    "small": 4000,
    "near": 1200,
    "layers": 400,
    "nested": 1600,
    "grouped": 2400,
}
#: The most sets that the calculator looks through in one step of listing
#: them. A diagram that takes more is left out, and counted.
MOST_SETS = 1500
#: What the chances of common causes are counted in for the calculator, to
#: which they are rounded (by less than 1e-70, where a float has 1e-16).
CAUSE_BITS = 240
#: The most combinations of what the groups' causes may do, and the most
#: vertices, with which a diagram is worked out with common causes: the
#: calculator goes through the diagram for each.
MOST_COMBINATIONS, MOST_VERTICES = 300, 40


class Diagram:
    """A random diagram: vertices ``0, 1, ...``, each after all of its
    predecessors, between ``"s"`` and ``"t"``."""

    def __init__(self, kind, seed):
        self.name = f"{kind} {seed}"
        self.rng = np.random.default_rng([list(COUNTS).index(kind), seed])
        self.pred = []
        self.k = {}
        getattr(self, kind)()
        self.join(kind == "grouped")
        self.repeat(kind == "small")
        self.chances()
        # A few parts to fold out, drawn apart from all of the above.
        parts, rng = self.parts(), np.random.default_rng([99, seed])
        many = int(rng.integers(1, max(2, len(parts) // 4 + 1)))
        self.perfect = {parts[i] for i in rng.permutation(len(parts))[:many]}

    # -- the kinds of diagram ----------------------------------------------

    def small(self):
        """As the package's own test against enumeration draws them, but to
        16 vertices."""
        for i in range(self.rng.integers(2, 17)):
            self.vertex(self.some(["s", *range(i)], 3))

    def near(self):
        """A mesh in which each vertex is fed by some just before it."""
        width = int(self.rng.integers(3, 11))
        for i in range(self.rng.integers(12, 101)):
            self.vertex(
                self.some((["s"] * (i < width) + [*range(i)])[-width:], 3)
            )

    def layers(self):
        """Layers, each vertex fed by those beside its place in the last: a
        chain of bridges, made wider and with votes."""
        width = int(self.rng.integers(2, 8))
        last = ["s"]
        for _ in range(self.rng.integers(2, 151 // width)):
            layer = []
            for j in range(width):
                beside = last[max(0, j - 1) : j + 2] or last[-1:]
                layer.append(self.vertex(self.some(beside, 3)))
            last = layer

    def grouped(self):
        """As ``nested``, but with few enough vertices to list its sets,
        and no edge across its groups."""
        self.nested(4, 31)

    def nested(self, least=10, most=301):
        """Series, parallel and voting groups, bridges and small meshes,
        nested."""
        self.limit = int(self.rng.integers(least, most))
        inputs = ["s"]
        while len(self.pred) < self.limit // 2:
            inputs = self.group(int(self.rng.integers(1, 6)), inputs)

    def group(self, depth, inputs):
        """A nested group fed by ``inputs``: what it ends in."""
        r = self.rng.random()
        if depth == 0 or r < 0.1 or len(self.pred) > self.limit:
            return [self.vertex(inputs)]
        if r < 0.35:
            for _ in range(self.rng.integers(2, 5)):
                inputs = self.group(depth - 1, inputs)
            return inputs
        if r < 0.6:
            ends = []
            for _ in range(self.rng.integers(2, 4)):
                ends += self.group(depth - 1, inputs)
            # (Few ends, or what follows is too meshed.)
            return ends if len(ends) < 5 else [self.vertex(ends)]
        if r < 0.8:
            members = []
            for _ in range(self.rng.integers(3, 6)):
                ends = self.group(depth - 1, inputs)
                one = len(ends) == 1
                members.append(ends[0] if one else self.vertex(ends))
            k = int(self.rng.integers(2, len(members) + 1))
            return [self.vertex(members, k)]
        if r < 0.9:
            a, b = self.vertex(inputs), self.vertex(inputs)
            c = self.vertex([a, b])
            return [self.vertex([a, c]), self.vertex([b, c])]
        first = len(self.pred)
        for _ in range(self.rng.integers(3, 9)):
            drawn = [*range(first, len(self.pred))][-4:]
            fed = self.some(drawn, 3) if drawn else []
            if not fed or self.rng.random() < 0.3:
                fed = list(dict.fromkeys([*fed, *inputs]))
            self.vertex(fed)
        fed = {u for p in self.pred[first:] for u in p}
        ends = [v for v in range(first, len(self.pred)) if v not in fed]
        return ends if len(ends) < 5 else [self.vertex(ends)]

    # -- its pieces --------------------------------------------------------

    def some(self, places, most):
        """From one to ``most`` of ``places``."""
        n = self.rng.integers(1, min(most, len(places)) + 1)
        return [places[i] for i in self.rng.permutation(len(places))[:n]]

    def vertex(self, pred, k=None):
        v = len(self.pred)
        self.pred.append(list(pred))
        if k is None and len(pred) > 1 and self.rng.random() < 0.25:
            k = int(self.rng.integers(2, len(pred) + 1))
        self.k[v] = k or 1
        return v

    def join(self, plainly):
        """What feeds nothing feeds the output, with a few others and, now
        and then, the input (none of those ``plainly``)."""
        fed = {u for pred in self.pred for u in pred}
        n = len(self.pred)
        self.out = [v for v in range(n) if v not in fed]
        if not plainly and self.rng.random() < 0.5:
            late = [v for v in range(max(0, n - 6), n) if v in fed]
            self.out += self.some(late, 2) if late else []
        k = len(self.out) > 1 and self.rng.random() < 0.3
        self.k["t"] = int(self.rng.integers(2, len(self.out) + 1)) if k else 1
        if not plainly and self.rng.random() < 0.05:
            # (With k = 1 it always works, so mostly it needs another.)
            self.out.append("s")
            if self.rng.random() < 0.8:
                self.k["t"] += 1

    def repeat(self, anywhere):
        """In half of the diagrams, some vertices stand for the part of
        another: mostly of one near it."""
        n = len(self.pred)
        self.part = list(range(n))
        if self.rng.random() < 0.5:
            return
        far = int(self.rng.integers(0, 4))
        for i in range(far + int(self.rng.integers(1, max(2, n // 6)))):
            v = int(self.rng.integers(n))
            if anywhere or i < far:
                u = int(self.rng.integers(n))
            else:
                u = int(np.clip(v + self.rng.integers(-8, 9), 0, n - 1))
            if u != v and self.part[u] == u and v not in self.part[:v]:
                if v not in self.part[v + 1 :]:
                    self.part[v] = u

    def chances(self):
        """Each part's chance of working, as a whole number of 2**-52:
        anywhere, or all good parts; and up to four very close to 0 or 1."""
        n = len(self.pred)
        good = self.rng.random() < 0.4
        self.works = {}
        for v in range(n):
            if good:
                fails = int(ONE * 10.0 ** self.rng.uniform(-6, -1))
                self.works[v] = ONE - max(1, fails)
            else:
                self.works[v] = int(self.rng.integers(ONE // 50, ONE))
        if self.rng.random() < 0.5:
            for v in self.rng.permutation(n)[:4]:
                tiny = int(2.0 ** self.rng.uniform(0, 20))
                self.works[int(v)] = int(self.rng.choice([tiny, ONE - tiny]))

    # -- the two programs --------------------------------------------------

    def order(self):
        """The order in which the calculator takes the vertices: it matters
        only to its speed, and it checks that it is topological."""
        vertices = [*range(len(self.pred))]
        if len(vertices) > 40:
            return vertices
        ends = {"s": -1, "t": -2}
        pred = {
            v: {ends.get(u, u) for u in p}
            for v, p in [*enumerate(self.pred), (-2, self.out)]
        }
        succ = {u: {w for w in pred if u in pred[w]} for u in [-1, *vertices]}
        found = bdd.order(vertices, pred, succ, -1, -2)
        cost = [bdd._cost(o, pred, succ, -1, -2) for o in (vertices, found)]
        return vertices if cost[0] <= cost[1] else found

    def parts(self):
        return sorted(set(self.part))

    def graph(self):
        """The diagram as the calculator reads it, its parts numbered as in
        ``parts``."""
        number = {part: i for i, part in enumerate(self.parts())}

        def feeds(pred):
            return " ".join("i" if u == "s" else str(u) for u in pred)

        fields = [f"{self.k['t']} {feeds(self.out)}"] + [
            f"{v} {number[self.part[v]]} {self.k[v]} {feeds(self.pred[v])}"
            for v in self.order()
        ]
        return " ; ".join(fields)

    def line(self, perfect=()):
        """What to ask the calculator for the chances of working and of
        failing, the ``perfect`` parts always working."""
        weights = " ".join(
            str(ONE if part in perfect else self.works[part])
            for part in self.parts()
        )
        return f"{BITS} | {weights} | {self.graph()}"

    def arguments(self):
        """The diagram as ``NonRepairableRBD`` takes it, but for the parts'
        chances of failing in place of their models."""
        edges = [(u, v) for v, pred in enumerate(self.pred) for u in pred]
        edges += [(u, "t") for u in self.out]
        lives = {
            v: 1.0 - self.works[v] / ONE if part == v else part
            for v, part in enumerate(self.part)
        }
        return edges, lives, {v: k for v, k in self.k.items() if k > 1}

    def build(self, **options):
        edges, lives, k = self.arguments()
        models = {
            v: life if isinstance(life, int) else fails_with(life)
            for v, life in lives.items()
        }
        return NonRepairableRBD(
            edges, models, k=k, input_node="s", output_node="t", **options
        )


def fails_with(q):
    return FixedEventProbability.from_params(q)


def ways(numba):
    """The ways to work a diagram out: a name, how its core's steps are
    made, and whether the search and the replay are compiled."""
    yield "graph", "bdd", False
    yield "path sets", "paths", False
    if numba:
        yield "graph, compiled", "bdd", True
        yield "path sets, compiled", "paths", True


def reduced(d):
    """What the rules of the reduction leave of a diagram, as
    ``modular.decompose`` uses them."""
    edges, lives, k = d.arguments()
    graph = RBDGraph()
    graph.add_edges_from(edges)
    for v, needs in k.items():
        graph.nodes[v]["k"] = needs
    aliases = {v: part for v, part in lives.items() if isinstance(part, int)}
    reduction = modular._Reduction(
        graph, "s", "t", pinned=set(aliases) | set(aliases.values())
    )
    reduction.run()
    return reduction


def rule_left(reduction):
    """A rule that still applies somewhere, if one does."""
    for rule in ("_bypass", "_series", "_parallel", "_koon"):
        for v in [modular._SINK, *sorted(reduction.alive)]:
            if getattr(reduction, rule)(v):
                return rule
    return None


def ask(lines):
    """The calculator's answers, one a line, and how long it took."""
    lines = list(lines)
    start = time.perf_counter()
    lean = subprocess.run(
        [str(CALCULATOR)],
        input="".join(f"{line}\n" for line in lines),
        capture_output=True,
        text=True,
    )
    said = lean.stdout.splitlines()
    said += [lean.stderr[:200]] * (len(lines) - len(said))
    return said, time.perf_counter() - start


def nothing_found(seconds):
    return {
        "compared": Counter(),
        "met": Counter(),
        "seconds": Counter({"Lean": seconds}),
        "worst": (0.0, ""),
        "largest": Counter(),
        "wrong": [],
        "skipped": [],
        "left out": Counter(),
    }


def found_wrong(found, d, way, what):
    found["wrong"].append((len(d.pred), d.name, way, what))


def in_every_way(d, found, listed, work, may_refuse=""):
    """``work(way)`` in each way to work the diagram out. One that is
    refused as too meshed is skipped, which fails the check, or left out
    where it ``may_refuse``, which says why."""
    for way, method, compiled in ways(_compiled.available()):
        if method == "paths" and not listed:
            continue
        modular.CORE_METHOD = method
        bdd.COMPILED = compiled
        modular.COMPILED_STEPS = 1 if compiled else 10**12
        start = time.perf_counter()
        try:
            work(way)
        except Exception as error:  # Any error at all is a difference.
            said = f"{type(error).__name__}: {error}"
            if "too meshed" not in said:
                found_wrong(found, d, way, said)
            elif may_refuse:
                found["left out"][may_refuse] += 1
            else:
                found["skipped"].append((d.name, said))
            return
        finally:
            found["seconds"][way] += time.perf_counter() - start
        found["compared"][way] += 1
    found["compared"]["diagrams"] += 1
    largest = found["largest"]
    largest["vertices"] = max(largest["vertices"], len(d.pred))
    largest["parts"] = max(largest["parts"], len(d.parts()))


def numbers(d, found, way, names, values, exact, whole):
    """Compare floats with the right answers, each over ``whole``."""
    for what, value, right in zip(names, values, exact):
        off = off_by(value, right, whole)
        if off > TOLERANCE:
            found_wrong(
                found,
                d,
                way,
                f"{what} is {value!r}, and the right answer "
                f"{float(Fraction(right, whole))!r}",
            )
        else:
            found["worst"] = max(found["worst"], (float(off), d.name))


def compare(jobs):
    """Work out some diagrams both ways: what was found."""
    warnings.simplefilter("ignore")
    diagrams = [Diagram(kind, seed) for kind, seed in jobs]
    lines, seconds = ask(
        line for d in diagrams for line in (d.line(), d.line(d.perfect))
    )
    found = nothing_found(seconds)
    for i, d in enumerate(diagrams):
        said = " ".join(lines[2 * i : 2 * i + 2])
        whole = ONE ** len(d.parts())
        exact = answers(said, whole)
        if len(exact) != 4:
            found["skipped"].append((d.name, f"the calculator: {said[:200]}"))
        elif min(x for x in exact if x) * 2**1000 < whole:
            found["skipped"].append((d.name, "too small for a float"))
        else:
            compare_one(d, exact, whole, found)
    return found


def answers(said, whole):
    """The calculator's numbers, or none if they are not as they should be:
    the chances of working and of failing add up to ``whole``."""
    try:
        exact = [int(x, 16) for x in said.split(" ")]
    except ValueError:
        return []
    pairs = zip(exact[::2], exact[1::2])
    return exact if all(sum(pair) == whole for pair in pairs) else []


def few_paths(d, found):
    """Whether the core that the rules leave has few enough ways through to
    list them; and look whether they left a rule to use."""
    try:
        reduction = reduced(d)
        few = modular._path_count(reduction) <= MOST_PATHS
        rule = rule_left(reduction)
    except Exception as error:
        rule = f"{type(error).__name__}: {error}"
    if rule:
        found_wrong(found, d, "the rules", f"left: {rule}")
    return not rule and few


def compare_one(d, exact, whole, found):
    def work(way):
        rbd = d.build()
        values = [float(rbd.sf(1.0)), float(rbd.ff(1.0))]
        values += without(d, rbd)
        if way == "graph":
            meet(d, rbd, found["met"])
        names = ("sf", "ff", "folded, working", "folded, failing")
        numbers(d, found, way, names, values, exact, whole)

    in_every_way(d, found, few_paths(d, found), work)


def without(d, rbd):
    """The chances of working and failing with the ``perfect`` parts folded
    out of the structure."""
    p = {v: d.works[v] / ONE for v in d.parts() if v not in d.perfect}
    folded = modular.fold(rbd._decomposition(), d.perfect)
    works, fails = folded.probabilities(p, {v: 1.0 - x for v, x in p.items()})
    return [float(works), float(fails)]


def off_by(value, right, whole):
    """How far a float is from ``right / whole``, relative to it."""
    if not np.isfinite(value):
        return Fraction(1)
    n, m = value.as_integer_ratio()
    if right == 0:
        return Fraction(abs(n), m)
    return Fraction(abs(n * whole - right * m), right * m)


def meet(d, rbd, met):
    """Count what the diagram has that the check is there for."""
    structure = rbd._decomposition()
    kinds = {term[0] for term in structure.terms}
    met["a series group"] += modular.SERIES in kinds
    met["a parallel group"] += modular.PARALLEL in kinds
    met["a voting group"] += modular.KOON in kinds
    core = structure.root is None and not structure.always_works
    met["a core"] += core
    if core:
        met["a core of 100 steps or more"] += len(structure._core_plan[0]) > 99
    repeats = len(set(d.part)) < len(d.part)
    met["a part drawn in several places"] += repeats
    met["an edge from input to output"] += "s" in d.out
    met["more than 9 parts"] += len(d.parts()) > 9
    met["more than 50 parts"] += len(d.parts()) > 50


# -- the minimal path sets and cut sets ------------------------------------


def compare_sets(jobs):
    """List some diagrams' path sets and cut sets both ways."""
    warnings.simplefilter("ignore")
    diagrams = [Diagram(kind, seed) for kind, seed in jobs]
    lines, seconds = ask(f"sets {MOST_SETS} | {d.graph()}" for d in diagrams)
    found = nothing_found(seconds)
    for d, said in zip(diagrams, lines):
        fields = said.split("|")
        if "many" in fields:
            found["left out"]["with too many sets to list"] += 1
            continue
        parts = d.parts()
        try:
            listed = [
                [
                    frozenset(
                        part for i, part in enumerate(parts) if mask >> i & 1
                    )
                    for mask in map(int, field.split())
                ]
                for field in fields
            ]
            right = dict(zip(("path sets", "cut sets"), listed, strict=True))
        except ValueError:
            found["skipped"].append((d.name, f"the calculator: {said[:200]}"))
            continue
        compare_lists(d, right, found)
    return found


def compare_lists(d, right, found):
    # With some parts always working, a path set needs none of them, and a
    # cut set with one never happens.
    left = {s - d.perfect for s in right["path sets"]}
    folded = {
        "path sets": {s for s in left if not any(t < s for t in left)},
        "cut sets": {s for s in right["cut sets"] if not s & d.perfect},
    }
    order = 1 + len(d.pred) % 4

    def work(way):
        rbd = d.build()
        structure = modular.fold(rbd._decomposition(), d.perfect)
        lists = {
            "path sets": rbd.get_min_path_sets(include_in_out_nodes=False),
            "cut sets": rbd.get_min_cut_sets(),
            "folded, path sets": structure.path_sets(),
            "folded, cut sets": structure.cut_sets(),
            f"cut sets of up to {order}": rbd._decomposition().cut_sets(order),
        }
        wanted = {
            "path sets": right["path sets"],
            "cut sets": right["cut sets"],
            "folded, path sets": folded["path sets"],
            "folded, cut sets": folded["cut sets"],
            f"cut sets of up to {order}": [
                s for s in right["cut sets"] if len(s) <= order
            ],
        }
        counts = {
            "path sets": rbd.count_minimal_path_sets(),
            "cut sets": rbd.count_minimal_cut_sets(),
            "folded, path sets": structure.count_sets(True),
            "folded, cut sets": structure.count_sets(False),
        }
        for what, sets in lists.items():
            missing = set(wanted[what]) - sets
            extra = sets - set(wanted[what])
            if missing or extra:
                found_wrong(
                    found,
                    d,
                    way,
                    f"{what}: {len(missing)} of {len(wanted[what])} are "
                    f"missing, and {len(extra)} are not minimal sets",
                )
        for what, count in counts.items():
            if count != len(wanted[what]):
                found_wrong(
                    found,
                    d,
                    way,
                    f"{count} {what} counted, and there are "
                    f"{len(wanted[what])}",
                )
        if way == "graph":
            met = found["met"]
            meet(d, rbd, met)
            many = max(len(sets) for sets in right.values())
            met["more than 100 path sets or cut sets"] += many > 100
            size = max((len(s) for s in right["cut sets"]), default=0)
            met["a cut set of 5 parts or more"] += size > 4

    in_every_way(d, found, few_paths(d, found), work)


# -- common causes ---------------------------------------------------------


def common_causes(d):
    """Groups of the diagram's parts, drawn at random, with a common-cause
    model for each; the members of all but ``Shocks`` made alike."""
    kind, seed = d.name.split(" ")
    rng = np.random.default_rng([98, list(COUNTS).index(kind), int(seed)])
    free = [int(v) for v in rng.permutation(d.parts())]
    if rng.random() < 0.2:
        # Parts that next to never fail, where what two causes do together
        # is small beside what each does, and still counts.
        for v, fails in zip(d.parts(), rng.uniform(-13, -7, len(d.parts()))):
            d.works[v] = ONE - int(ONE * 10.0**fails)
    groups, left = [], MOST_COMBINATIONS
    # In half of them the shared causes have many outcomes between them.
    many_each = rng.random() < 0.5
    for _ in range(rng.integers(1, 5)):
        size = int(rng.integers(3 if many_each else 2, 5))
        if len(free) < size:
            break
        members = tuple(free[:size])
        model = drawn_model(rng, size, many_each)
        many = outcomes_most(model, size)
        if many > left:
            continue
        left //= many
        free = free[size:]
        groups.append((members, model))
        if not isinstance(model, Shocks):
            for v in members:
                d.works[v] = d.works[members[0]]
    return groups


def drawn_model(rng, size, many):
    share = [float(x) for x in rng.random(size)]
    if rng.random() < 0.2:
        # One of the letters or factors at an end of its range.
        share[int(rng.integers(size))] = float(rng.integers(2))
    options = [
        {"shocks": "exclusive"},
        {},
        {"basis": "rate"},
    ][rng.integers(3)]
    r = rng.random()
    if r < 0.25 and not many:
        options.pop("shocks", None)
        return BetaFactor(share[0], **options)
    if r < 0.55:
        return MGL(*share[1:], **options)
    if r < 0.85:
        share[0] += 1e-3
        alphas = [x / sum(share) for x in share]
        testing = ("staggered", "non-staggered")[rng.integers(2)]
        return AlphaFactor(alphas, testing=testing, **options)
    lethal = float(rng.random()) if rng.random() < 0.5 else 0.0
    return Shocks(float(rng.random()), 0.1 + 0.8 * share[0], lethal)


def outcomes_most(model, size):
    """The most outcomes that a group's shared causes have."""
    if isinstance(model, BetaFactor):
        return 2
    return 2**size - (0 if isinstance(model, Shocks) else size)


def shares(model, size):
    """The share of a member's failures that each set of 1, 2, ... members
    with it in has, as the guide states each model."""
    if isinstance(model, BetaFactor):
        beta = Fraction(model.beta)
        return [1 - beta, *[Fraction(0)] * (size - 2), beta]
    if isinstance(model, MGL):
        rho = [Fraction(1), *map(Fraction, model.letters), Fraction(0)]
        return [
            prod(rho[:k]) * (1 - rho[k]) / comb(size - 1, k - 1)
            for k in range(1, size + 1)
        ]
    alphas = [Fraction(alpha) for alpha in model.alphas]
    alphas = [alpha / sum(alphas) for alpha in alphas]
    if model.testing == "non-staggered":
        mean = sum(k * alpha for k, alpha in enumerate(alphas, 1))
        alphas = [k * alpha / mean for k, alpha in enumerate(alphas, 1)]
    return [alpha / comb(size - 1, k) for k, alpha in enumerate(alphas)]


def decimal(x):
    x = Fraction(x)
    return Decimal(x.numerator) / Decimal(x.denominator)


def causes_do(members, model, fails):
    """What the members' own causes and their shared ones do, ``fails``
    being the chance that a member fails: that it does on its own, and the
    chance of each set of members that the shared ones fail together (what
    is left, none of them)."""
    size = len(members)
    some = [
        (frozenset(c), k)
        for k in range(1, size + 1)
        for c in combinations(members, k)
    ]
    if isinstance(model, Shocks):
        rate, p, lethal = map(
            decimal, (model.rate, model.p, model.lethal_rate)
        )
        rates = {
            c: rate * p**k * (1 - p) ** (size - k) + lethal * (k == size)
            for c, k in some
        }
        fires = {c: 1 - (-rate).exp() for c, rate in rates.items()}
        return None, between_them(fires)
    share = [decimal(x) for x in shares(model, size)]
    fails = decimal(fails)
    if model.basis == "rate":
        chance = [1 - (x * (1 - fails).ln()).exp() for x in share]
    else:
        chance = [x * fails for x in share]
    fires = {c: chance[k - 1] for c, k in some if k > 1}
    alone = model.shocks == "exclusive"
    return chance[0], fires if alone else between_them(fires)


def between_them(fires):
    """The chance of each set of members that independent causes fail
    between them."""
    out = {frozenset(): Decimal(1)}
    for struck, chance in fires.items():
        after = Counter()
        for s, before in out.items():
            after[s] += before * (1 - chance)
            after[s | struck] += before * chance
        out = after
    out.pop(frozenset())
    return out


def causes_line(d, groups):
    """What to ask the calculator with common causes: nothing where those
    of a group that cannot happen together have chances that add up to more
    than 1, as there is then no right answer (see ``refuses``)."""
    one = 2**CAUSE_BITS
    number = {part: i for i, part in enumerate(d.parts())}
    works = {v: d.works[v] * one // ONE for v in d.parts()}
    fields = []
    for members, model in groups:
        fails = Fraction(ONE - d.works[members[0]], ONE)
        own, together = causes_do(members, model, fails)
        if own is not None:
            for v in members:
                works[v] = one - int(own * one)
        weights = {s: int(chance * one) for s, chance in together.items()}
        weights[frozenset()] = one - sum(weights.values())
        if weights[frozenset()] < 0:
            return None
        fields.append(
            " , ".join(
                " ".join(map(str, [weight, *(number[v] for v in s)]))
                for s, weight in weights.items()
            )
        )
    chances = " ".join(str(works[v]) for v in d.parts())
    return f"{CAUSE_BITS} | {chances} | {d.graph()} | {' ; '.join(fields)}"


def compare_causes(jobs):
    """Work out some diagrams with common causes both ways."""
    warnings.simplefilter("ignore")
    getcontext().prec = 100
    diagrams = [Diagram(kind, seed) for kind, seed in jobs]
    found = nothing_found(0.0)
    drawn = []
    for d in diagrams:
        groups = common_causes(d) if len(d.pred) <= MOST_VERTICES else []
        line = causes_line(d, groups) if groups else ""
        if line:
            drawn.append((d, groups, line))
        else:
            if groups:
                refuses(d, groups, found)
                why = "as the causes' chances add up to more than 1"
            else:
                why = "with too few parts, or too many vertices"
            found["left out"][why] += 1
    lines, found["seconds"]["Lean"] = ask(line for *_, line in drawn)
    for (d, groups, _), said in zip(drawn, lines):
        whole = 2 ** (CAUSE_BITS * (len(d.parts()) + len(groups)))
        exact = answers(said, whole)
        if len(exact) != 2:
            found["skipped"].append((d.name, f"the calculator: {said[:200]}"))
        elif min(x for x in exact if x) * 2**1000 < whole:
            found["skipped"].append((d.name, "too small for a float"))
        else:
            compare_groups(d, groups, exact, whole, found)
    return found


def refuses(d, groups, found):
    """Whether the package refuses causes that cannot happen together and
    whose chances add up to more than 1."""
    given = [CCFGroup(list(members), model) for members, model in groups]
    for what in ("sf", "ff"):
        try:
            value = getattr(d.build(ccf_groups=given), what)(1.0)
        except ValueError as error:
            if "add up to" in str(error):
                continue
            value = error
        found_wrong(found, d, "any way", f"{what} is {value!r}, not refused")


def compare_groups(d, groups, exact, whole, found):
    given = [CCFGroup(list(members), model) for members, model in groups]

    def work(way):
        # As it chooses, all conditioned on, and all of a module that holds
        # several written out (one alone is always conditioned on).
        for most in (_ccf_modules.COMBINATIONS, 10**9, 1):
            before, _ccf_modules.COMBINATIONS = _ccf_modules.COMBINATIONS, most
            try:
                rbd = d.build(ccf_groups=given)
                values = [float(rbd.sf(1.0)), float(rbd.ff(1.0))]
                if way == "graph":
                    meet_causes(rbd, most, found["met"])
            finally:
                _ccf_modules.COMBINATIONS = before
            names = [f"{x} (up to {most} together)" for x in ("sf", "ff")]
            numbers(d, found, way, names, values, exact, whole)

    # The causes of shocks are always written out, eleven for four members,
    # which can make a small diagram too meshed.
    shocks = any(isinstance(model, Shocks) for _, model in groups)
    refused = "as too meshed with its shocks written out" if shocks else ""
    in_every_way(d, found, few_paths(d, found), work, refused)


def meet_causes(rbd, most, met):
    """Count what the diagram's groups have that the check is there for."""
    plan = rbd._ccf_plan(rbd.ccf_groups)
    owned = plan.base.owned
    if most == 1:
        met["causes written out"] += bool(plan.expanded)
        exclusive = [
            group.model._exclusive(group.members) for group in rbd.ccf_groups
        ]
        met["exclusive causes written out as independent ones"] += any(
            exclusive[g] for g in plan.expanded
        )
    elif most == 10**9:
        met["a group within a group of the diagram"] += any(
            owner != _ccf_modules.SYSTEM for owner in owned
        )
        met["a group that only the core joins"] += _ccf_modules.SYSTEM in owned
        met["several groups with one owner"] += any(
            len(of) > 1 for of in owned.values()
        )
        met["shocks from outside"] += any(
            isinstance(node, tuple) or "shock" in str(node).lower()
            for node in rbd.nodes
        )
    else:
        met["causes written out by its own choice"] += bool(plan.expanded)


def build_calculator():
    if shutil.which("lake") is None:
        sys.exit(
            "NOT CHECKED: there is no Lean here (no 'lake' on the path). "
            "docs/proofs/lean/README.md says how to install it."
        )
    done = subprocess.run(
        ["lake", "build", "calculator"],
        cwd=LEAN,
        capture_output=True,
        text=True,
    )
    if done.returncode or not CALCULATOR.exists():
        sys.exit(f"NOT CHECKED: no calculator.\n{done.stdout}{done.stderr}")


#: What is compared, how, and on one in how many of the diagrams (one with
#: common causes takes the package longer).
CHECKS = {
    "The reliability and the unreliability": (compare, 1),
    "The minimal path sets and cut sets": (compare_sets, 1),
    "Common causes": (compare_causes, 3),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    options = parser.parse_args()
    build_calculator()
    share = 10 if options.quick else 1
    jobs = [
        (kind, seed)
        for kind, count in COUNTS.items()
        for seed in range(count // share)
    ]
    if _compiled.available():
        # Compiled once, here, and kept on disk for the processes below.
        compare([("layers", 0)])
    else:
        print("numba is not installed: nothing is compared compiled.")
    failed = []
    with multiprocessing.Pool(options.jobs) as pool:
        for what, (check, one_in) in CHECKS.items():
            begun = time.perf_counter()
            asked = jobs[::one_in]
            # Dealt out, so that every batch has some of each kind.
            batches = [asked[i::80] for i in range(80)]
            results = pool.map(check, batches, chunksize=1)
            print(f"\n{what}")
            if not report(results, len(asked)):
                failed.append(what)
            print(f"{time.perf_counter() - begun:.0f} s.")
    if failed:
        sys.exit(f"\nFAILED: {'; '.join(failed)}.")
    print("\nEvery answer agrees.")


def report(results, asked):
    """Say what was found: whether everything asked was compared, and
    agrees."""

    def added(key):
        return sum((r[key] for r in results), Counter())

    compared, met, left_out = map(added, ("compared", "met", "left out"))
    wrong = sorted(w for r in results for w in r["wrong"])
    skipped = [s for r in results for s in r["skipped"]]
    diagrams = compared.pop("diagrams", 0)
    print(f"{diagrams:,} of {asked:,} diagrams compared, each by:")
    for way, count in compared.items():
        print(f"  {count:6,}  {way}")
    for why, count in left_out.items():
        print(f"{count:,} left out, {why}.")
    print("with, among them:")
    for what, count in met.items():
        print(f"  {count:6,}  {what}")
    largest = {
        key: max(r["largest"][key] for r in results)
        for key in ("vertices", "parts")
    }
    print(
        f"The largest: {largest['vertices']} vertices, "
        f"{largest['parts']} different parts."
    )
    off, name = max(r["worst"] for r in results)
    if name:
        print(f"The worst difference within 1e-12: {off:.2g} (in {name}).")
    seconds = added("seconds")
    spent = ", ".join(f"{k} {v:.0f} s" for k, v in seconds.items())
    print(f"Over all cores: {spent}.")
    if skipped:
        print(f"\n{len(skipped):,} DIAGRAMS SKIPPED, of which:")
        for name, why in skipped[:10]:
            print(f"  {name}: {why}")
    if wrong:
        show_wrong(wrong)
    whole = diagrams + sum(left_out.values()) == asked
    if not whole:
        print("NOT EVERY DIAGRAM WAS COMPARED.")
    return whole and not wrong and not skipped


def show_wrong(wrong):
    names = {w[1] for w in wrong}
    print(f"\nWRONG in {len(names):,} diagrams, the smallest first:")
    count = Counter(way for _, way in {(w[1], w[2]) for w in wrong})
    print("  " + ", ".join(f"{k}: {v:,}" for k, v in count.items()))
    for _, name, way, what in wrong[:5]:
        print(f"  {name}, by {way}: {what}")
    kind, seed = wrong[0][1].split(" ")
    smallest = Diagram(kind, int(seed))
    if len(smallest.pred) > 40:
        print(f"  (Diagram({kind!r}, {seed}).arguments() gives it.)")
    else:
        edges, lives, k = smallest.arguments()
        print(f"  edges = {edges}\n  fails = {lives}\n  k = {k}")


if __name__ == "__main__":
    main()
