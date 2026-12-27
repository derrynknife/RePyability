"""Run RePyability's reliabilities beside a calculator proven in Lean.

    python scripts/check_against_lean.py            # all of it, minutes
    python scripts/check_against_lean.py --quick    # a tenth of it

For a person to run before a release. It draws random diagrams from fixed
seeds, works out each one's reliability and unreliability with
``NonRepairableRBD`` and with the calculator of ``docs/proofs/lean``, which
is proven to add up every combination of working and failed parts, and
compares the two to a relative 1e-12. The calculator is exact, and both are
given the very same numbers: every chance is a multiple of 2**-52, which a
float holds exactly together with its complement.

Each diagram is worked out in every way that RePyability has: its core's
steps made from the graph (``"bdd"``) and, where there are not too many of
them, from the path sets (``"paths"``); and, with numba installed, with the
search and the replay compiled as well as in Python. Then once more with
some of its parts always working and folded out (``modular.fold``, as a
``RepairableRBD`` does with its junctions). It also makes sure of the one
thing that the proof takes as given of the order in which the rules are
used: that no bypass is left, nor any rule at all once one vertex is.

It needs Lean (``lake`` on the path; see docs/proofs/lean/README.md). It
ends with an error if there is no Lean, if any two answers differ, or if a
diagram could not be compared (but for ``REFUSED``).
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
from fractions import Fraction
from pathlib import Path

import numpy as np
from surpyval import FixedEventProbability

from repyability import NonRepairableRBD
from repyability.rbd import _compiled, bdd, modular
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
COUNTS = {"small": 4000, "near": 1200, "layers": 400, "nested": 1600}

#: The large diagrams that RePyability refuses as too meshed to work out
#: exactly (``bdd.STEP_LIMIT``), so that there is no answer to compare. The
#: check says how many, and fails if it refuses any other.
REFUSED = {
    f"nested {seed}"
    for seed in (
        *(119, 164, 203, 264, 546, 648, 676, 797, 816),
        *(825, 853, 1043, 1376, 1383, 1477, 1558, 1567, 1576),
    )
}


class Diagram:
    """A random diagram: vertices ``0, 1, ...``, each after all of its
    predecessors, between ``"s"`` and ``"t"``."""

    def __init__(self, kind, seed):
        self.name = f"{kind} {seed}"
        self.rng = np.random.default_rng([list(COUNTS).index(kind), seed])
        self.pred = []
        self.k = {}
        getattr(self, kind)()
        self.join()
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

    def nested(self):
        """Series, parallel and voting groups, bridges and small meshes,
        nested."""
        self.limit = int(self.rng.integers(10, 301))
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

    def join(self):
        """What feeds nothing feeds the output, with a few others and, now
        and then, the input."""
        fed = {u for pred in self.pred for u in pred}
        n = len(self.pred)
        self.out = [v for v in range(n) if v not in fed]
        if self.rng.random() < 0.5:
            late = [v for v in range(max(0, n - 6), n) if v in fed]
            self.out += self.some(late, 2) if late else []
        k = len(self.out) > 1 and self.rng.random() < 0.3
        self.k["t"] = int(self.rng.integers(2, len(self.out) + 1)) if k else 1
        if self.rng.random() < 0.05:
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
                self.works[int(v)] = self.rng.choice([tiny, ONE - tiny])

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

    def line(self, perfect=()):
        """The diagram as the calculator reads it, the ``perfect`` parts
        always working."""
        parts = self.parts()
        number = {part: i for i, part in enumerate(parts)}

        def feeds(pred):
            return " ".join("i" if u == "s" else str(u) for u in pred)

        fields = [f"{self.k['t']} {feeds(self.out)}"] + [
            f"{v} {number[self.part[v]]} {self.k[v]} {feeds(self.pred[v])}"
            for v in self.order()
        ]
        weights = " ".join(
            str(ONE if part in perfect else self.works[part]) for part in parts
        )
        return f"{BITS} | {weights} | {' ; '.join(fields)}"

    def arguments(self):
        """The diagram as ``NonRepairableRBD`` takes it, but for the parts'
        chances of failing in place of their models."""
        edges = [(u, v) for v, pred in enumerate(self.pred) for u in pred]
        edges += [(u, "t") for u in self.out]
        lives = {
            v: 1.0 - int(self.works[v]) / ONE if part == v else part
            for v, part in enumerate(self.part)
        }
        return edges, lives, {v: k for v, k in self.k.items() if k > 1}

    def build(self):
        edges, lives, k = self.arguments()
        models = {
            v: life if isinstance(life, int) else fails_with(life)
            for v, life in lives.items()
        }
        return NonRepairableRBD(
            edges, models, k=k, input_node="s", output_node="t"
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


def rules_left(reduction):
    """The rules that still apply somewhere, and whether that matters: a
    bypass anywhere, or any rule with one vertex left, could change an
    answer. Any other only leaves the core larger than it need be."""
    alive = sorted(reduction.alive)
    for rule in ("_bypass", "_series", "_parallel", "_koon"):
        for v in [modular._SINK, *alive]:
            if getattr(reduction, rule)(v):
                return rule, rule == "_bypass" or len(alive) == 1
    return None, False


def compare(jobs):
    """Work out some diagrams both ways: what was found."""
    warnings.simplefilter("ignore")
    numba = _compiled.available()
    diagrams = [Diagram(kind, seed) for kind, seed in jobs]
    start = time.perf_counter()
    lean = subprocess.run(
        [str(CALCULATOR)],
        input="".join(f"{d.line()}\n{d.line(d.perfect)}\n" for d in diagrams),
        capture_output=True,
        text=True,
    )
    seconds = {"Lean": time.perf_counter() - start}
    lines = lean.stdout.splitlines()
    found = {
        "compared": Counter(),
        "met": Counter(),
        "seconds": seconds,
        "worst": (0.0, ""),
        "largest": Counter(),
        "wrong": [],
        "skipped": [],
        "refused": [],
    }
    for i, d in enumerate(diagrams):
        said = " ".join(lines[2 * i : 2 * i + 2])
        try:
            exact = [int(x, 16) for x in said.split(" ")]
            whole = ONE ** len(d.parts())
            if len(exact) != 4 or sum(exact) != 2 * whole:
                raise ValueError
        except ValueError:
            found["skipped"].append(
                (d.name, f"the calculator: {(said or lean.stderr)[:200]}")
            )
            continue
        if min(x for x in exact if x) * 2**1000 < whole:
            found["skipped"].append((d.name, "too small for a float"))
            continue
        compare_one(d, exact, whole, numba, found)
    return found


def few_paths(d, found):
    """Whether the core that the rules leave has few enough ways through to
    list them; and look whether they left a rule to use."""
    try:
        reduction = reduced(d)
        few = modular._path_count(reduction) <= MOST_PATHS
        rule, matters = rules_left(reduction)
        found["met"]["a rule left that changes no answer"] += bool(rule)
    except Exception as error:
        rule, matters, few = f"{type(error).__name__}: {error}", True, False
    if matters:
        found["wrong"].append(
            (len(d.pred), d.name, "the rules", f"left: {rule}")
        )
    return few and not matters


def compare_one(d, exact, whole, numba, found):
    listed = few_paths(d, found)
    for way, method, compiled in ways(numba):
        if method == "paths" and not listed:
            continue
        modular.CORE_METHOD = method
        bdd.COMPILED = compiled
        modular.COMPILED_STEPS = 1 if compiled else 10**12
        start = time.perf_counter()
        try:
            rbd = d.build()
            values = [float(rbd.sf(1.0)), float(rbd.ff(1.0))]
            values += without(d, rbd)
            if way == "graph":
                meet(d, rbd, found["met"])
        except Exception as error:  # Any error at all is a difference.
            if "too meshed" in str(error):
                known = d.name in REFUSED
                found["refused" if known else "skipped"].append(
                    (d.name, f"{type(error).__name__}: {error}")
                )
                return
            found["wrong"].append(
                (len(d.pred), d.name, way, f"{type(error).__name__}: {error}")
            )
            return
        finally:
            spent = time.perf_counter() - start
            found["seconds"][way] = found["seconds"].get(way, 0.0) + spent
        found["compared"][way] += 1
        names = ("sf", "ff", "folded, working", "folded, failing")
        for what, value, right in zip(names, values, exact):
            off = off_by(value, right, whole)
            if off > TOLERANCE:
                found["wrong"].append(
                    (
                        len(d.pred),
                        d.name,
                        way,
                        f"{what} is {value!r}, and the right answer "
                        f"{float(Fraction(right, whole))!r}",
                    )
                )
            else:
                found["worst"] = max(found["worst"], (float(off), d.name))
    found["compared"]["diagrams"] += 1
    found["largest"]["vertices"] = max(
        found["largest"]["vertices"], len(d.pred)
    )
    found["largest"]["parts"] = max(found["largest"]["parts"], len(d.parts()))


def without(d, rbd):
    """The chances of working and failing with the ``perfect`` parts folded
    out of the structure."""
    p = {v: int(d.works[v]) / ONE for v in d.parts() if v not in d.perfect}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    options = parser.parse_args()
    build_calculator()
    begun = time.perf_counter()
    share = 10 if options.quick else 1
    jobs = [
        (kind, seed)
        for kind, count in COUNTS.items()
        for seed in range(count // share)
    ]
    # Dealt out, so that every batch has some of each kind.
    batches = [jobs[i::80] for i in range(80)]
    if _compiled.available():
        # Compiled once, here, and kept on disk for the processes below.
        compare([("layers", 0)])
    with multiprocessing.Pool(options.jobs) as pool:
        results = pool.map(compare, batches, chunksize=1)

    def added(key):
        return sum((r[key] for r in results), Counter())

    compared, met = added("compared"), added("met")
    seconds = Counter()
    for r in results:
        seconds.update(r["seconds"])
    wrong = sorted(w for r in results for w in r["wrong"])
    skipped = [s for r in results for s in r["skipped"]]
    refused = [s for r in results for s in r["refused"]]
    diagrams = compared.pop("diagrams", 0)
    print(f"{diagrams:,} of {len(jobs):,} diagrams compared, each by:")
    for way, count in compared.items():
        print(f"  {count:6,}  {way}")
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
    print(f"The worst difference within 1e-12: {off:.2g} (in {name}).")
    spent = ", ".join(f"{k} {v:.0f} s" for k, v in seconds.items())
    print(f"{time.perf_counter() - begun:.0f} s ({spent}, over all cores).")
    if not _compiled.available():
        print("numba is not installed: nothing was compared compiled.")
    if skipped:
        print(f"\n{len(skipped):,} DIAGRAMS SKIPPED, of which:")
        for name, why in skipped[:10]:
            print(f"  {name}: {why}")
    if wrong:
        names = {w[1] for w in wrong}
        numbers = {w[1] for w in wrong if "the right answer" in w[3]}
        print(
            f"\nWRONG in {len(names):,} diagrams ({len(numbers):,} with a "
            "wrong number, the rest with an error), the smallest first:"
        )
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
    known = (
        f"{diagrams:,} of {len(jobs):,} diagrams compared; {len(refused):,} "
        "refused by RePyability as too meshed, as it is known to (REFUSED)"
    )
    if wrong or skipped or diagrams + len(refused) != len(jobs):
        sys.exit(f"FAILED. {known}, and {len(skipped):,} more skipped.")
    print(f"Every answer agrees. {known}.")


if __name__ == "__main__":
    main()
