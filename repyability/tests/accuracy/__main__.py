"""``python -m repyability.tests.accuracy``: the package's results against
the accuracy standard.

It runs every fixed problem, and the drawn ones for ``--drawn`` seeds from
``--seed`` on, and prints how far off each result was at its worst. It
ends with an error if any result misses the standard, each miss with the
problem and seed that show it.
"""

import argparse
import sys
import time
import warnings
from collections import defaultdict

from repyability._version import __version__
from repyability.tests.accuracy import load, standard


def checked(problems, seeds):
    """Each problem's answers: ``(problem, seed, answer)``."""
    for each in problems:
        for seed in seeds if each.is_drawn else (None,):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                answers = each.answers(seed or 0)
            for answer in answers:
                yield each, seed, answer


def table(found) -> str:
    """The worst of each result, as the guide shows it."""
    worst = defaultdict(lambda: [0, 0.0, 0.0])
    for _, _, answer in found:
        row = worst[answer.result.split(" ")[0], answer.simulated]
        row[0] += 1
        row[1] = max(row[1], answer.off)
        row[2] = answer.allowed
    lines = [
        "| Result | Checks | Worst error | Allowed |",
        "| --- | ---: | ---: | ---: |",
    ]
    for (result, simulated), (count, off, allowed) in sorted(worst.items()):
        said = (
            (f"{off:.1f} standard errors", f"{allowed:g}")
            if simulated
            else (f"{100 * off:.1g}%", f"{100 * allowed:g}%")
        )
        lines.append(f"| `{result}` | {count} | {said[0]} | {said[1]} |")
    return "\n".join(lines)


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m repyability.tests.accuracy", description=__doc__
    )
    parser.add_argument(
        "--drawn",
        type=int,
        default=3,
        metavar="N",
        help="how many seeds to run each drawn problem for",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="the first of those seeds"
    )
    parser.add_argument(
        "--only",
        default="",
        metavar="TEXT",
        help="only problems with TEXT in their names",
    )
    asked = parser.parse_args(arguments)
    problems = [p for n, p in sorted(load().items()) if asked.only in n]
    began = time.perf_counter()
    seeds = range(asked.seed, asked.seed + asked.drawn)
    found = list(checked(problems, seeds))
    print(
        f"RePyability {__version__}, accuracy standard {standard.VERSION}: "
        f"{len(found)} checks on {len(problems)} problems, "
        f"{time.perf_counter() - began:.0f} s\n"
    )
    print(table(found))
    missed = [each for each in found if not each[2].right_enough]
    for each, seed, answer in missed:
        at = "" if seed is None else f" (seed {seed})"
        print(
            f"\nMISSED {answer.result} in {each.name}{at}: "
            f"{answer.off:.3g} off, {answer.allowed:g} allowed\n"
            f"  given {answer.given}\n  right {answer.right}"
        )
    print(
        f"\n{len(missed)} missed the standard."
        if missed
        else "\nEvery result is within the standard."
    )
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
