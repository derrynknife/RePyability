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
from collections import Counter

from repyability._version import __version__
from repyability.tests.accuracy import load, standard


def checked(problems, seeds):
    """Each problem's checks: ``(problem, seed, check)``."""
    for each in problems:
        for seed in seeds if each.is_drawn else (None,):
            for answer in each.answers(seed or 0):
                yield each, seed, answer.check()


def table(found) -> str:
    """The worst of each result, as the guide shows it."""
    worst: dict = {}
    for _, _, check in found:
        key = check.answer.result.split(" ")[0], check.simulated
        row = worst.setdefault(key, {"checks": 0, "refused": 0, "off": 0.0})
        row["checks"] += 1
        row["refused"] += bool(check.refused)
        row["off"] = max(row["off"], check.off)
        row["allowed"] = check.allowed
    lines = [
        "| Result | Checks | Refused | Worst error | Allowed |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for (result, simulated), row in sorted(worst.items()):
        if simulated:
            off, allowed = f"{row['off']:.1f} standard errors", row["allowed"]
        else:
            off = f"{100 * row['off']:.1g}%"
            allowed = f"{100 * row['allowed']:g}%"
        lines.append(
            f"| `{result}` | {row['checks']} | {row['refused']} "
            f"| {off} | {allowed} |"
        )
    return "\n".join(lines)


def said(found) -> str:
    """What was refused and warned of, and how often."""
    lines = []
    for word, texts in (
        ("REFUSED", [c.refused for *_, c in found if c.refused]),
        ("WARNED", [text for *_, c in found for text in c.warned]),
    ):
        for text, times in Counter(texts).most_common():
            lines.append(f"\n{word} {times} times: {text}")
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
    missed = [each for each in found if each[2].missed]
    for each, seed, check in missed:
        at = "" if seed is None else f" (seed {seed})"
        print(
            f"\nMISSED {check.answer.result} in {each.name}{at}: "
            f"{check.off:.3g} off, {check.allowed:g} allowed\n"
            f"  given {check.given}\n  right {check.answer.right}"
        )
    print(said(found))
    print(
        f"\n{len(missed)} missed the standard."
        if missed
        else "\nEvery result is within the standard."
    )
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
