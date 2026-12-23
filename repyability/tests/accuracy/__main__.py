"""``python -m repyability.tests.accuracy``: the package's results against
the accuracy standard (see ``docs/accuracy.md``).

It runs every fixed problem, and the drawn ones for ``--drawn`` seeds from
``--seed`` on, and prints how far off each result was at its worst. It
ends with an error if any result misses the standard, each miss with the
problem and seed that show it.
"""

import argparse
import pathlib
import sys
import time
from collections import Counter

from repyability._version import __version__
from repyability.tests.accuracy import load, standard

#: The page of the documentation that shows the latest check, and what the
#: table stands between there.
PAGE = pathlib.Path(__file__).parents[3] / "docs" / "accuracy.md"
START, END = "<!-- accuracy:start -->", "<!-- accuracy:end -->"


def checked(problems, seeds):
    """Each problem's checks: ``(problem, seed, check)``."""
    for each in problems:
        for seed in seeds if each.is_drawn else (None,):
            for answer in each.answers(seed or 0):
                yield each, seed, answer.check()


def table(found) -> str:
    """The worst of each result, as the documentation shows it."""
    worst: dict = {}
    for _, _, check in found:
        key = check.answer.method, check.simulated
        row = worst.setdefault(key, {"checks": 0, "refused": 0, "off": 0.0})
        row["checks"] += 1
        row["refused"] += bool(check.refused)
        row["off"] = max(row["off"], check.off)
    lines = [
        "| Result | Checks | Refused | Worst error |",
        "| --- | ---: | ---: | ---: |",
    ]
    for (method, simulated), row in sorted(worst.items()):
        off = (
            f"{row['off']:.1f} standard errors"
            if simulated
            else _percent(row["off"])
        )
        lines.append(
            f"| `{method}`{' (simulated)' if simulated else ''} "
            f"| {row['checks']:,} | {row['refused'] or ''} | {off} |"
        )
    return "\n".join(lines)


def _percent(share: float) -> str:
    """A share as a percentage to one figure, or as next to nothing."""
    if share < 1e-9:
        return "none"
    figures = f"{100 * share:.0e}"
    return f"{float(figures):.10f}".rstrip("0").rstrip(".") + "%"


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


def write(found, about: str) -> None:
    """Puts the table into the documentation's page."""
    page = PAGE.read_text(encoding="utf-8")
    before, rest = page.split(START)
    after = rest.split(END)[1]
    PAGE.write_text(
        f"{before}{START}\n{about}\n\n{table(found)}\n{END}{after}",
        encoding="utf-8",
    )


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
    parser.add_argument(
        "--write",
        action="store_true",
        help="put the table into docs/accuracy.md, if nothing misses",
    )
    asked = parser.parse_args(arguments)
    problems = [p for n, p in sorted(load().items()) if asked.only in n]
    began = time.perf_counter()
    seeds = range(asked.seed, asked.seed + asked.drawn)
    found = list(checked(problems, seeds))
    about = (
        f"RePyability {__version__} against version {standard.VERSION} of the "
        f"standard: {len(found):,} results of {len(problems)} problems, the "
        f"drawn ones for {asked.drawn} seeds each."
    )
    print(f"{about} {time.perf_counter() - began:.0f} s.\n\n{table(found)}")
    missed = [each for each in found if each[2].missed]
    for each, seed, check in missed:
        at = "" if seed is None else f" (seed {seed})"
        print(f"\nMISSED in {each.name}{at}: {check}")
    print(said(found))
    if missed:
        print(f"\n{len(missed)} missed the standard.")
        return 1
    print("\nEvery result is within the standard.")
    if asked.write:
        write(found, about)
    return 0


if __name__ == "__main__":
    sys.exit(main())
