"""``python -m repyability.tests.accuracy``: the package's results against
the accuracy standard (see ``docs/accuracy.md``).

It runs every fixed problem, and the drawn ones for ``--drawn`` seeds from
``--seed`` on, and prints how far off each result was at its worst. It
ends with an error if any result misses the standard: each miss is printed
as it is found, with the problem and seed that show it.
"""

import argparse
import contextlib
import os
import pathlib
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Set, Tuple

from repyability._version import __version__
from repyability.tests.accuracy import coverage, load, standard

#: The page of the documentation that shows the latest check, and what the
#: table stands between there.
PAGE = pathlib.Path(__file__).parents[3] / "docs" / "accuracy.md"
START, END = "<!-- accuracy:start -->", "<!-- accuracy:end -->"


def one(name, seed):
    """One problem's checks, for one seed: ``(name, seed, check)``, with
    nothing in them that cannot be sent from one process to another. And
    what stopped it, if anything did: ``(name, seed, error)``."""
    found: list = []
    try:
        for answer in load()[name].answers(seed or 0):
            check = answer.check()
            assert check.off >= 0.0  # (it can be told how far off it is)
            error = 0.0 if check.simulated else None
            answer = replace(answer, given=None, standard_error=error)
            found.append((name, seed, replace(check, answer=answer)))
    except Exception as stop:  # whatever it is, the others are still asked
        return found, [(name, seed, f"{type(stop).__name__}: {stop}")]
    return found, []


def _leave_some() -> None:
    """Holds this process to half of the machine's memory (where the system
    can): a problem that would take all of it then stops, and not the whole
    check with it."""
    with contextlib.suppress(ImportError, OSError, ValueError):
        import resource

        half = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2
        resource.setrlimit(resource.RLIMIT_AS, (half, half))


def checked(problems, seeds, jobs=1):
    """The checks of all the ``problems``, the drawn ones for each of the
    ``seeds``, in ``jobs`` processes; and those that were stopped. Each miss
    is printed as it comes."""
    names, asked = zip(
        *(
            (each.name, seed)
            for each in problems
            for seed in (seeds if each.is_drawn else (None,))
        )
    )
    found: list = []
    stopped: list = []
    with contextlib.ExitStack() as opened:
        parts = map(one, names, asked)
        if jobs > 1:
            pool = ProcessPoolExecutor(jobs, initializer=_leave_some)
            parts = opened.enter_context(pool).map(one, names, asked)
        for checks, stops in parts:
            found += checks
            stopped += stops
            missed = [each for each in checks if each[2].missed]
            for word, those in (("MISSED", missed), ("STOPPED", stops)):
                for name, seed, what in those:
                    at = "" if seed is None else f" (seed {seed})"
                    print(f"{word} in {name}{at}: {what}\n", flush=True)
    return found, stopped


def table(found) -> str:
    """The worst of each result, as the documentation shows it: of those
    given with nothing said, which the standard is for."""
    checks: dict = {}
    for _, _, check in found:
        key = check.answer.method, check.simulated
        checks.setdefault(key, []).append(check)
    lines = [
        "| Result | Checks | Refused | Warned | Worst error |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for (method, simulated), those in sorted(checks.items()):
        refused = [c for c in those if c.refused]
        warned = [c for c in those if c.warned and not c.refused]
        given = [c.off for c in those if not (c.refused or c.warned)]
        off = ""
        if given and simulated:
            off = f"{max(given):.1f} standard errors"
        elif given:
            off = _percent(max(given))
        lines.append(
            f"| `{method}`{' (simulated)' if simulated else ''} "
            f"| {len(those):,} | {len(refused) or ''} | {len(warned) or ''} "
            f"| {off} |"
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


def unchecked() -> str:
    """What the page says of the results that no problem covers yet."""
    if not coverage.NOT_YET:
        return "Every result has a problem in the check."
    names = ", ".join(f"`{name}`" for name in sorted(coverage.NOT_YET))
    return (
        f"The standard is for every result, but {len(coverage.NOT_YET)} of "
        f"the {len(coverage.results())} have no problem in the check yet: "
        f"{names}."
    )


def write(found, about: str) -> None:
    """Puts the table into the documentation's page, and what it leaves
    out."""
    page = PAGE.read_text(encoding="utf-8")
    before, rest = page.split(START)
    after = rest.split(END)[1]
    PAGE.write_text(
        f"{before}{START}\n{about}\n\n{table(found)}\n\n{unchecked()}\n"
        f"{END}{after}",
        encoding="utf-8",
    )


def shown() -> Tuple[Set[str], str]:
    """The results in the page's table, and all that stands there."""
    text = PAGE.read_text(encoding="utf-8").split(START)[1].split(END)[0]
    return set(re.findall(r"^\| `([^`]+)`", text, re.MULTILINE)), text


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
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="how many processes to share the work among",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="put the table into docs/accuracy.md, if nothing misses",
    )
    asked = parser.parse_args(arguments)
    problems = [p for n, p in sorted(load().items()) if asked.only in n]
    if not problems:
        parser.error(f"No problem has {asked.only!r} in its name.")
    began = time.perf_counter()
    seeds = range(asked.seed, asked.seed + asked.drawn)
    found, stopped = checked(problems, seeds, asked.jobs)
    about = (
        f"RePyability {__version__} against version {standard.VERSION} of the "
        f"standard: {len(found):,} results of {len(problems)} problems, the "
        f"drawn ones for {asked.drawn} seeds each."
    )
    print(f"{about} {time.perf_counter() - began:.0f} s.\n\n{table(found)}")
    missed = [each for each in found if each[2].missed]
    print(said(found))
    if missed or stopped:
        print(f"\n{len(missed)} missed the standard.")
        if stopped:
            print(
                f"{len(stopped)} stopped before they were done: a problem "
                "asks for a result through a function (see Answer), so "
                "that a refusal is noted."
            )
        return 1
    print("\nEvery result is within the standard.")
    if asked.write:
        write(found, about)
    return 0


if __name__ == "__main__":
    sys.exit(main())
