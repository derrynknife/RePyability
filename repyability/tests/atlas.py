"""MODEL_ATLAS.md's counts of how each model type's analyses are worked
out, made from the code (see ``test_model_atlas.py``).

For each model type, every analysis ``analysis_routes()`` reports, on
every diagram of the test catalogue of that type (``catalogue.py``, and
the networks and missions ``test_analysis_routes`` checks), is a cell: it
is exact, numerical, simulated, or refused. A refusal is either a gap,
what the analysis cannot work out (``NotImplementedError``), or nothing
to work on (``routes.Refused``: nothing priced, no capacities, ...), told
apart by calling the method, as ``capabilities._gap_kind`` does. The
gaps' reasons are grouped by their first clause, with names, numbers and
method names taken out.

Run ``python -m repyability.tests.atlas`` to write them into
MODEL_ATLAS.md, between its ``atlas`` markers.
"""

import collections
import pathlib
import re
import warnings
from typing import Callable, Dict, List, Tuple

from repyability.rbd import routes

START = "<!-- atlas:start -->"
END = "<!-- atlas:end -->"

ROUTES = (routes.EXACT, routes.NUMERICAL, routes.SIMULATED)
GAP, NOTHING = "gap", "nothing"


def families() -> Dict[str, Tuple[Callable[[], dict], dict]]:
    """Each model type with ``analysis_routes()``: its catalogue's
    diagrams, and the call of each analysis the routes' tests make."""
    from repyability.tests import catalogue
    from repyability.tests import test_analysis_routes as checks
    from repyability.tests.test_event_tree import EVENT_TREE_CALLS
    from repyability.tests.test_markov_model import MARKOV_CALLS
    from repyability.tests.test_safety_function import SAFETY_CALLS

    def missions():
        return {
            "bridge then vote": checks.mission(),
            **catalogue.mission_kinds(),
        }

    return {
        "NonRepairableRBD": (
            catalogue.nonrepairable_kinds,
            checks.NONREPAIRABLE_CALLS,
        ),
        "RepairableRBD": (catalogue.repairable_kinds, checks.REPAIRABLE_CALLS),
        "FaultTree": (catalogue.fault_tree_kinds, checks.FAULT_TREE_CALLS),
        "Network": (checks.networks, checks.NETWORK_CALLS),
        "PhasedMission": (missions, checks.PHASED_CALLS),
        "SafetyFunction": (catalogue.safety_function_kinds, SAFETY_CALLS),
        "EventTree": (catalogue.event_tree_kinds, EVENT_TREE_CALLS),
        "MarkovModel": (catalogue.markov_model_kinds, MARKOV_CALLS),
    }


def _refusal_kind(call, diagram) -> str:
    """A gap (``NotImplementedError``) or nothing to work on
    (``routes.Refused``)."""
    try:
        call(diagram)
    except routes.Refused:
        return NOTHING
    except NotImplementedError:
        return GAP
    return GAP


def reason(text: str, methods) -> str:
    """A refusal's reason with what differs between diagrams taken out:
    its first clause, without quoted names, numbers, asides or method
    names."""
    text = " ".join(text.split())
    cut = text.find(". ")
    text = text if cut < 0 else text[: cut + 1]
    text = re.sub(r"(\w)'s\b", "\\1\x00s", text)
    text = re.sub(r"(\ws)' ", "\\1\x00 ", text)
    text = re.sub(r"\[[^\]]*\]", "…", text)
    text = re.sub(r"'[^']*'", "…", text)
    text = text.replace("\x00", "'")
    text = re.sub(r"\s*\([^()]*\)", "", text)
    text = re.sub(r"\b\d[\d.,e+-]*\b", "n", text)
    text = re.split(r"[:;]", text)[0]
    # A method's name, where it is one: called, first, or with an
    # underscore (not "availability" or "cost" as words).
    names = sorted(map(re.escape, methods), key=len, reverse=True)
    called = "|".join(names)
    snake = "|".join(name for name in names if "_" in name)
    text = re.sub(rf"\b(?:{called})\(\)|^(?:{called})\b", "…", text)
    if snake:
        text = re.sub(rf"\b(?:{snake})\b", "…", text)
    return " ".join(text.split()).rstrip(".,")


def tally() -> Dict[str, dict]:
    """Each model type's cells: the diagrams, the analyses, the count of
    each route, and the gaps' reasons with their counts."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (kinds, calls) in families().items():
            diagrams = kinds()
            counts: collections.Counter = collections.Counter()
            reasons: collections.Counter = collections.Counter()
            analyses = set()
            for diagram in diagrams.values():
                report = diagram.analysis_routes()
                analyses |= set(report)
                for method, route in report.items():
                    if route.route != routes.REFUSED:
                        counts[route.route] += 1
                        continue
                    kind = _refusal_kind(calls[method], diagram)
                    counts[kind] += 1
                    if kind == GAP:
                        reasons[reason(route.reason, report)] += 1
            out[name] = {
                "diagrams": len(diagrams),
                "analyses": len(analyses),
                "counts": counts,
                "reasons": reasons,
            }
    return out


def section(counts: Dict[str, dict]) -> str:
    """MODEL_ATLAS.md's generated part, between its markers."""
    lines: List[str] = [
        START,
        "",
        "| Model type | Diagrams | Analyses | Cells | Exact | Numerical "
        "| Simulated | Refused: not worked out | Refused: nothing to work "
        "on |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    total: collections.Counter = collections.Counter()
    for name, row in counts.items():
        c = row["counts"]
        cells = sum(c.values())
        values = [c[k] for k in (*ROUTES, GAP, NOTHING)]
        total.update(
            dict(
                zip(
                    ("diagrams", "analyses", "cells"),
                    (row["diagrams"], row["analyses"], cells),
                )
            )
        )
        total.update(dict(zip((*ROUTES, GAP, NOTHING), values)))
        lines.append(
            f"| `{name}` | {row['diagrams']} | {row['analyses']} | {cells} | "
            + " | ".join(map(str, values))
            + " |"
        )
    lines.append(
        "| **All** | "
        + " | ".join(
            str(total[k])
            for k in ("diagrams", "analyses", "cells", *ROUTES, GAP, NOTHING)
        )
        + " |"
    )
    lines += [
        "",
        "Why the cells refused as not worked out are refused, by the "
        "first clause of the method's own message (`…` stands for a "
        "name, a list or a method), with the number of cells:",
        "",
    ]
    for name, row in counts.items():
        if not row["reasons"]:
            continue
        lines += [
            f"<details><summary><code>{name}</code>: "
            f"{sum(row['reasons'].values())} cells</summary>",
            "",
            "| Cells | Reason |",
            "|---|---|",
        ]
        for text, n in sorted(
            row["reasons"].items(), key=lambda item: (-item[1], item[0])
        ):
            lines.append(f"| {n} | {text.replace('|', '/')} |")
        lines += ["", "</details>", ""]
    lines.append(END)
    return "\n".join(lines)


def write(path: pathlib.Path) -> None:
    """Put ``section(tally())`` into MODEL_ATLAS.md at ``path``, between
    its markers."""
    text = path.read_text()
    start, end = text.index(START), text.index(END) + len(END)
    path.write_text(text[:start] + section(tally()) + text[end:])


if __name__ == "__main__":
    write(pathlib.Path(__file__).resolve().parents[2] / "MODEL_ATLAS.md")
