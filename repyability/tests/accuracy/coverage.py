"""Which of the package's results the accuracy check covers: every public
result there is (``results``), and those with no problem yet
(``NOT_YET``)."""

from typing import FrozenSet, Set

from repyability.tests import capabilities

#: What a capability gives that is not a number with a right answer: how
#: each result is worked out, and lists of a diagram's own parts.
NOT_NUMBERS: FrozenSet[str] = frozenset()

#: The results of the classes and functions that are not in the README's
#: table of capabilities.
OTHERS: FrozenSet[str] = frozenset()

#: The results with no problem yet. The list only gets shorter: a new
#: result comes with its problem.
NOT_YET: FrozenSet[str] = frozenset()


def results() -> Set[str]:
    """Every public result, as ``"Class.method"`` or a function's name."""
    found = set(OTHERS)
    for _, rows in capabilities.CAPABILITIES:
        for _, methods in rows:
            for method in methods:
                if "." in method:
                    found.add(method)
                    continue
                found.update(
                    f"{name}.{method}"
                    for name, cls in capabilities.MODELS.items()
                    if hasattr(cls, method)
                )
    return found - NOT_NUMBERS
