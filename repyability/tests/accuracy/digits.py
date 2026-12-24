"""mpmath, for the right answers that take more digits than a float has.

It comes with the ``dev`` extra. The accuracy check needs it, and refuses
to run without it (``needed``). The tests that borrow other helpers from
these modules do not, so it is only missed where it is used."""

import importlib
from typing import Any

NEEDED = (
    "The accuracy check needs mpmath, for right answers to more digits than "
    "a float has: python -m pip install mpmath (it is in the dev extra)."
)


class _Missing:
    """In mpmath's place where it is not installed."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):  # what doctest asks of any object
            raise AttributeError(name)
        raise ModuleNotFoundError(NEEDED, name="mpmath")


mpmath: Any
try:
    mpmath = importlib.import_module("mpmath")
except ModuleNotFoundError:
    mpmath = _Missing()


def needed() -> None:
    """Raises, saying so, where mpmath is not installed."""
    if isinstance(mpmath, _Missing):
        raise ModuleNotFoundError(NEEDED, name="mpmath")
