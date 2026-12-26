"""How sure a best interval is: the spread of the answer over the models
the data allow (UC-97).

A best replacement age, overhaul interval or test interval rests on a life,
or a failure process, fitted to data. The models the data allow are drawn
as the diagrams' ``*_uncertainty`` methods draw them
(``repyability.rbd.uncertainty``), a fit's parameters together, and each is
asked the question the answer was found for, by the same search. The
spread of what they answer is how sure the answer is."""

import dataclasses
import re
import warnings
from typing import Any, Callable, Dict, List, Sequence, Tuple, Type

import numpy as np

from repyability.rbd.results import UncertaintyResult
from repyability.rbd.uncertainty import (
    check_draws,
    draw_models,
    draw_with,
    input_band,
)
from repyability.utils.wrappers import outside_level


def with_uncertainty(
    answer: Any,
    names: Sequence[str],
    solve: Callable[[Any], Any],
    model: Any,
    spec: Any,
    *,
    label: str,
    n_draws: int,
    seed: Any,
    needs: Sequence[str] = ("sf",),
    unanswered: Tuple[Type[Exception], ...] = (),
) -> Any:
    """``answer``, a result found for ``model``, with its ``uncertainty``:
    the spread of its fields ``names`` over ``n_draws`` plausible models,
    drawn as ``spec`` says, each asked the same question by ``solve``.

    ``unanswered`` are the refusals that say that a model has no answer to
    the question: such a draw is kept, its values ``nan``, and a warning
    says how many there are. What the draws warn is said once for each
    kind of warning, with the number of draws that gave it. ``needs`` are
    the methods of which each of a list of models needs one."""
    n = check_draws(n_draws)
    models = draw_with(
        lambda k, source: draw_models(model, spec, k, source, label, needs),
        n,
        seed,
    )
    rows: List[List[float]] = []
    refused: List[str] = []
    said: Dict[Tuple[Type[Warning], str], List[str]] = {}
    # A list of models, and a fit's refits, are drawn with replacement:
    # each is asked once.
    asked: Dict[int, tuple] = {}
    for drawn in models:
        if id(drawn) not in asked:
            asked[id(drawn)] = _asked(solve, drawn, names, unanswered)
        row, refusal, warned = asked[id(drawn)]
        rows.append(row)
        if refusal is not None:
            refused.append(refusal)
        for kind, message in warned.items():
            said.setdefault(kind, []).append(message)
    for (category, _), messages in said.items():
        warnings.warn(
            f"{len(messages)} of the {n} draws warn, the first: "
            f"{messages[0]}",
            category,
            stacklevel=outside_level(),
        )
    if refused:
        warnings.warn(
            f"{len(refused)} of the {n} draws have no {names[0]} (nan in "
            "the samples, which undefined counts): the spread is of the "
            f"others. The first: {refused[0]}",
            stacklevel=outside_level(),
        )
    return dataclasses.replace(
        answer,
        uncertainty={
            name: UncertaintyResult(
                samples=samples,
                nominal=float(getattr(answer, name)),
                n_draws=n,
                band=input_band(model, spec),
            )
            for name, samples in zip(names, np.array(rows).T)
        },
    )


def _asked(solve, drawn, names, unanswered) -> tuple:
    """What ``solve`` says of the model ``drawn``: its values of
    ``names``, the refusal if there are none, and its warnings, each kind
    (a category, and a message but for its numbers) with its first."""
    refusal = None
    # The far ends of a search overflow harmlessly.
    with (
        np.errstate(all="ignore"),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        try:
            answer = solve(drawn)
            row = [float(getattr(answer, name)) for name in names]
        except unanswered as error:
            row, refusal = [np.nan] * len(names), str(error)
    warned: Dict[Tuple[Type[Warning], str], str] = {}
    for w in caught:
        message = str(w.message)
        kind = (w.category, re.sub(r"\d[\d.e+-]*", "#", message))
        warned.setdefault(kind, message)
    return row, refusal, warned
