"""Shocks that fail some of a diagram's nodes, written out as nodes.

A shock process strikes at a constant rate, whatever the age of what it
strikes, and each shock fails each of the members it reaches with a
probability (the binomial failure rate model of Vesely and of Atwood).
Shocks at rate ``rate`` that fail each of ``m`` members independently with
probability ``p`` are, by thinning the process, one independent cause for
each set of members: the cause that fails exactly a set of ``j`` of them
strikes at rate ``rate * p**j * (1 - p)**(m - j)``. A cause that has not
struck by ``t``, with probability ``exp(-its rate * t)``, is an
exponential component in series with every member it fails, so each is
drawn as one: a node after each of its members, wherever the member is
drawn, the appearances after the first naming the first (one component in
several places).

The members keep their own lives, of any kind and each its own, and their
own ages: the causes have no age. Every analysis of the diagram then
takes the shocks as it takes any repeated component.
"""

from itertools import combinations
from typing import (
    Any,
    Collection,
    Dict,
    Hashable,
    Iterable,
    List,
    Sequence,
    Tuple,
)

import surpyval as surv

from repyability.utils.checks import number_or_nan

#: The most members a shock process may reach: it has a cause for each
#: set of them, ``2**m - 1``.
MAX_MEMBERS = 10


def _rate(value, name: str) -> float:
    number = number_or_nan(value)
    if not 0.0 <= number < float("inf"):
        raise ValueError(
            f"{name} must be a finite number, 0 or more: shocks per unit of "
            f"the diagram's time. Got {value!r}."
        )
    return number


def checked(rate, p, lethal_rate) -> Tuple[float, float, float]:
    """The rate, the probability and the lethal rate of a shock process,
    as floats, or a ``ValueError`` saying what each must be."""
    rate = _rate(rate, "rate")
    lethal_rate = _rate(lethal_rate, "lethal_rate")
    chance = number_or_nan(p)
    if not 0.0 < chance <= 1.0:
        raise ValueError(
            "p, the probability that a shock fails a member it reaches, "
            f"must be a number above 0 and at most 1, got {p!r}."
        )
    return rate, chance, lethal_rate


def rates(
    members: int, rate: float, p: float, lethal_rate: float
) -> List[float]:
    """How often a shock fails just ``j`` given ones of a group of so many
    ``members`` (by ``j``, 0 for none of them): ``rate * p**j * (1 - p)**(m -
    j)`` (plus ``lethal_rate`` for all ``m``)."""
    out = [0.0] + [
        rate * p**size * (1.0 - p) ** (members - size)
        for size in range(1, members + 1)
    ]
    out[-1] += lethal_rate
    return out


def causes(
    members: tuple, rate: float, p: float, lethal_rate: float
) -> List[Tuple[tuple, float]]:
    """A shock process's independent causes: each set of ``members`` a
    shock can fail exactly (in their order, smaller sets first) with the
    rate it strikes at (see ``rates``); those of rate 0 left out."""
    strikes = rates(len(members), rate, p, lethal_rate)
    return [
        (struck, strikes[size])
        for size in range(1, len(members) + 1)
        if strikes[size] > 0.0
        for struck in combinations(members, size)
    ]


def after(
    edges: Iterable[Tuple[Hashable, Hashable]],
    place: Hashable,
    nodes: Sequence[Hashable],
) -> List[Tuple[Hashable, Hashable]]:
    """``edges`` with the chain ``nodes`` put after ``place``: it feeds the
    first of them, each feeds the next, and the last feeds what ``place``
    fed. In series with ``place`` there, they are what it needs to work
    there."""
    if not nodes:
        return list(edges)
    chain = [place, *nodes]
    return (
        [edge for edge in edges if edge[0] != place]
        + list(zip(chain, nodes))
        + [(nodes[-1], to) for a, to in edges if a == place]
    )


def places(node: Hashable, nodes: Dict[Any, Any]) -> List[Hashable]:
    """Where ``node`` is drawn in a diagram of ``nodes`` (as
    ``NonRepairableRBD`` takes them): its own place, then each node that
    repeats it."""
    return [node] + [
        other
        for other, model in nodes.items()
        if not hasattr(model, "sf") and model == node
    ]


def shock_nodes(
    edges: Iterable[Tuple[Hashable, Hashable]],
    nodes: Dict[Any, Any],
    members: Collection[Hashable],
    rate: float,
    p: float = 1.0,
    lethal_rate: float = 0.0,
    name: Hashable = "shock",
) -> Tuple[List[Tuple[Hashable, Hashable]], Dict[Any, Any]]:
    """A diagram's edges and nodes with a shock process written in.

    Shocks arrive at ``rate``, whatever the members' ages, and each fails
    each of ``members`` independently with probability ``p`` (the binomial
    failure rate model); shocks of a second kind, at ``lethal_rate``, fail
    every member. The members keep their own lives (of any kind, and each
    its own) for their other failures. The result is passed to
    [`NonRepairableRBD`][repyability.NonRepairableRBD], whose every
    analysis then takes the shocks, given each member's own age too
    (``sf_given_state``): they have none.

    Each set of members that a shock can fail exactly is a cause of its
    own, at rate ``rate * p**j * (1 - p)**(m - j)`` for a set of ``j`` of
    the ``m`` members (plus ``lethal_rate`` for the set of all of them),
    independent of the others. It is drawn as an exponential node after
    each member it fails (and after each node that repeats the member),
    one component in several places, named ``(name, its members, the node
    it follows)``. The importance measures therefore name each cause, and
    a member's own entry is that of its own failures.

    Parameters
    ----------
    edges : iterable of (node, node)
        The diagram's edges.
    nodes : dict
        The diagram's nodes, as ``NonRepairableRBD`` takes them.
    members : collection of hashable
        The nodes the shocks reach: two or more, at most ten.
    rate : float
        Shocks per unit of time; 0 or more.
    p : float, optional
        The probability that a shock fails a member it reaches, in
        (0, 1]. By default 1: every shock fails every member, which is
        one exponential node in series with them.
    lethal_rate : float, optional
        Shocks per unit of time that fail every member; by default 0.
    name : hashable, optional
        The first item of the cause nodes' names, by default ``"shock"``:
        give each process of a diagram its own.

    Returns
    -------
    edges : list of (node, node)
    nodes : dict
        The diagram with the causes written in. The arguments are not
        changed.

    Raises
    ------
    ValueError
        If a member is not a component of ``nodes`` (or repeats another
        node), there are fewer than two members or more than ten, a member
        is named twice, a rate is negative or not a number, ``p`` is not
        in (0, 1], or a cause's name is already a node.

    Notes
    -----
    The shocks are for a non-repairable diagram. In a ``RepairableRBD`` a
    node in series is down and repaired as one component, where a shock
    leaves each member it failed to be repaired on its own.

    Examples
    --------
    Two pumps of different ages in parallel; a shock every 50,000 hours
    on average fails each with probability 0.6:

    >>> import surpyval as surv
    >>> from repyability import NonRepairableRBD, shock_nodes
    >>> pump = surv.Weibull.from_params([8000, 2.5])
    >>> edges, nodes = shock_nodes(
    ...     [("s", "p1"), ("s", "p2"), ("p1", "t"), ("p2", "t")],
    ...     {"p1": pump, "p2": pump},
    ...     members=["p1", "p2"], rate=2e-5, p=0.6,
    ... )
    >>> rbd = NonRepairableRBD(edges, nodes)
    >>> round(rbd.sf_given_state(2000, {"p1": 6000, "p2": 1000}), 5)
    0.95111
    """
    return _written(edges, nodes, members, checked(rate, p, lethal_rate), name)


def _written(
    edges: Iterable[Tuple[Hashable, Hashable]],
    nodes: Dict[Any, Any],
    members: Collection[Hashable],
    shocks: Tuple[float, float, float],
    name: Hashable,
    unneeded: Collection[Hashable] = (),
) -> Tuple[List[Tuple[Hashable, Hashable]], Dict[Any, Any]]:
    """``shock_nodes``, for ``shocks`` as ``checked`` gives them, with no
    cause after the members ``unneeded`` (what fails them alone is then left
    out). A cause has one name, whichever members are needed: that of its
    node after the first member it fails."""
    members = list(members)
    nodes = dict(nodes)
    edges = [(a, b) for a, b in edges]
    if len(set(members)) != len(members):
        raise ValueError(f"members names a node twice: {members!r}.")
    if not 2 <= len(members) <= MAX_MEMBERS:
        raise ValueError(
            f"members must name 2 to {MAX_MEMBERS} nodes (a shock process "
            "has a cause for each set of them), got "
            f"{len(members)}. For a shock that fails one node, give the "
            "node a life in series with it; for more members, shocks that "
            "fail every member (p=1) are one exponential node in series "
            "with them."
        )
    for member in members:
        if member not in nodes:
            raise ValueError(
                f"Member {member!r} is not one of the nodes given."
            )
        if not hasattr(nodes[member], "sf"):
            raise ValueError(
                f"Member {member!r} repeats node {nodes[member]!r}: name "
                "the node it repeats as the member, once."
            )
    given = dict(nodes)
    causes_drawn: Dict[tuple, Hashable] = {}
    for member in members:
        if member in unneeded:
            continue
        for place in places(member, given):
            written = []
            for struck, strikes in causes(tuple(members), *shocks):
                if member not in struck:
                    continue
                if struck in causes_drawn:
                    node: Hashable = (name, struck, place)
                    model = causes_drawn[struck]
                else:
                    node = causes_drawn[struck] = (name, struck, struck[0])
                    model = surv.Exponential.from_params([strikes])
                if node in given:
                    raise ValueError(
                        f"{node!r} is already a node: give this shock process "
                        "a name of its own (name=...)."
                    )
                nodes[node] = model
                written.append(node)
            edges = after(edges, place, written)
    return edges, nodes


def shock_name(index: int, count: int) -> Hashable:
    """The name of the ``index``-th of a diagram's ``count`` shock
    groups, the first item of its cause nodes' names: ``"shock"`` for an
    only group, else ``"shock 1"``, ``"shock 2"``, ..."""
    return "shock" if count == 1 else f"shock {index + 1}"


def written_shocks(
    edges, nodes, groups, unneeded: Collection[Hashable] = ()
) -> Tuple[list, dict]:
    """The diagram's edges and nodes with each of ``groups`` (each a
    ``CCFGroup`` of a ``Shocks`` model) written in as ``shock_nodes`` does,
    but after the members that are ``unneeded``."""
    for index, group in enumerate(groups):
        model = group.model
        edges, nodes = _written(
            edges,
            nodes,
            group.members,
            (model.rate, model.p, model.lethal_rate),
            shock_name(index, len(groups)),
            unneeded,
        )
    return list(edges), nodes
