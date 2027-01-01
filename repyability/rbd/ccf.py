"""Common-cause failure (CCF) models for RBD nodes.

Redundant components frequently fail from a *shared* root cause — a common
manufacturing defect, a shared power supply, one maintenance error applied to
every unit — so their failures are correlated rather than independent. The
exact RBD engine assumes independence, and therefore over-estimates redundant
systems; a CCF model injects the shared-cause coupling.

Three models are provided, all consumed by ``NonRepairableRBD``'s
``ccf_groups`` argument via a [`CCFGroup`][repyability.CCFGroup]:

* [`BetaFactor`][repyability.BetaFactor] — a fraction ``beta`` of a
  component's failures come from a cause shared across the *whole* group (all
  members fail together), the rest are independent. The workhorse of
  probabilistic-risk assessment.
* [`MGL`][repyability.MGL] — the Multiple Greek Letter model, which
  additionally captures *partial* common causes (a cause failing some but not
  all of the group) via a cascade of conditional probabilities
  ``beta, gamma, delta, ...``. Beta-factor is the two-unit special case.
* [`AlphaFactor`][repyability.AlphaFactor] — the alpha-factor model: the
  same multiplicities as MGL's, parameterised by ``alpha_1, ..., alpha_m``,
  the shares of a group's failure events that fail exactly ``1, ..., m``
  members, which event counts estimate directly (NUREG/CR-5485), under a
  staggered or a non-staggered testing scheme.

All expose ``decompose``, which splits a group's failure probability into
an independent part plus a set of mutually-exclusive *shock* outcomes (each a
subset of members failing together, by one shared cause or by several that
strike independently); ``NonRepairableRBD`` evaluates the exact system
reliability by conditioning on those outcomes. See issue #44.

By default these are the PRA basic-event models, which split each member's
failure *probability* ``Q``; like their textbook form they assume ``Q`` is
small (a mission or proof-test interval, not a whole life). As ``Q`` grows
they drift from a rate-based treatment, and from about ``Q = 0.5`` a
redundant group can come out more reliable than an independent one, so the
RBD warns when a member's ``Q`` passes ``VALIDITY`` (#132). With
``basis="rate"`` they split each member's failure *rate* instead: every
cause is a shock whose cumulative hazard is a fixed fraction of the
members' own, ``H(t) = -log R(t)``. Each member then keeps its own life
distribution, whatever it is, and the model holds over the whole life; it
agrees with the probability split to first order in ``Q``.
"""

from itertools import combinations, product
from math import comb
from typing import (
    Any,
    Collection,
    Dict,
    Hashable,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.utils.checks import number_or_nan, one_of

# A group's failure decomposition: the per-component independent failure
# probability, and a list of (members-failing-together, probability) shocks.
Decomposition = Tuple[np.ndarray, List[Tuple[frozenset, np.ndarray]]]

#: How a model splits a member's failure: its probability, or its rate.
BASES = ("probability", "rate")

#: The largest probability of failing at which the probability split is
#: used without a warning: there it is within about 3.5% of the rate-based
#: split (for a parallel pair with ``beta = 0.3``), and it drifts further
#: as ``Q`` grows.
VALIDITY = 0.1


#: The most members a ``Shocks`` group may have (``shocks.MAX_MEMBERS``).
MAX_SHOCKED = 10


def _check_basis(basis: str) -> str:
    if basis not in BASES:
        raise ValueError(
            f"basis must be 'probability' or 'rate', got {basis!r}."
        )
    return basis


def _check_shocks(basis: str, shocks: Optional[str]) -> str:
    """How a model's shared causes combine, from its ``shocks`` option:
    independent by default; by rate, only independent."""
    if shocks is None:
        return "independent"
    one_of("shocks", shocks, ("independent", "exclusive"))
    if basis == "rate" and shocks != "independent":
        raise ValueError(
            "By rate, every cause strikes independently: shocks="
            "'exclusive' splits the probability (basis='probability')."
        )
    return shocks


def _hazard(Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    """The cumulative hazard ``-log R``, from whichever of the probability
    of failing ``Q`` and of surviving ``R`` keeps its precision: a small
    ``Q``'s through ``log1p``, a small ``R``'s directly."""
    with np.errstate(divide="ignore"):
        return np.where(Q <= 0.5, -np.log1p(-Q), -np.log(R))


#: A split into independent causes: each member's probability of failing
#: on its own and of not doing so, and each shared cause as ``(members it
#: fails, its probability of firing, of not)``.
Causes = Tuple[np.ndarray, np.ndarray, List[Tuple[frozenset, Any, Any]]]


def _rate_causes(
    independent: float, causes: List[Tuple[frozenset, float]], H: np.ndarray
) -> Causes:
    """A rate-based split at cumulative hazards ``H``: each cause fires by
    then with probability ``1 - exp(-c H)``, independently of the others,
    ``c`` its fraction of the members' hazard."""
    if independent > 0.0:
        r_independent = np.exp(-independent * H)
        q_independent = -np.expm1(-independent * H)
    else:
        r_independent, q_independent = np.ones_like(H), np.zeros_like(H)
    fired = [
        (struck, -np.expm1(-c * H), np.exp(-c * H))
        for struck, c in causes
        if c > 0.0
    ]
    return q_independent, r_independent, fired


def _event_causes(
    independent: float, causes: List[Tuple[frozenset, float]], Q: np.ndarray
) -> Causes:
    """A probability split whose shocks are independent basic events, as
    PRA codes take them (#180): each member fails on its own with
    probability ``independent * Q``, and each shared cause, a fraction
    ``c`` of ``Q``, fires with probability ``c * Q``, independently of the
    others."""
    fired = [(struck, c * Q, 1.0 - c * Q) for struck, c in causes if c > 0.0]
    return independent * Q, 1.0 - independent * Q, fired


def _rate_outcomes(
    members: tuple,
    independent: float,
    causes: List[Tuple[frozenset, float]],
    H: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[frozenset, np.ndarray]]]:
    """A rate-based split at cumulative hazards ``H``: each member's
    probability of failing on its own and of not doing so, and the
    probability of each set of members the shared causes fail together
    (see ``_union_outcomes`` and ``_rate_causes``)."""
    return _union_outcomes(members, *_rate_causes(independent, causes, H))


def _event_outcomes(
    members: tuple,
    independent: float,
    causes: List[Tuple[frozenset, float]],
    Q: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[frozenset, np.ndarray]]]:
    """A probability split whose shocks are independent basic events (see
    ``_event_causes`` and ``_union_outcomes``)."""
    return _union_outcomes(members, *_event_causes(independent, causes, Q))


#: The most members a group may have whose sets of members each have a cause
#: of their own (``MGL``, ``AlphaFactor``): 16, as many as failure data are
#: published for, is 65,519 causes, which take about four seconds to work out
#: at each time, and half a gigabyte. One member more takes three times as
#: long.
MAX_TOLD_APART = 16

#: How many values the sums over the sets of a group's members take at once
#: (``_joined``, ``_ccf_modules.struck_gains``), which a processor's cache
#: holds: one set of cases after another, so that a large group takes no
#: more memory than its sets do.
CHUNK = 1 << 16


def _unions(fires: np.ndarray, holds: np.ndarray) -> np.ndarray:
    """The probability of each set of members that independent causes fail
    between them, from each cause's probability of firing ``fires`` and of
    not ``holds``: the ``s``-th row of each is the set's whose members are
    the bits of ``s`` (never fires, where the set has no cause).

    The members are taken in turn. Knowing what the causes of the members so
    far fail between them, a next member is spared if none of its own causes
    fires; else what those fail is joined to what the others do
    (``_joined``). So a group of ``m`` takes some ``3^m`` products, where
    one cause after another would take ``4^m``, and nothing is subtracted, so
    a small probability keeps its precision. On truth values (which causes
    there are) it gives which sets there can be."""
    members, tail = len(fires).bit_length() - 1, fires.shape[1:]
    # For each set of the members still to come, what the causes of it and
    # of members already taken fail of the latter: none of them is taken yet.
    unions = np.ones((len(fires), 1, *tail), dtype=fires.dtype)
    for n in range(members):
        without, among = unions[0::2], unions[1::2].copy()
        # The cause that fails the member and none of those before it.
        alone = (slice(1, None, 2), 0)
        rows = (-1, 2**n, *tail)
        spared = among[:, 0] * holds.reshape(rows)[alone]
        among[:, 0] = among[:, 0] * fires.reshape(rows)[alone]
        unions = np.concatenate(
            [without * spared[:, None], _joined(without, among)], axis=1
        )
    return unions[0]


def _joined(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The probability of each union of two independent random sets, from
    theirs (a column for each set of members, by its bits). A member is in
    the union if it is in the first set, whether or not it is in the second,
    or in the second alone: so each member makes three cases, each a product
    of the two."""
    members = one.shape[1].bit_length() - 1
    if members and one.size * 1.5**members > CHUNK:
        (out, within), (other_out, other_within) = (
            np.split(of, 2, axis=1) for of in (one, other)
        )
        neither = _joined(out, other_out)
        first = _joined(within, other_out + other_within)
        return np.concatenate(
            [neither, first + _joined(out, other_within)], axis=1
        )
    for _ in range(members):
        out, within = np.split(one, 2, axis=1)
        other_out, other_within = np.split(other, 2, axis=1)
        one = np.concatenate([out, within, out])
        other = np.concatenate(
            [other_out, other_out + other_within, other_within]
        )
    union = one * other
    for _ in range(members):
        neither, first, second = np.split(union, 3)
        union = np.concatenate([neither, first + second], axis=1)
    return union


def _alike(members: Sequence, sets: Sequence[frozenset]) -> List[frozenset]:
    """The members of a group by which of the causes that fail ``sets`` fail
    them: those that the same ones do fail together whatever strikes, and
    count as one (all of a beta-factor group's, however many they are)."""
    alike: Dict[tuple, list] = {}
    for member in members:
        by = tuple(member in struck for struck in sets)
        alike.setdefault(by, []).append(member)
    return [frozenset(some) for some in alike.values()]


def _rows(alike: Sequence[frozenset], sets: Iterable[Iterable]) -> List[int]:
    """Each set of members as the row ``_unions`` keeps it in: a bit for each
    of ``alike`` (see ``_alike``), which it holds whole or not at all."""
    return [
        sum(1 << i for i, some in enumerate(alike) if some <= struck)
        for struck in map(frozenset, sets)
    ]


def _reached(
    alike: Sequence[frozenset], sets: Iterable[Iterable]
) -> np.ndarray:
    """Whether each set of members (by its row, see ``_rows``) is what some
    of the causes that fail ``sets`` fail between them: none of them, for the
    empty set."""
    causes = np.zeros(2 ** len(alike), dtype=bool)
    causes[_rows(alike, sets)] = True
    return _unions(causes, np.ones_like(causes))


def _union_outcomes(
    members: tuple,
    q_independent: np.ndarray,
    r_independent: np.ndarray,
    fired: List[Tuple[frozenset, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[frozenset, np.ndarray]]]:
    """Each member's probability of failing on its own and of not doing
    so, and the probability of each set of members the shared causes fail
    together (mutually exclusive outcomes, the union of the causes that
    struck, smaller sets first, then in the members' order; none for the
    empty set), from each cause's probability of firing and of not, as
    ``(members it fails, fires, holds)``, independently of the others (see
    ``_unions``)."""
    shape = np.shape(q_independent)
    sets = [struck for struck, _, _ in fired]
    alike = _alike(members, sets)
    fires = np.zeros((2 ** len(alike), *shape))
    holds = np.ones_like(fires)
    for row, (_, fire, hold) in zip(_rows(alike, sets), fired):
        fires[row], holds[row] = fire, hold
    fires, holds = (x.reshape(len(x), -1) for x in (fires, holds))
    step = max(1, 16 * CHUNK // 2 ** len(alike))
    chances = np.concatenate(
        [
            _unions(fires[:, i : i + step], holds[:, i : i + step])
            for i in range(0, max(1, fires.shape[1]), step)
        ],
        axis=1,
    ).reshape(-1, *shape)
    place = {member: i for i, member in enumerate(members)}
    shocks = []
    for row in np.flatnonzero(_reached(alike, sets)).tolist():
        struck = [some for i, some in enumerate(alike) if row >> i & 1]
        if struck:
            shocks.append((frozenset().union(*struck), chances[row]))
    shocks.sort(key=lambda x: (len(x[0]), sorted(place[m] for m in x[0])))
    return q_independent, r_independent, shocks


def _over_subsets(values: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """For each set of members (a row, its place in binary saying which are
    in it, as ``_rows`` has them), the sum of ``values`` over its subsets; or,
    with a ``sign`` of -1, the alternating sum: what of a set's value no
    smaller set accounts for, where it is such a sum (a Moebius inversion).
    One member is taken after another: ``m 2^m`` sums for ``m`` of them."""
    out = np.array(values, dtype=float)
    half = len(out) // 2
    while half:
        pairs = out.reshape(-1, 2, half, *out.shape[1:])
        pairs[:, 1] += sign * pairs[:, 0]
        half //= 2
    return out


def _as_independent(
    members: tuple, q_independent, r_independent, shocks, sets
) -> Optional[Causes]:
    """Mutually exclusive shocks (each set of members failing together
    with its probability, ``shocks``) as independent causes, one for each
    of ``sets``, that fail the same sets of members between them as often
    (#219): the members' states given the set struck are the same either
    way, so the system's probabilities are too. With ``A_S = -log(1 -
    p_S)`` for a cause failing ``S``, independent causes strike no member
    outside ``T`` with probability ``exp(-sum of A_S over the S not
    within T)``, which must be the shocks' ``G(T)``, the probability that
    none or one within ``T`` has struck; so the sum of ``A_S`` over the
    ``S`` within ``T`` is ``h(T) = log(G(T) / G(empty))``, and each
    ``A_S`` is the alternating sum of ``h`` over the subsets of ``S`` (its
    Moebius inversion). Each
    ``h`` is a ``log1p`` of a sum of shock probabilities, so a small one
    keeps its precision. None where some ``A_S`` is negative (a set the
    shocks never fail, while two causes could; or a large probability of
    failing), as no independent causes do the same then; and where one is
    so small beside ``h(S)`` that rounding would hide that it is."""

    alone = [frozenset((member,)) for member in members]
    sets = [frozenset(struck) for struck in sets]
    probabilities = [np.asarray(p, dtype=float) for _, p in shocks]
    struck = np.zeros((2 ** len(members), *np.shape(q_independent)))
    for row, p in zip(
        _rows(alone, (frozenset(subset) for subset, _ in shocks)),
        probabilities,
    ):
        struck[row] += p
    none = 1.0 - struck.sum(axis=0)
    if np.any(none <= 0.0):
        return None
    h = np.log1p(_over_subsets(struck) / none)
    at = _rows(alone, sets)
    rates, h = _over_subsets(h, -1.0)[at], h[at]
    if np.any(rates < 1e-9 * h):
        return None
    fired = list(zip(sets, -np.expm1(-rates), np.exp(-rates)))
    return q_independent, r_independent, fired


class _Model:
    """What the common-cause models share."""

    basis: str

    def _causes(self, members) -> Tuple[float, list]:
        raise NotImplementedError

    def _split(self, members, Q, R) -> tuple:
        raise NotImplementedError

    def _by_rate(self) -> "_Model":
        """This model splitting the failure rate (``basis="rate"``)."""
        raise NotImplementedError

    def required_group_size(self) -> Any:
        """The group size this model requires: None for any size."""
        raise NotImplementedError

    @property
    def shocks(self) -> str:
        """How the shared causes combine: as ``"independent"`` events, or,
        for an ``MGL`` or ``AlphaFactor`` model that is told so, as
        ``"exclusive"`` ones (see ``MGL``)."""
        return "independent"

    def _cause_sets(self, members) -> List[frozenset]:
        """The members each shared cause fails, in order: each can stand as
        an event of its own (#219, see ``_fired``)."""
        return [struck for struck, _ in self._causes(members)[1]]

    def _exclusive(self, members) -> bool:
        """Whether the shared causes exclude each other, and there are more
        than one: one at most fires."""
        return (
            self.shocks != "independent" and len(self._causes(members)[1]) > 1
        )

    def _fired(self, members, Q, R) -> Optional[Causes]:
        """The split into independent causes at the members' probabilities
        of failing ``Q`` and of surviving ``R`` (see ``Causes``), a cause
        for each of ``_cause_sets`` (one that cannot fire, with
        probability 0). Causes that exclude each other are taken as
        independent ones that fail the same sets of members between them
        as often (see ``_as_independent``), where there are such; None
        where there are not."""
        independent, causes = self._causes(members)
        if self._exclusive(members):
            q_independent, r_independent, shocks = self._split(members, Q, R)
            return _as_independent(
                tuple(members),
                q_independent,
                r_independent,
                shocks,
                [struck for struck, _ in causes],
            )
        if self.basis == "rate":
            split = _rate_causes(independent, causes, _hazard(Q, R))
        else:
            split = _event_causes(independent, causes, Q)
        q_independent, r_independent, fired = split
        firing = {struck: (fires, holds) for struck, fires, holds in fired}
        zero, one = np.zeros_like(Q), np.ones_like(Q)
        return (
            q_independent,
            r_independent,
            [
                (struck, *firing.get(struck, (zero, one)))
                for struck, _ in causes
            ],
        )

    def _rate_of(self, c: float, Q, R) -> np.ndarray:
        """How fast a cause of a fraction ``c`` of the members' failures (of
        their probability of failing, or of their failure rate) strikes as
        their probability of failing ``Q`` rises (``R`` that of surviving),
        where it has not yet. One that surely has fired strikes no more."""
        left = R if self.basis == "rate" else 1.0 - c * Q
        return np.divide(c, left, out=np.zeros_like(Q), where=left > 0.0)

    def _shares(self, m: int) -> List[float]:
        """The fraction of each member's failures (of its probability of
        failing, or of its hazard, by rate) that is due to the cause of each
        set of ``k`` of a group of ``m``: for ``k`` from 0 (none) to ``m``."""
        raise NotImplementedError

    def _clear(self, c: float, Q, R) -> np.ndarray:
        """The logarithm of the probability that a cause of a fraction ``c``
        of the members' failures (see ``_shares``) has not struck."""
        if c == 0.0:
            return np.zeros_like(Q)
        if self.basis == "rate":
            return -c * _hazard(Q, R)
        with np.errstate(divide="ignore"):  # one that surely has
            return np.log1p(-c * Q)

    def _own_strikes(self, members, Q, R) -> np.ndarray:
        """How fast each member's own cause strikes (see ``_rate_of``)."""
        return self._rate_of(self._causes(members)[0], Q, R)

    def _shared_strikes(self, members, Q, R) -> np.ndarray:
        """How fast each shared cause strikes (a row each), as ``_fired`` has
        it: its probability of firing rises at that times its probability of
        not having fired."""
        members, (_, causes) = tuple(members), self._causes(members)
        if not self._exclusive(members):
            return np.array([self._rate_of(c, Q, R) for _, c in causes])
        # The independent causes' accumulated rates are A_S, from h(T) =
        # log(1 + p_T / none) (see _as_independent), where p_T is a fraction
        # of Q and ``none`` one less the whole of them: so are how fast they
        # rise, from how fast h does.
        none = 1.0 - Q * sum(c for _, c in causes)
        at = _rows(
            [frozenset((member,)) for member in members],
            [struck for struck, _ in causes],
        )
        within = np.zeros((2 ** len(members), 1))
        within[at, 0] = [c for _, c in causes]
        within = _over_subsets(within)
        return _over_subsets(within / (none * (none + within * Q)), -1.0)[at]

    def _no_shock(self, members, Q, R) -> np.ndarray:
        """The probability that no shared cause has struck, at the members'
        probabilities of failing ``Q`` and surviving ``R``: with
        independent causes as a product (never one less the shocks')."""
        _, causes = self._causes(members)
        if self.shocks == "exclusive":
            return self._none_of_exclusive(members, Q)
        if self.basis != "rate":
            out = np.ones_like(Q)
            for _, c in causes:
                out = out * (1.0 - c * Q)
            return out
        total = sum(c for _, c in causes)
        if total <= 0.0:
            return np.ones_like(Q)
        return np.exp(-total * _hazard(Q, R))

    def _none_of_exclusive(self, members, Q) -> np.ndarray:
        """With exclusive causes: the probability that none has struck, one
        less the sum of theirs. Refused where they add up to more than 1:
        no events that exclude each other can."""
        total = Q * sum(c for _, c in self._causes(members)[1])
        # A sum of 1 may come out a rounding above it.
        if np.any(total > 1.0 + 1e-12):
            worst = int(np.argmax(total))
            raise ValueError(
                f"Common-cause group {list(members)} ({self!r}): at a "
                f"member's probability of failing Q = {Q[worst]:.3g}, its "
                f"shared causes' probabilities add up to {total[worst]:.3g}. "
                "Causes of which one at most strikes (shocks='exclusive') "
                "cannot add up to more than 1, so no such group exists. Take "
                "the causes as independent (shocks='independent', the "
                "default), or, over a lifetime, split the failure rate "
                f"({self._by_rate()!r})."
            )
        return np.maximum(1.0 - total, 0.0)


class BetaFactor(_Model):
    """The beta-factor common-cause model (all-or-nothing).

    A fraction ``beta`` of each component's failures come from a cause
    shared across the whole group (which fails every member
    simultaneously); the rest are independent. It applies to a group of
    any size. Use it through a [`CCFGroup`][repyability.CCFGroup]; models
    with equal ``beta`` and ``basis`` compare equal.

    **Which basis.** The default, ``basis="probability"``, splits each
    member's probability of failing over a mission or a proof-test
    interval, where it is small. For a whole life, pass
    ``basis="rate"``: the RBD's exact ``mean`` (MTTF) refuses the
    probability split, its simulated lifetimes leave such a group out,
    and its ``sf`` warns once a member's probability of failing passes
    0.1.

    ``basis`` says what ``beta`` is a fraction of. By default,
    ``"probability"``, of each member's probability of failing ``Q``: the
    shared cause fails the group with ``beta * Q``, and each member fails
    on its own with ``(1 - beta) * Q``. That is the PRA basic-event model,
    for a small ``Q``, as over a mission or a proof-test interval; over a
    whole life it stops describing a lifetime (each member would only ever
    fail with ``1 - beta * (1 - beta)``), and the RBD warns once a member's
    ``Q`` passes 0.1. With ``"rate"``, of each member's failure rate: the
    shared cause is a shock that has not struck by ``t`` with probability
    ``R(t) ** beta``, and each member survives its own causes with
    ``R(t) ** (1 - beta)``, ``R`` the members' reliability. Every member
    keeps its own life distribution, the model holds over the whole life,
    and the RBD's MTTF and simulations include the group. The two agree to
    first order in ``Q``.

    Parameters
    ----------
    beta : float
        The common-cause fraction, in ``[0, 1]``. ``beta = 0`` is ordinary
        independence; ``beta = 1`` makes the group fail entirely in unison.
    basis : {"probability", "rate"}, optional
        What ``beta`` is a fraction of, by default ``"probability"``.

    Raises
    ------
    ValueError
        If ``beta`` is outside ``[0, 1]``, or ``basis`` is neither
        ``"probability"`` nor ``"rate"``.

    Examples
    --------
    With a failure probability ``Q = 0.2`` per member and ``beta = 0.1``,
    each member fails independently with ``0.9 * 0.2`` and the shared
    cause fails both with ``0.1 * 0.2``:

    >>> from repyability import BetaFactor
    >>> q_independent, shocks = BetaFactor(0.1).decompose(["a", "b"], 0.2)
    >>> round(float(q_independent[0]), 4)
    0.18
    >>> [(sorted(members), round(float(q[0]), 4)) for members, q in shocks]
    [(['a', 'b'], 0.02)]

    Split by rate, the shock strikes with ``1 - 0.8 ** 0.1`` and each
    member fails on its own with ``1 - 0.8 ** 0.9``: close to the above at
    this ``Q``, and a lifetime model at any:

    >>> rate = BetaFactor(0.1, basis="rate")
    >>> q_independent, shocks = rate.decompose(["a", "b"], 0.2)
    >>> round(float(q_independent[0]), 4)
    0.1819
    >>> [(sorted(members), round(float(q[0]), 4)) for members, q in shocks]
    [(['a', 'b'], 0.0221)]
    """

    def __init__(self, beta: float, basis: str = "probability"):
        value = number_or_nan(beta)
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"beta must be a number in [0, 1], got {beta!r}.")
        self.beta = value
        self.basis = _check_basis(basis)

    def required_group_size(self) -> Any:
        """The group size this model requires: None, meaning any size.

        [`CCFGroup`][repyability.CCFGroup] checks a model's required size
        against its members; a beta-factor model fits a group of any size
        (two or more members).

        Returns
        -------
        None
            Always None.
        """
        return None  # any group of >= 2 members

    def decompose(self, members: Collection[Hashable], Q) -> Decomposition:
        """Split the failure probability into independent and shared parts.

        Each member's failure probability ``Q`` splits into an independent
        part and one whole-group shock. The RBD calls this at each
        evaluation time with ``Q``, the probability that the group's first
        member has failed by then.

        Parameters
        ----------
        members : collection of hashable
            The group's member node names.
        Q : float or array_like
            Each member's total failure probability (the same for every
            member of a symmetric group), at one or more times.

        Returns
        -------
        q_independent : numpy.ndarray
            Each member's independent failure probability, at least 1-d:
            ``(1 - beta) * Q``, or by rate ``1 - (1 - Q) ** (1 - beta)``.
        shocks : list of (frozenset, numpy.ndarray)
            One shock, ``frozenset(members)`` with the probability that the
            shared cause fails every member: ``beta * Q``, or by rate
            ``1 - (1 - Q) ** beta``.
        """
        Q = np.atleast_1d(np.asarray(Q, dtype=float))
        q_independent, _, shocks = self._split(members, Q, 1.0 - Q)
        return q_independent, shocks

    def _split(self, members, Q, R):
        """Each member's probability of failing on its own and of not
        doing so, and the shocks (see ``decompose``), at the members'
        probabilities of failing ``Q`` and of surviving ``R`` (both 1-d
        arrays: by rate, whichever keeps its precision is used)."""
        if self.basis == "rate":
            return _rate_outcomes(
                tuple(members),
                1.0 - self.beta,
                [(frozenset(members), self.beta)],
                _hazard(Q, R),
            )
        q_independent = (1.0 - self.beta) * Q
        shocks = [(frozenset(members), self.beta * Q)]
        return q_independent, 1.0 - q_independent, shocks

    def _causes(self, members) -> Tuple[float, list]:
        """By rate: each member's own causes' fraction of its hazard, and
        each shared cause, as the members it fails and its fraction."""
        return 1.0 - self.beta, [(frozenset(members), self.beta)]

    def _shares(self, m: int) -> List[float]:
        return [0.0, 1.0 - self.beta] + [0.0] * (m - 2) + [self.beta]

    def _by_rate(self) -> "BetaFactor":
        return BetaFactor(self.beta, basis="rate")

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, BetaFactor)
            and other.beta == self.beta
            and other.basis == self.basis
        )

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.beta, self.basis))

    def __repr__(self) -> str:
        basis = ", basis='rate'" if self.basis == "rate" else ""
        return f"BetaFactor(beta={self.beta}{basis})"


class _SpecificSets(_Model):
    """What the MGL and alpha-factor models share: each *specific* set of
    ``k`` of the ``m`` members has a cause of its own, which fails it with
    the basic-event probability ``Q_k``, a fraction of each member's ``Q``
    given by the model's parameters (``_fractions``); the ``Q_k`` of the
    sets holding a member sum to its ``Q``. Splitting the probability, the
    causes are independent or exclusive (``shocks``); by rate, each cause
    is a shock with that fraction of the members' hazard."""

    def __init__(self, basis: str, shocks: Optional[str]):
        self.basis = _check_basis(basis)
        self._shocks = _check_shocks(self.basis, shocks)

    @property
    def shocks(self) -> str:
        """How the shared causes combine: ``"independent"`` (as independent
        basic events, the default; by rate, always) or ``"exclusive"``
        (one strikes at most)."""
        return self._shocks

    @property
    def group_size(self) -> int:
        """The number of members this model describes."""
        raise NotImplementedError

    def required_group_size(self) -> int:
        """The group size this model requires, ``group_size``.

        [`CCFGroup`][repyability.CCFGroup] rejects a group whose number of
        members differs.

        Returns
        -------
        int
            ``group_size``: an ``MGL`` model's ``len(letters) + 1``, an
            ``AlphaFactor`` model's ``len(alphas)``.
        """
        return self.group_size

    def _fractions(self, m: int) -> List[float]:
        """``Q_k / Q`` for ``k = 1, ..., m``: the fraction of a member's
        probability of failing (or of its hazard, by rate) that fails each
        specific set of ``k`` members, this one among them."""
        raise NotImplementedError

    def _shares(self, m: int) -> List[float]:
        return [0.0, *self._fractions(m)]

    def decompose(self, members: Collection[Hashable], Q) -> Decomposition:
        """Split the failure probability into independent and shared parts.

        With ``m = len(members)``, each member fails alone with ``Q_1``,
        and each specific set of ``k >= 2`` members has a shared cause,
        which strikes with the basic-event probability ``Q_k`` given in
        the class description. The RBD calls this at each evaluation time
        with ``Q``, the probability that the group's first member has
        failed by then.

        The shocks are the sets of members that the causes that have
        struck fail between them: several causes may strike, and a member
        fails if any of its causes has, so these are the distinct unions,
        mutually exclusive as the RBD needs, each with its probability.
        With ``shocks="exclusive"`` one cause strikes at most, and each
        set's probability is its own cause's ``Q_k``.

        Parameters
        ----------
        members : collection of hashable
            The group's member node names: ``group_size`` of them, as
            [`CCFGroup`][repyability.CCFGroup] ensures.
        Q : float or array_like
            Each member's total failure probability (the same for every
            member of a symmetric group), at one or more times.

        Returns
        -------
        q_independent : numpy.ndarray
            ``Q_1``, each member's independent failure probability, at
            least 1-d (by rate, ``1 - (1 - Q) ** (Q_1 / Q)``).
        shocks : list of (frozenset, numpy.ndarray)
            ``(subset, probability)`` for every set the struck causes can
            fail between them, smaller subsets first; with
            ``shocks="exclusive"``, ``(subset, Q_k)`` for every subset of
            ``k = 2, ..., m`` members.

        Raises
        ------
        ValueError
            With ``shocks="exclusive"``, where the ``Q_k`` of all the sets
            add up to more than 1.
        """
        Q = np.atleast_1d(np.asarray(Q, dtype=float))
        q_independent, _, shocks = self._split(members, Q, 1.0 - Q)
        return q_independent, shocks

    def _split(self, members, Q, R):
        """Each member's probability of failing on its own and of not
        doing so, and the shocks (see ``decompose``), at the members'
        probabilities of failing ``Q`` and of surviving ``R`` (both 1-d
        arrays: by rate, whichever keeps its precision is used)."""
        members = tuple(members)
        if self.basis == "rate":
            independent, causes = self._causes(members)
            return _rate_outcomes(members, independent, causes, _hazard(Q, R))
        if self.shocks == "independent":
            independent, causes = self._causes(members)
            return _event_outcomes(members, independent, causes, Q)
        self._none_of_exclusive(members, Q)  # refuses what cannot be
        m = len(members)
        fractions = self._fractions(m)
        q_independent = fractions[0] * Q
        shocks: List[Tuple[frozenset, np.ndarray]] = []
        for k in range(2, m + 1):
            q_k = fractions[k - 1] * Q
            for subset in combinations(members, k):
                shocks.append((frozenset(subset), q_k))
        return q_independent, 1.0 - q_independent, shocks

    def _causes(self, members) -> Tuple[float, list]:
        """By rate: each member's own causes' fraction of its hazard, and
        each shared cause, as the members it fails and its fraction."""
        members = tuple(members)
        m = len(members)
        fractions = self._fractions(m)
        causes = [
            (frozenset(subset), fractions[k - 1])
            for k in range(2, m + 1)
            for subset in combinations(members, k)
        ]
        return fractions[0], causes

    def _options(self) -> List[str]:
        """The ``basis`` and ``shocks`` options as ``repr`` shows them:
        only those that differ from the defaults."""
        if self.basis == "rate":
            return ["basis='rate'"]
        if self.shocks == "exclusive":
            return ["shocks='exclusive'"]
        return []


class MGL(_SpecificSets):
    """The Multiple Greek Letter common-cause model.

    The parameters are the conditional probabilities of a common-cause failure
    escalating to the next level: ``beta = P(shared by >= 2 | failed)``,
    ``gamma = P(>= 3 | >= 2)``, ``delta = P(>= 4 | >= 3)``, and so on. The
    number of parameters fixes the group size: ``n`` letters describe a group
    of ``n + 1`` members. ``MGL(beta)`` is exactly
    [`BetaFactor`][repyability.BetaFactor] on a two-member group.

    The probability that a common cause fails a *specific* set of ``k`` of the
    ``m`` members is the standard MGL basic-event probability

    ``Q_k = [1 / C(m-1, k-1)] * (rho_1 * ... * rho_k) * (1 - rho_{k+1}) * Q``

    with ``rho_1 = 1``, ``rho_2 = beta``, ``rho_3 = gamma``, ..., and
    ``rho_{m+1} = 0``. Those of the sets holding a component sum to its
    total failure probability ``Q``; its own failure and the shared causes
    being separate events, it fails with probability ``Q`` to first order
    (``Q - beta (1 - beta) Q**2`` for one shared cause), as in PRA's basic
    events. The [`AlphaFactor`][repyability.AlphaFactor] model gives the
    same ``Q_k`` from the parameters event counts estimate.

    That is the default ``basis``, ``"probability"``: the PRA basic-event
    model, for a small ``Q`` (see [`BetaFactor`][repyability.BetaFactor]).
    With ``basis="rate"`` the same fractions split each member's failure
    rate instead: each specific set of ``k`` members has a cause of its
    own, a shock that has not struck by ``t`` with probability
    ``R(t) ** (Q_k / Q)``, independently of the others, and the members it
    strikes fail together. Every member keeps its own life distribution,
    and the model holds over the whole life.

    **How the shared causes combine, splitting the probability.** By
    default (``shocks="independent"``) each specific set's ``Q_k`` is the
    probability of a basic event of its own, independent of the others, as
    fault tree programs take it: several causes may strike, as one that
    fails ``a`` and ``b`` and another that fails ``c`` and ``d``. With
    ``shocks="exclusive"`` one shared cause strikes the group at most. The
    published formulas (NUREG/CR-5485) leave out two causes that share a
    member and keep two that do not, so for three members they are the
    exclusive split's, and for four or more neither's. All agree to first
    order in ``Q``: a 2-out-of-3 group of ``MGL(0.2, 0.3)`` at
    ``Q = 0.0311`` fails with probability 0.010192 by independent causes
    and 0.010219 by exclusive ones. Where no one cause fails the system,
    its probability is of second order or less, and the exclusive split
    can leave most of it out: four pumps of which any one is enough, and
    whose causes fail pairs, fail by two causes together. Exclusive causes
    whose probabilities add up to more than 1, as a large ``Q`` can make
    them, are refused: no such events exist. With one shared cause (a
    ``BetaFactor``, a group of two) there is no difference. By rate, the
    causes strike independently.

    Use it through a [`CCFGroup`][repyability.CCFGroup]; models with equal
    letters, ``basis`` and ``shocks`` compare equal.

    Parameters
    ----------
    *letters : float
        ``beta, gamma, delta, ...``, each in ``[0, 1]``; at least one. A group
        of ``m`` members needs ``m - 1`` letters, and may have up to 16
        members (it has a cause for each set of them).
    basis : {"probability", "rate"}, optional
        What the letters split, by default ``"probability"`` (keyword
        only).
    shocks : {"independent", "exclusive"}, optional
        How the shared causes combine when the letters split the
        probability (keyword only): by default ``"independent"``, as
        independent basic events; ``"exclusive"``, one at most. By rate
        they are always independent.

    Raises
    ------
    ValueError
        If no letters are given, any is outside ``[0, 1]``, ``basis`` is
        neither ``"probability"`` nor ``"rate"``, or ``shocks`` is
        neither ``"independent"`` nor ``"exclusive"`` (or is
        ``"exclusive"`` by rate).

    Examples
    --------
    A three-member group with ``beta = 0.1`` and ``gamma = 0.3``, each
    member failing with probability ``Q = 0.1``:

    >>> from repyability import MGL
    >>> mgl = MGL(0.1, 0.3)
    >>> mgl.group_size
    3
    >>> q_independent, shocks = mgl.decompose(["a", "b", "c"], 0.1)
    >>> round(float(q_independent[0]), 4)  # (1 - beta) * Q
    0.09
    >>> for members, q in shocks:
    ...     print(sorted(members), round(float(q[0]), 4))
    ['a', 'b'] 0.0035
    ['a', 'c'] 0.0035
    ['b', 'c'] 0.0035
    ['a', 'b', 'c'] 0.003
    """

    def __init__(
        self,
        *letters: float,
        basis: str = "probability",
        shocks: Optional[str] = None,
    ):
        if len(letters) < 1:
            raise ValueError("MGL needs at least one parameter (beta).")
        for given in letters:
            if not (0.0 <= number_or_nan(given) <= 1.0):
                raise ValueError(
                    "MGL parameters must be numbers in [0, 1], got "
                    f"{given!r}."
                )
        self.letters = tuple(number_or_nan(v) for v in letters)
        super().__init__(basis, shocks)

    @property
    def group_size(self) -> int:
        """The number of members this model describes, ``len(letters) + 1``."""
        return len(self.letters) + 1

    def _fractions(self, m: int) -> List[float]:
        # rho[0..m] is rho_1, ..., rho_{m+1}: 1, the letters, then 0.
        rho = [1.0, *self.letters, 0.0]
        out, product_so_far = [], 1.0
        for k in range(1, m + 1):
            product_so_far *= rho[k - 1]
            out.append(product_so_far * (1.0 - rho[k]) / comb(m - 1, k - 1))
        return out

    def _by_rate(self) -> "MGL":
        return MGL(*self.letters, basis="rate")

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, MGL)
            and other.letters == self.letters
            and other.basis == self.basis
            and other.shocks == self.shocks
        )

    def __hash__(self) -> int:
        return hash(
            (type(self).__name__, self.letters, self.basis, self.shocks)
        )

    def __repr__(self) -> str:
        parts = [repr(letter) for letter in self.letters] + self._options()
        return f"MGL({', '.join(parts)})"


#: The testing schemes an alpha-factor model's parameters were estimated
#: under: ``"staggered"``, the members tested one after another, or
#: ``"non-staggered"``, all at once.
TESTING = ("staggered", "non-staggered")

#: How far the alpha factors given may sum from 1 (published tables are
#: rounded); they are scaled to sum to 1 exactly.
ALPHA_TOLERANCE = 0.01


class AlphaFactor(_SpecificSets):
    """The alpha-factor common-cause model.

    The parameters are the shares of a group's failure events by how many
    members each failed: ``alpha_k`` is the fraction of the events that
    failed exactly ``k`` of the ``m`` members, so ``alpha_1, ..., alpha_m``
    sum to 1. Each is estimated directly from event counts, which is why
    common-cause data sources (NUREG/CR-5485, the NRC's CCF parameter
    estimates) publish this model's parameters. The multiplicities are the
    [`MGL`][repyability.MGL] model's: the probability that a common cause
    fails a *specific* set of ``k`` of the ``m`` members is

    ``Q_k = [1 / C(m-1, k-1)] * alpha_k * Q``

    for a group whose members are tested one after another, in a
    staggered scheme (``testing="staggered"``), and

    ``Q_k = [k / C(m-1, k-1)] * (alpha_k / alpha_t) * Q``

    with ``alpha_t = sum of k * alpha_k``, for one tested all at once,
    in a non-staggered scheme (``testing="non-staggered"``): the schemes
    count a multiple failure differently (NUREG/CR-5485), so use the one
    the estimates were published for.
    Either way the ``Q_k`` of the sets holding a component sum to its total
    failure probability ``Q``, and everything else is as for ``MGL`` (the
    ``basis``, the ``shocks``, and what the diagrams do with the group):
    each ``AlphaFactor`` model is an ``MGL`` model with the letters
    ``rho_k = sum over j >= k of C(m-1, j-1) Q_j / sum over j >= k-1``.

    The levers of the model (its ``parameters``, for ``levers()``,
    ``parameter_sensitivity`` and the parameter uncertainty) are
    ``alpha_2, ..., alpha_m``, named ``ccf_alpha_2``, ...; ``alpha_1`` is
    the remainder, so a change that would take their sum past 1 is
    refused.

    Use it through a [`CCFGroup`][repyability.CCFGroup]; models with equal
    alpha factors, ``testing``, ``basis`` and ``shocks`` compare equal.

    Parameters
    ----------
    alphas : sequence of float
        ``alpha_1, ..., alpha_m``, each in ``[0, 1]``, summing to 1 (a
        rounded table's, summing to within 1% of 1, are scaled to 1); at
        least two. A group of ``m`` members needs ``m`` alpha factors,
        and may have up to 16 members (it has a cause for each set of them).
    testing : {"staggered", "non-staggered"}, optional
        The testing scheme the alpha factors were estimated under, by
        default ``"staggered"`` (keyword only).
    basis : {"probability", "rate"}, optional
        What the alpha factors split, by default ``"probability"``
        (keyword only; see [`MGL`][repyability.MGL]).
    shocks : {"independent", "exclusive"}, optional
        How the shared causes combine when the alpha factors split the
        probability (keyword only; see [`MGL`][repyability.MGL]): by
        default ``"independent"``, as independent basic events;
        ``"exclusive"``, one at most. By rate they are always independent.

    Raises
    ------
    ValueError
        If fewer than two alpha factors are given, any is not a number in
        ``[0, 1]``, they do not sum to 1, ``testing`` is neither
        ``"staggered"`` nor ``"non-staggered"``, ``basis`` is neither
        ``"probability"`` nor ``"rate"``, or ``shocks`` is neither
        ``"independent"`` nor ``"exclusive"`` (or is ``"exclusive"`` by
        rate).

    Examples
    --------
    A three-member group in which 95% of the failure events failed one
    member, 4% two and 1% all three, each member failing with probability
    ``Q = 0.1``, its tests staggered:

    >>> from repyability import AlphaFactor
    >>> model = AlphaFactor([0.95, 0.04, 0.01])
    >>> model.group_size
    3
    >>> q_independent, shocks = model.decompose(["a", "b", "c"], 0.1)
    >>> round(float(q_independent[0]), 4)  # alpha_1 * Q
    0.095
    >>> for members, q in shocks:
    ...     print(sorted(members), round(float(q[0]), 4))
    ['a', 'b'] 0.002
    ['a', 'c'] 0.002
    ['b', 'c'] 0.002
    ['a', 'b', 'c'] 0.001

    The same alpha factors estimated under non-staggered testing give
    more weight to the multiple failures (``alpha_t = 1.06``):

    >>> model = AlphaFactor([0.95, 0.04, 0.01], testing="non-staggered")
    >>> q_independent, shocks = model.decompose(["a", "b", "c"], 0.1)
    >>> round(float(q_independent[0]), 4)  # 0.95 / 1.06 * Q
    0.0896
    >>> round(float(shocks[0][1][0]), 4)  # 2 / 2 * 0.04 / 1.06 * Q
    0.0038
    >>> round(float(shocks[-1][1][0]), 4)  # 3 * 0.01 / 1.06 * Q
    0.0028
    """

    def __init__(
        self,
        alphas: Collection[float],
        *,
        testing: str = "staggered",
        basis: str = "probability",
        shocks: Optional[str] = None,
    ):
        if isinstance(alphas, (str, bytes)) or not isinstance(
            alphas, Collection
        ):
            raise ValueError(
                "alphas must be the alpha factors alpha_1, ..., alpha_m of a "
                f"group of m members, in a list; got {alphas!r}."
            )
        values = [number_or_nan(alpha) for alpha in alphas]
        if len(values) < 2:
            raise ValueError(
                "AlphaFactor needs an alpha factor for each of a group's "
                f"members, at least two (alpha_1, alpha_2); got {len(values)}."
            )
        if not all(0.0 <= value <= 1.0 for value in values):
            raise ValueError(
                "Alpha factors must be numbers in [0, 1], got "
                f"{list(alphas)!r}."
            )
        total = sum(values)
        if abs(total - 1.0) > ALPHA_TOLERANCE:
            raise ValueError(
                f"Alpha factors must sum to 1, got {list(alphas)!r}, which "
                f"sum to {total:.4g}."
            )
        self.alphas = tuple(value / total for value in values)
        one_of("testing", testing, TESTING)
        self.testing = testing
        super().__init__(basis, shocks)

    @property
    def group_size(self) -> int:
        """The number of members this model describes, ``len(alphas)``."""
        return len(self.alphas)

    def _fractions(self, m: int) -> List[float]:
        if self.testing == "staggered":
            weights = list(self.alphas)
        else:
            alpha_t = sum(k * alpha for k, alpha in enumerate(self.alphas, 1))
            weights = [
                k * alpha / alpha_t for k, alpha in enumerate(self.alphas, 1)
            ]
        return [
            weight / comb(m - 1, k - 1) for k, weight in enumerate(weights, 1)
        ]

    def _by_rate(self) -> "AlphaFactor":
        return AlphaFactor(self.alphas, testing=self.testing, basis="rate")

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, AlphaFactor)
            and other.alphas == self.alphas
            and other.testing == self.testing
            and other.basis == self.basis
            and other.shocks == self.shocks
        )

    def __hash__(self) -> int:
        return hash(
            (
                type(self).__name__,
                self.alphas,
                self.testing,
                self.basis,
                self.shocks,
            )
        )

    def __repr__(self) -> str:
        parts = [repr(list(self.alphas))]
        if self.testing != "staggered":
            parts.append(f"testing={self.testing!r}")
        return f"AlphaFactor({', '.join(parts + self._options())})"


#: The names of an MGL model's letters, in order: ``beta`` first.
LETTERS = (
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "omicron",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
)


class Shocks(_Model):
    """Shocks from outside a group, at a rate of their own.

    Shocks arrive at ``rate``, whatever the members' ages, and each fails
    each member of the group independently with probability ``p`` (the
    binomial failure rate model); shocks of a second kind, at
    ``lethal_rate``, fail every member. Unlike the other models, which
    split the failures the members' own model describes, the shocks are
    added to them: each member keeps its own life, of any kind, for its
    other failures, and the members need not be alike.

    By thinning, the shocks are an independent cause for each set of
    members: the cause that fails exactly a set of ``j`` of the ``m``
    members strikes at rate ``rate * p**j * (1 - p)**(m - j)`` (plus
    ``lethal_rate`` for the set of all of them).

    A [`NonRepairableRBD`][repyability.NonRepairableRBD] writes each
    cause into its structure as an exponential component after every
    member it fails, exactly as
    [`shock_nodes`][repyability.shock_nodes] does, so every analysis
    takes the shocks, given each member's own age too, and the causes are
    named among its nodes. A [`RepairableRBD`][repyability.RepairableRBD]
    works them out exactly for members of exponential lives (its groups'
    chains taking each member's own rate, and the shocks that fail
    several as shared causes at their own rates), and simulates them for
    members of any lives: a strike fails the members it names that are
    up, in the diagram's order, each then repaired, or found at its test,
    on its own.

    Parameters
    ----------
    rate : float
        Shocks per unit of time; 0 or more.
    p : float, optional
        The probability that a shock fails a member, in (0, 1]; by
        default 1 (every shock fails every member).
    lethal_rate : float, optional
        Shocks per unit of time that fail every member; by default 0.

    Raises
    ------
    ValueError
        If a rate is negative or not a number, both rates are 0, or
        ``p`` is not in (0, 1].

    Examples
    --------
    >>> from repyability import CCFGroup, Shocks
    >>> CCFGroup(["p1", "p2"], Shocks(rate=2e-5, p=0.6))
    CCFGroup(members=['p1', 'p2'], model=Shocks(rate=2e-05, p=0.6))
    """

    basis = "shocks"

    def __init__(self, rate: float, p: float = 1.0, lethal_rate: float = 0.0):
        from .shocks import checked

        self.rate, self.p, self.lethal_rate = checked(rate, p, lethal_rate)
        if self.rate == 0.0 and self.lethal_rate == 0.0:
            raise ValueError(
                "Shocks needs a rate above 0 (rate, or lethal_rate): with "
                "both 0 no shock ever comes."
            )

    def required_group_size(self) -> Any:
        """Any group of two or more (up to ``shocks.MAX_MEMBERS``)."""
        return None

    def _no_split(self) -> NotImplementedError:
        """What asks for the model's split of its members' failures
        gets: it has none."""
        return NotImplementedError(
            f"{self!r} adds shocks at a rate of their own to its members' "
            "own lives and splits nothing: ask for its shocks' causes, "
            "Shocks.causes, which a repairable diagram's chains take with "
            "each member's own rate."
        )

    def _causes(self, members) -> Tuple[float, list]:
        raise self._no_split()

    def _split(self, members, Q, R) -> tuple:
        raise self._no_split()

    def _by_rate(self) -> "_Model":
        raise self._no_split()

    def causes(self, members) -> List[Tuple[tuple, float]]:
        """The independent causes the shocks are, by thinning.

        Parameters
        ----------
        members : sequence of hashable
            The group's members, in its order.

        Returns
        -------
        list of (tuple, float)
            Each cause, as the members it fails (in the group's order)
            and the rate it strikes at: every set of members a shock can
            fail exactly, smaller sets first; those of rate 0 left out.
        """
        from .shocks import causes

        return causes(tuple(members), self.rate, self.p, self.lethal_rate)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Shocks) and (
            other.rate,
            other.p,
            other.lethal_rate,
        ) == (self.rate, self.p, self.lethal_rate)

    def __hash__(self) -> int:
        return hash(("Shocks", self.rate, self.p, self.lethal_rate))

    def __repr__(self) -> str:
        lethal = (
            f", lethal_rate={self.lethal_rate}" if self.lethal_rate else ""
        )
        return f"Shocks(rate={self.rate}, p={self.p}{lethal})"


def parameters(model) -> Dict[str, float]:
    """A common-cause model's parameters by name: a ``BetaFactor``'s
    ``beta``, an ``MGL`` model's letters (``beta``, ``gamma``, ``delta``,
    ...), an ``AlphaFactor`` model's ``alpha_2``, ..., ``alpha_m``
    (``alpha_1`` being the remainder), a ``Shocks`` model's ``rate``, ``p``
    and ``lethal_rate``."""
    if isinstance(model, Shocks):
        return {
            "rate": model.rate,
            "p": model.p,
            "lethal_rate": model.lethal_rate,
        }
    if isinstance(model, BetaFactor):
        return {"beta": model.beta}
    if isinstance(model, AlphaFactor):
        return {
            f"alpha_{k}": value for k, value in enumerate(model.alphas[1:], 2)
        }
    return {
        LETTERS[j] if j < len(LETTERS) else f"letter{j + 1}": value
        for j, value in enumerate(model.letters)
    }


def parameter_bounds(model, name: str) -> Tuple[float, float]:
    """The range of a common-cause model's parameter ``name`` (see
    ``parameters``): ``[0, 1]`` for a fraction or a probability, 0 and up
    for a ``Shocks`` model's rates."""
    if isinstance(model, Shocks) and name != "p":
        return (0.0, float("inf"))
    return (0.0, 1.0)


def with_parameters(model, values: Dict[str, float]) -> "_Model":
    """``model`` with the parameters ``values`` names changed (see
    ``parameters``), its basis kept: a ``ValueError`` for one outside
    its range (``parameter_bounds``), a name it does not have, or alpha
    factors summing past 1."""
    current = parameters(model)
    unknown = [name for name in values if name not in current]
    if unknown:
        raise ValueError(
            f"{sorted(unknown)} are not parameters of {model!r}, whose "
            f"parameters are {list(current)}."
        )
    current.update({name: float(v) for name, v in values.items()})
    if isinstance(model, Shocks):
        return Shocks(**current)
    if isinstance(model, BetaFactor):
        return BetaFactor(current["beta"], basis=model.basis)
    if isinstance(model, AlphaFactor):
        rest = list(current.values())
        first = 1.0 - sum(rest)
        if first < -1e-12:
            raise ValueError(
                f"{list(current)} must sum to at most 1 (alpha_1 is the "
                f"remainder), got {rest}, which sum to {sum(rest):.4g}."
            )
        return AlphaFactor(
            [max(first, 0.0), *rest],
            testing=model.testing,
            basis=model.basis,
            shocks=model.shocks,
        )
    return MGL(*current.values(), basis=model.basis, shocks=model.shocks)


def validity_warning(group: "CCFGroup", Q: float) -> None:
    """Warn that ``group``'s probability split is used at a probability of
    failing ``Q`` beyond ``VALIDITY``, and name the rate-based model to
    use over a lifetime."""
    import warnings

    from repyability.utils.wrappers import outside_level

    model = group.model
    rate = model._by_rate()
    warnings.warn(
        f"Common-cause group {list(group.members)} ({model!r}) splits "
        "each member's probability of failing (basis='probability', the "
        f"default): its members' probability of failing reaches Q = "
        f"{Q:.3g} at the times evaluated, beyond the {VALIDITY} that split "
        "is meant for. It is a rare-event model: about 3.5% off a "
        "rate-based split at Q = 0.1 and further beyond, and from about "
        "Q = 0.5 it makes a redundant group more reliable than an "
        "independent one. Over a lifetime (Q past 0.1, an MTTF, a "
        f"simulation), split the failure rate: {rate!r}.",
        UserWarning,
        # Point at the first caller outside the package.
        stacklevel=outside_level(),
    )


class CCFGroup:
    """A common-cause group: member nodes coupled by a shared failure cause.

    Pass groups to [`NonRepairableRBD`][repyability.NonRepairableRBD] as
    ``ccf_groups=[...]``. At each time the RBD takes the members' failure
    probability ``Q`` (``1 - sf(t)``, or for the RBD's ``ff`` their model's
    own ``ff(t)``, which keeps a small one's precision), splits it with the
    model's ``decompose`` into independent failures and mutually exclusive
    shocks,
    and computes the exact system reliability by conditioning on every
    group's shock outcome. The groups enter the RBD's ``sf`` and ``ff``
    and the methods built on them (``sf`` raises ``NotImplementedError``
    if a member is forced through ``working_nodes``/``broken_nodes``).
    A model that splits the failure *probability* (the default) is meant
    for a small ``Q``: the RBD warns, once per group, when a member's
    ``Q`` passes ``VALIDITY`` (0.1), and its exact ``mean`` refuses the
    group, while its Monte-Carlo ``random`` and ``mean(method="simulate")``
    leave the group out. A model that splits the failure *rate*
    (``basis="rate"``) holds over the whole life: the exact ``mean``
    includes the group, and the simulations draw its shared shocks. The
    RBD's importance measures condition a member on its state through the
    shock outcomes, its parameter sensitivity and uncertainty take a
    group's members together (with the model's own parameters), and its
    redundancy allocation lets a ``BetaFactor`` member's copies join the
    group; its condition-based methods raise ``NotImplementedError``.

    Parameters
    ----------
    members : collection of node names
        The RBD nodes that share the common cause (at least two, distinct).
        Standard CCF theory is for *symmetric* groups, so the members must
        carry identical component models.
    model : BetaFactor, MGL or AlphaFactor
        The common-cause model coupling the members. An
        [`MGL`][repyability.MGL] model fixes the group size (``m - 1``
        letters for ``m`` members), as an
        [`AlphaFactor`][repyability.AlphaFactor] model does (``m`` alpha
        factors).

    Raises
    ------
    ValueError
        If there are fewer than two members, a member is listed twice,
        ``model`` is not a ``BetaFactor``, ``MGL`` or ``AlphaFactor``, or
        an ``MGL`` or ``AlphaFactor`` model's group size differs from the
        number of members.

    Notes
    -----
    The RBD validates the groups when it is built. It rejects a member that
    is not a component node of the RBD (an unknown node, the input or
    output node, or a repeated node), a node in more than one group, and a
    group whose members carry different models (compared through their
    serialised form; members that cannot be serialised are not compared).

    Examples
    --------
    Two filters in parallel, each failing with probability 0.1, where 10%
    of their failures come from a shared cause:

    >>> from surpyval import FixedEventProbability
    >>> from repyability import BetaFactor, CCFGroup, NonRepairableRBD
    >>> edges = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    >>> nodes = {n: FixedEventProbability.from_params(0.1) for n in "ab"}
    >>> round(NonRepairableRBD(edges, nodes).sf(), 4)  # independent
    0.99
    >>> group = CCFGroup(["a", "b"], BetaFactor(0.1))
    >>> rbd = NonRepairableRBD(edges, nodes, ccf_groups=[group])
    >>> round(rbd.sf(), 4)  # (1 - 0.01) * (1 - 0.09 ** 2)
    0.982
    """

    def __init__(self, members: Collection[Hashable], model: Any):
        if isinstance(members, (str, bytes)) or not isinstance(
            members, Collection
        ):
            raise ValueError(
                "CCF group members must be a collection of node names, "
                f"not one name: got {members!r}."
            )
        members = tuple(members)
        if len(members) < 2:
            raise ValueError(
                f"A CCF group needs at least 2 members, got {len(members)}."
            )
        if len(set(members)) != len(members):
            raise ValueError(
                f"CCF group members must be distinct, got {list(members)}."
            )
        if not isinstance(model, _Model):
            raise ValueError(
                "CCFGroup model must be a BetaFactor, MGL, AlphaFactor or "
                "Shocks, "
                f"got {model!r}."
            )
        required = model.required_group_size()
        if required is not None and required != len(members):
            raise ValueError(
                f"{type(model).__name__} describes a group of {required} "
                f"members, but this group has {len(members)}."
            )
        self.members = members
        self.model = model

    def __repr__(self) -> str:
        return f"CCFGroup(members={list(self.members)}, model={self.model!r})"


def as_groups(groups) -> list:
    """A diagram's ``ccf_groups`` as a list: none for None, and one for a
    single ``CCFGroup``; else the groups given, which the diagram
    checks."""
    if groups is None:
        return []
    if isinstance(groups, CCFGroup):
        return [groups]
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Collection):
        raise ValueError(
            "ccf_groups must be a CCFGroup or a list of them, got "
            f"{groups!r}."
        )
    return list(groups)


def checked_groups(
    groups, check_member, saved, unlike, noun="Node", shocks=False
) -> list:
    """The common-cause ``groups``, checked as every diagram and tree
    checks them: each a ``CCFGroup``, each member passing
    ``check_member(member, group)`` (which raises for one that cannot be in
    a group) and in one group at
    most, and a group's members alike as ``saved`` saves them (the models
    assume a symmetric group); a group whose members cannot be saved is
    not compared. ``unlike(group)`` is the message for one that is not
    symmetric."""
    from ._model_utils import SAVE_ERRORS

    seen: set = set()
    for group in groups:
        if not isinstance(group, CCFGroup):
            raise ValueError(
                "ccf_groups must contain CCFGroup instances, got "
                f"{type(group).__name__}."
            )
        if isinstance(group.model, Shocks) and not shocks:
            raise ValueError(
                f"{group!r}: shocks at a rate of their own are taken by a "
                "NonRepairableRBD, which writes their causes into its "
                "structure, and by a RepairableRBD, not here. "
                "For a shock that fails every member, add an event or a "
                "node in series with them."
            )
        for member in group.members:
            check_member(member, group)
            if member in seen:
                raise ValueError(
                    f"{noun} {member!r} appears in more than one CCF group."
                )
            seen.add(member)
        m = len(group.members)
        if isinstance(group.model, _SpecificSets) and m > MAX_TOLD_APART:
            raise ValueError(
                f"{group!r}: {type(group.model).__name__} has a cause for "
                f"each set of the members, {2**m - m - 1:,} of them here, so "
                f"it takes up to {MAX_TOLD_APART} members, got {m}. A "
                "BetaFactor, whose one shared cause fails the whole group, "
                "takes any number."
            )
        if isinstance(group.model, Shocks):
            # Shocks add to the members' own lives, which may differ.
            if m > MAX_SHOCKED:
                raise ValueError(
                    f"{group!r}: a shock process has a cause for each set "
                    f"of its members, so it takes up to {MAX_SHOCKED}, "
                    f"got {m}."
                )
            continue
        try:
            forms = [saved(member) for member in group.members]
        except SAVE_ERRORS:
            continue
        if any(form != forms[0] for form in forms[1:]):
            raise ValueError(unlike(group))
    return list(groups)


def shock_outcomes(groups, base_probabilities, base_failures, check=None):
    """Every combination of the common-cause ``groups``' mutually exclusive
    shock outcomes: for each, its probability, the nodes' probabilities of
    working given it (``base_probabilities`` with the members' changed), and
    of failing (from ``base_failures``, each node's own ``ff``, so that a
    small one keeps its precision; None without it). Given an outcome, the
    nodes are independent. ``check(index, group, Q)`` sees each group's
    members' probability of failing (the RBD warns past ``VALIDITY``).
    The exact values condition on the groups module by module instead (see
    ``_ccf_modules``), and must agree with the sum over these, which the
    capacity distribution and the redundancy allocations still take."""

    # Each group's mutually-exclusive shock outcomes: (weight, {member:
    # reliability}, {member: unreliability}) for every subset that can
    # fail together plus the no-shock case, from the model's
    # decomposition of Q(t) (taken from a representative member, since
    # groups are symmetric).
    group_outcomes = []
    for index, group in enumerate(groups):
        first = group.members[0]
        R = np.atleast_1d(np.asarray(base_probabilities[first], float))
        Q = (
            1.0 - np.atleast_1d(base_probabilities[first])
            if base_failures is None
            else np.atleast_1d(np.asarray(base_failures[first], float))
        )
        if check is not None:
            check(index, group, Q)
        q_independent, r_independent, shocks = group.model._split(
            group.members, Q, R
        )
        outcomes = []
        total_shock = np.zeros_like(Q)
        for subset, prob in shocks:
            total_shock = total_shock + prob
            outcomes.append(
                (
                    prob,
                    {
                        member: (
                            np.zeros_like(Q)
                            if member in subset
                            else r_independent
                        )
                        for member in group.members
                    },
                    {
                        member: (
                            np.ones_like(Q)
                            if member in subset
                            else q_independent
                        )
                        for member in group.members
                    },
                )
            )
        # No common-cause shock: every member fails only independently.
        # With independent causes (by rate, or as basic events), no
        # cause has struck: its own probability keeps its precision
        # where one less the shocks' would not.
        outcomes.append(
            (
                (
                    group.model._no_shock(group.members, Q, R)
                    if group.model.shocks == "independent"
                    else 1.0 - total_shock
                ),
                {member: r_independent for member in group.members},
                {member: q_independent for member in group.members},
            )
        )
        group_outcomes.append(outcomes)

    for combo in product(*group_outcomes):
        node_probabilities = dict(base_probabilities)
        node_failures = None if base_failures is None else dict(base_failures)
        weight: Any = 1.0
        for outcome_weight, member_probs, member_fails in combo:
            weight = weight * outcome_weight
            node_probabilities.update(member_probs)
            if node_failures is not None:
                node_failures.update(member_fails)
        yield weight, node_probabilities, node_failures
