"""A component given as a Markov chain: its states, the rates between
them, and the states it works in (or each state's capacity).

Some components are not a life and a repair: a unit with a degraded
state it can be restored from, a failure that is detected or not, a pump
that stands by and runs. Their states and the rates between them are a
continuous-time Markov chain (IEC 61165). Its states, its long run and
its probabilities over time are ``_markov_chain``'s, as a whole system's
are (``MarkovModel``); here is what a component of a diagram is besides.
"""

from dataclasses import replace
from typing import Any, Dict, Hashable, List, Tuple

import numpy as np

from repyability.utils.checks import seed as check_seed
from repyability.utils.deprecation import refuse_removed_names
from repyability.utils.wrappers import numpy_seed

from . import routes
from ._markov_chain import MarkovChain, names, reached, stays


class _Life:
    """A lifetime's ``ff`` and ``sf`` and its median, as the inversion
    of a diagram's life takes them (``qf``)."""

    def __init__(self, component, invert):
        self.ff, self.sf = component.ff, component.sf
        self._invert = invert

    def time_to_reliability(self, reliability: float) -> float:
        return float(self._invert(lambda t: float(self.sf(t)), reliability))


#: The analyses of a lifetime alone, and of a repairable component alone, as
#: their refusals name them.
_OF_A_LIFE = {
    "sf": "reliability (sf)",
    "ff": "unreliability (ff)",
    "df": "density (df)",
    "hf": "hazard rate (hf)",
    "Hf": "cumulative hazard (Hf)",
    "mean": "mean lifetime",
    "qf": "quantiles (qf)",
    "random": "lifetimes to draw (random)",
}
_LONG_RUN = {
    "mean_availability": "long-run availability",
    "mean_unavailability": "long-run unavailability",
    "failure_frequency": "long-run failure frequency",
}


@refuse_removed_names
class MarkovComponent(MarkovChain):
    """A component whose states and the rates between them are known: a
    continuous-time Markov chain.

    The component is in one of its ``states`` at a time, and moves from
    one to another at the constant rates of ``rates``. It works in the
    states of ``up`` (or, with ``capacity``, in those with a capacity
    above 0) and is failed in the others. A unit that degrades, is
    restored from its degraded state or fails from it, and is repaired
    from failure, has three states.

    A component with a way back from its failed states is repairable: it
    is a component of a
    [`RepairableRBD`][repyability.RepairableRBD], given as it is (not in
    a spec dict: its restorations are its own transitions), independent
    of the diagram's other components. One with no way back has a
    lifetime, the time until it first fails: it is a node of a
    [`NonRepairableRBD`][repyability.NonRepairableRBD], or the
    ``"reliability"`` of a repairable component's spec, as any model of
    a life is.

    Parameters
    ----------
    states : sequence of hashable
        The states' names, each once.
    rates : dict
        The rate of each transition, ``{(from, to): rate}``: a positive
        number, in events per unit of the diagram's time. A transition
        not given never happens.
    up : collection of hashable, optional
        The states the component works in. Give this or ``capacity``.
    capacity : dict, optional
        Each state's capacity, ``{state: level}``, at least 0 (``inf``
        for no limit): the component works in the states with a capacity
        above 0, and a diagram's capacity analyses take each state's
        level.
    start : hashable or dict, optional
        The state at time 0, or its distribution ``{state: probability}``
        (summing to 1). By default the first state.

    Attributes
    ----------
    states : tuple
        The states, in the order given.
    rates : dict
        The transitions' rates, as floats.
    up : tuple
        The states the component works in, in the states' order.
    capacity : dict or None
        Each state's capacity, if given.
    start : dict
        The distribution of the state at 0, over the states it may be.
    repairable : bool
        Whether a failed state has a way back to a working one.

    Raises
    ------
    TypeError
        If a rate, a capacity or a probability is not a number.
    ValueError
        If a state is named twice, a transition, ``up``, ``capacity`` or
        ``start`` names a state not in ``states``, a rate is not positive
        and finite, a state is never reached from the start, a state
        never reaches a failed one, or the chain's long run depends on
        where it goes (it has more than one set of states it cannot
        leave).

    Examples
    --------
    A unit that degrades at 0.01 a time unit, is restored from its
    degraded state at 0.2 or fails from it at 0.05, and is repaired from
    failure at 0.5:

    >>> from repyability import MarkovComponent
    >>> unit = MarkovComponent(
    ...     ["working", "degraded", "failed"],
    ...     {
    ...         ("working", "degraded"): 0.01,
    ...         ("degraded", "working"): 0.2,
    ...         ("degraded", "failed"): 0.05,
    ...         ("failed", "working"): 0.5,
    ...     },
    ...     up=["working", "degraded"],
    ... )
    >>> round(unit.mean_availability(), 6)
    0.996169
    >>> round(unit.failure_frequency(), 6)
    0.001916
    """

    def __init__(
        self,
        states,
        rates,
        up=None,
        capacity=None,
        start=None,
    ):
        super().__init__(states, rates, up, capacity, start)
        if not self.up or len(self.up) == len(self.states):
            raise ValueError(
                "A Markov component needs a state it works in and a "
                "state it is failed in; it works in "
                f"{names(self.up) or 'none'} of {names(self.states)}."
            )
        moves = self._between > 0.0
        lost = ~reached(moves, self._start > 0.0)
        if lost.any():
            raise ValueError(
                f"The state(s) {self._named(lost)} are never reached from "
                f"the start ({names(self.start)}): give the transitions "
                "into them, or leave them out."
            )
        down = self._up == 0.0
        safe = ~reached(moves.T, down)
        if safe.any():
            raise ValueError(
                f"From the state(s) {self._named(safe)} the component never "
                "reaches a failed state: give the transitions by which "
                "it fails."
            )
        #: Whether a failed state has a way back to a working one.
        self.repairable = bool(moves[down][:, ~down].any())
        # A lifetime's failed states are where it ends.
        self._set_chain(
            self._between
            if self.repairable
            else np.where(down[:, None], 0.0, self._between)
        )
        if self.repairable and len(self._run.sets) > 1:
            sets = "; ".join(
                self._named(members) for members in self._run.sets
            )
            raise ValueError(
                "The chain has more than one set of states it cannot "
                f"leave ({sets}), so its long-run values would depend "
                "on which it reaches: give the transitions between "
                "them, or model each as a component."
            )

    def __repr__(self) -> str:
        kind = "repairable" if self.repairable else "a lifetime"
        return (
            f"MarkovComponent({len(self.states)} states, "
            f"{len(self.rates)} transitions, up in {names(self.up)}; "
            f"{kind})"
        )

    #: As a RepairableRBD's component: it is its own model, and its
    #: restorations are its own transitions.
    time_to_replace = None

    @property
    def reliability(self) -> "MarkovComponent":
        """The component itself: as a ``RepairableRBD``'s component it
        is its own model."""
        return self

    @property
    def capacities(self) -> Tuple[float, ...]:
        """The capacity of each state it works in, in the states'
        order (as a ``DegradingNode``'s stages')."""
        levels = self._levels
        return tuple(float(levels[i]) for i in np.flatnonzero(self._up))

    def stage_fractions(self) -> np.ndarray:
        """The share of its working time that the component spends in each
        state it works in: in the long run, and for a lifetime, which a
        repair starts again, from its start to its failure."""
        spent = self._steady if self.repairable else self._run.spent
        working = spent[self._up > 0.0]
        return working / working.sum()

    def stage_probabilities(self, x) -> np.ndarray:
        """The probability of each state it works in at the time(s) ``x``
        (0 for one before 0): one row for each, in the states' order (as a
        ``DegradingNode``'s stages; one value each for a scalar ``x``).

        Parameters
        ----------
        x : float or array_like
            The time(s).
        """
        rows = self._probabilities(np.maximum(x, 0.0))[:, self._up > 0.0].T
        return rows[:, 0] if np.ndim(x) == 0 else rows

    def capacity_distribution(self, x):
        """The distribution of the component's capacity at the times
        ``x``: the capacity of the state it is in (1 in a working state
        and 0 in a failed one, without ``capacity``).

        Parameters
        ----------
        x : float or array_like
            The time(s), at least 0.

        Returns
        -------
        CapacityDistribution
            The capacities it can have (equal ones merged) and their
            probabilities: one per level for a scalar ``x``, and one row
            per level and one column per time for an array.
        """
        from .capacity import merged
        from .results import CapacityDistribution

        scalar = np.ndim(x) == 0
        levels, probabilities = merged(
            self._levels, self._probabilities(np.atleast_1d(x)).T
        )
        return CapacityDistribution(
            levels, probabilities[:, 0] if scalar else probabilities
        )

    def state_probabilities(self, x) -> Dict[Hashable, np.ndarray]:
        """The probability of each state at the times ``x``.

        Parameters
        ----------
        x : array_like
            Times, at least 0.

        Returns
        -------
        dict
            Each state's probability at each time, an array of ``x``'s
            shape. A lifetime's failed states are where it ends: it
            stays in the one it fails into.
        """
        shape = np.shape(x)
        values = self._probabilities(x)
        return {
            state: values[:, i].reshape(shape)
            for i, state in enumerate(self.states)
        }

    def steady_state(self) -> Dict[Hashable, float]:
        """The long-run probability of each state: the fraction of time
        a repairable component spends in it; for a lifetime, the
        probability of each failed state being the one it fails into."""
        return {s: float(p) for s, p in zip(self.states, self._steady)}

    def _require_repairable(self, method: str) -> None:
        if not self.repairable:
            raise NotImplementedError(
                f"This Markov component has no {_LONG_RUN[method]}: "
                "no failed state "
                "has a way back to a working one, so it has a lifetime "
                "(sf, ff, mean, random). Give the transitions that "
                "restore it, or use it as a life (a NonRepairableRBD's "
                "node, or the 'reliability' of a repairable component's "
                "spec)."
            )

    def _require_lifetime(self, method: str) -> None:
        if self.repairable:
            back = [
                move
                for move in self.rates
                if move[0] not in self.up and move[1] in self.up
            ]
            raise NotImplementedError(
                f"This Markov component has no {_OF_A_LIFE[method]}: it is "
                "restored from its failed states (the transition(s) "
                f"{names(back)}"
                "), so it fails and works again and has no one lifetime. "
                "Give it as a component of a RepairableRBD (and ask for "
                "point_availability or mean_availability), or leave out "
                "the transitions back for the time to its first failure."
            )

    def point_availability(self, x) -> np.ndarray:
        """The probability that the component works at the times ``x``
        (for a lifetime, its reliability).
        Parameters
        ----------
        x : array_like
            Times, at least 0.
        """
        shape = np.shape(x)
        return np.clip(self._probabilities(x) @ self._up, 0.0, 1.0).reshape(
            shape
        )

    def point_unavailability(self, x) -> np.ndarray:
        """The probability that the component is failed at the times
        ``x``, summed over its failed states (so that a small one keeps
        its precision).
        Parameters
        ----------
        x : array_like
            Times, at least 0.
        """
        shape = np.shape(x)
        return np.clip(self._probabilities(x) @ self._down, 0.0, 1.0).reshape(
            shape
        )

    def mean_availability(self) -> float:
        """The long-run fraction of time a repairable component works."""
        self._require_repairable("mean_availability")
        return float(self._steady @ self._up)

    def mean_unavailability(self) -> float:
        """The long-run fraction of time a repairable component is
        failed, summed over its failed states."""
        self._require_repairable("mean_unavailability")
        return float(self._steady @ self._down)

    def failure_frequency(self) -> float:
        """A repairable component's long-run failures per unit time: its
        moves from a working state to a failed one."""
        self._require_repairable("failure_frequency")
        return float(self._steady @ self._failures)

    # From a state it is in now (a ``NodeState``'s ``state``).

    def _placed(self, node, now) -> Any:
        """The ``NodeState`` ``now`` of this component, node ``node`` of a
        diagram, checked: its ``alive`` as the state it names is, or as it
        is given if it names none (its own start, or its long run)."""
        if now.state is None:
            if now.new or now.stationary:
                return now
            raise NotImplementedError(
                f"Component {node!r} is a Markov component, whose condition "
                "is the state it is in, not an age or a repair under way: "
                "give NodeState(state=...), one of "
                f"{names(self.states)}, or leave it out (its own start)."
            )
        self._known(now.state, f"The state of component {node!r}")
        works = now.state in self.up
        if works and not now.alive:
            raise ValueError(
                f"Component {node!r} works in its state {now.state!r}: "
                "leave alive out, or name the state it is failed in (one of "
                f"{names(s for s in self.states if s not in self.up)})."
            )
        return replace(now, alive=works)

    def _starting(self, now) -> np.ndarray:
        """The probability of each state at 0: its own ``start``'s, its long
        run's, or for sure the one that the ``NodeState`` ``now`` names."""
        if now is not None and now.stationary:
            return self._steady
        if now is None or now.state is None:
            return self._start
        return np.array([float(s == now.state) for s in self.states])

    # What a diagram asks of it besides (repairable components only).

    @property
    def _failing(self) -> np.ndarray:
        """The rate of each move that is a failure, 0 for the others."""
        return self._between * np.outer(self._up, self._down)

    def _discounted_shares(self, rate: float) -> np.ndarray:
        """The share of time in each state for ever from its start, each
        moment ``s`` of it counted for ``exp(-rate * s)``: the long run at
        a rate of 0, else ``rate`` times the time in it before the chain is
        ended, at ``rate``, wherever it is (one linear system)."""
        if rate == 0.0:
            return self._steady
        ending = np.full(len(self.states), rate)
        return rate * (self._start @ stays(self._between, ending))

    # A lifetime, as a model of a life.

    def sf(self, x, *args, **kwargs):
        """The reliability at the times ``x``: the probability that the
        component has not yet failed. A lifetime only (no way back from
        the failed states).
        Parameters
        ----------
        x : array_like
            Times, at least 0.
        """
        self._require_lifetime("sf")
        return self.point_availability(x)

    def ff(self, x, *args, **kwargs):
        """The probability of having failed by the times ``x``, summed
        over the failed states.
        Parameters
        ----------
        x : array_like
            Times, at least 0.
        """
        self._require_lifetime("ff")
        return self.point_unavailability(x)

    def df(self, x, *args, **kwargs):
        """The density of the lifetime at the times ``x``: the rate of
        failures from each working state, by its probability.
        Parameters
        ----------
        x : array_like
            Times, at least 0.
        """
        self._require_lifetime("df")
        shape = np.shape(x)
        return np.maximum(
            self._probabilities(x) @ self._failures, 0.0
        ).reshape(shape)

    def hf(self, x, *args, **kwargs):
        """The hazard rate of the lifetime at the times ``x``.
        Parameters
        ----------
        x : array_like
            Times, at least 0.
        """
        self._require_lifetime("hf")
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.df(x) / self.sf(x)

    def Hf(self, x, *args, **kwargs):
        """The cumulative hazard of the lifetime at the times ``x``.
        Parameters
        ----------
        x : array_like
            Times, at least 0.
        """
        self._require_lifetime("Hf")
        with np.errstate(divide="ignore"):
            return -np.log(self.sf(x))

    def mean(self, *args, **kwargs) -> float:
        """The mean lifetime: the expected time in the working states."""
        self._require_lifetime("mean")
        return float(self._run.spent.sum())

    def qf(self, p, *args, **kwargs):
        """The time by which a share ``p`` of units have failed: the
        inverse of ``ff``, for each ``p`` in [0, 1], found as a
        diagram's is
        ([`NonRepairableRBD.qf`][repyability.NonRepairableRBD.qf]). The
        chain's probabilities are accurate to about 1e-13, so a share
        within that of 0 or 1 is not resolved.
        Parameters
        ----------
        p : float or array_like
            The shares failed, each in [0, 1].
        """
        from ._measures import invert_reliability
        from .non_repairable_rbd import _invert_life

        self._require_lifetime("qf")
        given = np.asarray(p, dtype=float)
        shares = np.atleast_1d(given).ravel()
        if not np.all((shares >= 0.0) & (shares <= 1.0)):
            raise ValueError(
                "qf takes shares failed in [0, 1] (a probability of "
                f"failing by the time); got {p!r}."
            )
        out = np.empty_like(shares)
        at_start = float(self.ff(0.0))
        out[shares <= at_start] = 0.0
        out[shares == 1.0] = np.inf
        todo = (shares > at_start) & (shares < 1.0)
        if np.any(todo):
            out[todo] = _invert_life(
                _Life(self, invert_reliability), shares[todo], {}
            )
        return float(out[0]) if given.ndim == 0 else out.reshape(given.shape)

    def random(self, size, seed=None) -> np.ndarray:
        """Draw lifetimes: each a walk through the states from the
        start, an exponential time in each, until a failed one.

        Parameters
        ----------
        size : int
            The number of lifetimes to draw.
        seed : int or None, optional
            If given, numpy's global RNG is seeded for the draw and its
            previous state restored afterwards. By default None.

        Returns
        -------
        numpy.ndarray
            The lifetimes, of shape ``size``.
        """
        self._require_lifetime("random")
        check_seed(seed)
        shape = (size,) if np.ndim(size) == 0 else tuple(size)
        count = int(np.prod(shape))
        out = -np.diag(self._generator)
        with np.errstate(divide="ignore", invalid="ignore"):
            jumps = np.cumsum(
                (self._generator - np.diag(np.diag(self._generator)))
                / out[:, None],
                axis=1,
            )
        with numpy_seed(seed):
            state = np.searchsorted(
                np.cumsum(self._start), np.random.random(count), side="right"
            ).clip(max=len(self.states) - 1)
            time = np.zeros(count)
            alive = np.flatnonzero(self._up[state] > 0.0)
            while alive.size:
                here = state[alive]
                time[alive] += np.random.exponential(1.0 / out[here])
                u = np.random.random(alive.size)
                state[alive] = ((u[:, None] >= jumps[here]).sum(axis=1)).clip(
                    max=len(self.states) - 1
                )
                alive = alive[self._up[state[alive]] > 0.0]
        return time.reshape(shape)

    def analysis_routes(self) -> routes.AnalysisRoutes:
        """How each analysis of this component is worked out, found without
        running it. A component with a way back from its failed states has
        no lifetime, and one with none has no long run: what asks for the
        other is refused.

        Returns
        -------
        AnalysisRoutes
            An [`AnalysisRoute`][repyability.AnalysisRoute] for each public
            analysis, by method name.

        Examples
        --------
        >>> from repyability import MarkovComponent
        >>> unit = MarkovComponent(
        ...     ["up", "down"],
        ...     {("up", "down"): 0.01, ("down", "up"): 0.5},
        ...     up=["up"],
        ... )
        >>> routes = unit.analysis_routes()
        >>> routes["mean_availability"].route, routes["mean"].route
        ('exact', 'refused')
        """
        over_time = routes.AnalysisRoute(
            routes.EXACT,
            "The chain's matrix exponential, by doubling the time (to "
            "about 1e-13 of each value).",
        )
        solved = routes.AnalysisRoute(
            routes.EXACT, "The chain's own equations, solved directly."
        )
        out = dict.fromkeys(
            (
                "state_probabilities",
                "stage_probabilities",
                "capacity_distribution",
                "point_availability",
                "point_unavailability",
                *_OF_A_LIFE,
            ),
            over_time,
        )
        out.update(
            dict.fromkeys(
                ("steady_state", "stage_fractions", "mean", *_LONG_RUN),
                solved,
            )
        )
        out["qf"] = routes.AnalysisRoute(
            routes.NUMERICAL, "The inverse of ff, by a search."
        )
        out["random"] = routes.AnalysisRoute(
            routes.SIMULATED,
            "Walks through the states, seeded or from numpy's global RNG.",
        )
        for methods, require in (
            (_OF_A_LIFE, self._require_lifetime),
            (_LONG_RUN, self._require_repairable),
        ):
            for method in methods:
                refusal = routes.refusal(lambda: require(method))
                if refusal:
                    out[method] = routes.refused(refusal)
        return routes.AnalysisRoutes(out)

    # Its rates as levers, and saving.

    def rate_names(self) -> List[str]:
        """The name of each transition's rate as a lever and an
        uncertain parameter, in the order of ``rates``:
        ``"rate:<from>-><to>"``."""
        return [f"rate:{source}->{target}" for source, target in self.rates]

    def to_dict(self) -> Dict[str, Any]:
        """The component as plain data (ready for ``json.dumps`` when its
        states' names are text or numbers), which ``from_dict`` reads."""
        return self._as_data()

    @classmethod
    def from_dict(cls, data: dict) -> "MarkovComponent":
        """The component ``to_dict`` wrote.
        Parameters
        ----------
        data : dict
            What ``to_dict`` returned (as read back from JSON, too).
        """
        return cls(**cls._from_data(data))
