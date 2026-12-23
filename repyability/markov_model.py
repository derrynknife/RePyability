"""A whole system given as one Markov model: its states, the rates between
them, and those it is up in.

Some systems are not a diagram of components that fail and are repaired on
their own: a pair whose second unit is only repaired once both have failed,
a controller that recovers from a fault nine times in ten, a plant run at
half load after a trip. What is known of them is the states the system can
be in and the rates it moves between them at: a continuous-time Markov
chain, as IEC 61165 has engineers draw it.

The chain is ``rbd/_markov_chain.py``'s, which one component of a diagram
shares (``MarkovComponent``). Here is what is asked of a whole system: what a
``RepairableRBD`` gives, under the same names.
"""

import json
import math
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Hashable,
    Iterable,
    List,
    Optional,
    Tuple,
)

import numpy as np

from repyability._version import __version__
from repyability.rbd import _markov_chain, routes
from repyability.rbd._markov_chain import Gains, MarkovChain, names
from repyability.rbd.routes import AnalysisRoute, AnalysisRoutes, Refused
from repyability.utils.checks import (
    is_number,
    nonnegative_times,
    one_of,
    real_array,
)
from repyability.utils.json_io import read_json, write_json
from repyability.value import _rates

if TYPE_CHECKING:  # pragma: no cover
    from repyability.rbd.results import (
        CapacityDistribution,
        ExpectedVisits,
        Lever,
        MarkovCost,
        TornadoResult,
    )

Move = Tuple[Hashable, Hashable]

#: The most states a model has: following it over time takes products of
#: whole matrices, some seconds at this size.
MAX_STATES = _markov_chain.DOUBLED_STATES

#: What ``parameter_sensitivity`` and ``tornado`` take a rate's effect on.
QUANTITIES = (
    "availability",
    "failure_frequency",
    "cost_rate",
    "mean_time_to_first_failure",
)


def _shaped(values: np.ndarray, given):
    """A row of ``values`` as a float for one number ``given``, else in its
    shape."""
    shape = np.shape(given)
    return float(values[0]) if shape == () else np.reshape(values, shape)


def _mean(shares: np.ndarray, each: np.ndarray) -> np.ndarray:
    """The mean of ``each`` (one a state) by the ``shares`` of the states (a
    row of them for each value): between the least and the most of them,
    which a sum's rounding can pass."""
    return np.clip(shares @ each, each.min(), each.max())


def _over(part: float, frequency: float) -> float:
    """``part`` over a ``frequency``: endless over none, unless nothing."""
    if frequency > 0.0:
        return part / frequency
    return math.inf if part > 0.0 else 0.0


def _costs(costs, name: str, key: str) -> Iterable[Tuple[Any, Any]]:
    """The items of a dict of ``costs``, which ``None`` gives none of."""
    if costs is None:
        return ()
    if not isinstance(costs, dict):
        raise TypeError(
            f"{name} must be a dict of costs, {{{key}: cost}}, got {costs!r}."
        )
    return costs.items()


def _cost(cost, what: str) -> float:
    """A cost as a float, if it is a finite number."""
    if not is_number(cost):
        raise TypeError(f"{what} must be a number, got {cost!r}.")
    if not math.isfinite(cost):
        raise ValueError(f"{what} must be finite, got {cost!r}.")
    return float(cost)


class MarkovModel(MarkovChain):
    """A whole system given as its states and the rates between them: a
    continuous-time Markov chain (IEC 61165), worked out exactly.

    The system is in one of its ``states`` at a time and moves from one to
    another at the constant rates of ``rates``. It is up in the states of
    ``up`` (or, with ``capacity``, in those that deliver something) and down
    in the others. Its results have a
    [`RepairableRBD`][repyability.RepairableRBD]'s names and meanings.

    A state may have no way out (a loss that ends the story), and the
    system may be up in every state. In the long run a chain with more than
    one set of states it cannot leave ends in one of them by chance: its
    long-run values are then averages over which.

    See the guide's [Markov models](../guide/markov-models.md). For one
    component of a diagram, see
    [`MarkovComponent`][repyability.MarkovComponent].

    Parameters
    ----------
    states : sequence of hashable
        The states' names, each once, at most 500.
    rates : dict
        The rate of each transition, ``{(from, to): rate}``: a positive
        number, in events per unit of time. A transition not given never
        happens.
    up : collection of hashable, optional
        The states the system is up in. Give this or ``capacity``.
    capacity : dict, optional
        What the system delivers in each state, ``{state: level}``, at
        least 0 (``inf`` for no limit): it is up in the states with a
        capacity above 0.
    start : hashable or dict, optional
        The state at time 0, or its distribution ``{state: probability}``
        (summing to 1). By default the first state, from which every other
        must then be reached.
    cost_rates : dict, optional
        What each state costs per unit of time in it, ``{state: cost}``
        (keyword only): below 0 for income. A state left out costs nothing.
    move_costs : dict, optional
        What each transition costs when it happens, ``{(from, to): cost}``
        (keyword only): a repair's call-out, a failure's loss. One left out
        costs nothing.

    Attributes
    ----------
    states : tuple
        The states, in the order given.
    rates : dict
        The transitions' rates, as floats.
    up : tuple
        The states the system is up in, in the states' order.
    capacity : dict or None
        Each state's capacity, if given.
    start : dict
        The distribution of the state at 0, over the states it may be.
    cost_rates, move_costs : dict
        The costs given (empty for none).

    Raises
    ------
    TypeError
        If a rate, a capacity, a cost or a probability is not a number.
    ValueError
        If a state is named twice; a transition, ``up``, ``capacity``,
        ``start`` or a cost names a state (or a transition) that is not
        given; a rate is not positive and finite; the system is up in no
        state; or, with no ``start`` given, a state is never reached.
    NotImplementedError
        If it has more than 500 states.

    Examples
    --------
    Two generators, either of which carries the load. Each fails every
    2,000 h on average and takes 200 h to repair, with a repair team each:

    >>> from repyability import MarkovModel
    >>> power = MarkovModel(
    ...     ["both", "one", "none"],
    ...     {
    ...         ("both", "one"): 2 / 2000,
    ...         ("one", "both"): 1 / 200,
    ...         ("one", "none"): 1 / 2000,
    ...         ("none", "one"): 2 / 200,
    ...     },
    ...     up=["both", "one"],
    ... )
    >>> round(power.mean_unavailability(), 6)
    0.008264
    >>> round(power.mean_time_to_first_failure(), 6)
    13000.0
    """

    _kind = "A Markov model"

    def __init__(
        self,
        states,
        rates,
        up=None,
        capacity=None,
        start=None,
        *,
        cost_rates=None,
        move_costs=None,
    ):
        super().__init__(states, rates, up, capacity, start)
        if not self.up:
            raise ValueError(
                "The system is up in none of its states "
                f"({names(self.states)}): name those it is up in, in up or "
                "with a capacity above 0."
            )
        if start is None:
            lost = ~_markov_chain.reached(
                self._between > 0.0, self._start > 0.0
            )
            if lost.any():
                raise ValueError(
                    f"The state(s) {self._named(lost)} are never reached "
                    f"from the first ({self.states[0]!r}): give the "
                    "transitions into them, or leave them out, or say with "
                    "start= where the system starts."
                )
        self.cost_rates: Dict[Hashable, float] = {
            self._known(state, "cost_rates"): _cost(
                cost, f"The cost rate of state {state!r}"
            )
            for state, cost in _costs(cost_rates, "cost_rates", "state")
        }
        self.move_costs: Dict[Move, float] = {}
        for move, cost in _costs(move_costs, "move_costs", "(from, to)"):
            if move not in self.rates:
                raise ValueError(
                    f"move_costs prices the transition {move!r}, which has "
                    "no rate: give its rate in rates, or leave it out."
                )
            self.move_costs[move] = _cost(
                cost, f"The cost of the transition {move!r}"
            )
        self._set_chain(self._between)
        self._first: Any = None

    def _check_size(self) -> None:
        if len(self.states) > MAX_STATES:
            raise NotImplementedError(
                f"A Markov model takes at most {MAX_STATES} states, got "
                f"{len(self.states)}. Merge states that are alike (how many "
                "units are down, not which), or draw the system as a "
                "RepairableRBD of its components, which needs no list of "
                "states."
            )

    def __repr__(self) -> str:
        return (
            f"MarkovModel({len(self.states)} states, {len(self.rates)} "
            f"transitions, up in {names(self.up)})"
        )

    @property
    def _init_args(self) -> Dict[str, Any]:
        return {
            **super()._init_args,
            "cost_rates": self.cost_rates,
            "move_costs": self.move_costs,
        }

    # -- what is asked of its probabilities ------------------------------

    def _means(self, x, each: np.ndarray):
        """The mean of ``each`` (one a state) at the times ``x``."""
        shares = self._probabilities(nonnegative_times(x))
        return _shaped(_mean(shares, each), x)

    def _spent(self, t) -> np.ndarray:
        """The mean time in each state (columns) over each window."""
        return self._follow().integrals(nonnegative_times(t))

    def _mission(self, t, each: np.ndarray):
        """The mean of ``each`` over the windows ``[0, t)``: over one of no
        length, at the start."""
        return _shaped(_mean(self._shares(t), each), t)

    def _shares(self, t) -> np.ndarray:
        """The expected share of each window (rows) in each state."""
        windows = nonnegative_times(t)
        shares = np.tile(self._start, (len(windows), 1))
        long = windows > 0.0
        shares[long] = self._spent(windows[long]) / windows[long][:, None]
        return shares

    # -- its states ------------------------------------------------------

    def state_probabilities(self, x) -> Dict[Hashable, Any]:
        """The probability of each state at the times ``x``.

        Parameters
        ----------
        x : float or array_like
            The time(s), finite and at least 0.

        Returns
        -------
        dict
            Each state's probability: a float for one time, an array of
            ``x``'s shape for several.

        Examples
        --------
        >>> from repyability import MarkovModel
        >>> unit = MarkovModel(
        ...     ["up", "down"],
        ...     {("up", "down"): 0.0001, ("down", "up"): 0.01},
        ...     up=["up"],
        ... )
        >>> round(unit.state_probabilities(100.0)["down"], 6)
        0.006295
        """
        values = self._probabilities(nonnegative_times(x))
        return self._by_state(values, x)

    def _by_state(self, values: np.ndarray, x) -> Dict[Hashable, Any]:
        """``values``' columns, by state, each in ``x``'s shape."""
        return {
            state: _shaped(values[:, i], x)
            for i, state in enumerate(self.states)
        }

    def steady_state(self) -> Dict[Hashable, float]:
        """The long-run probability of each state: the share of time the
        system spends in it; for a state it cannot leave, the probability of
        ending there.

        Returns
        -------
        dict
            Each state's probability.
        """
        return {s: float(p) for s, p in zip(self.states, self._steady)}

    def expected_visits(self, t) -> "ExpectedVisits":
        """How long the system is expected to be in each state over
        ``[0, t)``, how often it enters it, and how often it makes each
        transition.

        Parameters
        ----------
        t : float or array_like
            The windows' lengths, finite and at least 0.

        Returns
        -------
        ExpectedVisits
            The expected time in each state (``time``), the expected number
            of times it is entered after the start (``visits``), and the
            expected number of each transition (``moves``).

        Examples
        --------
        A machine that breaks down every 100 h and takes 4 h to mend, over
        1,000 h:

        >>> from repyability import MarkovModel
        >>> machine = MarkovModel(
        ...     ["runs", "broken"],
        ...     {("runs", "broken"): 1 / 100, ("broken", "runs"): 1 / 4},
        ...     up=["runs"],
        ... )
        >>> year = machine.expected_visits(1000.0)
        >>> round(year.visits["broken"], 4), round(year.time["broken"], 3)
        (9.6169, 38.314)
        """
        from repyability.rbd.results import ExpectedVisits

        spent = self._spent(t)
        moves = {
            (a, b): spent[:, self._index[a]] * rate
            for (a, b), rate in self.rates.items()
        }
        visits = {state: np.zeros(len(spent)) for state in self.states}
        for (_, target), number in moves.items():
            visits[target] = visits[target] + number
        return ExpectedVisits(
            window=_shaped(nonnegative_times(t), t),
            time=self._by_state(spent, t),
            visits={s: _shaped(number, t) for s, number in visits.items()},
            moves={move: _shaped(n, t) for move, n in moves.items()},
        )

    # -- availability ----------------------------------------------------

    def point_availability(self, x):
        """The probability that the system is up at the times ``x``.

        Parameters
        ----------
        x : float or array_like
            The time(s), finite and at least 0.

        Returns
        -------
        float or numpy.ndarray
            The availability at each time.
        """
        return self._means(x, self._up)

    def point_unavailability(self, x):
        """The probability that the system is down at the times ``x``,
        summed over its down states, so that a tiny one keeps its digits.

        Parameters
        ----------
        x : float or array_like
            The time(s), finite and at least 0.

        Returns
        -------
        float or numpy.ndarray
            The unavailability at each time.
        """
        return self._means(x, self._down)

    def mission_availability(self, t):
        """The expected share of ``[0, t)`` that the system is up (at the
        start, for a window of no length).

        Parameters
        ----------
        t : float or array_like
            The windows' lengths, finite and at least 0.

        Returns
        -------
        float or numpy.ndarray
            The mean availability over each window.
        """
        return self._mission(t, self._up)

    def mission_unavailability(self, t):
        """The expected share of ``[0, t)`` that the system is down, summed
        over its down states.

        Parameters
        ----------
        t : float or array_like
            The windows' lengths, finite and at least 0.

        Returns
        -------
        float or numpy.ndarray
            The mean unavailability over each window.
        """
        return self._mission(t, self._down)

    def mean_availability(self) -> float:
        """The long-run share of time the system is up."""
        return float(_mean(self._steady, self._up))

    def mean_unavailability(self) -> float:
        """The long-run share of time the system is down, summed over its
        down states."""
        return float(_mean(self._steady, self._down))

    # -- failures --------------------------------------------------------

    def failure_frequency(self, x):
        """The system's failures per unit of time at the times ``x``: the
        rate of its moves from an up state to a down one.

        Parameters
        ----------
        x : float or array_like
            The time(s), finite and at least 0.

        Returns
        -------
        float or numpy.ndarray
            The frequency at each time.
        """
        return self._means(x, self._failures)

    def expected_failures(self, t):
        """The expected number of times the system fails over ``[0, t)``: of
        its moves from an up state to a down one.

        Parameters
        ----------
        t : float or array_like
            The windows' lengths, finite and at least 0.

        Returns
        -------
        float or numpy.ndarray
            The expected failures over each window.
        """
        return _shaped(self._spent(t) @ self._failures, t)

    def system_failure_frequency(self) -> float:
        """The system's long-run failures per unit of time."""
        return float(self._steady @ self._failures)

    def vesely_rate(self, x=None):
        """The system's rate of failing given that it is up: its failure
        frequency over its availability, at the times ``x`` or, by default,
        in the long run.

        Parameters
        ----------
        x : float or array_like, optional
            The time(s), finite and at least 0; by default None, the long
            run.

        Returns
        -------
        float or numpy.ndarray
            The rate; nan where the system is never up.
        """
        if x is None:
            frequency: Any = self.system_failure_frequency()
            up: Any = self.mean_availability()
        else:
            frequency, up = self.failure_frequency(x), self._means(x, self._up)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.divide(frequency, up)
        return float(rate) if np.ndim(rate) == 0 else rate

    def _one_long_run(self) -> None:
        """Refuse a mean time between events of a chain that may end in one
        set of states or another."""
        ends = [
            members
            for members in self._run.sets
            if self._steady[members].sum() > 0.0
        ]
        if len(ends) > 1:
            sets = "; ".join(self._named(members) for members in ends)
            raise Refused(
                "The system ends in one of several sets of states that it "
                f"cannot leave ({sets}), so it has no one mean time between "
                "failures, up or down: take steady_state for the chance of "
                "each, or start= in one of them."
            )

    def mean_time_between_failures(self) -> float:
        """The long-run mean time between two failures of the system:
        infinite if it does not go on failing."""
        self._one_long_run()
        return _over(1.0, self.system_failure_frequency())

    def mean_up_time(self) -> float:
        """The long-run mean time the system is up between two times down:
        infinite if it stays up, 0 if it stays down."""
        self._one_long_run()
        return _over(self.mean_availability(), self.system_failure_frequency())

    def mean_down_time(self) -> float:
        """The long-run mean time the system is down: infinite if it stays
        down, 0 if it stays up."""
        self._one_long_run()
        return _over(
            self.mean_unavailability(), self.system_failure_frequency()
        )

    # -- the first failure -----------------------------------------------

    def _to_failure(self):
        """The chain followed until it first fails: its down states are
        where it ends."""
        if self._first is None:
            rates = np.where(self._up[:, None] > 0.0, self._between, 0.0)
            self._first = _markov_chain.followed_from(rates, self._start)
        return self._first

    def first_failure_sf(self, x):
        """The probability that the system has not failed by the times
        ``x``: that it has been up throughout. (Down at the start, it has
        failed at 0.)

        Parameters
        ----------
        x : float or array_like
            The time(s), finite and at least 0.

        Returns
        -------
        float or numpy.ndarray
            The reliability to the first failure at each time.
        """
        values = self._to_failure().values(nonnegative_times(x))
        return _shaped(_mean(values, self._up), x)

    def first_failure_ff(self, x):
        """The probability that the system has failed by the times ``x``,
        summed over the states it first fails into, so that a tiny one (a
        flight computer's 1e-9 an hour) keeps its digits.

        Parameters
        ----------
        x : float or array_like
            The time(s), finite and at least 0.

        Returns
        -------
        float or numpy.ndarray
            The probability at each time, one less ``first_failure_sf``.
        """
        values = self._to_failure().values(nonnegative_times(x))
        return _shaped(_mean(values, self._down), x)

    def mean_time_to_first_failure(self) -> float:
        """The mean time until the system first fails: infinite if it may
        never fail.

        Returns
        -------
        float
            The mean time from the start, 0 for the chance it starts down.
        """
        found = self._before_failure()
        return math.inf if found is None else float(found[0].sum())

    def _before_failure(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The mean time in each state before the first failure, and from
        each until it; None if the system may never fail."""
        return _markov_chain.before_leaving(
            self._between, self._start, self._up > 0.0
        )

    def _sure_failure(self) -> Tuple[np.ndarray, np.ndarray]:
        """``_before_failure``, refused for a system that may never fail."""
        found = self._before_failure()
        if found is None:
            raise Refused(
                "The system may never fail, so its mean time to the first "
                "failure is infinite and no rate moves it: take "
                "first_failure_ff for the chance by a time."
            )
        return found

    # -- capacity --------------------------------------------------------

    def _require_capacity(self) -> None:
        if self.capacity is None:
            raise Refused(
                "This Markov model gives no capacities: give what it "
                "delivers in each state, capacity={state: level}, instead "
                "of up."
            )

    def _capacities(self, probabilities: np.ndarray, x):
        """The distribution of the capacity, from the probability of each
        state (columns) at each time (rows)."""
        from repyability.rbd.capacity import merged
        from repyability.rbd.results import CapacityDistribution

        levels, shares = merged(self._levels, probabilities.T)
        return CapacityDistribution(
            levels, shares[:, 0] if np.ndim(x) == 0 else shares
        )

    def capacity_distribution(self) -> "CapacityDistribution":
        """The long-run distribution of what the system delivers.

        Returns
        -------
        CapacityDistribution
            The levels and the share of time at each, with its mean and the
            share of a demand it meets.
        """
        self._require_capacity()
        return self._capacities(self._steady[None, :], 0.0)

    def point_capacity(self, x) -> "CapacityDistribution":
        """The distribution of what the system delivers at the times
        ``x``.

        Parameters
        ----------
        x : float or array_like
            The time(s), finite and at least 0.

        Returns
        -------
        CapacityDistribution
            The levels and their probabilities: one per level for one time,
            a row per level and a column per time for several.
        """
        self._require_capacity()
        return self._capacities(self._probabilities(nonnegative_times(x)), x)

    def mission_capacity(self, t) -> "CapacityDistribution":
        """The distribution of what the system delivers over ``[0, t)``: the
        expected share of the window at each level.

        Parameters
        ----------
        t : float or array_like
            The windows' lengths, finite and at least 0.

        Returns
        -------
        CapacityDistribution
            The levels and their shares: one per level for one window, a
            row per level and a column per window for several.
        """
        self._require_capacity()
        return self._capacities(self._shares(t), t)

    # -- costs -----------------------------------------------------------

    @property
    def has_costs(self) -> bool:
        """Whether a state or a transition is priced."""
        return bool(self.cost_rates or self.move_costs)

    def _require_costs(self) -> None:
        if not self.has_costs:
            raise Refused(
                "This Markov model has no costs: give cost_rates={state: "
                "cost per unit of time} or move_costs={(from, to): cost}."
            )

    def _priced(self) -> Gains:
        """What each state costs per unit of time, and each transition."""
        size = len(self.states)
        time, moves = np.zeros(size), np.zeros((size, size))
        for state, cost in self.cost_rates.items():
            time[self._index[state]] = cost
        for (source, target), cost in self.move_costs.items():
            moves[self._index[source], self._index[target]] = cost
        return Gains(time, moves)

    def expected_cost_rate(self) -> float:
        """The long-run expected cost per unit of time: each state's cost
        rate by the share of time in it, and each transition's cost by how
        often it happens.

        Returns
        -------
        float
            The cost rate (below 0, an income).

        Raises
        ------
        Refused
            If nothing is priced.
        """
        self._require_costs()
        return float(self._steady @ self._priced().rate(self._between))

    def expected_cost(self, t, *, discount_rate: float = 0.0) -> "MarkovCost":
        """The expected cost of running the system over ``[0, t)`` from its
        start, and its present value with a ``discount_rate``.

        Parameters
        ----------
        t : float or array_like
            The windows' lengths, at least 0: finite, or ``math.inf`` with a
            ``discount_rate``.
        discount_rate : float, optional
            The continuous discount rate per unit of the model's time
            (keyword only), by default 0 (undiscounted): each cost counts
            for ``exp(-discount_rate * s)`` of itself at the time ``s`` it
            falls. For 7% a year with a model in hours, ``math.log(1.07) /
            8760``.

        Returns
        -------
        MarkovCost
            The expected cost (``mean``), and each state's and each
            transition's part of it.

        Raises
        ------
        Refused
            If nothing is priced.
        ValueError
            If a window is endless without a ``discount_rate``.

        Examples
        --------
        A machine that breaks down every 100 h and takes 4 h to mend, at
        500 a repair and 200 an hour down, over 1,000 h and for ever at a
        discount of 0.0001 an hour:

        >>> import math
        >>> from repyability import MarkovModel
        >>> machine = MarkovModel(
        ...     ["runs", "broken"],
        ...     {("runs", "broken"): 1 / 100, ("broken", "runs"): 1 / 4},
        ...     up=["runs"],
        ...     cost_rates={"broken": 200.0},
        ...     move_costs={("runs", "broken"): 500.0},
        ... )
        >>> round(machine.expected_cost(1000.0).mean, 2)
        12471.15
        >>> endless = machine.expected_cost(math.inf, discount_rate=1e-4)
        >>> round(endless.mean, 2)
        124971.16
        """
        from repyability.rbd.results import MarkovCost

        self._require_costs()
        rate = _rates.discount_rate(discount_rate)
        windows = np.atleast_1d(_rates.horizons(t, rate)).ravel()
        _rates.present_horizon(
            windows,
            rate,
            self._longest_stay,
            "the longest mean stay in a state",
        )  # warns of a rate that discounts the costs away
        spent = self._discounted(windows, rate)
        by_state = {
            state: spent[:, self._index[state]] * cost
            for state, cost in self.cost_rates.items()
        }
        by_move = {
            (a, b): spent[:, self._index[a]] * self.rates[(a, b)] * cost
            for (a, b), cost in self.move_costs.items()
        }
        mean = np.zeros(len(windows))
        for part in (*by_state.values(), *by_move.values()):
            mean = mean + part
        return MarkovCost(
            window=_shaped(windows, t),
            mean=_shaped(mean, t),
            by_state={s: _shaped(v, t) for s, v in by_state.items()},
            by_move={move: _shaped(v, t) for move, v in by_move.items()},
            discount_rate=rate,
        )

    def _longest_stay(self) -> List[float]:
        """The longest mean stay in a state it leaves."""
        out = self._between.sum(axis=1)
        return [1.0 / float(out[out > 0.0].min())]

    def _discounted(self, windows: np.ndarray, rate: float) -> np.ndarray:
        """The mean time in each state (columns) over each window, each
        moment ``s`` of it counted for ``exp(-rate * s)``: the time in it
        before the chain is ended, at ``rate``, wherever it is."""
        if rate == 0.0:
            return self._spent(windows)
        size = len(self.states)
        out = np.empty((len(windows), size))
        finite = np.isfinite(windows)
        if finite.any():
            ended = np.zeros((size + 1, size + 1))
            ended[:size, :size] = self._between
            ended[:size, size] = rate
            chain = _markov_chain.followed_from(
                ended, np.append(self._start, 0.0)
            )
            out[finite] = chain.integrals(windows[finite])[:, :size]
        if not finite.all():
            out[~finite] = self._start @ _markov_chain.stays(
                self._between, np.full(size, rate)
            )
        return out

    # -- its rates as levers ---------------------------------------------

    def _counted(self, quantity: str) -> Gains:
        """What the mean of ``quantity`` per unit of time counts: the time
        up, the failures or the costs."""
        size = len(self.states)
        if quantity == "availability":
            return Gains(self._up, np.zeros((size, size)))
        if quantity == "failure_frequency":
            return Gains(np.zeros(size), np.outer(self._up, self._down))
        return self._priced()

    def _asked(self, quantity: str, x, window, option: str) -> None:
        """Refuse a ``quantity`` that is not one, or not over time."""
        one_of(option, quantity, QUANTITIES)
        if x is not None and window is not None:
            raise ValueError(
                "Give x (times) or window (a mission's length), not both."
            )
        if window is not None and not (
            is_number(window) and math.isfinite(window) and window > 0.0
        ):
            raise ValueError(
                f"window must be a positive, finite time, got {window!r}."
            )
        if quantity == "mean_time_to_first_failure":
            if not (x is None and window is None):
                raise ValueError(
                    "The mean time to the first failure is one number: "
                    "leave out x and window."
                )
            self._sure_failure()
        if quantity == "cost_rate":
            self._require_costs()

    def parameter_sensitivity(
        self, *, x=None, window: Optional[float] = None, of="availability"
    ) -> dict:
        """How far a value moves with each rate: its derivative, worked out
        as itself (no differences are taken), so that a tiny one keeps its
        digits.

        In the guide's Greeks it is the levers' *deltas* (see
        [Sensitivities: the Greeks](../guide/greeks.md)). Multiplied by its
        rate, each is what the rate moves the value by in proportion, which
        ranks rates of different sizes.

        Parameters
        ----------
        x : float or array_like, optional
            Times to take the value at (``point_availability``,
            ``failure_frequency``), instead of in the long run.
        window : float, optional
            Take the value's mean over ``[0, window)`` instead
            (``mission_availability``, and the expected failures or cost per
            unit of time of it). Not with ``x``.
        of : str or tuple of str, optional
            ``"availability"`` (the default), ``"failure_frequency"``,
            ``"cost_rate"`` or ``"mean_time_to_first_failure"`` (which takes
            neither ``x`` nor ``window``), or a tuple of several.

        Returns
        -------
        dict
            ``{(from, to): {"rate": derivative}}``: floats, but for an array
            ``x`` arrays in its shape. With a tuple ``of``, a dict of these
            by quantity.

        Raises
        ------
        Refused
            For ``"cost_rate"``, if nothing is priced; for
            ``"mean_time_to_first_failure"``, if the system may never fail.

        Examples
        --------
        One unit's unavailability is ``f / (f + r)``, which moves with its
        failure rate ``f`` by ``r / (f + r) ** 2``:

        >>> from repyability import MarkovModel
        >>> unit = MarkovModel(
        ...     ["up", "down"],
        ...     {("up", "down"): 0.01, ("down", "up"): 0.09},
        ...     up=["up"],
        ... )
        >>> moved = unit.parameter_sensitivity()
        >>> round(moved[("up", "down")]["rate"], 6)
        -9.0
        >>> round(moved[("down", "up")]["rate"], 6)
        1.0
        """
        if isinstance(of, (tuple, list)):
            return {
                quantity: self.parameter_sensitivity(
                    x=x, window=window, of=quantity
                )
                for quantity in of
            }
        self._asked(of, x, window, "of")
        if of == "mean_time_to_first_failure":
            moved = [_markov_chain.slopes_before(*self._sure_failure())]
        elif x is None and window is None:
            moved = [
                _markov_chain.slopes(
                    self._between, self._start, self._counted(of)
                )
            ]
        else:
            counted = self._counted(of)
            moved = [
                _markov_chain.slopes_over(
                    self._between,
                    self._start,
                    counted,
                    float(time),
                    window is not None,
                )
                for time in nonnegative_times(x if window is None else window)
            ]
        each = np.array(moved)
        given = 0.0 if x is None else x
        return {
            (a, b): {
                "rate": _shaped(each[:, self._index[a], self._index[b]], given)
            }
            for a, b in self.rates
        }

    def levers(self) -> List["Lever"]:
        """The rates ``parameter_sensitivity`` moves, in its order: each a
        [`Lever`][repyability.Lever], its ``key`` the transition ``(from,
        to)`` and its ``name`` ``"rate"``, with its value and range.
        [`with_levers`][repyability.MarkovModel.with_levers] sets them.

        Returns
        -------
        list of Lever
            One per transition.
        """
        from repyability.rbd import _sensitivity

        return _sensitivity.public_levers(self)

    def with_levers(self, values) -> "MarkovModel":
        """A copy of the model with some rates at new values.

        Parameters
        ----------
        values : dict
            Each rate's new value, by its [`Lever`][repyability.Lever] (from
            ``levers()``) or by its ``(key, name)``: ``{(("up", "down"),
            "rate"): 0.02}``. ``with_rates`` takes the same by the
            transition alone.

        Returns
        -------
        MarkovModel
            The new model; this one is unchanged.
        """
        from repyability.rbd import _sensitivity

        return _sensitivity.with_levers(self, values)

    def tornado(
        self,
        *,
        x: Optional[float] = None,
        window: Optional[float] = None,
        quantity: str = "availability",
        ranges: Optional[dict] = None,
        relative: float = 0.1,
    ) -> "TornadoResult":
        """The numbers of a tornado chart: a value with each rate at its low
        and at its high, every other as given, sorted by how far they swing
        it.

        Parameters
        ----------
        x : float, optional
            A time to take the value at, instead of in the long run.
        window : float, optional
            Take the value's mean over ``[0, window)`` instead. Not with
            ``x``.
        quantity : str, optional
            As ``parameter_sensitivity``'s ``of``, one of them, by default
            ``"availability"``.
        ranges : dict, optional
            ``{(key, name): (low, high)}``, or by
            [`Lever`][repyability.Lever], for the rates whose range is
            known.
        relative : float, optional
            How far every other rate goes either way, as a share of it, by
            default 0.1.

        Returns
        -------
        TornadoResult
            The value as it is, and a row per rate.
        """
        from repyability.rbd import _sensitivity

        self._asked(quantity, x, window, "quantity")
        if x is not None and np.ndim(real_array(x, "x")) != 0:
            raise ValueError(f"tornado takes one time x, got {x!r}.")
        return _sensitivity._tornado(
            self,
            lambda model: model._value(quantity, x, window),
            quantity,
            ranges,
            relative,
        )

    def _value(self, quantity: str, x, window) -> float:
        """One of ``QUANTITIES``: per unit of time, at ``x``, over ``window``
        or in the long run."""
        if quantity == "mean_time_to_first_failure":
            return self.mean_time_to_first_failure()
        each = self._counted(quantity).rate(self._between)
        if x is not None:
            return self._means(x, each)
        if window is not None:
            return self._mission(window, each)
        return float(_mean(self._steady, each))

    # -- how each is worked out ------------------------------------------

    def analysis_routes(self) -> AnalysisRoutes:
        """How each analysis of this model is worked out, found without
        running it: exactly, or refused. Nothing is simulated.

        Returns
        -------
        AnalysisRoutes
            An [`AnalysisRoute`][repyability.AnalysisRoute] for each public
            analysis, by method name.

        Examples
        --------
        >>> from repyability import MarkovModel
        >>> unit = MarkovModel(
        ...     ["up", "down"],
        ...     {("up", "down"): 0.01, ("down", "up"): 0.09},
        ...     up=["up"],
        ... )
        >>> unit.analysis_routes()["mean_availability"].route
        'exact'
        >>> unit.analysis_routes()["expected_cost"].route
        'refused'
        """
        steady = AnalysisRoute(
            routes.EXACT,
            "The long-run distribution of the chain's states, by "
            "eliminating one at a time.",
        )
        over_time = AnalysisRoute(
            routes.EXACT,
            "The chain's matrix exponential, by doubling the time (to "
            "about 1e-13 of each value).",
        )
        first = AnalysisRoute(
            routes.EXACT,
            "The mean time in the up states before the first down one, by "
            "eliminating one at a time.",
        )
        slope = AnalysisRoute(
            routes.EXACT,
            "The derivative itself: the time in the state each transition "
            "leaves, times what the move is worth.",
            may_refuse="of='cost_rate' where nothing is priced, and "
            "of='mean_time_to_first_failure' of a system that may never "
            "fail.",
        )
        long_run = (
            "steady_state",
            "mean_availability",
            "mean_unavailability",
            "system_failure_frequency",
            "vesely_rate",
            "mean_time_between_failures",
            "mean_up_time",
            "mean_down_time",
            "capacity_distribution",
            "expected_cost_rate",
        )
        out = {
            **dict.fromkeys(long_run, steady),
            **dict.fromkeys(
                (
                    "state_probabilities",
                    "expected_visits",
                    "point_availability",
                    "point_unavailability",
                    "mission_availability",
                    "mission_unavailability",
                    "failure_frequency",
                    "expected_failures",
                    "first_failure_sf",
                    "first_failure_ff",
                    "point_capacity",
                    "mission_capacity",
                    "expected_cost",
                ),
                over_time,
            ),
            "mean_time_to_first_failure": first,
            "parameter_sensitivity": slope,
            "tornado": AnalysisRoute(
                routes.EXACT,
                "The value with each rate at its low and at its high, the "
                "model rebuilt.",
                may_refuse="as parameter_sensitivity, for the same "
                "quantity.",
            ),
        }
        refusals: Dict[Callable[[], Any], Tuple[str, ...]] = {
            self.steady_state: (*long_run, "parameter_sensitivity", "tornado"),
            self._one_long_run: (
                "mean_time_between_failures",
                "mean_up_time",
                "mean_down_time",
            ),
            self._require_capacity: (
                "capacity_distribution",
                "point_capacity",
                "mission_capacity",
            ),
            self._require_costs: ("expected_cost_rate", "expected_cost"),
        }
        for check, methods in refusals.items():
            reason = routes.refusal(check)
            if reason:
                out.update(dict.fromkeys(methods, routes.refused(reason)))
        return AnalysisRoutes(out)

    # -- saving ----------------------------------------------------------

    def to_dict(self) -> dict:
        """The model as a JSON-friendly dict, which ``from_dict`` reads.

        Returns
        -------
        dict
            The ``repyability_version`` that wrote it, the ``type``
            (``"MarkovModel"``), the states, the rates as ``[from, to,
            rate]``, the start, the up states or the capacities, and the
            costs given.
        """
        out = {
            "repyability_version": __version__,
            "type": "MarkovModel",
            **self._as_data(),
        }
        if self.cost_rates:
            out["cost_rates"] = [
                [state, cost] for state, cost in self.cost_rates.items()
            ]
        if self.move_costs:
            out["move_costs"] = [
                [source, target, cost]
                for (source, target), cost in self.move_costs.items()
            ]
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "MarkovModel":
        """Rebuild a model from ``to_dict``'s output, by calling the
        constructor again, so it is checked again. Tuple names, which JSON
        turns into lists, are turned back.

        Parameters
        ----------
        d : dict
            As ``to_dict`` returns (possibly after a JSON round trip).

        Returns
        -------
        MarkovModel
            The model.

        Raises
        ------
        ValueError
            If ``d`` is not a Markov model's dict, or the constructor
            rejects what it holds.
        """
        from repyability.rbd.serialisation import _node_name as name

        if d.get("type") != "MarkovModel":
            raise ValueError(f"Not a Markov model: type {d.get('type')!r}.")
        return cls(
            **cls._from_data(d),
            cost_rates={
                name(state): cost for state, cost in d.get("cost_rates") or ()
            },
            move_costs={
                (name(source), name(target)): cost
                for source, target, cost in d.get("move_costs") or ()
            },
        )

    def to_json(self, fp=None, **json_kwargs) -> Optional[str]:
        """The model as a JSON document (see ``to_dict``): returned, or
        written to ``fp``.

        Parameters
        ----------
        fp : str, os.PathLike or file, optional
            A path, or a file opened for writing, to write the document to;
            by default None: it is returned.
        **json_kwargs
            Passed to ``json.dumps``, e.g. ``indent=2``.

        Returns
        -------
        str or None
            The JSON document, or None once written to ``fp``.

        Raises
        ------
        TypeError
            If a state's name cannot be encoded as JSON.
        """
        return write_json(json.dumps(self.to_dict(), **json_kwargs), fp)

    @classmethod
    def from_json(cls, s) -> "MarkovModel":
        """Rebuild a model from ``to_json``'s output.

        Parameters
        ----------
        s : str, os.PathLike or file
            The JSON document: its text, a path to a file holding it, or a
            file opened for reading.

        Returns
        -------
        MarkovModel
            The model.

        Raises
        ------
        ValueError
            If ``s`` is not valid JSON, or for the reasons given in
            ``from_dict``.
        FileNotFoundError
            If ``s`` is neither a JSON document nor the path of a file.
        """
        return cls.from_dict(json.loads(read_json(s)))
