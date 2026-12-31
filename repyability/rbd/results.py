"""Typed result objects for RBD analyses.

These dataclasses give the results of the analysis methods documented,
discoverable (IDE autocomplete) attributes instead of opaque nested dicts,
e.g. ``result.criticalities.iou.up`` rather than
``result["criticalities"]["iou"]["up"]``.

For backwards compatibility they also behave as read-only mappings, so the
previous dict-style access keeps working: ``result["availability"]``,
``result.keys()``, ``dict(result)``, ``"criticalities" in result``, and
iteration all still do what they used to. (They are ``collections.abc.Mapping``
instances, not ``dict`` subclasses, so ``isinstance(result, dict)`` is now
False; use ``isinstance(result, Mapping)`` if you need such a check.)

A result's values are attributes or properties, read without a call
(``mean``, ``std``, ``failure_frequency``), and what takes an argument is a
method (``mean_availability_interval(confidence)``, ``percentile(q)``,
``stock(probability)``), as on the RBDs, where what is given is an
attribute (``acquisition_cost``) and what is worked out from arguments a
method (``total_cost(t)``). ``SparesDemand``'s ``mean`` and ``std`` were
methods until 0.12 (#184), and ``CapacityDistribution``'s ``mean`` until
0.13 (#235).
"""

import dataclasses
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    Optional,
    Tuple,
    cast,
)

import numpy as np
from scipy.special import ndtri

from repyability.rbd import _montecarlo as montecarlo
from repyability.utils import checks
from repyability.utils.wrappers import outside_level


def _on_percent_scale(q, name: str) -> None:
    """Warn when ``q``, a percentile on numpy's scale of 0 to 100, lies
    strictly between 0 and 1: more likely a fraction meant as a percent
    (#233)."""
    values = np.atleast_1d(np.asarray(q, dtype=float))
    if np.any((values > 0.0) & (values < 1.0)):
        warnings.warn(
            f"{name}({q!r}) is a percentile on the scale of 0 to 100, as "
            "numpy's is: for the 5th percentile give 5, not 0.05 (interval "
            "takes a level in (0, 1)).",
            UserWarning,
            stacklevel=outside_level(),
        )


def _json_key(key) -> Any:
    """A mapping's key as JSON holds it: as it is if JSON takes it (text, a
    number, a bool or None), else as its text, such as a tuple node name's
    ``"('a', 1)"`` (#235)."""
    if key is None or isinstance(key, (str, int, float, bool)):
        return key
    if isinstance(key, np.generic):
        return key.item()
    return str(key)


def plain(value) -> Any:
    """``value`` as plain data, for JSON: a result (or anything
    with a ``to_dict``) as its ``to_dict()``, a dataclass as a dict of its
    fields, an array or a tuple as a list, a numpy number as a Python one,
    a mapping with its keys as JSON holds them (see ``_json_key``), and
    anything else as it is."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if callable(getattr(value, "to_dict", None)) and not isinstance(
        value, type
    ):
        return value.to_dict()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: plain(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {_json_key(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    return value


class _ResultMapping(Mapping):
    """Read-only ``Mapping`` view over a dataclass's fields.

    Preserves the dict-style access the results used to have (``result[key]``,
    ``keys``/``items``/``values``, ``in``, ``dict(result)``, iteration) while
    the subclasses add typed, documented attributes.

    A result of a diagram whose models carry a unit (surpyval's
    ``unit=``) carries it as ``model_unit``, and in ``to_dict``.
    """

    @property
    def model_unit(self) -> Optional[str]:
        """The unit of the models of the diagram that gave this result
        (``"hours"``, ``"km"``, ``"cycles"``), as their labels name it:
        the unit its times, rates and lives are in. None when the models
        name no unit, or name different ones (the diagram warned of
        that when it was built)."""
        return self.__dict__.get("_model_unit")

    def to_dict(self) -> dict:
        """The result as plain data, ready for ``json.dumps`` (#235): each
        field by name, arrays as lists, numpy numbers as Python ones, the
        results it holds as their own ``to_dict()``, and keys JSON cannot
        hold (tuple node names, say) as their text.

        Returns
        -------
        dict
            The fields, as plain data. Infinite and undefined values stay
            floats (``inf``, ``nan``), which Python's ``json`` writes as
            ``Infinity`` and ``NaN``. A result whose diagram's models
            carry a unit has it as ``"model_unit"`` too.
        """
        out = {name: plain(getattr(self, name)) for name in self}
        if self.model_unit is not None:
            out["model_unit"] = self.model_unit
        return out

    def __getitem__(self, key):
        if key in self._field_names():
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self):
        return iter(self._field_names())

    def __len__(self):
        return len(self._field_names())

    def _field_names(self):
        # Every result class is a dataclass (the base is not).
        return tuple(f.name for f in dataclasses.fields(cast(Any, self)))


@dataclass(frozen=True)
class StructureSummary(_ResultMapping):
    """How big a diagram's structure is, found without listing its path or
    cut sets.

    Returned by [`RBD.structure_summary`][repyability.RBD.structure_summary].
    A diagram is first reduced to *modules*: series chains, parallel
    groups and k-out-of-n groups, each independent of the rest. A
    series-parallel diagram reduces to one module. Otherwise something is
    left over, a *core* (a bridge is the smallest), over the modules and
    single nodes around it, and only the core needs the heavier methods.
    The summary says how much of the diagram is each, and how many path
    and cut sets there are, which can be far too many to list. It is an
    immutable dataclass, read as a mapping too, with ``to_dict()`` for
    JSON.

    Attributes
    ----------
    n_components : int
        The components that can decide whether the system works (the
        relevant nodes), leaving out the input and output nodes, any
        junction (a node that never fails) and the irrelevant nodes.
    n_irrelevant : int
        The components in no minimal path set, whose state never changes
        whether the system works (see
        [`find_irrelevant_components`][repyability.RBD.find_irrelevant_components]).
    always_works : bool
        True when the input is joined to the output by an edge that never
        fails, so there is nothing to fail.
    series_parallel : bool
        True when the whole diagram reduces to modules, with no core left.
    n_modules : int
        The series, parallel and k-out-of-n groups the reduction found
        (nested ones counted each), not counting single nodes.
    module_depth : int
        How deeply the modules nest: 0 for a single component, 1 for one
        group of components, and one more for each group held in another.
        A core counts as one more level over the terms it joins.
    core_size : int
        The modules and single nodes the core joins, 0 for a
        series-parallel diagram.
    core_path_sets : int
        The core's minimal path sets (over those modules and nodes), 0 for
        a series-parallel diagram.
    n_path_sets : int or None
        The minimal path sets of the whole diagram. ``None`` when the
        diagram is too meshed to work out exactly.
    n_cut_sets : int or None
        The minimal cut sets of the whole diagram. ``None`` when the
        diagram is too meshed to work out exactly.
    counts_exact : bool
        True when ``n_path_sets`` and ``n_cut_sets`` are exact. A
        component drawn in more than one place (a repeated node) can make
        two counted sets the same set, or one hold another, so then they
        are upper bounds. False also when they are ``None``.
    too_meshed : str or None
        Why the diagram could not be worked out exactly, if it could not;
        ``None`` otherwise.

    Examples
    --------
    A diagram with a cross-link that is not series-parallel: the core joins
    three paths, and there are three minimal path sets.

    >>> from repyability import RBD
    >>> rbd = RBD(
    ...     [("s", "a"), ("s", "b"), ("a", "c"), ("b", "d"),
    ...      ("a", "e"), ("e", "d"), ("c", "t"), ("d", "t")]
    ... )
    >>> info = rbd.structure_summary()
    >>> info.n_components, info.series_parallel, info.n_path_sets
    (5, False, 3)
    """

    n_components: int
    n_irrelevant: int
    always_works: bool
    series_parallel: bool
    n_modules: int
    module_depth: int
    core_size: int
    core_path_sets: int
    n_path_sets: Optional[int]
    n_cut_sets: Optional[int]
    counts_exact: bool
    too_meshed: Optional[str]


@dataclass
class EventsByWindow(_ResultMapping):
    """What a system is expected to do in each of a run of consecutive
    windows from now: returned by
    [`RepairableRBD.expected_events_by_window`][repyability.RepairableRBD.expected_events_by_window].

    The windows are ``[starts[i], ends[i])``, the first starting at 0
    (now, or the state given). Every count is exact (see
    [`ExpectedEvents`][repyability.ExpectedEvents]) and is the window's
    own, not a running total: the difference of the expected counts at its
    two ends, which add up over windows. A value that numerics leave a
    hair below 0 for a window with no events is shown as 0.

    Attributes
    ----------
    starts : numpy.ndarray
        Each window's start, in the models' time unit.
    ends : numpy.ndarray
        Each window's end.
    system_failures : numpy.ndarray
        The expected system failures in each window.
    system_planned_outages : numpy.ndarray
        The expected planned outages of the system in each window.
    system_downtime : numpy.ndarray
        The expected time the system is down in each window.
    node_failures : dict
        Each component's expected failures in each window (an array per
        component).
    node_corrective : dict
        Each component's expected corrective actions in each window.
    node_preventive : dict
        Each component's expected preventive replacements in each window.
    node_inspections : dict
        Each component's expected tests in each window.
    node_downtime : dict
        Each component's expected down time in each window.
    shutdowns : numpy.ndarray
        The shuts of the diagram's ``shutdowns`` that start in each
        window (planned, so exact counts; zeros without shutdowns).
    system_planned_downtime : numpy.ndarray, optional
        The part of ``system_downtime`` in each window that is planned,
        and ``system_unplanned_downtime`` the rest (see
        [`ExpectedEvents`][repyability.ExpectedEvents]); None where the
        exact methods cannot tell them apart.
    system_unplanned_downtime : numpy.ndarray, optional
        The system's unplanned downtime in each window.
    node_planned_downtime : dict, optional
        Each component's planned downtime in each window.
    node_unplanned_downtime : dict, optional
        Each component's time failed in each window.

    Examples
    --------
    One component with a block replacement every 100 hours, over three
    windows of 100 hours from 40 hours into its interval: its replacement
    is due in 60 hours, and then every 100:

    >>> import surpyval as surv
    >>> from repyability import NodeState, RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "c"), ("c", "t")],
    ...     {"c": {
    ...         "reliability": surv.Exponential.from_params([1e-9]),
    ...         "repairability": "instant",
    ...         "preventive": {"interval": 100.0, "policy": "block"},
    ...     }},
    ... )
    >>> state = {"c": NodeState(since_scheduled=40.0)}
    >>> windows = rbd.expected_events_by_window(
    ...     width=100.0, count=3, state=state
    ... )
    >>> windows.node_preventive["c"].round(3).tolist()
    [1.0, 1.0, 1.0]
    """

    starts: np.ndarray
    ends: np.ndarray
    system_failures: np.ndarray
    system_planned_outages: np.ndarray
    system_downtime: np.ndarray
    node_failures: Dict[Hashable, np.ndarray]
    node_corrective: Dict[Hashable, np.ndarray]
    node_preventive: Dict[Hashable, np.ndarray]
    node_inspections: Dict[Hashable, np.ndarray]
    node_downtime: Dict[Hashable, np.ndarray]
    shutdowns: Any = None
    system_planned_downtime: Optional[np.ndarray] = None
    system_unplanned_downtime: Optional[np.ndarray] = None
    node_planned_downtime: Optional[Dict[Hashable, np.ndarray]] = None
    node_unplanned_downtime: Optional[Dict[Hashable, np.ndarray]] = None


def _percentile_error(samples: np.ndarray, q: float) -> np.ndarray:
    """The standard error of the ``q``-th percentile over the last axis of
    ``samples``: half the way between the percentiles one standard error
    of the share of the samples below it to either side."""
    share = np.sqrt(q * (100.0 - q) / samples.shape[-1])
    below, above = np.clip((q - share, q + share), 0.0, 100.0)
    low, high = np.percentile(samples, (below, above), axis=-1)
    return 0.5 * (high - low)


@dataclass
class CostByWindow(_ResultMapping):
    """What a system costs in each of a run of consecutive windows from
    now, and how much that can vary: returned by
    [`RepairableRBD.cost_by_window`][repyability.RepairableRBD.cost_by_window].

    The windows are ``[starts[i], ends[i])``. ``mean`` is exact, or the
    simulations' own where the exact methods refuse the diagram. The spread
    comes from one set of simulated histories cut at each window's end, so
    every window's costs are of the same histories (a window's cost is
    the cost to its end less the cost to its start). A cost that comes
    in steps (a replacement at a fixed price, say) has few distinct
    values, and percentiles hide that: ``outcomes`` gives each cost and
    its share, and ``probability_above`` the chance of overspending a
    budget. Ranges do not add over windows: use the ``total`` row for a
    run's total.

    Attributes
    ----------
    starts : numpy.ndarray
        Each window's start.
    ends : numpy.ndarray
        Each window's end.
    mean : numpy.ndarray
        The exact expected cost of each window; where
        [`expected_cost`][repyability.RepairableRBD.expected_cost] refuses
        the diagram, ``simulated_mean``.
    simulated_mean : numpy.ndarray
        The simulations' own mean of each window's cost (it agrees with
        an exact ``mean`` to within ``standard_error``).
    standard_error : numpy.ndarray
        The standard error of ``simulated_mean``.
    samples : numpy.ndarray
        Each simulation's cost in each window, shape ``(windows,
        simulations)``; none is below 0.
    n_simulations : int
        The number of simulations.
    levels : tuple of float
        The percentiles of ``percentiles``.
    percentiles : numpy.ndarray
        Each window's cost percentiles at ``levels``, shape ``(windows,
        len(levels))``.
    """

    starts: np.ndarray
    ends: np.ndarray
    mean: np.ndarray
    simulated_mean: np.ndarray
    standard_error: np.ndarray
    samples: np.ndarray
    n_simulations: int
    levels: Tuple[float, ...]
    percentiles: np.ndarray

    def percentile(self, q: float) -> np.ndarray:
        """Each window's ``q``-th percentile of cost.

        Parameters
        ----------
        q : float
            The percentile, from 0 to 100.
        """
        return np.percentile(self.samples, q, axis=1)

    def total_percentile(self, q: float) -> float:
        """The ``q``-th percentile of the cost of all the windows
        together: not the sum of the windows' (ranges do not add).

        Parameters
        ----------
        q : float
            The percentile, from 0 to 100.
        """
        return float(np.percentile(self.samples.sum(axis=0), q))

    def percentile_error(self, q: float) -> np.ndarray:
        """The standard error of each window's ``q``-th percentile, from
        the simulations beside it: half the way between the percentiles
        that lie one standard error of the share of simulations below it
        to either side.

        Parameters
        ----------
        q : float
            The percentile, from 0 to 100.
        """
        return _percentile_error(self.samples, q)

    def total_percentile_error(self, q: float) -> float:
        """The standard error of ``total_percentile(q)``, as
        ``percentile_error``.

        Parameters
        ----------
        q : float
            The percentile, from 0 to 100.
        """
        return float(_percentile_error(self.samples.sum(axis=0), q))

    def probability_above(self, budget: float) -> np.ndarray:
        """Each window's chance of costing more than ``budget``.

        Parameters
        ----------
        budget : float
            The cost to exceed.
        """
        return np.mean(self.samples > budget, axis=1)

    def outcomes(self, window: int, decimals: int = 6) -> list:
        """The distinct costs of a window (counted from 0) and how often
        each happened, cheapest first: ``[{"cost": ..., "share": ...}]``
        (costs rounded to ``decimals`` places).

        Parameters
        ----------
        window : int
            The window, counted from 0.
        decimals : int, optional
            The places costs are rounded to, by default 6.
        """
        costs, counts = np.unique(
            np.round(self.samples[window], decimals), return_counts=True
        )
        return [
            {"cost": float(c), "share": float(n) / self.n_simulations}
            for c, n in zip(costs, counts)
        ]


@dataclass
class ConfidenceInterval(_ResultMapping):
    """A Monte-Carlo estimate with its sampling uncertainty.

    Returned by ``NonRepairableRBD.mean_time_to_failure_interval`` and
    [`CostResult.mean_interval`][repyability.CostResult.mean_interval].
    The estimate is a sample mean, which by the central limit theorem is
    approximately normal, so the interval is
    ``estimate +/- z * standard_error`` for the normal quantile ``z`` of the
    confidence level; both methods clip the lower bound at 0, as the MTTF
    and costs they estimate are non-negative. It describes how precisely
    the mean has been estimated, and narrows like ``1 / sqrt(n_samples)``.
    Like the other result types it is also a read-only mapping of its
    fields.

    Attributes
    ----------
    estimate : float
        The point estimate (the sample mean).
    lower : float
        Lower bound of the confidence interval.
    upper : float
        Upper bound of the confidence interval.
    confidence : float
        The confidence level the bounds correspond to (e.g. 0.95).
    standard_error : float
        The standard error of the estimate.
    n_samples : int
        The number of Monte-Carlo samples the estimate was computed from.
    method : str, optional
        How the estimate was found. For a ``RepairableRBD`` run's mean
        (``mean_availability_interval``, the cost's ``mean_interval``):
        ``"simulated"``, the mean of the simulations' own values;
        ``"control_variate"``, of their values controlled by an exact twin
        (see [`ControlVariate`][repyability.ControlVariate]); ``"exact"``,
        a run controlled by an exact twin that is the system itself, whose
        estimate is then its exact value; ``"conditional"``,
        the mean of each simulation's expected values given its modules'
        histories (see
        [`ConditionalRun`][repyability.ConditionalRun]). Where the method
        chooses how to simulate (``NonRepairableRBD.unreliability_interval``),
        the way it chose; ``"simulated"`` for the other simulated intervals
        (``mean_time_to_failure_interval``,
        ``PhasedMission.reliability_interval``), and ``"exact"`` where
        ``compare`` works the difference out exactly.

    Examples
    --------
    The MTTF of a single exponential component with mean 10, from 10,000
    simulated lifetimes:

    >>> import surpyval as surv
    >>> from repyability import NonRepairableRBD
    >>> rbd = NonRepairableRBD(
    ...     [("s", "c"), ("c", "t")],
    ...     {"c": surv.Exponential.from_params([0.1])},
    ... )
    >>> interval = rbd.mean_time_to_failure_interval(mc_samples=10_000, seed=0)
    >>> round(interval.estimate, 2), round(interval.standard_error, 2)
    (9.91, 0.1)
    >>> round(interval.lower, 2), round(interval.upper, 2)
    (9.71, 10.1)
    >>> interval["confidence"], interval.n_samples
    (0.95, 10000)
    """

    estimate: float
    lower: float
    upper: float
    confidence: float
    standard_error: float
    n_samples: int
    method: Optional[str] = None


@dataclass
class ControlVariate(_ResultMapping):
    """The exact twin a simulation run was controlled by, with
    ``RepairableRBD.availability``'s or ``cost``'s ``control_variate``; by
    default, the system itself where the exact methods take it (see
    ``itself``).

    The twin is the system with its components failing and repaired
    independently: the same diagram, components and models, without what
    ties them together (a limit on repair crews, maintenance groups) or
    what the exact methods over time do not take (a standby group's
    switching, its units then operating together; imperfect repair;
    replacement on condition; inspections they do not take), so that its
    expected values over the window are exact. It is simulated alongside
    the system with common random numbers (each of its streams draws what
    the system's stream of the same name draws), so its values move with
    the system's, and its error against its exact value shows how far the
    system's own mean is off. Each simulation's controlled value is ``x -
    coefficient * (twin - exact)``: their mean estimates the system's mean
    without bias (but for the coefficient's coming from the same run, an
    error of order ``1 / n``), with ``1 - correlation**2`` times the
    variance of the plain mean.

    Attributes
    ----------
    twin : numpy.ndarray
        The twin's value in each simulation, in order: its fraction of the
        window up, or its cost.
    exact : float
        The twin's exact expected value over the window
        (``mission_availability``, or ``expected_cost``'s mean).
    coefficient : float
        The multiple of the twin's error taken off: ``cov(x, twin) /
        var(twin)`` over the run (over antithetic pairs' means, for an
        antithetic run), the one that leaves the least variance.
    correlation : float
        The correlation of the system's values with the twin's, over the
        same.
    itself : bool
        Whether the twin is the system itself, whose expected values the
        exact methods work out (independent components, or tied together
        only as the exact methods take them: crews, standby groups or
        common-cause groups their chains follow): its exact value is then
        the system's, which the intervals give, with no error. A run takes
        it by default.

    Examples
    --------
    Four simulations whose twin was up 96.5% of the time on average,
    where its exact mean is 95%: the system's own mean, 95.25%, is taken
    down by about as much.

    >>> import numpy as np
    >>> from repyability import ControlVariate
    >>> x = np.array([0.90, 0.95, 0.99, 0.97])
    >>> twin = np.array([0.92, 0.96, 1.00, 0.98])
    >>> control = ControlVariate.of(x, twin, exact=0.95)
    >>> round(control.coefficient, 4), round(control.correlation, 4)
    (1.1286, 0.9981)
    >>> round(float(control.controlled(x).mean()), 4)
    0.9356
    >>> round(control.variance_reduction)
    261
    """

    twin: np.ndarray
    exact: float
    coefficient: float
    correlation: float
    itself: bool = False

    def __repr__(self) -> str:
        # A summary (#235): each simulation's twin value is in ``twin``.
        return (
            f"ControlVariate(exact={self.exact:.6g}, "
            f"coefficient={self.coefficient:.6g}, "
            f"correlation={self.correlation:.6g}, itself={self.itself}, "
            f"n_simulations={len(np.atleast_1d(self.twin))})"
        )

    @classmethod
    def of(
        cls,
        values,
        twin,
        exact: float,
        antithetic: bool = False,
        itself: bool = False,
    ) -> "ControlVariate":
        """The control of a run whose simulations gave ``values``, by a
        twin that gave ``twin`` (in the same order) and whose exact mean is
        ``exact``.

        Parameters
        ----------
        values : array_like
            The system's value in each simulation.
        twin : array_like
            The twin's value in each simulation.
        exact : float
            The twin's exact expected value.
        antithetic : bool, optional
            Whether the simulations come in antithetic pairs, by default
            False: the coefficient is then worked out from the pairs'
            means.
        itself : bool, optional
            Whether the twin is the system itself, by default False.

        Returns
        -------
        ControlVariate
            The twin's values, its exact value, the coefficient and the
            correlation.
        """
        x = np.asarray(values, dtype=float)
        y = np.asarray(twin, dtype=float)
        if antithetic and len(x) % 2 == 0:
            x = x.reshape(-1, 2).mean(axis=1)
            y_fit = y.reshape(-1, 2).mean(axis=1)
        else:
            y_fit = y
        coefficient = correlation = 0.0
        if len(x) > 1:
            covariance = np.cov(x, y_fit)
            if covariance[1, 1] > 0.0:
                coefficient = float(covariance[0, 1] / covariance[1, 1])
                if covariance[0, 0] > 0.0:
                    correlation = float(
                        covariance[0, 1]
                        / np.sqrt(covariance[0, 0] * covariance[1, 1])
                    )
        return cls(
            twin=y,
            exact=float(exact),
            coefficient=coefficient,
            correlation=correlation,
            itself=bool(itself),
        )

    def _exactly(self, confidence: float, samples: int):
        """The interval of a run controlled by the system itself (see
        ``itself``): its exact value, with no error."""
        return ConfidenceInterval(
            estimate=self.exact,
            lower=self.exact,
            upper=self.exact,
            confidence=confidence,
            standard_error=0.0,
            n_samples=samples,
            method="exact",
        )

    def controlled(self, values) -> np.ndarray:
        """The controlled values of the simulations whose own ``values``
        (in the same order as the twin's) these were.

        Parameters
        ----------
        values : array_like
            The system's value in each simulation.

        Returns
        -------
        numpy.ndarray
            ``values - coefficient * (twin - exact)``.
        """
        return np.asarray(values, dtype=float) - self.coefficient * (
            self.twin - self.exact
        )

    @property
    def variance_reduction(self) -> float:
        """How many times as many plain simulations the controlled estimate
        is worth: ``1 / (1 - correlation**2)``, the plain mean's variance
        over the controlled mean's (infinite for a twin that is the system
        itself).

        Returns
        -------
        float
            The factor.
        """
        left = 1.0 - self.correlation**2
        return 1.0 / left if left > 0.0 else float("inf")


@dataclass
class UncertaintyResult(_ResultMapping):
    """The spread of a system quantity over plausible node models.

    Returned by ``NonRepairableRBD.sf_uncertainty``, and held, one for each
    of its numbers, by a best interval that was asked how sure it is
    (``uncertainty=``, see
    [`MaintenancePolicy`][repyability.MaintenancePolicy]). Each of the
    ``n_draws`` draws gives every uncertain node a plausible model (its
    parameters drawn from what is known about them), and the system
    quantity is computed exactly for that draw. The samples therefore
    describe *epistemic* uncertainty, about what the models are, and not
    the aleatory variability that the models themselves describe. Their
    percentiles give uncertainty intervals; they do not narrow as
    ``n_draws`` grows, which only makes them more precise.

    What the interval is depends on where the draws came from, which
    ``band`` says: a *confidence* band where every uncertain input is a
    maximum-likelihood fit drawn from its parameter covariance (the
    sampling uncertainty of the estimates); a *credible* band where every
    one is a Bayesian fit drawn from its posterior (how sure the fit is,
    given its prior and data); ``"given"`` where the inputs were drawn from
    distributions or lists of models given; and ``"mixed"`` where the
    inputs are of more than one of these kinds, a band over all of them at
    once (each draw takes every input's), neither a confidence nor a
    credible band alone.

    A draw may have no value (a test interval for a target that no interval
    meets, in that draw): it is kept as ``nan``, ``undefined`` counts such
    draws, and the summaries are over the others.

    Its repr summarises the draws: the nominal value, the median and the
    90% interval.

    Attributes
    ----------
    samples : numpy.ndarray
        One value per draw (``n_draws`` values) for a single time, or one
        row per draw and one column per time for an array of times.
    nominal : float or numpy.ndarray
        The value with every node's own model: the point estimate.
    n_draws : int
        The number of draws.
    band : str or None
        What the band over the draws is (see above): ``"confidence"``,
        ``"credible"``, ``"given"`` or ``"mixed"``; None for a result made
        by hand.

    Examples
    --------
    A pump whose Weibull model was fitted (by surpyval) to 50 failure
    times, in series with a valve that is 99% reliable. The fit's parameter
    covariance gives the draws:

    >>> import numpy as np
    >>> import surpyval as surv
    >>> from repyability import NonRepairableRBD
    >>> pump = surv.Weibull.fit(np.linspace(200, 1800, 50))
    >>> valve = surv.FixedEventProbability.from_params(0.01)
    >>> rbd = NonRepairableRBD(
    ...     [("s", "pump"), ("pump", "valve"), ("valve", "t")],
    ...     {"pump": pump, "valve": valve},
    ... )
    >>> result = rbd.sf_uncertainty(500, {"pump": "fit"}, n_draws=5000, seed=0)
    >>> round(result.nominal, 3), round(result.median, 3)
    (0.847, 0.846)
    >>> lower, upper = result.interval(0.9)
    >>> round(lower, 3), round(upper, 3)
    (0.777, 0.906)
    >>> result.band  # from the fit's parameter covariance
    'confidence'
    """

    samples: np.ndarray
    nominal: Any
    n_draws: int
    band: Optional[str] = None

    @property
    def undefined(self) -> Any:
        """How many draws have no value (``nan`` in ``samples``), per time
        for an array of times: the summaries are over the others.

        Returns
        -------
        int or numpy.ndarray
            The number of such draws: 0 where every draw has a value.
        """
        count = np.sum(np.isnan(self.samples), axis=0)
        return int(count) if np.ndim(count) == 0 else count

    @property
    def mean(self) -> Any:
        """The mean over the draws (per time, for an array of times).

        Returns
        -------
        float or numpy.ndarray
            The mean of ``samples`` over the draws.
        """
        return self._over_draws(lambda s: np.mean(s, axis=0))

    @property
    def mean_se(self) -> Any:
        """The standard error of ``mean`` (per time, for an array of
        times): how far it is likely to be from the mean over everything
        the uncertainty allows, ``std / sqrt(n)`` over the ``n`` draws. It
        shrinks as draws are added, which the spread (``std``) does not.
        For the points of a Sobol sequence (``sampling="sobol"``), which
        cover the parameters more evenly, it is the error random draws
        would have, and theirs is usually smaller.

        Returns
        -------
        float or numpy.ndarray
            The standard error of the mean.
        """
        return self._over_draws(
            lambda s: np.std(s, axis=0, ddof=1) / np.sqrt(len(s))
        )

    @property
    def median(self) -> Any:
        """The median over the draws (per time, for an array of times).

        Returns
        -------
        float or numpy.ndarray
            The median of ``samples`` over the draws.
        """
        return self._over_draws(lambda s: np.median(s, axis=0))

    @property
    def std(self) -> Any:
        """The standard deviation over the draws (per time).

        Returns
        -------
        float or numpy.ndarray
            The sample standard deviation of ``samples`` over the draws.
        """
        return self._over_draws(lambda s: np.std(s, axis=0, ddof=1))

    def percentile(self, q: float) -> Any:
        """The ``q``-th percentile over the draws (per time).

        Parameters
        ----------
        q : float
            The percentile, in [0, 100], as numpy takes it: ``q`` strictly
            between 0 and 1 warns, as it is more likely a fraction meant.

        Returns
        -------
        float or numpy.ndarray
            The percentile of ``samples`` over the draws.
        """
        _on_percent_scale(q, "percentile")
        return self._percentile(q)

    def _percentile(self, q: float) -> Any:
        def percentile(samples: np.ndarray) -> Any:
            if np.isfinite(samples).all():
                return np.percentile(samples, q, axis=0)
            # Infinite draws (a limited failure population's mean, say,
            # #226): numpy's interpolation between two takes inf - inf; the
            # same linear interpolation, but where both ends are one value,
            # it.
            ordered = np.sort(samples, axis=0)
            h = (len(ordered) - 1) * float(q) / 100.0
            low, high = ordered[int(np.floor(h))], ordered[int(np.ceil(h))]
            with np.errstate(invalid="ignore"):
                return np.where(
                    low == high, low, low + (high - low) * (h - np.floor(h))
                )

        return self._over_draws(percentile)

    def _over_draws(self, summary: Callable[[np.ndarray], Any]) -> Any:
        """``summary`` of the samples down the draws, over the draws that
        have a value: ``nan`` where none has."""
        samples = np.asarray(self.samples, dtype=float)
        if not np.isnan(samples).any():
            return self._per_time(summary(samples))
        times = samples.reshape(len(samples), -1).T
        valued = [column[~np.isnan(column)] for column in times]
        values = [summary(v) if len(v) else np.nan for v in valued]
        return self._per_time(np.reshape(values, samples.shape[1:]))

    def interval(self, level: float = 0.9) -> tuple:
        """The equal-tailed uncertainty interval over the draws (per time).

        Parameters
        ----------
        level : float, optional
            The probability the interval holds, in (0, 1), by default 0.9:
            from the 5th to the 95th percentile.

        Returns
        -------
        tuple
            ``(lower, upper)``: floats, or arrays for an array of times.

        Raises
        ------
        ValueError
            If ``level`` is not in (0, 1).
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level!r}.")
        tail = 50.0 * (1.0 - level)
        return self._percentile(tail), self._percentile(100.0 - tail)

    def _per_time(self, values: np.ndarray) -> Any:
        return float(values) if np.ndim(values) == 0 else values

    def __repr__(self) -> str:
        # A summary (#184): the samples are in ``samples``.
        lower, upper = self.interval(0.9)

        def shown(value) -> str:
            if np.ndim(value) == 0:
                return f"{float(value):.6g}"
            return np.array2string(
                np.asarray(value, dtype=float),
                precision=6,
                threshold=8,
                separator=", ",
            )

        return (
            f"{type(self).__name__}(nominal={shown(self.nominal)}, "
            f"median={shown(self.median)}, "
            f"interval_90=({shown(lower)}, {shown(upper)}), "
            f"n_draws={self.n_draws}"
            + ("" if self.band is None else f", band={self.band!r}")
            + (
                f", undefined={self.undefined}"
                if np.any(self.undefined)
                else ""
            )
            + ")"
        )


@dataclass(repr=False)
class NPVUncertainty(UncertaintyResult):
    """The spread of a plan's expected net present value over plausible
    models of its components: returned by
    ``RepairableRBD.expected_npv_uncertainty``.

    Each draw gives the uncertain components plausible models (from a
    fit's parameter covariance, a Bayesian fit's posterior, or the
    distributions given) and values the plan exactly as ``expected_npv``
    does. The spread is how unsure the NPV is because the models are
    estimates, not how a run of the plan varies (``npv_distribution``).
    ``interval(0.9)`` gives the 90% interval, as for every
    ``UncertaintyResult``.

    Attributes
    ----------
    samples : numpy.ndarray
        The expected NPV of each draw.
    nominal : float
        The expected NPV with every component's own model.
    n_draws : int
        The number of draws.
    band : str or None
        What the band is: ``"confidence"``, ``"credible"``, ``"given"`` or
        ``"mixed"`` (see ``UncertaintyResult``).
    horizon : float
        The length of time valued, as for ``expected_npv``.
    discount_rate : float
        The continuous discount rate per unit time it was valued at.
    value_rate : float
        The value earned per unit time while the system works.
    variance_shares : dict
        Each uncertain input's share of the NPV's variance by the delta
        method (the NPV's derivatives in the input's parameters against
        their covariance; summing to 1), by the input's key; empty with
        ``shares=False``.
    delta_variance : float or None
        The NPV's variance by the delta method, which the shares divide:
        near ``std ** 2`` where the NPV is close to linear in the
        parameters over their spread. None with ``shares=False``.
    held_fixed : list
        The models every draw keeps as they are, each as ``{"node": ...,
        "role": ...}`` (a role as ``parameter_sensitivity`` names it;
        ``"ccf"`` for a common-cause group's model, under its members):
        their uncertainty is not in the spread.
    """

    horizon: float = 0.0
    discount_rate: float = 0.0
    value_rate: float = 0.0
    variance_shares: Dict[Hashable, float] = field(default_factory=dict)
    delta_variance: Optional[float] = None
    held_fixed: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class UpDownImportance(_ResultMapping):
    """An importance measure split by system state.

    Holds a per-node measure computed twice: once from the system's and the
    nodes' up (working) time, and once from their down (failed) time. Used
    for the operational criticality index and the intersection-over-union
    measures of [`Criticalities`][repyability.Criticalities], which defines
    them.

    Attributes
    ----------
    up : dict
        Node -> the measure computed from up time.
    down : dict
        Node -> the measure computed from down time.

    Examples
    --------
    A parallel pair is down only while both nodes are, so the share of the
    system's down time during which each node is down (the down-time
    operational criticality index) is 1:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> unit = {
    ...     "reliability": surv.Exponential.from_params([0.1]),
    ...     "repairability": surv.Exponential.from_params([1.0]),
    ... }
    >>> rbd = RepairableRBD(
    ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    ...     {"a": unit, "b": unit},
    ... )
    >>> result = rbd.availability(t_simulation=50, mc_samples=200, seed=0)
    >>> oci = result.criticalities.operational_criticality_index
    >>> {node: round(float(v), 4) for node, v in oci.down.items()}
    {'a': 1.0, 'b': 1.0}
    >>> oci["down"] is oci.down
    True
    """

    up: Dict[Hashable, float]
    down: Dict[Hashable, float]


@dataclass
class FailureCriticalityIndex(_ResultMapping):
    """Fractions relating a node's failures to system failures.

    A node causes a system failure when its own failure takes the system
    from up to down. The counts are summed over all the simulations of
    ``RepairableRBD.availability``, and only nodes that failed at least
    once appear (so not a node held working or broken).

    Attributes
    ----------
    per_system_failure : dict
        For each node, the fraction of *system* failures that the node
        caused. These sum to 1 over the nodes, or are all 0 if the system
        never failed.
    per_component_failure : dict
        For each node, the fraction of the node's own failures that caused a
        system failure.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> unit = {
    ...     "reliability": surv.Exponential.from_params([0.1]),
    ...     "repairability": surv.Exponential.from_params([1.0]),
    ... }
    >>> rbd = RepairableRBD(
    ...     [("s", "a"), ("a", "b"), ("b", "t")], {"a": unit, "b": unit}
    ... )
    >>> result = rbd.availability(t_simulation=50, mc_samples=200, seed=0)
    >>> fci = result.criticalities.failure_criticality_index
    >>> round(sum(fci.per_system_failure.values()), 4)
    1.0

    In series a node's failure brings the system down unless the other
    node is already down for repair:

    >>> share = fci.per_component_failure
    >>> {node: round(share[node], 2) for node in sorted(share)}
    {'a': 0.92, 'b': 0.89}
    """

    per_system_failure: Dict[Hashable, float]
    per_component_failure: Dict[Hashable, float]


@dataclass
class RestorationCriticalityIndex(_ResultMapping):
    """Fractions relating a node's restorations to system restorations.

    A node causes a system restoration when its own restoration takes the
    system from down to up. The counts are summed over all the simulations
    of ``RepairableRBD.availability``, and only nodes restored at least
    once appear (so not a node held working or broken).

    Attributes
    ----------
    by_system : dict
        For each node, the fraction of *system* restorations that the node
        caused. These sum to 1 over the nodes, or are all 0 if the system
        was never restored.
    by_component : dict
        For each node, the fraction of the node's own restorations that
        restored the system.

    Examples
    --------
    In a parallel pair the system comes back as soon as either node is
    repaired, so each node restores it about half the time:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> unit = {
    ...     "reliability": surv.Exponential.from_params([0.1]),
    ...     "repairability": surv.Exponential.from_params([1.0]),
    ... }
    >>> rbd = RepairableRBD(
    ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    ...     {"a": unit, "b": unit},
    ... )
    >>> result = rbd.availability(t_simulation=50, mc_samples=200, seed=0)
    >>> share = result.criticalities.restoration_criticality_index.by_system
    >>> {node: round(share[node], 1) for node in sorted(share)}
    {'a': 0.5, 'b': 0.5}
    """

    by_system: Dict[Hashable, float]
    by_component: Dict[Hashable, float]


@dataclass
class Criticalities(_ResultMapping):
    """The importance/criticality measures from an availability simulation.

    ``RepairableRBD.availability`` attributes the system's behaviour to its
    nodes in four ways, each keyed by node name. Every measure is a ratio
    of totals summed over all the simulations, and is 0 where its
    denominator is 0 (e.g. the down-time measures when the system was never
    down).

    - Operational criticality index: ``up[i]`` is the time node i and the
      system were both up over the system's total up time (the share of
      the system's up time during which node i was up); ``down[i]`` is the
      time both were down over the system's total down time.
    - Intersection over union: ``up[i]`` is the time both were up over the
      time either was up; ``down[i]`` is the time both were down over the
      time either was down. It is 1 when node i's up (or down) periods
      coincide with the system's.
    - Failure criticality index: how often node i's failures took the
      system down, per system failure and per failure of node i (see
      [`FailureCriticalityIndex`][repyability.FailureCriticalityIndex]).
    - Restoration criticality index: how often node i's restorations
      brought the system back, per system restoration and per restoration
      of node i (see
      [`RestorationCriticalityIndex`][repyability.RestorationCriticalityIndex]).

    The first two have an entry for every node; the last two only for the
    nodes that failed, or were restored, at least once.

    Attributes
    ----------
    operational_criticality_index : UpDownImportance
        Time the system and a node were jointly up/down, over the system's
        up/down time.
    iou : UpDownImportance
        Intersection-over-union of a node's and the system's up/down
        intervals.
    failure_criticality_index : FailureCriticalityIndex
        How much each node drives system failures.
    restoration_criticality_index : RestorationCriticalityIndex
        How much each node drives system restorations.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> unit = {
    ...     "reliability": surv.Exponential.from_params([0.1]),
    ...     "repairability": surv.Exponential.from_params([1.0]),
    ... }
    >>> rbd = RepairableRBD(
    ...     [("s", "a"), ("a", "b"), ("b", "t")], {"a": unit, "b": unit}
    ... )
    >>> result = rbd.availability(t_simulation=50, mc_samples=200, seed=0)
    >>> crit = result.criticalities

    In series the system is up only while every node is up, but each node
    is down for only about half of the system's down time:

    >>> oci = crit.operational_criticality_index
    >>> {node: round(float(v), 4) for node, v in oci.up.items()}
    {'a': 1.0, 'b': 1.0}
    >>> {node: round(float(v), 2) for node, v in oci.down.items()}
    {'a': 0.5, 'b': 0.55}
    >>> crit["iou"] is crit.iou  # dict-style access also works
    True
    """

    operational_criticality_index: UpDownImportance
    iou: UpDownImportance
    failure_criticality_index: FailureCriticalityIndex
    restoration_criticality_index: RestorationCriticalityIndex


@dataclass
class ConditionalRun(_ResultMapping):
    """How a run's expected values were taken given its modules' histories:
    ``RepairableRBD.availability`` or ``cost`` on a system with
    dependent modules, by default or with ``conditional=True``.

    The modules are the nodes whose values over time the exact methods do
    not work out (a standby group of other lives, a nested RBD that needs
    simulating, imperfect repair, a maintenance group's members, the nodes
    limited repair crews serve). Every other node is independent of them,
    so each simulation's *expected* values given its modules' histories
    are worked out exactly (the system given each joint state of the
    modules, once). Their mean, and its interval
    (``mean_availability_interval``, the cost's ``mean_interval``), estimate
    the window's expected values without bias, and more precisely than the
    simulations' own values, whose randomness from the other nodes is gone.

    By default (``whole``) the whole system is simulated, as a plain run
    simulates it, and only the means (``mean_availability``, the cost's
    ``mean`` and breakdowns) and their intervals take the simulations'
    expected values given their modules (``uptimes``, ``costs``):
    everything else in the result, the spread included, is the
    simulations' own (``sample_mean_availability``, the cost's
    ``sample_mean``). With ``conditional=True`` only the modules are
    simulated, which costs only their events: the result's own values are
    then the expected ones, whose spread is less than a window's own, so
    it gives no percentiles.

    Attributes
    ----------
    modules : tuple
        The nodes simulated as modules, in the order of the RBD's
        components.
    states : int
        The joint states of the modules (each up or down) the simulations
        met: the system was worked out exactly given each. Just one, and
        the modules never changed state in the run: their outages were not
        sampled, and every simulation's expected values given them are the
        same, which says nothing of the error. The means and their
        intervals are then the simulations' own (``method="simulated"``)
        for a whole run, and have no error to give (``nan``) for a run of
        the modules alone, which a ``tolerance`` does not stop: run more
        simulations.
    availability_square : numpy.ndarray, optional
        With ``conditional=True``, at each time of the run's curve, the
        mean over the simulations of the square of each one's chance of
        being up then, for the curve's standard error
        (``AvailabilityResult.availability_se``); None otherwise.
    whole : bool
        Whether the whole system was simulated, by default False: True for
        the default run of a system with modules, whose means alone take
        the values below; False with ``conditional=True``.
    uptimes : numpy.ndarray, optional
        With ``whole``, each simulation's expected up time given its
        modules' histories, in order; None otherwise (with
        ``conditional=True`` they are the result's own ``uptimes``).
    costs : numpy.ndarray, optional
        With ``whole``, each simulation's expected cost given them, in
        order, if anything is priced; None otherwise.
    delivered : numpy.ndarray, optional
        With ``whole``, each simulation's expected fraction of the demand
        delivered given them, in order, if a demand was given; None
        otherwise (with ``conditional=True`` they are the result's own
        ``delivered``).
    """

    modules: Tuple[Hashable, ...]
    states: int
    availability_square: Optional[np.ndarray] = None
    whole: bool = False
    uptimes: Optional[np.ndarray] = None
    costs: Optional[np.ndarray] = None
    delivered: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        # A summary (#235): each simulation's values are in the arrays.
        values = self.uptimes if self.uptimes is not None else self.costs
        parts = [
            f"modules={self.modules!r}",
            f"states={self.states}",
            f"whole={self.whole}",
        ]
        if values is not None:
            parts.append(f"n_simulations={len(np.atleast_1d(values))}")
        return f"ConditionalRun({', '.join(parts)})"

    @property
    def informative(self) -> bool:
        """Whether the modules changed state in the run, so that the
        spread of the simulations' expected values given them estimates
        the error, or there are none, and the values are exact."""
        return self.states > 1 or not self.modules

    @property
    def unknown(self) -> bool:
        """Whether the error of the run's means is unknown: a run of the
        modules alone in which they never changed state."""
        return not self.whole and not self.informative


def _no_spread(conditional: Optional["ConditionalRun"], what: str) -> None:
    """Raise if the values of a run of the modules alone are asked for
    their spread (see ``ConditionalRun``)."""
    if conditional is not None and not conditional.whole:
        raise ValueError(
            f"A conditional run's values are each simulation's expected "
            f"value given its modules' histories (see ConditionalRun), whose "
            f"spread is less than a window's own: {what} needs the whole "
            "system simulated (leave out conditional=True)."
        )


@dataclass
class CostResult(_ResultMapping):
    """The simulated cost of running the system over a window.

    Returned by ``RepairableRBD.cost`` and as the ``cost`` of the
    [`AvailabilityResult`][repyability.AvailabilityResult] of a priced RBD.
    Each of the ``n_simulations`` replications of the availability
    simulation yields one *total cost over the window*: repair/replace
    costs charged at each component failure, plus the cost of each
    preventive replacement, plus any per-component downtime cost, plus the
    system-downtime cost. ``samples`` is that
    distribution — the point of simulating rather than stopping at the
    exact ``RepairableRBD.expected_cost_rate()`` is the spread:
    ``percentile(90)`` answers "what could a bad window cost", which a mean
    cannot.

    One expected value: ``mean`` is the run's estimate of the
    expected cost of a window, the one ``mean_interval`` gives an interval
    for, and ``cost_rate`` and the breakdowns follow it. By default it is
    exact where the exact methods work it out (``method="exact"``, see
    [`ControlVariate`][repyability.ControlVariate]), and otherwise taken
    given the histories of the system's modules where they apply
    (``"conditional"``, see
    [`ConditionalRun`][repyability.ConditionalRun]); else it is the
    simulations' own (``"simulated"``). The simulations' own mean, the
    average of ``samples``, is ``sample_mean`` whatever the method: with
    ``control_variate=False`` and ``conditional=False`` the two are the
    same.

    Two different uncertainties live here. ``std`` and ``percentile``
    describe how much the cost of a window *varies*; that is a property of
    the system and does not shrink with more replications. ``mean_se`` and
    ``mean_interval`` describe how precisely the *expected* cost has been
    estimated: 0 for an exact one, and otherwise a standard error that
    shrinks like ``1 / sqrt(n_simulations)``.

    Its repr summarises the run: the estimate, its standard error and
    method, the simulations' own mean and spread.

    Attributes
    ----------
    samples : numpy.ndarray
        Total cost of each replication over the window (length
        ``n_simulations``).
    t_simulation : float
        The window length each replication was run for.
    n_simulations : int
        The number of replications.
    by_category : dict
        The expected cost of a window split into ``"repair"`` and
        ``"replace"`` (both charged per failure; for a hidden failure, when
        an inspection finds it), ``"preventive"`` (charged per preventive
        replacement), ``"inspection"`` (charged per inspection),
        ``"component_downtime"``, ``"system_downtime"``, ``"setup"`` (a
        maintenance group's set-up cost, charged once per stop),
        ``"shutdown"`` and ``"crews"`` (the repair crews' salaries,
        ``crew_cost_rate``, the same in every replication), found as
        ``mean`` is: exact for an exact ``mean``, given the modules'
        histories for a conditional one, and otherwise the simulations' own
        means. They sum to ``mean``, but for a run controlled by a
        twin that is not the system itself (``control_variate=True``),
        whose breakdowns are the simulations' own and sum to
        ``sample_mean``.
    by_component : dict
        The expected cost attributable to each costed component (its
        repair, replace, preventive, inspection and own downtime cost; the
        system-downtime cost is not attributed to components), found as
        ``by_category`` is.
    acquisition_cost : float
        The one-off cost of buying the components (the sum of their
        ``"acquisition_cost"``), 0.0 if none is given. It is not a running
        cost, so it is *not* in ``samples`` or ``mean``: the cost of owning
        the system for one window from new is
        ``acquisition_cost + mean``.
    antithetic : bool
        Whether the replications ran in antithetic pairs (replications
        ``2i`` and ``2i + 1``; see ``RepairableRBD.availability``), by
        default False. Each sample is still a correct draw of a window's
        cost, but only the pairs are independent, so ``mean_se``,
        ``sample_se`` and ``mean_interval`` are worked out from the pairs'
        means.
    control_variate : ControlVariate, optional
        The exact twin the run was controlled by (see
        [`ControlVariate`][repyability.ControlVariate]): by default the
        system itself, where the exact methods work out its expected cost,
        whose ``mean`` is then that cost; with
        ``control_variate=True``, the system without what ties its
        components together, whose ``mean`` is the controlled estimate.
        ``samples`` and ``sample_mean`` stay the simulations' own. None
        otherwise.
    conditional : ConditionalRun, optional
        For a system with dependent modules (see
        [`ConditionalRun`][repyability.ConditionalRun]): by default
        (``whole``), ``mean`` is the mean of each simulation's expected
        cost given its modules' histories, while ``samples`` and
        ``sample_mean`` stay the simulations' own. With
        ``conditional=True``, ``samples`` are those expected costs, so
        ``mean`` is ``sample_mean``, and ``std`` and ``percentile`` refuse.
        None otherwise.
    lost_production_planned : float, optional
        The lost production (``downtime_cost_rate`` times the system's
        downtime) of the system's *planned* downtime, the simulations' own
        mean per window: while it is down only because blocks are in
        planned work (preventive maintenance or a test of a working unit
        that takes time, or a shut). See
        [`RepairableRBD.maintenance_effect`][repyability.RepairableRBD.maintenance_effect]
        for the definition, and its exact value. None for a result built
        without it (a run with ``conditional=True``).
    lost_production_unplanned : float, optional
        The same for the system's *unplanned* downtime: while it would
        still be down with every planned task, test and shut in progress
        finished. The two add up to the simulations' own mean of the
        ``"system_downtime"`` cost.

    Examples
    --------
    One component with MTTF 10 and MTTR 1, at 100 per repair, and 50 per
    hour of system downtime, over windows of 100 hours:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "c"), ("c", "t")],
    ...     {
    ...         "c": {
    ...             "reliability": surv.Exponential.from_params([0.1]),
    ...             "repairability": surv.Exponential.from_params([1.0]),
    ...             "repair_cost": 100.0,
    ...         }
    ...     },
    ...     downtime_cost_rate=50.0,
    ... )
    >>> result = rbd.cost(t_simulation=100.0, mc_samples=200, seed=0)

    One component's expected cost over a window is exact, so by default
    ``mean`` is that cost, with no error, and the breakdowns split it;
    the simulations' own mean and spread are beside it:

    >>> round(result.mean, 2), result.mean_se
    (1360.33, 0.0)
    >>> round(result.by_category["repair"], 2)  # 100 per failure
    909.92
    >>> round(result.by_category["system_downtime"], 2)  # 50 per hour down
    450.41
    >>> round(result.sample_mean, 2), round(result.std, 2)
    (1387.42, 436.54)
    >>> result.mean_interval(0.95).method
    'exact'

    The simulations' own estimate, and its interval, are a
    ``control_variate=False`` away:

    >>> own = rbd.cost(
    ...     t_simulation=100.0, mc_samples=200, seed=0, control_variate=False
    ... )
    >>> round(own.mean, 2), round(own.by_category["repair"], 2)
    (1387.42, 927.0)
    >>> interval = own.mean_interval(0.95)
    >>> interval.method, round(interval.lower, 2), round(interval.upper, 2)
    ('simulated', 1326.92, 1447.92)
    """

    samples: np.ndarray
    t_simulation: float
    n_simulations: int
    by_category: Dict[str, float]
    by_component: Dict[Hashable, float]
    acquisition_cost: float = 0.0
    antithetic: bool = False
    control_variate: Optional[ControlVariate] = None
    conditional: Optional[ConditionalRun] = None
    lost_production_planned: Optional[float] = None
    lost_production_unplanned: Optional[float] = None

    def _estimate(self) -> Tuple[float, float, str]:
        """The run's estimate of the expected cost of a window, its
        standard error and how it was found (see ``mean_interval``)."""
        conditional = self.conditional
        control = self.control_variate
        if control is not None:
            if control.itself:
                return control.exact, 0.0, "exact"
            values = control.controlled(self.samples)
            method = "control_variate"
        elif (
            conditional is not None
            and conditional.whole
            and conditional.informative
        ):
            assert conditional.costs is not None
            values = np.asarray(conditional.costs, dtype=float)
            method = "conditional"
        else:
            values = np.asarray(self.samples, dtype=float)
            # A run of the modules alone: its own values are theirs.
            method = (
                "conditional"
                if conditional is not None and not conditional.whole
                else "simulated"
            )
        error = montecarlo.standard_error(values, self.antithetic)
        if conditional is not None and conditional.unknown:
            # The modules never changed state (#215).
            error = math.nan
        return float(np.mean(values)), error, method

    @property
    def mean(self) -> float:
        """The run's estimate of the expected cost of a window: the
        estimate ``mean_interval`` gives, exact where the exact methods
        work it out, given the modules' histories where those apply, and
        otherwise the simulations' own, ``sample_mean`` (see the class's
        notes and ``mean_interval().method``).

        Returns
        -------
        float
            The estimated expected cost over the window.
        """
        return self._estimate()[0]

    @property
    def sample_mean(self) -> float:
        """The simulations' own mean cost over the window: the average of
        ``samples``, whatever ``mean`` is.

        Returns
        -------
        float
            The mean of ``samples``.
        """
        return float(np.mean(self.samples))

    @property
    def std(self) -> float:
        """Sample standard deviation of the window's total cost.

        How much the cost of one window varies from window to window (with
        ``ddof=1``, so it is nan, with a numpy warning, for a single
        replication).

        Returns
        -------
        float
            The standard deviation of ``samples``.

        Raises
        ------
        ValueError
            For a conditional run (see ``conditional``).
        """
        _no_spread(self.conditional, "the cost's standard deviation")
        return float(np.std(self.samples, ddof=1))

    @property
    def mean_se(self) -> float:
        """The standard error of ``mean``: how far it is likely to be from
        the true expected cost. 0.0 for an exact ``mean``; otherwise that of
        the values it is the mean of, ``std / sqrt(n_simulations)`` of the
        simulations' own (``sample_se``), controlled or conditional ones;
        for an antithetic run, of the pairs' means. nan where it cannot be
        known (fewer than two simulations, or a conditional run whose
        modules never changed state).

        Returns
        -------
        float
            The standard error of the mean.
        """
        return self._estimate()[1]

    @property
    def sample_se(self) -> float:
        """The standard error of ``sample_mean``, ``std / sqrt(
        n_simulations)`` (for an antithetic run, of the pairs' means; nan
        for fewer than two).

        Returns
        -------
        float
            The standard error of the simulations' own mean.
        """
        return montecarlo.standard_error(self.samples, self.antithetic)

    def mean_interval(self, confidence: float = 0.95) -> ConfidenceInterval:
        """Confidence interval for the expected total cost over the window.

        Around ``mean``, with standard error ``mean_se``: by the central
        limit theorem a mean of simulations' values is normal, so the
        interval is ``mean +/- z * mean_se`` for the normal quantile ``z``
        of ``confidence``, its lower bound clipped at 0; an exact ``mean``
        has no error, and the interval is that value. Use it to judge
        whether ``mc_samples`` was large enough; for the range a single
        window's cost could fall in, use ``percentile`` instead. Its
        ``method`` says how ``mean`` was found: ``"exact"``, by the exact
        methods (a ``control_variate`` that is the system itself, see
        [`ControlVariate`][repyability.ControlVariate]);
        ``"control_variate"``, the simulations' values controlled by an
        exact twin; ``"conditional"``, each simulation's expected cost
        given its modules' histories (see
        [`ConditionalRun`][repyability.ConditionalRun]); ``"simulated"``,
        the simulations' own.

        Parameters
        ----------
        confidence : float, optional
            The confidence level, strictly between 0 and 1, by default 0.95.

        Returns
        -------
        ConfidenceInterval
            The estimate (``mean``), bounds, standard error, sample count
            and method.

        Raises
        ------
        ValueError
            If ``confidence`` is not strictly between 0 and 1.
        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        if self.control_variate is not None and self.control_variate.itself:
            return self.control_variate._exactly(confidence, len(self.samples))
        estimate, standard_error, method = self._estimate()
        z = float(ndtri(0.5 + confidence / 2.0))
        unknown = np.isnan(standard_error)
        return ConfidenceInterval(
            estimate=estimate,
            lower=(
                np.nan if unknown else max(0.0, estimate - z * standard_error)
            ),
            upper=np.nan if unknown else estimate + z * standard_error,
            confidence=confidence,
            standard_error=standard_error,
            n_samples=len(self.samples),
            method=method,
        )

    @property
    def cost_rate(self) -> float:
        """The expected cost per unit time over the window, ``mean /
        t_simulation``; it converges to the exact
        ``RepairableRBD.expected_cost_rate()`` as the window grows.

        Over a short window it differs from the long-run rate because every
        simulation starts with all components working.

        Returns
        -------
        float
            The mean cost per unit time over the window.
        """
        return self.mean / self.t_simulation

    def percentile(self, q) -> float:
        """The ``q``-th percentile of the window's total cost (e.g.
        ``percentile(90)`` for a planning-case budget).

        Computed from ``samples`` with ``numpy.percentile`` (linear
        interpolation between samples).

        Parameters
        ----------
        q : float
            The percentile, between 0 and 100: ``q`` strictly between 0
            and 1 warns, as it is more likely a fraction meant.

        Returns
        -------
        float
            The cost below which about ``q`` percent of the simulated
            windows fall.

        Raises
        ------
        ValueError
            If ``q`` is outside ``[0, 100]``, or for a conditional run (see
            ``conditional``).
        """
        _no_spread(self.conditional, "a percentile of the cost")
        _on_percent_scale(q, "percentile")
        return float(np.percentile(self.samples, q))

    def __repr__(self) -> str:
        # A summary (#223, #235): the samples are in ``samples``.
        estimate, error, method = self._estimate()
        parts = [
            f"mean={estimate:.6g}",
            f"mean_se={error:.3g}",
            f"method={method!r}",
            f"sample_mean={self.sample_mean:.6g}",
        ]
        if self.conditional is None or self.conditional.whole:
            if len(self.samples) > 1:
                parts.append(f"std={float(np.std(self.samples, ddof=1)):.6g}")
        parts += [
            f"n_simulations={self.n_simulations}",
            f"t_simulation={self.t_simulation:g}",
        ]
        if self.acquisition_cost:
            parts.append(f"acquisition_cost={self.acquisition_cost:g}")
        return f"{type(self).__name__}({', '.join(parts)})"


@dataclass
class ExpectedEvents(_ResultMapping):
    """What a system is expected to do over a window from new: returned by
    ``RepairableRBD.expected_events``.

    Every value is exact (numerical, with no simulation): the mean of what
    ``RepairableRBD.availability`` counts in each simulation of the window,
    and divides by ``n_simulations``. Events at the window's end itself
    fall outside it, as in the simulation. Each value is a float for one
    window, or an array in the shape of the windows given.

    Attributes
    ----------
    window : float or numpy.ndarray
        The window's length, from new.
    system_failures : float or numpy.ndarray
        The expected number of system failures in the window (changes from
        up to down caused by a failure, including the zero-length outages
        an instantly repaired component causes).
    system_planned_outages : float or numpy.ndarray
        The expected number of planned outages of the system: changes from
        up to down caused by preventive maintenance that takes time.
    system_downtime : float or numpy.ndarray
        The expected time the system is down in the window,
        ``window * mission_unavailability(window)``.
    node_failures : dict
        Each component's expected number of failures (a nested RBD's: its
        system failures).
    node_corrective : dict
        Each component's expected number of corrective actions, at each of
        which ``repair_cost`` and ``replace_cost`` are charged: its failures,
        or for hidden failures, those found by a test in the window (a
        nested RBD's: its system failures).
    node_preventive : dict
        Each component's expected number of preventive replacements (age or
        block), at each of which its preventive cost is charged (a nested
        RBD's: its planned outages, as the simulation counts them for the
        node; its own components' maintenance is counted by its own
        ``expected_events``).
    node_inspections : dict
        Each component's expected number of tests (of hidden failures).
    node_downtime : dict
        Each component's expected time down in the window (with a
        shutdown, the time it holds the component off line included).
    shutdowns : float or numpy.ndarray
        The number of shuts of the diagram's ``shutdowns`` that start in
        the window (0 without shutdowns). A shut is down time of the
        system (``system_downtime``) and, where it takes the system down
        from up, one of its planned outages.
    system_planned_downtime : float or numpy.ndarray, optional
        The part of ``system_downtime`` that is *planned*: the system down
        only because blocks are in planned work (preventive maintenance
        or a test of a working unit that takes time, or a shut). See
        [`RepairableRBD.maintenance_effect`][repyability.RepairableRBD.maintenance_effect]
        for the definition. None where the exact methods cannot tell the
        two apart (planned outages with limited repair crews or
        common-cause groups) or, with a warning, where that would take too
        many steps: ``availability`` simulates them.
    system_unplanned_downtime : float or numpy.ndarray, optional
        The rest of ``system_downtime``, *unplanned*: the system down
        because of failures, so that it would still be down with every
        planned task, test and shut in progress finished. The two add up
        to ``system_downtime``.
    node_planned_downtime : dict, optional
        Each component's part of its ``node_downtime`` in planned work
        (maintenance or a test that takes time, or held off line by a
        shut while it has not failed; a nested RBD's, its own planned
        downtime).
    node_unplanned_downtime : dict, optional
        Each component's time failed: in a repair, waiting for one, or
        failed unseen until a test finds it. The two add up to its
        ``node_downtime``.

    Examples
    --------
    One component with failure rate 0.1 and repair rate 1, over 10 time
    units, fails ``0.1 * (10 / 1.1 + 0.1 / 1.1 ** 2 * (1 - exp(-11)))``
    times on average:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "c"), ("c", "t")],
    ...     {
    ...         "c": {
    ...             "reliability": surv.Exponential.from_params([0.1]),
    ...             "repairability": surv.Exponential.from_params([1.0]),
    ...         }
    ...     },
    ... )
    >>> window = rbd.expected_events(10.0)
    >>> round(window.system_failures, 4)
    0.9174
    >>> round(window.node_downtime["c"], 3)
    0.826
    """

    window: Any
    system_failures: Any
    system_planned_outages: Any
    system_downtime: Any
    node_failures: Dict[Hashable, Any]
    node_corrective: Dict[Hashable, Any]
    node_preventive: Dict[Hashable, Any]
    node_inspections: Dict[Hashable, Any]
    node_downtime: Dict[Hashable, Any]
    shutdowns: Any = 0.0
    system_planned_downtime: Any = None
    system_unplanned_downtime: Any = None
    node_planned_downtime: Optional[Dict[Hashable, Any]] = None
    node_unplanned_downtime: Optional[Dict[Hashable, Any]] = None


@dataclass
class ExpectedVisits(_ResultMapping):
    """Where a system given by its states is expected to be over a window,
    and how often it moves: returned by ``MarkovModel.expected_visits``.

    Each value is a float for one window, or an array in the shape of the
    windows given.

    Attributes
    ----------
    window : float or numpy.ndarray
        The window's length, from the start.
    time : dict
        The expected time in each state, by state. They add up to the
        window.
    visits : dict
        The expected number of times each state is entered after the start,
        by state. (The state it starts in counts when it comes back to it.)
    moves : dict
        The expected number of each transition, by ``(from, to)``.
    """

    window: Any
    time: Dict[Hashable, Any]
    visits: Dict[Hashable, Any]
    moves: Dict[Tuple[Hashable, Hashable], Any]


@dataclass
class MarkovCost(_ResultMapping):
    """The expected cost of a system given by its states over a window:
    returned by ``MarkovModel.expected_cost``.

    Each value is a float for one window, or an array in the shape of the
    windows given.

    Attributes
    ----------
    window : float or numpy.ndarray
        The window's length, from the start.
    mean : float or numpy.ndarray
        The expected cost of the window (below 0, an income): the sum of
        ``by_state`` and ``by_move``.
    by_state : dict
        What the time in each priced state costs, by state.
    by_move : dict
        What each priced transition costs, by ``(from, to)``.
    discount_rate : float
        The continuous rate the costs were discounted at: with one above 0,
        every value is a present value.
    """

    window: Any
    mean: Any
    by_state: Dict[Hashable, Any]
    by_move: Dict[Tuple[Hashable, Hashable], Any]
    discount_rate: float = 0.0

    @property
    def cost_rate(self) -> Any:
        """The expected cost per unit of time over the window, ``mean /
        window`` (nan for a window of 0): over a long one,
        ``MarkovModel.expected_cost_rate()``, but for a discounted cost,
        whose rate falls away.

        Returns
        -------
        float or numpy.ndarray
            The cost rate for each window.
        """
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.divide(self.mean, self.window)
        return float(rate) if np.ndim(rate) == 0 else rate


@dataclass
class FirstFailureBounds(_ResultMapping):
    """Bounds on the probability that a repairable system runs to each
    time without a failure: returned by
    [`RepairableRBD.first_failure_bounds`][repyability.RepairableRBD.first_failure_bounds].

    With ``F(t)`` the probability of a system failure by ``t`` (or of the
    system down at the start), ``W(t)`` the expected number of system
    failures in ``[0, t)``, ``Q(t)`` the probability that the system is
    down at ``t`` and ``D`` that it is down in the state it starts from
    (none from new: a unit dead on arrival is a failure at 0):
    ``max(Q(0), Q(s)) <= F(t) <= D + W(t)`` for each ``s <= t`` given, so
    the reliability of the first failure, ``1 - F(t)``, lies in ``[lower,
    upper]``. Each value is a float for one time, or an array in the shape
    of the times given.

    Attributes
    ----------
    time : float or numpy.ndarray
        The times, from 0 (or from the state given).
    lower : float or numpy.ndarray
        The lower bound of the reliability: ``max(0, 1 - D - W(t))``
        (at 0 itself, ``W`` counts the failures of that instant). Close to
        the reliability while ``W(t)`` is well under 1.
    upper : float or numpy.ndarray
        The upper bound: ``1 - Q(s)`` at the largest unavailability at a
        time given up to ``t`` (and at 0). 1 where the system can be
        down for planned work (``planned_outages``), as it can then be
        down without having failed.
    expected_failures : float or numpy.ndarray
        ``W(t)``, as ``expected_events(t).system_failures``.
    unavailability : float or numpy.ndarray
        ``Q(t)``, as ``point_unavailability(t)``.
    planned_outages : bool
        Whether the diagram can be down for planned work (maintenance,
        tests or shuts that take time), so that ``upper`` is 1.
    """

    time: Any
    lower: Any
    upper: Any
    expected_failures: Any
    unavailability: Any
    planned_outages: bool


@dataclass
class RateBreakdown(_ResultMapping):
    """How fast a system's availability (or reliability) is changing at
    each time, and each node's part in it: returned by
    ``RepairableRBD.availability_rate`` and
    ``NonRepairableRBD.reliability_rate``.

    With independent nodes the system's value is multilinear in theirs, so
    its rate is the sum, over the nodes, of each one's Birnbaum importance
    times its own rate: ``rate`` is ``sum(node_rate.values())``, and a
    node's part says how much it is pulling the system down (negative) or
    up then. Where a scheduled event makes a node's availability jump (a
    block replacement or test that takes it off line), the system's may
    jump too: ``jumps`` holds the system's jumps, split among the nodes in
    ``node_jumps``, whose parts add up to them.

    Attributes
    ----------
    x : float or numpy.ndarray
        The times.
    rate : float or numpy.ndarray
        The system's rate of change at each time, per unit time: after
        anything that happens at it.
    node_rate : dict
        Each node's part in the rate.
    jump_times : numpy.ndarray
        The times, after 0 and up to the last of ``x``, at which a node's
        value jumps (and so the system's may).
    jumps : numpy.ndarray
        The system's jump at each.
    node_jumps : dict
        Each node's part in the jumps.

    Examples
    --------
    One unit, failing at rate 0.1 and repaired at rate 1, from new: its
    availability ``A(t) = (1 + 0.1 exp(-1.1 t)) / 1.1`` falls at
    ``0.1 exp(-1.1 t)``:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "c"), ("c", "t")],
    ...     {
    ...         "c": {
    ...             "reliability": surv.Exponential.from_params([0.1]),
    ...             "repairability": surv.Exponential.from_params([1.0]),
    ...         }
    ...     },
    ... )
    >>> round(rbd.availability_rate(1.0).rate, 5)  # -0.1 * exp(-1.1)
    -0.03329
    """

    x: Any
    rate: Any
    node_rate: Dict[Hashable, Any]
    jump_times: np.ndarray
    jumps: np.ndarray
    node_jumps: Dict[Hashable, np.ndarray]


@dataclass
class UncertaintyImportance(_ResultMapping):
    """Each uncertain input's part in the uncertainty of a system quantity:
    returned by ``NonRepairableRBD.uncertainty_importance``.

    The inputs are the uncertainties given (a node, a tuple of nodes of one
    population, a common-cause group's model), by the keys they were given
    under. Which input's uncertainty widens the interval most is where more
    data would narrow it most.

    Attributes
    ----------
    method : str
        ``"delta"`` (the delta method) or ``"sobol"`` (variance-based, from
        draws).
    variance : float or numpy.ndarray
        The quantity's variance over the inputs' uncertainty: the delta
        method's approximation, the sum of its parts, or the draws'.
    first_order : dict
        Each input's first-order share of the variance. The delta method's
        part, ``g^T Sigma g`` over the variance, ``g`` the quantity's
        gradient in the input's parameters and ``Sigma`` their covariance:
        the shares add up to 1. Sobol's first-order index,
        ``Var(E[Q | input]) / Var(Q)``: the share of the variance that
        knowing the input exactly would remove.
    total : dict
        Each input's total share: Sobol's total index,
        ``E[Var(Q | the others)] / Var(Q)``, which counts its interactions
        with the others too (a total well above the first-order share says
        the input matters through them). The delta method's, its part again
        (a linear approximation has no interactions).

    Examples
    --------
    >>> import surpyval as surv
    >>> import scipy.stats as st
    >>> from repyability import NonRepairableRBD
    >>> rbd = NonRepairableRBD(
    ...     [("s", "a"), ("a", "b"), ("b", "t")],
    ...     {
    ...         "a": surv.Exponential.from_params([0.01]),
    ...         "b": surv.Exponential.from_params([0.01]),
    ...     },
    ... )
    >>> rates = {
    ...     "a": {"failure_rate": st.uniform(0.005, 0.01)},
    ...     "b": {"failure_rate": st.uniform(0.008, 0.004)},
    ... }
    >>> parts = rbd.uncertainty_importance(10.0, rates)
    >>> {node: round(share, 3) for node, share in parts.first_order.items()}
    {'a': 0.862, 'b': 0.138}
    """

    method: str
    variance: Any
    first_order: Dict[Hashable, Any]
    total: Dict[Hashable, Any]


@dataclass
class ExpectedCost(_ResultMapping):
    """The expected cost of running a system over a window from new:
    returned by ``RepairableRBD.expected_cost``.

    Exact (numerical, with no simulation): the mean that
    ``RepairableRBD.cost`` estimates, by the same categories, from each
    category's expected events (see
    [`ExpectedEvents`][repyability.ExpectedEvents]) times its mean cost,
    and the expected downtimes times their rates. Each value is a float for
    one window, or an array in the shape of the windows given.

    Attributes
    ----------
    window : float or numpy.ndarray
        The window's length, from new.
    mean : float or numpy.ndarray
        The expected running cost of the window: the sum of
        ``by_category``.
    by_category : dict
        The expected cost of ``"repair"`` and ``"replace"`` (per corrective
        action), ``"preventive"`` (per preventive replacement),
        ``"inspection"`` (per test), ``"component_downtime"``,
        ``"system_downtime"``, ``"setup"`` (once per stop of a
        maintenance group), ``"shutdown"`` and ``"crews"`` (the repair
        crews' salaries), as in ``CostResult``.
    by_component : dict
        The expected cost attributable to each costed component (its
        repair, replace, preventive, inspection and own downtime cost).
    acquisition_cost : float
        The one-off cost of buying the components, not in ``mean``.
    discount_rate : float
        The continuous rate the costs were discounted at: with one
        above 0, every value but ``acquisition_cost`` (paid at the start)
        is a present value. By default 0.

    Examples
    --------
    One component with MTTF 10 and MTTR 1, at 100 per repair, and 50 per
    unit time of system downtime, over 100 time units:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "c"), ("c", "t")],
    ...     {
    ...         "c": {
    ...             "reliability": surv.Exponential.from_params([0.1]),
    ...             "repairability": surv.Exponential.from_params([1.0]),
    ...             "repair_cost": 100.0,
    ...         }
    ...     },
    ...     downtime_cost_rate=50.0,
    ... )
    >>> cost = rbd.expected_cost(100.0)
    >>> round(cost.mean, 2)  # cost() simulates about this, with its spread
    1360.33
    >>> round(cost.by_category["repair"], 2)  # 100 per failure
    909.92
    >>> round(cost.by_category["system_downtime"], 2)  # 50 per unit down
    450.41
    >>> round(cost.cost_rate, 2), round(rbd.expected_cost_rate(), 2)
    (13.6, 13.64)
    """

    window: Any
    mean: Any
    by_category: Dict[str, Any]
    by_component: Dict[Hashable, Any]
    acquisition_cost: float = 0.0
    discount_rate: float = 0.0

    @property
    def total(self) -> Any:
        """The cost of owning the system for the window from new:
        ``acquisition_cost + mean``.

        Returns
        -------
        float or numpy.ndarray
            The total cost for each window.
        """
        return self.acquisition_cost + self.mean

    @property
    def cost_rate(self) -> Any:
        """The mean cost per unit time over the window, ``mean / window``
        (nan for a window of 0); it approaches
        ``RepairableRBD.expected_cost_rate()`` as the window grows (but
        for a discounted cost, whose rate falls away).

        Returns
        -------
        float or numpy.ndarray
            The cost rate for each window.
        """
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.divide(self.mean, self.window)
        return float(rate) if np.ndim(rate) == 0 else rate


@dataclass(frozen=True)
class UpAndDownTimes(_ResultMapping):
    """An item's availability of one kind and the times it is made of: held
    by [`ItemAvailability`][repyability.ItemAvailability].

    An *outage* is a time down that the kind counts: a failure's repair,
    and, but for the inherent availability, planned work that takes time.
    ``availability`` is ``mean_up_time / (mean_up_time + mean_down_time)``.

    Attributes
    ----------
    availability : float
        The long-run share of the time it is up.
    unavailability : float
        The long-run share of the time it is down, worked out as itself, so
        that a small one keeps its precision.
    mean_up_time : float
        The mean time up between two outages: infinite if there are none.
    mean_down_time : float
        The mean length of an outage: 0 if there are none.
    """

    availability: float
    unavailability: float
    mean_up_time: float
    mean_down_time: float


@dataclass(frozen=True)
class ItemAvailability(_ResultMapping):
    """The three availabilities of one item, the system or a component:
    held by [`AvailabilityKinds`][repyability.AvailabilityKinds], whose
    ``definitions`` say what each is.

    Attributes
    ----------
    inherent : UpAndDownTimes
        With its repairs its only downtime.
    achieved : UpAndDownTimes
        With its repairs and its planned work.
    operational : UpAndDownTimes
        With all its downtime: those, and what they wait for.
    """

    inherent: UpAndDownTimes
    achieved: UpAndDownTimes
    operational: UpAndDownTimes


@dataclass(frozen=True)
class AvailabilityKinds(_ResultMapping):
    """A diagram's long-run availability by its named kinds, each with the
    up and down times it is made of: returned by
    [`RepairableRBD.availability_kinds`][repyability.RepairableRBD.availability_kinds].

    The three count more and more of the downtime: *inherent*, the repairs
    alone; *achieved*, the planned work too; *operational*, everything a
    job waits for before work on it starts as well (a component's own
    ``"repair_delay"``, a crew, the test that finds a hidden failure).

    Attributes
    ----------
    system : ItemAvailability
        The system's three, each from its structure over its components'
        of that kind.
    nodes : dict
        Each component's three.
    definitions : dict
        ``{kind: definition}`` for ``"inherent"``, ``"achieved"`` and
        ``"operational"``: what each is, and where it is defined.

    Examples
    --------
    A worked case of the US Department of Defense's primer on reliability,
    availability and maintainability (DoD 3235.1-H, 1982, Case Study 4-2):
    50 hours of operation between failures, half an hour to repair one,
    about 20 hours of delay before each repair, and 10 hours of planned
    work per 1,000 hours of operation (done here at the age of 50 ln 21
    hours, which is reached once in that time):

    >>> import math
    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> system = RepairableRBD(
    ...     [("s", "a"), ("a", "t")],
    ...     {
    ...         "a": {
    ...             "reliability": surv.Exponential.from_params([1 / 50]),
    ...             "repairability": surv.ExactEventTime.from_params([0.5]),
    ...             "repair_delay": 20.0,
    ...             "preventive": {
    ...                 "interval": 50 * math.log(21),
    ...                 "duration": 10.0,
    ...             },
    ...         }
    ...     },
    ... )
    >>> kinds = system.availability_kinds()
    >>> round(kinds.system.inherent.availability, 2)
    0.99
    >>> round(kinds.system.achieved.availability, 2)
    0.98
    >>> round(kinds.system.operational.availability, 3)
    0.704
    >>> outage = kinds.nodes["a"].operational
    >>> round(outage.mean_up_time, 2), round(outage.mean_down_time, 2)
    (47.62, 20.0)
    """

    system: ItemAvailability
    nodes: Dict[Hashable, ItemAvailability]
    definitions: Dict[str, str]


@dataclass
class MaintenanceEffect(_ResultMapping):
    """What a diagram's planned work does: how much of its downtime and
    lost production is planned and how much is from failures, and the
    failures, downtime and cost it saves against running to failure.
    Returned by
    [`RepairableRBD.maintenance_effect`][repyability.RepairableRBD.maintenance_effect].

    **Planned and unplanned.** The system is down *unplanned* at an
    instant if it would still be down with every planned task, test and
    shut in progress finished: if its structure, with every block in
    planned work counted as up, is down. Its *planned* downtime is the
    rest: down only because blocks are in planned work (preventive
    maintenance or a test of a working unit that takes time, or held off
    line by a shut). A block that has failed (in a repair, waiting for a
    crew, or failed unseen until a test finds it) is down unplanned, also
    while a shut holds it. Lost production (the system's
    ``downtime_cost_rate``) splits the same way, and a block's own
    downtime cost by its own state.

    **Against running to failure.** The same diagram with no planned work
    (no ``"preventive"`` task, no shutdowns, no maintenance groups; its
    tests of hidden failures kept, as a test does not avoid failures):
    ``*_without`` its values, and ``*_avoided`` or ``*_saved`` the plan's
    less them.

    Over a ``window`` each value is the expected total in it (from the
    state given); in the long run (``window`` None) each is per unit
    time: a downtime is a share of the time (an unavailability), failures
    and costs are rates.

    Attributes
    ----------
    window : float or None
        The window's length, or None for the long run.
    method : str
        ``"exact"`` (numerical, no simulation) or ``"simulated"``.
    system_downtime : float
        The system's expected downtime with the plan.
    system_planned_downtime : float
        Its planned part.
    system_unplanned_downtime : float
        Its unplanned part; the two add up to ``system_downtime``.
    lost_production : float
        ``downtime_cost_rate`` times ``system_downtime``.
    lost_production_planned : float
        Of the planned downtime.
    lost_production_unplanned : float
        Of the unplanned downtime.
    component_downtime_cost_planned : float
        The blocks' own downtime costs (their ``downtime_cost``) while in
        planned work; None when simulated.
    component_downtime_cost_unplanned : float
        While failed; None when simulated.
    node_planned_downtime : dict
        Each component's downtime in planned work; None when simulated.
    node_unplanned_downtime : dict
        Each component's time failed; None when simulated.
    system_failures : float
        The system's expected failures with the plan.
    system_failures_without : float
        Running to failure.
    system_failures_avoided : float
        ``system_failures_without - system_failures``.
    node_failures : dict
        Each component's expected failures with the plan (its corrective
        actions in the long run).
    node_failures_without : dict
        Running to failure.
    node_failures_avoided : dict
        Without less with.
    system_downtime_without : float
        The system's downtime running to failure.
    downtime_saved : float
        ``system_downtime_without - system_downtime`` (negative when the
        plan's own downtime is more than the failures' it saves).
    cost : float
        The expected running cost with the plan (a rate in the long run;
        0 with nothing priced).
    cost_without : float
        Running to failure.
    cost_saved : float
        ``cost_without - cost`` (negative when the plan costs more than it
        saves).
    mc_samples : int or None
        Simulated: the simulations of each diagram; None when exact.
    standard_errors : dict or None
        Simulated: the standard errors of ``downtime_saved`` and
        ``cost_saved``, from the differences of paired simulations (the
        two diagrams run with the same seed, so each simulation of the
        plan draws the lives the one without it draws, as far as their
        events agree); ``system_failures_avoided`` is the difference of
        the two runs' means. None when exact.

    Examples
    --------
    A pump under age replacement every 600 hours, each taking 8 hours,
    repaired in about 20 hours when it fails, at 100 an hour of lost
    production:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> pump = {
    ...     "reliability": surv.Weibull.from_params([1000.0, 3.0]),
    ...     "repairability": surv.Exponential.from_params([1 / 20.0]),
    ...     "preventive": {
    ...         "interval": 600.0,
    ...         "duration": surv.ExactEventTime.from_params([8.0]),
    ...     },
    ... }
    >>> rbd = RepairableRBD(
    ...     [("s", "p"), ("p", "t")], {"p": pump}, downtime_cost_rate=100.0
    ... )
    >>> effect = rbd.maintenance_effect()  # the long run
    >>> round(effect.system_planned_downtime, 5)  # share of the time
    0.01112
    >>> round(effect.system_unplanned_downtime, 5)
    0.0067
    >>> year = 8760.0
    >>> round(effect.system_failures * year, 2)  # failures a year
    2.93
    >>> round(effect.system_failures_avoided * year, 2)  # the plan avoids
    6.66
    >>> round(effect.lost_production_unplanned * year)  # a year
    5870
    """

    window: Optional[float]
    method: str
    system_downtime: float
    system_planned_downtime: float
    system_unplanned_downtime: float
    lost_production: float
    lost_production_planned: float
    lost_production_unplanned: float
    component_downtime_cost_planned: Optional[float]
    component_downtime_cost_unplanned: Optional[float]
    node_planned_downtime: Optional[Dict[Hashable, float]]
    node_unplanned_downtime: Optional[Dict[Hashable, float]]
    system_failures: float
    system_failures_without: float
    system_failures_avoided: float
    node_failures: Dict[Hashable, float]
    node_failures_without: Dict[Hashable, float]
    node_failures_avoided: Dict[Hashable, float]
    system_downtime_without: float
    downtime_saved: float
    cost: float
    cost_without: float
    cost_saved: float
    mc_samples: Optional[int] = None
    standard_errors: Optional[Dict[str, float]] = None


@dataclass
class ExpectedNPV(_ResultMapping):
    """What running a system is worth, over a horizon from new or from a
    state: returned by ``RepairableRBD.expected_npv``.

    In plain terms: the net present value (NPV) is what the system earns
    while it works, less what it costs to own and run, each amount counted
    at what it is worth now (an amount ``t`` from now is worth
    ``exp(-r t)`` of itself). It is the average over every way the
    failures could fall, worked out exactly (no simulation) from the
    expected number of events and the expected time up: the average of
    the present values is the present value of the averages. It says
    nothing of the spread; a bad run can lose what the average gains.

    The equivalent annual cost (``eac``) is the steady cost per unit time
    over the horizon that is worth the same as all the costs: the figure to
    compare plans of different lengths or lives. With no discounting it
    is the total cost over the horizon divided by its length.

    Attributes
    ----------
    horizon : float
        The length of time valued, in the models' unit.
    discount_rate : float
        The continuous rate per unit time the amounts were discounted at
        (0: not discounted).
    value_rate : float
        The value earned per unit time while the system works (NaN with
        a ``value_schedule``).
    npv : float
        The expected net present value: ``value - cost``.
    value : float
        The present value of what the system earns while it works.
    cost : float
        The present value of every cost: the running costs and the
        acquisition cost (paid at the start).
    eac : float
        The equivalent annual cost: ``cost`` divided by the
        ``annuity_factor``, per unit of the models' time: the level
        annuity at ``discount_rate`` worth the costs, so with real rates a
        level real annuity.
    undiscounted_npv : float
        The same sum with no discounting.
    undiscounted_value : float
        The expected time up times ``value_rate``, undiscounted.
    undiscounted_cost : float
        The expected cost over the horizon with no discounting, with the
        acquisition cost.
    cost_by_category : dict
        The present value of the cost in each category (``"repair"``,
        ``"replace"``, ``"preventive"``, ``"inspection"``,
        ``"component_downtime"``, ``"system_downtime"``, ``"setup"``,
        ``"shutdown"``, ``"crews"`` and ``"acquisition"``), as positive
        amounts.
    cost_by_component : dict
        The present value of the cost attributable to each costed
        component, with its acquisition cost.
    period_ends : list
        Where each period of the cash-flow table ends, in the models'
        time: the last is the horizon.
    salvage : float
        The present value of the salvage credited at the end (the
        retirement, or the horizon); 0 with none.
    undiscounted_salvage : float
        The salvage, not discounted.
    retire_at : float or None
        When the system is retired, before the horizon: nothing is earned
        or spent after it. None if it runs to the horizon.
    retired_units : dict or None
        Each unit retired alone (``retire_at={node: t}``): its time
        (``"at"``) and what it is taken as from then (``"as"``,
        ``"failed"`` or ``"junction"``); None with none.
    rate_sensitivity : float or None
        How the NPV moves with the continuous discount rate, ``d npv /
        d r``, per unit of the rate per unit time (times a change of
        rate, the NPV's change), from
        ``expected_npv(rate_sensitivity=True)``; None otherwise. It is
        negative where the value earned outweighs the costs, as a higher
        rate shrinks the later earnings.
    rate_sensitivity_error : float or None
        An estimate of the error of ``rate_sensitivity``, from the
        differences it is worked out from (see ``expected_npv``); None
        with no ``rate_sensitivity``.
    rate_basis : str
        ``"nominal"`` or ``"real"``: what ``discount_rate`` and the
        growths are in. With ``"real"`` and an ``inflation``, the
        undiscounted amounts are nominal (grown by it too); the present
        values are the same either way.
    inflation : float or None
        The continuous inflation per unit time real rates were made
        nominal with; None when not given.
    escalation : dict
        Each stream's growth per unit time, as given (a cost category, a
        component, ``"value"`` or ``"salvage"``): an amount at ``t`` is
        its price times ``exp(g t)``. Empty with none.
    value_schedule : ValueSchedule or None
        The value earned as steps, when given one (``value_rate`` is
        then NaN); None for a single rate.
    cash_flows : list
        The cash-flow table: one dict per period, category and component
        with something in it, with ``period`` (from 1), ``start``, ``end``,
        ``category`` (a cost category, ``"value"`` or ``"salvage"``),
        ``component`` (None for value, the system's salvage, its downtime
        and a group's set-up),
        ``present_value`` and ``undiscounted``, both signed: costs negative,
        value and salvage positive. The ``present_value`` of all rows add up
        to ``npv``. Costs given by period and category are the exact
        increments of the expected cost; the table is for applying your own
        tax, depreciation and financial-year conventions outside the package.

    Examples
    --------
    A pump earning 10 per hour while it works, failing on average every
    1000 hours, repaired in 10 at 500 per repair, bought for 20,000,
    valued over 5 years of 8,760 hours at 8% a year:

    >>> import math
    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "p"), ("p", "t")],
    ...     {
    ...         "p": {
    ...             "reliability": surv.Exponential.from_params([1e-3]),
    ...             "repairability": surv.Exponential.from_params([0.1]),
    ...             "repair_cost": 500.0,
    ...             "acquisition_cost": 20000.0,
    ...         }
    ...     },
    ... )
    >>> r = math.log(1.08) / 8760  # per hour
    >>> result = rbd.expected_npv(
    ...     5 * 8760.0, discount_rate=r, value_rate=10.0, periods=5
    ... )
    >>> round(result.npv), round(result.value), round(result.cost)
    (321975, 359974, 37999)
    >>> round(result.eac * 8760)  # per year
    9155
    """

    horizon: float
    discount_rate: float
    value_rate: float
    npv: float
    value: float
    cost: float
    eac: float
    undiscounted_npv: float
    undiscounted_value: float
    undiscounted_cost: float
    cost_by_category: Dict[str, float]
    cost_by_component: Dict[Hashable, float]
    period_ends: List[float]
    cash_flows: List[Dict[str, Any]]
    salvage: float = 0.0
    undiscounted_salvage: float = 0.0
    retire_at: Optional[float] = None
    rate_sensitivity: Optional[float] = None
    rate_sensitivity_error: Optional[float] = None
    rate_basis: str = "nominal"
    inflation: Optional[float] = None
    escalation: Dict[Hashable, float] = field(default_factory=dict)
    value_schedule: Any = None
    retired_units: Optional[Dict[Hashable, Dict[str, Any]]] = None

    @property
    def annuity_factor(self) -> float:
        """What one unit of cost per unit time, steady over the horizon
        (to the retirement, with a ``retire_at``), is worth now:
        ``(1 - exp(-r H)) / r`` for the ``discount_rate`` ``r`` and the
        ``horizon`` ``H``, and ``H`` with none.

        Returns
        -------
        float
            The factor ``eac`` divides the cost by.
        """
        length = self.horizon if self.retire_at is None else self.retire_at
        if not self.discount_rate:
            return length
        return float(
            -np.expm1(-self.discount_rate * length) / self.discount_rate
        )


def _order_statistic(ordered: np.ndarray, p: float) -> float:
    """The ``p`` quantile of the sorted values ``ordered``: the smallest
    value with at least a share ``p`` of them at or below it (the
    ``ceil(p n)``-th, at least the first)."""
    from repyability.value._risk import quantile

    return quantile(ordered, p)


@dataclass
class NPVDistribution(_ResultMapping):
    """The net present value of each simulated run of a system over a
    horizon, and their spread: returned by
    ``RepairableRBD.npv_distribution``.

    In plain terms: [`ExpectedNPV`][repyability.ExpectedNPV] is the
    average over every way the failures could fall; this is how far one
    run, the one you will live through, can fall from it. ``p10`` is the
    value nine runs in ten beat, ``probability_below_hurdle`` the chance
    of ending below a value you must reach, and ``cvar`` the average of
    the worst ``tail`` of the runs: a plan with a slightly lower mean and
    a much better worst case is often the one to choose.

    Each run's NPV is its value earned while the system was up less every
    cost it met, each discounted at the time it fell (``exp(-r t)``), the
    acquisition costs paid at the start. ``mean`` estimates the expected
    NPV, within ``mean_interval()``; the percentiles and ``cvar`` describe
    the runs and do not shrink with more of them.

    Attributes
    ----------
    horizon : float
        The length of time valued, in the models' unit.
    discount_rate : float
        The continuous rate per unit time the amounts were discounted at.
    value_rate : float
        The value earned per unit time while the system works (NaN with
        a ``value_schedule``).
    samples : numpy.ndarray
        Each run's net present value: ``value_samples - cost_samples``,
        plus ``contract_samples`` with a contract.
    value_samples : numpy.ndarray
        Each run's present value earned while the system worked.
    cost_samples : numpy.ndarray
        Each run's present value of every cost, the acquisition included.
    mean : float
        The runs' mean NPV: the estimate of the expected NPV.
    value : float
        The runs' mean present value earned.
    cost : float
        The runs' mean present cost.
    undiscounted_npv : float
        The runs' mean NPV with no discounting.
    undiscounted_value : float
        The runs' mean value earned, undiscounted.
    undiscounted_cost : float
        The runs' mean cost, undiscounted, with the acquisition costs.
    cost_by_category : dict
        The runs' mean present cost in each category, as for
        ``ExpectedNPV``.
    cost_by_component : dict
        The runs' mean present cost of each costed component, with its
        acquisition cost.
    p10 : float
        The 10th percentile of the runs' NPVs (see ``percentile``).
    p50 : float
        Their median, the 50th percentile.
    p90 : float
        Their 90th percentile.
    hurdle : float or None
        The value the NPV is compared with, if given.
    probability_below_hurdle : float or None
        The share of the runs whose NPV is below ``hurdle`` (None without
        one).
    tail : float
        The share of the runs ``cvar`` averages.
    cvar : float
        The conditional value at risk: the mean NPV of the worst ``tail``
        of the runs (the ``ceil(tail n)`` lowest).
    n_simulations : int
        How many runs.
    seed : int
        The seed of the runs (drawn when none was given), to repeat them.
    engine : str
        The engine that simulated them: ``"python"`` or ``"numba"``.
    priced_at_mean : list
        The components with a cost given as a distribution: each such
        cost is charged at its mean, so the spread is that of the events
        alone.
    contract : dict or None
        The ``AvailabilityContract``'s terms (its ``to_dict()``), if one
        was given.
    contract_samples : numpy.ndarray or None
        Each run's present value of the contract's payments, a category
        of its own: bonuses positive, penalties negative, each paid at
        its period's end (None without a contract).
    contract_payoff : float
        The runs' mean present value of the contract's payments (0
        without a contract).
    undiscounted_contract_payoff : float
        The runs' mean total of the contract's payments, undiscounted.
    period_ends : list of float or None
        The ends of the contract's periods.
    period_availability : numpy.ndarray or None
        Each run's availability in each of the contract's periods, one
        row a run: the share of the period the system was up.
    rate_basis : str
        ``"nominal"`` or ``"real"``, as for ``ExpectedNPV``.
    inflation : float or None
        The continuous inflation per unit time real rates were made
        nominal with; None when not given.
    escalation : dict
        Each stream's growth per unit time, as given (see
        ``ExpectedNPV``); empty with none.
    value_schedule : ValueSchedule or None
        The value earned as steps, when given one (``value_rate`` is
        then NaN); None for a single rate.
    salvage : float
        The present value of the salvage the components' plans credit at
        the end (their own ``"salvage"``, as a number), the same in every
        run and in ``samples``; 0 with none.
    undiscounted_salvage : float
        That salvage, not discounted.
    retire_at : float or None
        When a plan's own ``"retire_at"`` ended the runs before the
        horizon (``horizon`` is then that time); None otherwise.

    Examples
    --------
    A pump earning 10 per hour while it works, failing on average every
    1000 hours, repaired in 10 at 500 per repair, bought for 20,000,
    valued over 5 years of 8,760 hours at 8% a year:

    >>> import math
    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "p"), ("p", "t")],
    ...     {
    ...         "p": {
    ...             "reliability": surv.Exponential.from_params([1e-3]),
    ...             "repairability": surv.Exponential.from_params([0.1]),
    ...             "repair_cost": 500.0,
    ...             "acquisition_cost": 20000.0,
    ...         }
    ...     },
    ... )
    >>> r = math.log(1.08) / 8760  # per hour
    >>> runs = rbd.npv_distribution(
    ...     5 * 8760.0, discount_rate=r, value_rate=10.0, mc_samples=2000,
    ...     seed=1, hurdle=320_000,
    ... )
    >>> round(runs.mean), round(runs.p10), round(runs.p90)
    (322045, 317651, 326267)
    >>> round(runs.probability_below_hurdle, 3), round(runs.cvar)
    (0.268, 315980)
    """

    horizon: float
    discount_rate: float
    value_rate: float
    samples: np.ndarray
    value_samples: np.ndarray
    cost_samples: np.ndarray
    mean: float
    value: float
    cost: float
    undiscounted_npv: float
    undiscounted_value: float
    undiscounted_cost: float
    cost_by_category: Dict[str, float]
    cost_by_component: Dict[Hashable, float]
    p10: float
    p50: float
    p90: float
    hurdle: Optional[float]
    probability_below_hurdle: Optional[float]
    tail: float
    cvar: float
    n_simulations: int
    seed: Any
    engine: str
    priced_at_mean: List[Hashable]
    contract: Optional[Dict[str, Any]] = None
    contract_samples: Optional[np.ndarray] = None
    contract_payoff: float = 0.0
    undiscounted_contract_payoff: float = 0.0
    period_ends: Optional[List[float]] = None
    period_availability: Optional[np.ndarray] = None
    rate_basis: str = "nominal"
    inflation: Optional[float] = None
    escalation: Dict[Hashable, float] = field(default_factory=dict)
    value_schedule: Any = None
    salvage: float = 0.0
    undiscounted_salvage: float = 0.0
    retire_at: Optional[float] = None

    @property
    def std(self) -> float:
        """The standard deviation of the runs' NPVs (nan for one run).

        Returns
        -------
        float
            How much one run's NPV varies.
        """
        if self.samples.size < 2:
            return math.nan
        return float(np.std(self.samples, ddof=1))

    def mean_interval(self, confidence: float = 0.95) -> ConfidenceInterval:
        """A confidence interval for the expected NPV: ``mean +/- z *
        std / sqrt(n)``, by the central limit theorem, for the normal
        quantile ``z`` of ``confidence``. It says how well the runs pin
        the average down; for the range one run falls in, use
        ``percentile``.

        Parameters
        ----------
        confidence : float, optional
            The confidence level, strictly between 0 and 1, by default 0.95.

        Returns
        -------
        ConfidenceInterval
            The mean, its bounds, standard error and the number of runs.

        Raises
        ------
        ValueError
            If ``confidence`` is not strictly between 0 and 1.
        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        se = montecarlo.standard_error(self.samples, False)
        z = montecarlo.z_value(confidence)
        return ConfidenceInterval(
            estimate=self.mean,
            lower=self.mean - z * se,
            upper=self.mean + z * se,
            confidence=confidence,
            standard_error=se,
            n_samples=int(self.samples.size),
            method="simulated",
        )

    def percentile(self, q: float) -> float:
        """The ``q``-th percentile of the runs' NPVs: the lowest run's
        NPV with at least ``q`` percent of the runs at or below it (an
        order statistic, the ``ceil(q n / 100)``-th lowest, no
        interpolation).

        Parameters
        ----------
        q : float
            The percentile, more than 0 and at most 100: ``q`` strictly
            between 0 and 1 warns, as it is more likely a fraction meant.

        Returns
        -------
        float
            The NPV.

        Raises
        ------
        ValueError
            If ``q`` is not in ``(0, 100]``.
        """
        p = self._share(q)
        return _order_statistic(np.sort(self.samples), p)

    def percentile_interval(
        self, q: float, confidence: float = 0.95
    ) -> Tuple[float, float]:
        """A confidence interval for the ``q``-th percentile of the NPV, by
        the binomial method (distribution-free): order statistics ``l``
        and ``u`` such that the percentile lies between them with at
        least ``confidence``, as the number of runs below it is binomial.
        A bound the runs are too few to give is ``-inf`` or ``inf``.

        Parameters
        ----------
        q : float
            The percentile, as for ``percentile``.
        confidence : float, optional
            The confidence level, strictly between 0 and 1, by default 0.95.

        Returns
        -------
        tuple of float
            The lower and upper bounds.

        Raises
        ------
        ValueError
            If ``q`` or ``confidence`` is out of range.
        """
        from scipy.stats import binom

        p = self._share(q)
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        ordered = np.sort(self.samples)
        n = ordered.size
        alpha = 1.0 - confidence
        low = int(binom.ppf(alpha / 2.0, n, p))
        high = int(binom.ppf(1.0 - alpha / 2.0, n, p)) + 1
        lower = float(ordered[low - 1]) if low >= 1 else -math.inf
        upper = float(ordered[high - 1]) if high <= n else math.inf
        return lower, upper

    def probability_below(self, hurdle: float) -> float:
        """The share of the runs whose NPV is below ``hurdle``.

        Parameters
        ----------
        hurdle : float
            The value to reach.

        Returns
        -------
        float
            The estimated chance of ending below it.
        """
        return float(np.mean(self.samples < float(hurdle)))

    @staticmethod
    def _share(q) -> float:
        _on_percent_scale(q, "percentile")
        q = float(q)
        if not 0.0 < q <= 100.0:
            raise ValueError(
                "The percentile must be more than 0 and at most 100; got "
                f"{q!r}."
            )
        return q / 100.0

    def __repr__(self) -> str:
        # A summary (#235): the runs are in ``samples``.
        parts = [
            f"mean={self.mean:.6g}",
            f"p10={self.p10:.6g}",
            f"p50={self.p50:.6g}",
            f"p90={self.p90:.6g}",
            f"cvar={self.cvar:.6g}",
            f"tail={self.tail:g}",
        ]
        if self.hurdle is not None:
            parts.append(
                f"probability_below_hurdle={self.probability_below_hurdle:.4g}"
            )
        if self.contract is not None:
            parts.append(f"contract_payoff={self.contract_payoff:.6g}")
        parts += [
            f"n_simulations={self.n_simulations}",
            f"horizon={self.horizon:g}",
        ]
        return f"NPVDistribution({', '.join(parts)})"


@dataclass
class NPVComparison(_ResultMapping):
    """How much more one plan is worth than another, run by run, on the
    same random numbers: returned by ``RepairableRBD.compare_npv``.

    In plain terms: both plans are simulated with the same failures and
    repairs wherever they share a component (the same random numbers),
    so each run's difference comes from how the plans differ, not from
    luck. The difference is then known far more precisely than either
    plan's value: compare ``interval.standard_error`` with
    ``independent_standard_error``, what two independent runs of the
    same size would give.

    Attributes
    ----------
    differences : numpy.ndarray
        Each run's NPV of this plan less the other's.
    mean : float
        The mean difference: the estimate of the expected one.
    interval : ConfidenceInterval
        The mean difference with its standard error and normal
        confidence interval (not clipped: it may be negative).
    probability_other_better : float
        The share of runs in which the other plan's NPV is higher.
    independent_standard_error : float
        The standard error the mean difference would have from two
        independent runs of the same size: the two plans' own standard
        errors combined.
    this : NPVDistribution
        This plan's runs.
    other : NPVDistribution
        The other plan's runs.
    n_simulations : int
        How many runs of each plan.
    seed : int
        The seed both plans' runs were made from.
    """

    differences: np.ndarray
    mean: float
    interval: ConfidenceInterval
    probability_other_better: float
    independent_standard_error: float
    this: NPVDistribution
    other: NPVDistribution
    n_simulations: int
    seed: Any

    def __repr__(self) -> str:
        # A summary (#235): the runs are in ``differences``.
        return (
            f"NPVComparison(mean={self.mean:.6g}, "
            f"standard_error={self.interval.standard_error:.4g}, "
            f"probability_other_better={self.probability_other_better:.4g}, "
            f"n_simulations={self.n_simulations})"
        )


@dataclass
class ReliabilityRedundancyAllocation(_ResultMapping):
    """The component reliability and number of copies chosen for each
    node by ``NonRepairableRBD.allocate_reliability_redundancy``.

    Attributes
    ----------
    units : dict
        The number of active copies of each node.
    component_reliability : dict
        The reliability chosen for each node's components (every copy of a
        node is the same).
    reliability : float
        The system reliability.
    cost : float
        The total of the ``"cost"`` resource (or of the first resource).
    resources : dict
        The total of each resource the copies use.

    Examples
    --------
    >>> import math
    >>> from surpyval import FixedEventProbability
    >>> from repyability import NonRepairableRBD
    >>> rbd = NonRepairableRBD(
    ...     [("s", "a"), ("a", "t")],
    ...     {"a": FixedEventProbability.from_params(0.1)},
    ... )
    >>> def cost(r, n):
    ...     return n * (10 + (-1 / math.log(r)) ** 1.5)
    >>> best = rbd.allocate_reliability_redundancy(
    ...     {"a": cost}, budget=50, bounds=(0.5, 0.999)
    ... )
    >>> best.units, round(best.component_reliability["a"], 3)
    ({'a': 3}, 0.754)
    >>> round(best.reliability, 4), round(best.cost, 4)
    (0.9851, 50.0)
    """

    units: Dict[Hashable, int]
    component_reliability: Dict[Hashable, float]
    reliability: float
    cost: float
    resources: Dict[Hashable, float]


@dataclass
class RedundancyAllocation(_ResultMapping):
    """The result of ``NonRepairableRBD.allocate_redundancy()``.

    The chosen number of copies of each costed node, with the system
    reliability and total cost that allocation gives. Like the other result
    types it is also a read-only mapping of its fields.

    Attributes
    ----------
    units : dict
        How many identical copies of each costed node to fit in active
        parallel. Always at least 1: the original unit.
    reliability : float
        The system reliability with that allocation (at the mission time
        ``t``, for a time-varying RBD).
    cost : float
        Total cost of the allocation, ``sum(costs[node] * units[node])``.
        Every copy is costed, including the original. With several
        resources, the total of the one a target minimised, of
        ``"cost"``, or of the first resource.
    method : str
        ``"exact"`` (a proven optimum) or ``"greedy"`` (a fast heuristic
        solution, usually but not always optimal).
    resources : dict
        The total of every resource the copies use, keyed by resource
        (``{"cost": ...}`` when ``costs`` gave numbers).
    mix : dict
        For each node given a choice of component types, how many copies
        of each type it uses, ``{node: {type name: copies}}`` (types it
        does not use are left out).
    strategy : dict
        The redundancy strategy of each costed node, ``"active"`` or
        ``"cold"`` (standby).

    Examples
    --------
    Two components in series, 90% and 80% reliable, one cost unit each,
    with a budget of 3:

    >>> from surpyval import FixedEventProbability
    >>> from repyability import NonRepairableRBD
    >>> rbd = NonRepairableRBD(
    ...     [("s", "a"), ("a", "b"), ("b", "t")],
    ...     {
    ...         "a": FixedEventProbability.from_params(0.1),
    ...         "b": FixedEventProbability.from_params(0.2),
    ...     },
    ... )
    >>> best = rbd.allocate_redundancy({"a": 1.0, "b": 1.0}, budget=3)
    >>> best.units, round(best.reliability, 4), best.cost, best.method
    ({'a': 1, 'b': 2}, 0.864, 3.0, 'exact')
    >>> best.resources
    {'cost': 3.0}
    >>> best["units"] is best.units
    True
    """

    units: Dict[Hashable, int]
    reliability: float
    cost: float
    method: str
    resources: Dict[Hashable, float] = field(default_factory=dict)
    mix: Dict[Hashable, Dict[Hashable, int]] = field(default_factory=dict)
    strategy: Dict[Hashable, str] = field(default_factory=dict)


@dataclass
class TotalCostAllocation(_ResultMapping):
    """The result of ``RepairableRBD.allocate_redundancy()``.

    How many copies of each node (or train of nodes) give a repairable
    system the lowest total cost of ownership over a horizon: buying the
    copies, running them (repairs, replacements, maintenance, inspections,
    their own downtime), and the cost of the system being down. Like the
    other result types it is also a read-only mapping of its fields.

    Attributes
    ----------
    units : dict
        How many identical copies of each node considered to fit in active
        parallel, each repaired independently, and of each train to have
        alongside it (under the train's name). Always at least 1: the
        original unit or train.
    total_cost : float
        The total cost of owning the system for ``horizon`` with those
        copies, ``acquisition_cost + cost_rate * horizon`` (with the
        horizon's present value for it when discounted): what
        ``RepairableRBD.total_cost(horizon, discount_rate=...)`` gives for
        the system with the copies drawn out.
    acquisition_cost : float
        The one-off cost of buying every component, each copy included.
    cost_rate : float
        The long-run running cost per unit time: the ``expected_cost_rate``
        of the system with the copies drawn out.
    availability : float
        The system's long-run availability with those copies: its
        ``mean_availability``.
    horizon : float
        The horizon the total cost is taken over.
    method : str
        ``"exact"`` (a proven optimum) or ``"greedy"`` (a fast heuristic
        solution, usually but not always optimal).
    trains : dict or None
        The trains considered (``allocate_redundancy``'s ``trains``), each
        name with its nodes in order; None without.
    discount_rate : float
        The continuous discount rate the running costs were discounted at
        (0: undiscounted).
    objective : str
        What the design was chosen by: ``"cost"`` (the lowest total
        cost), ``"npv"`` (the highest net present value) or ``"eac"``
        (the lowest equivalent annual cost, less the value earned), the
        last two with a ``value_rate``. Over one horizon ``"npv"`` and
        ``"eac"`` choose the same design.
    value_rate : float
        The value earned per unit time while the system works that the
        objective counted.
    value : float or None
        For ``"npv"`` and ``"eac"``, the present value of what the system
        earns over the horizon: ``value_rate`` times its long-run
        availability times the horizon's present value. None for
        ``"cost"``, as are the four below.
    running_cost : float or None
        The present value of the running costs over the horizon, with
        the cost of the system's downtime: ``total_cost -
        acquisition_cost``.
    npv : float or None
        The net present value: ``value - total_cost``, the split being
        ``value - acquisition_cost - running_cost``.
    eac : float or None
        The equivalent annual cost, less the value earned: the steady
        amount per unit time over the horizon worth ``-npv`` (``-npv``
        over the horizon's present value; ``nan`` over a horizon of 0).
    basis : str or None
        What the net present value is made of, in words, with what is
        approximate in it; and, with limited repair crews, that each
        design's values come from the crews' Markov chain (under any
        objective).

    Examples
    --------
    A pump that fails on average every 1000 hours and takes 10 to repair,
    bought for 20,000 and repaired for 500, when an hour without pumping
    costs 100, over ten years (87,600 hours):

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "pump"), ("pump", "t")],
    ...     {
    ...         "pump": {
    ...             "reliability": surv.Exponential.from_params([1e-3]),
    ...             "repairability": surv.Exponential.from_params([0.1]),
    ...             "repair_cost": 500.0,
    ...             "acquisition_cost": 20000.0,
    ...         }
    ...     },
    ...     downtime_cost_rate=100.0,
    ... )
    >>> best = rbd.allocate_redundancy(87600.0)
    >>> best.units, round(best.total_cost), round(best.acquisition_cost)
    ({'pump': 2}, 127591, 40000)
    >>> round(best.availability, 6), best.method
    (0.999902, 'exact')
    """

    units: Dict[Hashable, int]
    total_cost: float
    acquisition_cost: float
    cost_rate: float
    availability: float
    horizon: float
    method: str
    trains: Optional[Dict[Hashable, list]] = None
    discount_rate: float = 0.0
    objective: str = "cost"
    value_rate: float = 0.0
    value: Optional[float] = None
    running_cost: Optional[float] = None
    npv: Optional[float] = None
    eac: Optional[float] = None
    basis: Optional[str] = None


@dataclass
class FailureForecast(_ResultMapping):
    """The failures of a part replaced when it fails, over a window from
    its current unit's age: returned by
    [`NonRepairable.failures`][repyability.NonRepairable.failures].

    Attributes
    ----------
    window : float or numpy.ndarray
        The window's length, in the models' time unit.
    age : float
        The current unit's age at the window's start.
    probability : float or numpy.ndarray
        The chance the current unit fails in the window.
    expected_failures : float or numpy.ndarray
        The expected number of failures in the window, each a replacement:
        the current unit's, and its replacements'.
    expected_cost : float, numpy.ndarray or None
        Their expected cost: the unplanned cost times
        ``expected_failures``; None if the part has no unplanned cost.
    """

    window: Any
    age: float
    probability: Any
    expected_failures: Any
    expected_cost: Any


@dataclass
class MaintenancePlan(_ResultMapping):
    """The result of ``RepairableRBD.optimal_replacement_intervals()`` and
    ``RepairableRBD.optimal_inspection_intervals()``.

    The interval chosen for each component, and the system's exact
    long-run values with them. Like the other result types it is also a
    read-only mapping of its fields.

    Attributes
    ----------
    intervals : dict
        Node name -> its chosen interval: of age replacement (``inf`` to
        replace it only when it fails), or of inspection (``inf`` to never
        test it).
    cost_rate : float
        The system's long-run cost per unit time with those intervals: its
        ``expected_cost_rate`` (with a component never tested failed, as
        it is in the end).
    availability : float
        The system's long-run availability with them: its
        ``mean_availability``. For a safety system, ``1 - availability`` is
        its average probability of failure on demand, PFDavg.
    offsets : dict or None
        For ``optimal_inspection_intervals``, node name -> the time of its
        first test (from 0 to less than its interval): those chosen with
        ``offset_shares``, or else each keeping its share of the interval,
        so that plans compare as they are (``inf`` for one never tested).
        ``with_intervals`` takes them as they are. None for
        ``optimal_replacement_intervals``.
    objective : str
        What the intervals were chosen to minimise: ``"cost"`` (the
        long-run cost rate, or with a cost cap the unavailability),
        ``"eac"`` (the equivalent annual cost at ``discount_rate``, less
        the value earned) or ``"npv"`` (less the expected net present
        value over ``horizon``).
    discount_rate : float
        The continuous rate per unit time the objective was discounted
        at (0: not discounted).
    value_rate : float
        The value earned per unit time while the system works that the
        objective counted.
    horizon : float or None
        The horizon of ``"npv"``; None otherwise.
    objective_value : float or None
        What the objective comes to with those intervals: for ``"eac"``
        the equivalent annual cost less the value earned, per unit time;
        for ``"npv"`` the expected net present value. None for
        ``"cost"``, whose value is ``cost_rate``.
    basis : str or None
        For ``"eac"`` and ``"npv"``, what ``objective_value`` is made
        of, in words, with what is approximate in it.
    robustness : PlanRobustness or None
        With ``optimal_replacement_intervals(robust=...)``, how often the
        choice stays the best across draws of the uncertain models, and
        what it loses where it does not; None otherwise.
    """

    intervals: Dict[Hashable, float]
    cost_rate: float
    availability: float
    offsets: Optional[Dict[Hashable, float]] = None
    objective: str = "cost"
    discount_rate: float = 0.0
    value_rate: float = 0.0
    horizon: Optional[float] = None
    objective_value: Optional[float] = None
    basis: Optional[str] = None
    robustness: Optional["PlanRobustness"] = None


@dataclass
class PlanRobustness(_ResultMapping):
    """How robust a choice of intervals is to the uncertainty of the
    models it was made with: the ``robustness`` of a ``MaintenancePlan``
    from ``RepairableRBD.optimal_replacement_intervals(robust=...)``.

    Intervals chosen on fitted models are the best for those models. Each
    draw gives the uncertain components plausible models (as
    ``mean_availability_uncertainty`` draws them), and the choice is
    scored again under them, by the plan's own objective, against other
    plans: by default the ``candidates`` near it (each interval one step
    either way: the next of ``allowed``, or a quarter longer or shorter
    without), every candidate under the same draws; or, with
    ``robust="reoptimise"``, against each draw's own best intervals,
    chosen again (slower). The ``score`` is what the choice minimises: the
    cost rate (or with a cost cap the unavailability), the equivalent
    annual cost less the value earned, or for ``"npv"`` less the expected
    NPV; a ``regret`` is in its units, how much worse the choice scores
    than the best plan of the draw.

    Attributes
    ----------
    method : str
        ``"neighbours"`` or ``"reoptimise"``.
    candidates : list
        The plans compared, the choice first: each a dict of node to
        interval. With ``"reoptimise"``, the choice alone.
    scores : numpy.ndarray
        Each draw's score of each candidate (a row each draw).
    meets_target : numpy.ndarray
        Whether each candidate meets the plan's target
        (``min_availability`` or ``max_cost_rate``) in each draw: all
        True with none.
    regret : numpy.ndarray
        Each draw's regret: the choice's score less the best score among
        the plans that meet the target (NaN where none does; negative
        where the choice misses the target but scores better).
    share_best : float or None
        The share of draws in which the choice is the best plan that
        meets the target. With ``"reoptimise"``, the share in which each
        draw's own best intervals are the choice: None without
        ``allowed``, whose continuous search never lands on the same
        intervals twice.
    share_best_by_candidate : list
        For ``"neighbours"``, the share of draws in which each candidate
        is the best (ties to the earliest); empty with ``"reoptimise"``.
    share_meets_target : float
        The share of draws in which the choice meets the target.
    expected_regret : float
        The mean regret over the draws that have one.
    draw_choices : list or None
        With ``"reoptimise"``, each draw's own best intervals; None
        otherwise.
    n_draws : int
        The number of draws.
    band : str or None
        What the draws are (see ``UncertaintyResult``): ``"confidence"``,
        ``"credible"``, ``"given"`` or ``"mixed"``.
    held_fixed : list
        The models every draw keeps as they are, as for
        ``NPVUncertainty``: their uncertainty is not counted.
    """

    method: str
    candidates: List[Dict[Hashable, float]]
    scores: np.ndarray
    meets_target: np.ndarray
    regret: np.ndarray
    share_best: Optional[float]
    share_best_by_candidate: List[float]
    share_meets_target: float
    expected_regret: float
    draw_choices: Optional[List[Dict[Hashable, float]]]
    n_draws: int
    band: Optional[str]
    held_fixed: List[Dict[str, Any]]

    def __repr__(self) -> str:
        best = "None" if self.share_best is None else f"{self.share_best:.3g}"
        return (
            f"PlanRobustness(method={self.method!r}, "
            f"candidates={len(self.candidates)}, share_best={best}, "
            f"expected_regret={self.expected_regret:.6g}, "
            f"share_meets_target={self.share_meets_target:.3g}, "
            f"n_draws={self.n_draws})"
        )


@dataclass(frozen=True)
class SequenceProbabilities(_ResultMapping):
    """Each sequence's probability given an event tree's initiating event.

    Returned by
    [`EventTree.sequence_probabilities`][repyability.EventTree.sequence_probabilities].

    Attributes
    ----------
    probabilities : dict
        ``{path: probability}``, each path a tuple of ``"success"``,
        ``"failure"`` or None per heading: floats for a number ``t``,
        arrays for an array. Exact, they sum to 1.
    outcomes : dict
        ``{path: outcome}``.
    approximation : str or None
        None for the exact values, or the approximation asked for
        (``"rare_event"`` or ``"independent"``).
    """

    probabilities: Dict[Tuple, Any]
    outcomes: Dict[Tuple, Hashable]
    approximation: Optional[str] = None


@dataclass(frozen=True)
class SequenceFrequencies(_ResultMapping):
    """Each sequence's frequency: an event tree's initiating event's
    frequency times the sequence's probability.

    Returned by
    [`EventTree.sequence_frequencies`][repyability.EventTree.sequence_frequencies],
    and, with the spread of each frequency,
    [`sequence_frequencies_uncertainty`][repyability.EventTree.sequence_frequencies_uncertainty].

    Attributes
    ----------
    frequencies : dict
        ``{path: frequency}`` (per unit time, as the initiator's): floats
        for a number ``t``, arrays for an array. Exact, they sum to
        ``initiator_frequency``. Asked how sure they are, each is an
        [`UncertaintyResult`][repyability.UncertaintyResult].
    outcomes : dict
        ``{path: outcome}``.
    initiator_frequency : float
        The initiating event's frequency.
    approximation : str or None
        None for the exact values, or the approximation asked for.
    """

    frequencies: Dict[Tuple, Any]
    outcomes: Dict[Tuple, Hashable]
    initiator_frequency: float
    approximation: Optional[str] = None


@dataclass(frozen=True)
class OutcomeFrequencies(_ResultMapping):
    """Each outcome's frequency: the sum of its sequences'.

    Returned by
    [`EventTree.outcome_frequencies`][repyability.EventTree.outcome_frequencies],
    and, with the spread of each frequency,
    [`outcome_frequencies_uncertainty`][repyability.EventTree.outcome_frequencies_uncertainty].

    Attributes
    ----------
    frequencies : dict
        ``{outcome: frequency}``, in the order the outcomes first appear:
        floats for a number ``t``, arrays for an array. Exact, they sum to
        ``initiator_frequency``. Asked how sure they are, each is an
        [`UncertaintyResult`][repyability.UncertaintyResult].
    sequences : dict
        ``{outcome: [path, ...]}``: the paths that end in each.
    initiator_frequency : float
        The initiating event's frequency.
    approximation : str or None
        None for the exact values, or the approximation asked for.
    """

    frequencies: Dict[Hashable, Any]
    sequences: Dict[Hashable, List[Tuple]]
    initiator_frequency: float
    approximation: Optional[str] = None


@dataclass(frozen=True)
class ExpectedConsequence(_ResultMapping):
    """What an event tree's initiating event costs on average per unit time
    (the total risk), and each outcome's part of it.

    Returned by
    [`EventTree.expected_consequence`][repyability.EventTree.expected_consequence],
    and, with the spread of each value but the consequences,
    [`expected_consequence_uncertainty`][repyability.EventTree.expected_consequence_uncertainty].

    Attributes
    ----------
    total : float or numpy.ndarray
        The expected consequence per unit time (fatalities a year, say):
        the sum over the outcomes of each one's frequency times its
        consequence. A float for a number ``t``, an array for an array.
        Asked how sure it is, an
        [`UncertaintyResult`][repyability.UncertaintyResult], as is each of
        the ``contributions``, ``shares`` and ``frequencies``.
    contributions : dict
        ``{outcome: frequency times consequence}``, which add up to
        ``total``.
    shares : dict
        ``{outcome: contribution over the total}``, which add up to 1 (NaN
        where the total is 0).
    consequences : dict
        ``{outcome: its consequence}``, 0 for one given none.
    frequencies : dict
        ``{outcome: its frequency}``, as ``outcome_frequencies`` gives
        them.
    of : str or None
        Which consequence, where the outcomes have several by name.
    """

    total: Any
    contributions: Dict[Hashable, Any]
    shares: Dict[Hashable, Any]
    consequences: Dict[Hashable, float]
    frequencies: Dict[Hashable, Any]
    of: Optional[str] = None


@dataclass(frozen=True)
class ExceedanceFrequencies(_ResultMapping):
    """How often an event tree's initiating event leads to a consequence at
    least as large as each level: the numbers of an F-N curve (the
    frequency of N or more fatalities against N). Drawing the curve is left
    to the caller.

    Returned by
    [`EventTree.exceedance_frequencies`][repyability.EventTree.exceedance_frequencies].

    Attributes
    ----------
    levels : numpy.ndarray
        The consequences above 0 that the outcomes have, each once, in
        ascending order.
    frequencies : numpy.ndarray
        For each level, the frequency of a consequence of that much or
        more: a number a level for a number ``t``, a row a level for an
        array. The curve is flat between one level and the next, and 0
        past the last.
    outcomes : list of list
        For each level, the outcomes whose consequence it is.
    of : str or None
        Which consequence, where the outcomes have several by name.
    """

    levels: np.ndarray
    frequencies: np.ndarray
    outcomes: List[List[Hashable]]
    of: Optional[str] = None

    def at(self, level) -> Any:
        """The frequency of a consequence of ``level`` or more, for any
        level above 0.

        Parameters
        ----------
        level : array_like
            The consequence/s, above 0.

        Returns
        -------
        float or numpy.ndarray
            The frequency: a float for a number (and a number ``t``), else
            an array in the shape of ``level`` (then of ``t``).

        Raises
        ------
        ValueError
            If ``level`` is not above 0.

        Examples
        --------
        >>> from repyability import EventTree
        >>> tree = EventTree(
        ...     0.01,
        ...     [("no ignition", 0.1), ("area clear", 0.2)],
        ...     {
        ...         ("success", None): "dispersed",
        ...         ("failure", "success"): "fire",
        ...         ("failure", "failure"): "fire among people",
        ...     },
        ...     {"fire": 1, "fire among people": 5},
        ... )
        >>> curve = tree.exceedance_frequencies()
        >>> round(curve.at(2), 6)  # 5 among people: 0.01 * 0.1 * 0.2
        0.0002
        >>> curve.at(10)
        0.0
        """
        from repyability.utils.checks import real_array

        asked = real_array(level, "level")
        if not (asked > 0.0).all():
            raise ValueError(f"level must be above 0, got {level!r}.")
        after = np.zeros((1,) + self.frequencies.shape[1:])
        steps = np.concatenate([self.frequencies, after])
        out = steps[np.searchsorted(self.levels, asked, side="left")]
        return float(out) if np.ndim(out) == 0 else out


@dataclass
class PFDBreakdown(_ResultMapping):
    """Where a safety function's average probability of failure on demand
    comes from: returned by
    [`RepairableRBD.pfd_breakdown`][repyability.RepairableRBD.pfd_breakdown].

    The PFDavg is split into a part for each component's own failures and
    a part for each common-cause group's shared causes, and the parts add
    up to it: ``sum(components.values()) + sum(groups.values()) ==
    pfd_avg``, to rounding. How they are split is in the guide's
    [where the PFDavg comes
    from](../guide/system-maintenance.md#where-the-pfdavg-comes-from).
    Like the other result types it is also a read-only mapping of its
    fields.

    Attributes
    ----------
    pfd_avg : float
        The long-run unavailability, ``mean_unavailability()``: for a
        safety function tested periodically, its PFDavg.
    independent : float
        The part of it from the components' own failures, the sum of
        ``components``: the PFDavg the diagram would have if no shared
        cause ever struck.
    common_cause : float
        The part from the common-cause groups' shared causes, the sum of
        ``groups``: ``pfd_avg - independent``, what the PFDavg would fall
        by if no shared cause struck (0 without groups).
    components : dict
        Each component's share of ``independent``, by node, in the
        PFDavg's own units (a probability).
    groups : dict
        Each common-cause group's share of ``common_cause``, under the
        tuple of its members (empty without groups).
    fractions : dict
        Every entry of ``components`` and ``groups`` as a fraction of
        ``pfd_avg`` (adding up to 1); NaN where the PFDavg is 0.
    """

    pfd_avg: float
    independent: float
    common_cause: float
    components: Dict[Hashable, float]
    groups: Dict[Tuple[Hashable, ...], float]
    fractions: Dict[Hashable, float]


@dataclass(frozen=True)
class SILBand(_ResultMapping):
    """The safety integrity level a PFDavg or a PFH falls in: returned
    by [`sil_band`][repyability.sil_band] and
    [`SafetyFunction.sil`][repyability.SafetyFunction.sil].

    The bands are those of IEC 61508-1 Table 2 (PFDavg, low demand) and
    Table 3 (PFH per hour, high demand or continuous). Each takes its
    lower edge and not its upper one.

    Attributes
    ----------
    sil : int
        The level, 1 to 4, or 0 where the value is at or above SIL 1's
        upper edge (no SIL). A value below SIL 4's band is SIL 4: the
        standard has no level above it.
    mode : str
        The demand mode: ``"low_demand"``, ``"high_demand"`` or
        ``"continuous"``.
    measure : str
        What the level was read from: ``"pfd_avg"`` or ``"pfh"``.
    value : float
        The value judged: the PFDavg, or the PFH per hour.
    lower, upper : float
        The band's edges, ``lower <= value < upper`` (but for a value
        below SIL 4's band, whose ``lower`` is that band's; ``upper`` is
        infinite where there is no SIL).
    margin_to_lower : float
        ``value / lower``: the factor the value must fall by to reach
        the next level (below 1 for a value under SIL 4's band).
    margin_to_upper : float
        ``upper / value``: the factor the value can grow by before it
        leaves the band for the level below.
    risk_reduction_factor : float or None
        ``1 / value`` for a PFDavg; None for a PFH.
    """

    sil: int
    mode: str
    measure: str
    value: float
    lower: float
    upper: float
    margin_to_lower: float
    margin_to_upper: float
    risk_reduction_factor: Optional[float]


@dataclass(frozen=True)
class ArchitecturalConstraints(_ResultMapping):
    """The SIL a safety function may claim, and what holds it there:
    returned by
    [`SafetyFunction.architectural_constraints`][repyability.SafetyFunction.architectural_constraints].

    Its votes are the function's parts in series (sensors, a logic solver,
    final elements), each named by the tuple of its channels' names.

    Attributes
    ----------
    route : str
        The table read: ``"1H"``, ``"2H"`` (IEC 61508-2) or ``"61511"``
        (IEC 61511-1).
    mode : str
        The demand mode.
    hardware_fault_tolerance : dict
        Each vote's hardware fault tolerance: the dangerous channel
        failures it is sure to survive.
    sil_allowed : dict
        The highest SIL each vote's architecture allows, 0 where the table
        allows none.
    sil_reached : SILBand
        The level the function's PFDavg or PFH reaches, as
        [`SafetyFunction.sil`][repyability.SafetyFunction.sil] gives it.
    sil_claimed : int
        The SIL the function may claim: the lowest of ``sil_reached.sil``
        and of every vote's in ``sil_allowed``.
    """

    route: str
    mode: str
    hardware_fault_tolerance: Dict[Tuple[Hashable, ...], int]
    sil_allowed: Dict[Tuple[Hashable, ...], int]
    sil_reached: SILBand
    sil_claimed: int


@dataclass(frozen=True)
class SafetyFunctionResult(_ResultMapping):
    """A safety function's results: returned by
    [`SafetyFunction.results`][repyability.SafetyFunction.results].

    Attributes
    ----------
    mode : str
        The demand mode the SIL was read in.
    pfd_avg : float
        The average probability of failure on demand.
    pfh : float
        The average frequency of a dangerous failure of the function,
        per unit time: every failure of it.
    pfh_undetected : float
        The part of ``pfh`` that an undetected failure completes, which
        is what IEC 61508-6 Annex B's formulas count.
    spurious_trip_rate : float
        Spurious trips per unit time.
    mean_time_to_spurious_trip : float
        Its reciprocal (infinite where the rate is 0).
    sil : SILBand
        The level of ``pfd_avg`` (low demand) or of ``pfh`` (high demand,
        continuous), with its band and margins.
    pfd_breakdown : PFDBreakdown
        Where the PFDavg comes from, by channel and failure kind
        (``(name, "DU")``, ``(name, "DD")``) and by common cause.
    safe_failure_fraction : dict
        Each channel's safe failure fraction.
    diagnostic_coverage : dict
        Each channel's diagnostic coverage.
    """

    mode: str
    pfd_avg: float
    pfh: float
    pfh_undetected: float
    spurious_trip_rate: float
    mean_time_to_spurious_trip: float
    sil: SILBand
    pfd_breakdown: PFDBreakdown
    safe_failure_fraction: Dict[Hashable, float]
    diagnostic_coverage: Dict[Hashable, float]


@dataclass(frozen=True)
class SimplifiedSafetyFormulas(_ResultMapping):
    """The simplified formulas' values for a vote: returned by
    [`SafetyFunction.simplified_formulas`][repyability.SafetyFunction.simplified_formulas].

    Attributes
    ----------
    pfd_avg : float
        IEC 61508-6 Annex B's PFDavg (B.3.2.2).
    pfh : float
        Its PFH (B.3.3.2), per unit time.
    spurious_trip_rate : float
        The rare-event spurious-trip rate, per unit time.
    down_times : tuple
        The formulas' mean down times ``t_1 ... t_r``: the channel's
        (``t_CE``), the group's (``t_GE``), and so on.
    """

    pfd_avg: float
    pfh: float
    spurious_trip_rate: float
    down_times: Tuple[float, ...]


@dataclass(frozen=True)
class Lever(_ResultMapping):
    """One lever of a diagram: a value that its ``parameter_sensitivity``
    moves.

    [`RepairableRBD.levers`][repyability.RepairableRBD.levers] and
    [`NonRepairableRBD.levers`][repyability.NonRepairableRBD.levers] list
    them, in the order ``parameter_sensitivity`` reports them, and
    ``with_levers`` builds the diagram with them at other values. Like the
    other result types it is also a read-only mapping of its fields.

    Attributes
    ----------
    key : Hashable
        Whose lever it is, as ``parameter_sensitivity`` keys its result: a
        node; the tuple of a common-cause group's members, for the
        parameters of the model they share and the group's own; or None,
        for the repair crews, or an event tree's initiating event.
    name : str
        The lever, as ``parameter_sensitivity`` names it: in a
        ``RepairableRBD`` ``"reliability.alpha"``,
        ``"inspection.interval"``, ``"standby.units"``, ``"ccf_beta"``,
        ``"repair_crews"``, ...; in a ``NonRepairableRBD`` the parameter's
        own name (``"alpha"``) or the group's (``"ccf_beta"``), or a
        regression node's covariate (``"covariate.load"``, its feature
        name, or ``"covariate.0"``, its place).
    value : float
        Its value in the diagram.
    discrete : bool
        Whether it counts something (standby units, repair crews), its
        sensitivity the change one more makes; else its sensitivity is a
        derivative.
    bounds : tuple of float
        ``(lower, upper)``, the range of its values: a value outside it is
        refused (``-inf`` and ``inf`` where there is no bound). An end may
        itself be a valid value or not: a coverage of 1 is, a rate of 0 is
        not.
    calendar : bool
        Whether it moves the period of a calendar that its component
        shares with others (a block replacement's or a test's interval,
        with other components' block replacements or tests): the long-run
        values jump as it leaves the common calendar, so its long-run
        sensitivity takes its schedule apart from the others' (see
        ``RepairableRBD.parameter_sensitivity``). Always False in a
        ``NonRepairableRBD``.
    """

    key: Hashable
    name: str
    value: float
    discrete: bool
    bounds: Tuple[float, float]
    calendar: bool = False


@dataclass(frozen=True)
class TornadoRow(_ResultMapping):
    """One lever's row of a [`TornadoResult`][repyability.TornadoResult]:
    the system's value with the lever at its low and at its high, every
    other lever at its value.

    Attributes
    ----------
    key : Hashable
        Whose lever it is, as [`Lever`][repyability.Lever] keys it.
    name : str
        The lever's name, as ``Lever`` names it.
    base : float
        The lever's value in the diagram.
    low : float
        The lever's low: the range's lower end given, or by default its
        value less a share (``relative``) of its scale (one fewer for a
        lever that counts), cut to the lever's range of values.
    high : float
        The lever's high, likewise: its value plus the share (one more
        for a lever that counts), cut to its range of values.
    value_low : float
        The system's value with the lever at ``low``.
    value_high : float
        The system's value with the lever at ``high``.
    swing : float
        ``abs(value_high - value_low)``, by which the rows are sorted.
    cut : bool
        Whether the range was cut to the lever's range of values (a
        probability's to ``[0, 1]``, say).
    """

    key: Hashable
    name: str
    base: float
    low: float
    high: float
    value_low: float
    value_high: float
    swing: float
    cut: bool


@dataclass
class TornadoResult(_ResultMapping):
    """The numbers of a tornado chart: which levers move the system's
    value most, and by how much. ``tornado()`` of a
    [`RepairableRBD`][repyability.RepairableRBD.tornado],
    [`NonRepairableRBD`][repyability.NonRepairableRBD.tornado],
    [`FaultTree`][repyability.FaultTree.tornado],
    [`Network`][repyability.Network.tornado] or
    [`EventTree`][repyability.EventTree.tornado] gives it; drawing the
    chart is left to the caller.

    Attributes
    ----------
    quantity : str
        What the values are of: ``"availability"`` or ``"cost_rate"`` (a
        repairable diagram), ``"reliability"`` (a non-repairable one),
        ``"top_event_probability"`` (a fault tree) or
        ``"outcome_frequency"`` (an event tree).
    base_value : float
        The system's value with every lever at its value.
    rows : list of TornadoRow
        A row for each lever, sorted by its swing, the largest first.
    skipped : list of dict
        The levers left out, each ``{"key", "name", "reason"}``: a
        covariate or a lever at 0 given no range, or one whose diagram at
        an end cannot be built or worked out.
    """

    quantity: str
    base_value: float
    rows: List[TornadoRow]
    skipped: List[Dict[str, Any]]

    def __repr__(self) -> str:
        return (
            f"TornadoResult(quantity={self.quantity!r}, "
            f"base_value={self.base_value:.6g}, rows={len(self.rows)}, "
            f"skipped={len(self.skipped)})"
        )


def _meeting(levels: np.ndarray, demand) -> np.ndarray:
    """Which ``levels`` meet ``demand`` (a number, or an array laid out
    against them). A level within rounding of it meets it: capacities that
    add up to the demand exactly (three units of ``1 / 3`` against a demand
    of 1) do."""
    rounding = np.where(np.isinf(demand), 0.0, 1e-9 * np.abs(demand))
    return levels >= demand - rounding


@dataclass
class CapacityDistribution(_ResultMapping):
    """The exact distribution of a system's capacity: how much it can
    deliver.

    Returned by ``NonRepairableRBD.capacity_distribution`` (at a time, or
    at each of several), ``RepairableRBD.capacity_distribution`` (in the
    long run) and ``RBD.system_capacity``. Each component carries its
    capacity while it works and nothing once it has failed, and the
    system's capacity is the most that can flow through the diagram from
    the input to the output. Like the other result types it is also a
    read-only mapping of its fields.

    Attributes
    ----------
    levels : numpy.ndarray
        The capacities the system can have, in increasing order: 0 when it
        is down, and each total its working components can carry. ``inf``
        when components with no capacity given can join the input to the
        output on their own.
    probabilities : numpy.ndarray
        The probability of each level: one per level, or for several times
        one row per level and one column per time. They sum to 1. In the
        long run, the fraction of time the system spends at each level.

    Examples
    --------
    Three pumps of 50 units each, in parallel, each available 90% of the
    time:

    >>> from repyability import RBD
    >>> pumps = RBD(
    ...     [("s", "a"), ("s", "b"), ("s", "c"),
    ...      ("a", "t"), ("b", "t"), ("c", "t")],
    ...     capacity={"a": 50, "b": 50, "c": 50},
    ... )
    >>> capacity = pumps.system_capacity({"a": 0.9, "b": 0.9, "c": 0.9})
    >>> capacity.levels.tolist()
    [0.0, 50.0, 100.0, 150.0]
    >>> capacity.probabilities.round(4).tolist()
    [0.001, 0.027, 0.243, 0.729]

    Two of the three meet a demand of 100:

    >>> round(capacity.meets(100), 4)
    0.972
    >>> round(capacity.mean, 4)
    135.0
    >>> round(capacity.delivered_fraction(100), 4)
    0.9855

    Each takes several demands too, here one for the night and one for the
    day:

    >>> capacity.meets([50, 100]).round(4).tolist()
    [0.999, 0.972]
    """

    levels: np.ndarray
    probabilities: np.ndarray

    def meets(self, demand) -> Any:
        """The probability that the capacity meets a demand: that it is at
        least ``demand``.

        For a non-repairable system at a time, it is the system's
        reliability for that demand; in the long run, the fraction of time
        the system can meet it. With every component's capacity positive,
        ``meets`` of any demand above 0 but no more than the smallest level
        above 0 is the system's reliability (or availability): the
        capacity is positive exactly when the system works.

        Parameters
        ----------
        demand : float or array-like
            The demand, in the capacities' units. A capacity within
            rounding of it (a relative ``1e-9``) meets it. A demand that
            varies over time is given as one for each of the
            distribution's times (what
            [`DemandSchedule.demand_at`][repyability.DemandSchedule.demand_at]
            gives at them); of a distribution at one time, or in the long
            run, any number may be asked for.

        Returns
        -------
        float or numpy.ndarray
            The probability, per time for several times, or per demand for
            several demands.

        Raises
        ------
        ValueError
            If ``demand`` is NaN, or several that are not one for each
            time.
        """
        if np.ndim(demand):
            return self._for_each(demand, CapacityDistribution.meets)
        demand = float(demand)
        if np.isnan(demand):
            raise ValueError("demand must be a number, not NaN.")
        met = _meeting(self.levels, demand)
        return self._per_time(np.sum(self.probabilities[met], axis=0))

    @property
    def mean(self) -> Any:
        """The expected capacity.

        In the long run, the average capacity over time. Infinite if the
        capacity can be infinite (see ``levels``). A property, as the other
        results' values are (a method until 0.13, #235).

        Returns
        -------
        float or numpy.ndarray
            The expected capacity, per time for several times.
        """
        levels = self.levels.reshape(
            (-1,) + (1,) * (self.probabilities.ndim - 1)
        )
        with np.errstate(invalid="ignore"):
            parts = np.where(
                self.probabilities > 0, levels * self.probabilities, 0.0
            )
        return self._per_time(np.sum(parts, axis=0))

    def delivered_fraction(self, demand) -> Any:
        """The expected fraction of a demand the system delivers:
        ``E[min(capacity, demand)] / demand``.

        A system with more capacity than the demand delivers the demand,
        and one with less delivers what it can. In the long run, this is the
        fraction of the demand met over time: the production availability.

        Parameters
        ----------
        demand : float or array-like
            The demand, a positive, finite number in the capacities' units,
            or several (see ``meets``). (What is delivered against a demand
            that varies, in all, is
            [`RepairableRBD.delivery`][repyability.RepairableRBD.delivery]'s
            to say: not the mean of these.)

        Returns
        -------
        float or numpy.ndarray
            The fraction, in ``[0, 1]``, per time for several times, or per
            demand for several demands.

        Raises
        ------
        ValueError
            If ``demand`` is not a positive, finite number, or several that
            are not one for each time.
        """
        if np.ndim(demand):
            return self._for_each(
                demand, CapacityDistribution.delivered_fraction
            )
        demand = float(demand)
        if not (np.isfinite(demand) and demand > 0.0):
            raise ValueError(
                f"demand must be a positive, finite number, got {demand!r}."
            )
        delivered = np.minimum(self.levels, demand) / demand
        delivered = delivered.reshape(
            (-1,) + (1,) * (self.probabilities.ndim - 1)
        )
        return self._per_time(np.sum(delivered * self.probabilities, axis=0))

    def _per_time(self, values: np.ndarray) -> Any:
        return float(values) if np.ndim(values) == 0 else values

    def _for_each(self, demands, value) -> np.ndarray:
        """``value``, one of the methods above, of each of several
        ``demands``: each at its own of as many times, or all of them at the
        one time there is."""
        wanted = checks.real_array(demands, "demand").ravel()
        at = self.probabilities.T
        if at.ndim == 1:
            at = np.broadcast_to(at, (wanted.size, at.size))
        if len(at) != wanted.size:
            raise ValueError(
                f"demand must be a number, or one for each of the {len(at)} "
                f"times of this distribution; got {wanted.size}."
            )
        return np.array(
            [
                value(CapacityDistribution(self.levels, chances), one)
                for chances, one in zip(at, wanted.tolist())
            ]
        )


@dataclass
class Delivery(_ResultMapping):
    """What a repairable system delivers against a demand, and by how much
    it falls short, expected over a window or in the long run: returned by
    [`RepairableRBD.delivery`][repyability.RepairableRBD.delivery].

    At every instant the system delivers the lesser of its capacity and the
    demand. Amounts are in the capacities' unit times the models' unit of
    time (megawatts and hours: megawatt-hours); in the long run they are
    per unit of time. Like the other result types it is also a read-only
    mapping of its fields.

    Attributes
    ----------
    window : float or None
        The window's length; None for the long run, whose values are per
        unit of time.
    method : str
        ``"exact"`` or ``"simulated"``.
    demanded : float
        What is asked for in the window: the demand added up over it.
    delivered : float
        What is delivered of it.
    shortfall : float
        What is not (a power system's *energy not served*), added up as
        itself and not as what is left of the demand.
    delivered_fraction : float
        ``delivered / demanded``: the production availability. NaN when
        nothing is asked for in the window.
    time_short : float
        How long the demand is not met (*hours of shortage*); in the long
        run, the share of the time.
    met : float
        The share of the time the demand is met.
    mc_samples : int or None
        Simulated: the number of simulations; None when exact.
    standard_errors : dict or None
        Simulated: the standard errors of ``delivered``, ``shortfall``,
        ``delivered_fraction``, ``time_short`` and ``met`` (and with a
        storage of ``mean_level``, ``empty`` and ``full``), by name; None
        when exact.
    mean_level : float or None
        With a storage, a tank between two stages: what it holds on average
        over the window. None without one, as all that follow.
    empty : float or None
        With a storage: the share of the time it is empty.
    full : float or None
        With a storage: the share of the time it is full.
    level_times : numpy.ndarray or None
        With a storage: 101 times spread evenly over the window, from its
        start to its end.
    level : numpy.ndarray or None
        With a storage: what it holds at each of ``level_times``, expected.
    level_standard_errors : numpy.ndarray or None
        With a storage: the standard error of each ``level``.

    Examples
    --------
    Two pumps of 100 in parallel, each up 90% of the time in the long run,
    asked for 150 by day and 50 by night:

    >>> import surpyval as surv
    >>> from repyability import DemandSchedule, RepairableRBD
    >>> pump = {
    ...     "reliability": surv.Exponential.from_params([1 / 90]),
    ...     "repairability": surv.Exponential.from_params([1 / 10]),
    ... }
    >>> pumps = RepairableRBD(
    ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    ...     {"a": pump, "b": pump},
    ...     capacity={"a": 100, "b": 100},
    ... )
    >>> day = DemandSchedule([0.0, 12.0], [150.0, 50.0], period=24.0)
    >>> long_run = pumps.delivery(day)
    >>> round(long_run.demanded, 4)  # an hour, on average
    100.0
    >>> round(long_run.shortfall, 4)  # 10.5 by day, 0.5 by night
    5.5
    >>> round(long_run.met, 4)  # by day 0.81, by night 0.99
    0.9
    >>> round(long_run.delivered_fraction, 4)
    0.945
    """

    window: Optional[float]
    method: str
    demanded: float
    delivered: float
    shortfall: float
    delivered_fraction: float
    time_short: float
    met: float
    mc_samples: Optional[int] = None
    standard_errors: Optional[Dict[str, float]] = None
    mean_level: Optional[float] = None
    empty: Optional[float] = None
    full: Optional[float] = None
    level_times: Optional[np.ndarray] = field(default=None, repr=False)
    level: Optional[np.ndarray] = field(default=None, repr=False)
    level_standard_errors: Optional[np.ndarray] = field(
        default=None, repr=False
    )


@dataclass
class AvailabilityAllocation(_ResultMapping):
    """The result of ``RepairableRBD.availability_allocation()`` and
    ``RepairableRBD.mttf_mttr_allocation()``.

    What each component must achieve for the system to meet an availability
    target, and the system's exact long-run availability if they do. Like
    the other result types it is also a read-only mapping of its fields.

    Attributes
    ----------
    availability : dict
        Node name -> the long-run availability allocated to each component.
        The components that keep theirs (see ``availability_allocation``)
        are included, at their own.
    mttf : dict
        Node name -> an MTTF, for each component allocated an availability:
        from ``availability_allocation``, the MTTF that gives it that
        availability at its current MTTR; from ``mttf_mttr_allocation``,
        its MTTF in the cheapest design, together with the MTTR in
        ``mttr``.
    mttr : dict
        Node name -> an MTTR, for the same components: from
        ``availability_allocation``, the MTTR that gives the allocated
        availability at the current MTTF (so either this or the MTTF above
        will do); from ``mttf_mttr_allocation``, its MTTR in the cheapest
        design.
    system_availability : float
        The system's long-run availability with the allocated availabilities,
        as ``mean_availability`` gives it: the target, or more if the system
        already met it.
    """

    availability: Dict[Hashable, float]
    mttf: Dict[Hashable, float]
    mttr: Dict[Hashable, float]
    system_availability: float


@dataclass
class ReliabilityAllocation(_ResultMapping):
    """The result of ``RBD.agree_allocation()`` and
    ``RBD.feasibility_allocation()``.

    What each subsystem of a series system must achieve for the system to
    reach a target reliability over a mission, said three ways: any one of
    them will do. Like the other result types it is also a read-only
    mapping of its fields.

    Attributes
    ----------
    reliability : dict
        Node name -> the least reliability it needs over the time it
        operates in the mission.
    failure_rate : dict
        Node name -> the most its failure rate may be, per unit of the
        mission's time, if it is constant.
    mttf : dict
        Node name -> the least its MTTF may be, at a constant failure
        rate: one over the ``failure_rate``.
    """

    reliability: Dict[Hashable, float]
    failure_rate: Dict[Hashable, float]
    mttf: Dict[Hashable, float]


@dataclass
class AvailabilityResult(_ResultMapping):
    """The result of ``RepairableRBD.availability()``.

    Holds the simulated availability over time, the system's and every
    node's up and down totals, the system failure and restoration counts,
    and the criticality measures, all summed over the ``n_simulations``
    simulations of the window ``[0, time_simulated_to]``.

    One expected value: ``mean_availability`` is the run's estimate
    of the expected availability over the window, the one
    ``mean_availability_interval`` gives an interval for. By default it is
    exact where the exact methods work it out (``method="exact"``, see
    [`ControlVariate`][repyability.ControlVariate]), and otherwise taken
    given the histories of the system's modules where they apply
    (``"conditional"``, see
    [`ConditionalRun`][repyability.ConditionalRun]); else it is the
    simulations' own (``"simulated"``). The simulations' own average,
    ``system_uptime / (n_simulations * time_simulated_to)``, is
    ``sample_mean_availability`` whatever the method, as the curve, the
    totals and the counts are theirs. Against a demand, the
    ``delivered_fraction`` is taken the same way (exact where
    ``mission_capacity`` works it out, given the modules' histories, or
    the simulations' own, ``sample_delivered_fraction``), and
    ``delivered_fraction_interval`` says which. Its repr summarises the
    run.

    The properties ``mean_up_time``, ``mean_down_time`` and
    ``failure_frequency`` are simulation *estimates* derived from the fields
    below; their exact steady-state counterparts are the
    ``RepairableRBD.mean_up_time()``, ``mean_down_time()`` and
    ``system_failure_frequency()`` methods. ``availability_se`` and
    ``availability_interval`` give the sampling uncertainty of the
    availability curve, and ``mean_availability_interval`` that of
    ``mean_availability``.

    Like the other result types it is also a read-only mapping of its
    fields, so dict-style access (``result["availability"]``,
    ``result.keys()``, ``dict(result)``) keeps working.

    Attributes
    ----------
    timeline : numpy.ndarray
        Event times at which the (mean) system availability changes: 0,
        every time at which some simulated system changed state, and
        ``time_simulated_to``, in increasing order. With ``curve_points``
        (see ``RepairableRBD.availability``), the grid's times instead:
        ``time_simulated_to * k / curve_points`` for ``k`` from 0.
    availability : numpy.ndarray
        Mean system availability at each time in ``timeline``: the fraction
        of the simulated systems that are up from that time until the next
        (the estimated point availability). The last value, at
        ``time_simulated_to``, repeats the one before it. On a grid
        (``curve_points``), the fraction up at each grid time (from just
        after any change there), which the full curve takes there too; it
        may change between grid times.
    system_uptime : float
        Total system uptime summed over all simulations.
    time_simulated_to : float
        The ``t_simulation`` the simulations were run to.
    criticalities : Criticalities
        The importance/criticality measures (see
        [`Criticalities`][repyability.Criticalities]).
    node_uptime : dict
        Total uptime per node summed over all simulations.
    node_downtime : dict
        Total downtime per node summed over all simulations; a node's uptime
        plus downtime equals ``n_simulations * time_simulated_to``.
    system_downtime : float
        Total system downtime summed over all simulations.
    system_failures : int or float
        Number of system failures observed across all simulations (changes
        from up to down caused by a failure, including the zero-length
        outages an instantly repaired component causes); with
        ``conditional=True``, their expected number.
    system_restorations : int or float
        Number of system restorations observed across all simulations
        (changes from down to up, after a failure or a planned outage);
        with ``conditional=True``, their expected number.
    n_simulations : int
        The number of simulations run (``mc_samples``).
    cost : CostResult, optional
        The simulated cost distribution, when the RBD declares any costs;
        ``None`` when nothing is priced (no cost model to run).
    system_planned_outages : int or float
        Number of planned outages of the system observed across all
        simulations: changes from up to down caused by preventive
        maintenance or an inspection that takes time. 0 without either;
        with ``conditional=True``, their expected number.
    uptimes : numpy.ndarray, optional
        The system's up time in each simulation, in order (they sum to
        ``system_uptime``); None in a result built without them.
    unplanned_downtimes : numpy.ndarray, optional
        The system's unplanned downtime in each simulation, in the order
        of ``uptimes`` (see ``system_unplanned_downtime``); None for a
        diagram that takes no planned outage (all its downtime is
        unplanned) or a result built without them.
    antithetic : bool
        Whether the simulations ran in antithetic pairs (simulations ``2i``
        and ``2i + 1``; see ``RepairableRBD.availability``), by default
        False. ``mean_availability_interval`` then works from the pairs'
        means; the pointwise ``availability_se`` and
        ``availability_interval`` treat the simulations as independent.
    capacity_timeline : numpy.ndarray, optional
        With capacities (the ``capacity`` of the ``RepairableRBD``): 0, each
        time at which the capacity of some simulated system changed, and
        ``time_simulated_to``, in increasing order. None without
        capacities, as are the other capacity fields.
    capacity : numpy.ndarray, optional
        The simulated systems' mean capacity at each time in
        ``capacity_timeline``, from that time until the next: the capacity
        curve. ``inf`` while one of them can carry an unlimited amount.
    capacity_time : dict, optional
        Capacity -> the time spent at it, summed over the simulations: they
        add up to ``n_simulations * time_simulated_to``. A node working at
        several levels counts at each in proportion to its probability.
    demand : float, optional
        The demand the delivered fraction is measured against (see
        ``RepairableRBD.availability``); None without one.
    delivered : numpy.ndarray, optional
        Each simulation's delivered fraction, in order: the integral of
        ``min(capacity, demand)`` over the window, over ``demand`` times
        its length. None without a demand.
    delivered_control : ControlVariate, optional
        With a demand, the control of the delivered fractions by the
        system itself where ``mission_capacity`` works out the expected
        fraction delivered (as ``control_variate`` controls the
        availability's): ``delivered_fraction`` is then that exact value.
        None otherwise.
    opportunistic_renewals : dict, optional
        With maintenance groups, or shutdowns that renew components
        opportunistically (see ``RepairableRBD``): each component's early
        renewals at another's stop or at a shut, summed over the
        simulations. None without either.
    outage_jobs : list, optional
        With shutdowns that renew components opportunistically: for each
        start of such a shut in the window, in order, a dict of its
        ``"shutdown"``, its ``"start"``, the ``"mean"`` number of
        components renewed there per simulation, its ``"standard_error"``
        and a 95% interval (``"lower"``, ``"upper"``: the mean less and
        plus 1.96 standard errors, the lower no less than 0). None
        otherwise.
    control_variate : ControlVariate, optional
        The exact twin the run was controlled by (see
        [`ControlVariate`][repyability.ControlVariate]): by default the
        system itself, where it is its own exact twin, or with
        ``control_variate=True`` the system without what ties its
        components together. ``mean_availability_interval`` is then the
        controlled estimate's (for the system itself, its exact value),
        while everything else (``uptimes``, the curve, the totals) stays
        the simulations' own. None otherwise.
    conditional : ConditionalRun, optional
        For a system with dependent modules (see
        [`ConditionalRun`][repyability.ConditionalRun]): by default
        (``whole``), the whole system was simulated, and
        ``mean_availability_interval`` is that of each simulation's
        expected fraction up given its modules' histories, while everything
        else stays the simulations' own. With ``conditional=True``, the run
        simulated only the modules, and its values are each simulation's
        expected values given their histories: ``uptimes``, the totals and
        counts (floats), the curve (on a grid, its chance of being up at
        each time) and the cost's ``samples``; ``criticalities`` is then
        None. None otherwise.
    shutdowns : int
        The number of shuts of the diagram's ``shutdowns`` that start in
        the window, the same in every simulation (they are planned); 0
        without shutdowns. A shut that takes the system down from up is
        one of its ``system_planned_outages``.
    system_planned_downtime : float, optional
        The part of ``system_downtime`` (summed over all simulations, as
        it is) that is *planned*: the system down only because blocks are
        in planned work (preventive maintenance or a test of a working
        unit that takes time, or a shut). See
        [`RepairableRBD.maintenance_effect`][repyability.RepairableRBD.maintenance_effect]
        for the definition. None for a result built without it (a run
        with ``conditional=True``).
    system_unplanned_downtime : float, optional
        The rest of ``system_downtime``, *unplanned*: the system down
        because of failures, so that it would still be down if every
        planned task, test and shut in progress were finished. The two
        add up to ``system_downtime``.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "c"), ("c", "t")],
    ...     {
    ...         "c": {
    ...             "reliability": surv.Exponential.from_params([0.1]),
    ...             "repairability": surv.Exponential.from_params([1.0]),
    ...         }
    ...     },
    ... )
    >>> result = rbd.availability(t_simulation=50, mc_samples=200, seed=0)
    >>> float(result.availability[0])  # every simulation starts up
    1.0
    >>> round(result.mean_availability, 4)  # exact; long run: 10 / 11
    0.9107
    >>> round(result.sample_mean_availability, 4)  # the simulations' own
    0.9117
    >>> result.mean_availability_interval().method
    'exact'
    >>> lower, upper = result.availability_interval(0.95)
    >>> a = result.availability
    >>> bool(((lower <= a) & (a <= upper)).all())
    True
    >>> result["availability"] is result.availability
    True
    """

    timeline: np.ndarray
    availability: np.ndarray
    system_uptime: float
    time_simulated_to: float
    criticalities: Optional[Criticalities]
    node_uptime: Dict[Hashable, float]
    node_downtime: Dict[Hashable, float]
    system_downtime: float
    system_failures: float
    system_restorations: float
    n_simulations: int
    cost: Optional[CostResult] = None
    system_planned_outages: float = 0
    uptimes: Optional[np.ndarray] = None
    antithetic: bool = False
    capacity_timeline: Optional[np.ndarray] = None
    capacity: Optional[np.ndarray] = None
    capacity_time: Optional[Dict[float, float]] = None
    demand: Optional[float] = None
    delivered: Optional[np.ndarray] = None
    opportunistic_renewals: Optional[Dict[Hashable, int]] = None
    outage_jobs: Optional[List[Dict[str, Any]]] = None
    control_variate: Optional[ControlVariate] = None
    conditional: Optional[ConditionalRun] = None
    delivered_control: Optional[ControlVariate] = None
    shutdowns: int = 0
    system_planned_downtime: Optional[float] = None
    system_unplanned_downtime: Optional[float] = None
    unplanned_downtimes: Optional[np.ndarray] = None

    @property
    def mean_capacity(self) -> Optional[float]:
        """Simulation estimate of the average capacity over the window:
        each capacity times the time spent at it, over
        ``n_simulations * time_simulated_to``. Over a long window it
        approaches the exact long-run ``capacity_distribution().mean``.

        Returns
        -------
        float or None
            The average capacity (``inf`` if some time was spent at an
            unlimited one), or None without capacities.
        """
        if self.capacity_time is None:
            return None
        total = sum(
            level * time for level, time in self.capacity_time.items() if time
        )
        return float(total) / (self.n_simulations * self.time_simulated_to)

    @property
    def delivered_fraction(self) -> Optional[float]:
        """The run's estimate of the expected fraction of the demand
        delivered over the window: the production availability, the
        estimate ``delivered_fraction_interval`` gives, exact where
        ``mission_capacity`` works it out, given the modules' histories
        where those apply, and otherwise the simulations' own,
        ``sample_delivered_fraction`` (as ``mean_availability`` is taken,
        see the class's notes). Over a long window it approaches the
        exact long-run ``capacity_distribution().delivered_fraction(demand)``.

        Returns
        -------
        float or None
            The delivered fraction, in ``[0, 1]``, or None without a
            demand.
        """
        if self.delivered is None:
            return None
        return self._delivered_estimate()[0]

    @property
    def sample_delivered_fraction(self) -> Optional[float]:
        """The simulations' own delivered fraction over the window, the
        mean of ``delivered``, whatever ``delivered_fraction`` is.

        Returns
        -------
        float or None
            The fraction of the demand the simulated systems delivered,
            or None without a demand.
        """
        if self.delivered is None:
            return None
        return float(np.mean(self.delivered))

    def _delivered_estimate(self) -> Tuple[float, float, str]:
        """The run's estimate of the expected delivered fraction over the
        window, its standard error and how it was found (see
        ``delivered_fraction_interval``), as ``_estimate`` finds the
        availability's."""
        control, conditional = self.delivered_control, self.conditional
        if control is not None and control.itself:
            return control.exact, 0.0, "exact"
        fractions = np.asarray(self.delivered, dtype=float)
        method = "simulated"
        if conditional is not None and (
            conditional.informative or not conditional.whole
        ):
            if not conditional.whole:
                # A run of the modules alone: its own values are theirs.
                method = "conditional"
            elif conditional.delivered is not None:
                method = "conditional"
                fractions = np.asarray(conditional.delivered, dtype=float)
        error = (
            math.nan
            if conditional is not None and conditional.unknown
            else montecarlo.standard_error(fractions, self.antithetic)
        )
        return float(np.mean(fractions)), error, method

    def delivered_fraction_interval(
        self, confidence: float = 0.95
    ) -> ConfidenceInterval:
        """Confidence interval for the expected delivered fraction over the
        window.

        Around ``delivered_fraction``, as ``mean_availability_interval``
        is around the availability: an exact one has no error, and the
        interval is that value; otherwise it is the mean of the
        simulations' delivered fractions (the conditional ones, given the
        modules' histories, where those apply), with standard error ``std
        / sqrt(n)`` (of antithetic pairs' means, for an antithetic run),
        and the interval, clipped to [0, 1], describes the simulation
        error. Its ``method`` says how the estimate was found:
        ``"exact"`` (``mission_capacity`` works it out, see
        ``delivered_control``), ``"conditional"`` (see
        [`ConditionalRun`][repyability.ConditionalRun]) or
        ``"simulated"``, the simulations' own.

        Parameters
        ----------
        confidence : float, optional
            The confidence level, strictly between 0 and 1, by default 0.95.

        Returns
        -------
        ConfidenceInterval
            The estimate, bounds, standard error, number of simulations and
            method.

        Raises
        ------
        ValueError
            If ``confidence`` is not in (0, 1), or the result has no
            delivered fractions (no capacities, or no demand).
        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        if self.delivered is None:
            raise ValueError(
                "This result has no delivered fractions: the RBD had no "
                "capacities, or no demand to measure them against."
            )
        estimate, se, method = self._delivered_estimate()
        z = montecarlo.z_value(confidence)
        return ConfidenceInterval(
            estimate=estimate,
            lower=max(0.0, estimate - z * se),
            upper=min(1.0, estimate + z * se),
            confidence=confidence,
            standard_error=se,
            n_samples=len(self.delivered),
            method=method,
        )

    def _estimate(self) -> Tuple[float, float, str]:
        """The run's estimate of the expected availability over the window,
        its standard error and how it was found (see
        ``mean_availability_interval``)."""
        control, conditional = self.control_variate, self.conditional
        if control is not None and control.itself:
            return control.exact, 0.0, "exact"
        if self.uptimes is None:
            raise ValueError(
                "This result has no per-simulation up times to estimate "
                "the interval from."
            )
        T = self.time_simulated_to
        fractions = np.asarray(self.uptimes, dtype=float) / T
        method = "simulated"
        if control is not None:
            fractions = control.controlled(fractions)
            method = "control_variate"
        elif conditional is not None and (
            conditional.informative or not conditional.whole
        ):
            # A run of the modules alone: its own values are theirs.
            method = "conditional"
            if conditional.whole:
                assert conditional.uptimes is not None
                fractions = np.asarray(conditional.uptimes, dtype=float) / T
        error = (
            math.nan
            if conditional is not None and conditional.unknown
            else montecarlo.standard_error(fractions, self.antithetic)
        )
        return float(np.mean(fractions)), error, method

    @property
    def mean_availability(self) -> float:
        """The run's estimate of the expected availability over the window:
        the estimate ``mean_availability_interval`` gives, exact
        where the exact methods work it out, given the modules' histories
        where those apply, and otherwise the simulations' own,
        ``sample_mean_availability`` (see the class's notes). The
        long-run value is ``RepairableRBD.mean_availability()``.

        Returns
        -------
        float
            The estimated mean availability over the window.
        """
        exact = (
            self.control_variate is not None and self.control_variate.itself
        )
        if self.uptimes is None and not exact:
            # A result built without each simulation's up time.
            return self.sample_mean_availability
        return self._estimate()[0]

    @property
    def sample_mean_availability(self) -> float:
        """The simulations' own mean availability over the window,
        ``system_uptime / (n_simulations * time_simulated_to)``, whatever
        ``mean_availability`` is.

        Returns
        -------
        float
            The fraction of the simulated time the system was up.
        """
        return float(self.system_uptime) / (
            self.n_simulations * self.time_simulated_to
        )

    def mean_availability_interval(
        self, confidence: float = 0.95
    ) -> ConfidenceInterval:
        """Confidence interval for the expected availability over the window.

        Around ``mean_availability``: an exact one has no error, and the
        interval is that value; otherwise it is the mean of the
        simulations' values (their fractions of the window up,
        ``uptimes / time_simulated_to``, controlled or conditional ones),
        which by the central limit theorem is normal with standard error
        ``std / sqrt(n)`` of those values (of antithetic pairs' means, for
        an antithetic run), from which the interval ``estimate +/- z *
        standard_error`` is built, clipped to [0, 1]. It describes the
        simulation error, and narrows like ``1 / sqrt(n)``;
        ``availability(tolerance=...)`` runs until it is narrow enough. Its
        ``method`` says how the estimate was found: ``"exact"``, by the
        exact methods (a ``control_variate`` that is the system itself, see
        [`ControlVariate`][repyability.ControlVariate]);
        ``"control_variate"``, the simulations' fractions controlled by an
        exact twin; ``"conditional"``, each simulation's expected fraction
        up given its modules' histories (see
        [`ConditionalRun`][repyability.ConditionalRun]); ``"simulated"``,
        the simulations' own.

        Parameters
        ----------
        confidence : float, optional
            The confidence level, strictly between 0 and 1, by default 0.95.

        Returns
        -------
        ConfidenceInterval
            The estimate, bounds, standard error, number of simulations and
            method.

        Raises
        ------
        ValueError
            If ``confidence`` is not in (0, 1), or the result has no
            per-simulation up times (one built by hand without them).
        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        if self.uptimes is None:
            raise ValueError(
                "This result has no per-simulation up times to estimate "
                "the interval from."
            )
        if self.control_variate is not None and self.control_variate.itself:
            return self.control_variate._exactly(confidence, len(self.uptimes))
        estimate, se, method = self._estimate()
        z = montecarlo.z_value(confidence)
        unknown = np.isnan(se)
        return ConfidenceInterval(
            estimate=estimate,
            lower=np.nan if unknown else max(0.0, estimate - z * se),
            upper=np.nan if unknown else min(1.0, estimate + z * se),
            confidence=confidence,
            standard_error=se,
            n_samples=len(self.uptimes),
            method=method,
        )

    @property
    def availability_se(self) -> np.ndarray:
        """Pointwise standard error of the availability estimate.

        At each time in ``timeline`` the availability is the proportion of
        the ``n_simulations`` systems that were up, so its sampling standard
        error is the binomial ``sqrt(A (1 - A) / n)``. It is 0 where the
        estimate is 0 or 1; ``availability_interval`` stays informative
        there. It treats the simulations as independent, which antithetic
        ones are not. For a run of the modules alone (``conditional=True``,
        see ``conditional``), each simulation's value is its chance of being
        up then, and the error is that of their mean, from their mean
        square.

        Returns
        -------
        numpy.ndarray
            The standard error at each time in ``timeline``.
        """
        p = np.asarray(self.availability, dtype=float)
        if self.conditional is not None and not self.conditional.whole:
            if self.conditional.unknown:
                # The modules never changed state (#215).
                return np.full_like(p, np.nan)
            square = self.conditional.availability_square
            assert square is not None
            n = self.n_simulations
            if n < 2:
                return np.zeros_like(p)
            variance = np.maximum(square - p * p, 0.0) * n / (n - 1)
            return np.sqrt(variance / n)
        return np.sqrt(p * (1.0 - p) / self.n_simulations)

    def availability_interval(
        self, confidence: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Pointwise confidence band for the availability curve.

        Uses the Wilson score interval for a binomial proportion, which
        remains well-behaved when the estimated availability is at or near 0
        or 1 (where the plain normal interval collapses to zero width). For
        a run of the modules alone (``conditional=True``, see
        ``conditional``), whose simulations' values are chances rather than
        0 or 1, the normal interval of their mean (``availability_se``).

        Parameters
        ----------
        confidence : float, optional
            The confidence level, strictly between 0 and 1, by default 0.95.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            The lower and upper bounds at each time in ``timeline``, within
            ``[0, 1]``.

        Raises
        ------
        ValueError
            If ``confidence`` is not strictly between 0 and 1.
        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        z = float(ndtri(0.5 + confidence / 2.0))
        p = np.asarray(self.availability, dtype=float)
        if self.conditional is not None and not self.conditional.whole:
            se = self.availability_se
            return (
                np.clip(p - z * se, 0.0, 1.0),
                np.clip(p + z * se, 0.0, 1.0),
            )
        n = self.n_simulations
        denominator = 1.0 + z**2 / n
        centre = (p + z**2 / (2.0 * n)) / denominator
        half_width = (z / denominator) * np.sqrt(
            p * (1.0 - p) / n + z**2 / (4.0 * n**2)
        )
        lower = np.clip(centre - half_width, 0.0, 1.0)
        upper = np.clip(centre + half_width, 0.0, 1.0)
        return lower, upper

    @property
    def mean_up_time(self) -> float:
        """Simulation estimate of the Mean Up Time,
        ``system uptime / (system failures + planned outages)``: an up
        period ends at either. Infinite if the system was never observed to
        go down (0.0 if it was never up).

        Note: estimated from a finite window, so each simulation's final
        (unfinished) up period is censored; for windows that are short
        relative to the up-down cycle this biases the estimate. Prefer the
        exact ``RepairableRBD.mean_up_time()`` for steady-state values.

        Returns
        -------
        float
            The estimated mean up time, possibly ``inf``.
        """
        outages = self.system_failures + self.system_planned_outages
        if outages > 0:
            return self.system_uptime / outages
        return float("inf") if self.system_uptime > 0 else 0.0

    @property
    def mean_down_time(self) -> float:
        """Simulation estimate of the Mean Down Time,
        ``system downtime / system restorations``. Infinite if downtime was
        observed but never restored (0.0 if the system was never down).

        Note: estimated from a finite window (final unfinished down periods
        are censored), so short windows bias the estimate. Prefer the exact
        ``RepairableRBD.mean_down_time()`` for steady-state values.

        Returns
        -------
        float
            The estimated mean down time, possibly ``inf``.
        """
        if self.system_restorations > 0:
            return self.system_downtime / self.system_restorations
        return float("inf") if self.system_downtime > 0 else 0.0

    @property
    def failure_frequency(self) -> float:
        """Simulation estimate of the system failure frequency (failures per
        unit time), ``system failures / total simulated time``. Planned
        outages are not failures.

        The total simulated time is ``n_simulations * time_simulated_to``.
        The exact steady-state counterpart is
        ``RepairableRBD.system_failure_frequency()``; over a short window the
        estimate is biased, as every simulation starts with its components
        working.

        Returns
        -------
        float
            The estimated number of system failures per unit time.
        """
        return self.system_failures / (
            self.n_simulations * self.time_simulated_to
        )

    def __repr__(self) -> str:
        # A summary (#223, #235): the curve and totals are in the fields.
        parts = []
        exact = (
            self.control_variate is not None and self.control_variate.itself
        )
        if self.uptimes is not None or exact:
            estimate, error, method = self._estimate()
            parts += [
                f"mean_availability={estimate:.6g}",
                f"standard_error={error:.3g}",
                f"method={method!r}",
            ]
        parts += [
            f"sample_mean_availability={self.sample_mean_availability:.6g}",
            f"system_failures={self.system_failures:g}",
            f"n_simulations={self.n_simulations}",
            f"time_simulated_to={self.time_simulated_to:g}",
        ]
        if self.cost is not None:
            parts.append(f"cost={self.cost!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


@dataclass
class SparesDemand(_ResultMapping):
    """How many spares a component uses over a horizon: the distribution of
    its replacements, from new, for one system or a fleet of them.

    Returned (one per component) by ``RepairableRBD.spares_demand``. A
    component uses a spare at each failure and each preventive replacement
    (a standby group, at each of its units' failures). Like the other result
    types it is also a read-only mapping of its fields.

    Attributes
    ----------
    probabilities : numpy.ndarray
        The probability of each number of replacements, ``0, 1, 2, ...``;
        they sum to 1 (up to a tail below about 1e-12).
    horizon : float
        The time they are counted over, from new.
    fleet : int
        How many systems use them, each from new.
    method : str
        ``"exact"``, worked out, or ``"simulate"``, the
        fractions of simulations.
    members : tuple or None
        The components whose spares a part pools (see ``spares_demand``'s
        ``parts``), or None for one component's.

    Examples
    --------
    A component with a constant failure rate of 0.01, replaced in no time,
    uses a Poisson number of spares, 10 on average in 1,000 hours:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "pump"), ("pump", "t")],
    ...     {
    ...         "pump": {
    ...             "reliability": surv.Exponential.from_params([0.01]),
    ...             "repairability": "instant",
    ...         }
    ...     },
    ... )
    >>> demand = rbd.spares_demand(1000.0)["pump"]
    >>> round(demand.mean, 4)
    10.0
    >>> demand.stock(0.95)  # covers the 1,000 hours 95% of the time
    15
    """

    probabilities: np.ndarray
    horizon: float
    fleet: int
    method: str
    members: Optional[tuple] = None

    def __repr__(self) -> str:
        # A summary (#235): the distribution is in ``probabilities``.
        parts = [
            f"mean={float(self.mean):.6g}",
            f"std={float(self.std):.6g}",
            f"probabilities=<{len(self.probabilities)} values>",
            f"horizon={self.horizon:g}",
            f"fleet={self.fleet}",
            f"method={self.method!r}",
        ]
        if self.members is not None:
            parts.append(f"members={self.members!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    @property
    def mean(self) -> float:
        """The expected number of spares used (a property, as the other
        results' values are).

        Returns
        -------
        float
            The mean number of replacements.
        """
        return float(self.probabilities @ np.arange(len(self.probabilities)))

    @property
    def std(self) -> float:
        """The standard deviation of the number of spares used (a
        property, as ``mean`` is).

        Returns
        -------
        float
            The standard deviation of the number of replacements.
        """
        counts = np.arange(len(self.probabilities))
        return float(np.sqrt(self.probabilities @ (counts - self.mean) ** 2))

    def covered(self, stock: int) -> float:
        """The probability that ``stock`` spares cover the horizon's
        demand: that it is ``stock`` or fewer.

        Parameters
        ----------
        stock : int
            The spares held, none replenished.

        Returns
        -------
        float
            The probability.
        """
        if stock < 0:
            return 0.0
        return float(min(self.probabilities[: int(stock) + 1].sum(), 1.0))

    def stock(self, probability: float) -> int:
        """The fewest spares that cover the horizon's demand with at least
        ``probability``, none replenished.

        Parameters
        ----------
        probability : float
            The chance of not running out, in ``[0, 1)``.

        Returns
        -------
        int
            The stock.

        Raises
        ------
        ValueError
            If ``probability`` is not in ``[0, 1)``.
        """
        if not 0.0 <= probability < 1.0:
            raise ValueError(
                f"probability must be in [0, 1), got {probability!r}."
            )
        cumulative = np.cumsum(self.probabilities)
        return int(np.searchsorted(cumulative, probability - 1e-12))


@dataclass
class SparesStock(_ResultMapping):
    """The stock of a component's spares that meets a target when each
    spare used is reordered at once and arrives a lead time later
    (one-for-one, or ``(S - 1, S)``, replenishment), in the long run.

    Returned (one per component) by ``RepairableRBD.spares_stock``. With a
    stock of ``S``, a spare is on the shelf when fewer than ``S`` are on
    order: those used in the last lead time. A unit whose repair waits for
    a spare is down, so it makes no demand until the spare comes: of the
    ``sources`` units drawing on the shelf, ``k - S`` are waiting when
    ``k > S`` are on order, and the demand is that of the rest. The
    values for a stock take that in (see ``fill_rate_for``). Like the
    other result types it is also a read-only mapping of its fields.

    Attributes
    ----------
    stock : int
        The fewest spares that meet the targets.
    fill_rate : float
        With that stock, the fraction of demands met from the shelf.
    stockout_probability : float
        With that stock, the fraction of time none is on the shelf.
    lead_time : float
        The time a spare ordered takes to arrive.
    fleet : int
        How many systems draw on the stock.
    on_order : numpy.ndarray
        The distribution of how many spares are on order at a random time
        were the demand to go on while repairs wait: the demand in a lead
        time. The stock's own is ``on_order_for(stock)``.
    on_order_at_demand : numpy.ndarray
        The same, as a demand finds it (not counting itself).
    members : tuple or None
        The components whose spares a part pools (see ``spares_stock``'s
        ``parts``), or None for one component's.
    sources : int or None
        How many units draw on the shelf: the fleet times the components
        (a part's members). None takes the demand as going on while a
        repair waits, as for units replaced or tested on the same dates,
        whose demands come together.
    exact : bool
        Whether the values for a stock are exact: for units with a
        constant failure rate, the same for each, replaced in no time and
        on no schedule, the spares on order are those of a finite source
        (a machine-repairman model), exactly. Otherwise they are the
        demand in a lead time reweighted as that model has it (with
        ``sources``; without, the demand as if it went on), an
        approximation: close where stock-outs are rare, and several percent
        off or more where they are common (see ``spares_stock``).
    method : str
        How the stock was found: ``"exact"``, ``"approximate"`` (the
        demand in a lead time, see ``exact``) or ``"simulated"`` (the shelf in
        the runs,
        where the approximation would hold more than needed: see
        ``spares_stock``).
    reason : str or None
        Why it was simulated, or what is approximate and how to get the
        shelf's own values.
    simulated : dict or None
        With ``method="simulated"``, the ``fill_rate`` and
        ``stockout_probability`` simulated at each stock tried, by stock
        (``fill_rate_for`` and ``stockout_probability_for`` give these
        for a stock tried, the approximation for another).
    emergency_time : float or None
        The time an emergency order takes, where the shelf may place one:
        a demand that would wait longer than this for a spare does so in
        place of its ordinary order.
    emergency_cost : float or None
        What each emergency order costs, as given.
    emergency_probability : float or None
        With that stock, the chance that an order is an emergency.
    emergency_rate : float or None
        With that stock, the emergency orders expected per unit of time.
    emergency_cost_rate : float or None
        What those cost per unit of time (None with no
        ``emergency_cost``).

    Examples
    --------
    A component with a constant failure rate of 0.01, replaced in no time,
    and a lead time of 300 hours: were the demand to go on, the spares on
    order would be Poisson, 3 on average; a unit waiting for a spare makes
    none, and 7 on the shelf meet 97.8% of demands:

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "pump"), ("pump", "t")],
    ...     {
    ...         "pump": {
    ...             "reliability": surv.Exponential.from_params([0.01]),
    ...             "repairability": "instant",
    ...         }
    ...     },
    ... )
    >>> stock = rbd.spares_stock(300.0, fill_rate=0.95)["pump"]
    >>> stock.stock
    7
    >>> round(stock.fill_rate, 4)
    0.9781
    >>> stock.exact
    True
    """

    stock: int
    fill_rate: float
    stockout_probability: float
    lead_time: float
    fleet: int
    on_order: np.ndarray
    on_order_at_demand: np.ndarray
    members: Optional[tuple] = None
    sources: Optional[int] = None
    exact: bool = False
    method: str = ""
    reason: Optional[str] = None
    simulated: Optional[Dict[int, Dict[str, float]]] = None
    emergency_time: Optional[float] = None
    emergency_cost: Optional[float] = None
    emergency_probability: Optional[float] = None
    emergency_rate: Optional[float] = None
    emergency_cost_rate: Optional[float] = None

    def __post_init__(self):
        if not self.method:
            object.__setattr__(
                self, "method", "exact" if self.exact else "approximate"
            )

    def _demand_rate(self) -> float:
        """The demand per unit of time were no repair to wait."""
        on_order = np.asarray(self.on_order, dtype=float)
        return float(np.arange(len(on_order)) @ on_order) / self.lead_time

    def _urgent(self, stock: int) -> Tuple[np.ndarray, np.ndarray]:
        """With emergency orders and ``stock`` held: the chance, at a
        random time, of ``i`` ordinary orders due later than the emergency
        time ``E`` from now (a row each, no more than the stock: the next
        demand would be an emergency) and ``j`` orders due sooner, of
        either kind (a column each); and the share of the demand going on
        in each (``a_k`` of ``_held``, at ``k = i + j`` on order).

        An order is in the first group for ``L - E`` and then in the
        second for ``E``, an emergency in the second alone. With Poisson
        demand at a rate ``R a_k`` the chances are in proportion to ``(R
        (L - E))^i / i!  (R E)^j / j!`` times the product of ``a_m`` for
        ``m < k``, whatever the times' distributions (Moinzadeh and
        Schmidt 1991, whose demand goes on: ``a_k = 1``). Worked in
        logarithms, so that a small stock against a long lead time keeps
        its digits."""
        from scipy.special import gammaln, xlogy

        assert self.sources is not None and self.emergency_time is not None
        n = int(self.sources)
        rate, urgent = self._demand_rate(), float(self.emergency_time)
        i, j = np.ogrid[: stock + 1, : stock + n + 1]
        k = np.arange(2 * stock + n + 1)
        going = np.clip(n - np.maximum(k - stock, 0), 0, None) / n
        with np.errstate(divide="ignore"):
            reached = np.concatenate(([0.0], np.cumsum(np.log(going))))
        weight = (
            xlogy(i, rate * (self.lead_time - urgent))
            - gammaln(i + 1.0)
            + xlogy(j, rate * urgent)
            - gammaln(j + 1.0)
            + reached[i + j]
        )
        chance = np.exp(weight - weight.max())
        return chance / chance.sum(), going[i + j]

    def _held(self, stock: int) -> Tuple[np.ndarray, np.ndarray]:
        """The spares on order with ``stock`` on the shelf, at a random
        time and as a demand finds them: ``on_order`` and
        ``on_order_at_demand`` reweighted by the units still up. With
        ``n`` sources and ``k`` on order, ``a_k = (n - max(0, k - S)) /
        n`` of the demand goes on; a random time finds ``k`` as often as
        ``on_order[k]`` times the product of ``a_j`` for ``j < k``, and a
        demand as ``on_order_at_demand[k]`` times that and ``a_k``. For
        Poisson demand (a constant failure rate, replaced in no time)
        that is the finite source's distribution exactly, whatever the
        lead time's (it is insensitive to it), and a demand finds it as a
        random time does but weighed by the demand going on (the arrival
        theorem)."""
        if self.emergency_time is not None:
            chance, up = self._urgent(stock)
            i, j = np.indices(chance.shape)
            found = [
                np.bincount((i + j).ravel(), weights=weight.ravel())
                for weight in (chance, chance * up)
            ]
            return found[0], found[1] / found[1].sum()
        random = np.asarray(self.on_order, dtype=float)
        before = np.asarray(self.on_order_at_demand, dtype=float)
        if self.sources is None:
            return random, before
        n = int(self.sources)
        size = stock + n + 1
        random = np.pad(random, (0, max(size - len(random), 0)))[:size]
        before = np.pad(before, (0, max(size - len(before), 0)))[:size]
        k = np.arange(size)
        going = np.clip(n - np.maximum(k - stock, 0), 0, None) / n
        reached = np.concatenate(([1.0], np.cumprod(going)[:-1]))
        at_random = random * reached
        at_demand = before * reached * going
        if at_random.sum() <= 0.0:
            # All of the demand in a lead time is past what the shelf
            # and the units can hold: every unit is waiting.
            at_random = np.zeros(size)
            at_random[-1] = 1.0
        if at_demand.sum() <= 0.0:
            at_demand = np.zeros(size)
            at_demand[-2] = 1.0
        return at_random / at_random.sum(), at_demand / at_demand.sum()

    def on_order_for(self, stock: int) -> np.ndarray:
        """The distribution of how many spares are on order at a random
        time with ``stock`` on the shelf: no more than the stock and the
        units drawing on it, as a unit waiting for a spare makes no
        demand.

        Parameters
        ----------
        stock : int
            The spares held.

        Returns
        -------
        numpy.ndarray
            The probabilities of ``0, 1, 2, ...`` on order.
        """
        return self._held(max(int(stock), 0))[0]

    def fill_rate_for(self, stock: int) -> float:
        """The fraction of demands a stock of ``stock`` meets from the
        shelf: that a demand finds fewer than ``stock`` on order, a unit
        waiting for a spare making no demand.

        Parameters
        ----------
        stock : int
            The spares held.

        Returns
        -------
        float
            The fill rate.
        """
        if stock <= 0:
            return 0.0
        if self.simulated and int(stock) in self.simulated:
            return float(self.simulated[int(stock)]["fill_rate"])
        at_demand = self._held(int(stock))[1]
        return float(min(at_demand[: int(stock)].sum(), 1.0))

    def stockout_probability_for(self, stock: int) -> float:
        """The fraction of time a stock of ``stock`` leaves the shelf
        empty: that ``stock`` or more are on order, a unit waiting for a
        spare making no demand.

        Parameters
        ----------
        stock : int
            The spares held.

        Returns
        -------
        float
            The stock-out probability.
        """
        if stock <= 0:
            return 1.0
        if self.simulated and int(stock) in self.simulated:
            return float(self.simulated[int(stock)]["stockout_probability"])
        at_random = self._held(int(stock))[0]
        return float(max(1.0 - at_random[: int(stock)].sum(), 0.0))

    def emergency_rate_for(self, stock: int) -> float:
        """The emergency orders expected per unit of time with ``stock``
        on the shelf: the demands that find as many ordinary orders as the
        stock, all due later than an emergency order would be.

        Parameters
        ----------
        stock : int
            The spares held.

        Returns
        -------
        float
            The rate (0 where the shelf places no emergency order).
        """
        if self.emergency_time is None:
            return 0.0
        chance, up = self._urgent(max(int(stock), 0))
        return self._demand_rate() * float((chance * up)[-1].sum())

    def emergency_probability_for(self, stock: int) -> float:
        """The chance that an order is an emergency with ``stock`` on the
        shelf.

        Parameters
        ----------
        stock : int
            The spares held.

        Returns
        -------
        float
            The probability (0 where the shelf places no emergency
            order).
        """
        if self.emergency_time is None:
            return 0.0
        chance, up = self._urgent(max(int(stock), 0))
        demand = chance * up
        return float(demand[-1].sum() / demand.sum())


@dataclass
class SimulatedSparesStock(_ResultMapping):
    """The stock of a component's spares (or a part's) that meets a target
    over a horizon from new, simulated with the shelf in the runs: each
    spare used is reordered at once and arrives a lead time later, and a
    repair that finds the shelf empty waits for the next to arrive (so
    the unit is down longer, and its next failures come later).

    Returned (one per component or part) by
    ``RepairableRBD.spares_stock(method="simulate")``. Like the other
    result types it is also a read-only mapping of its fields.

    Attributes
    ----------
    stock : int
        The fewest spares that meet the targets.
    no_stockout : float
        With that stock, the share of runs in which no repair waited for a
        spare over the horizon.
    no_stockout_bound : float
        Its lower confidence bound at ``confidence`` (Clopper-Pearson):
        the chance of getting through the horizon without a stock-out is
        at least this, with that confidence. A ``no_stockout`` target is
        met by this bound.
    fill_rate : float
        With that stock, the share of demands met from the shelf at once,
        over every run.
    stockout_probability : float
        With that stock, the mean share of the horizon with no spare on the
        shelf.
    mean_wait : float
        With that stock, the mean time repairs waited for spares in a run,
        in all.
    mean_demand : float
        With that stock, the mean spares used in a run.
    lead_time : float
        The time a spare ordered takes to arrive.
    horizon : float
        The window simulated, from new with a full shelf.
    confidence : float
        The level of ``no_stockout_bound``.
    by_stock : dict
        Every stock tried, from 0, to the values above at it (``"stock"``
        and the same names).
    n_simulations : int
        The runs at each stock (every stock on the same seed).
    seed : int
        The seed, to repeat the runs.
    members : tuple or None
        The components whose spares a part pools, or None for one
        component's.
    method : str
        ``"simulate"``.
    emergency_time : float or None
        The time an emergency order takes, where the shelf may place one
        (see [`SparesStock`][repyability.SparesStock]).
    emergency_cost : float or None
        What each costs, as given.
    emergency_probability : float or None
        With that stock, the share of the orders, over every run, that
        were emergencies.
    emergency_probability_se : float or None
        Its standard error.
    mean_emergencies : float or None
        With that stock, the mean emergency orders in a run.
    mean_emergencies_se : float or None
        Its standard error.
    mean_emergency_cost : float or None
        What a run's emergency orders cost on average (None with no
        ``emergency_cost``).

    Examples
    --------
    A pump failing about once a year, repaired in a day, with spares that
    take two months to come: to be 90% sure (with 90% confidence) that no
    repair waits for a spare in ten years, hold three (two get through
    about 90% of runs, short of the bound):

    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> rbd = RepairableRBD(
    ...     [("s", "pump"), ("pump", "t")],
    ...     {
    ...         "pump": {
    ...             "reliability": surv.Exponential.from_params([1 / 8760]),
    ...             "repairability": surv.Exponential.from_params([1 / 24]),
    ...         }
    ...     },
    ... )
    >>> found = rbd.spares_stock(
    ...     1460.0, method="simulate", horizon=87600.0, no_stockout=0.9,
    ...     confidence=0.9, mc_samples=2000, seed=1,
    ... )["pump"]
    >>> found.stock
    3
    """

    stock: int
    no_stockout: float
    no_stockout_bound: float
    fill_rate: float
    stockout_probability: float
    mean_wait: float
    mean_demand: float
    lead_time: float
    horizon: float
    confidence: float
    by_stock: Dict[int, Dict[str, float]]
    n_simulations: int
    seed: int
    members: Optional[tuple] = None
    method: str = "simulate"
    emergency_time: Optional[float] = None
    emergency_cost: Optional[float] = None
    emergency_probability: Optional[float] = None
    emergency_probability_se: Optional[float] = None
    mean_emergencies: Optional[float] = None
    mean_emergencies_se: Optional[float] = None
    mean_emergency_cost: Optional[float] = None


@dataclass(frozen=True)
class SparesAllocation(_ResultMapping):
    """A stock of repairable spares over two echelons: what each base and
    the depot behind them hold of each part, with the spend, the expected
    backorders and the availability it gives.

    Returned by ``RepairableRBD.spares_allocation`` and, one per point of
    the front, by ``RepairableRBD.spares_front``. Like the other result
    types it is also a read-only mapping of its fields.

    A module of a part (its ``"modules"``) is ``(part, module)`` in the
    stocks and the backorders: at a base, the part's repairs there that
    wait for it, and at the depot, what the depot owes of it.

    Attributes
    ----------
    spend : float
        The price of every spare held, at the bases and the depot.
    availability : float
        The fraction of the fleet's systems not waiting for a part: the
        bases' availabilities weighed by their systems. With
        ``cannibalise=True``, that with each base's holes gathered into as
        few of its systems as can be.
    backorders : float
        The expected number of parts the bases' systems are waiting for,
        over every part and base (not the modules: a system waits for
        the part).
    depot_stock : dict
        The depot's stock of each part, ``{part: spares}``.
    base_stock : dict
        Each base's stock of each part, ``{base: {part: spares}}``.
    base_availability : dict
        Each base's availability: the diagram's chance of working with
        each of a part's places empty with chance ``EBO / (N Z)``,
        independently, with ``EBO`` the base's expected backorders of
        the part, ``N`` its systems and ``Z`` the part's number in a
        system. Where every part is needed (a series system), the
        product over parts of ``(1 - EBO / (N Z))^Z``. With
        ``cannibalise=True``, the mean number of its systems that the
        parts it has can make up, over ``N``. With
        ``waiting_demand="system"``, one less the ``EBO / N`` of every part.
    base_backorders : dict
        Each base's expected backorders of each part, ``{base: {part:
        backorders}}``.
    depot_backorders : dict
        The depot's expected backorders of each part: the bases' orders
        it has yet to send.
    depot_delay : dict
        How long a base's order of each part waits at the depot for one
        to send, on average (before the order-and-ship time).
    method : str
        ``"vari-metric"`` (a base's pipeline with its variance, a
        negative binomial) or ``"metric"`` (a Poisson pipeline).
    objective : str
        What the front it is a point of removes per unit of spend:
        ``"backorders"``, ``"availability"`` (the fleet availability
        lost to holes) or ``"log-availability"`` (the bases' logarithms of
        it); ``"given"`` for a stock given, not chosen, and
        ``"cost"`` for the one that costs the least with the systems it
        leaves waiting (``RepairableRBD.repair_levels``).
    models : dict
        The approximation each part's waits come from, ``{part: name}``:
        ``"vari-metric"``, ``"metric"``, ``"emergency orders"`` (Özkan,
        van Houtum and Serin 2015), ``"lateral supply"`` (a pool of bases
        as one shelf, how often each has a spare of its own by Axsäter
        1990 as adapted by Kranenburg 2006) or ``"lateral supply and
        emergency orders"``; and ``", waiting demand slowed"`` after it with
        a ``waiting_demand`` other than ``"full"``.
    met_from : dict
        For a part with emergency orders or sent from base to base, or with
        a ``waiting_demand`` other than ``"full"``, the
        share of each base's demands met from its own ``"shelf"``, by
        another base of its ``"pool"``, by an emergency order from the
        ``"depot"`` and by one from ``"outside"``, and the share that has
        to ``"wait"`` for the next to come back to its pool, ``{base:
        {part: shares}}``.
    emergency_rate : dict
        The emergency orders expected per unit of time, ``{base: {part:
        rate}}``.
    transfer_rate : dict
        The spares each base is sent by the others of its pool per unit
        of time, those it waited for included, ``{base: {part: rate}}``.
    supply_cost_rate : float
        What the emergency orders and the transfers cost per unit of
        time, over every part and base.
    availability_in_place : float or None
        With ``cannibalise=True``, what the availability would be with
        each hole left in the system it opened in, as it is worked out
        without; None without.
    """

    spend: float
    availability: float
    backorders: float
    depot_stock: Dict[Hashable, int]
    base_stock: Dict[Hashable, Dict[Hashable, int]]
    base_availability: Dict[Hashable, float]
    base_backorders: Dict[Hashable, Dict[Hashable, float]]
    depot_backorders: Dict[Hashable, float]
    depot_delay: Dict[Hashable, float]
    method: str
    objective: str = "backorders"
    models: Dict[Hashable, str] = field(default_factory=dict)
    met_from: Dict[Hashable, Dict[Hashable, Dict[str, float]]] = field(
        default_factory=dict
    )
    emergency_rate: Dict[Hashable, Dict[Hashable, float]] = field(
        default_factory=dict
    )
    transfer_rate: Dict[Hashable, Dict[Hashable, float]] = field(
        default_factory=dict
    )
    supply_cost_rate: float = 0.0
    availability_in_place: Optional[float] = None


@dataclass
class RepairLevels(_ResultMapping):
    """Where each part of a fleet is best repaired, or whether it is best
    thrown away, with what every other choice would cost.

    Returned by ``RepairableRBD.repair_levels``. Like the other result
    types it is also a read-only mapping of its fields.

    Every cost is over the horizon, at its present value where a
    ``discount_rate`` was given. A module of a part (its ``"modules"``) is
    ``(part, module)``.

    Attributes
    ----------
    levels : dict
        The cheapest level of each part and module: ``"base"`` (repaired
        at the base), ``"depot"`` (repaired at the depot) or
        ``"discard"`` (thrown away for a new one). A module of a part
        thrown away goes with it.
    total_cost : float
        What the fleet's parts cost at those levels: every part's
        ``part_costs`` and the ``equipment_costs``.
    alternatives : dict
        What the fleet would cost with a part or module at each level it
        can be at, everything else then at its cheapest, ``{part: {level:
        total cost}}``. At its own level that is ``total_cost``.
    part_costs : dict
        What each part and module costs beside the equipment, ``{part:
        {kind: cost}}``: the ``"work"`` (repairs, or throwing it away),
        the ``"transport"`` between the bases and the depot, the
        ``"new"`` ones bought as others are thrown away, the
        ``"spares"`` bought at the start, and the ``"waiting"`` (systems
        down for want of one).
    equipment_costs : dict
        What each piece of equipment bought costs over every site that
        has one.
    base_equipment : dict
        What is bought for each base, ``{base: [equipment]}``.
    depot_equipment : list
        What is bought for the depot.
    stock : SparesAllocation
        The spares held at those levels, with the backorders and the
        availability they give (its ``objective`` is ``"cost"``).
    """

    levels: Dict[Hashable, str]
    total_cost: float
    alternatives: Dict[Hashable, Dict[str, float]]
    part_costs: Dict[Hashable, Dict[str, float]]
    equipment_costs: Dict[Hashable, float]
    base_equipment: Dict[Hashable, List[Hashable]]
    depot_equipment: List[Hashable]
    stock: SparesAllocation


@dataclass
class TimelineSimulation(_ResultMapping):
    """Simulated up/down histories of a repairable system and its
    components, one per simulation, as timelines.

    Returned by
    [`RepairableRBD.simulate_timelines`][repyability.RepairableRBD.simulate_timelines].
    Each [`Timelines`][repyability.Timelines] works out its measures for
    every simulation at once (``uptime``, ``failures``, ``first_failure``,
    ``availability_curve()``, ...), indexes to one simulation's
    [`Timeline`][repyability.Timeline], and merges with others. Like the
    other result types it is also a read-only mapping of its fields.

    Attributes
    ----------
    system : Timelines
        The system's histories, as the event loop has them: each change's
        cause is the component whose change made it.
    components : dict
        Node -> its [`Timelines`][repyability.Timelines]: each component's
        histories (a nested RBD's, its own system's; a standby group's, the
        group's).
    time_simulated_to : float
        The window's end.
    n_simulations : int
        How many histories each holds.
    antithetic : bool
        Whether the simulations came in antithetic pairs.
    engine : str
        The engine that made them: ``"python"`` or ``"numba"``.
    method : str
        How they were made: ``"event loop"``, recorded by the event loop as
        it ran them, the simulations ``availability`` runs with the same
        seed. (Until 0.13 independent components' histories could be
        ``"streams"``, drawn from their streams, the same histories.)
    start : int
        The run's simulation the first history is (see ``join``).

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> unit = {
    ...     "reliability": surv.Weibull.from_params([100, 1.5]),
    ...     "repairability": surv.Exponential.from_params([0.5]),
    ... }
    >>> rbd = RepairableRBD(
    ...     [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    ...     {"a": unit, "b": unit},
    ... )
    >>> runs = rbd.simulate_timelines(
    ...     1000.0, mc_samples=500, seed=1, engine="python"
    ... )
    >>> runs.method, len(runs.system)
    ('event loop', 500)
    >>> pair, pump = runs.system.failures, runs.components["a"].failures
    >>> bool(pair.mean() < pump.mean())
    True

    Two halves of the run, made apart and joined, are the run:

    >>> halves = [
    ...     rbd.simulate_timelines(1000.0, mc_samples=250, seed=1, start=s)
    ...     for s in (0, 250)
    ... ]
    >>> TimelineSimulation.join(halves).system == runs.system
    True
    """

    system: Any
    components: Dict[Hashable, Any]
    time_simulated_to: float
    n_simulations: int
    antithetic: bool = False
    engine: str = "python"
    method: str = "event loop"
    start: int = 0

    @classmethod
    def join(cls, parts) -> "TimelineSimulation":
        """Consecutive ranges of one run's simulations, made apart (with
        ``simulate_timelines``' ``start``, in other processes or on other
        machines, say), as the one result of them all.

        Parameters
        ----------
        parts : iterable of TimelineSimulation
            The ranges, in any order: together, simulations ``start`` to
            ``start + n - 1`` of one run, with no gap.

        Returns
        -------
        TimelineSimulation
            Their histories one after another, from the first range's
            ``start``. Its ``engine`` and ``method`` are the parts', joined
            by commas where they differ.

        Raises
        ------
        ValueError
            If there are no parts, or they are not consecutive ranges of a
            run over one window, with the same components and pairing.
        """
        from repyability.timelines import Timelines, _stacked

        ranges = sorted(parts, key=lambda part: part.start)
        if not ranges:
            raise ValueError("Give at least one TimelineSimulation to join.")
        first = ranges[0]
        nodes = list(first.components)
        for before, after in zip(ranges, ranges[1:]):
            if after.start != before.start + before.n_simulations:
                raise ValueError(
                    f"The parts are not consecutive: simulations "
                    f"{before.start} to "
                    f"{before.start + before.n_simulations - 1} are followed "
                    f"by {after.start}."
                )
        for part in ranges:
            if (
                part.time_simulated_to != first.time_simulated_to
                or part.antithetic != first.antithetic
                or list(part.components) != nodes
            ):
                raise ValueError(
                    "The parts are not of one run: they differ in their "
                    "window, components or antithetic pairing."
                )

        def joined(timelines: list) -> Any:
            data = [timeline._data for timeline in timelines]
            return Timelines._from_data(
                _stacked(data, data[0].leaves, first.time_simulated_to),
                timelines[0].name,
            )

        def names(field: str) -> str:
            return ", ".join(
                dict.fromkeys(getattr(part, field) for part in ranges)
            )

        return cls(
            system=joined([part.system for part in ranges]),
            components={
                node: joined([part.components[node] for part in ranges])
                for node in nodes
            },
            time_simulated_to=first.time_simulated_to,
            n_simulations=sum(part.n_simulations for part in ranges),
            antithetic=first.antithetic,
            engine=names("engine"),
            method=names("method"),
            start=first.start,
        )


@dataclass
class StressStrengthResult(_ResultMapping):
    """The result of [`stress_strength`][repyability.stress_strength]: the
    chance that a strength exceeds the stress (or the largest of ``n_loads``
    stresses), ``R = P(strength > stress)``. Like the other result types it
    is also a read-only mapping of its fields.

    Attributes
    ----------
    reliability : float
        ``R``, from the models as given.
    failure_probability : float
        ``1 - R``, the chance the stress reaches the strength. Worked out
        from the strength's ``ff`` (or a closed form) rather than as
        ``1 - R``, so that it is not lost to rounding when ``R`` is near
        1.
    reliability_index : float
        The normal quantile of ``R`` (the "safety index"): the number of
        standard deviations of a normal margin that would give ``R``. It
        is infinite when ``R`` is 1 and ``-inf`` when it is 0.
    n_loads : int
        The number of independent stress applications the strength must
        survive (1 for a single stress).
    method : str
        How ``R`` was found: ``"exact"`` (a closed form), ``"numerical"``
        (quadrature) or ``"simulated"``.
    standard_error : float or None
        The Monte-Carlo standard error of ``R``; None unless simulated.
    n_samples : int or None
        The number of simulated strength and stress draws; None unless
        simulated.
    lower : float or None
        The lower bound of ``R`` from the models' parameter uncertainty;
        None unless ``uncertainty`` was asked for.
    upper : float or None
        The upper bound of ``R`` from the models' parameter uncertainty;
        None unless ``uncertainty`` was asked for.
    confidence : float or None
        The confidence level of ``lower`` and ``upper``.
    n_draws : int or None
        The number of draws of the models' parameters behind the bounds.
    """

    reliability: float
    failure_probability: float
    reliability_index: float
    n_loads: int
    method: str
    standard_error: Optional[float] = None
    n_samples: Optional[int] = None
    lower: Optional[float] = None
    upper: Optional[float] = None
    confidence: Optional[float] = None
    n_draws: Optional[int] = None


@dataclass
class StressStrengthCurve(_ResultMapping):
    """The result of
    [`stress_strength_over_time`][repyability.stress_strength_over_time]:
    the interference reliability of a strength that changes with age.

    Attributes
    ----------
    times : numpy.ndarray
        The ages, in the unit the models share.
    reliability : numpy.ndarray
        ``R(t) = P(strength at age t > stress)`` at each age.
    failure_probability : numpy.ndarray
        ``1 - R(t)``, worked out directly.
    n_loads : int
        The number of independent stress applications at each age.
    method : str
        ``"exact"`` if every age used a closed form, else ``"numerical"``.
    """

    times: Any
    reliability: Any
    failure_probability: Any
    n_loads: int
    method: str


@dataclass
class PlanVsActual(_ResultMapping):
    """A plan against what happened, and what it is worth now: returned by
    ``RepairableRBD.plan_vs_actual``.

    In plain terms: the plan's expected cash flows over the time so far
    (from ``expected_npv``) stand beside the cash flows the outage log
    implies, priced with the diagram's own costs; the variance is the
    actual less the expected. Amounts are signed as in ``ExpectedNPV``
    (costs negative, value positive), so a **positive variance is in your
    favour**: less spent, or more earned, than the plan expected. The plan
    is then valued again from the components' states now for the rest of
    the horizon, and "what happened so far plus what is expected from
    here" stands beside the original plan's value.

    Costs the log does not determine (inspections that found nothing, a
    group's set-up costs, purchases, ...) are compared on neither side:
    they are listed in ``not_compared`` with the reason, and carried at
    the plan's expectation (``as_planned_so_far``) in the re-valued plan.

    Attributes
    ----------
    now : float
        The end of the log, in the models' time from the start of the
        plan.
    horizon : float
        The plan's horizon.
    discount_rate : float
        The continuous discount rate per unit time (0: undiscounted).
    value_rate : float
        The value earned per unit time while the system works (NaN with
        a ``value_schedule``).
    plan_npv : float
        The original plan's expected net present value over the horizon.
    revalued_npv : float
        ``actual_so_far + as_planned_so_far + rest_npv``: the plan's value
        knowing what happened so far, as of the start.
    change : float
        ``revalued_npv - plan_npv``: ``variance_so_far`` plus the change in
        the expected value of the rest (``rest_npv - plan_rest_npv``).
    expected_so_far : float
        The present value of the plan's expected cash flows to ``now``, in
        the categories compared.
    actual_so_far : float
        The present value of the cash flows the log implies, in the same
        categories.
    variance_so_far : float
        ``actual_so_far - expected_so_far``.
    undiscounted_expected_so_far : float
        ``expected_so_far`` with no discounting.
    undiscounted_actual_so_far : float
        ``actual_so_far`` with no discounting.
    as_planned_so_far : float
        The present value of the plan's expected cash flows to ``now`` in
        the cells not compared, carried as planned.
    plan_rest_npv : float
        The original plan's expected value of the time from ``now`` to the
        horizon, as of the start.
    rest_npv : float
        The expected value of the time from ``now`` to the horizon from the
        states now, as of the start (``rest.npv`` is it as of ``now``).
    variance_by_category : dict
        The variance's present value by category (``"value"`` included).
    variance_by_component : dict
        The variance's present value by component.
    period_ends : list
        The ends of the periods, the horizon last; one is at ``now``.
    expected_cash_flows : list
        The plan's cash-flow rows to ``now`` that are compared, as in
        ``ExpectedNPV.cash_flows``.
    actual_cash_flows : list
        The rows the log implies, in the same form.
    variance_cash_flows : list
        Actual less expected, row for row (by period, category and
        component).
    rest_cash_flows : list
        The rest's expected rows from the states now, on the plan's clock
        and periods, present values as of the start; no acquisition.
    not_compared : list
        A dict for each priced cell the log does not determine:
        ``category``, ``component`` (None for the system's) and
        ``reason``.
    states : dict
        The components' states now that the rest was valued from.
    derived_states : list
        The components whose states came from their logs (the others were
        given).
    plan : ExpectedNPV
        The original plan over the horizon, from its start.
    rest : ExpectedNPV or None
        The rest valued as of ``now`` (its own clock from 0), with no
        acquisition cost; None if ``now`` is the horizon. With a value
        schedule or escalation, its own amounts are those from ``now``:
        ``rest_cash_flows`` are them grown and discounted to the plan's
        clock.
    rate_basis : str
        ``"nominal"`` or ``"real"``, as for ``ExpectedNPV``.
    inflation : float or None
        The continuous inflation per unit time real rates were made
        nominal with; None when not given.
    escalation : dict
        Each stream's growth per unit time, as given (see
        ``ExpectedNPV``); empty with none.
    value_schedule : ValueSchedule or None
        The value earned as steps, when given one (``value_rate`` is
        then NaN); None for a single rate.
    """

    now: float
    horizon: float
    discount_rate: float
    value_rate: float
    plan_npv: float
    revalued_npv: float
    change: float
    expected_so_far: float
    actual_so_far: float
    variance_so_far: float
    undiscounted_expected_so_far: float
    undiscounted_actual_so_far: float
    as_planned_so_far: float
    plan_rest_npv: float
    rest_npv: float
    variance_by_category: Dict[str, float]
    variance_by_component: Dict[Hashable, float]
    period_ends: List[float]
    expected_cash_flows: List[Dict[str, Any]]
    actual_cash_flows: List[Dict[str, Any]]
    variance_cash_flows: List[Dict[str, Any]]
    rest_cash_flows: List[Dict[str, Any]]
    not_compared: List[Dict[str, Any]]
    states: Dict[Hashable, Any]
    derived_states: List[Hashable]
    plan: ExpectedNPV
    rest: Optional[ExpectedNPV]
    rate_basis: str = "nominal"
    inflation: Optional[float] = None
    escalation: Dict[Hashable, float] = field(default_factory=dict)
    value_schedule: Any = None

    def __repr__(self) -> str:
        return (
            f"PlanVsActual(now={self.now:g}, horizon={self.horizon:g}, "
            f"plan_npv={self.plan_npv:.6g}, "
            f"revalued_npv={self.revalued_npv:.6g}, "
            f"variance_so_far={self.variance_so_far:.6g}, "
            f"not_compared={len(self.not_compared)})"
        )


@dataclass(frozen=True)
class ValueChange(_ResultMapping):
    """What one event, or a stretch of time in which nothing happened, did
    to a plan's value: a line of
    [`ValueNow`][repyability.ValueNow]'s ``lines``.

    Attributes
    ----------
    start : float
        When the stretch of time began, on the plan's clock; for an event,
        when it happened.
    at : float
        When the line ends: the event's time, or the stretch's end.
    event : PlanEvent or None
        What happened; None for time passing with nothing happening.
    effect : float
        What it did to the plan's value: ``cash + outlook``.
    cash : float
        The present value of the money that it took or brought in (spent is
        below 0): the event's own price; or, over a stretch of time, the
        time down, the value earned and the crews.
    outlook : float
        What it did to the expected value of the rest of the plan.
    npv : float
        The plan's value after it.
    """

    start: float
    at: float
    event: Optional[Any]
    effect: float
    cash: float
    outlook: float
    npv: float


@dataclass(frozen=True)
class ValueNow(_ResultMapping):
    """What a plan is worth now, given what has happened, and what each
    thing that happened did to that value: returned by
    [`RepairableRBD.value_now`][repyability.RepairableRBD.value_now].

    In plain terms: a plan has a value as it is made (``plan_npv``). Then
    time passes, and things fail, are repaired and replaced. Its value now
    (``npv``) is what has been spent and earned so far (``so_far``) plus
    what the rest is expected to be worth from the components' states now
    (``rest_npv``). ``lines`` goes from the one value to the other a step
    at a time, in order: each event, and each stretch of time in which
    nothing happened. Their effects add up to ``change`` exactly. Amounts
    are present values as of the plan's start, costs negative: an effect
    above 0 is in your favour.

    Attributes
    ----------
    now : float
        The time of the value, on the plan's clock.
    horizon : float
        The plan's horizon.
    discount_rate : float
        The continuous discount rate per unit time (0: undiscounted).
    value_rate : float
        The value earned per unit time while the system works (NaN with a
        ``value_schedule``).
    plan_npv : float
        The plan's expected net present value as it was made.
    npv : float
        Its value now: ``so_far + rest_npv``.
    change : float
        ``npv - plan_npv``: the sum of the lines' effects.
    so_far : float
        The present value of what has been spent (below 0) and earned.
    undiscounted_so_far : float
        ``so_far`` with no discounting.
    rest_npv : float
        The expected value of the time from ``now`` to the horizon from the
        ``states``, as of the plan's start (``rest.npv`` is it as of
        ``now``), less the planned replacements ``assumed`` done now.
    lines : list of ValueChange
        What happened, in order, each event with its effect, and the time
        between them.
    time_passed : float
        The effect of the time in which nothing happened, in all.
    by_component : dict
        The effect of each component's events, in all (None: of money that
        is no component's).
    states : dict
        Each component's [`NodeState`][repyability.NodeState] now, by the
        history, that the rest was valued from.
    assumed : dict
        What the history does not say and the plan has settled by now, by
        component: ``"replaced"`` for one whose planned replacement is due
        and not recorded, taken as done now at the plan's price;
        ``"restored"`` for one whose repair, or replacement, has gone on
        for longer than the plan has it ever take, taken as over now.
    rest : ExpectedNPV
        The rest valued as of ``now`` (its own clock from 0), with no
        acquisition cost.
    rate_basis : str
        ``"nominal"`` or ``"real"``, as for ``ExpectedNPV``.
    inflation : float or None
        The continuous inflation per unit time real rates were made
        nominal with; None when not given.
    escalation : dict
        Each stream's growth per unit time, as given (see
        ``ExpectedNPV``); empty with none.
    value_schedule : ValueSchedule or None
        The value earned as steps, when given one (``value_rate`` is then
        NaN); None for a single rate.
    """

    now: float
    horizon: float
    discount_rate: float
    value_rate: float
    plan_npv: float
    npv: float
    change: float
    so_far: float
    undiscounted_so_far: float
    rest_npv: float
    lines: List[ValueChange]
    time_passed: float
    by_component: Dict[Optional[Hashable], float]
    states: Dict[Hashable, Any]
    assumed: Dict[Hashable, str]
    rest: ExpectedNPV
    rate_basis: str = "nominal"
    inflation: Optional[float] = None
    escalation: Dict[Hashable, float] = field(default_factory=dict)
    value_schedule: Any = None

    def __repr__(self) -> str:
        return (
            f"ValueNow(now={self.now:g}, horizon={self.horizon:g}, "
            f"plan_npv={self.plan_npv:.6g}, npv={self.npv:.6g}, "
            f"so_far={self.so_far:.6g}, rest_npv={self.rest_npv:.6g}, "
            f"lines={len(self.lines)})"
        )


@dataclass(frozen=True)
class ActionValue(_ResultMapping):
    """What one choice about a component's next planned replacement is
    worth: one of the ``actions`` of
    [`NextActions`][repyability.NextActions].

    Attributes
    ----------
    component : hashable
        The component.
    kind : str
        ``"replace"`` (as planned), ``"now"``, ``"defer"`` or ``"skip"``.
    due : float
        When the component's next planned replacement is then due, on the
        plan's clock: ``now`` for one done now, and for one left out, when
        the one after it is.
    npv : float
        What the rest of the plan is then expected to be worth, a
        replacement done now paid for: a present value as of the plan's
        start.
    saving : float
        What it saves against replacing as planned: that value less the
        plan's (above 0: worth more than the plan).
    """

    component: Hashable
    kind: str
    due: float
    npv: float
    saving: float


@dataclass(frozen=True)
class NextActions(_ResultMapping):
    """What each component's next planned replacement is worth, done now,
    when it is due, later or not at all: returned by
    [`RepairableRBD.next_actions`][repyability.RepairableRBD.next_actions].

    Each choice is valued to the plan's horizon with everything else as
    planned. Amounts are present values as of the plan's start, costs
    negative.

    Attributes
    ----------
    now : float
        The time of the choice, on the plan's clock.
    horizon : float
        The plan's horizon.
    discount_rate : float
        The continuous discount rate per unit time (0: undiscounted).
    value_rate : float
        The value earned per unit time while the system works (NaN with a
        ``value_schedule``).
    rest_npv : float
        What the rest of the plan is worth as planned, as
        [`ValueNow`][repyability.ValueNow] has it.
    actions : dict
        ``{component: (ActionValue, ...)}``: the choices for each component
        in service that has a planned replacement, replacing as planned
        first.
    best : dict
        ``{component: ActionValue}``: the one of each worth the most (on a
        tie, the first).
    states : dict
        Each component's state now, by the history.
    assumed : dict
        What the history does not say and the plan has settled by now, as
        [`ValueNow`][repyability.ValueNow] has it.
    rate_basis : str
        ``"nominal"`` or ``"real"``, as for ``ExpectedNPV``.
    inflation : float or None
        The continuous inflation per unit time real rates were made
        nominal with; None when not given.
    escalation : dict
        Each stream's growth per unit time, as given (see
        ``ExpectedNPV``); empty with none.
    value_schedule : ValueSchedule or None
        The value earned as steps, when given one (``value_rate`` is then
        NaN); None for a single rate.
    """

    now: float
    horizon: float
    discount_rate: float
    value_rate: float
    rest_npv: float
    actions: Dict[Hashable, Tuple[ActionValue, ...]]
    best: Dict[Hashable, ActionValue]
    states: Dict[Hashable, Any]
    assumed: Dict[Hashable, str]
    rate_basis: str = "nominal"
    inflation: Optional[float] = None
    escalation: Dict[Hashable, float] = field(default_factory=dict)
    value_schedule: Any = None

    def __repr__(self) -> str:
        best = ", ".join(
            f"{node!r}: {choice.kind!r}" for node, choice in self.best.items()
        )
        return (
            f"NextActions(now={self.now:g}, horizon={self.horizon:g}, "
            f"rest_npv={self.rest_npv:.6g}, best={{{best}}})"
        )


@dataclass(frozen=True)
class NodeActionRates(_ResultMapping):
    """A component's actions per unit time in the long run: returned, one
    for each component, by
    [`RepairableRBD.node_action_rates`][repyability.RepairableRBD.node_action_rates].

    A long-run rate is the expected number of actions in a long window
    over its length. Multiplied by a price per action, it is that
    action's cost per unit time, as
    [`expected_cost_rate`][repyability.RepairableRBD.expected_cost_rate]
    counts them.

    Attributes
    ----------
    corrective : float
        Failures per unit time, each one a repair (or replacement): of a
        standby group, its units' failures.
    preventive : float
        Preventive replacements per unit time, under age or block
        replacement or on condition; 0 for a component that has none.

    Examples
    --------
    >>> from repyability import NodeActionRates
    >>> rates = NodeActionRates(corrective=0.002, preventive=0.01)
    >>> rates.to_dict()
    {'corrective': 0.002, 'preventive': 0.01}
    """

    corrective: float
    preventive: float


@dataclass(frozen=True)
class CrewJob(_ResultMapping):
    """A job the repair crews work on: returned by
    [`RepairableRBD.crew_jobs`][repyability.RepairableRBD.crew_jobs].

    A plain component is one job. Each unit of a standby group is a job of
    its own, so a group of three units can keep three crews busy.

    Attributes
    ----------
    node : Hashable
        The component (or standby group) the job is for.
    unit : int or None
        ``None`` for a plain component; for a standby group, the unit's
        number in the group, from 0.

    Examples
    --------
    >>> from repyability import CrewJob
    >>> CrewJob("pumps", 1).to_dict()
    {'node': 'pumps', 'unit': 1}
    """

    node: Hashable
    unit: Optional[int]


@dataclass(frozen=True)
class CrewStates(_ResultMapping):
    """The repair crews' Markov chain in the long run: returned by
    [`RepairableRBD.crew_states`][repyability.RepairableRBD.crew_states].

    With fewer repair crews than jobs, a failed component may wait for a
    crew, so the components no longer fail and recover independently. The
    long-run values then come from a Markov chain whose states say which
    components are up and which jobs are waiting (and, where the crews
    have a delay before they start, how far each has come). In each state each
    component the crews serve is either up (1) or down (0). A long-run
    value is the average of its value in each state, weighed by the
    states' ``probabilities``: a node's long-run availability is
    ``probabilities @ node_availability[node]``.

    Attributes
    ----------
    node_availability : dict
        ``{node: array}``: each node's availability in each state. 1 or 0
        for a component the crews serve, and for a node held working or
        broken; a nested RBD's own long-run availability in every state
        (it has crews of its own); 1 for the input and output nodes.
    probabilities : numpy.ndarray
        Each state's long-run probability, adding up to 1.
    call_out_rate : numpy.ndarray or None
        With a call-out crew (``call_out``), the rate at which it is
        called in each state: ``probabilities @ call_out_rate`` is its
        call-outs per unit time in the long run. Zeros without one (None
        for a result made without it).
    call_out_engaged : numpy.ndarray or None
        1 in the states the call-out crew is engaged in, else 0:
        ``probabilities @ call_out_engaged`` is the fraction of the time
        it is engaged.

    Examples
    --------
    >>> import numpy as np
    >>> from repyability import CrewStates
    >>> states = CrewStates(
    ...     {"a": np.array([1.0, 0.0])}, np.array([0.9, 0.1])
    ... )
    >>> float(states.probabilities @ states.node_availability["a"])
    0.9
    """

    node_availability: Dict[Hashable, np.ndarray]
    probabilities: np.ndarray
    call_out_rate: Optional[np.ndarray] = None
    call_out_engaged: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        # A summary (#235): the states' values are in the fields.
        return (
            f"CrewStates(n_states={len(self.probabilities)}, "
            f"nodes={len(self.node_availability)})"
        )


@dataclass(frozen=True)
class ReplacementCycle(_ResultMapping):
    """The renewal cycle of a component under block replacement or
    replaced on condition, in the long run: returned by
    [`RepairableRBD.replacement_cycle`][repyability.RepairableRBD.replacement_cycle].

    Under block replacement every ``T`` a unit is replaced at each multiple
    of ``T`` at which it is up, and repaired at each failure in between;
    replaced on condition, it is inspected every ``T`` and replaced when
    an inspection finds it worn. Its long-run values repeat over each
    interval, which ``phase`` cuts into cells. Each mean over the cycle's
    ``length`` is a long-run rate: ``up / length`` is the component's
    long-run availability, and ``failures / length`` its failures per
    unit time.

    Attributes
    ----------
    up : float
        The mean time up in a cycle.
    length : float
        The mean length of a cycle.
    failures : float
        The mean number of failures in a cycle.
    phase : numpy.ndarray
        A grid over one interval, from 0 to ``T``: the cells' edges.
    availability : numpy.ndarray
        The long-run probability that the component is up in each cell
        (at the cell's middle), one fewer than ``phase``.
    failure_rate : numpy.ndarray
        The long-run failure intensity in each cell.
    before : float
        The probability that the component is up just before a block time
        (or an inspection).
    after : float
        The probability that it is up just after one.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import RepairableRBD
    >>> spec = {
    ...     "reliability": surv.Weibull.from_params([1000.0, 3.0]),
    ...     "repairability": surv.Exponential.from_params([0.5]),
    ...     "preventive": {"interval": 400.0, "policy": "block"},
    ... }
    >>> rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": spec})
    >>> cycle = rbd.replacement_cycle("c")
    >>> round(cycle.length, 1), round(cycle.up / cycle.length, 4)
    (400.4, 0.9997)

    The cycle is a little longer than the interval: a replacement due
    while the pump is down is skipped.
    """

    up: float
    length: float
    failures: float
    phase: np.ndarray
    availability: np.ndarray
    failure_rate: np.ndarray
    before: float
    after: float

    def __repr__(self) -> str:
        # A summary (#235): the profiles over the interval are in the
        # fields.
        return (
            f"ReplacementCycle(up={self.up:.6g}, length={self.length:.6g}, "
            f"failures={self.failures:.6g}, before={self.before:.6g}, "
            f"after={self.after:.6g}, cells={len(self.availability)})"
        )


@dataclass(frozen=True)
class SimulationSamples(_ResultMapping):
    """Each simulation's values from a run: returned by
    [`RepairableRBD.simulation_samples`][repyability.RepairableRBD.simulation_samples].

    The run's draws are common random numbers: each comes from a stream
    named by the component it is for (its node name, down through nested
    RBDs) and seeded from the run's entropy. So two diagrams run with the
    same entropy draw the same numbers for a component in the same place
    in both, and the differences between their samples come from how they
    differ rather than from chance.

    Attributes
    ----------
    availability : numpy.ndarray
        Each simulation's fraction of the window the system was up.
    cost : numpy.ndarray or None
        Each simulation's running cost over the window (as
        [`cost`][repyability.RepairableRBD.cost] counts it, without the
        acquisition cost); ``None`` for a diagram with no running costs.

    Examples
    --------
    >>> import numpy as np
    >>> from repyability import SimulationSamples
    >>> samples = SimulationSamples(np.array([1.0, 0.98]), None)
    >>> samples
    SimulationSamples(n_simulations=2, mean_availability=0.99, cost=None)
    """

    availability: np.ndarray
    cost: Optional[np.ndarray]

    def __repr__(self) -> str:
        # A summary (#235): each simulation's values are in the fields.
        cost = (
            "None"
            if self.cost is None
            else f"{float(np.mean(self.cost)):.6g} (mean)"
        )
        return (
            f"SimulationSamples(n_simulations={len(self.availability)}, "
            "mean_availability="
            f"{float(np.mean(self.availability)):.6g}, cost={cost})"
        )


@dataclass(frozen=True)
class CoreStructure(_ResultMapping):
    """The part of a diagram that does not reduce to modules (its core):
    returned by
    [`RBD.core_structure`][repyability.RBD.core_structure].

    A diagram is reduced to modules (series chains, parallel groups and
    k-out-of-n groups, each independent of the rest) by replacing each
    with a single vertex. What is left when nothing more reduces is the
    core: a graph from the input to the output whose vertices are modules
    and single nodes. Its minimal path sets are what the exact methods
    must search. A component drawn in more than one place (a repeated
    node) stays out of every module, as the modules' members must be
    independent of the rest, so it is left in the core.

    Attributes
    ----------
    graph : networkx.DiGraph
        The core. Its vertices are numbers; each has ``k`` (how many of
        its predecessors must work for it to be reached) and
        ``components``, the frozenset of the diagram's nodes it stands
        for (empty for the input and output). The input vertex is the
        one with no predecessors.
    output : int
        The output vertex.

    Examples
    --------
    >>> from repyability import RBD
    >>> bridge = RBD(
    ...     [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("a", "d"),
    ...      ("c", "d"), ("b", "e"), ("c", "e"), ("d", "t"), ("e", "t")]
    ... )
    >>> core = bridge.core_structure()
    >>> core.graph.in_degree(core.output)
    2
    """

    graph: Any
    output: int

    def to_dict(self) -> dict:
        """The core as plain data, ready for ``json.dumps``: its vertices,
        each with its ``k`` and the components it stands for, its edges,
        and the output vertex.

        Returns
        -------
        dict
            ``{"vertices": [...], "edges": [[u, v], ...], "output": v}``.
        """
        return {
            "vertices": [
                {
                    "vertex": int(v),
                    "k": int(data["k"]),
                    "components": [
                        _json_key(n)
                        for n in sorted(data["components"], key=str)
                    ],
                }
                for v, data in self.graph.nodes(data=True)
            ],
            "edges": [[int(u), int(v)] for u, v in self.graph.edges],
            "output": int(self.output),
        }

    def __repr__(self) -> str:
        return (
            f"CoreStructure(vertices={self.graph.number_of_nodes()}, "
            f"edges={self.graph.number_of_edges()}, output={self.output})"
        )


@dataclass(frozen=True)
class ConditionalProbabilities(_ResultMapping):
    """A fault tree's top event probability, alone and given each basic
    event: returned by
    [`FaultTree.conditional_probabilities`][repyability.FaultTree.conditional_probabilities].

    Every importance measure of a basic event is made of these three
    numbers and the event's own probability: Birnbaum's is
    ``given_occurred[e] - given_not_occurred[e]``, the risk achievement
    worth ``given_occurred[e] / top`` and the risk reduction worth
    ``top / given_not_occurred[e]``.

    A component at several levels is the exception. Its event
    ``(component, level)`` is that it is at the level or worse: the two
    numbers, and the two worths, are given that it is, and that it is not,
    at the levels this leaves it in proportion to their probabilities.
    Birnbaum's importance is of the level itself (Griffith, 1980), and not
    their difference: the top event's probability with the component exactly
    at the level, less that with it one level better, of the levels that the
    tree asks about (see
    [`birnbaum_importance`][repyability.FaultTree.birnbaum_importance]).

    Attributes
    ----------
    top : float or numpy.ndarray
        The top event's probability: a float for a number ``t``, an array
        for an array.
    given_occurred : dict
        ``{event: probability}``: the top event's probability given that
        the event has occurred.
    given_not_occurred : dict
        ``{event: probability}``: the top event's probability given that
        it has not.

    Examples
    --------
    >>> from repyability import FaultTree
    >>> tree = FaultTree(
    ...     {"top": ("or", ["valve", "flow"]),
    ...      "flow": ("and", ["pump 1", "pump 2"])},
    ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
    ... )
    >>> given = tree.conditional_probabilities()
    >>> round(given.top, 4), given.given_occurred["valve"]
    (0.0595, 1.0)
    """

    top: Any
    given_occurred: Dict[Hashable, Any]
    given_not_occurred: Dict[Hashable, Any]


@dataclass(frozen=True)
class ImportanceTable(_ResultMapping):
    """Every importance measure of a model, side by side: returned by
    ``importances`` on
    [`NonRepairableRBD`][repyability.NonRepairableRBD],
    [`RepairableRBD`][repyability.RepairableRBD],
    [`FaultTree`][repyability.FaultTree],
    [`Network`][repyability.Network],
    [`PhasedMission`][repyability.PhasedMission] and
    [`EventTree`][repyability.EventTree].

    Each entry of ``measures`` is exactly what the measure's own method
    returns (the Birnbaum importance is ``birnbaum_importance``'s result),
    so the table adds no second statement of any measure. A measure the
    model cannot work out is listed under ``refused`` with the reason its
    method (and ``analysis_routes()``) gives, not left out.

    Attributes
    ----------
    measures : dict
        ``{method name: {component: value}}`` for each measure that was
        worked out, in the order of the methods' names
        (``"birnbaum_importance"``, ``"improvement_potential"``, ...). The
        joint importance, which is per pair of components, is keyed by
        pairs. A value is a float, or an array when the call's time or
        horizon is an array.
    refused : dict
        ``{method name: reason}`` for each measure not worked out: the
        message its method raises, or ``"simulated: pass simulate=True"``
        for one only a simulation gives.

    Examples
    --------
    >>> from repyability import FaultTree
    >>> tree = FaultTree(
    ...     {"top": ("or", ["valve", "flow"]),
    ...      "flow": ("and", ["pump 1", "pump 2"])},
    ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
    ... )
    >>> table = tree.importances()
    >>> [round(table.measures["birnbaum_importance"][e], 3)
    ...  for e in ("pump 1", "valve")]
    [0.095, 0.99]
    >>> [row["component"] for row in table.rows()]
    ['pump 1', 'pump 2', 'valve']
    """

    measures: Dict[str, Dict[Any, Any]]
    refused: Dict[str, str]

    #: The measures that are per pair of components, left out of ``rows``.
    _PAIRS = ("joint_importance",)

    def rows(self) -> List[Dict[str, Any]]:
        """The table as a list of plain dicts, one per component, ready for
        a table or ``json.dumps``.

        Returns
        -------
        list[dict]
            Each row has ``"component"`` and one key per worked-out measure
            (arrays as lists). A measure with no value for a component has
            ``None``. The joint importance, which is per pair, is not in
            the rows.
        """
        names = [n for n in self.measures if n not in self._PAIRS]
        components: List[Any] = []
        for name in names:
            for component in self.measures[name]:
                if component not in components:
                    components.append(component)
        return [
            {
                "component": component,
                **{
                    name: (
                        plain(self.measures[name][component])
                        if component in self.measures[name]
                        else None
                    )
                    for name in names
                },
            }
            for component in components
        ]


@dataclass(frozen=True)
class PrimeImplicant(_ResultMapping):
    """A prime implicant of a fault tree's top event: a smallest
    combination of basic events occurring and not occurring that makes it
    occur, returned by
    [`FaultTree.prime_implicants`][repyability.FaultTree.prime_implicants].
    In a tree without NOT gates it is a minimal cut set, and
    ``not_occurred`` is empty.

    Attributes
    ----------
    occurred : frozenset
        The events that occur.
    not_occurred : frozenset
        The events that do not.

    Examples
    --------
    >>> from repyability import FaultTree
    >>> tree = FaultTree(
    ...     {"top": ("and", ["a", "not b"]), "not b": ("not", ["b"])},
    ...     {"a": 0.1, "b": 0.2},
    ... )
    >>> [implicant] = tree.prime_implicants()
    >>> sorted(implicant.occurred), sorted(implicant.not_occurred)
    (['a'], ['b'])
    """

    occurred: frozenset
    not_occurred: frozenset


class RankedCutSet(Tuple[frozenset, float]):
    """A minimal cut set of a fault tree with its probability and its share
    of the top event's, one of those
    [`FaultTree.ranked_cut_sets`][repyability.FaultTree.ranked_cut_sets]
    lists.

    It is the pair ``(events, probability)``, so ``for events, p in
    tree.ranked_cut_sets()`` takes it apart, and has the rest by name.

    Attributes
    ----------
    events : frozenset
        The cut set: the basic events that together bring the top event
        about, and would not with any one of them left out.
    probability : float
        The probability that all of them have occurred.
    share : float
        The cut set's Fussell-Vesely share: ``probability`` over the top
        event's exact probability, which is the probability that this cut
        set has occurred, given that the top event has. More than one can
        have occurred at once, so the shares of all of a tree's cut sets
        add up to 1 or more. ``nan`` where the top event cannot occur.
    order : int
        How many events the cut set has.

    Examples
    --------
    >>> from repyability import FaultTree
    >>> tree = FaultTree(
    ...     {"top": ("or", ["valve", "flow"]),
    ...      "flow": ("and", ["pump 1", "pump 2"])},
    ...     {"pump 1": 0.1, "pump 2": 0.1, "valve": 0.05},
    ... )
    >>> first = tree.ranked_cut_sets()[0]
    >>> sorted(first.events), first.probability, round(first.share, 4)
    (['valve'], 0.05, 0.8403)
    """

    _share: float

    def __new__(cls, events: frozenset, probability: float, share: float):
        self = super().__new__(cls, (events, probability))
        self._share = share
        return self

    def __getnewargs__(self) -> tuple:
        return (*self, self.share)

    @property
    def events(self) -> frozenset:
        """The cut set."""
        return self[0]

    @property
    def probability(self) -> float:
        """The probability that all its events have occurred."""
        return self[1]

    @property
    def share(self) -> float:
        """Its probability over the top event's."""
        return self._share

    @property
    def order(self) -> int:
        """How many events it has."""
        return len(self.events)

    def to_dict(self) -> dict:
        """The cut set as plain data, ready for ``json.dumps``.

        Returns
        -------
        dict
            Its ``events`` (in the order of their names), ``probability``,
            ``share`` and ``order``.
        """
        return {
            "events": plain(sorted(self.events, key=str)),
            "probability": self.probability,
            "share": self.share,
            "order": self.order,
        }

    def __repr__(self) -> str:
        events = ", ".join(sorted(map(repr, self.events)))
        return (
            f"RankedCutSet({{{events}}}, probability={self.probability:.6g}, "
            f"share={self.share:.6g})"
        )


@dataclass(frozen=True)
class ModelParameters(_ResultMapping):
    """A parametric model's parameters, to rebuild it with them moved:
    returned by [`model_parameters`][repyability.model_parameters].

    Attributes
    ----------
    cls : object
        The surpyval distribution the model is of (``surpyval.Weibull``,
        say), whose ``from_params`` rebuilds it.
    params : list of float
        The parameters' values: the distribution's, then the share that
        ever fails (``lfp_p``, a limited failure population) and the share
        dead on arrival (``f0``, zero inflation) where it has them, the
        order of surpyval's ``covariance()``.
    names : list of str
        The parameters' names, in the order of ``params``.
    extras : dict
        surpyval's ``model.extras`` (the offset ``gamma`` among them),
        which the rebuilt model keeps.
    bounds : list of tuple
        Each parameter's range as its distribution bounds it, ``(low,
        high)``, ``None`` where it does not.

    Examples
    --------
    >>> import surpyval as surv
    >>> from repyability import model_parameters
    >>> found = model_parameters(surv.Weibull.from_params([100.0, 2.0]))
    >>> found.names, found.params
    (['alpha', 'beta'], [100.0, 2.0])
    >>> round(float(found.build([200.0, 2.0]).sf(200.0)), 4)
    0.3679
    """

    cls: Any
    params: List[float]
    names: List[str]
    extras: Dict[str, Any]
    bounds: List[Tuple[Any, Any]]

    def build(self, values) -> Any:
        """The model with its parameters at ``values``.

        Parameters
        ----------
        values : sequence of float
            A value for each parameter, in the order of ``params``.

        Returns
        -------
        object
            The surpyval model, with ``extras`` as the original's and the
            shares (``lfp_p``, ``f0``) at their given values.
        """
        from repyability.rbd._model_utils import ParametricSpec

        return ParametricSpec(
            self.cls, self.params, self.names, self.extras, self.bounds
        ).build(values)

    def to_dict(self) -> dict:
        """The parameters as plain data, ready for ``json.dumps``: the
        distribution by its name.

        Returns
        -------
        dict
            The fields, ``cls`` as the distribution's name.
        """
        out = super().to_dict()
        out["cls"] = getattr(self.cls, "name", str(self.cls))
        return out


@dataclass
class SimulatedSwitchTime(_ResultMapping):
    """The best time to switch blocks of a system from one way of running
    them to another, by simulation: returned by
    [`RepairableRBD.best_switch_time`][repyability.RepairableRBD.best_switch_time].

    In plain terms: the switching blocks run the first way until
    ``switch_time`` and the second way after it, and the system earns the
    first value rate per unit of time up before it and the second after.
    Switching at 0 runs the second way from the start; switching at the
    horizon never switches. Every candidate time is simulated from the
    same seed, so the differences between them are much steadier than
    the NPVs themselves; ``difference_interval`` says how sure the
    best is better than either end.

    Attributes
    ----------
    switch_time : float
        The scanned switch time with the highest mean NPV, in ``[0,
        horizon]``.
    choice : str
        ``"switch at once"``, ``"never switch"`` or ``"switch"`` (in
        between).
    npv : float
        The mean NPV when switching at ``switch_time``.
    never_switch_npv : float
        The mean NPV of running the first way throughout.
    switch_at_once_npv : float
        The mean NPV of running the second way throughout.
    gain : float
        ``npv`` less the better of the two above (0 when an end is best).
    samples : numpy.ndarray
        Each run's NPV switching at ``switch_time``.
    never_switch_samples : numpy.ndarray
        Each run's NPV never switching (the same runs' random numbers).
    switch_at_once_samples : numpy.ndarray
        Each run's NPV switching at once.
    times : list of float
        Every switch time valued, in order: the scan from 0 to the
        horizon and the finer one around its best.
    npvs : list of float
        The mean NPV at each of ``times``, to audit the answer (the NPV
        need not have one peak).
    horizon : float
        The length of time valued.
    discount_rate : float
        The continuous discount rate per unit time.
    value_rates : list of float
        What the system earns per unit of time up before the switch, and
        after.
    n_simulations : int
        The runs at each switch time.
    seed : int
        The seed every switch time's runs share.
    engine : str
        The engine that ran them.
    rate_basis : str
        ``"nominal"`` or ``"real"``, as for ``ExpectedNPV``.
    inflation : float or None
        The continuous inflation per unit time real rates were made
        nominal with; None when not given.
    escalation : dict
        Each stream's growth per unit time, as given (see
        ``ExpectedNPV``); empty with none.
    salvage : float
        The present value of the salvage the components' plans credit at
        the end (their own ``"salvage"``, as a number), the same for
        every candidate and in every run's NPV; 0 with none.
    undiscounted_salvage : float
        That salvage, not discounted.
    retire_at : float or None
        When a plan's own ``"retire_at"`` ended the runs before the
        horizon (``horizon`` is then that time, and switching at it is
        never switching); None otherwise.
    """

    switch_time: float
    choice: str
    npv: float
    never_switch_npv: float
    switch_at_once_npv: float
    gain: float
    samples: np.ndarray
    never_switch_samples: np.ndarray
    switch_at_once_samples: np.ndarray
    times: List[float]
    npvs: List[float]
    horizon: float
    discount_rate: float
    value_rates: List[float]
    n_simulations: int
    seed: Any
    engine: str
    rate_basis: str = "nominal"
    inflation: Optional[float] = None
    escalation: Dict[Hashable, float] = field(default_factory=dict)
    salvage: float = 0.0
    undiscounted_salvage: float = 0.0
    retire_at: Optional[float] = None

    def difference_interval(
        self, against: str = "never switch", confidence: float = 0.95
    ) -> ConfidenceInterval:
        """A confidence interval for how much switching at
        ``switch_time`` beats ``against`` on average: the mean of the
        runs' differences ``+/- z * std / sqrt(n)``, the runs paired by
        their random numbers. The best time is picked from the same runs,
        so the interval leans a little in its favour; give more
        ``mc_samples`` to narrow it.

        Parameters
        ----------
        against : str, optional
            ``"never switch"`` (the default) or ``"switch at once"``.
        confidence : float, optional
            The confidence level, strictly between 0 and 1, by default
            0.95.

        Returns
        -------
        ConfidenceInterval
            The mean difference, its bounds, standard error and the number
            of runs.

        Raises
        ------
        ValueError
            If ``against`` or ``confidence`` is not as described.
        """
        from repyability.utils import checks

        checks.one_of("against", against, ("never switch", "switch at once"))
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        other = (
            self.never_switch_samples
            if against == "never switch"
            else self.switch_at_once_samples
        )
        difference = self.samples - other
        estimate = float(difference.mean())
        se = montecarlo.standard_error(difference, False)
        z = montecarlo.z_value(confidence)
        return ConfidenceInterval(
            estimate=estimate,
            lower=estimate - z * se,
            upper=estimate + z * se,
            confidence=confidence,
            standard_error=se,
            n_samples=int(difference.size),
            method="simulated",
        )

    def __repr__(self) -> str:
        # A summary (#235): the runs are in the samples.
        return (
            f"SimulatedSwitchTime(switch_time={self.switch_time:.6g}, "
            f"choice={self.choice!r}, npv={self.npv:.6g}, "
            f"never_switch_npv={self.never_switch_npv:.6g}, "
            f"switch_at_once_npv={self.switch_at_once_npv:.6g}, "
            f"n_simulations={self.n_simulations}, "
            f"horizon={self.horizon:g})"
        )


@dataclass
class DowntimeDesign(_ResultMapping):
    """One design of ``RepairableRBD.least_spend_for_downtime``'s search:
    its levers, its spend, and its downtime over the horizon.

    Attributes
    ----------
    copies : dict
        The copies of each redundancy node, by node.
    intervals : dict
        Each interval node's task interval (None: as given), by node.
    inspections : dict
        Each inspection node's test interval (None: as given), by node.
    upgrades : dict
        Each upgrade node's offer taken (its place in the list, from 1;
        None: the life as given), by node.
    crews : int or None
        The repair crews (None: as many as are needed).
    call_out : dict or None
        The call-out contract in force (None: none).
    spend : float
        What the levers cost beyond the diagram as given: their prices
        (the copies', the upgrades' for each unit, the crews' more, the
        spares' more), and
        the change in the expected cost of preventive tasks, inspections
        and crews (their salaries, call-out fees and time engaged) over
        the horizon.
    estimate : float
        The target downtime's risk measure: its quantile at the level, or
        its tail mean.
    bound : float
        The estimate's upper confidence bound.
    meets : bool
        Whether the bound is at or under the limit.
    planned : dict
        The planned downtime, whichever is targeted: ``mean_hours`` and
        ``bad_hours`` (the quantile at the level), and ``mean_cost`` and
        ``bad_cost`` at the downtime's rate (None without one).
    unplanned : dict
        The unplanned downtime, in the same terms.
    spares : dict
        Each spares node's stock on its shelf, by node (empty without a
        ``spares`` lever).
    units : dict
        Each units node's units more in its group, by node (empty
        without a ``units`` lever).
    """

    copies: Dict[Hashable, int]
    intervals: Dict[Hashable, Optional[float]]
    inspections: Dict[Hashable, Optional[float]]
    upgrades: Dict[Hashable, Optional[int]]
    crews: Optional[int]
    call_out: Optional[Dict[str, float]]
    spend: float
    estimate: float
    bound: float
    meets: bool
    planned: Dict[str, Optional[float]]
    unplanned: Dict[str, Optional[float]]
    spares: Dict[Hashable, int] = field(default_factory=dict)
    units: Dict[Hashable, int] = field(default_factory=dict)


@dataclass
class DowntimeRiskResult(_ResultMapping):
    """The least spend that keeps a bad run's downtime under a limit:
    returned by ``RepairableRBD.least_spend_for_downtime``.

    Attributes
    ----------
    horizon : float
        The horizon.
    limit : float
        The limit on the target downtime.
    level : float
        The level of its risk measure (0.95: "95% sure").
    objective : str
        ``"var"`` (the downtime's quantile at ``level``) or ``"cvar"``
        (the mean of the worst share beyond it).
    measure : str
        ``"hours"`` or ``"cost"``.
    downtime : str
        ``"all"`` (planned and unplanned) or ``"unplanned"``.
    confidence : float
        The level of the upper bound a design must keep under the limit.
    bound_method : str
        How the bound is found.
    budget : float or None
        The most the levers may cost, if given.
    met : bool
        Whether a design meets the limit.
    design : DowntimeDesign
        The cheapest design found that meets it (the cheapest there is,
        where ``cheapest`` says so), or else the design with the lowest
        bad-run downtime found.
    frontier : list of DowntimeDesign
        The search's designs in order: spend rising, the bad-run downtime
        falling.
    floor : str or None
        When no design meets the limit, what stopped the levers:
        ``"budget"``, ``"caps"``, ``"planned"`` (planned task downtime
        no lever lowers), ``"lowest"`` (no lever given lowers it) or
        ``"steps"``.
    stopped : str or None
        The same, in words, with the lowest downtime reached.
    n_simulations : int
        Each design's runs.
    seed : int
        Their seed (every design takes it).
    engine : str
        The engine asked for (``"auto"`` lets each design's run choose).
    uncertainty : str or None
        With parameter uncertainty, what was drawn and how the runs were
        shared among the draws; None when the models are taken as known.
    cheapest : bool
        Whether every design that may be cheaper than ``design`` was tried
        (or with none that meets the limit, every design there is). False:
        there were too many, and a cheaper design that meets the limit may
        have been missed.
    """

    horizon: float
    limit: float
    level: float
    objective: str
    measure: str
    downtime: str
    confidence: float
    bound_method: str
    budget: Optional[float]
    met: bool
    design: DowntimeDesign
    frontier: List[DowntimeDesign]
    floor: Optional[str]
    stopped: Optional[str]
    n_simulations: int
    seed: int
    engine: str
    uncertainty: Optional[str] = None
    cheapest: bool = False

    def __repr__(self) -> str:
        what = "met" if self.met else f"not met ({self.floor})"
        return (
            f"DowntimeRiskResult(limit {self.limit:g} {self.measure} at "
            f"{self.level:g}: {what}; spend {self.design.spend:.6g}, "
            f"estimate {self.design.estimate:.6g}, bound "
            f"{self.design.bound:.6g}; {len(self.frontier)} designs)"
        )


@dataclass(frozen=True)
class CampaignState(_ResultMapping):
    """A campaign's state at a leg's start or end: what one leg hands to
    the next.

    Returned by [`Campaign.hand_off`][repyability.Campaign.hand_off], and
    a campaign's own ``state`` at its start. The members and the stock
    are in the shape a [`Campaign`][repyability.Campaign] takes them, so
    the legs still to come are a campaign from this state:
    ``Campaign(legs, state.members, stock=state.stock, parts=...)``.

    Attributes
    ----------
    members : dict
        ``{member: {component: NodeState}}``: the age of the unit fitted
        (a failed one's when it failed) and whether it is alive.
    stock : dict
        ``{part: count}``: the stock left.
    operated : float
        The operating time since the campaign's start.
    elapsed : float
        The time since the campaign's start, as the legs' cadences and
        periods give it.
    """

    members: Dict[Hashable, Dict[Hashable, Any]]
    stock: Dict[Hashable, int]
    operated: float
    elapsed: float


def _by_leg(legs: tuple, values) -> str:
    """``values``, one for each leg, as text: ``'out' 0.98, 'home' 0.72``."""
    return ", ".join(
        f"{leg!r} {float(value):.6g}" for leg, value in zip(legs, values)
    )


@dataclass(frozen=True)
class CampaignCompletion(_ResultMapping):
    """The chance each leg of a campaign, and the campaign, is completed.

    Returned by [`Campaign.completion`][repyability.Campaign.completion].
    A leg is completed by a member when every mission of the leg
    succeeds; every mission is flown whatever has failed, so a member
    can complete a leg after failing an earlier one.

    Attributes
    ----------
    legs : tuple
        The legs' names, in order: each array below has a value for
        each.
    leg : dict
        ``{member: array}``: the chance the member completes each leg,
        whatever happened in the legs before.
    through : dict
        ``{member: array}``: the chance the member completes every leg
        up to and including each; the last is the campaign's.
    every_leg : numpy.ndarray
        The chance every member completes each leg.
    every_through : numpy.ndarray
        The chance every member completes every leg up to and including
        each; the last is the campaign's, for the fleet.
    method : str
        ``"exact"`` or ``"simulated"``.
    intervals : dict or None
        Simulated, each value's confidence interval, an array of lower
        ends and one of upper ends by leg, laid out as the values are:
        ``"leg"`` and ``"through"`` as ``{member: (lower, upper)}``,
        ``"every_leg"`` and ``"every_through"`` as ``(lower, upper)``.
        A chance's is Wilson's, a mean's the normal interval. None for
        exact values.
    mc_samples : int or None
        The campaigns simulated; None for exact values.
    confidence : float or None
        The intervals' confidence level; None for exact values.
    ready : dict
        ``{member: array}``: the chance that every repair window of each
        leg (``Leg(repair_time=...)``), the one after its last mission
        included, closes with nothing left to repair: each of the leg's
        missions after the first then starts whole, and the leg hands
        on every unit working. 1 for a leg that does not repair. Simulated, its
        interval is ``intervals["ready"]``.
    uncertainty : dict or None
        From
        [`completion_uncertainty`][repyability.Campaign.completion_uncertainty],
        how sure each value is over the lives' uncertainty: an
        [`UncertaintyResult`][repyability.UncertaintyResult] (a value by leg)
        in place of each array, laid out as the values are (``"leg"``,
        ``"through"``, ``"every_leg"`` and ``"every_through"``). None
        otherwise.
    """

    legs: tuple
    leg: Dict[Hashable, np.ndarray]
    through: Dict[Hashable, np.ndarray]
    every_leg: np.ndarray
    every_through: np.ndarray
    method: str
    intervals: Optional[Dict[str, Any]] = None
    mc_samples: Optional[int] = None
    confidence: Optional[float] = None
    ready: Optional[Dict[Hashable, np.ndarray]] = None
    uncertainty: Optional[Dict[str, Any]] = None

    @property
    def campaign(self) -> Dict[Hashable, float]:
        """``{member: chance}``: the chance each member completes the
        campaign, every mission of every leg."""
        return {m: float(v[-1]) for m, v in self.through.items()}

    def __repr__(self) -> str:
        return (
            f"CampaignCompletion({self.method}; every member through "
            f"{_by_leg(self.legs, self.every_through)})"
        )


@dataclass(frozen=True)
class CampaignMissions(_ResultMapping):
    """The expected missions of each leg of a campaign that succeed.

    Returned by
    [`Campaign.missions_completed`][repyability.Campaign.missions_completed].
    Every mission is flown whatever has failed, so a member can fail a
    mission and succeed in the next.

    Attributes
    ----------
    legs : tuple
        The legs' names, in order: each array below has a value for
        each.
    missions : tuple
        How many missions each leg flies (1 for a period).
    completed : dict
        ``{member: array}``: the expected missions of each leg the
        member completes (each mission succeeding).
    every : numpy.ndarray
        The expected missions of each leg completed over every member.
    method : str
        ``"exact"`` or ``"simulated"``.
    intervals : dict or None
        Simulated, each value's normal confidence interval, an array of
        lower ends and one of upper ends by leg: ``"completed"`` as
        ``{member: (lower, upper)}``, ``"every"`` as ``(lower, upper)``.
        None for exact values.
    mc_samples : int or None
        The campaigns simulated; None for exact values.
    confidence : float or None
        The intervals' confidence level; None for exact values.
    uncertainty : dict or None
        From
        [`missions_completed_uncertainty`][repyability.Campaign.missions_completed_uncertainty],
        how sure each value is over the lives' uncertainty: an
        [`UncertaintyResult`][repyability.UncertaintyResult] (a value by leg)
        in place of each array, laid out as the values are (``"completed"``
        and ``"every"``). None otherwise.
    """

    legs: tuple
    missions: tuple
    completed: Dict[Hashable, np.ndarray]
    every: np.ndarray
    method: str
    intervals: Optional[Dict[str, Any]] = None
    mc_samples: Optional[int] = None
    confidence: Optional[float] = None
    uncertainty: Optional[Dict[str, Any]] = None

    def __repr__(self) -> str:
        return (
            f"CampaignMissions({self.method}; completed over every member "
            f"{_by_leg(self.legs, self.every)})"
        )


@dataclass(frozen=True)
class CampaignFailures(_ResultMapping):
    """The expected failures and part demands in each leg of a campaign.

    Returned by [`Campaign.failures`][repyability.Campaign.failures].

    Attributes
    ----------
    legs : tuple
        The legs' names, in order: each array below has a value for
        each.
    failures : dict
        ``{member: {component: array}}``: the expected number of units
        that fail at the member's component in each leg (a unit swapped
        in can fail too), those dead on arrival included.
    demands : dict
        ``{part: array}``: the expected failures of each part in each
        leg, over every member: the parts asked for, in stock or not.
    issued : dict
        ``{part: array}``: the expected units of each part taken from
        the stock in each leg (those swapped before a leg's first
        mission count in that leg).
    method : str
        ``"exact"`` or ``"simulated"``.
    intervals : dict or None
        Simulated, each value's confidence interval, an array of lower
        ends and one of upper ends by leg, laid out as the values are:
        ``"failures"`` as ``{member: {component: (lower, upper)}}``,
        ``"demands"`` and ``"issued"`` as ``{part: (lower, upper)}``.
        A chance's is Wilson's, a mean's the normal interval. None for
        exact values.
    mc_samples : int or None
        The campaigns simulated; None for exact values.
    confidence : float or None
        The intervals' confidence level; None for exact values.
    uncertainty : dict or None
        From
        [`failures_uncertainty`][repyability.Campaign.failures_uncertainty],
        how sure each value is over the lives' uncertainty: an
        [`UncertaintyResult`][repyability.UncertaintyResult] (a value by leg)
        in place of each array, laid out as the values are (``"failures"``,
        ``"demands"`` and ``"issued"``). None otherwise.
    """

    legs: tuple
    failures: Dict[Hashable, Dict[Hashable, np.ndarray]]
    demands: Dict[Hashable, np.ndarray]
    issued: Dict[Hashable, np.ndarray]
    method: str
    intervals: Optional[Dict[str, Any]] = None
    mc_samples: Optional[int] = None
    confidence: Optional[float] = None
    uncertainty: Optional[Dict[str, Any]] = None

    def __repr__(self) -> str:
        total = np.sum(list(self.demands.values()), axis=0)
        return (
            f"CampaignFailures({self.method}; expected failures "
            f"{_by_leg(self.legs, total)})"
        )


@dataclass(frozen=True)
class CampaignStates(_ResultMapping):
    """The state at the end of each leg of a campaign, as chances and
    expected values.

    Returned by [`Campaign.states`][repyability.Campaign.states]. A
    leg's end is after its last swap, if it draws on the stock.

    Attributes
    ----------
    legs : tuple
        The legs' names, in order: each array below has a value (or a
        row) for each.
    operated : numpy.ndarray
        The operating time from the campaign's start to each leg's end.
    elapsed : numpy.ndarray
        The time from the campaign's start to each leg's end, as the
        legs' cadences and periods give it.
    failed : dict
        ``{member: {component: array}}``: the chance the component is
        failed at each leg's end.
    age : dict
        ``{member: {component: array}}``: the mean age of the unit
        fitted at each leg's end, given that it is working (NaN where
        it never is).
    stock : dict
        ``{part: array}``: the expected count of each part left at each
        leg's end.
    stock_distribution : dict
        ``{part: array}``, by leg then count: the chance that many of
        the part are left at the leg's end, from 0 to the stock at the
        start.
    method : str
        ``"exact"`` or ``"simulated"``.
    intervals : dict or None
        Simulated, each value's confidence interval, an array of lower
        ends and one of upper ends by leg, laid out as the values are:
        ``"failed"`` and ``"age"`` as ``{member: {component: (lower,
        upper)}}``, ``"stock"`` as ``{part: (lower, upper)}``.
        A chance's is Wilson's, a mean's the normal interval. None for
        exact values.
    mc_samples : int or None
        The campaigns simulated; None for exact values.
    confidence : float or None
        The intervals' confidence level; None for exact values.
    """

    legs: tuple
    operated: np.ndarray
    elapsed: np.ndarray
    failed: Dict[Hashable, Dict[Hashable, np.ndarray]]
    age: Dict[Hashable, Dict[Hashable, np.ndarray]]
    stock: Dict[Hashable, np.ndarray]
    stock_distribution: Dict[Hashable, np.ndarray]
    method: str
    intervals: Optional[Dict[str, Any]] = None
    mc_samples: Optional[int] = None
    confidence: Optional[float] = None

    def __repr__(self) -> str:
        down = np.sum(
            [v for units in self.failed.values() for v in units.values()],
            axis=0,
        )
        return (
            f"CampaignStates({self.method}; expected components failed at "
            f"the end of {_by_leg(self.legs, down)})"
        )


@dataclass(frozen=True)
class ProgrammeSpares(_ResultMapping):
    """The units of each part a mission programme uses, by period, and how
    much that can vary.

    Returned by
    [`MissionProgramme.spares_demand`][repyability.MissionProgramme.spares_demand],
    worked out for every mission flown, and as the ``spares`` of
    [`MissionProgramme.simulate`][repyability.MissionProgramme.simulate],
    as the programme played out. Each value below is by part, and a number
    where one horizon was asked for, an array by period where several
    were.

    Attributes
    ----------
    starts : numpy.ndarray
        When each period starts.
    ends : numpy.ndarray
        When each ends. A mission's parts count in the period it is due in,
        and one due at a period's end is in the next.
    used : dict
        The expected number of units used, over the fleet.
    failures : dict
        Of those, the ones that replaced a failed unit.
    planned : dict
        Of those, the ones that a task replaced.
    levels : tuple of float
        The percentiles given, from 0 to 100.
    percentiles : dict
        The number used at each of ``levels`` (the least not exceeded with
        at least that chance), by period then level.
    demand : dict
        The distribution of the number used, a
        [`SparesDemand`][repyability.SparesDemand] (a list of them by
        period): ``demand[part].stock(0.95)`` is how many cover the
        period's use 95 times in 100, none coming back.
    method : str
        ``"exact"`` or ``"simulated"``.
    standard_errors : dict or None
        Simulated, the standard errors of ``"used"``, ``"failures"`` and
        ``"planned"``, laid out as they are. None for exact values.
    total : ProgrammeSpares or None
        The periods together, as one horizon; None where one was asked
        for. The percentiles of periods do not add up to its.
    """

    starts: np.ndarray
    ends: np.ndarray
    used: Dict[Hashable, Any]
    failures: Dict[Hashable, Any]
    planned: Dict[Hashable, Any]
    levels: Tuple[float, ...]
    percentiles: Dict[Hashable, np.ndarray]
    demand: Dict[Hashable, Any]
    method: str
    standard_errors: Optional[Dict[str, Any]] = None
    total: Optional["ProgrammeSpares"] = None

    def __repr__(self) -> str:
        whole = self if self.total is None else self.total
        used = ", ".join(
            f"{part!r} {float(value):.6g}"
            for part, value in whole.used.items()
        )
        return (
            f"ProgrammeSpares({self.method}; {len(self.ends)} period(s) to "
            f"{self.ends[-1]:g}; expected use {used})"
        )


@dataclass(frozen=True)
class ProgrammeResult(_ResultMapping):
    """A mission programme as it plays out: the missions flown, completed
    and lost, the fleet's fitness to fly, and the parts used, by period.

    Returned by
    [`MissionProgramme.simulate`][repyability.MissionProgramme.simulate].
    Each value is the mean over the simulated programmes, with its
    standard error in ``standard_errors``: a number where one horizon was
    asked for, an array by period where several were. A mission counts in
    the period it is due in.

    Attributes
    ----------
    starts : numpy.ndarray
        When each period starts.
    ends : numpy.ndarray
        When each ends.
    demanded : int or numpy.ndarray
        The missions that fall due.
    flown : float or numpy.ndarray
        Those that a member was ready to fly.
    completed : float or numpy.ndarray
        Those flown that succeeded.
    aborted : float or numpy.ndarray
        Those flown that failed.
    not_flown : float or numpy.ndarray
        Those lost, no member being ready.
    flown_share : float or numpy.ndarray
        ``flown`` over ``demanded``: the share of the demand met (NaN in a
        period with none due).
    completed_share : float or numpy.ndarray
        ``completed`` over ``demanded``.
    fit_share : float or numpy.ndarray
        The share of the fleet's time that a member is fit to fly: flying,
        or ready to, not being turned round, repaired, serviced or kept
        waiting for a spare or a crew.
    waiting_share : float or numpy.ndarray
        The share of the fleet's time that a member is on the ground with
        a spare still to come.
    spares : ProgrammeSpares
        The parts used.
    fill_rates : dict
        For each part with a lead time, the share of the units asked for
        that were on the shelf (NaN where none was asked for).
    backorders : dict
        For each part with a lead time, how many units of it the fleet is
        waiting for, on average over the time.
    levels : tuple of float
        The percentiles given, from 0 to 100.
    flown_percentiles : numpy.ndarray
        The number of missions flown at each of ``levels`` (the least not
        exceeded with at least that chance), by period then level.
    completed_percentiles : numpy.ndarray
        The number completed at each of ``levels``.
    standard_errors : dict
        The standard error of each of the means above, by name (those of
        ``"fill_rates"`` and ``"backorders"`` by part).
    mc_samples : int
        The programmes simulated.
    total : ProgrammeResult or None
        The periods together, as one horizon; None where one was asked
        for.
    """

    starts: np.ndarray
    ends: np.ndarray
    demanded: Any
    flown: Any
    completed: Any
    aborted: Any
    not_flown: Any
    flown_share: Any
    completed_share: Any
    fit_share: Any
    waiting_share: Any
    spares: ProgrammeSpares
    fill_rates: Dict[Hashable, Any]
    backorders: Dict[Hashable, Any]
    levels: Tuple[float, ...]
    flown_percentiles: np.ndarray
    completed_percentiles: np.ndarray
    standard_errors: Dict[str, Any]
    mc_samples: int
    total: Optional["ProgrammeResult"] = None

    def __repr__(self) -> str:
        whole = self if self.total is None else self.total
        return (
            f"ProgrammeResult({len(self.ends)} period(s) to "
            f"{self.ends[-1]:g}; of {whole.demanded} missions, "
            f"{whole.flown:.6g} flown ({whole.flown_share:.4g} +/- "
            f"{whole.standard_errors['flown_share']:.2g}) and "
            f"{whole.completed:.6g} completed; fit to fly "
            f"{whole.fit_share:.4g} of the time; {self.mc_samples} "
            "programmes)"
        )


@dataclass(frozen=True)
class ProgrammeStock(_ResultMapping):
    """The cheapest spares for a mission programme to meet a target.

    Returned by
    [`MissionProgramme.spares_stock`][repyability.MissionProgramme.spares_stock],
    every stock tried being played out on the same simulated programmes.

    Attributes
    ----------
    stock : dict
        How many of each part with a lead time to hold.
    spend : float
        Their price: the number of spares, where no prices were given.
    cheapest : bool
        Whether every stock that costs less was tried, or ruled out by one
        that holds as many of each part and misses the target. False if the
        ``tries`` ran out first: a cheaper one may meet it.
    target : dict
        What was asked for: ``{"flown": 0.95}``, say.
    share : float
        The share of it the stock gives.
    standard_error : float
        Its standard error. Within a few of these of the target, another
        seed can find one spare more or fewer.
    result : ProgrammeResult
        The programme with the stock.
    at_hand : ProgrammeResult
        The programme with every part always at hand, to compare with.
    tried : list of dict
        The stocks played with every part's number set, in turn, each with
        its ``"stock"``, ``"spend"`` and ``"share"``.
    """

    stock: Dict[Hashable, int]
    spend: float
    cheapest: bool
    target: Dict[str, float]
    share: float
    standard_error: float
    result: ProgrammeResult
    at_hand: ProgrammeResult
    tried: List[Dict[str, Any]]

    def __repr__(self) -> str:
        ((of, target),) = self.target.items()
        held = ", ".join(f"{part!r} {n}" for part, n in self.stock.items())
        which = "the cheapest" if self.cheapest else "not proven the cheapest"
        return (
            f"ProgrammeStock({held}; {of} {self.share:.4g} +/- "
            f"{self.standard_error:.2g} for a target of {target:g}; "
            f"{which}; {len(self.tried)} stocks tried)"
        )
