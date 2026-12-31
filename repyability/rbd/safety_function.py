"""A safety function: voted channels with proof tests, diagnostics,
repair and common cause, and the results a functional-safety study asks
of it (IEC 61508, IEC 61511): the average probability of failure on demand
(PFDavg), the average frequency of a dangerous failure (PFH), the
spurious-trip rate and the safety integrity level (SIL) each falls in.

``SafetyFunction`` is a builder. It draws two ``RepairableRBD``s and adds
no mathematics below them:

- the **dangerous** diagram, in which each channel is its undetected
  dangerous failures (hidden, found at the proof test) in series with its
  detected ones (revealed, repaired), and the channels are voted;
- the **safe** diagram, of the channels' safe failures under the dual
  vote: M-out-of-N channels acting trips the process, so the function
  stays clear of a spurious trip while N - M + 1 of them have not failed
  safe.

IEC 61508-6's 1oo2D vote, which follows the channel without a detected
fault, is drawn in both by its own rules (``_build``'s ``degrading``).

The PFDavg is the dangerous diagram's ``mean_unavailability()``, the PFH
its ``system_failure_frequency()``, and the spurious-trip rate the safe
diagram's ``system_failure_frequency()``.
"""

import dataclasses
import json
import math
from dataclasses import dataclass
from functools import partial
from typing import (
    Any,
    Dict,
    Hashable,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from repyability._version import __version__
from repyability.rbd import _long_run, routes
from repyability.rbd import uncertainty as _uncertainty
from repyability.rbd._common import _constant_rate
from repyability.rbd._model_utils import MODEL_ERRORS
from repyability.rbd.ccf import BetaFactor, CCFGroup
from repyability.rbd.helper_classes import PerfectReliability
from repyability.rbd.results import (
    ArchitecturalConstraints,
    Lever,
    PFDBreakdown,
    SafetyFunctionResult,
    SILBand,
    SimplifiedSafetyFormulas,
    UncertaintyResult,
)
from repyability.rbd.routes import AnalysisRoute, AnalysisRoutes
from repyability.utils.checks import (
    fraction,
    is_number,
    no_distribution,
    number_or_nan,
    one_of,
    whole_number,
)
from repyability.utils.deprecation import refuse_removed_names
from repyability.utils.json_io import read_json, write_json
from repyability.utils.own_models import owns_models

#: The demand modes of IEC 61508-4, and the measure each one's SIL is
#: read from.
MODES = ("low_demand", "high_demand", "continuous")
_MEASURE = {
    "low_demand": "pfd_avg",
    "high_demand": "pfh",
    "continuous": "pfh",
}

#: The lower edge of each SIL's band (IEC 61508-1 Tables 2 and 3: "at
#: least 1e-5 and less than 1e-4" is SIL 4): the PFDavg's, and the PFH's
#: per hour. A band's upper edge is the next one's lower edge.
_SIL_EDGES = {
    "pfd_avg": {4: 1e-5, 3: 1e-4, 2: 1e-3, 1: 1e-2, 0: 1e-1},
    "pfh": {4: 1e-9, 3: 1e-8, 2: 1e-7, 1: 1e-6, 0: 1e-5},
}

#: The ways the highest SIL of an architecture is read, and the types of
#: element Route 1H tells apart.
_ROUTES = ("1H", "2H", "61511")
_ELEMENT_TYPES = ("A", "B")

#: The highest SIL an element may claim by Route 1H, by hardware fault
#: tolerance (0, 1, 2), in rows of the least safe failure fraction each is
#: for: IEC 61508-2 Table 2 (type A) and Table 3 (type B, whose first
#: entry is "not allowed").
_ROUTE_1H = {
    "A": {
        0.99: (3, 4, 4),
        0.9: (3, 4, 4),
        0.6: (2, 3, 4),
        0.0: (1, 2, 3),
    },
    "B": {
        0.99: (3, 4, 4),
        0.9: (2, 3, 4),
        0.6: (1, 2, 3),
        0.0: (0, 1, 2),
    },
}

#: The highest SIL a hardware fault tolerance of 0, 1 and 2 is enough for
#: by Route 2H (IEC 61508-2 7.4.4.3) and by IEC 61511-1 Table 6, which
#: give the same least tolerances: 0 for SIL 1, and for SIL 2 in low
#: demand; 1 for SIL 2 otherwise, and for SIL 3; 2 for SIL 4.
_TOLERANCE_ALONE = {
    "low_demand": (2, 3, 4),
    "high_demand": (1, 3, 4),
    "continuous": (1, 3, 4),
}

#: The votes IEC 61508-6 Annex B gives simplified formulas for (B.3.2.2
#: and B.3.3.2), as (M, N); its 1oo2D has formulas of its own.
_ANNEX_B_VOTES = ((1, 1), (1, 2), (2, 2), (2, 3), (1, 3))


def sil_band(value, mode: str, hours_per_unit: float = 1.0) -> SILBand:
    """The safety integrity level a PFDavg or a PFH falls in, by IEC
    61508-1 Tables 2 and 3.

    Each band takes its lower edge and not its upper one: a PFDavg of
    exactly ``1e-3`` is SIL 2, and anything below it down to ``1e-4`` is
    SIL 3. The tables stop at SIL 4, so a value below its band is still
    SIL 4, and a value at or above SIL 1's upper edge has no SIL (0).

    Parameters
    ----------
    value : float
        The PFDavg (``mode="low_demand"``), a probability, or the PFH
        (``"high_demand"`` or ``"continuous"``), per unit of time.
    mode : {"low_demand", "high_demand", "continuous"}
        The function's demand mode, which says which table applies. It is
        never guessed.
    hours_per_unit : float, optional
        For a PFH: how many hours one unit of its time is (8760 for a
        rate per year). The table's bands are per hour. By default 1, a
        PFH per hour.

    Returns
    -------
    SILBand
        The level, its band's edges, the value's margin to each, and for
        a PFDavg the risk reduction factor.

    Raises
    ------
    ValueError
        If ``mode`` is not one of the three, or ``value`` is not a
        number of at least 0, or ``hours_per_unit`` is not positive.

    Examples
    --------
    >>> from repyability import sil_band
    >>> band = sil_band(4.4e-3, "low_demand")
    >>> band.sil, band.lower, band.upper
    (2, 0.001, 0.01)
    >>> round(band.risk_reduction_factor)
    227
    >>> sil_band(1e-3, "low_demand").sil  # a band takes its lower edge
    2
    >>> sil_band(5e-4, "high_demand", hours_per_unit=8760).sil  # per year
    3
    """
    one_of("mode", mode, MODES)
    amount = number_or_nan(value)
    if not amount >= 0.0:
        raise ValueError(
            f"value must be a number of at least 0, got {value!r}."
        )
    hours = number_or_nan(hours_per_unit)
    if not (hours > 0.0 and math.isfinite(hours)):
        raise ValueError(
            "hours_per_unit must be a positive, finite number, got "
            f"{hours_per_unit!r}."
        )
    measure = _MEASURE[mode]
    edges = _SIL_EDGES[measure]
    judged = amount / hours if measure == "pfh" else amount
    sil = next(
        (level for level in (4, 3, 2, 1) if judged < edges[level - 1]), 0
    )
    lower = edges[sil]
    upper = edges[sil - 1] if sil else math.inf
    return SILBand(
        sil=sil,
        mode=mode,
        measure=measure,
        value=judged,
        lower=lower,
        upper=upper,
        margin_to_lower=judged / lower,
        margin_to_upper=math.inf if judged == 0.0 else upper / judged,
        risk_reduction_factor=(
            None
            if measure == "pfh"
            else (math.inf if judged == 0.0 else 1.0 / judged)
        ),
    )


def architectural_sil(
    hardware_fault_tolerance: int,
    route: str,
    mode: Optional[str] = None,
    element_type: Optional[str] = None,
    safe_failure_fraction: Optional[float] = None,
) -> int:
    """The highest safety integrity level a vote's architecture allows it
    to claim, whatever its PFDavg or PFH: the architectural constraints of
    IEC 61508-2 and of IEC 61511-1.

    A hardware fault tolerance of N means that N + 1 dangerous failures
    could take the vote down: N - M for an M-out-of-N vote, diagnostics
    not counted. Each route reads the level from it by a table:

    - ``"1H"``, IEC 61508-2's Route 1H (clause 7.4.4.2, Tables 2 and 3):
      with the element's type and its safe failure fraction;
    - ``"2H"``, its Route 2H (clause 7.4.4.3): with the demand mode;
    - ``"61511"``, IEC 61511-1:2016's Table 6 (clause 11.4, as its
      corrigendum 1 of 2016 prints it), whose levels are Route 2H's.

    The tables stop at a hardware fault tolerance of 2, and a larger one
    is read as 2. See [the SIL the architecture
    allows](../guide/safety-functions.md#the-sil-the-architecture-allows)
    for the tables, and for what else the standards ask that no table
    says.

    Parameters
    ----------
    hardware_fault_tolerance : int
        The dangerous failures the vote is sure to survive, at least 0.
    route : {"1H", "2H", "61511"}
        The table to read.
    mode : {"low_demand", "high_demand", "continuous"}, optional
        The function's demand mode, for ``"2H"`` and ``"61511"``.
    element_type : {"A", "B"}, optional
        For ``"1H"``: ``"A"`` for a simple element (its failure modes
        defined, its behaviour under fault known, its failure data
        dependable), ``"B"`` for any other.
    safe_failure_fraction : float, optional
        For ``"1H"``: the element's safe failure fraction, in ``[0, 1]``.
        It is read to 12 decimals, so that the rounding of a sum of rates
        does not put 90% in the row below it.

    Returns
    -------
    int
        The level, 1 to 4, or 0 where the table allows none.

    Raises
    ------
    ValueError
        If ``route`` is none of the three, ``hardware_fault_tolerance`` is
        not a whole number of at least 0, or an argument the route reads
        is missing or not one it can be.

    Examples
    --------
    A 1oo2 or 2oo3 vote (one fault tolerated) of type B transmitters, 80%
    of whose failures are safe or detected:

    >>> from repyability import architectural_sil
    >>> architectural_sil(
    ...     1, "1H", element_type="B", safe_failure_fraction=0.8
    ... )
    2
    >>> architectural_sil(1, "61511", mode="low_demand")
    3
    """
    one_of("route", route, _ROUTES)
    tolerance = min(
        whole_number(hardware_fault_tolerance, "hardware_fault_tolerance", 0),
        2,
    )
    if route != "1H":
        one_of("mode", mode, MODES)
        return _TOLERANCE_ALONE[str(mode)][tolerance]
    one_of("element_type", element_type, _ELEMENT_TYPES)
    share = round(fraction(safe_failure_fraction, "safe_failure_fraction"), 12)
    rows = _ROUTE_1H[str(element_type)]
    return rows[max(least for least in rows if share >= least)][tolerance]


def _rate(value, name: str) -> float:
    rate = number_or_nan(value)
    if not (rate >= 0.0 and math.isfinite(rate)):
        raise ValueError(
            f"{name} must be a failure rate, a finite number of at least "
            f"0, got {value!r}."
        )
    return rate


def _repair_model(value, name: str):
    """A repair as a ``RepairableRBD`` spec's ``"repairability"``, and
    its mean: a mean time (an exponential time of that mean; 0 is
    instant), ``"instant"``, or a surpyval model as it is."""
    import surpyval as surv

    if isinstance(value, str):
        if value == "instant":
            return "instant", 0.0
        raise ValueError(
            f"{name} must be a mean time, 'instant' or a surpyval model, "
            f"got {value!r}."
        )
    if is_number(value):
        mean = float(value)
        if not (mean >= 0.0 and math.isfinite(mean)):
            raise ValueError(
                f"{name} must be a mean time of at least 0, 'instant' or "
                f"a surpyval model, got {value!r}."
            )
        if mean == 0.0:
            return "instant", 0.0
        return surv.Exponential.from_params([1.0 / mean]), mean
    no_distribution(value, name)
    try:
        return value, float(value.mean())
    except (AttributeError, *MODEL_ERRORS):
        raise ValueError(
            f"{name} must be a mean time of at least 0, 'instant' or a "
            f"surpyval model, got {value!r}."
        ) from None


@owns_models
@dataclass(frozen=True)
class SafetyChannel:
    """One channel of a safety function, as plain data: its failure rates
    by kind, its repair and its proof test.

    A channel's failures are split two ways, as IEC 61508 splits them.
    **Dangerous** failures stop the channel acting on a demand; **safe**
    ones make it act with no demand (a spurious trip signal). A dangerous
    failure is **detected** where the diagnostics reveal it at once, and
    is repaired; it is **undetected** where only the proof test finds
    it. The rates are per unit of the function's time (per hour, where
    the PFH is to be read against the standard's bands as it is).

    Parameters
    ----------
    dangerous_undetected : float or surpyval model
        The rate of dangerous failures only the proof test finds, or a
        life model for them (a fitted Weibull, say), which the tested
        unit's model takes as it is.
    dangerous_detected : float, optional
        The rate of dangerous failures the diagnostics reveal. By
        default 0.
    safe : float, optional
        The rate of safe failures. By default 0.
    repair : float, "instant" or surpyval model
        The repair of a revealed failure (a detected dangerous one, or a
        safe one): its mean time (the standard's MTTR; taken as an
        exponential time, and 0 as instant), or a model of its time.
    proof_test_interval : float
        The time between proof tests (the standard's T1).
    proof_test_coverage : float, optional
        The chance a proof test finds an undetected failure that is
        there. Below 1, the failures it misses wait for ``full_test``.
        By default 1.
    full_test : float, optional
        The interval of the test that finds everything (an overhaul), a
        whole multiple of ``proof_test_interval``; needed with a
        coverage below 1.
    proof_test_offset : float, optional
        The time of the first proof test, less than the interval, for
        channels tested at different times (staggered). By default 0:
        the channel is tested at every multiple of the interval.
    undetected_repair : float, "instant" or surpyval model, optional
        The repair of a failure a proof test finds (the standard's MRT),
        given as ``repair`` is. By default the same as ``repair``.
    safe_diagnostic_coverage : float, optional
        The share of the safe failures that the diagnostics detect. By
        default the same as of the dangerous ones
        (``diagnostic_coverage``), as IEC 61508-6 takes it. Read by a
        1oo2D vote alone: any other trips on a safe failure either way.
    element_type : {"A", "B"}, optional
        The element's type in IEC 61508-2: ``"A"`` where its failure modes
        are defined, its behaviour under fault known and its failure data
        dependable, ``"B"`` otherwise (anything with a processor in it).
        Read by
        [`architectural_constraints`][repyability.SafetyFunction.architectural_constraints]
        alone.

    Raises
    ------
    ValueError
        If a rate is negative, a coverage is outside ``[0, 1]``, a repair
        is none of the three, or ``element_type`` is neither.

    Examples
    --------
    A transmitter failing dangerously five times in a million hours, 60%
    of it revealed by its diagnostics, proof-tested yearly:

    >>> from repyability import SafetyChannel
    >>> channel = SafetyChannel.from_rate(
    ...     1e-5, dangerous_fraction=0.5, diagnostic_coverage=0.6,
    ...     repair=8.0, proof_test_interval=8760.0,
    ... )
    >>> f"{channel.dangerous_undetected:.1e}, {channel.dangerous_detected:.1e}"
    '2.0e-06, 3.0e-06'
    >>> round(channel.safe_failure_fraction, 6)
    0.8
    """

    dangerous_undetected: Any
    dangerous_detected: float = 0.0
    safe: float = 0.0
    repair: Any = None
    proof_test_interval: Any = None
    proof_test_coverage: float = 1.0
    full_test: Optional[float] = None
    proof_test_offset: float = 0.0
    undetected_repair: Any = None
    safe_diagnostic_coverage: Optional[float] = None
    element_type: Optional[str] = None

    def __post_init__(self):
        if is_number(self.dangerous_undetected):
            _rate(self.dangerous_undetected, "dangerous_undetected")
        else:
            no_distribution(self.dangerous_undetected, "dangerous_undetected")
            if not callable(getattr(self.dangerous_undetected, "sf", None)):
                raise ValueError(
                    "dangerous_undetected must be a failure rate (a "
                    "number of at least 0) or a surpyval model, got "
                    f"{self.dangerous_undetected!r}."
                )
        _rate(self.dangerous_detected, "dangerous_detected")
        _rate(self.safe, "safe")
        if self.repair is None:
            raise ValueError(
                "A SafetyChannel needs its repair: a mean time to "
                "restoration (repair=8.0), 'instant' or a surpyval model."
            )
        _repair_model(self.repair, "repair")
        if self.undetected_repair is not None:
            _repair_model(self.undetected_repair, "undetected_repair")
        interval = number_or_nan(self.proof_test_interval)
        if not (interval > 0.0 and math.isfinite(interval)):
            raise ValueError(
                "A SafetyChannel needs its proof_test_interval, a "
                f"positive, finite time, got {self.proof_test_interval!r}."
            )
        fraction(self.proof_test_coverage, "proof_test_coverage")
        offset = number_or_nan(self.proof_test_offset)
        if not 0.0 <= offset < interval:
            raise ValueError(
                "proof_test_offset must be a time of at least 0 and less "
                "than the proof_test_interval, got "
                f"{self.proof_test_offset!r}."
            )
        if self.safe_diagnostic_coverage is not None:
            fraction(self.safe_diagnostic_coverage, "safe_diagnostic_coverage")
        if self.element_type is not None:
            one_of("element_type", self.element_type, _ELEMENT_TYPES)

    @classmethod
    def from_rate(
        cls,
        rate: float,
        dangerous_fraction: float = 0.5,
        diagnostic_coverage: float = 0.0,
        **options,
    ) -> "SafetyChannel":
        """A channel from its total failure rate, split into dangerous and
        safe, and the dangerous part into detected and undetected.

        Parameters
        ----------
        rate : float
            The channel's failure rate, of every kind.
        dangerous_fraction : float, optional
            The share of the failures that are dangerous; the rest are
            safe. By default 0.5, as IEC 61508-6's tables take it.
        diagnostic_coverage : float, optional
            The share of the dangerous failures the diagnostics detect
            (the standard's DC). By default 0.
        **options
            The channel's other arguments (``repair``,
            ``proof_test_interval``, ...).

        Returns
        -------
        SafetyChannel
            With ``dangerous_undetected = rate * dangerous_fraction *
            (1 - diagnostic_coverage)``, ``dangerous_detected = rate *
            dangerous_fraction * diagnostic_coverage`` and ``safe = rate
            * (1 - dangerous_fraction)``.
        """
        total = _rate(rate, "rate")
        dangerous = total * fraction(dangerous_fraction, "dangerous_fraction")
        coverage = fraction(diagnostic_coverage, "diagnostic_coverage")
        return cls(
            dangerous_undetected=dangerous * (1.0 - coverage),
            dangerous_detected=dangerous * coverage,
            safe=total - dangerous,
            **options,
        )

    @property
    def undetected_rate(self) -> Optional[float]:
        """The rate of undetected dangerous failures, where it is
        constant (a number, or a model of a constant rate); else None."""
        if is_number(self.dangerous_undetected):
            return float(self.dangerous_undetected)
        return _constant_rate(self.dangerous_undetected)

    @property
    def diagnostic_coverage(self) -> float:
        """The share of the dangerous failures that are detected (DC):
        ``dangerous_detected`` over the dangerous rate. NaN where the
        undetected failures' rate is not constant, or nothing fails
        dangerously."""
        undetected = self.undetected_rate
        if undetected is None:
            return math.nan
        dangerous = undetected + float(self.dangerous_detected)
        if dangerous == 0.0:
            return math.nan
        return float(self.dangerous_detected) / dangerous

    @property
    def safe_failure_fraction(self) -> float:
        """The safe failure fraction (SFF): the safe and the detected
        dangerous rates over the total rate. NaN where the undetected
        failures' rate is not constant, or the channel never fails."""
        undetected = self.undetected_rate
        if undetected is None:
            return math.nan
        revealed = float(self.safe) + float(self.dangerous_detected)
        if revealed + undetected == 0.0:
            return math.nan
        return revealed / (revealed + undetected)

    def _safe_detected(self) -> float:
        """The rate of the safe failures the diagnostics detect."""
        share = self.safe_diagnostic_coverage
        if share is None:
            share = self.diagnostic_coverage
        return float(self.safe) * float(share) if self.safe else 0.0

    def _life(self):
        """The undetected failures' life, or None where there are none."""
        import surpyval as surv

        if not is_number(self.dangerous_undetected):
            return self.dangerous_undetected
        rate = float(self.dangerous_undetected)
        return surv.Exponential.from_params([rate]) if rate > 0.0 else None

    def _repairs(self) -> Tuple[Tuple[Any, float], Tuple[Any, float]]:
        """The revealed failures' repair and the proof test's, each as a
        spec's ``"repairability"`` with its mean."""
        revealed = _repair_model(self.repair, "repair")
        if self.undetected_repair is None:
            return revealed, revealed
        return revealed, _repair_model(
            self.undetected_repair, "undetected_repair"
        )

    def _hidden(self) -> Optional[dict]:
        """The undetected failures as a component, hidden until the proof
        test, or None where there are none."""
        life = self._life()
        if life is None:
            return None
        inspection = {
            "interval": float(self.proof_test_interval),
            "coverage": float(self.proof_test_coverage),
        }
        if self.full_test is not None:
            inspection["full_test"] = self.full_test
        if self.proof_test_offset:
            inspection["offset"] = float(self.proof_test_offset)
        return {
            "reliability": life,
            "repairability": self._repairs()[1][0],
            "inspection": inspection,
        }


@dataclass(frozen=True)
class _Stage:
    """One vote of a function: its channels by name, how many must act,
    its common-cause fractions, and for a 1oo2D vote (None for any other)
    the efficiency of its switch-over, the standard's K."""

    channels: Dict[Hashable, SafetyChannel]
    k: int
    beta: float
    beta_detected: float
    beta_safe: float
    detected_trips: bool
    switching_efficiency: Optional[float] = None

    def detected(self, channel: SafetyChannel) -> float:
        """The channel's rate of detected failures that leave it
        dangerous: none where a detected failure trips it."""
        return (
            0.0 if self.detected_trips else float(channel.dangerous_detected)
        )

    def tripping(self, channel: SafetyChannel) -> float:
        """The channel's rate of failures that make it vote to trip."""
        extra = (
            float(channel.dangerous_detected) if self.detected_trips else 0.0
        )
        return float(channel.safe) + extra


@dataclass(frozen=True)
class _Series:
    """Parts in series: the function acts when every part does, and
    trips spuriously when any part does."""

    parts: Tuple[Any, ...]


@dataclass(frozen=True)
class _Voted:
    """A vote of parts (each a vote, a vote of votes or a series): it acts
    when ``k`` of them act, and trips spuriously when ``k`` of them trip,
    with a shared cause over every channel beneath it by kind."""

    parts: Tuple[Any, ...]
    k: int
    beta: float
    beta_detected: float
    beta_safe: float


_Part = Union[_Stage, _Series, _Voted]


def _leaves(part: _Part) -> List[_Stage]:
    """The votes of channels in ``part``, in order."""
    if isinstance(part, _Stage):
        return [part]
    return [stage for inner in part.parts for stage in _leaves(inner)]


def _names(part: _Part) -> Tuple[Hashable, ...]:
    """The names of the channels in ``part``, in order."""
    return tuple(name for stage in _leaves(part) for name in stage.channels)


def _fewest_failures(part: _Part, among) -> float:
    """The fewest channels of ``among`` that take ``part`` down by failing
    dangerously together: infinite where they cannot."""
    if isinstance(part, _Stage):
        each = [1.0 if name in among else math.inf for name in part.channels]
    else:
        each = [_fewest_failures(inner, among) for inner in part.parts]
        if isinstance(part, _Series):
            return min(each)
    return sum(sorted(each)[: len(each) - part.k + 1])


def _with_channels(
    part: _Part,
    channels: Dict[Hashable, Any],
    betas: Optional[Dict[int, Dict[str, float]]] = None,
) -> _Part:
    """``part`` with the channels named in ``channels`` replaced, and the
    fractions of the votes in ``betas`` (by the ``id`` of the vote in
    ``part``, ``{field: value}``)."""
    betas = betas or {}
    fields: Dict[str, Any] = dict(betas.get(id(part), {}))
    if isinstance(part, _Stage):
        return dataclasses.replace(
            part,
            channels={
                name: channels.get(name, channel)
                for name, channel in part.channels.items()
            },
            **fields,
        )
    fields["parts"] = tuple(
        _with_channels(p, channels, betas) for p in part.parts
    )
    return dataclasses.replace(part, **fields)


def _votes(structure: _Part) -> List[Tuple[Tuple[Hashable, ...], _Part]]:
    """Each vote over more than one channel, keyed by the tuple of its
    channels' names, inner votes before the votes on them. Of votes over
    the same channels (a vote of one function), the innermost."""
    out: List[Tuple[Tuple[Hashable, ...], _Part]] = []
    seen: set = set()

    def walk(part) -> None:
        if not isinstance(part, _Stage):
            for inner in part.parts:
                walk(inner)
            if isinstance(part, _Series):
                return
        names = _names(part)
        if len(names) > 1 and frozenset(names) not in seen:
            seen.add(frozenset(names))
            out.append((names, part))

    walk(structure)
    return out


def _described(part: _Part, inside: bool = False) -> str:
    if isinstance(part, _Stage):
        degrades = "" if part.switching_efficiency is None else "D"
        return f"{part.k}oo{len(part.channels)}{degrades}"
    if isinstance(part, _Voted):
        inner = ", ".join(_described(p, True) for p in part.parts)
        return f"{part.k}oo{len(part.parts)}({inner})"
    inner = ", ".join(_described(p, True) for p in part.parts)
    return f"[{inner}]" if inside and len(part.parts) > 1 else inner


def _shared_groups(part: _Part) -> List[List[Hashable]]:
    """The channels each shared cause spans, by name (a vote's with a
    beta, of any kind)."""
    out = []
    if isinstance(part, _Stage):
        if len(part.channels) > 1 and (
            part.beta or part.beta_detected or part.beta_safe
        ):
            out.append(list(part.channels))
        return out
    if isinstance(part, _Voted) and (
        part.beta or part.beta_detected or part.beta_safe
    ):
        out.append([name for s in _leaves(part) for name in s.channels])
    for inner in part.parts:
        out.extend(_shared_groups(inner))
    return out


def _parts(method: str, functions, what: str) -> List[_Series]:
    """The structures of ``functions``, checked: at least one, each a
    ``SafetyFunction``, no channel's name in two."""
    if not functions:
        raise ValueError(f"{method} needs at least one SafetyFunction.")
    seen: set = set()
    out = []
    for function in functions:
        if not isinstance(function, SafetyFunction):
            raise ValueError(
                f"{method} takes SafetyFunctions, got {function!r}."
            )
        shared = seen & set(function.channels)
        if shared:
            joined = "put in series" if what == "series" else "voted on"
            raise ValueError(
                f"The functions {joined} must name their channels "
                f"differently; {sorted(map(repr, shared))} is in more "
                "than one."
            )
        seen |= set(function.channels)
        out.append(function._structure)
    return out


def _shared_over(part: "_Voted", name: str) -> None:
    """Refuse a shared cause ``name`` over a vote of votes whose channels
    differ, or one of which shares a cause of that kind already, or a
    1oo2D vote answers in its own way."""
    stages = _leaves(part)
    if name != "beta" and any(
        stage.switching_efficiency is not None for stage in stages
    ):
        raise ValueError(
            f"{name} on a vote of votes takes a failure it shares to act "
            "alike on every channel, and a 1oo2D vote beneath it is "
            "tripped by a detected failure of both its channels. Give the "
            f"1oo2D vote its own {name}, and the outer vote {name}=0."
        )
    channels = [c for stage in stages for c in stage.channels.values()]
    names = [n for stage in stages for n in stage.channels]
    if any(c != channels[0] for c in channels[1:]) or any(
        s.detected_trips != stages[0].detected_trips for s in stages
    ):
        raise ValueError(
            f"{name} needs the channels beneath the vote alike, as a beta "
            "factor shares a fraction of one rate among them, and "
            f"channels {names!r} differ. Give every channel the same "
            f"SafetyChannel (and detected_trips), or {name}=0."
        )

    def already(inner) -> bool:
        if isinstance(inner, _Stage):
            return len(inner.channels) > 1 and getattr(inner, name) > 0.0
        if isinstance(inner, _Voted) and getattr(inner, name) > 0.0:
            return True
        return any(already(p) for p in inner.parts)

    if any(already(inner) for inner in part.parts):
        raise ValueError(
            f"{name} on a vote of votes shares a cause over every channel "
            "beneath it, and some of them share one of that kind already "
            "(a channel is in one shared cause of each kind). Give the "
            f"{name} on the outer vote alone, or on the inner ones alone."
        )


_IN, _OUT = ("function", "input"), ("function", "output")


def _alike(stage: _Stage, name: str) -> None:
    what = {
        "beta": "undetected dangerous",
        "beta_detected": "detected dangerous",
        "beta_safe": "safe",
    }[name]
    channels = list(stage.channels.values())
    if any(channel != channels[0] for channel in channels[1:]):
        raise ValueError(
            f"{name} needs the vote's channels alike, as a beta factor "
            f"shares a fraction of one {what} rate among them, and "
            f"channels {list(stage.channels)!r} differ. Give every "
            f"channel of the vote the same SafetyChannel, or {name}=0."
        )


@owns_models
@refuse_removed_names
class SafetyFunction:
    """A safety function: channels voted M-out-of-N, with proof tests,
    diagnostics, repair and common cause.

    One call (``results``) gives its PFDavg, its PFH, its spurious-trip
    rate and the SIL its demand mode reads. Each is worked out from one
    of two ``RepairableRBD``s the function draws, ``dangerous`` and
    ``safe`` (see below), by the methods those have: no rare-event
    formula stands between the channels and the answer. The standards'
    simplified formulas are ``simplified_formulas()``, to set beside
    them. See [safety functions](../guide/safety-functions.md).

    A function of several votes in series (sensors, a logic solver,
    final elements) is ``SafetyFunction.series`` of one function each.

    Parameters
    ----------
    channels : dict
        The vote's channels, a [`SafetyChannel`][repyability.SafetyChannel]
        by name.
    k : int
        How many of the channels must act for the function to (the M of
        MooN): 1 for 1oo2, 2 for 2oo3.
    beta : float, optional
        The fraction of each channel's undetected dangerous failures
        that come from a cause shared by every channel of the vote (a
        [`BetaFactor`][repyability.BetaFactor] by rate). By default 0.
    beta_detected : float, optional
        The same for the detected dangerous failures (the standard's
        beta D). By default 0.
    beta_safe : float, optional
        The same for the safe failures. By default 0.
    detected_trips : bool, optional
        Whether a channel's detected dangerous failure makes it vote to
        trip. By default False: the channel stays dangerous until it is
        repaired, counting towards the PFDavg and the PFH. With True the
        detected failures are safe ones: they leave the dangerous
        diagram and join the safe failures in the spurious-trip rate.
    switching_efficiency : float, optional
        Makes the vote IEC 61508-6's 1oo2D (two channels, ``k=1``), and is
        its K: the chance that a detected dangerous failure is acted on.
        Its channels vote 2oo2 while no fault is detected, the output
        follows the sound channel once one is, and the vote trips when
        both have one, or when the channels disagree and the diagnostics
        cannot say which is wrong. See [the 1oo2D
        vote](../guide/safety-functions.md#the-1oo2d-vote). By default
        None: an ordinary vote.

    Attributes
    ----------
    dangerous : RepairableRBD
        The diagram of the dangerous failures: each channel's undetected
        failures, a component ``(name, "DU")`` with the proof test as its
        ``"inspection"``, in series with its detected ones, ``(name,
        "DD")``, the channels voted ``k``-out-of-N. Every ``RepairableRBD``
        analysis is open on it (the PFD over time, importances,
        ``optimal_inspection_intervals``, simulation). A 1oo2D vote's
        channels also have their detected safe failures, ``(name,
        "SD")``, and the detected dangerous ones not acted on, ``(name,
        "DD unswitched")``.
    safe : RepairableRBD or None
        The diagram of the safe failures, components ``(name, "S")``,
        voted (N - k + 1)-out-of-N: the function trips spuriously when
        ``k`` channels have failed safe together. None where no channel
        can fail safe. A 1oo2D vote's are ``(name, "SU")``, either of
        which trips it, and the detected ones, ``(name, "DD")`` and
        ``(name, "SD")``, which trip it from both channels together.

    Raises
    ------
    ValueError
        If ``k`` is not a whole number from 1 to the number of channels,
        a beta or ``switching_efficiency`` is outside ``[0, 1]``, a beta
        is given for channels that are not alike, or
        ``switching_efficiency`` for a vote that cannot be a 1oo2D.

    Examples
    --------
    Two transmitters voted 1oo2, each with a dangerous undetected rate of
    2 per million hours, proof-tested yearly, with a 10% common cause:

    >>> from repyability import SafetyChannel, SafetyFunction
    >>> channel = SafetyChannel(
    ...     2e-6, dangerous_detected=3e-6, safe=5e-6,
    ...     repair=8.0, proof_test_interval=8760.0,
    ... )
    >>> function = SafetyFunction({"a": channel, "b": channel}, k=1, beta=0.1)
    >>> result = function.results("low_demand")
    >>> f"{result.pfd_avg:.3e}", result.sil.sil
    ('9.585e-04', 3)
    >>> f"{result.pfh:.3e}"
    '2.746e-07'
    >>> f"{result.spurious_trip_rate:.3e}"
    '9.999e-06'
    """

    def __init__(
        self,
        channels: Dict[Hashable, SafetyChannel],
        k: int,
        beta: float = 0.0,
        beta_detected: float = 0.0,
        beta_safe: float = 0.0,
        detected_trips: bool = False,
        switching_efficiency: Optional[float] = None,
    ):
        try:
            channels = dict(channels)
        except (TypeError, ValueError):
            raise ValueError(
                "channels must be a dict of SafetyChannel by name, got "
                f"{channels!r}."
            ) from None
        if not channels:
            raise ValueError("A SafetyFunction needs at least one channel.")
        for name, channel in channels.items():
            if not isinstance(channel, SafetyChannel):
                raise ValueError(
                    f"Channel {name!r} must be a SafetyChannel, got "
                    f"{channel!r}."
                )
        k = whole_number(k, "k")
        if k > len(channels):
            raise ValueError(
                f"k must be at most the number of channels, "
                f"{len(channels)}, got {k}."
            )
        if not isinstance(detected_trips, bool):
            raise ValueError(
                "detected_trips must be True or False, got "
                f"{detected_trips!r}."
            )
        if switching_efficiency is not None:
            switching_efficiency = fraction(
                switching_efficiency, "switching_efficiency"
            )
            if (k, len(channels), detected_trips) != (1, 2, False):
                raise ValueError(
                    "switching_efficiency makes a vote a 1oo2D, of two "
                    "channels with k=1 and detected_trips=False, and this "
                    f"is a {k}oo{len(channels)} with detected_trips="
                    f"{detected_trips}. Leave switching_efficiency out for "
                    "any other vote."
                )
        stage = _Stage(
            channels,
            k,
            fraction(beta, "beta"),
            fraction(beta_detected, "beta_detected"),
            fraction(beta_safe, "beta_safe"),
            detected_trips,
            switching_efficiency,
        )
        self._build(_Series((stage,)))

    @classmethod
    def series(cls, *functions: "SafetyFunction") -> "SafetyFunction":
        """A function of several votes in series: it acts when every
        one of ``functions`` does (sensors, logic and final elements,
        say), and trips spuriously when any of them does.

        The votes are drawn into one dangerous and one safe diagram, so
        the results are the whole function's own: votes proof-tested at
        the same times are not treated as independent on average.

        Parameters
        ----------
        *functions : SafetyFunction
            The votes, their channels named differently.

        Returns
        -------
        SafetyFunction
            The function of them all.

        Raises
        ------
        ValueError
            If none is given, one is not a ``SafetyFunction``, or two
            share a channel's name.
        """
        parts = _parts("series", functions, "series")
        out = cls.__new__(cls)
        out._build(
            _Series(
                tuple(
                    inner
                    for part in parts
                    for inner in (
                        part.parts if isinstance(part, _Series) else (part,)
                    )
                )
            )
        )
        return out

    @classmethod
    def vote(
        cls,
        k: int,
        *functions: "SafetyFunction",
        beta: float = 0.0,
        beta_detected: float = 0.0,
        beta_safe: float = 0.0,
    ) -> "SafetyFunction":
        """A vote of votes: the function acts when ``k`` of ``functions``
        act, and trips spuriously when ``k`` of them trip.

        A 2oo4 arrangement wired as 1oo2 of 2oo2 is ``vote(1, pair_a,
        pair_b)``, each pair a 2oo2 ``SafetyFunction``. A function voted
        on may itself be a vote of votes or votes in series (a sensor
        vote and its own logic, say). Both diagrams are drawn whole, so
        the results are the function's own.

        Parameters
        ----------
        k : int
            How many of ``functions`` must act, from 1 to their number.
        *functions : SafetyFunction
            What is voted on, their channels named differently.
        beta : float, optional
            The fraction of each channel's undetected dangerous failures
            that come from a cause shared by every channel beneath the
            vote (a [`BetaFactor`][repyability.BetaFactor] by rate).
            Needs the channels alike, and none of them in a shared cause
            of that kind already. By default 0.
        beta_detected : float, optional
            The same for the detected dangerous failures. By default 0.
        beta_safe : float, optional
            The same for the safe failures. By default 0.

        Returns
        -------
        SafetyFunction
            The function of the vote.

        Raises
        ------
        ValueError
            If ``k`` is not a whole number from 1 to the number of
            functions, one is not a ``SafetyFunction``, two share a
            channel's name, or a beta is given for channels that are not
            alike or already share a cause of its kind (or, but for
            ``beta``, are a 1oo2D vote's, whose own betas say what a
            shared failure does to it).

        Examples
        --------
        Two pairs of transmitters, each pair voting 2oo2, the pairs 1oo2:

        >>> from repyability import SafetyChannel, SafetyFunction
        >>> unit = SafetyChannel(
        ...     2e-6, dangerous_detected=3e-6, safe=5e-6,
        ...     repair=8.0, proof_test_interval=8760.0,
        ... )
        >>> pair_a = SafetyFunction({"a1": unit, "a2": unit}, k=2)
        >>> pair_b = SafetyFunction({"b1": unit, "b2": unit}, k=2)
        >>> function = SafetyFunction.vote(1, pair_a, pair_b, beta=0.05)
        >>> function
        SafetyFunction(1oo2(2oo2, 2oo2); channels=['a1', 'a2', 'b1', 'b2'])
        >>> f"{function.pfd_avg():.3e}"
        '8.007e-04'
        """
        parts = _parts("vote", functions, "vote")
        k = whole_number(k, "k")
        if k > len(parts):
            raise ValueError(
                f"k must be at most the number of functions voted on, "
                f"{len(parts)}, got {k}."
            )
        part = _Voted(
            tuple(
                (
                    p.parts[0]
                    if isinstance(p, _Series) and len(p.parts) == 1
                    else p
                )
                for p in parts
            ),
            k,
            fraction(beta, "beta"),
            fraction(beta_detected, "beta_detected"),
            fraction(beta_safe, "beta_safe"),
        )
        out = cls.__new__(cls)
        out._build(_Series((part,)))
        return out

    def _build(self, structure: _Series) -> None:
        from repyability.rbd.repairable_rbd import RepairableRBD

        self._structure = structure
        stages = _leaves(structure)
        self._stages = stages
        self.channels: Dict[Hashable, SafetyChannel] = {
            name: channel
            for stage in stages
            for name, channel in stage.channels.items()
        }
        self._undetected: set = set()
        edges: List[tuple] = []
        components: Dict[Any, Any] = {}
        votes: Dict[Any, int] = {}
        groups: List[CCFGroup] = []
        safe_edges: List[tuple] = []
        safe_components: Dict[Any, Any] = {}
        safe_votes: Dict[Any, int] = {}
        safe_groups: List[CCFGroup] = []
        count = iter(range(1 << 30))
        # The nodes of each kind a stage draws, for the shared causes of
        # the votes above it.
        kinds: Dict[int, Dict[str, list]] = {}

        def voted(vote, k, n):
            votes[vote] = k
            safe_votes[vote] = n - k + 1
            components[vote] = PerfectReliability
            safe_components[vote] = PerfectReliability

        def shared(nodes, beta, tripping):
            (safe_groups if tripping else groups).append(
                CCFGroup(nodes, BetaFactor(beta, basis="rate"))
            )

        def shared_in(stage, name, nodes, tripping=False):
            # The cause ``name`` (a beta) of a vote's own channels.
            beta = getattr(stage, name)
            if beta > 0.0 and len(stage.channels) > 1 and nodes:
                _alike(stage, name)
                shared(nodes, beta, tripping)

        def draw(part, before):
            if isinstance(part, _Series):
                for inner in part.parts:
                    before = draw(inner, before)
                return before
            if isinstance(part, _Voted):
                for name in ("beta", "beta_detected", "beta_safe"):
                    if getattr(part, name) > 0.0:
                        _shared_over(part, name)
                ends = [draw(inner, before) for inner in part.parts]
                vote = ("vote", next(count))
                for end in ends:
                    edges.append((end, vote))
                    safe_edges.append((end, vote))
                voted(vote, part.k, len(part.parts))
                beneath = [kinds[id(stage)] for stage in _leaves(part)]
                for beta, kind in (
                    (part.beta, "undetected"),
                    (part.beta_detected, "detected"),
                    (part.beta_safe, "tripping"),
                ):
                    nodes = [node for nodes in beneath for node in nodes[kind]]
                    if beta > 0.0 and len(nodes) > 1:
                        shared(nodes, beta, kind == "tripping")
                return vote
            if part.switching_efficiency is not None:
                return degrading_drawn(part, before)
            return stage_drawn(part, before)

        def degrading_drawn(stage, before):
            # A 1oo2D cannot act while both channels hold an undetected
            # failure, while one does and the other is out with a detected
            # one, or while a detected dangerous failure is not acted on.
            # It trips on an undetected safe failure, and on a detected
            # failure in both channels: so a cause that both share, and
            # the diagnostics detect, is in the safe diagram alone.
            vote = ("vote", next(count))
            votes[vote] = safe_votes[vote] = 1
            components[vote] = safe_components[vote] = PerfectReliability
            acted_on = stage.switching_efficiency
            for name, channel in stage.channels.items():
                found = float(channel.dangerous_detected)
                safe_found = channel._safe_detected()
                if math.isnan(safe_found):
                    raise ValueError(
                        "A 1oo2D vote tells a channel's detected safe "
                        f"failures from the others, and channel {name!r} "
                        "has no diagnostic coverage to split them by (its "
                        "undetected failures have no constant rate, or it "
                        "has no dangerous failures): give its "
                        "safe_diagnostic_coverage."
                    )
                own = 1.0 - stage.beta_detected
                own_safe = 1.0 - stage.beta_safe
                components[(name, "DU")] = (
                    channel._hidden() or PerfectReliability
                )
                for drawn, kind, rate in (
                    (components, "DD", acted_on * own * found),
                    (components, "SD", own_safe * safe_found),
                    (components, "DD unswitched", (1.0 - acted_on) * found),
                    (safe_components, "SU", float(channel.safe) - safe_found),
                    (safe_components, "DD", acted_on * found),
                    (safe_components, "SD", safe_found),
                ):
                    drawn[(name, kind)] = _revealed(rate, channel)
            one, other = stage.channels

            def path(drawn, *nodes):
                drawn.extend(zip(nodes, nodes[1:]))

            unswitched = [(name, "DD unswitched") for name in stage.channels]
            start = unswitched[-1]
            path(edges, before, *unswitched)
            path(edges, start, (one, "DU"), (one, "DD"), (one, "SD"), vote)
            path(
                edges, start, (other, "DD"), (other, "SD"), (other, "DU"), vote
            )
            path(edges, (one, "DU"), (other, "DU"))
            path(safe_edges, before, (one, "SU"), (other, "SU"))
            for name in stage.channels:
                path(
                    safe_edges, (other, "SU"), (name, "DD"), (name, "SD"), vote
                )

            def failing(drawn, kind):
                return [
                    (name, kind)
                    for name in stage.channels
                    if drawn[(name, kind)] is not PerfectReliability
                ]

            undetected = failing(components, "DU")
            shared_in(stage, "beta", undetected)
            shared_in(
                stage, "beta_detected", failing(components, "DD unswitched")
            )
            shared_in(
                stage, "beta_detected", failing(safe_components, "DD"), True
            )
            for kind in ("SU", "SD"):
                shared_in(
                    stage, "beta_safe", failing(safe_components, kind), True
                )
            self._undetected |= {*undetected, *unswitched}
            kinds[id(stage)] = {
                "undetected": undetected,
                "detected": [],
                "tripping": [],
            }
            return vote

        def stage_drawn(stage, before):
            vote = ("vote", next(count))
            undetected, detected, tripping = [], [], []
            for name, channel in stage.channels.items():
                chain = []
                hidden = channel._hidden()
                if hidden is not None:
                    components[(name, "DU")] = hidden
                    chain.append((name, "DU"))
                    undetected.append((name, "DU"))
                if stage.detected(channel) > 0.0:
                    components[(name, "DD")] = _revealed(
                        stage.detected(channel), channel
                    )
                    chain.append((name, "DD"))
                    detected.append((name, "DD"))
                if not chain:
                    components[(name, "DU")] = PerfectReliability
                    chain.append((name, "DU"))
                edges.append((before, chain[0]))
                edges.extend(zip(chain, chain[1:]))
                edges.append((chain[-1], vote))
                safe = (name, "S")
                safe_components[safe] = _revealed(
                    stage.tripping(channel), channel
                )
                if stage.tripping(channel) > 0.0:
                    tripping.append(safe)
                safe_edges.extend([(before, safe), (safe, vote)])
            shared_in(stage, "beta", undetected)
            shared_in(stage, "beta_detected", detected)
            shared_in(stage, "beta_safe", tripping, True)
            self._undetected |= set(undetected)
            kinds[id(stage)] = {
                "undetected": undetected,
                "detected": detected,
                "tripping": tripping,
            }
            voted(vote, stage.k, len(stage.channels))
            return vote

        end = draw(structure, _IN)
        edges.append((end, _OUT))
        safe_edges.append((end, _OUT))
        self.dangerous = RepairableRBD(
            edges, components, k=votes, ccf_groups=groups or None
        )
        self.safe: Optional[Any] = None
        if any(
            component is not PerfectReliability
            for component in safe_components.values()
        ):
            self.safe = RepairableRBD(
                safe_edges,
                safe_components,
                k=safe_votes,
                ccf_groups=safe_groups or None,
            )

    def __repr__(self) -> str:
        return (
            f"SafetyFunction({_described(self._structure)}; "
            f"channels={list(self.channels)!r})"
        )

    def pfd_avg(self) -> float:
        """The average probability of failure on demand (PFDavg): the
        long-run fraction of time the function could not act on a
        demand.

        The dangerous diagram's
        [`mean_unavailability`][repyability.RepairableRBD.mean_unavailability]:
        the probability that the function is down, at each time of the
        proof tests' period, averaged over it. It is exact (or
        numerical) and holds whatever the rates and the intervals: no
        ``lambda * T << 1`` is assumed.

        Returns
        -------
        float
            The PFDavg, in ``[0, 1]``.

        Raises
        ------
        NotImplementedError
            As ``RepairableRBD.mean_unavailability`` does; see
            ``analysis_routes()``.
        """
        return float(self.dangerous.mean_unavailability())

    def pfd_breakdown(self) -> PFDBreakdown:
        """Where the PFDavg comes from: each channel's undetected
        failures' share (``(name, "DU")``), its detected failures'
        (``(name, "DD")``, and in a 1oo2D vote ``(name, "SD")`` and
        ``(name, "DD unswitched")``), and each common cause's, adding up
        to it.

        The dangerous diagram's
        [`pfd_breakdown`][repyability.RepairableRBD.pfd_breakdown].

        Returns
        -------
        PFDBreakdown
            The PFDavg, its independent and common-cause parts, and
            every share.
        """
        return self.dangerous.pfd_breakdown()

    def pfh(self, undetected_only: bool = False) -> float:
        """The average frequency of a dangerous failure of the function
        (PFH): how often, per unit time in the long run, it goes from
        able to act to unable.

        The dangerous diagram's
        [`system_failure_frequency`][repyability.RepairableRBD.system_failure_frequency]:
        at each time of the proof tests' period, each channel's failure
        rate times the probability that its failure takes the function
        down, averaged over the period.

        Parameters
        ----------
        undetected_only : bool, optional
            Count only the function's failures that an undetected
            failure completes, as IEC 61508-6 Annex B's formulas do (they
            take a detected failure to be answered by bringing the
            equipment to a safe state), and a 1oo2D vote's by a detected
            failure its switch-over does not act on. By default False: every
            dangerous failure of the function counts, whichever kind of
            channel failure completes it.

        Returns
        -------
        float
            Dangerous failures of the function per unit time.

        Raises
        ------
        NotImplementedError
            As ``RepairableRBD.system_failure_frequency`` does; see
            ``analysis_routes()``.
        """
        if not isinstance(undetected_only, bool):
            raise ValueError(
                "undetected_only must be True or False, got "
                f"{undetected_only!r}."
            )
        if not undetected_only:
            return float(self.dangerous.system_failure_frequency())
        terms, _ = _long_run._outage_terms(self.dangerous)
        total = 0.0
        for cause, term in terms:
            if cause in self._undetected or (
                isinstance(cause, tuple)
                and cause not in self.dangerous.components
                and all(member in self._undetected for member in cause)
            ):
                total += term
        return float(total)

    def spurious_trip_rate(self) -> float:
        """How often the function trips with no demand, per unit time in
        the long run.

        The safe diagram's
        [`system_failure_frequency`][repyability.RepairableRBD.system_failure_frequency]:
        a vote of ``k``-out-of-N trips when ``k`` of its channels have
        failed safe and are not yet repaired, and a function of several
        votes when any of them does. With ``detected_trips=True`` a
        detected dangerous failure counts as a safe one. A 1oo2D vote
        trips on a safe failure its diagnostics miss, in either channel,
        and on a detected failure in both.

        Returns
        -------
        float
            Spurious trips per unit time; 0 where no channel can fail
            safe.
        """
        if self.safe is None:
            return 0.0
        return float(self.safe.system_failure_frequency())

    def safe_failure_fraction(self) -> Dict[Hashable, float]:
        """Each channel's safe failure fraction (SFF): its safe and
        detected dangerous rates over its total rate.

        [`architectural_constraints`][repyability.SafetyFunction.architectural_constraints]
        reads it, with each vote's hardware fault tolerance, for the
        highest SIL the architecture allows by IEC 61508-2's Route 1H.

        Returns
        -------
        dict
            The fraction by channel; NaN for a channel whose undetected
            failures have no constant rate.
        """
        return {
            name: channel.safe_failure_fraction
            for name, channel in self.channels.items()
        }

    def sil(self, mode: str, hours_per_unit: float = 1.0) -> SILBand:
        """The safety integrity level the function's hardware failures
        reach in a demand mode, by IEC 61508-1 Tables 2 and 3.

        Parameters
        ----------
        mode : {"low_demand", "high_demand", "continuous"}
            The demand mode. In low demand the level is read from the
            PFDavg; in high demand and continuous mode from the PFH
            (every dangerous failure of the function, ``pfh()``). IEC
            61508-6's formulas leave out the failures that a detected
            failure completes, as they take it to be answered by bringing
            the equipment to a safe state. Where yours is, build the
            function with ``detected_trips=True``, or its level can come
            out one too low: see [detected failures that
            trip](../guide/safety-functions.md#detected-failures-that-trip).
        hours_per_unit : float, optional
            How many hours one unit of the channels' time is, for the
            PFH's bands, which are per hour. By default 1: rates per
            hour.

        Returns
        -------
        SILBand
            See [`sil_band`][repyability.sil_band].
        """
        one_of("mode", mode, MODES)
        value = self.pfd_avg() if _MEASURE[mode] == "pfd_avg" else self.pfh()
        return sil_band(value, mode, hours_per_unit)

    def architectural_constraints(
        self, route: str, mode: str, hours_per_unit: float = 1.0
    ) -> ArchitecturalConstraints:
        """The SIL the function may claim: the lower of the one its
        PFDavg or PFH reaches (``sil``) and the one its architecture
        allows, vote by vote.

        A vote's hardware fault tolerance is one less than the fewest
        dangerous channel failures that take it down (N - M for
        M-out-of-N), and the route's table gives the highest SIL it
        allows ([`architectural_sil`][repyability.architectural_sil]). By
        Route 1H the table is read with the channels' types
        (``element_type``) and safe failure fractions. Where a vote's
        channels differ, IEC 61508-2 lets the best of the channels that
        fail together speak for them, and takes the least over what is in
        series: here, the least over every set of channels that takes the
        vote down, each read by its best channel. The function may claim
        no more than any of its votes in series.

        It reads the tables and nothing else. Systematic capability, the
        evidence of prior use, and the quality of the data behind the
        rates are the assessor's to judge: see [the SIL the architecture
        allows](../guide/safety-functions.md#the-sil-the-architecture-allows).

        Parameters
        ----------
        route : {"1H", "2H", "61511"}
            IEC 61508-2's Route 1H or 2H, or IEC 61511-1's Table 6.
        mode : {"low_demand", "high_demand", "continuous"}
            The demand mode, as for ``sil``.
        hours_per_unit : float, optional
            As for ``sil``.

        Returns
        -------
        ArchitecturalConstraints
            Each vote's hardware fault tolerance and the SIL it allows,
            the SIL the function reaches, and the SIL it may claim.

        Raises
        ------
        ValueError
            If ``route`` or ``mode`` is none of its values; by Route 1H,
            if a channel has no ``element_type``; or by Route 2H, if a
            type B channel's diagnostic coverage is below the 60% the
            route asks of it.
        NotImplementedError
            By Route 1H, for a channel with no safe failure fraction (its
            undetected failures have no constant rate, or it never
            fails); or as ``sil`` does.

        Examples
        --------
        A single smart transmitter, tested monthly, reaches SIL 3 by its
        PFDavg, but may claim SIL 1 alone:

        >>> from repyability import SafetyChannel, SafetyFunction
        >>> transmitter = SafetyChannel(
        ...     1e-6, dangerous_detected=2e-6, safe=2e-6, repair=8.0,
        ...     proof_test_interval=730.0, element_type="B",
        ... )
        >>> function = SafetyFunction({"a": transmitter}, k=1)
        >>> claim = function.architectural_constraints("1H", "low_demand")
        >>> claim.hardware_fault_tolerance, claim.sil_allowed
        ({('a',): 0}, {('a',): 1})
        >>> claim.sil_reached.sil, claim.sil_claimed
        (3, 1)
        """
        one_of("route", route, _ROUTES)
        one_of("mode", mode, MODES)
        for name in self.channels:
            self._check_route(route, name)
        votes = {_names(vote): vote for vote in self._structure.parts}
        tolerance = {
            names: int(_fewest_failures(vote, names)) - 1
            for names, vote in votes.items()
        }
        allowed = {
            names: self._allowed(vote, route, mode)
            for names, vote in votes.items()
        }
        reached = self.sil(mode, hours_per_unit)
        return ArchitecturalConstraints(
            route=route,
            mode=mode,
            hardware_fault_tolerance=tolerance,
            sil_allowed=allowed,
            sil_reached=reached,
            sil_claimed=min(reached.sil, *allowed.values()),
        )

    def _allowed(self, vote: _Part, route: str, mode: str) -> int:
        """The highest SIL ``vote``'s architecture allows by ``route``."""
        names = _names(vote)

        def best(name, failures) -> int:
            """The level of ``failures`` channels failing together, the
            best of them channel ``name``."""
            channel = self.channels[name]
            return architectural_sil(
                int(failures) - 1,
                route,
                mode=mode,
                element_type=channel.element_type,
                safe_failure_fraction=channel.safe_failure_fraction,
            )

        alone = {name: best(name, 1) for name in names}
        together = {
            name: _fewest_failures(
                vote, {other for other in names if alone[other] <= alone[name]}
            )
            for name in names
        }
        return min(
            best(name, failures)
            for name, failures in together.items()
            if math.isfinite(failures)
        )

    def _check_route(self, route: str, name: Hashable) -> None:
        """Refuse a channel ``route`` cannot read."""
        channel = self.channels[name]
        if route == "1H":
            if channel.element_type is None:
                raise ValueError(
                    "Route 1H reads each channel's element_type, and "
                    f"channel {name!r} has none: give its SafetyChannel "
                    "element_type='A' (a simple element) or 'B'."
                )
            if math.isnan(channel.safe_failure_fraction):
                raise NotImplementedError(
                    "Route 1H reads each channel's safe failure fraction, "
                    f"and channel {name!r} has none: its undetected "
                    "failures have no constant rate, or it never fails. "
                    "Take route='2H' or '61511', which read the hardware "
                    "fault tolerance alone."
                )
        if route == "2H" and channel.element_type == "B":
            coverage = channel.diagnostic_coverage
            if not round(coverage, 12) >= 0.6:
                raise ValueError(
                    "Route 2H takes a type B element with a diagnostic "
                    f"coverage of at least 60%, and channel {name!r} has "
                    f"{coverage:.4g}. Take route='1H'."
                )

    def results(
        self, mode: str, hours_per_unit: float = 1.0
    ) -> SafetyFunctionResult:
        """The function's results in one call: PFDavg, PFH, spurious-trip
        rate, the SIL of its demand mode, and where the PFDavg comes
        from.

        Parameters
        ----------
        mode : {"low_demand", "high_demand", "continuous"}
            The demand mode the SIL is read in, as for ``sil``.
        hours_per_unit : float, optional
            As for ``sil``.

        Returns
        -------
        SafetyFunctionResult
            Every result, each as its own method gives it.
        """
        one_of("mode", mode, MODES)
        pfd_avg, pfh = self.pfd_avg(), self.pfh()
        trips = self.spurious_trip_rate()
        return SafetyFunctionResult(
            mode=mode,
            pfd_avg=pfd_avg,
            pfh=pfh,
            pfh_undetected=self.pfh(undetected_only=True),
            spurious_trip_rate=trips,
            mean_time_to_spurious_trip=(
                math.inf if trips == 0.0 else 1.0 / trips
            ),
            sil=sil_band(
                pfd_avg if _MEASURE[mode] == "pfd_avg" else pfh,
                mode,
                hours_per_unit,
            ),
            pfd_breakdown=self.pfd_breakdown(),
            safe_failure_fraction=self.safe_failure_fraction(),
            diagnostic_coverage={
                name: channel.diagnostic_coverage
                for name, channel in self.channels.items()
            },
        )

    def _simplified_refusal(self) -> Optional[str]:
        """Why the simplified formulas do not apply, or None."""
        use = (
            " The exact values (pfd_avg, pfh, spurious_trip_rate) hold "
            "for it."
        )
        if any(isinstance(p, _Voted) for p in self._structure.parts):
            return (
                "The simplified formulas are for one vote of channels, "
                "and this function votes on votes." + use
            )
        if len(self._stages) > 1:
            return (
                "The simplified formulas are for one vote, and this "
                "function has several in series. Take each vote's own "
                "simplified_formulas()." + use
            )
        stage = self._stages[0]
        vote = (stage.k, len(stage.channels))
        if vote not in _ANNEX_B_VOTES:
            return (
                f"IEC 61508-6 Annex B gives no simplified formula for a "
                f"{vote[0]}oo{vote[1]} vote (it gives 1oo1, 1oo2, 2oo2, "
                "2oo3, 1oo3 and 1oo2D)." + use
            )
        channels = list(stage.channels.values())
        if any(channel != channels[0] for channel in channels[1:]):
            return "The simplified formulas take the channels alike." + use
        channel = channels[0]
        if channel.undetected_rate is None:
            return (
                "The simplified formulas take constant failure rates, "
                "and the undetected failures' life has none." + use
            )
        return None

    def simplified_formulas(self) -> SimplifiedSafetyFormulas:
        """The simplified formulas of IEC 61508-6 Annex B (B.3.2.2 for
        the PFDavg, B.3.3.2 for the PFH) for this vote, and the
        rare-event spurious-trip rate, to set beside the exact values.

        For 1oo1, 1oo2, 2oo2, 2oo3, 1oo3 and 1oo2D votes of channels
        alike, with constant rates. With ``lambda_D = lambda_DU +
        lambda_DD``, ``r = N - M + 1`` failures taking the vote down, and
        the down times

        ```text
        t_j = (lambda_DU / lambda_D) (T1 / (j + 1) + MRT)
              + (lambda_DD / lambda_D) MTTR        (t_1 is t_CE, t_2 t_GE)
        ```

        the annex's formulas are, for ``r = 1``, ``PFDavg = N lambda_D
        t_1`` and ``PFH = N lambda_DU``, and otherwise, with ``lambda_i
        = (1 - beta_D) lambda_DD + (1 - beta) lambda_DU``,

        ```text
        PFDavg = N!/(M-1)! lambda_i^r t_1 ... t_r
                 + beta_D lambda_DD MTTR + beta lambda_DU (T1/2 + MRT)
        PFH    = N!/(M-1)! lambda_i^(r-1) (1 - beta) lambda_DU t_1 ... t_(r-1)
                 + beta lambda_DU
        ```

        and for the 1oo2D (B.3.2.2.4 and B.3.3.2.4), with ``lambda_o =
        lambda_i + lambda_SD`` the rate at which a channel is out, ``K``
        the ``switching_efficiency``, and the down times

        ```text
        t_CE' = (lambda_DU (T1/2 + MRT) + (lambda_DD + lambda_SD) MTTR)
                / (lambda_DU + lambda_DD + lambda_SD)
        t_GE' = T1/3 + MRT

        PFDavg = 2 (1 - beta) lambda_DU lambda_o t_CE' t_GE'
                 + 2 (1 - K) lambda_DD t_CE' + beta lambda_DU (T1/2 + MRT)
        PFH    = 2 (1 - beta) lambda_DU lambda_o t_CE'
                 + 2 (1 - K) lambda_DD + beta lambda_DU
        ```

        They are first-order approximations: they take ``lambda_D * T1``
        small, multiply average down times where the exact value
        averages a product, leave the common cause out of a vote one
        failure takes down, and count in the PFH only the failures an
        undetected failure completes (compare ``pfh(undetected_only=
        True)``). The spurious-trip rate is ``C(N, M) M lambda_S^M
        MTTR^(M-1)``, the safe failures' independent part, plus ``beta_S
        lambda_S`` where ``M > 1``; a 1oo2D's is ``2 lambda_SU + 2
        lambda_s^2 MTTR + beta_D K lambda_DD + beta_S lambda_SD``, with
        ``lambda_s = (1 - beta_D) K lambda_DD + (1 - beta_S) lambda_SD``
        the detected failures that act on one channel. See [safety
        functions](../guide/safety-functions.md) for how far each lies
        from the exact value, and for a published worked example they
        reproduce.

        A proof test that can miss (``proof_test_coverage`` PTC below 1,
        everything found every ``full_test`` T2) takes ``PTC T1 + (1 -
        PTC) T2`` in place of ``T1`` in the down times and the common
        cause, as B.3.2.5 does for the PFDavg; the PFH takes the same
        down times.

        Returns
        -------
        SimplifiedSafetyFormulas
            The formulas' PFDavg, PFH and spurious-trip rate, and the
            down times ``t_1 ... t_r`` (a 1oo2D's ``t_CE'`` and
            ``t_GE'``).

        Raises
        ------
        NotImplementedError
            For a function of several votes, a vote the annex has no
            formula for, a vote of votes, channels that differ, or a
            life with no constant rate.
        """
        refusal = self._simplified_refusal()
        if refusal is not None:
            raise NotImplementedError(refusal)
        stage = self._stages[0]
        channel = next(iter(stage.channels.values()))
        m, n = stage.k, len(stage.channels)
        r = n - m + 1
        (_, mttr), (_, mrt) = channel._repairs()
        undetected = float(channel.undetected_rate or 0.0)
        detected = stage.detected(channel)
        dangerous = undetected + detected
        # IEC 61508-6 B.3.2.5: a failure the proof test finds waits on
        # average as one of an interval T1, and one it misses as one of
        # the full test's T2, so the down times and the common cause take
        # PTC T1 + (1 - PTC) T2 where they take T1.
        coverage = float(channel.proof_test_coverage)
        interval = float(channel.proof_test_interval)
        if coverage < 1.0 and channel.full_test is not None:
            # (The diagrams refuse a coverage below 1 with no full test.)
            interval = coverage * interval + (1.0 - coverage) * float(
                channel.full_test
            )
        if stage.switching_efficiency is not None:
            return _simplified_1oo2d(
                stage, channel, undetected, interval, mttr, mrt
            )
        if dangerous > 0.0:
            times = tuple(
                (undetected / dangerous) * (interval / (j + 1) + mrt)
                + (detected / dangerous) * mttr
                for j in range(1, r + 1)
            )
        else:
            times = tuple(0.0 for _ in range(r))
        orders = math.factorial(n) / math.factorial(m - 1)
        if r == 1:
            pfd_avg = n * dangerous * times[0]
            pfh = n * undetected
        else:
            own_undetected = (1.0 - stage.beta) * undetected
            own = (1.0 - stage.beta_detected) * detected + own_undetected
            pfd_avg = (
                orders * own**r * math.prod(times)
                + stage.beta_detected * detected * mttr
                + stage.beta * undetected * (interval / 2.0 + mrt)
            )
            pfh = (
                orders
                * own ** (r - 1)
                * own_undetected
                * math.prod(times[:-1])
                + stage.beta * undetected
            )
        safe = stage.tripping(channel)
        own_safe = (1.0 - stage.beta_safe) * safe if m > 1 else safe
        trips = math.comb(n, m) * m * own_safe**m * mttr ** (m - 1)
        if m > 1:
            trips += stage.beta_safe * safe
        return SimplifiedSafetyFormulas(
            pfd_avg=pfd_avg,
            pfh=pfh,
            spurious_trip_rate=trips,
            down_times=times,
        )

    # -- levers ---------------------------------------------------------

    def levers(self) -> List[Lever]:
        """The function's levers: each channel's rates, repairs and proof
        test, and each vote's common-cause fractions, with their values
        and ranges, for [`with_levers`][repyability.SafetyFunction.with_levers]
        to set. No result is worked out.

        A channel's levers are keyed by its name, or, for channels that
        share a cause (a beta over them), by the tuple of their names,
        once for them all: they are alike, and a lever moves them
        together. They are ``"dangerous_undetected"``,
        ``"dangerous_detected"``, ``"safe"``, ``"repair"`` (its mean
        time; 0 is instant), ``"undetected_repair"`` (where it is
        given), ``"proof_test_interval"`` (the full test moves with it,
        every so many tests as before), ``"proof_test_coverage"`` (where
        a ``full_test`` is given, as a coverage below 1 needs one),
        ``"proof_test_offset"`` and ``"safe_diagnostic_coverage"`` (where
        it is given); a model in place of a rate or a repair
        time gives its parameters instead (``"dangerous_undetected.alpha"``,
        ``"repair.failure_rate"``, ...). Each vote over more than one
        channel, keyed by the tuple of its channels' names (inner votes
        before the votes on them), has ``"beta"``, ``"beta_detected"``
        and ``"beta_safe"``, each where it can be set (the channels
        beneath alike, and no other vote over them sharing a cause of
        that kind), and a 1oo2D vote its ``"switching_efficiency"``.

        Returns
        -------
        list of Lever
            Each a [`Lever`][repyability.Lever], the channels' first.

        Examples
        --------
        >>> from repyability import SafetyChannel, SafetyFunction
        >>> unit = SafetyChannel(
        ...     2e-6, dangerous_detected=3e-6, repair=8.0,
        ...     proof_test_interval=8760.0,
        ... )
        >>> function = SafetyFunction({"a": unit, "b": unit}, k=1, beta=0.1)
        >>> for lever in function.levers()[:2]:
        ...     print(lever.key, lever.name, lever.value)
        ('a', 'b') dangerous_undetected 2e-06
        ('a', 'b') dangerous_detected 3e-06
        >>> [lever.name for lever in function.levers()[-3:]]
        ['beta', 'beta_detected', 'beta_safe']
        """
        return [
            Lever(
                key=key,
                name=name,
                value=value,
                discrete=False,
                bounds=bounds,
            )
            for key, name, value, bounds, _ in self._lever_list()
        ]

    def with_levers(self, values) -> "SafetyFunction":
        """A copy of this function with levers at new values (see
        ``levers()``): a channel's rate, repair or proof test, for every
        channel the lever is keyed by, or a vote's common-cause fraction.

        Parameters
        ----------
        values : dict
            Each lever's new value, by its [`Lever`][repyability.Lever]
            (from ``levers()``) or by its ``(key, name)``.

        Returns
        -------
        SafetyFunction
            The new function, built as this one was with the levers
            moved; this one is unchanged.

        Raises
        ------
        ValueError
            For a lever the function does not have (with the closest
            name), or a value the function refuses (one outside the
            lever's ``bounds``, or a beta for channels that are not
            alike).
        TypeError
            If ``values`` is not a dict, a lever is neither a ``Lever``
            nor a ``(key, name)``, or a value is not a number.

        Examples
        --------
        Proof tests every six months rather than yearly:

        >>> from repyability import SafetyChannel, SafetyFunction
        >>> unit = SafetyChannel(
        ...     2e-6, dangerous_detected=3e-6, repair=8.0,
        ...     proof_test_interval=8760.0,
        ... )
        >>> function = SafetyFunction({"a": unit, "b": unit}, k=1, beta=0.1)
        >>> sooner = function.with_levers(
        ...     {(("a", "b"), "proof_test_interval"): 4380.0}
        ... )
        >>> f"{function.pfd_avg():.3e} {sooner.pfd_avg():.3e}"
        '9.585e-04 4.595e-04'
        """
        from repyability.rbd import _sensitivity

        if not isinstance(values, Mapping):
            raise TypeError(
                "with_levers takes a dict of new values, by Lever (from "
                "levers()) or by (key, name), got "
                f"{type(values).__name__}."
            )
        changes = [
            (_sensitivity._named(lever), value)
            for lever, value in values.items()
        ]
        changed = self
        for (key, name), value in changes:
            found = {
                (k, n): (bounds, build)
                for k, n, _, bounds, build in changed._lever_list()
            }
            if (key, name) not in found:
                changed._unsettable(key, name, value)
                raise _no_lever(key, name, list(found))
            if not is_number(value):
                raise TypeError(
                    f"The lever {name!r} of {key!r} must be given a number, "
                    f"got {value!r}."
                )
            (low, high), build = found[(key, name)]
            try:
                changed = build(float(value))
            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"The lever {name!r} of {key!r} cannot be {value!r} (its "
                    f"values lie between {low:g} and {high:g}): {error}"
                ) from error
        return self._with({}) if changed is self else changed

    def _unsettable(self, key, name: str, value) -> None:
        """Say why a vote's common-cause fraction ``name``, not listed as
        a lever, cannot be set, where ``key`` names a vote's channels."""
        if name not in _BETAS or not isinstance(key, tuple):
            return
        for names, part in _votes(self._structure):
            if frozenset(names) == frozenset(key):
                try:
                    self._with({}, {id(part): {name: 0.5}})
                except ValueError as error:
                    raise ValueError(
                        f"The lever {name!r} of {key!r} cannot be "
                        f"{value!r}: {error}"
                    ) from error

    def _lever_list(self) -> List[tuple]:
        """``(key, name, value, bounds, build)`` for each lever, ``build(v)``
        the function with it at ``v``."""
        from repyability.rbd import _sensitivity

        groups = _shared_groups(self._structure)
        keys: Dict[Hashable, Hashable] = {}
        for name in self.channels:
            # The largest group holding it: the groups are nested.
            largest: List[Hashable] = []
            for group in groups:
                if name in group and len(group) > len(largest):
                    largest = group
            keys[name] = tuple(largest) if largest else name
        out: List[tuple] = []
        done: List[Hashable] = []
        for name, channel in self.channels.items():
            key = keys[name]
            if any(key == seen for seen in done):
                continue
            done.append(key)
            members = [n for n in self.channels if keys[n] == key]

            def build(fields, members=members):
                return self._with(
                    {
                        n: dataclasses.replace(self.channels[n], **fields)
                        for n in members
                    }
                )

            def field_levers(field, value, bounds, build=build):
                if value is None:
                    return
                if isinstance(value, str) or is_number(value):
                    number = 0.0 if isinstance(value, str) else float(value)
                    out.append(
                        (
                            key,
                            field,
                            number,
                            bounds,
                            lambda v, field=field: build({field: v}),
                        )
                    )
                    return
                for (
                    named,
                    number,
                    moved,
                    ranges,
                    _,
                ) in _sensitivity._model_levers(
                    field, value, lambda m, field=field: {field: m}
                ):
                    out.append(
                        (
                            key,
                            named,
                            float(number),
                            ranges,
                            lambda v, moved=moved: build(moved(v)),
                        )
                    )

            interval = float(channel.proof_test_interval)
            offset = float(channel.proof_test_offset)
            rates = (0.0, math.inf)
            field_levers(
                "dangerous_undetected", channel.dangerous_undetected, rates
            )
            field_levers(
                "dangerous_detected", channel.dangerous_detected, rates
            )
            field_levers("safe", channel.safe, rates)
            field_levers("repair", channel.repair, rates)
            field_levers("undetected_repair", channel.undetected_repair, rates)

            def tested(v, channel=channel, build=build):
                fields: Dict[str, Any] = {"proof_test_interval": v}
                if channel.full_test is not None:
                    # A full test every so many tests, as before.
                    fields["full_test"] = channel.full_test * (
                        v / float(channel.proof_test_interval)
                    )
                return build(fields)

            out.append(
                (
                    key,
                    "proof_test_interval",
                    interval,
                    (offset, math.inf),
                    tested,
                )
            )
            if channel.full_test is not None:
                # (A coverage below 1 needs a full test.)
                field_levers(
                    "proof_test_coverage",
                    channel.proof_test_coverage,
                    (0.0, 1.0),
                )
            field_levers("proof_test_offset", offset, (0.0, interval))
            field_levers(
                "safe_diagnostic_coverage",
                channel.safe_diagnostic_coverage,
                (0.0, 1.0),
            )
        for names, part in _votes(self._structure):
            for field in _FRACTIONS:
                if getattr(part, field, None) is None:
                    continue
                value = float(getattr(part, field))

                def shared(v, part=part, field=field):
                    return self._with(
                        {}, {id(part): {field: fraction(v, field)}}
                    )

                if value == 0.0 and field in _BETAS:
                    # Listed where it can be set: the channels beneath
                    # alike, and no other vote over them sharing a cause
                    # of this kind.
                    try:
                        shared(0.5)
                    except ValueError:
                        continue
                out.append((names, field, value, (0.0, 1.0), shared))
        return out

    # -- parameter uncertainty ------------------------------------------

    def measure_uncertainty(
        self,
        measure: str,
        uncertainty: Optional[Dict[Hashable, Any]] = None,
        *,
        n_draws: int = 1000,
        seed=None,
        sampling: str = "random",
    ) -> UncertaintyResult:
        """A result of the function over plausible values of its channels'
        failure rates (parameter uncertainty).

        A rate is estimated from records, so it is uncertain: each of the
        ``n_draws`` draws gives every uncertain rate a plausible value,
        and the function, rebuilt with them, its ``measure``, worked out
        as its own method works it out. The spread of the draws, and
        their percentiles (``interval``), say how well it is known.

        ``uncertainty`` maps a channel's name, or a tuple of names of one
        population (channels whose rates are one estimate, drawn alike in
        each draw), to ``{rate: distribution}``, ``rate`` one of
        ``"dangerous_undetected"``, ``"dangerous_detected"`` and
        ``"safe"``, the distribution anything with a quantile function
        (surpyval's ``qf`` or scipy.stats' ``ppf``) of values of at least
        0: a gamma from a count of failures over a time in service, say.
        Where ``dangerous_undetected`` is a surpyval model, it is drawn as
        a diagram's node is (``"fit"``, ``{parameter: distribution}`` or
        a list of models; see
        [`mean_availability_uncertainty`][repyability.RepairableRBD.mean_availability_uncertainty]),
        and ``"fit"`` alone stands for ``{"dangerous_undetected":
        "fit"}``. Channels sharing a cause (a beta) must be drawn as one
        population, or not at all, as a beta factor takes them alike.

        Parameters
        ----------
        measure : {"pfd_avg", "pfh", "pfh_undetected", "spurious_trip_rate"}
            The result drawn: ``pfd_avg()``, ``pfh()``,
            ``pfh(undetected_only=True)`` or ``spurious_trip_rate()``.
        uncertainty : dict, optional
            ``{channel or tuple of channels: uncertainty}`` (see above).
            By default, every channel whose undetected failures' life is
            a surpyval fit with a parameter covariance or a Bayesian fit,
            drawn ``"fit"``, once for all the channels holding that fit.
        n_draws : int, optional
            The number of draws, by default 1000: one evaluation each.
        seed : int, optional
            Seed for the draws.
        sampling : str, optional
            ``"random"`` (the default), or ``"sobol"``: the draws from the
            points of a scrambled Sobol sequence.

        Returns
        -------
        UncertaintyResult
            The measure of every draw (``samples``), its ``nominal`` value
            with the channels as given, its summaries, and what the band
            is (``band``: ``"given"`` for distributions given,
            ``"confidence"`` or ``"credible"`` for fits, or ``"mixed"``).

        Raises
        ------
        ValueError
            If ``measure`` is none of the four, ``uncertainty`` names an
            unknown channel or rate, a population whose channels hold
            different rates, or channels sharing a cause apart; if a
            distribution has no quantile function or gives a value below
            0; if ``n_draws`` or ``sampling`` is invalid; or, as
            ``routes.Refused``, if no ``uncertainty`` is given and no
            channel's life is a fit.

        Examples
        --------
        A 1oo2 vote whose undetected failures were 3 in 1.5 million
        channel-hours: the rate's gamma distribution (shape 3, rate 1.5e6
        hours) for both channels, one population:

        >>> from scipy import stats
        >>> from repyability import SafetyChannel, SafetyFunction
        >>> unit = SafetyChannel(
        ...     2e-6, dangerous_detected=3e-6, safe=5e-6,
        ...     repair=8.0, proof_test_interval=8760.0,
        ... )
        >>> function = SafetyFunction({"a": unit, "b": unit}, k=1, beta=0.1)
        >>> rate = stats.gamma(3, scale=1 / 1.5e6)
        >>> result = function.measure_uncertainty(
        ...     "pfd_avg", {("a", "b"): {"dangerous_undetected": rate}},
        ...     n_draws=50, seed=1,
        ... )
        >>> f"{result.nominal:.3e}", result.band
        ('9.585e-04', 'given')
        >>> lower, upper = result.interval(0.9)
        >>> f"{lower:.1e}", f"{upper:.1e}"
        ('3.1e-04', '2.3e-03')
        """
        one_of("measure", measure, _MEASURES)
        sources = self._uncertain_rates(uncertainty)

        def draw(n: int, source) -> List[tuple]:
            drawn: List[Dict[Hashable, Dict[str, Any]]] = [
                {} for _ in range(n)
            ]
            fractions: List[Dict[int, Dict[str, float]]] = [
                {} for _ in range(n)
            ]
            for names, field, spec, label, vote in sources:
                if vote is not None:
                    values = list(
                        _uncertainty._quantiles(spec, n, source, label, field)
                    )
                    if not all(0.0 <= v <= 1.0 for v in values):
                        raise ValueError(
                            f"{label}: the distribution for {field!r} gives "
                            "values outside [0, 1]; a fraction's "
                            "distribution must give values in [0, 1] (a "
                            "beta distribution, say)."
                        )
                    for i in range(n):
                        fractions[i].setdefault(id(vote), {})[field] = values[
                            i
                        ]
                    continue
                value = getattr(self.channels[names[0]], field)
                if is_number(value):
                    values = list(
                        _uncertainty._quantiles(spec, n, source, label, field)
                    )
                    if not all(v >= 0.0 and math.isfinite(v) for v in values):
                        raise ValueError(
                            f"{label}: the distribution for {field!r} gives "
                            "values below 0 or not finite; a rate's "
                            "distribution must give values of at least 0."
                        )
                else:
                    values = _uncertainty.draw_models(
                        value, spec, n, source, label
                    )
                for i in range(n):
                    for name in names:
                        drawn[i].setdefault(name, {})[field] = values[i]
            return [
                (
                    {
                        name: dataclasses.replace(
                            self.channels[name], **fields
                        )
                        for name, fields in row.items()
                    },
                    betas,
                )
                for row, betas in zip(drawn, fractions)
            ]

        rows = _uncertainty.draw_with(
            draw, _uncertainty.check_draws(n_draws), seed, sampling
        )
        samples = np.array(
            [
                self._with(channels, betas)._measure(measure)
                for channels, betas in rows
            ],
            dtype=float,
        )
        return UncertaintyResult(
            samples=samples,
            nominal=self._measure(measure),
            n_draws=len(samples),
            band=_uncertainty.band(
                _uncertainty.input_band(
                    (
                        getattr(vote, field)
                        if vote is not None
                        else getattr(self.channels[names[0]], field)
                    ),
                    spec,
                )
                for names, field, spec, _, vote in sources
            ),
        )

    def _measure(self, measure: str) -> float:
        if measure == "pfd_avg":
            return self.pfd_avg()
        if measure == "pfh":
            return self.pfh()
        if measure == "pfh_undetected":
            return self.pfh(undetected_only=True)
        return self.spurious_trip_rate()

    def _with(
        self,
        channels: Dict[Hashable, Any],
        betas: Optional[Dict[int, Dict[str, float]]] = None,
    ) -> "SafetyFunction":
        """This function with the channels named in ``channels``
        replaced, and the votes' fractions in ``betas`` (by the ``id`` of
        the vote in this function's structure)."""
        out = type(self).__new__(type(self))
        structure = _with_channels(self._structure, channels, betas)
        assert isinstance(structure, _Series)
        out._build(structure)
        return out

    def _uncertain_rates(self, uncertainty) -> List[tuple]:
        """``uncertainty``, checked: ``(names, field, spec, label, vote)``
        for each rate drawn (``vote`` None) and each vote's fraction
        (``vote`` the vote in this function's structure)."""
        if uncertainty is None:
            lives = {
                name: channel.dangerous_undetected
                for name, channel in self.channels.items()
                if not is_number(channel.dangerous_undetected)
            }
            undrawn = _uncertainty.left_out(
                lives, partial(_uncertainty.input_label, "channel")
            )
            fits: Dict[int, List[Hashable]] = {}
            for name, life in lives.items():
                if name not in undrawn:
                    fits.setdefault(id(life), []).append(name)
            if not fits:
                raise routes.Refused(
                    "measure_uncertainty needs what is uncertain: no "
                    "channel's undetected failures' life is a fit with a "
                    "parameter covariance or a Bayesian fit. Give "
                    "uncertainty={channel: {rate: distribution}}, e.g. "
                    "{'a': {'dangerous_undetected': "
                    "scipy.stats.gamma(3, scale=1 / 1.5e6)}}."
                )
            uncertainty = {tuple(names): "fit" for names in fits.values()}
        if not isinstance(uncertainty, dict):
            raise ValueError(
                "uncertainty must be a dict of {channel or tuple of "
                f"channels: {{rate: distribution}}}}, got {uncertainty!r}."
            )
        out = []
        drawn: Dict[Hashable, Any] = {}
        for key, spec in uncertainty.items():
            names = (
                (key,)
                if key in self.channels
                else tuple(key) if isinstance(key, tuple) else (key,)
            )
            unknown = [n for n in names if n not in self.channels]
            if unknown or not names:
                raise ValueError(
                    f"uncertainty names {key!r}, which is not a channel "
                    f"or a tuple of channels; the channels are "
                    f"{list(self.channels)!r}."
                )
            if isinstance(spec, str) and spec == "fit":
                spec = {"dangerous_undetected": "fit"}
            if not isinstance(spec, dict) or not spec:
                raise ValueError(
                    f"The uncertainty of {key!r} must be {{rate: "
                    "distribution}, the rate one of "
                    f"{list(_RATES)!r} (or a vote's {list(_FRACTIONS)!r}), or "
                    f"'fit', got {spec!r}."
                )
            for field, given in spec.items():
                if field in _FRACTIONS:
                    out.append(
                        self._uncertain_fraction(key, names, field, given)
                    )
                    if (
                        drawn.setdefault((id(out[-1][-1]), field), key)
                        is not key
                    ):
                        raise ValueError(
                            f"The {field} of the vote over {list(names)!r} "
                            "is drawn twice; give it under one key."
                        )
                    continue
                if field not in _RATES:
                    raise ValueError(
                        f"The uncertainty of {key!r} names {field!r}, "
                        f"which is not a rate; the rates are "
                        f"{list(_RATES)!r}, and a vote's fractions "
                        f"{list(_FRACTIONS)!r}."
                    )
                values = [getattr(self.channels[n], field) for n in names]
                if any(v is not values[0] and v != values[0] for v in values):
                    raise ValueError(
                        f"The channels {list(names)!r} hold different "
                        f"{field} rates, so they are not one population: "
                        "draw each on its own."
                    )
                for name in names:
                    if drawn.setdefault((name, field), key) is not key:
                        raise ValueError(
                            f"The {field} rate of channel {name!r} is "
                            "drawn twice; give it under one key."
                        )
                out.append((names, field, given, f"Channel {key!r}", None))
        shared = _shared_groups(self._structure) + [
            [name for stage in _leaves(vote) for name in stage.channels]
            for *_, vote in out
            if vote is not None
        ]
        for group in shared:
            keys = {
                (field, drawn.get((name, field)))
                for name in group
                for field in _RATES
            }
            fields = {field for field, _ in keys}
            if len(keys) != len(fields):
                raise ValueError(
                    f"The channels {group!r} share a cause (a beta), which "
                    "takes them alike, so draw their rates together, as "
                    f"one population: uncertainty={{{tuple(group)!r}: "
                    "...}."
                )
        return out

    def _uncertain_fraction(self, key, names, field: str, given) -> tuple:
        """The source for a vote's fraction ``field`` (a common cause's, or
        a 1oo2D's efficiency) drawn from ``given``: ``key`` must name the
        vote's channels."""
        votes = _votes(self._structure)
        vote = {frozenset(n): part for n, part in votes}.get(frozenset(names))
        if vote is None:
            raise ValueError(
                f"The uncertainty of {key!r} names {field!r}, a vote's "
                f"fraction, and {key!r} is not the channels of a vote; the "
                f"votes are {[n for n, _ in votes]!r}."
            )
        if getattr(vote, field, None) is None:
            raise ValueError(
                f"The uncertainty of {key!r} names {field!r}, which a 1oo2D "
                "vote alone has, and this vote was not given one."
            )
        try:
            self._with({}, {id(vote): {field: 0.5}})
        except ValueError as error:
            raise ValueError(
                f"The {field} of the vote over {list(names)!r} cannot be "
                f"drawn: {error}"
            ) from None
        return (names, field, given, f"Vote {key!r}", vote)

    # -- saving ---------------------------------------------------------

    def to_dict(self) -> dict:
        """The function as a JSON-friendly dict (see ``from_dict``): its
        votes, how they are joined, and each channel once, its models in
        surpyval's own format, as a diagram saves them (see
        [`RBD.to_dict`][repyability.RBD.to_dict]).

        Channels that are alike are saved once and loaded as one
        ``SafetyChannel``, so a vote with a beta is rebuilt with its
        channels alike.

        Returns
        -------
        dict
            The ``repyability_version`` that wrote it, the ``type``
            (``"SafetyFunction"``), the ``channels`` (each saved once) and
            the ``function``: a ``"vote"`` or a ``"1oo2D"`` vote of
            channels, a ``"vote_of"`` functions or a ``"series"``, nested.

        Raises
        ------
        NotImplementedError
            If a model cannot be saved: one that is not surpyval's (nor a
            RePyability node model).

        Examples
        --------
        >>> from repyability import SafetyChannel, SafetyFunction
        >>> unit = SafetyChannel(
        ...     2e-6, dangerous_detected=3e-6, safe=5e-6,
        ...     repair=8.0, proof_test_interval=8760.0,
        ... )
        >>> function = SafetyFunction({"a": unit, "b": unit}, k=1, beta=0.1)
        >>> d = function.to_dict()
        >>> d["type"], len(d["channels"]), d["function"]["kind"]
        ('SafetyFunction', 1, 'series')
        >>> SafetyFunction.from_dict(d).pfd_avg() == function.pfd_avg()
        True
        """
        table: List[SafetyChannel] = []

        def index(channel: SafetyChannel) -> int:
            for i, known in enumerate(table):
                if known == channel:
                    return i
            table.append(channel)
            return len(table) - 1

        def saved(part) -> dict:
            if isinstance(part, _Stage):
                vote = {
                    "channels": [
                        {"name": name, "channel": index(channel)}
                        for name, channel in part.channels.items()
                    ],
                    "beta": part.beta,
                    "beta_detected": part.beta_detected,
                    "beta_safe": part.beta_safe,
                }
                if part.switching_efficiency is not None:
                    # A kind of its own, which a release without the
                    # 1oo2D refuses, rather than reads as a 1oo2.
                    return {
                        "kind": "1oo2D",
                        **vote,
                        "switching_efficiency": part.switching_efficiency,
                    }
                return {
                    "kind": "vote",
                    "k": part.k,
                    **vote,
                    "detected_trips": part.detected_trips,
                }
            if isinstance(part, _Voted):
                return {
                    "kind": "vote_of",
                    "k": part.k,
                    "parts": [saved(p) for p in part.parts],
                    "beta": part.beta,
                    "beta_detected": part.beta_detected,
                    "beta_safe": part.beta_safe,
                }
            return {"kind": "series", "parts": [saved(p) for p in part.parts]}

        function = saved(self._structure)
        return {
            "repyability_version": __version__,
            "type": "SafetyFunction",
            "channels": [_channel_to_dict(channel) for channel in table],
            "function": function,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SafetyFunction":
        """Rebuild a function from ``to_dict``'s output, by calling its
        constructors again (``SafetyFunction``, ``series`` and ``vote``),
        so it is checked again. Tuple names, which JSON turns into lists,
        are turned back.

        Parameters
        ----------
        d : dict
            As ``to_dict`` returns (possibly after a JSON round trip).

        Returns
        -------
        SafetyFunction
            The function.

        Raises
        ------
        ValueError
            If ``d`` is not a safety function's dict, a model kind is
            unknown, or a constructor rejects the stored inputs.
        """
        from repyability.rbd.serialisation import _node_name

        kind = d.get("type") if isinstance(d, dict) else None
        if kind != "SafetyFunction":
            raise ValueError(
                "SafetyFunction.from_dict takes a safety function's "
                'to_dict() document, whose "type" is "SafetyFunction", '
                f"got {kind!r}."
            )
        table = [_channel_from_dict(saved) for saved in d["channels"]]

        def loaded(part: dict) -> "SafetyFunction":
            what = part.get("kind")
            if what in ("vote", "1oo2D"):
                return cls(
                    {
                        _node_name(entry["name"]): table[entry["channel"]]
                        for entry in part["channels"]
                    },
                    part.get("k", 1),
                    beta=part["beta"],
                    beta_detected=part["beta_detected"],
                    beta_safe=part["beta_safe"],
                    detected_trips=part.get("detected_trips", False),
                    switching_efficiency=part.get("switching_efficiency"),
                )
            if what == "vote_of":
                return cls.vote(
                    part["k"],
                    *(loaded(p) for p in part["parts"]),
                    beta=part["beta"],
                    beta_detected=part["beta_detected"],
                    beta_safe=part["beta_safe"],
                )
            if what == "series":
                return cls.series(*(loaded(p) for p in part["parts"]))
            raise ValueError(
                f"Unknown part of a safety function {what!r}: expected "
                "'vote', '1oo2D', 'vote_of' or 'series'."
            )

        return loaded(d["function"])

    def to_json(self, fp=None, **json_kwargs) -> Optional[str]:
        """The function as a JSON document (see ``to_dict``): returned,
        or written to ``fp``.

        Parameters
        ----------
        fp : str, os.PathLike or file, optional
            A path, or a file opened for writing, to write the document
            to; by default None: it is returned.
        **json_kwargs
            Passed to ``json.dumps``, e.g. ``indent=2``.

        Returns
        -------
        str or None
            The JSON document, or None once written to ``fp``.

        Raises
        ------
        NotImplementedError
            If a model cannot be saved (see ``to_dict``).
        TypeError
            If a channel's name cannot be encoded as JSON.
        """
        return write_json(json.dumps(self.to_dict(), **json_kwargs), fp)

    @classmethod
    def from_json(cls, s) -> "SafetyFunction":
        """Rebuild a function from ``to_json``'s output.

        Parameters
        ----------
        s : str, os.PathLike or file
            The JSON document: its text, a path to a file holding it, or
            a file opened for reading.

        Returns
        -------
        SafetyFunction
            The function.

        Raises
        ------
        ValueError
            If ``s`` is not valid JSON, or for the reasons ``from_dict``
            gives.
        """
        return cls.from_dict(json.loads(read_json(s)))

    def analysis_routes(self) -> AnalysisRoutes:
        """How each result of this function is computed, found without
        running it: exactly, numerically, by simulation, or not at all.

        The routes are the two diagrams' own: the PFDavg's is the
        dangerous diagram's ``mean_unavailability``'s, the PFH's its
        ``system_failure_frequency``'s, and the spurious-trip rate's the
        safe diagram's ``system_failure_frequency``'s.

        Returns
        -------
        AnalysisRoutes
            An [`AnalysisRoute`][repyability.AnalysisRoute] for each of
            ``pfd_avg``, ``pfd_breakdown``, ``pfh``,
            ``spurious_trip_rate``, ``safe_failure_fraction``, ``sil``,
            ``architectural_constraints``, ``results``,
            ``measure_uncertainty`` and ``simplified_formulas``.
        """
        dangerous = self.dangerous.analysis_routes()
        pfd_avg = dangerous["mean_unavailability"]
        pfh = dangerous["system_failure_frequency"]
        if self.safe is None:
            trips = AnalysisRoute(
                routes.EXACT, "No channel can fail safe: the rate is 0."
            )
        else:
            trips = self.safe.analysis_routes()["system_failure_frequency"]
        breakdown = dangerous["pfd_breakdown"]
        refusal = self._simplified_refusal()
        return AnalysisRoutes(
            {
                "pfd_avg": pfd_avg,
                "pfd_breakdown": breakdown,
                "pfh": pfh,
                "spurious_trip_rate": trips,
                "safe_failure_fraction": AnalysisRoute(
                    routes.EXACT, "A ratio of the channels' rates."
                ),
                "sil": _worst(
                    "The band of the PFDavg or of the PFH, by the mode.",
                    pfd_avg,
                    pfh,
                ),
                "architectural_constraints": _worst(
                    "The route's table read by each vote's hardware fault "
                    "tolerance, beside the band of the PFDavg or of the "
                    "PFH, by the mode.",
                    pfd_avg,
                    pfh,
                ),
                "results": _worst(
                    "Each result as its own method gives it.",
                    pfd_avg,
                    pfh,
                    trips,
                    breakdown,
                ),
                "measure_uncertainty": _worst(
                    "Each draw's value as its method gives it.",
                    pfd_avg,
                    pfh,
                    trips,
                ),
                "simplified_formulas": (
                    AnalysisRoute(
                        routes.EXACT,
                        "IEC 61508-6 Annex B's closed formulas, which "
                        "are themselves first-order approximations.",
                    )
                    if refusal is None
                    else routes.refused(refusal)
                ),
            }
        )


#: The rates a channel's uncertainty may draw.
_RATES = ("dangerous_undetected", "dangerous_detected", "safe")
#: A vote's common-cause fractions, by kind, and with them the
#: switch-over's efficiency, which a 1oo2D vote alone has.
_BETAS = ("beta", "beta_detected", "beta_safe")
_FRACTIONS = _BETAS + ("switching_efficiency",)


def _no_lever(key, name: str, found: List[tuple]) -> ValueError:
    """The error for a lever the function does not have, with the closest
    name if one is close."""
    from repyability.rbd.rbd import _close_name

    names = [n for k, n in found if k == key]
    if names:
        close = _close_name(name, names)
        hint = "" if close is None else f" Did you mean {close!r}?"
        return ValueError(
            f"{key!r} has no lever {name!r}.{hint} Its levers are: {names}."
        )
    keys = list(dict.fromkeys(k for k, _ in found))
    close = _close_name(key, keys)
    hint = "" if close is None else f" Did you mean {close!r}?"
    return ValueError(
        f"{key!r} has no levers: it is no channel, channels sharing a "
        f"cause or vote.{hint} The keys with levers are: {keys}."
    )


#: The results ``measure_uncertainty`` draws.
_MEASURES = ("pfd_avg", "pfh", "pfh_undetected", "spurious_trip_rate")
#: A channel's fields, as saved.
_FIELDS = tuple(field.name for field in dataclasses.fields(SafetyChannel))


def _value_to_dict(value):
    """A channel's field as saved: a number, ``"instant"`` or None as it
    is, a model in its saved form."""
    from repyability.rbd.serialisation import serialise_model

    if value is None or isinstance(value, str) or is_number(value):
        return value
    return {"model": serialise_model(value)}


def _channel_to_dict(channel: SafetyChannel) -> dict:
    return {
        field: _value_to_dict(getattr(channel, field)) for field in _FIELDS
    }


def _channel_from_dict(saved: dict) -> SafetyChannel:
    from repyability.rbd.serialisation import deserialise_model

    return SafetyChannel(
        **{
            field: (
                deserialise_model(value["model"])
                if isinstance(value, dict)
                else value
            )
            for field, value in saved.items()
            if field in _FIELDS
        }
    )


def _revealed(rate: float, channel: SafetyChannel):
    """The channel's failures of one kind, revealed as they happen, as a
    component: one that never fails where the rate is 0."""
    import surpyval as surv

    if rate == 0.0:
        return PerfectReliability
    return {
        "reliability": surv.Exponential.from_params([rate]),
        "repairability": channel._repairs()[0][0],
    }


def _simplified_1oo2d(
    stage: _Stage,
    channel: SafetyChannel,
    undetected: float,
    interval: float,
    mttr: float,
    mrt: float,
) -> SimplifiedSafetyFormulas:
    """IEC 61508-6 Annex B's formulas for a 1oo2D vote (B.3.2.2.4 and
    B.3.3.2.4), and its rare-event spurious-trip rate."""
    detected = float(channel.dangerous_detected)
    safe_detected = channel._safe_detected()
    acted_on = float(stage.switching_efficiency or 0.0)
    found = detected + safe_detected
    t_ce = t_ge = 0.0
    if undetected + found > 0.0:
        t_ce = (undetected * (interval / 2.0 + mrt) + found * mttr) / (
            undetected + found
        )
        t_ge = interval / 3.0 + mrt
    own = (1.0 - stage.beta) * undetected
    out = own + (1.0 - stage.beta_detected) * detected + safe_detected
    missed = 2.0 * (1.0 - acted_on) * detected
    shared = stage.beta * undetected
    one = (1.0 - stage.beta_detected) * acted_on * detected
    one += (1.0 - stage.beta_safe) * safe_detected
    return SimplifiedSafetyFormulas(
        pfd_avg=(
            2.0 * own * out * t_ce * t_ge
            + missed * t_ce
            + shared * (interval / 2.0 + mrt)
        ),
        pfh=2.0 * own * out * t_ce + missed + shared,
        spurious_trip_rate=(
            2.0 * (float(channel.safe) - safe_detected)
            + 2.0 * one**2 * mttr
            + stage.beta_detected * acted_on * detected
            + stage.beta_safe * safe_detected
        ),
        down_times=(t_ce, t_ge),
    )


def _worst(reason: str, *parts: AnalysisRoute) -> AnalysisRoute:
    """The route of a result made of ``parts``: the first refusal among
    them, or the least exact of their routes."""
    for part in parts:
        if part.route == routes.REFUSED:
            return part
    order = (routes.EXACT, routes.NUMERICAL, routes.SIMULATED)
    worst = max(parts, key=lambda part: order.index(part.route))
    return AnalysisRoute(worst.route, f"{reason} {worst.reason}", worst.nodes)
