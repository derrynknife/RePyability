"""A demand on a system's capacity that varies over time, as steps: the
``demand`` of ``RepairableRBD.delivery`` (UC-172 of the maintenance
README)."""

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from repyability.utils import checks


class DemandSchedule:
    """A demand on a system's capacity that varies over time, in steps:
    ``demands[k]`` from ``times[k]`` until ``times[k + 1]``.

    With a ``period`` the steps repeat, a day's or a week's demand: the
    last one lasts to the period's end, and the first starts again there.
    Without one the last stays for good. Plain data, on the diagram's
    clock (its models' unit of time, from 0), as a component's tasks and
    the crews' hours are, so a demand and the maintenance planned around
    it keep step.

    Parameters
    ----------
    times : array_like
        Where each step starts: increasing, the first 0, and with a
        ``period`` all before its end.
    demands : array_like
        The demand in each step, in the capacities' unit: a finite number
        of at least 0 for each of ``times``, one of them above 0.
    period : float, optional
        How long the steps last before they repeat, by default None: they
        do not.

    Raises
    ------
    ValueError
        If the times, the demands or the period are not as described.

    Examples
    --------
    A water works that is asked for 60 at night and 140 from six in the
    morning to ten at night, in hours:

    >>> from repyability import DemandSchedule
    >>> day = DemandSchedule([0.0, 6.0, 22.0], [60.0, 140.0, 60.0], 24.0)
    >>> day.demand_at([3.0, 12.0, 23.0, 30.0]).tolist()
    [60.0, 140.0, 60.0, 140.0]
    >>> round(day.mean, 2)
    113.33
    >>> DemandSchedule.from_dict(day.to_dict()) == day
    True
    """

    def __init__(self, times, demands, period: Optional[float] = None):
        if callable(times) or callable(demands):
            raise TypeError(
                "A DemandSchedule is steps of plain numbers, so that an "
                "analysis can be saved and made again: give the times the "
                "demand changes and what is asked for from each, "
                "DemandSchedule(times, demands, period)."
            )
        starts = checks.real_array(times, "times").ravel().astype(float)
        wanted = checks.real_array(demands, "demands").ravel().astype(float)
        if not (
            starts.size
            and starts[0] == 0.0
            and np.all(np.isfinite(starts))
            and np.all(np.diff(starts) > 0.0)
        ):
            raise ValueError(
                "A DemandSchedule's times are where its steps start: "
                f"increasing, the first 0; got {times!r}."
            )
        if wanted.shape != starts.shape or not (
            np.all(np.isfinite(wanted))
            and np.all(wanted >= 0.0)
            and np.any(wanted > 0.0)
        ):
            raise ValueError(
                "A DemandSchedule's demands are what is asked for in each "
                "step: a finite number of at least 0 for each of its "
                f"{starts.size} times, one of them above 0; got {demands!r}."
            )
        if period is not None:
            length = checks.number_or_nan(period)
            if not (math.isfinite(length) and length > starts[-1]):
                raise ValueError(
                    "A DemandSchedule's period is how long its steps last "
                    "before they repeat: a finite number past the start of "
                    f"the last one, {starts[-1]!r}; got {period!r}."
                )
            period = float(length)
        self._times = starts
        self._demands = wanted
        self._period = period

    @property
    def times(self) -> Tuple[float, ...]:
        """Where each step starts."""
        return tuple(self._times.tolist())

    @property
    def demands(self) -> Tuple[float, ...]:
        """The demand in each step."""
        return tuple(self._demands.tolist())

    @property
    def period(self) -> Optional[float]:
        """How long the steps last before they repeat (None: they do
        not)."""
        return self._period

    @property
    def mean(self) -> float:
        """The demand on average in the long run: over a period, or the
        last demand, which stays, without one."""
        levels, shares = self._shares()
        return float(levels @ shares)

    def demand_at(self, t) -> np.ndarray:
        """The demand at times ``t`` (each step's from its start).

        Parameters
        ----------
        t : array_like
            Times, at least 0.

        Returns
        -------
        numpy.ndarray
            The demand at each: what
            [`CapacityDistribution.meets`][repyability.CapacityDistribution.meets]
            takes for a capacity at the same times.
        """
        x = checks.nonnegative_times(t)
        begun = self._cycles(x)
        since = np.ravel(x)[:, None] >= np.ravel(begun)[:, None] + self._times
        return self._demands[since.sum(axis=1) - 1].reshape(np.shape(x))

    def steps(self, stop: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The steps that start before ``stop``.

        Parameters
        ----------
        stop : float
            Where the steps are cut: the end of the window.

        Returns
        -------
        tuple
            The steps' starts, ends (the last ``stop``) and demands, as
            arrays.
        """
        starts, demands = self._times, self._demands
        if self._period is not None:
            cycles = np.arange(math.ceil(stop / self._period) + 1)
            starts = np.add.outer(cycles * self._period, starts).ravel()
            demands = np.tile(demands, cycles.size)
        keep = starts < stop
        starts = starts[keep]
        return starts, np.append(starts[1:], stop), demands[keep]

    def _cycles(self, x: np.ndarray) -> np.ndarray:
        """When the period each of the times ``x`` is in began, as
        ``steps`` has it (0 with no period)."""
        if self._period is None:
            return np.zeros(np.shape(x))
        # (The quotient can round past a period's start, or short of it.)
        k = np.floor(x / self._period)
        k = np.where(k * self._period > x, k - 1.0, k)
        k = np.where((k + 1.0) * self._period <= x, k + 1.0, k)
        return k * self._period

    def _shares(self) -> Tuple[np.ndarray, np.ndarray]:
        """The demands there are, each once, and the share of the time at
        each in the long run."""
        if self._period is None:
            return self._demands[-1:], np.ones(1)
        levels, place = np.unique(self._demands, return_inverse=True)
        lengths = np.diff(self._times, append=self._period)
        return levels, np.bincount(place, lengths) / self._period

    def to_dict(self) -> Dict[str, Any]:
        """The schedule as plain data, for ``json.dumps``.

        Returns
        -------
        dict
            ``{"times": [...], "demands": [...], "period": ...}``.
        """
        return {
            "times": list(self.times),
            "demands": list(self.demands),
            "period": self._period,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DemandSchedule":
        """The schedule ``to_dict`` gave.

        Parameters
        ----------
        data : dict
            ``{"times": [...], "demands": [...], "period": ...}``.

        Returns
        -------
        DemandSchedule
        """
        return cls(data["times"], data["demands"], data.get("period"))

    def __eq__(self, other) -> bool:
        if not isinstance(other, DemandSchedule):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash((self.times, self.demands, self._period))

    def __repr__(self) -> str:
        return (
            f"DemandSchedule(times={list(self.times)}, "
            f"demands={list(self.demands)}, period={self._period})"
        )


def demand_of(demand) -> DemandSchedule:
    """A method's ``demand`` as a schedule: a number is one that never
    changes."""
    if isinstance(demand, DemandSchedule):
        return demand
    number = checks.number_or_nan(demand)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(
            "demand must be a positive, finite number, in the capacities' "
            "unit, or a DemandSchedule of steps for one that varies over "
            f"time; got {demand!r}."
        )
    return DemandSchedule([0.0], [number])
