"""Repairable-component economics across the repair-effectiveness spectrum.

A repaired unit is restored to service, but *how much* a repair rejuvenates it
varies. ``Repairable`` prices the classic repair-vs-renew trade-off for a unit
whose repairs are anything from worthless to partial:

- **Minimal repair** ("as bad as old") — a repair returns the unit to service
  but removes none of its accumulated age, so failures recur with rising
  frequency. This is a recurrent-event process with cumulative intensity
  ``Lambda(t) = E[N(t)]`` (the expected number of failures by age ``t``),
  available analytically from a surpyval recurrence model as ``model.cif(t)``
  (e.g. Crow-AMSAA / NHPP, Duane, HPP).
- **Imperfect repair** (generalized renewal / Kijima virtual-age) — each repair
  rejuvenates the unit *partially* (a restoration factor ``0 < q < 1``), so
  failures still accelerate, but more slowly than under minimal repair.
  ``E[N(t)]`` has no closed form here and is worked out numerically, by a
  surpyval renewal model (``GeneralizedRenewal``, say) as ``model.mcf(t)``,
  or estimated by (seeded) simulation where a number of histories is given.

Minimal repair is the ``q = 1`` edge of imperfect repair; perfect repair
(``q = 0``, a full renewal each time) is the ``NonRepairable`` boundary.
Whichever the unit is, each repair costs ``cr`` while an *overhaul /
replacement* costs ``co`` (> ``cr``) and renews the unit to as-new. Renewing
every ``t`` time units makes each cycle a renewal cycle costing
``cr * E[N(t)] + co``, so the long-run cost rate is::

    g(t) = (cr * E[N(t)] + co) / t

Minimising ``g`` gives the optimal overhaul/replacement interval (the
Barlow-Hunter policy). A finite optimum exists only when the unit wears out
(``E[N(t)]`` growing super-linearly); otherwise repairs never become frequent
enough for renewal to pay and the optimal interval is infinite (reported as
``inf`` for an analytic model; the search for any other is bounded by a horizon
and returns the horizon instead).

``Repairable`` also prices a *failure-limit* policy: repair the first
``n - 1`` failures and replace the unit at the ``n``-th, with long-run cost
rate ``(cr * (n - 1) + co) / E[T_n]``, where ``E[T_n]``, the expected time to
the ``n``-th failure, is exact for an analytic (minimal-repair) model (in
closed form for a power law, as ``minimal_repair_time_to_nth_failure``
gives it, and by quadrature for any other ``cif``, such as Cox-Lewis's) and
simulated for an imperfect-repair model.

Contrast with ``NonRepairable``, which models renewal *by replacement* ("as
good as new") and the age-replacement policy. RBD components are assumed to
renew on repair, so a repairable unit modelled here is not a valid RBD node
model — ``Repairable`` is a standalone component-level tool.
"""

import warnings
from functools import cached_property
from typing import Any, Optional, Union

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from repyability.maintenance import (
    FailureLimitPolicy,
    MaintenancePolicy,
    OverhaulReplacePolicy,
    _cycles,
)
from repyability.rbd._model_utils import MODEL_ERRORS, failure_time_scale
from repyability.rbd._processes import (
    is_poisson_process,
    is_renewal_process,
    is_surpyval_model,
)
from repyability.rbd.routes import AnalysisRoutes, Refused
from repyability.utils.deprecation import refuse_removed_names
from repyability.utils.own_models import owns_models
from repyability.utils.wrappers import numpy_seed, outside_level

# Simulation draws used to estimate E[N(t)] where it can only be simulated, and
# E[T_n] for an imperfect-repair model. Ignored for analytic (``cif``) models.
_DEFAULT_N_SIMULATIONS = 1000

# Default largest failure count searched by the replace-at-N-th-failure policy.
_DEFAULT_MAX_FAILURES = 30


def _samples(mc_samples: Optional[int]) -> int:
    """The number of simulations: ``mc_samples``, or the default."""
    return _DEFAULT_N_SIMULATIONS if mc_samples is None else int(mc_samples)


def minimal_repair_time_to_nth_failure(
    alpha: float, beta: float, n: int
) -> float:
    """Expected time to the ``n``-th failure under power-law minimal repair.

    For a minimal-repair process with expected number of failures
    ``E[N(t)] = (t / alpha) ** beta`` (a Weibull(``alpha``, ``beta``) unit
    repaired "as bad as old": surpyval's
    ``CrowAMSAA.from_params([alpha, beta])``, or a ``GeneralizedRenewal``
    with that Weibull baseline and ``q = 1``), the ``n``-th failure time
    is ``alpha * S ** (1 / beta)`` with ``S ~ Gamma(n, 1)``, so
    ``E[T_n] = alpha * Gamma(n + 1 / beta) / Gamma(n)``.

    The closed form is exact and cheap: use it for minimal repair in place
    of the simulated
    [`Repairable.expected_time_to_nth_failure`]
    [repyability.Repairable.expected_time_to_nth_failure] (which needs an
    imperfect-repair model), or to check that estimate at ``q = 1``.
    ``n = 1`` gives the Weibull mean, ``alpha * Gamma(1 + 1 / beta)``.

    Parameters
    ----------
    alpha : float
        Scale of the power law (the Weibull baseline's scale), in time
        units.
    beta : float
        Shape of the power law (the Weibull baseline's shape).
    n : int
        The failure number, 1 for the first failure.

    Returns
    -------
    float
        The expected time to the ``n``-th failure, in the units of
        ``alpha``.

    Raises
    ------
    ValueError
        If ``n < 1``.

    Examples
    --------
    >>> from repyability import minimal_repair_time_to_nth_failure
    >>> round(minimal_repair_time_to_nth_failure(100.0, 2.0, 1), 2)
    88.62
    >>> round(minimal_repair_time_to_nth_failure(100.0, 2.0, 3), 2)
    166.17
    """
    if n < 1:
        raise ValueError("n must be a positive integer.")
    return float(alpha * np.exp(gammaln(n + 1.0 / beta) - gammaln(n)))


# Default search horizon for imperfect repair's optimum, as a multiple of the
# baseline mean-time-to-first-failure. Imperfect repair pushes the optimal
# renewal interval to several times that mean; following it much farther is
# slow (and a simulation numerically unstable, as the virtual-age process
# asymptotes), so the horizon is bounded and exposed as ``max_interval``.
_DEFAULT_HORIZON_MULTIPLE = 15.0

# How many times the overhaul search may halve its horizon to stay within
# what surpyval can resolve (see Repairable._optimise_simulated).
_MAX_HORIZON_HALVINGS = 12

# The ages either side of the best are near enough to it, for its minimum to be
# read off a curve through them, where they cost no more than this share more.
_NEAR_THE_BEST = 1e-3


def _cut_short(caught: warnings.WarningMessage) -> bool:
    """Whether a caught warning says surpyval ended simulated sequences
    before the horizon (they stalled, or reached ``max_events``), leaving
    ``E[N(t)]`` underestimated beyond that point."""
    message = str(caught.message)
    return (
        "near-zero interarrival time" in message
        or "reached max_events" in message
    )


_TAKES = (
    "Repairable takes a surpyval Poisson process (HPP, CrowAMSAA, Duane "
    "or CoxLewis), whose cif(t) is the expected number of failures by "
    "age t, or a surpyval renewal process (GeneralizedRenewal, "
    "GeneralizedOneRenewal, ARA or ARI), whose mcf is that number; or a "
    "model of your own with cif(t) or mcf(t, items=..., random_state=...)"
)


def _check_surpyval_model(model) -> None:
    """Refuse a surpyval model whose ``cif`` or ``mcf`` is not the
    expected number of failures by an age of one unit repaired and never
    scrapped, which is what ``Repairable`` prices."""
    from surpyval.recurrent import JointFrailtyModel

    if is_poisson_process(model) or is_renewal_process(model):
        return
    name = type(model).__name__
    if isinstance(model, JointFrailtyModel):
        raise ValueError(
            f"model is a surpyval {name}, which also models the unit being "
            "scrapped; its cif counts the repairs as if it never were, and "
            "Repairable does not price scrapping, so it would overstate "
            "the repairs. RepairOrReplace prices a joint frailty model: "
            f"repairs, write-offs and each unit's frailty. {_TAKES}."
        )
    raise ValueError(
        f"model is a surpyval {name}, whose cif or mcf is not the "
        "expected number of failures by an age of one unit (it needs "
        "covariates or a cause, leaves out an event, or is an estimate "
        f"from data). {_TAKES}."
    )


@owns_models
@refuse_removed_names
class Repairable:
    """Repairable component with optimal overhaul and failure-limit policies.

    Prices the repair-versus-renew trade-off for a unit whose repairs are
    minimal ("as bad as old") or imperfect (partial rejuvenation). Each
    failure is repaired at cost ``cr``; an overhaul/replacement costs
    ``co > cr`` and renews the unit to as good as new. Two policies are
    optimised:

    - periodic overhaul: renew every ``t`` time units, with long-run cost
      rate ``g(t) = (cr * E[N(t)] + co) / t`` (the Barlow-Hunter policy),
      where ``E[N(t)]`` is the expected number of failures by age ``t``;
      see ``optimal_overhaul_policy()``;
    - failure limit: repair the first ``n - 1`` failures and replace at
      the ``n``-th, with cost rate ``(cr * (n - 1) + co) / E[T_n]``, where
      ``E[T_n]`` is the expected time to the ``n``-th failure; see
      ``optimal_failure_limit_policy()`` (exact for an analytic model).

    Repairs and overhauls take no time and costs are per event, so cost
    rates are per unit of the model's time. Set the costs with
    ``set_repair_and_overhaul_costs()`` before any cost calculation.

    This is a standalone component-level tool, not an RBD node model: RBD
    components are assumed to renew on repair, as a
    [`NonRepairable`][repyability.NonRepairable] does.

    Parameters
    ----------
    model : object
        A recurrent-event model exposing ``E[N(t)]`` as either:

        - ``cif(t)``: an analytic cumulative intensity (minimal repair),
          e.g. a surpyval ``CrowAMSAA`` or ``Duane`` model (fitted, or
          built with ``from_params``) or a fitted ``HPP``; or
        - ``mcf(t, items=..., random_state=...)``: a mean cumulative
          function (imperfect repair). A surpyval renewal model's
          (``GeneralizedRenewal``, Kijima I or II, ``ARA``, ``ARI`` or
          ``GeneralizedOneRenewal``, fitted or built with ``from_params``)
          is worked out, to about 1e-6 of itself, unless a number of
          histories (``mc_samples``) asks for a simulation; a model of
          your own is always asked for a simulated one.

        If both are present ``cif`` is used (analytic, exact). For any
        model but an analytic one the failure-count methods
        (``expected_time_to_nth_failure()`` and the failure-limit policy)
        call the model's ``count_terminated_simulation``, which surpyval's
        renewal models provide; for an analytic one they are exact.

    Attributes
    ----------
    model : object
        The recurrent-event model given.

    Raises
    ------
    ValueError
        If ``model`` exposes neither ``cif`` nor ``mcf``, or is a surpyval
        model other than a Poisson process (``HPP``, ``CrowAMSAA``,
        ``Duane``, ``CoxLewis``) or a renewal process
        (``GeneralizedRenewal``, ``GeneralizedOneRenewal``, ``ARA``,
        ``ARI``): one whose ``cif`` needs covariates or a cause, or, as a
        ``JointFrailtyModel``'s does, leaves out the unit being scrapped,
        is not the expected number of failures it prices.

    Examples
    --------
    Minimal repair with a power-law (Crow-AMSAA) intensity, where
    ``E[N(t)] = (t / 100) ** 1.5`` is exact:

    >>> from surpyval.recurrent import CrowAMSAA
    >>> from repyability import Repairable
    >>> unit = Repairable(CrowAMSAA.from_params([100.0, 1.5]))
    >>> unit.set_repair_and_overhaul_costs(cr=10.0, co=1000.0)
    >>> policy = unit.optimal_overhaul_policy()
    >>> round(policy.interval, 1), round(policy.cost_rate, 4)
    (3420.0, 0.8772)

    Imperfect repair (Kijima I with restoration factor ``q = 0.5``) has no
    closed-form ``E[N(t)]``, but it can be worked out:

    >>> import surpyval as surv
    >>> from surpyval.recurrent import GeneralizedRenewal
    >>> grp = GeneralizedRenewal.from_params(
    ...     [100.0, 2.0], 0.5, kijima="i", dist=surv.Weibull
    ... )
    >>> unit = Repairable(grp)
    >>> unit.set_repair_and_overhaul_costs(cr=1.0, co=5.0)
    >>> policy = unit.optimal_overhaul_policy()
    >>> round(policy.interval, 1), round(policy.cost_rate, 5)
    (327.9, 0.03559)
    """

    def __init__(self, model):
        if is_surpyval_model(model):
            _check_surpyval_model(model)
        self._analytic = hasattr(model, "cif")
        if not (self._analytic or hasattr(model, "mcf")):
            raise ValueError(
                "model must expose cif() (analytic cumulative intensity, e.g. "
                "a surpyval recurrence model such as CrowAMSAA) or mcf() (a "
                "mean cumulative function, e.g. a fitted GeneralizedRenewal)"
            )
        self.model = model

    @property
    def is_simulated(self) -> bool:
        """Whether ``E[N(t)]`` can only be estimated by simulation.

        ``False`` for an analytic ``cif`` model, and for a surpyval renewal
        model (imperfect repair) of a life that may end at any time, which
        is simulated only where a number of histories (``mc_samples``) is
        given; ``True`` for any other.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> from repyability import Repairable
        >>> Repairable(CrowAMSAA.from_params([100.0, 1.5])).is_simulated
        False
        """
        return not (self._analytic or self._works_out)

    @cached_property
    def _works_out(self) -> bool:
        """Whether the model is a surpyval renewal process that works its
        ``E[N(t)]`` out (it does not for a life of set times, say)."""
        if not is_renewal_process(self.model):
            return False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self.model.mcf(1e-3 * self._timescale(), method="exact")
            except ValueError:
                return False
        return True

    def _runs(self, mc_samples: Optional[int]) -> Optional[int]:
        """How many histories ``E[N(t)]`` is simulated with; None where it
        is worked out."""
        if self._analytic or (mc_samples is None and self._works_out):
            return None
        return _samples(mc_samples)

    def analysis_routes(self) -> AnalysisRoutes:
        """How each analysis of this unit is worked out, found without
        running it: exactly, numerically, by simulation, or not at all.

        It depends on the failure process (minimal repair's expected
        failures are known; imperfect repair's are worked out numerically,
        but the times to them are simulated) and on the costs. A refusal's
        reason is the message the method raises.

        Returns
        -------
        AnalysisRoutes
            An [`AnalysisRoute`][repyability.AnalysisRoute] for each public
            analysis, by method name.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> from repyability import Repairable
        >>> unit = Repairable(CrowAMSAA.from_params([100.0, 1.5]))
        >>> routes = unit.analysis_routes()
        >>> routes["expected_time_to_nth_failure"].route
        'exact'
        >>> routes["cost_rate"].route  # no costs are set
        'refused'
        """
        from repyability.maintenance._part_routes import unit_routes

        return unit_routes(self)

    def set_repair_and_overhaul_costs(self, cr: float, co: float) -> None:
        """Set the repair cost ``cr`` and overhaul/replacement cost ``co``.

        Required before any cost or policy calculation. The costs are
        stored as the ``cr`` and ``co`` attributes.

        Parameters
        ----------
        cr : float
            Cost of each (minimal or imperfect) repair. Must be positive.
        co : float
            Cost of an overhaul/replacement, which renews the unit. Must
            exceed ``cr``: otherwise one would simply renew at every
            failure.

        Raises
        ------
        ValueError
            If a cost is not finite, or if ``cr <= 0`` or ``cr >= co``.
        """
        if not (np.isfinite(cr) and np.isfinite(co)):
            raise ValueError(f"costs must be finite, got cr={cr}, co={co}.")
        if cr <= 0:
            raise ValueError("repair cost, cr, must be positive.")
        if cr >= co:
            raise ValueError(
                "repair cost, cr, must be less than overhaul cost, co."
            )
        self.cr = cr
        self.co = co

    def _require_costs(self) -> None:
        if not hasattr(self, "cr"):
            raise Refused(
                "costs not set: call set_repair_and_overhaul_costs(cr, co) "
                "first"
            )

    def _expected_failures(
        self, t, seed: Optional[int], n_simulations: Optional[int]
    ) -> np.ndarray:
        """E[N(t)], the expected number of failures by age ``t``.

        Analytic via ``cif`` for intensity models; via ``mcf`` for
        imperfect-repair (renewal) models, worked out where
        ``n_simulations`` is None and a seeded simulation estimate
        otherwise.
        """
        if self._analytic:
            return np.asarray(self.model.cif(t), dtype=float)
        if n_simulations is not None:
            return np.asarray(
                self.model.mcf(t, items=n_simulations, random_state=seed),
                dtype=float,
            )
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                failures = np.asarray(
                    self.model.mcf(t, method="exact"), dtype=float
                )
        except ValueError:
            raise NotImplementedError(
                "The expected number of failures by "
                f"{float(np.max(t)):.6g} is not worked out for this model: "
                "the time is too long for it, or its lifetime changes too "
                "fast. Ask for a shorter time, or give mc_samples= to "
                "simulate it."
            ) from None
        for warning in caught:
            warnings.warn(
                str(warning.message),
                warning.category,
                stacklevel=outside_level(),
            )
        return failures

    def _expected_failures_scalar(self, t: float) -> float:
        """``E[N(t)]`` of an analytic model at one age."""
        return float(np.ravel(self._expected_failures(t, None, None))[0])

    def cost(
        self,
        t,
        seed: Optional[int] = None,
        mc_samples: Optional[int] = None,
    ) -> Union[float, np.ndarray]:
        """Expected cost of one overhaul/replacement cycle of length ``t``.

        ``cr * E[N(t)] + co``: the repairs expected before the overhaul at
        age ``t``, plus the overhaul itself.

        Parameters
        ----------
        t : float or array_like
            The cycle length(s), in the model's time units.
        seed : int, optional
            Seed for a simulation of ``E[N(t)]`` (ignored where it is
            worked out). ``None`` (the default) draws from numpy's global
            RNG.
        mc_samples : int, optional
            Simulate ``E[N(t)]``, with this many histories, rather than
            work it out (ignored for an analytic model). A model that can
            only be simulated (``is_simulated``) takes 1000 by default.

        Returns
        -------
        float or numpy.ndarray
            The expected cycle cost: a float for a scalar ``t``, an array
            for an array ``t``.

        Raises
        ------
        ValueError
            If the costs have not been set.
        NotImplementedError
            If ``E[N(t)]`` is not worked out so far (a time too long for an
            imperfect-repair model): give ``mc_samples``.

        Examples
        --------
        With ``E[N(250)] = (250 / 100) ** 1.5 = 3.95`` expected repairs:

        >>> from surpyval.recurrent import CrowAMSAA
        >>> from repyability import Repairable
        >>> unit = Repairable(CrowAMSAA.from_params([100.0, 1.5]))
        >>> unit.set_repair_and_overhaul_costs(cr=10.0, co=1000.0)
        >>> round(unit.cost(250.0), 2)
        1039.53
        """
        n_simulations = self._runs(mc_samples)

        self._require_costs()
        scalar_in = np.ndim(t) == 0
        tt = np.atleast_1d(np.asarray(t, dtype=float))
        lam = self._expected_failures(tt, seed, n_simulations)
        out = self.cr * lam + self.co
        return out.item() if scalar_in else out

    def cost_rate(
        self,
        t,
        seed: Optional[int] = None,
        mc_samples: Optional[int] = None,
    ) -> Union[float, np.ndarray]:
        """Long-run cost per unit time when overhauling every ``t``.

        ``g(t) = (cr * E[N(t)] + co) / t``, the cost of one cycle over its
        length (renewal-reward); ``t = 0`` gives ``inf``. This is the cost
        rate the overhaul policy minimises.

        Where it is simulated, a single simulation, run to the largest
        ``t``, serves every age in the call, so pass all the ages to be
        compared in one call: with a fixed ``seed``, the estimate at an age
        depends on the largest age requested.

        Parameters
        ----------
        t : float or array_like
            The overhaul interval(s), in the model's time units.
        seed : int, optional
            Seed for a simulation of ``E[N(t)]`` (ignored where it is
            worked out). ``None`` (the default) draws from numpy's global
            RNG.
        mc_samples : int, optional
            Simulate ``E[N(t)]``, with this many histories, rather than
            work it out (ignored for an analytic model). A model that can
            only be simulated (``is_simulated``) takes 1000 by default.

        Returns
        -------
        float or numpy.ndarray
            The cost rate: a float for a scalar ``t``, an array for an
            array ``t``.

        Raises
        ------
        ValueError
            If the costs have not been set.
        NotImplementedError
            As for ``cost()``.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> from repyability import Repairable
        >>> unit = Repairable(CrowAMSAA.from_params([100.0, 1.5]))
        >>> unit.set_repair_and_overhaul_costs(cr=10.0, co=1000.0)
        >>> round(unit.cost_rate(250.0), 4)
        4.1581
        >>> [round(float(g), 4) for g in unit.cost_rate([1000.0, 3420.0])]
        [1.3162, 0.8772]
        """
        n_simulations = self._runs(mc_samples)

        self._require_costs()
        scalar_in = np.ndim(t) == 0
        tt = np.atleast_1d(np.asarray(t, dtype=float))
        lam = self._expected_failures(tt, seed, n_simulations)
        with np.errstate(divide="ignore"):
            out = (self.cr * lam + self.co) / tt
        return out.item() if scalar_in else out

    def _optimise_analytic(self) -> tuple[float, float]:
        """Analytic optimum for an intensity (``cif``) model; the interval is
        ``inf`` (with the limiting repair-only cost rate) when overhauls never
        pay."""

        enf = self._expected_failures_scalar

        def g(t: float) -> float:
            return (self.cr * enf(t) + self.co) / t

        # At a finite optimum the cumulative repair spend is comparable to the
        # overhaul cost (for a power law, Lambda(t*) = co/(cr*(b-1))), so first
        # bracket the age where Lambda(t) reaches co/cr and centre the search
        # grid on that scale.
        target = self.co / self.cr
        t_scale = 1.0
        if enf(t_scale) < target:
            for _ in range(300):
                t_scale *= 2.0
                if enf(t_scale) >= target:
                    break
        else:
            for _ in range(300):
                if enf(t_scale / 2.0) < target:
                    break
                t_scale /= 2.0

        for _ in range(6):
            grid = t_scale * np.logspace(-4.0, 4.0, 1601)
            gr = np.asarray(self.cost_rate(grid))
            i = int(np.argmin(gr))
            if i == len(grid) - 1:
                # Minimum at the right edge: overhauling later keeps getting
                # cheaper. If Lambda is not growing super-linearly out here, it
                # never stops getting cheaper (no wear-out) — never overhaul.
                big_t = float(grid[-1])
                lam_t = enf(big_t)
                lam_2t = enf(2.0 * big_t)
                if lam_t <= 0.0 or (
                    np.log(lam_2t / lam_t) / np.log(2.0) <= 1.0 + 1e-9
                ):
                    return float(np.inf), g(big_t)
                t_scale *= 1e4  # genuine wear-out; optimum is further out
                continue
            if i == 0:
                t_scale *= 1e-4
                continue
            res = minimize_scalar(
                g,
                bounds=(float(grid[i - 1]), float(grid[i + 1])),
                method="bounded",
            )
            t_star = float(res.x)
            return t_star, g(t_star)
        # Search saturated (pathological model): best point found.
        t_star = float(grid[i])
        return t_star, g(t_star)

    def _timescale(self) -> float:
        """A characteristic time for the failure process, used to centre the
        search grid without repeated simulation.

        The baseline mean-time-to-first-failure sets the scale (the optimal
        renewal interval is a small multiple of it); for a baseline some of
        whose units never fail, a typical time of those that fail. Falls
        back to 1.0 if the model does not expose such a baseline.
        """
        baseline: Any = getattr(self.model, "model", None)
        scale = np.nan
        try:
            if hasattr(baseline, "mean"):
                scale = failure_time_scale(baseline)
            elif hasattr(baseline, "next_failure_mean"):
                # (An intensity, as an ARI model's.)
                scale = np.ravel(baseline.next_failure_mean(0.0))[0]
                if not np.isfinite(scale):
                    fail = 1.0 - np.ravel(baseline.next_failure_none(0.0))[0]
                    scale = np.ravel(
                        baseline.next_failure_qf(0.5 * fail, 0.0)
                    )[0]
        except MODEL_ERRORS:
            pass
        return float(scale) if np.isfinite(scale) and scale > 0.0 else 1.0

    def _resolvable_age(self) -> Optional[float]:
        """An age up to which surpyval's simulator resolves every failure.

        The simulator draws the next failure from the baseline survival at
        the unit's virtual age, and stalls once that survival nears double
        precision (about 1e-16). Kijima I or II repair with ``q <= 1`` never
        takes the virtual age past the real age, so up to the baseline's
        ``1 - 1e-10`` quantile a stall is practically impossible. ``None`` if
        the model has no baseline quantile function.
        """
        baseline = getattr(self.model, "model", None)
        if baseline is None or not hasattr(baseline, "qf"):
            return None
        try:
            age = float(np.ravel(baseline.qf(1.0 - 1e-10))[0])
        except MODEL_ERRORS:
            return None
        return age if np.isfinite(age) and age > 0.0 else None

    def _optimise_simulated(
        self,
        seed: Optional[int],
        n_simulations: int,
        max_interval: Optional[float],
    ) -> tuple[float, float]:
        """Grid optimum for a simulation-backed (imperfect-repair) model.

        The cost of a seeded ``mcf`` call scales with the sample size and the
        horizon, not the number of grid points, and a single seeded ``mcf``
        call over a grid is self-consistent (monotone), so this uses **one**
        ``mcf`` evaluation over a log grid up to the horizon and takes the
        minimum of the (unimodal) cost rate ``(cr*E[N(t)] + co)/t``.

        The horizon is ``max_interval``, shortened to what the simulator can
        resolve: close to minimal repair the virtual age reaches ages where
        the baseline survival underflows, surpyval ends those sequences early
        (and warns), and the estimated ``E[N(t)]`` stops growing, which would
        drag the "optimum" to the horizon. So while the simulation is cut
        short, the horizon is halved, but not below ``_resolvable_age``. An
        optimum on the horizon warns that the cost rate is still falling
        there.
        """
        with numpy_seed(seed):
            start = self._search_to(max_interval)
            floor = self._resolvable_age()
            horizon = start
            for attempt in range(_MAX_HORIZON_HALVINGS + 1):
                grid = horizon * np.logspace(-2.5, 0.0, 250)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    rates = np.asarray(
                        self.cost_rate(
                            grid, seed=seed, mc_samples=n_simulations
                        )
                    )
                if (
                    not any(_cut_short(w) for w in caught)
                    or attempt == _MAX_HORIZON_HALVINGS
                    or (floor is not None and horizon <= floor)
                ):
                    break
                horizon = horizon / 2.0
                if floor is not None:
                    horizon = max(horizon, floor)
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        i = int(np.nanargmin(rates))
        if i == len(grid) - 1:
            self._warn_still_falling(horizon, start)
        return float(grid[i]), float(rates[i])

    def _search_to(self, max_interval: Optional[float]) -> float:
        """How far a search for the best interval looks."""
        if max_interval is not None:
            return float(max_interval)
        return _DEFAULT_HORIZON_MULTIPLE * self._timescale()

    @staticmethod
    def _warn_still_falling(horizon: float, asked: float) -> None:
        """Warns that the best interval found is the last looked at."""
        if horizon < asked:
            reason = (
                f"({horizon:.6g}), shortened from {asked:.6g} to what can "
                "be resolved for this model: the optimum lies beyond it, "
                "or overhauls never pay, and the search cannot tell which"
            )
        else:
            reason = (
                f"({horizon:.6g}): the optimum lies beyond it, or "
                "overhauls never pay. Raise max_interval to search further"
            )
        warnings.warn(
            "The cost rate is still falling at the search horizon "
            f"{reason}; the horizon is returned.",
            stacklevel=outside_level(),
        )

    def _optimise_worked_out(
        self, max_interval: Optional[float]
    ) -> tuple[float, float]:
        """Optimum for an imperfect-repair model whose ``E[N(t)]`` is worked
        out: the least cost rate at some ages up to the horizon, and then its
        minimum between the ages beside that one.

        The ages are taken in turn, each time half as far again. A wearing
        unit's failures soon run to many thousands, and take long to work out;
        but they only add up, so past an age by which the cycle costs ``c``, no
        interval up to the horizon costs less than ``c / horizon`` per unit
        time: where that is no less than the least found, the search is done.
        It ends sooner, with a warning, where ``E[N(t)]`` cannot be worked out
        as far.
        """

        def rate(at: np.ndarray) -> np.ndarray:
            return np.asarray(self.cost_rate(at))

        horizon = self._search_to(max_interval)
        ages = horizon * np.logspace(-2.5, 0.0, 250)
        rates = np.empty(0)
        with warnings.catch_warnings():
            # (What matters is said of the best, below.)
            warnings.simplefilter("ignore")
            for reach in 1.5 ** np.arange(-4.0, 1.0):
                n = np.searchsorted(ages, reach * horizon, side="right")
                try:
                    further = rate(ages[len(rates) : n])
                except NotImplementedError:
                    if not len(rates):
                        raise
                    break
                rates = np.append(rates, further)
                if rates[-1] * ages[n - 1] >= horizon * rates.min():
                    break
            ages = ages[: len(rates)]
            if not np.isfinite(rates).any():
                raise Refused(
                    "the expected number of failures of this model is "
                    "infinite however short the time: each repair leaves the "
                    "unit so much worse than the one before that infinitely "
                    "many failures could come at once. So is the cost of "
                    "every interval. Ask for optimal_failure_limit_policy, "
                    "or for the cost with mc_samples=, whose simulation cuts "
                    "such histories short."
                )
            i = int(np.argmin(rates))
            falling = i == len(ages) - 1
            best = (
                float(ages[i])
                if falling
                else self._between_the_ages(rate, ages, rates)
            )
        if falling:
            self._warn_still_falling(best, horizon)
        return best, float(rate(np.array([best]))[0])

    @staticmethod
    def _between_the_ages(rate, ages: np.ndarray, rates: np.ndarray) -> float:
        """The age of the least cost rate, from the ``rates`` at some
        ``ages`` in order (the least not at the last): finer ages are taken
        between the two next to the best until those cost next to nothing
        more, and then the minimum of a cubic spline through them."""
        while True:
            known = np.isfinite(rates)
            ages, rates = ages[known], rates[known]
            i = int(np.argmin(rates))
            lower, upper = max(i - 1, 0), min(i + 1, len(ages) - 1)
            beside = max(rates[lower], rates[upper])
            if (
                beside <= (1.0 + _NEAR_THE_BEST) * rates[i]
                or ages[upper] - ages[lower] <= 1e-9 * ages[upper]
            ):
                break
            ages = np.union1d(
                np.linspace(ages[lower], ages[upper], 33), ages[i]
            )
            rates = rate(ages)
        curve = CubicSpline(ages, rates)
        flat = curve.derivative().roots(extrapolate=False)
        flat = flat[(ages[lower] <= flat) & (flat <= ages[upper])]
        if not len(flat):
            return float(ages[i])
        return float(flat[np.argmin(curve(flat))])

    def _optimise(
        self,
        seed: Optional[int],
        n_simulations: Optional[int],
        max_interval: Optional[float],
    ) -> tuple[float, float]:
        self._require_costs()
        if self._analytic:
            return self._optimise_analytic()
        if n_simulations is None:
            return self._optimise_worked_out(max_interval)
        return self._optimise_simulated(seed, n_simulations, max_interval)

    def find_optimal_overhaul_interval(
        self,
        seed: Optional[int] = None,
        mc_samples: Optional[int] = None,
        max_interval: Optional[float] = None,
    ) -> float:
        """The overhaul/replacement interval minimising the long-run cost rate.

        Minimises ``g(t) = (cr * E[N(t)] + co) / t`` (see ``cost_rate``).

        For an analytic (``cif``) model the search is deterministic: it
        brackets, to within a factor of 2, the age at which
        ``cr * E[N(t)]`` reaches ``co``, scans a 1601-point log-spaced grid
        from 1e-4 to 1e4 times that age (moving the grid when the minimum
        falls on an edge), and refines the best grid point with a bounded
        scalar minimiser. It returns ``inf`` when renewal never pays: the
        unit does not wear out (``E[N(t)]`` grows at most linearly, e.g. an
        HPP, or Crow-AMSAA with ``beta <= 1``), so the cost rate keeps
        falling as the interval grows. ``seed``, ``mc_samples`` and
        ``max_interval`` are ignored.

        For an imperfect-repair (``mcf``) model, ``E[N(t)]`` is worked out
        at 250 log-spaced ages from ``horizon / 10**2.5`` to the search
        horizon, and the least cost rate is found between them. With
        ``mc_samples`` (or for a model that can only be simulated) it is
        estimated at those ages by a single simulation instead, and the
        cheapest of them is returned: the cost rate is flat near its
        minimum, so that interval varies from run to run far more than its
        cost rate.

        The horizon is ``max_interval``, shortened if need be to what can be
        resolved. Close to minimal repair (``q`` near 1) a simulated unit's
        virtual age can reach ages where the baseline survival function
        underflows double precision, surpyval then ends those histories
        early, and the simulated ``E[N(t)]`` would stop growing and drag the
        optimum out to the horizon. So while the simulation is cut short,
        the horizon is halved, down to no less than the age at which the
        baseline survival is 1e-10 (below which, for Kijima I or II with
        ``q <= 1``, it resolves every failure). The result is never ``inf``:
        if the cost rate is still falling at the horizon (the optimum lies
        beyond it, or there is none), the horizon itself is returned with a
        warning.

        Parameters
        ----------
        seed : int, optional
            Seed for a simulation (ignored where nothing is simulated).
            ``None`` (the default) draws from numpy's global RNG.
        mc_samples : int, optional
            Simulate ``E[N(t)]``, with this many histories, rather than
            work it out (ignored for an analytic model). A model that can
            only be simulated (``is_simulated``) takes 1000 by default.
        max_interval : float, optional
            The search horizon (ignored for an analytic model), shortened
            if it cannot be resolved (see above). By default 15 times the
            mean time to the first failure, or 15 for a model of your own
            that does not give it (as ``model.model.mean()``).

        Returns
        -------
        float
            The optimal interval, in the model's time units; ``inf`` (for
            an analytic model only) when overhauls never pay.

        Raises
        ------
        ValueError
            If the costs have not been set, or if the expected number of
            failures is infinite however short the time (some units that
            each repair leaves worse).

        Warns
        -----
        UserWarning
            For any but an analytic model, if the cost rate is still falling
            at the search horizon, so the horizon returned is not a true
            optimum; the message says whether a larger ``max_interval``
            could help, or the horizon was already shortened to what can be
            resolved.

        Examples
        --------
        A unit with a constant failure intensity (no wear-out) is never
        worth overhauling:

        >>> from surpyval.recurrent import CrowAMSAA
        >>> from repyability import Repairable
        >>> unit = Repairable(CrowAMSAA.from_params([500.0, 1.0]))
        >>> unit.set_repair_and_overhaul_costs(cr=10.0, co=1000.0)
        >>> unit.find_optimal_overhaul_interval()
        inf

        Minimal repair as the ``q = 1`` edge of imperfect repair has the
        closed-form optimum ``alpha * (co / (cr * (beta - 1))) ** (1 /
        beta)``, here ``100 * 5 ** 0.5 = 223.6``:

        >>> import surpyval as surv
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> grp = GeneralizedRenewal.from_params(
        ...     [100.0, 2.0], 1.0, kijima="i", dist=surv.Weibull
        ... )
        >>> unit = Repairable(grp)
        >>> unit.set_repair_and_overhaul_costs(cr=1.0, co=5.0)
        >>> round(unit.find_optimal_overhaul_interval(), 1)
        223.6
        """
        n_simulations = self._runs(mc_samples)

        return self._optimise(seed, n_simulations, max_interval)[0]

    def optimal_overhaul_policy(
        self,
        seed: Optional[int] = None,
        mc_samples: Optional[int] = None,
        max_interval: Optional[float] = None,
        *,
        uncertainty=None,
        n_draws: int = 1000,
    ) -> MaintenancePolicy:
        """The optimal overhaul/replacement policy as a typed result.

        Runs the search of ``find_optimal_overhaul_interval()`` (see there
        for the method, its limits and the parameters) and also reports the
        long-run cost rate at the optimum.

        The interval is only as sure as the failure process it is worked
        out from. With ``uncertainty="fit"`` the policy comes with its
        spread (``policy.uncertainty``) over processes that the data
        behind the fit allow, each asked the same question by the same
        search.

        Parameters
        ----------
        seed : int, optional
            Seed for a simulation, if there is one, and, with
            ``uncertainty``, for the draws. ``None`` (the default) draws
            from numpy's global RNG.
        mc_samples : int, optional
            Simulate ``E[N(t)]``, with this many histories, rather than
            work it out, as for ``find_optimal_overhaul_interval()``.
        max_interval : float, optional
            The search horizon (ignored for an analytic model); see
            ``find_optimal_overhaul_interval()``.
        uncertainty : str or list, optional
            What is known of how sure the failure process is: ``"fit"``
            draws its parameters together from what its fit knows (their
            covariance), and a list of models is drawn from. The costs
            are held as given. By default None: the policy alone.
        n_draws : int, optional
            With ``uncertainty``, the number of draws, by default 1000.
            With ``mc_samples`` each is simulated, all with one seed, so
            that the spread is the parameters' as far as it can be; but its
            interval, found on a flat cost, moves with the simulation too
            (raise ``mc_samples`` to see less of that).

        Returns
        -------
        MaintenancePolicy
            ``interval`` is the optimal overhaul interval and ``cost_rate``
            the long-run cost per unit time under it. When the interval is
            ``inf`` (never overhaul), ``cost_rate`` is the cost rate at the
            far end of the search grid, which approximates the limiting
            rate of repairs alone, ``cr * E[N(t)] / t`` as ``t`` grows.
            Where it is simulated, ``cost_rate`` is the estimate at the
            chosen interval. With ``uncertainty``, the spread of both as
            ``uncertainty``.

        Raises
        ------
        ValueError
            If the costs have not been set. If the ``uncertainty`` cannot
            be drawn: ``"fit"``, of a process with no parameter covariance
            (one built with ``from_params``).

        Warns
        -----
        UserWarning
            As ``find_optimal_overhaul_interval()``: the cost rate is still
            falling at the search's horizon. With
            ``uncertainty``, once more for the draws, with how many of
            them it happens to.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> from repyability import Repairable
        >>> unit = Repairable(CrowAMSAA.from_params([100.0, 1.5]))
        >>> unit.set_repair_and_overhaul_costs(cr=10.0, co=1000.0)
        >>> policy = unit.optimal_overhaul_policy()
        >>> round(policy.interval, 1), round(policy.cost_rate, 4)
        (3420.0, 0.8772)

        Without wear-out the unit is never overhauled and only repairs are
        paid for, here ``cr / alpha = 10 / 500`` per unit time:

        >>> unit = Repairable(CrowAMSAA.from_params([500.0, 1.0]))
        >>> unit.set_repair_and_overhaul_costs(cr=10.0, co=1000.0)
        >>> policy = unit.optimal_overhaul_policy()
        >>> policy.interval, round(policy.cost_rate, 3)
        (inf, 0.02)

        How sure the interval is, with eight failures behind the process,
        and the share of the processes the data allow for which overhauls
        never pay:

        >>> import numpy as np
        >>> unit = Repairable(
        ...     CrowAMSAA.fit([245, 512, 703, 863, 1004, 1133, 1252, 1363])
        ... )
        >>> unit.set_repair_and_overhaul_costs(cr=1.0, co=5.0)
        >>> policy = unit.optimal_overhaul_policy(uncertainty="fit", seed=1)
        >>> spread = policy.uncertainty["interval"]
        >>> lower, upper = spread.interval(0.5)
        >>> round(lower), round(policy.interval), round(upper)
        (1036, 1172, 1849)
        >>> round(float(np.mean(np.isinf(spread.samples))), 3)
        0.035
        """
        n_simulations = self._runs(mc_samples)
        if uncertainty is None:
            return self._overhaul_policy(seed, n_simulations, max_interval)
        from repyability.maintenance._uncertainty import with_uncertainty

        if seed is None:
            # One seed for the answer and every draw, from the same stream
            # as an unseeded simulation's.
            with numpy_seed(None):
                seed = int(np.random.randint(2**32, dtype=np.int64))

        def solve(model) -> MaintenancePolicy:
            unit = Repairable(model)
            unit.set_repair_and_overhaul_costs(self.cr, self.co)
            return unit._overhaul_policy(seed, n_simulations, max_interval)

        return with_uncertainty(
            self._overhaul_policy(seed, n_simulations, max_interval),
            ["interval", "cost_rate"],
            solve,
            self.model,
            uncertainty,
            label="The failure process",
            n_draws=n_draws,
            seed=seed,
            needs=("cif", "mcf"),
            unanswered=(Refused,),
        )

    def _overhaul_policy(
        self,
        seed: Optional[int],
        n_simulations: Optional[int],
        max_interval: Optional[float],
    ) -> MaintenancePolicy:
        """The policy of ``optimal_overhaul_policy``, alone."""
        interval, rate = self._optimise(seed, n_simulations, max_interval)
        return MaintenancePolicy(interval=interval, cost_rate=rate)

    # -- Replace-at-N-th-failure policy ------------------------------------

    def _power_law(self) -> Optional[tuple]:
        """``(alpha, beta)`` of a process whose expected failures by ``t``
        are ``(t / alpha) ** beta`` (Crow-AMSAA, Duane, HPP), or None."""
        from repyability.rbd import _minimal_cycle
        from repyability.rbd._processes import _translated

        if not is_poisson_process(self.model):
            return None
        translated = _translated(self.model)
        if translated is None:
            return None
        return _minimal_cycle.power_law(translated[0])

    def _exact_times_to_failures(self, max_failures: int) -> np.ndarray:
        """``[E[T_1], ..., E[T_max_failures]]`` for an analytic (``cif``)
        model, exactly: minimal repair's failures are a Poisson process
        with mean ``cif(t)`` by ``t``, so ``E[T_n]`` is the integral of
        ``P(N(t) < n)`` (see ``_minimal_cycle``): in closed form for a
        power law (Crow-AMSAA, Duane, HPP), by quadrature for any other
        (Cox-Lewis, say)."""
        from repyability.rbd import _minimal_cycle

        power = self._power_law()

        def hazard(t: float) -> float:
            with np.errstate(over="ignore"):
                return self._expected_failures_scalar(t)

        try:
            return np.array(
                [
                    _minimal_cycle.nth_failure_mean(hazard, n, power)
                    for n in range(1, max_failures + 1)
                ]
            )
        except NotImplementedError as error:
            raise Refused(
                "the expected time to a failure is infinite for this "
                f"model: {error}. Ask for "
                "optimal_overhaul_policy, which does not need it."
            ) from None

    def _expected_times_to_failures(
        self, max_failures: int, seed: Optional[int], n_simulations: int
    ) -> np.ndarray:
        """``[E[T_1], ..., E[T_k]]`` from a single seeded count-terminated
        simulation, where ``k <= max_failures``.

        Simulating to the ``max_failures``-th failure records every earlier
        failure time too, so one simulation yields the whole curve, and for
        each item the ``n``-th failure time is its ``n``-th ordered event. The
        surpyval simulator can become unstable (NaN interarrival times) at high
        failure counts for near-minimal repair; if it does, the horizon is
        halved until it succeeds and the (shorter) achievable curve is
        returned with a warning.
        """
        if self._analytic:
            return self._exact_times_to_failures(max_failures)
        with numpy_seed(seed):
            achievable = max_failures
            result = None
            while achievable >= 1:
                try:
                    result = self.model.count_terminated_simulation(
                        achievable, items=n_simulations, random_state=seed
                    )
                    break
                except (ValueError, FloatingPointError) as error:
                    reason = error
                    achievable //= 2
            if result is None:
                raise Refused(
                    "the times to this model's failures cannot be simulated, "
                    "so their expected values are not known (a failure that "
                    "may never come has an infinite one). Ask for "
                    "optimal_overhaul_policy, which does not need them. "
                    f"surpyval says: {reason}"
                )
        if achievable < max_failures:
            warnings.warn(
                "the failure simulator became unstable beyond "
                f"{achievable} failures; the search was truncated from "
                f"{max_failures}. For minimal repair use "
                "minimal_repair_time_to_nth_failure().",
                stacklevel=outside_level(),
            )
        data = result.data
        x = np.asarray(data.x, dtype=float)
        item = np.asarray(data.i)

        # Order by (item, time), then read the n-th event of each item block.
        order = np.lexsort((x, item))
        xs, items = x[order], item[order]
        ids = np.arange(1, n_simulations + 1)
        starts = np.searchsorted(items, ids, side="left")
        ends = np.searchsorted(items, ids, side="right")

        expected = np.empty(achievable, dtype=float)
        for n in range(1, achievable + 1):
            idx = starts + (n - 1)
            valid = idx < ends
            expected[n - 1] = np.nanmean(xs[idx[valid]])
        return expected

    def expected_time_to_nth_failure(
        self,
        n: int,
        seed: Optional[int] = None,
        mc_samples: Optional[int] = None,
    ) -> float:
        """Expected time to the ``n``-th failure, ``E[T_n]``.

        For an analytic (``cif``, minimal-repair) model it is exact: the
        failures are a Poisson process with ``cif(t)`` expected by ``t``,
        so the ``n``-th comes after ``t`` with probability ``Q(n,
        cif(t))`` (the chance of fewer than ``n``), whose integral is
        ``E[T_n]``: in closed form for a power law (Crow-AMSAA, Duane,
        HPP; as [`minimal_repair_time_to_nth_failure`]
        [repyability.minimal_repair_time_to_nth_failure]), by quadrature
        for any other (Cox-Lewis's). ``seed`` and ``mc_samples`` are then
        ignored. For an imperfect-repair model it is estimated from a
        single count-terminated simulation of ``mc_samples`` failure
        histories (the model's ``count_terminated_simulation``), as the
        mean of their ``n``-th failure times.

        If the simulation fails at a high failure count (surpyval's
        simulator can, for near-minimal repair), it is retried with the
        count halved until it succeeds, with a warning; ``ValueError`` is
        then raised, as ``n`` failures were not reached. A model whose
        units can stop failing for good (an ARI process of a falling
        intensity) is refused: a failure that may never come has an
        infinite expected time.

        Parameters
        ----------
        n : int
            The failure number, 1 for the first failure.
        seed : int, optional
            Seed for a reproducible simulation. ``None`` (the default)
            draws from numpy's global RNG.
        mc_samples : int, optional
            Number of simulated histories (default 1000).

        Returns
        -------
        float
            The expected time to the ``n``-th failure, in the model's time
            units.

        Raises
        ------
        ValueError
            If ``n < 1``, if the simulation cannot reach ``n`` failures,
            or if an analytic model's intensity falls so that it may never
            fail ``n`` times (``E[T_n]`` is infinite).

        Examples
        --------
        At ``q = 1`` (minimal repair) the estimate approaches the closed
        form:

        >>> import surpyval as surv
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> from repyability import Repairable
        >>> from repyability import minimal_repair_time_to_nth_failure
        >>> grp = GeneralizedRenewal.from_params(
        ...     [100.0, 2.0], 1.0, kijima="i", dist=surv.Weibull
        ... )
        >>> unit = Repairable(grp)
        >>> t3 = unit.expected_time_to_nth_failure(
        ...     3, seed=1, mc_samples=500
        ... )
        >>> round(t3)
        165
        >>> round(minimal_repair_time_to_nth_failure(100.0, 2.0, 3), 1)
        166.2
        """
        n_simulations = _samples(mc_samples)

        if n < 1:
            raise ValueError("n must be a positive integer.")
        curve = self._expected_times_to_failures(n, seed, n_simulations)
        if len(curve) < n:
            raise ValueError(
                f"the simulator could not reach {n} failures for this model "
                "(near-minimal repair); use "
                "minimal_repair_time_to_nth_failure() instead."
            )
        return float(curve[n - 1])

    def _optimise_failure_limit(
        self, seed: Optional[int], n_simulations: int, max_failures: int
    ) -> tuple[int, float]:
        self._require_costs()
        expected = self._expected_times_to_failures(
            max_failures, seed, n_simulations
        )
        n = np.arange(1, len(expected) + 1)
        # Replace at the n-th failure: n-1 repairs (cr each) then a replacement
        # (co), over an expected cycle length E[T_n].
        cost_rate = (self.cr * (n - 1) + self.co) / expected
        i = int(np.nanargmin(cost_rate))
        return int(n[i]), float(cost_rate[i])

    def find_optimal_replacement_failure_count(
        self,
        seed: Optional[int] = None,
        mc_samples: Optional[int] = None,
        max_failures: int = _DEFAULT_MAX_FAILURES,
    ) -> int:
        """The failure count at which to replace, minimising the cost rate.

        Under a replace-at-``n``-th-failure policy the unit is repaired
        (cost ``cr``) at each of its first ``n - 1`` failures and replaced
        (cost ``co``, renewing it) at the ``n``-th, so the long-run cost
        rate is ``(cr * (n - 1) + co) / E[T_n]``. ``E[T_1], ...,
        E[T_max_failures]`` are exact for an analytic (``cif``) model and
        come from a single count-terminated simulation for an
        imperfect-repair one (see ``expected_time_to_nth_failure()``),
        and the cheapest ``n`` is returned. For a power law with shape
        ``beta > 1`` the cost rate falls while ``n < (co - cr) / (cr
        (beta - 1))`` and rises after, so the best ``n`` is the smallest
        at or above that (at a whole number the counts either side tie);
        with ``beta <= 1`` (no wear-out) it falls throughout, and the
        largest count searched is returned.

        ``n = 1`` means replace at every failure. If the simulation fails
        at a high failure count (as surpyval's simulator can for
        near-minimal repair), the count is halved until it succeeds and
        the search is truncated there, with a warning. A result equal to
        the largest count searched may mean the optimum lies beyond it:
        raise ``max_failures`` if the search was not truncated. The cost
        rate is often flat near its minimum, so the chosen count can shift
        with the seed, ``mc_samples`` and ``max_failures``.

        Parameters
        ----------
        seed : int, optional
            Seed for a reproducible simulation. ``None`` (the default)
            draws from numpy's global RNG.
        mc_samples : int, optional
            Number of simulated histories (default 1000).
        max_failures : int, optional
            The largest failure count searched (default 30).

        Returns
        -------
        int
            The optimal number of failures per replacement cycle.

        Raises
        ------
        ValueError
            If the costs have not been set, if the failure process
            cannot be simulated at all, or if an analytic model's expected
            times to failures are infinite (a falling intensity).

        Examples
        --------
        >>> import surpyval as surv
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> from repyability import Repairable
        >>> grp = GeneralizedRenewal.from_params(
        ...     [100.0, 2.0], 0.4, kijima="i", dist=surv.Weibull
        ... )
        >>> unit = Repairable(grp)
        >>> unit.set_repair_and_overhaul_costs(cr=1.0, co=5.0)
        >>> unit.find_optimal_replacement_failure_count(
        ...     seed=1, mc_samples=200, max_failures=15
        ... )
        7
        """
        n_simulations = _samples(mc_samples)

        return self._optimise_failure_limit(seed, n_simulations, max_failures)[
            0
        ]

    def optimal_failure_limit_policy(
        self,
        seed: Optional[int] = None,
        mc_samples: Optional[int] = None,
        max_failures: int = _DEFAULT_MAX_FAILURES,
    ) -> FailureLimitPolicy:
        """The optimal replace-at-N-th-failure policy as a typed result.

        Repair on each failure (cost ``cr``) and replace on the
        ``failure_count``-th (cost ``co``); the long-run cost rate
        ``(cr * (n - 1) + co) / E[T_n]`` is minimised over ``n`` by the
        search of ``find_optimal_replacement_failure_count()`` (see there
        for the method and its limits).

        Parameters
        ----------
        seed : int, optional
            Seed for a reproducible simulation. ``None`` (the default)
            draws from numpy's global RNG.
        mc_samples : int, optional
            Number of simulated histories (default 1000).
        max_failures : int, optional
            The largest failure count searched (default 30).

        Returns
        -------
        FailureLimitPolicy
            ``failure_count`` is the optimal number of failures per
            replacement cycle and ``cost_rate`` the long-run cost per unit
            time under it.

        Raises
        ------
        ValueError
            If the costs have not been set, if the failure process
            cannot be simulated at all, or if an analytic model's expected
            times to failures are infinite (a falling intensity).

        Examples
        --------
        >>> import surpyval as surv
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> from repyability import Repairable
        >>> grp = GeneralizedRenewal.from_params(
        ...     [100.0, 2.0], 0.4, kijima="i", dist=surv.Weibull
        ... )
        >>> unit = Repairable(grp)
        >>> unit.set_repair_and_overhaul_costs(cr=1.0, co=5.0)
        >>> policy = unit.optimal_failure_limit_policy(
        ...     seed=1, mc_samples=200, max_failures=15
        ... )
        >>> policy.failure_count, round(policy.cost_rate, 3)
        (7, 0.031)

        For minimal repair (a Crow-AMSAA process) it is exact: here
        ``(co - cr) / (cr (beta - 1)) = 5.5``, so the unit is replaced at
        its sixth failure, after ``E[T_6] = 100 Gamma(6.5) / Gamma(6)`` on
        average, at ``(5 * 1 + 6.5) / E[T_6]`` per unit time:

        >>> from surpyval.recurrent import CrowAMSAA
        >>> unit = Repairable(CrowAMSAA.from_params([100.0, 2.0]))
        >>> unit.set_repair_and_overhaul_costs(cr=1.0, co=6.5)
        >>> policy = unit.optimal_failure_limit_policy()
        >>> policy.failure_count, round(policy.cost_rate, 5)
        (6, 0.04794)
        """
        n_simulations = _samples(mc_samples)

        count, rate = self._optimise_failure_limit(
            seed, n_simulations, max_failures
        )
        return FailureLimitPolicy(failure_count=count, cost_rate=rate)

    # -- Repair, overhaul and replace in cycles ----------------------------

    def overhaul_replace_cost_rate(
        self, interval, cycles, overhaul_factor, replacement_cost
    ) -> Union[float, np.ndarray]:
        """The long-run cost rate of repairing failures, overhauling every
        ``interval`` and replacing after ``cycles`` periods.

        In plain words: the unit is repaired at each failure (cost ``cr``,
        and it goes on as bad as it was). Every ``interval`` it is
        overhauled (cost ``co``), which takes off part of its age but does
        not make it new. After ``cycles`` periods it is replaced by a new
        unit (``replacement_cost``) and the cycle starts again. Overhauls
        keep the repairs in check, and the replacement clears the age that
        overhauls leave behind.

        Formally, failures are a non-homogeneous Poisson process with
        cumulative intensity ``L(a)`` in age. An overhaul keeps the share
        ``f = overhaul_factor`` of the age, so period ``j`` starts at age
        ``v_(j-1)`` with ``v_0 = 0`` and ``v_j = f (v_(j-1) + T)``, and
        expects ``L(v_(j-1) + T) - L(v_(j-1))`` failures. A replacement
        cycle lasts ``K T`` and the long-run cost rate is::

            g = (cr * sum_j [L(v_(j-1) + T) - L(v_(j-1))]
                 + (K - 1) * co + replacement_cost) / (K * T)

        It is exact, with no simulation. Repairs, overhauls and
        replacements take no time. With ``cycles=1`` there is no overhaul
        and this is periodic replacement (see
        ``optimal_overhaul_policy``) at ``replacement_cost``.

        Parameters
        ----------
        interval : float or array_like
            The time between overhauls, more than 0.
        cycles : int
            Periods per replacement cycle, ``K >= 1``.
        overhaul_factor : float
            The share of its age the unit keeps through an overhaul, from
            0 (as good as new) up to, not including, 1 (no effect).
        replacement_cost : float
            The cost of replacing the unit, at least 0.

        Returns
        -------
        float or numpy.ndarray
            The cost per unit time, in the shape of ``interval``.

        Raises
        ------
        ValueError
            If the costs are not set or an argument is out of range.
        NotImplementedError
            For an imperfect-repair (``mcf``) model: the policy
            needs the failures of a unit repaired minimally from any age.

        Examples
        --------
        With a constant failure rate (alpha = 100) the overhaul does
        nothing, so the rate is ``cr / alpha + ((K-1) co + cp) / (K T)``:

        >>> from surpyval.recurrent import CrowAMSAA
        >>> from repyability import Repairable
        >>> unit = Repairable(CrowAMSAA.from_params([100.0, 1.0]))
        >>> unit.set_repair_and_overhaul_costs(cr=1.0, co=10.0)
        >>> round(unit.overhaul_replace_cost_rate(50.0, 2, 0.5, 40.0), 4)
        0.51
        """
        return _cycles.cost_rate(
            self, interval, cycles, overhaul_factor, replacement_cost
        )

    def optimal_overhaul_replace_policy(
        self,
        overhaul_factor: float,
        replacement_cost: float,
        max_cycles: int = _cycles.DEFAULT_MAX_CYCLES,
        max_failures: int = _DEFAULT_MAX_FAILURES,
    ) -> OverhaulReplacePolicy:
        """The cheapest way to repair, overhaul and replace a wearing unit.

        In plain words: four plans are priced, each at its own best
        setting, and the cheapest is returned with the others beside it.

        - ``"overhaul and replace"``: overhaul every ``interval`` and
          replace after ``cycles`` periods (2 to ``max_cycles``), as
          [`overhaul_replace_cost_rate`][repyability.Repairable.overhaul_replace_cost_rate]
          prices it;
        - ``"overhaul only"``: overhaul every ``interval`` and never
          replace (``cycles`` is ``inf``);
        - ``"replace only"``: replace every ``interval``, with no
          overhauls (``cycles`` is 1);
        - ``"failure limit"``: no overhauls; repair the first failures and
          replace at the ``failure_count``-th (up to ``max_failures``),
          at ``replacement_cost``.

        An overhaul that keeps part of the unit's age lets the age build
        up to a ceiling, so a replacement does not always pay: often the
        unit is best overhauled for ever, and often best replaced at a
        failure count. The result's ``plan`` names the winner,
        ``alternatives`` holds every plan's cost rate and settings, and
        ``saving`` is how much less per unit time the winner costs than the
        next best.

        Formally, failures are a non-homogeneous Poisson process with
        cumulative intensity ``L(a)``, and an overhaul keeps the share
        ``f`` of the age. Never replacing, the age at the start of a period
        settles at ``v* = f T / (1 - f)``, where an overhaul takes off what
        the period added, so the long-run cost rate is ``g_inf(T) = (cr *
        [L(v* + T) - L(v*)] + co) / T``, the limit of ``g(T, K)`` as ``K``
        grows. The failure limit's is ``(cr (n - 1) + replacement_cost) /
        E[T_n]``, with ``E[T_n]`` exact (see
        ``optimal_failure_limit_policy``, which prices the replacement at
        ``co``). Each interval is found by a grid search and a bounded
        refinement; for ``"overhaul and replace"`` the best ``K`` is kept
        (the fewer on a tie). Its rate need not fall steadily with ``K``;
        ``cycles_limit_reached`` says the best ``K`` was ``max_cycles``, so
        more periods might pay (they tend towards ``"overhaul only"``,
        which is priced anyway). A ``failure_count`` equal to
        ``max_failures`` may likewise mean a higher count pays. A unit that
        does not wear out is run to failure: ``plan`` is ``"run to
        failure"``, ``interval`` is ``inf`` and ``cycles`` 1.

        On a tie the plan earlier in the list ``"replace only"``,
        ``"overhaul and replace"``, ``"overhaul only"``, ``"failure
        limit"`` wins.

        Parameters
        ----------
        overhaul_factor : float
            The share of its age the unit keeps through an overhaul, from
            0 (as good as new) up to, not including, 1.
        replacement_cost : float
            The cost of replacing the unit.
        max_cycles : int, optional
            The most periods per replacement cycle searched (default 20).
        max_failures : int, optional
            The highest failure count searched for the failure limit
            (default 30).

        Returns
        -------
        OverhaulReplacePolicy
            The winning ``plan`` with its ``interval``, ``cycles``,
            ``failure_count`` and ``cost_rate``, plus ``alternatives``,
            ``saving`` and ``cycles_limit_reached``.

        Raises
        ------
        ValueError, NotImplementedError
            As for
            [`overhaul_replace_cost_rate`][repyability.Repairable.overhaul_replace_cost_rate];
            ``ValueError`` also for a ``max_failures`` below 1.

        Examples
        --------
        A wearing-out unit (failures grow with the 2.5th power of its age),
        repaired for 1, overhauled for 5, and replaced for 20. An overhaul
        that takes off only 10% of its age does little, so replacing pays,
        and the cheapest way is to replace at the 13th failure:

        >>> from surpyval.recurrent import CrowAMSAA
        >>> from repyability import Repairable
        >>> unit = Repairable(CrowAMSAA.from_params([100.0, 2.5]))
        >>> unit.set_repair_and_overhaul_costs(cr=1.0, co=5.0)
        >>> policy = unit.optimal_overhaul_replace_policy(
        ...     0.9, 20.0, max_cycles=5
        ... )
        >>> policy.plan, policy.failure_count, round(policy.cost_rate, 4)
        ('failure limit', 13, 0.1158)
        >>> round(policy.alternatives["replace only"]["cost_rate"], 4)
        0.1183

        An overhaul that takes off 40% of the age holds it at a ceiling,
        so the unit is best overhauled every 73.8 and never replaced,
        saving 0.0028 per unit time on the next best plan:

        >>> policy = unit.optimal_overhaul_replace_policy(
        ...     0.6, 20.0, max_cycles=5
        ... )
        >>> policy.plan, policy.cycles, round(policy.interval, 1)
        ('overhaul only', inf, 73.8)
        >>> round(policy.cost_rate, 4), round(policy.saving, 4)
        (0.1129, 0.0028)
        """
        return _cycles.optimal_policy(
            self, overhaul_factor, replacement_cost, max_cycles, max_failures
        )
