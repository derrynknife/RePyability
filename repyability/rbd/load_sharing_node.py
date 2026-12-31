"""Load-sharing dynamic node: coupled units that share a load and age faster
as siblings fail (dependent failure).

*n* active units share a total load ``L``. While ``s`` of them survive, each
carries load ``L / s`` and -- through its accelerated-failure-time (AFT)
response -- ages at rate ``phi(L / s)`` on its baseline reliability clock. When
a unit fails the survivors pick up its share, so they age *faster*; the group
works while at least ``k`` units survive. Because the units are coupled (each
unit's aging depends on how many siblings are alive), the group is a single RBD
node -- it cannot be modelled as ``n`` independent nodes.

This is the "self-loading" sibling of
[`StandbyModel`][repyability.StandbyModel]: the condition-based layer
streams a component's load from sensors, whereas here the load is computed
from the group's own survivors (``L / s``). See issue #38.

Engine (per Monte-Carlo replicate) -- a cumulative-exposure event loop::

    draw each unit's baseline exposure-to-failure threshold  tau_i
    e_i = 0 (accumulated exposure);  t = 0
    while >= k units survive:
        phi_i = M_i.phi(L / survivors)      # aging rate under the load
        dt    = min_i (tau_i - e_i) / phi_i  # real time to next failure
        t    += dt;  e_i += phi_i * dt       # advance; accrue exposure
        drop the failing unit
    group lifetime = t

For units with Exponential baselines the group lifetime is exact, a Markov
chain of which are left (``_markov_standby.MarkovLoadSurvival``: of identical
ones, exponential stages one after another). For other identical units it is
numerical (``_two_way_tables.LoadSharingSurvival``), and so it is for
different ones, by when each that has failed did
(``_unlike_groups.UnlikeLoadSurvival``), but where it can lose more than five:
only the simulations take those (like some ``StandbyModel`` arrangements).
"""

from typing import Any, Optional

import numpy as np

from repyability.utils.deprecation import refuse_removed_names
from repyability.utils.own_models import owns_models
from repyability.utils.wrappers import conditional_survival, numpy_seed

from ._dependent_lifetimes import node_density
from ._life_routes import LifeRoutes
from ._markov_standby import MarkovLoadSurvival, TooManyStates
from ._model_utils import is_exponential
from ._sampling import RowSampler, column, inverse_sampler
from ._two_way_tables import LoadSharingSurvival
from ._unlike_groups import UnlikeLoadSurvival
from .standby_node import drawn_mean

_AFT_KIND = "Accelerated Failure Time"


def _baseline(model):
    """The AFT model's univariate baseline distribution ``R0`` (phi = 1)."""
    return model.distribution.from_params(
        [float(p) for p in np.atleast_1d(model.dist_params)]
    )


def _exponential_rates(baselines, phi_table) -> Optional[np.ndarray]:
    """Each unit's failure rate (a row) while 1, 2, ... units share the load,
    or None where a baseline is not Exponential.

    An exponential unit's residual exposure is exponential whatever it has
    had, and it accrues at ``phi(L / s)``: so while ``s`` units are left it
    fails at its baseline's rate times that. Of identical units the group's
    lifetime is then a sum of independent stages at the rates
    ``s * lambda * phi(L / s)``, for ``s = N, ..., k``; with ``phi == 1`` it
    is the ``(N - k + 1)``-th order statistic of ``N`` i.i.d. Exponentials,
    i.e. the ordinary k-out-of-n parallel result.
    """
    if not all(is_exponential(base) for base in baselines):
        return None
    means = np.array([float(np.ravel(base.mean())[0]) for base in baselines])
    if np.any(means <= 0.0):
        return None
    return phi_table / means[:, None]


@owns_models
@refuse_removed_names
class LoadSharingModel(LifeRoutes):
    """A load-sharing arrangement of coupled AFT units as one RBD node.

    ``N = len(models)`` units share a total load ``L``: while ``s`` of them
    survive, each carries ``L / s`` and ages on its baseline clock at its
    accelerated-failure-time rate ``phi(L / s)``, so when a unit fails the
    survivors pick up its share and age faster (dependent failure). The
    group works while at least ``k`` units survive and fails at the
    ``(N - k + 1)``-th unit failure. Because each unit's aging depends on
    how many siblings are alive, the group is one node; it cannot be
    modelled as ``N`` independent nodes.

    The survival function is set up once, at construction:

    - **Exact**, when every unit's baseline is Exponential: a Markov chain
      of which units are left, however many of them may be lost. Of
      identical units, with one rate ``lambda`` and one ``phi``, the
      lifetime is hypoexponential with stage rates
      ``s * lambda * phi(L / s)`` for ``s = N, ..., k`` survivors. (A chain
      of more than 200 states, as eight units all different may make, is
      worked out as other units are.)
    - **Numerical**, for other identical units (one baseline and one
      ``phi``): every survivor ages alike, so the units fail in the order
      of their exposures to failure, and the lifetime's distribution is
      worked out from the last failure the group can take back to the
      first. The chance of failing and the chance of working each keep to
      the package's
      [accuracy](https://derrynknife.github.io/RePyability/accuracy/), or
      it warns.
    - **Numerical** too, for different units, of which the group can lose
      up to five (``N - k <= 5``): given when each unit that has failed
      did, the others are independent, so the distribution is an integral
      over those times. As close as for identical units; it takes about a
      second where up to three may be lost, some five where four may, and
      half a minute or more where five may.
    - **None** for different units of which it can lose more than five, not
      all Exponential: ``sf``, ``ff``, ``cs`` and ``mean()``
      refuse, and ``is_simulated`` is True. Its lifetimes are still drawn
      by ``random``, so a diagram with it is simulated: ``random``,
      ``mean(method="simulate")`` and ``unreliability_interval`` of a
      ``NonRepairableRBD``, and ``availability`` and ``cost`` of a
      ``RepairableRBD``. ``mean(method="simulate", mc_samples=...,
      seed=...)`` estimates its own mean from new draws. (Until 0.12 its
      ``sf`` was a Kaplan-Meier fit to simulated lifetimes.)

    As an RBD node, ``sf``/``ff`` give its reliability, ``random`` its
    lifetimes for Monte-Carlo system simulation and ``mean`` its MTTF.

    Parameters
    ----------
    models : sequence of fitted surpyval AFT models
        The units: fitted accelerated-failure-time regression models (e.g.
        from ``surpyval.ExponentialAFT.fit`` or ``surpyval.WeibullAFT.fit``)
        with the load as their single covariate. A unit's aging rate under
        load ``l`` is its ``phi(l)``, and its baseline is its fitted
        distribution at ``phi = 1``. For identical units, pass the same
        model several times.
    load : float
        The total load ``L`` shared by the surviving units. Each of ``s``
        survivors carries ``L / s``.
    k : int, optional
        The minimum number of surviving units for the group to work, from
        1 to ``len(models)``, by default 1.

    Attributes
    ----------
    N : int
        The number of units, ``len(models)``.

    Raises
    ------
    ValueError
        If ``models`` is empty, ``k < 1``, ``k > len(models)``, or a unit
        is not a fitted accelerated-failure-time model.

    Notes
    -----
    ``phi`` with no load effect (``phi == 1``) reproduces the ordinary
    k-out-of-n parallel result exactly, since the units then neither share
    stress nor age faster as siblings fail.

    Examples
    --------
    Fit an Exponential AFT model with load as its covariate in surpyval.
    With these data the life at load 1 is 100 and at load 2 is 25:

    >>> import numpy as np
    >>> import surpyval as surv
    >>> from repyability import LoadSharingModel
    >>> x = np.array([50.0, 100.0, 150.0, 12.5, 25.0, 37.5])
    >>> load = np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]])
    >>> pump = surv.ExponentialAFT.fit(x, Z=load)

    Two such pumps share a total load of 2. Each carries 1 while both run
    (rate 0.01 each); the survivor carries 2 (rate 0.04). The closed form
    applies:

    >>> pumps = LoadSharingModel([pump, pump], load=2.0, k=1)
    >>> pumps.is_simulated
    False
    >>> round(float(pumps.mean()), 1)  # 1 / (2 * 0.01) + 1 / 0.04
    75.0
    >>> round(float(pumps.sf(50.0)), 4)
    0.6004

    A Weibull baseline has no closed form, so the reliability of two such
    pumps is numerical:

    >>> w = surv.WeibullAFT.fit(x, Z=load)
    >>> numerical = LoadSharingModel([w, w], load=2.0)
    >>> numerical.is_simulated
    False
    >>> round(float(numerical.sf(50.0)), 2)
    0.92
    """

    def __init__(
        self,
        models,
        load,
        k=1,
    ):
        models = list(models)
        if len(models) == 0:
            raise ValueError("LoadSharingModel needs at least one unit.")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k!r}.")
        if k > len(models):
            raise ValueError(
                f"k ({k}) cannot exceed the number of units ({len(models)})."
            )
        for m in models:
            if getattr(m, "kind", None) != _AFT_KIND:
                raise ValueError(
                    "LoadSharingModel units must be fitted accelerated-"
                    "failure-time (AFT) models exposing phi(load); got "
                    f"{type(m).__name__} with "
                    f"kind={getattr(m, 'kind', None)!r}."
                )
        self.models = models
        self.load = float(load)
        self.k = int(k)
        self.N = len(models)

        self._baselines = [_baseline(m) for m in models]
        # phi_table[i, s-1] = unit i's aging rate when s units share the load.
        self._phi_table = np.array(
            [
                [
                    float(np.ravel(m.phi(np.atleast_2d(self.load / s)))[0])
                    for s in range(1, self.N + 1)
                ]
                for m in models
            ]
        )

        rates = _exponential_rates(self._baselines, self._phi_table)
        self._sf_model: Any = None
        if rates is not None and np.all(np.isfinite(rates)):
            # Exponential units: a Markov chain, unless it is too large.
            try:
                self._sf_model = MarkovLoadSurvival(rates, self.k)
            except TooManyStates:
                pass
        if self._sf_model is not None:
            pass
        elif self._identical():
            # Identical units age alike, so they fail in the order of their
            # exposures to failure (see LoadSharingSurvival).
            self._sf_model = LoadSharingSurvival(
                self._baselines[0],
                [self._phi_table[0, s - 1] for s in range(self.N, 0, -1)],
                self.N,
                self.k,
            )
        elif UnlikeLoadSurvival.takes(
            self._baselines, self._phi_table, self.k
        ):
            # By when each unit that has failed did (see _by_failures).
            self._sf_model = UnlikeLoadSurvival(
                self._baselines, self._phi_table, self.k
            )

    def _identical(self) -> bool:
        """Whether the units are identical: one baseline (the same
        distribution and parameters) and one aging rate at every stage."""
        from .non_repairable_rbd import NonRepairableRBD

        first = self._baselines[0]
        return all(
            NonRepairableRBD._same_model(base, first)
            for base in self._baselines[1:]
        ) and bool(np.allclose(self._phi_table, self._phi_table[0]))

    def random(self, size, seed=None):
        """Simulate group lifetimes with the cumulative-exposure event loop.

        Each unit draws the baseline exposure at which it fails (its
        virtual age at failure, from its baseline distribution). The loop
        then steps from one unit failure to the next: while ``s`` units
        survive each accrues exposure at ``phi(L / s)``, the unit that
        reaches its threshold first fails, and the survivors carry on at
        the new share. The group lifetime is the time at which fewer than
        ``k`` units survive. This is the sampler behind the simulated
        ``sf`` and an RBD's Monte-Carlo ``random``/``mean``; it is used
        even when ``sf`` is exact.

        Parameters
        ----------
        size : int
            The number of lifetimes to draw.
        seed : int or None, optional
            If given, numpy's global RNG is seeded for the draw and its
            previous state restored afterwards, so the result is
            reproducible. By default None (draw from the current state).

        Returns
        -------
        numpy.ndarray
            The ``size`` group lifetimes, shape ``(size,)``.
        """
        with numpy_seed(seed):
            # Baseline exposure-to-failure thresholds: (N, size).
            tau = np.empty((self.N, size))
            for i, base in enumerate(self._baselines):
                tau[i] = np.asarray(base.random(size), dtype=float).reshape(-1)
        return self._lifetimes_from_thresholds(tau)

    def _lifetimes_from_thresholds(self, tau):
        """Group lifetimes from the units' thresholds (one column per
        replicate)."""
        phi_used = self._phi_table[:, self.k - 1 :]  # noqa: E203
        if (
            np.all(np.isfinite(tau))
            and np.all(np.isfinite(phi_used))
            and np.all(phi_used > 0.0)
        ):
            return self._lifetimes(tau)
        return self._lifetimes_by_sample(tau)

    def _row_sampler(self):
        """``random(1)`` as a :class:`~._sampling.RowSampler` (one threshold
        draw per unit, in unit order), so an RBD with this node batches its
        draws; ``None`` unless every baseline's draws can be replayed."""
        found = [inverse_sampler(base) for base in self._baselines]
        baselines = [base for base in found if base is not None]
        if len(baselines) < len(found):
            return None

        def draw(u):
            tau = np.vstack(
                [column(u, i, base) for i, base in enumerate(baselines)]
            )
            return self._lifetimes_from_thresholds(tau)

        return RowSampler(self.N, draw)

    def _lifetimes(self, tau):
        """The event loop for every replicate at once.

        Each step fails exactly one unit in every replicate, so all replicates
        stay in step (``s`` survivors each) and one array operation per step
        does what the per-replicate loop does, with the same arithmetic and
        the same tie-break (the lowest-indexed surviving unit). Requires
        finite thresholds and positive, finite ``phi``, so that the failing
        unit always has a finite remaining time.
        """
        n, size = tau.shape
        thr = np.ascontiguousarray(tau.T)
        rows = np.arange(size)
        e = np.zeros((size, n))
        alive = np.ones((size, n), dtype=bool)
        t = np.zeros(size)
        for s in range(n, self.k - 1, -1):
            phi = self._phi_table[:, s - 1]
            remaining = np.where(alive, (thr - e) / phi, np.inf)
            w = np.argmin(remaining, axis=1)
            dt = remaining[rows, w]
            t += dt
            e = np.where(alive, e + phi * dt[:, None], e)
            alive[rows, w] = False
        return t

    def _lifetimes_by_sample(self, tau):
        """The event loop, one replicate at a time (any thresholds)."""
        n, size = tau.shape
        k, phi_tab = self.k, self._phi_table
        out = np.empty(size)
        for j in range(size):
            thr = tau[:, j]
            e = np.zeros(n)
            alive = np.ones(n, dtype=bool)
            t = 0.0
            s = n
            while s >= k:
                idx = np.flatnonzero(alive)
                phi = phi_tab[idx, s - 1]
                remaining = (thr[idx] - e[idx]) / phi
                w = int(np.argmin(remaining))
                dt = remaining[w]
                t += dt
                e[idx] += phi * dt
                alive[idx[w]] = False
                s -= 1
            out[j] = t
        return out

    def mean(self, mc_samples=None, seed=None, *, method=None):
        """Mean lifetime (MTTF) of the group.

        Exact (the Markov chain's mean) for Exponential units, and else
        numerical (the integral of the survival function). A group of other
        different units that can lose more than five has
        neither (see ``is_simulated``), and refuses, unless asked for an
        estimate: the mean of ``mc_samples`` new draws of ``random``.
        ``method="simulate"`` estimates it so whatever the group.

        Parameters
        ----------
        mc_samples : int, optional
            The number of draws to estimate the mean from, 10_000 by
            default: with ``method="simulate"``, or for a group with no
            exact mean. An exact mean draws nothing, and refuses it.
        seed : int or None, optional
            Seed for those draws (see ``random``), by default None.
            Refused as ``mc_samples`` is.
        method : {None, "exact", "simulate"}, optional
            As for ``StandbyModel.mean``.

        Returns
        -------
        float
            The mean lifetime, or its estimate.

        Raises
        ------
        NotImplementedError
            If the group has no exact mean and neither ``mc_samples`` nor
            ``seed`` is given (or ``method="exact"``).
        ValueError
            If ``method`` is not one of these, or ``mc_samples`` or ``seed``
            is given to an exact mean.
        """

        def exact() -> float:
            model: Any = self._sf_model
            if model is None:
                raise self._no_reliability("mean life")
            return float(np.ravel(model.mean())[0])

        return drawn_mean(
            self, "LoadSharingModel", exact, mc_samples, seed, method
        )

    def sf(self, x, *args, **kwargs):
        """Survival function (reliability) of the group.

        Evaluates the exact hypoexponential closed form, or, for other
        units, the numerical one. An RBD calls this for the
        node's reliability.

        Parameters
        ----------
        x : array_like
            The time(s).
        *args, **kwargs
            Passed on, with ``x``, to the underlying survival model.

        Returns
        -------
        float or numpy.ndarray
            The probability that the group survives beyond ``x``: an array
            for an array ``x``, and a numpy float for a scalar ``x``.

        Raises
        ------
        NotImplementedError
            For different units of which it can lose more than five (see
            ``is_simulated``).
        """
        if self._sf_model is None:
            raise self._no_reliability()
        return self._sf_model.sf(x, *args, **kwargs)

    def ff(self, x, *args, **kwargs):
        """Cumulative failure probability, ``1 - sf(x)``, to its own
        digits however small.

        Evaluated from the same survival function as ``sf``.

        Parameters
        ----------
        x : array_like
            The time(s).
        *args, **kwargs
            Passed on, with ``x``, to the underlying survival model.

        Returns
        -------
        float or numpy.ndarray
            The probability that the group has failed by ``x``, shaped as
            for ``sf``.

        Raises
        ------
        NotImplementedError
            As for ``sf``.
        """
        if self._sf_model is None:
            raise self._no_reliability()
        return self._sf_model.ff(x, *args, **kwargs)

    def df(self, x, continuous=False):
        """Failure density of the group: how fast its chance of having
        failed rises at time/s ``x``.

        It comes from what gives ``ff``, and is not a difference of it. At
        0 it is, as in surpyval, the chance that the group fails at
        once, where it may (units dead on arrival).

        Parameters
        ----------
        x : array_like
            The time(s).
        continuous : bool, optional
            Whether to give the density alone at 0 too, by default False.

        Returns
        -------
        float or numpy.ndarray
            The density at ``x``, shaped as for ``sf``.

        Raises
        ------
        NotImplementedError
            As for ``sf``, and where the group may fail at one given
            instant after 0 (a unit's life is always of one length, say):
            it has no density.
        """
        if self._sf_model is None:
            raise self._no_reliability()
        return node_density(self._sf_model, x, continuous)

    def cs(self, x, X):
        """Conditional survival ``R(x | X) = sf(X + x) / sf(X)``.

        The probability that the group survives a further ``x`` given it
        has already survived to age ``X``, computed from ``sf``.

        Parameters
        ----------
        x : float or array_like
            The further time(s) to survive.
        X : float or array_like
            The age(s) already survived.

        Returns
        -------
        float or numpy.ndarray
            The conditional survival, clipped to ``[0, 1]`` and 0 where
            ``sf(X)`` is 0: a float if ``x`` and ``X`` are both scalars,
            otherwise an array.
        """
        return conditional_survival(self, x, X)

    @property
    def is_simulated(self) -> bool:
        """Whether only simulations take the group: its units are
        different, not all Exponential, and it can lose more than five of
        them (or one never ages, or does at once, or may fail at one given
        instant), so no exact or numerical method gives its reliability,
        ``sf``, ``ff``, ``cs`` and ``mean()`` refuse, and a diagram with it
        is simulated."""
        return self._sf_model is None

    def _no_reliability(self, what: str = "reliability") -> Exception:
        """The refusal of a group with no exact or numerical ``what`` (see
        ``is_simulated``)."""
        own = (
            " Estimate it with mean(method='simulate', mc_samples=..., "
            "seed=...)."
            if what == "mean life"
            else ""
        )
        lost = self.N - self.k
        case = (
            f"different units, of which it can lose {lost}: up to "
            f"{UnlikeLoadSurvival.most} are worked out"
        )
        if lost <= UnlikeLoadSurvival.most:
            case = (
                "different units, one of which never ages, or does at once, "
                "or whose failures start or stop all at once"
            )
        return NotImplementedError(
            f"This LoadSharingModel ({case}) has no exact "
            f"or numerical {what}.{own} A diagram with it is simulated: "
            "random, mean(method='simulate') and unreliability_interval of a "
            "NonRepairableRBD, or availability and cost of a RepairableRBD."
        )
