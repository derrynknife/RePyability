"""When to replace a part in service next (#319, UC-12 of this package's
``README.md``): now, at one of the scheduled outages, at a planned
replacement between them, or at its failure.

Each choice is costed from the part's age ``a`` to its replacement: its
expected cost, less the time it serves valued at ``g``, the long-run cost
a unit of time of how the position is run (the baseline): the part's
[`optimal_replacement_policy`][repyability.NonRepairable.optimal_replacement_policy],
or the policy given, a
[`CalendarPolicy`][repyability.CalendarPolicy] where cheap shuts keep
coming (#348),

    cost(u, price) = price S(u) + failure (1 - S(u)) - g ∫₀ᵘ S,

with ``S(u) = R(a + u) / R(a)``, the chance the part is working ``u`` from
now (``R(u)`` for a new one, which may be dead on arrival; replacing now
costs its price). With a policy chosen at a continuous
discount ``r`` (its ``discount_rate``), each choice is discounted at that
rate and ``g`` is the policy's equivalent annual cost (Fox, 1966): with
``M(u) = ∫₀ᵘ exp(-r t) S(t) dt``,

    cost(u, price) = price exp(-r u) S(u)
                     + failure (1 - exp(-r u) S(u) - r M(u)) - g M(u),

the present value of the choice and of the policy after it, less the
policy's present value from now (``g / r``), as the policy is the same
whenever the part is replaced. At ``r = 0`` it is the cost above.

The time the part serves is time a new part would otherwise serve,
which ``g`` values: this is the relative value of the renewal-reward
process, a new part taken to be worth the same
whenever it is fitted. With no outages and the age replacement's rate,
replacing now is the best from the optimal replacement age exactly.

A part some of whose units never fail may never be replaced. Discounted,
its cost run to failure is the one above. At ``r = 0`` its mean life is
endless: worth more than any cost where ``g`` is more than 0 (``-inf``),
and where ``g`` is 0 (the policy costs nothing in the long run: sooner or
later a unit that never fails is in, and stays) run to failure costs
``failure (1 - 1 / R(a))``, what the cost above comes to as ``r`` falls
to 0: a new part fails before ``a``, costs ``failure`` and is replaced by
a new one, or is as this one is, so this one costs ``failure F(a) / R(a)``
less than a new one. (A life with an infinite mean is no different.)

A planned replacement is one later than now, costed at its best time.
But for what the part's age alone gives, the cost of keeping it from
``a`` to an age ``x`` is a function of ``x``, so the ages worth waiting
for are the same whatever the part's age: they are found once, working
back over ages spaced to the life (``_ages_to_scan``) what a part of each
costs if it waits, for the best later one of them or for its failure, and
refined between their neighbours. The best for a part is then the
cheapest of those past its age and of running it to failure. Where its
cost is lowest as soon as possible (no later time beats replacing at
once, as for a part past its optimal age), replacing at once is replacing
now, and costs what that does, ``now_cost``: the planned choice is then
replacing now (time 0, at ``now_cost``), never a planned price at time
0 that ``now_cost`` contradicts; ``now`` is True exactly when the best
choice is at time 0. A planned replacement with a lead time is a
scheduled outage at that time. Each later choice's break-even age (the
youngest at which a part that works is replaced now for no more) is
found between two of the same ages, up to the one a new part reaches with
a chance of ``_FAR``, then halved down to.
"""

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from repyability.maintenance import _options
from repyability.rbd._mean_lifetime import _pieces
from repyability.rbd.results import _ResultMapping
from repyability.utils import checks
from repyability.utils.roots import last_within

#: The chance of a new part outliving the oldest age a break-even age is
#: looked for at.
_FAR = 1e-3
#: The ages looked at, a decade.
_DENSITY = 50


@dataclass
class ReplacementChoice(_ResultMapping):
    """One choice of when to replace a part next: an entry of
    [`NextReplacement`][repyability.NextReplacement].

    Attributes
    ----------
    kind : str
        ``"now"``, ``"outage"`` (at one of the scheduled outages),
        ``"planned"`` (a planned replacement at its best time) or
        ``"failure"`` (run to failure).
    time : float
        When, from now: 0 for now, the outage's time, the planned
        replacement's best time (0 where no later time beats replacing
        at once, which is then replacing now, at ``now_cost``; ``inf``
        if none beats running to failure), ``inf`` at failure.
    price : float
        What the replacement costs if the part has not failed by then (at
        failure, the failure price).
    cost : float
        The expected cost until the part is replaced (at the failure price
        if it fails first), less the time it serves at ``cost_rate``: the
        lowest is the best. Where some units never fail, the cost at
        failure counts what one that is never replaced saves (``-inf``
        where its service is worth something for ever: undiscounted, at a
        ``cost_rate`` more than 0).
    break_even_age : float or None
        The youngest age at which replacing now a part that works costs no
        more than this choice (``inf``: no age up to the one a new part
        reaches with a chance of 0.1%). None for replacing now.
    """

    kind: str
    time: float
    price: float
    cost: float
    break_even_age: Optional[float]


@dataclass
class NextReplacement(_ResultMapping):
    """When to replace a part in service next: returned by
    [`NonRepairable.optimal_next_replacement`][repyability.NonRepairable.optimal_next_replacement].

    Attributes
    ----------
    age : float
        The part's age now.
    best : ReplacementChoice
        The cheapest choice (on a tie, the earlier in ``choices``).
    now : bool
        Whether the best is to replace it now.
    choices : list of ReplacementChoice
        Every choice: now, each outage by its time, a planned replacement at
        its best time, and run to failure.
    replace_from_age : float
        The age from which replacing now beats every later choice: the
        largest break-even age.
    cost_rate : float
        The value of a unit of the part's service, the baseline: the
        long-run cost a unit of time of the policy given, or of the part's
        [`optimal_replacement_policy`][repyability.NonRepairable.optimal_replacement_policy];
        for a policy chosen at a discount, its equivalent annual cost
        (``eac``).
    discount_rate : float
        The continuous rate a unit of time each choice is discounted at:
        the policy's ``discount_rate`` (0 for one with none).
    """

    age: float
    best: ReplacementChoice
    now: bool
    choices: List[ReplacementChoice]
    replace_from_age: float
    cost_rate: float
    discount_rate: float = 0.0


def _amount(value, name: str) -> float:
    """``value`` as a cost: a finite number, at least 0."""
    if not (checks.is_number(value) and 0.0 <= float(value) < math.inf):
        raise ValueError(
            f"{name} must be a number, at least 0; got {value!r}."
        )
    return float(value)


def _time(value, name: str) -> float:
    """``value`` as a time from now: a finite number, more than 0."""
    if not (checks.is_number(value) and 0.0 < float(value) < math.inf):
        raise ValueError(
            f"{name} must be a time from now, a number more than 0; "
            f"got {value!r}."
        )
    return float(value)


def _coming(outages) -> list:
    """The scheduled outages as (time, price) pairs, by time."""
    if isinstance(outages, (str, bytes)) or not hasattr(outages, "__iter__"):
        raise TypeError(
            "scheduled_outages must be a list of (time from now, price) "
            f"pairs; got {outages!r}."
        )
    coming = []
    for outage in outages:
        pair = () if isinstance(outage, (str, bytes)) else tuple(outage)
        if len(pair) != 2:
            raise TypeError(
                "each scheduled outage must be a (time from now, price) "
                f"pair; got {outage!r}."
            )
        coming.append(
            (
                _time(pair[0], "the time of a scheduled outage"),
                _amount(pair[1], "the price at a scheduled outage"),
            )
        )
    return sorted(coming)


class _Life:
    """A part's life, priced: what each choice costs from an age, its
    service valued at ``rate`` a unit of time, discounted at ``discount``
    (0: not)."""

    def __init__(self, part, age: float, rate: float, discount: float):
        self.part, self.rate, self.discount = part, rate, discount
        #: The oldest age a break-even age is looked for at.
        self.oldest = _options.last_failure(part, _FAR)
        # The ages looked at go on to where a part has all but surely
        # failed, one of the age now too, or a cost is discounted away.
        end = max(
            a + _options.last_failure(part, _options.FAILED_BY, a)
            for a in (0.0, age)
        )
        if discount > 0.0:
            old = max(age, self.oldest)
            end = min(end, old + _options.REACH / discount)
        self.ages = np.union1d(
            _options._ages_to_scan(part, end, _DENSITY), [self.oldest]
        )
        #: What running a part to failure costs from the last of them.
        self.last = 0.0
        if self._survival(self.ages[-1])[0] > 0.0:
            self.last = self.keep(float(self.ages[-1]), math.inf, 0.0)

    def keep(self, age: float, until: float, price: float) -> float:
        """The cost of keeping a part ``age`` old to ``until`` from now
        (``inf``: to its failure), then replacing it at ``price``."""
        kept, failed, served = _options._cycle(
            self.part, until, self.discount, age
        )
        if math.isinf(served) and not self.rate > 0.0:
            # The limit as the discount falls to 0: see the module's notes.
            from repyability.non_repairable import _from

            surviving, _ = _from(self.part, age)
            return self.part.cu * (1.0 - 1.0 / surviving)
        return price * kept + self.part.cu * failed - self.rate * served

    def _survival(self, ages) -> np.ndarray:
        return np.ravel(
            np.asarray(self.part.reliability_function(ages), dtype=float)
        )

    def _back(self, ages, last: float, price: float = math.inf) -> np.ndarray:
        """``keep`` for a part that works at each of ``ages``, to the last
        of them, where what is left costs ``last``: or, at a ``price``, to
        the best of the later ones to replace it at."""
        r = self.discount
        starts, ends = ages[:-1], ages[1:]

        def lasting(x: np.ndarray) -> np.ndarray:
            since = x.reshape(starts.size, -1) - starts[:, None]
            return np.exp(-r * since).ravel() * self._survival(x)

        def given(chance: np.ndarray) -> np.ndarray:
            # That a part works at each start (none does past the life).
            up = working[:-1]
            return np.divide(chance, up, out=np.zeros(up.size), where=up > 0.0)

        working = self._survival(ages)
        kept = np.exp(-r * (ends - starts)) * given(working[1:])
        served = given(_pieces(lasting, starts, ends)[0])
        cells = self.part.cu * (1.0 - kept - r * served) - self.rate * served
        costs = [last]
        for cell, on in zip(cells[::-1].tolist(), kept[::-1].tolist()):
            costs.append(cell + on * min(price, costs[-1]))
        return np.array(costs[::-1])

    def worth_waiting_for(self, price: float) -> List[float]:
        """The ages to replace a part at, at ``price``, that are cheaper
        than every later one and than its failure, youngest first: the
        best for a part of any age is among those past it."""
        waiting = self._back(self.ages, self.last, price)
        pays = waiting < price
        ages = []
        for i in map(int, np.flatnonzero(pays[:-1] & ~pays[1:]) + 1):
            before = float(self.ages[i - 1])
            _, age, _ = _options._refined(
                self.part,
                self.ages,
                i,
                lambda x: self.keep(before, x - before, price),
            )
            ages.append(age)
        return ages

    def best_wait(self, age: float, ages, price: float) -> tuple:
        """The best time from now to replace a part ``age`` old at
        ``price``, later than at once, and its cost: at one of ``ages``
        (``worth_waiting_for``), or at its failure (``inf``)."""
        waits = [at - age for at in ages if at > age] + [math.inf]
        cost, wait = min((self.keep(age, u, price), u) for u in waits)
        return wait, cost

    def _youngest(self, ages, costs, least: float, keep) -> float:
        """The youngest age at which a part that works costs at least
        ``least``, by ``costs`` at each of ``ages`` (from 0) and ``keep``
        at any age between; ``inf`` where none does by ``oldest``."""
        dear = np.flatnonzero((costs >= least) & (ages <= self.oldest))
        if not dear.size:
            return math.inf
        i = int(dear[0])
        if i == 0:
            return 0.0
        return last_within(
            lambda age: keep(age) < least, float(ages[i - 1]), float(ages[i])
        )

    def even_with_outage(self, now: float, wait: float, price: float) -> float:
        """The break-even age of an outage ``wait`` from now."""
        ages = self.ages[self.ages <= self.oldest]
        every = np.union1d(self.ages, ages + wait)
        costs, working = self._back(every, 0.0), self._survival(every)
        at = np.searchsorted(every, ages)
        then = np.searchsorted(every, ages + wait)
        kept = np.exp(-self.discount * wait) * working[then] / working[at]
        return self._youngest(
            ages,
            costs[at] + kept * (price - costs[then]),
            now,
            lambda age: self.keep(age, wait, price),
        )

    def even_with_failure(self, now: float) -> float:
        """The break-even age of running a part to failure."""
        return self._youngest(
            self.ages,
            self._back(self.ages, self.last),
            now,
            lambda age: self.keep(age, math.inf, 0.0),
        )

    def even_with_planned(self, now: float, ages, price: float) -> float:
        """The break-even age of a planned replacement at its best time:
        up to the best of ``ages`` (``worth_waiting_for``) for a new part,
        at that one."""
        best, _ = self.best_wait(0.0, ages, price)
        if math.isinf(best):
            return self.even_with_failure(now)
        before = np.union1d(self.ages[self.ages < best], [best])
        # (At a cost of ``price`` or more, it is replacing now.)
        return self._youngest(
            before,
            self._back(before, price),
            min(now, price),
            lambda age: self.keep(age, best - age, price),
        )


def _baseline(part, policy) -> tuple:
    """The long-run cost a unit of time of ``policy`` (a
    ``CalendarPolicy`` or a ``MaintenancePolicy``), or of the part's
    optimal replacement policy if none is given, and the continuous
    discount rate its choices are discounted at: for a policy chosen at
    a discount, its equivalent annual cost and its rate (else 0)."""
    from repyability.maintenance import CalendarPolicy, MaintenancePolicy

    if policy is None:
        policy = part.optimal_replacement_policy()
    elif not isinstance(policy, (CalendarPolicy, MaintenancePolicy)):
        what = "its cost rate" if checks.is_number(policy) else "this"
        raise TypeError(
            "policy must be the policy whose long-run cost rate values the "
            "time the part serves: a CalendarPolicy "
            "(optimal_opportunity_policy) or a MaintenancePolicy "
            f"(optimal_replacement_policy), not {what}; got {policy!r}."
        )
    discount = float(getattr(policy, "discount_rate", 0.0) or 0.0)
    if discount > 0.0:
        return _amount(policy.eac, "the equivalent annual cost of policy"), (
            discount
        )
    return _amount(policy.cost_rate, "the cost rate of policy"), 0.0


#: ``planned``'s default: the part's planned cost.
_PART = "part"


def optimal_next_replacement(
    part,
    age,
    *,
    now_cost=None,
    scheduled_outages=(),
    policy=None,
    planned=_PART,
    rate=None,
    discount_rate=0.0,
) -> NextReplacement:
    """The work of ``NonRepairable.optimal_next_replacement`` (see
    there). ``planned`` prices a planned replacement on any day (None: no
    such choice) and ``rate`` gives the baseline directly, for a site's
    shuts on real dates, with ``discount_rate`` the continuous rate its
    choices are discounted at."""
    if isinstance(planned, str) or now_cost is None:
        part._require_costs()
    elif not hasattr(part, "cu"):
        part._require_costs()
    planned_price = part.cp if isinstance(planned, str) else planned
    if part.model_parameterization not in ("parametric", "degradation"):
        raise NotImplementedError(
            "optimal_next_replacement needs a life with a survival function "
            "in closed form (a surpyval parametric distribution, mixture or "
            "degradation process); this part's is "
            f"{part.model_parameterization}."
        )
    if not (checks.is_number(age) and 0.0 <= float(age) < math.inf):
        raise ValueError(f"age must be a number, at least 0; got {age!r}.")
    age = float(age)
    now = part.cp if now_cost is None else _amount(now_cost, "now_cost")
    coming = _coming(scheduled_outages)
    if rate is None:
        rate, discount = _baseline(part, policy)
    else:
        rate = _amount(rate, "rate")
        discount = _amount(discount_rate, "discount_rate")
    life = _Life(part, age, rate, discount)

    choices = [ReplacementChoice("now", 0.0, now, now, None)]
    for time, price in coming:
        choices.append(
            ReplacementChoice(
                "outage",
                time,
                price,
                life.keep(age, time, price),
                life.even_with_outage(now, time, price),
            )
        )
    if planned_price is not None:
        ages = life.worth_waiting_for(planned_price)
        time, cost = life.best_wait(age, ages, planned_price)
        price = planned_price
        if not cost < price:
            # Lowest as soon as possible: replacing now, at now_cost.
            time, price, cost = 0.0, now, now
        even = life.even_with_planned(now, ages, planned_price)
        choices.append(ReplacementChoice("planned", time, price, cost, even))
    choices.append(
        ReplacementChoice(
            "failure",
            math.inf,
            part.cu,
            life.keep(age, math.inf, part.cu),
            life.even_with_failure(now),
        )
    )
    # On a tie, the earlier choice; a planned replacement that never pays
    # is running to failure.
    best = min(
        choices,
        key=lambda c: (c.cost, c.kind == "planned" and c.time == math.inf),
    )
    return NextReplacement(
        age,
        best,
        best.kind == "now",
        choices,
        max(c.break_even_age for c in choices if c.break_even_age is not None),
        rate,
        discount,
    )
