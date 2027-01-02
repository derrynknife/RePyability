"""Standby groups of any number of units that wear, and units that share a
load, as a chain of their lives and repairs in stages (``_standby_stages``):
against a chain with every unit told apart, its rules written out here from
the guide's; against the pairs' own methods; and against the simulation."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm
from scipy.stats import uniform

from repyability import CCFGroup, RepairableRBD, Shocks
from repyability.rbd import _standby_stages

E = surv.Exponential.from_params
W = surv.Weibull.from_params
G = surv.Gamma.from_params
LN = surv.LogNormal.from_params
FIXED = surv.ExactEventTime.from_params

ONE = [("s", "a"), ("a", "t")]
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def group(life, repair, crews=None, key="standby", **arrangement):
    more = {} if crews is None else {"repair_crews": crews}
    unit = {"reliability": life, "repairability": repair, key: arrangement}
    return RepairableRBD(ONE, {"a": unit}, **more)


# -- every unit told apart ----------------------------------------------------


class Apart:
    """Units of lives of ``life`` and repairs of ``mend`` stages (each ``(how
    many, rate)``), in a list: ``("up", stage)``, ``("in repair", stage)``,
    ``("waits",)``, and spares ``("spare", stage)``. The repairs wait, and the
    spares are switched in, in the order of the list ``queue`` and ``ready``
    of a state."""

    def __init__(self, units, k, life, mend, crews, dormancy, switching):
        self.k, self.life, self.mend = k, life, mend
        self.crews = units if crews is None else crews
        self.dormancy, self.switching = dormancy, switching
        start = (("up", 0),) * k + (("spare", 0),) * (units - k)
        self.states = [(start, (), tuple(range(k, units)))]
        self.moves = []
        for state in self.states:
            for rate, after, fell in self._from(state):
                if after not in self.states:
                    self.states.append(after)
                self.moves.append((state, after, rate, fell))
        index = {state: i for i, state in enumerate(self.states)}
        size = len(self.states)
        self.rates, self.failures = np.zeros((2, size, size))
        for before, after, rate, fell in self.moves:
            i, j = index[before], index[after]
            self.rates[i, j] += rate
            self.failures[i, j] += rate * fell
        self.up = np.array([self._works(state) for state in self.states])
        self.generator = self.rates - np.diag(self.rates.sum(axis=1))

    def _works(self, state):
        return sum(unit[0] == "up" for unit in state[0]) == self.k

    def _from(self, state):
        units, queue, ready = state
        for i, unit in enumerate(units):
            stages, rate = self.mend if unit[0] == "in repair" else self.life
            if unit[0] == "waits" or (
                unit[0] == "spare" and not self.dormancy
            ):
                continue
            if unit[0] == "spare":
                rate = rate * self.dormancy
            if unit[1] + 1 < stages:
                on = (*units[:i], (unit[0], unit[1] + 1), *units[i + 1 :])
                yield rate, (on, queue, ready), False
                continue
            each, line, spares = list(units), list(queue), list(ready)
            if unit[0] == "in repair":
                if line:
                    each[line.pop(0)] = ("in repair", 0)
                if sum(u[0] == "up" for u in each) < self.k:
                    each[i] = ("up", 0)
                else:
                    each[i] = ("spare", 0)
                    spares.append(i)
                yield rate, (tuple(each), tuple(line), tuple(spares)), False
                continue
            busy = sum(u[0] == "in repair" for u in units)
            each[i] = ("in repair", 0) if busy < self.crews else ("waits",)
            if busy >= self.crews:
                line.append(i)
            if unit[0] == "spare":
                spares.remove(i)
                yield rate, (tuple(each), tuple(line), tuple(spares)), False
                continue
            here = tuple(each), tuple(line), tuple(spares)
            fell = self._works(state)
            if not spares:
                yield rate, here, fell
                continue
            yield rate * (1.0 - self.switching), here, fell
            first = spares.pop(0)
            each[first] = ("up", each[first][1])
            after = tuple(each), tuple(line), tuple(spares)
            yield rate * self.switching, after, False

    def long_run(self):
        equations = self.generator.T.copy()
        equations[0] = 1.0
        shares = np.linalg.solve(equations, np.eye(len(self.up))[0])
        return shares[~self.up].sum(), (shares @ self.failures).sum()

    def over(self, t):
        """The chance that it is down at ``t``, and its failures by then."""
        size = len(self.up)
        counted = np.zeros((size + 1, size + 1))
        counted[:-1, :-1] = self.generator
        counted[:-1, -1] = self.failures.sum(axis=1)
        row = expm(counted * t)[0]
        return row[:-1][~self.up].sum(), row[-1]

    def lasts(self, t):
        """The chance of no failure by ``t``."""
        ended = self.generator - self.failures
        return expm(ended * t)[0].sum()


ARRANGED = {
    "two, cold": (2, 1, None, 0.0, 1.0),
    "two, warm, a switch that may fail": (2, 1, None, 0.3, 0.8),
    "two, warm, one crew, a switch that may fail": (2, 1, 1, 0.3, 0.8),
    "three, one needed, one crew": (3, 1, 1, 0.0, 1.0),
    "three, two needed": (3, 2, None, 0.0, 0.9),
    "three, two needed, warm, one crew": (3, 2, 1, 0.4, 1.0),
    "three, one needed, warm, a switch that may fail": (3, 1, 2, 0.4, 0.7),
    "four, two needed, two crews": (4, 2, 2, 0.0, 0.9),
}


@pytest.mark.parametrize("case", sorted(ARRANGED))
@pytest.mark.parametrize("stages", [(2, 1), (3, 2)])
def test_against_every_unit_told_apart(case, stages):
    units, k, crews, dormancy, switching = ARRANGED[case]
    if units == 4 and stages == (3, 2):
        stages = (2, 2)
    life, mend = (stages[0], 0.02), (stages[1], 0.1)
    right = Apart(units, k, life, mend, crews, dormancy, switching)
    given = group(
        G([*life]),
        G([*mend]),
        crews,
        units=units,
        k=k,
        dormancy_factor=dormancy,
        switching_probability=switching,
    )
    down, failures = right.long_run()
    assert given.mean_unavailability() == pytest.approx(down, rel=2e-4)
    assert given.system_failure_frequency() == pytest.approx(
        failures, rel=2e-4
    )
    times = np.array([5.0, 40.0, 150.0, 1000.0])
    down, failures = np.transpose([right.over(t) for t in times])
    # (Of a pair these are its own method's, whose accuracy is another's.)
    assert given.point_unavailability(times) == pytest.approx(down, rel=1e-3)
    counts = [given.expected_failures(t) for t in times]
    assert counts == pytest.approx(failures, rel=1e-3)
    lasts = np.array([right.lasts(t) for t in times])
    first = given.first_failure_sf(times)
    assert 1.0 - first == pytest.approx(1.0 - lasts, rel=1e-6)


# -- lives of any kind --------------------------------------------------------

LIFE, MENDED = W([1000.0, 2.5]), LN([4.0, 0.7])
PAIRS = {
    "cold, one crew": (1, 0.0, 1.0),
    "cold, a crew each, a switch that may fail": (None, 0.0, 0.95),
    "warm, one crew": (1, 0.3, 1.0),
    "warm, a crew each": (None, 0.3, 1.0),
    "warm, one crew, a switch that may fail": (1, 0.3, 0.9),
    "warm, a crew each, a switch that may fail": (None, 0.3, 0.9),
}


def in_stages(crews, dormancy, switching):
    return _standby_stages.Group(
        2, 1, dormancy, switching, crews, None, LIFE, MENDED
    )


@pytest.mark.parametrize("case", sorted(PAIRS))
def test_against_the_pairs_own_methods(case):
    crews, dormancy, switching = PAIRS[case]
    pair = group(
        LIFE,
        MENDED,
        crews,
        units=2,
        k=1,
        dormancy_factor=dormancy,
        switching_probability=switching,
    )
    mine = _standby_stages.long_run(in_stages(crews, dormancy, switching))
    assert mine.unavailability == pytest.approx(
        pair.mean_unavailability(), rel=3e-4
    )
    assert mine.failure_frequency == pytest.approx(
        pair.system_failure_frequency(), rel=3e-4
    )
    if dormancy and switching < 1.0:
        return  # (Over time the pair is followed in stages itself.)
    curve = _standby_stages.over_time(
        in_stages(crews, dormancy, switching), 5000.0
    )
    times = np.array([20.0, 100.0, 400.0, 1200.0, 5000.0])
    assert curve.down_at(times) == pytest.approx(
        pair.point_unavailability(times), rel=1e-3
    )
    counts = [pair.expected_failures(t) for t in times]
    assert curve.events(times)["failures"] == pytest.approx(counts, rel=1e-3)


GROUPS = {
    "a warm pair, one crew, a switch that may fail": lambda: group(
        LIFE,
        MENDED,
        1,
        units=2,
        k=1,
        dormancy_factor=0.3,
        switching_probability=0.9,
    ),
    "a warm pair, a crew each, a switch that may fail": lambda: group(
        LIFE,
        MENDED,
        units=2,
        k=1,
        dormancy_factor=0.3,
        switching_probability=0.9,
    ),
    "two of three": lambda: group(LIFE, MENDED, units=3, k=2),
    "two of three, one crew, a switch that may fail": lambda: group(
        LIFE, MENDED, 1, units=3, k=2, switching_probability=0.9
    ),
    "one of three, one crew": lambda: group(
        LIFE, LN([5.0, 0.7]), 1, units=3, k=1
    ),
    "two of three, warm": lambda: group(
        LIFE, E([0.02]), units=3, k=2, dormancy_factor=0.4
    ),
    "three of four": lambda: group(W([1000, 1.5]), E([0.02]), units=4, k=3),
    "two of four, one crew": lambda: group(
        W([1000, 1.5]), E([0.01]), 1, units=4, k=2
    ),
    "a block of three, one crew": lambda: group(
        LIFE, MENDED, 1, key="identical", units=3, k=2
    ),
    "some never fail": lambda: group(
        W([1000, 2.5], lfp_p=0.8), MENDED, units=3, k=2
    ),
    "some repairs take no time": lambda: group(
        LIFE, LN([4.0, 0.7], f0=0.3), units=3, k=2
    ),
    "one crew, some repairs take no time": lambda: group(
        LIFE, LN([5.5, 0.7], f0=0.3), 1, units=3, k=1
    ),
}


@pytest.mark.parametrize("case", sorted(GROUPS))
def test_against_the_simulation(case):
    rbd, end, count = GROUPS[case](), 4000.0, 3_000
    with warnings.catch_warnings():
        # (Where the last levels are a little further apart than 1e-3.)
        warnings.filterwarnings("ignore", message=".*units of a standby")
        failures = rbd.expected_failures(end)
        down = rbd.mission_unavailability(end)
    drawn = rbd.simulate_timelines(end, mc_samples=count, seed=4).system
    for given, each in (
        (failures, np.asarray(drawn.failures, dtype=float)),
        (down, 1.0 - np.asarray(drawn.uptime) / end),
    ):
        error = each.std(ddof=1) / math.sqrt(count)
        assert abs(each.mean() - given) <= 5.0 * error
    times = np.array([500.0, 1500.0, 4000.0])
    lasts = rbd.first_failure_sf(times)
    seen = np.array([np.mean(drawn.first_failure > t) for t in times[:-1]])
    spread = np.sqrt(lasts * (1 - lasts) / count)[:-1]
    assert np.all(np.abs(seen - lasts[:-1]) <= 5.0 * spread + 3.0 / count)


def test_a_crew_goes_on_past_repairs_that_take_no_time():
    # Three units, one needed, the spares cold, and one crew. A unit fails at
    # the rate ``fails`` while one is up; a repair takes no time with the
    # chance ``f``, or an exponential time. With ``m`` down one is in repair
    # and ``m - 1`` wait: as it ends the crew takes one after another until
    # one of them takes time, so that ``j`` of them are back with it with the
    # chance ``f**j (1 - f)``, or all.
    fails, mends, f = 0.002, 0.01, 0.3
    rates = np.zeros((4, 4))
    rates[0, 1] = fails * (1 - f)
    rates[1, 2] = rates[2, 3] = fails
    for m in (1, 2, 3):
        for j in range(m - 1):
            rates[m, m - 1 - j] = mends * f**j * (1 - f)
        rates[m, 0] = mends * f ** (m - 1)
    balance = (rates - np.diag(rates.sum(axis=1))).T
    balance[0] = 1.0
    steady = np.linalg.solve(balance, [1.0, 0.0, 0.0, 0.0])
    # (By stages, as its repairs are not exponential.)
    rbd = group(E([fails]), W([1 / mends, 1.0], f0=f), 1, units=3, k=1)
    np.testing.assert_allclose(rbd.mean_unavailability(), steady[3], rtol=1e-3)
    np.testing.assert_allclose(
        rbd.system_failure_frequency(), steady[2] * fails, rtol=1e-3
    )


@pytest.mark.parametrize("units, crews", [(3, 1), (4, 1), (4, 2)])
def test_no_crew_waits_beside_a_unit_that_does(units, crews):
    life, repair = LIFE, LN([5.5, 0.7], f0=0.3)
    of = _standby_stages.Group(units, 1, 0.0, 0.9, crews, None, life, repair)
    chain = _standby_stages.Staged(of, _standby_stages.LEVELS[0], sized=True)
    for place in chain.places:
        if _standby_stages.WAITS in place:
            assert place.count(_standby_stages.REPAIRED) == crews


def test_units_that_share_a_load():
    # Under twice the load a unit ages faster than the clock.
    rng = np.random.default_rng(1)
    load = np.repeat([1.0, 2.0], 150)
    life = surv.WeibullAFT.fit(x=1000.0 * rng.weibull(2.5, 300) / load, Z=load)
    rbd = group(life, MENDED, key="load_sharing", units=2, k=1, load=2.0)
    times, count = np.array([100.0, 300.0, 700.0, 1500.0]), 20_000
    given = rbd.first_failure_sf(times)
    drawn = rbd.first_failure_sf(
        times, method="simulate", mc_samples=count, seed=2
    )
    spread = np.sqrt(given * (1 - given) / count)
    assert np.all(np.abs(given - drawn) <= 5.0 * spread)


# -- in a diagram -------------------------------------------------------------


def beside():
    unit = {"reliability": LIFE, "repairability": MENDED}
    wears = {"reliability": W([700.0, 2.0]), "repairability": MENDED}
    return {
        "a unit that wears": lambda: RepairableRBD(
            PAIR, {"a": {**unit, "standby": {}}, "b": wears}
        ),
        "before a unit that wears": lambda: RepairableRBD(
            [("s", "a"), ("a", "b"), ("b", "t")],
            {"a": {**unit, "standby": {}}, "b": wears},
        ),
        "two that shocks fail": lambda: RepairableRBD(
            PAIR,
            {"a": unit, "b": unit},
            ccf_groups=[CCFGroup(["a", "b"], Shocks(0.0005, 0.5))],
        ),
        "shocks, one mended at once": lambda: RepairableRBD(
            PAIR,
            {"a": unit, "b": {**wears, "repairability": "instant"}},
            ccf_groups=[CCFGroup(["a", "b"], Shocks(0.0005, 0.5))],
        ),
    }


@pytest.mark.parametrize("case", sorted(beside()))
def test_a_first_failure_against_the_simulation(case):
    rbd = beside()[case]()
    times, count = np.array([300.0, 1000.0, 4000.0]), 5_000
    # (Three units, all told, take more states than two levels at 1e-3.)
    given = rbd.first_failure_sf(times, rtol=1e-2)
    drawn = rbd.first_failure_sf(
        times, method="simulate", mc_samples=count, seed=6
    )
    spread = np.sqrt(given * (1 - given) / count)
    assert np.all(np.abs(given - drawn) <= 5.0 * spread + 3.0 / count)
    route = rbd.analysis_routes()["first_failure_sf"]
    assert (route.route, route.solver) == ("numerical", "phases")


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_no_unit_of_time_changes_it(unit):
    def rbd(u):
        return group(W([1000 * u, 2.5]), E([0.02 / u]), units=3, k=2)

    times = np.array([50.0, 900.0, 3000.0])
    assert rbd(unit).mean_unavailability() == pytest.approx(
        rbd(1.0).mean_unavailability(), rel=1e-6
    )
    assert rbd(unit).point_unavailability(times * unit) == pytest.approx(
        rbd(1.0).point_unavailability(times), rel=1e-6
    )


def test_what_is_refused():
    dead = group(W([1000, 2.5], f0=0.1), MENDED, units=3, k=2)
    many = group(LIFE, MENDED, units=8, k=5)
    for rbd, why in ((dead, "dead on arrival"), (many, "states")):
        for call in (
            rbd.mean_availability,
            lambda rbd=rbd: rbd.point_availability(10.0),
            lambda rbd=rbd: rbd.first_failure_sf(10.0),
        ):
            with pytest.raises(NotImplementedError, match=why):
                call()
        routes = rbd.analysis_routes()
        assert routes["mean_availability"].route == "refused"
        assert routes["first_failure_sf"].route == "refused"
    # A fixed repair's end is as sharp over time, but not in the long run.
    sharp = group(LIFE, FIXED([50.0]), units=3, k=2)
    assert 0.0 < sharp.mean_unavailability() < 0.01
    with pytest.raises(NotImplementedError, match="no density"):
        sharp.point_unavailability(500.0)


def test_a_value_that_does_not_settle_warns(monkeypatch):
    monkeypatch.setattr(_standby_stages, "RTOL", 1e-9)
    monkeypatch.setattr(_standby_stages, "LEVELS", _standby_stages.LEVELS[:2])
    _standby_stages._long_run.cache_clear()
    with pytest.warns(RuntimeWarning, match="two levels in a row"):
        group(LIFE, MENDED, units=3, k=2).mean_unavailability()
    _standby_stages._long_run.cache_clear()
    # One level alone says nothing of how close it is.
    monkeypatch.setattr(_standby_stages, "LEVELS", _standby_stages.LEVELS[:1])
    with pytest.warns(RuntimeWarning, match="only one could be taken"):
        group(LIFE, MENDED, units=3, k=2).mean_unavailability()
    _standby_stages._long_run.cache_clear()


@pytest.mark.parametrize("mu", [7.0, 8.0])
def test_a_chance_lost_to_rounding_is_never_below_0(mu):
    # Two more lives of hundreds of hours at the least, ended within one
    # repair of ten: below 1e-30, which no chain of them can tell from 0.
    rbd = group(LN([mu, 0.5]), LN([2.3, 0.5]), units=3)
    assert 0.0 <= rbd.mean_unavailability() < 1e-17
    assert 0.0 <= rbd.system_failure_frequency() < 1e-17


def test_slopes_against_exponential_units():
    # A Weibull life of shape 1, moved in its scale, is an exponential one:
    # the slope is that of the exact chain.
    options = dict(units=3, k=2, dormancy_factor=0.3)
    rbd = group(W([1000.0, 1.0]), G([1.0, 0.05]), **options)
    with pytest.warns(UserWarning, match="no slope"):
        slopes = rbd.parameter_sensitivity()["a"]
    exact = group(E([1e-3]), E([0.05]), **options).parameter_sensitivity()["a"]
    rate, mended = "reliability.failure_rate", "repairability.failure_rate"
    assert slopes["reliability.alpha"] == pytest.approx(
        -exact[rate] / 1000.0**2, rel=1e-6
    )
    assert slopes["repairability.beta"] == pytest.approx(
        exact[mended], rel=1e-6
    )
    assert slopes["standby.dormancy_factor"] == pytest.approx(
        exact["standby.dormancy_factor"], rel=1e-6
    )
    # Stages leave out so small a change of a shape.
    assert math.isnan(slopes["reliability.beta"])
    assert math.isnan(slopes["repairability.alpha"])


def test_slopes_of_units_that_wear_keep_the_unit_of_time():
    # Twice the lives and the repairs are the same in twice the time.
    rbd = group(LIFE, W([30.0, 1.5]), units=3, k=2)
    with pytest.warns(UserWarning, match="no slope"):
        slopes = rbd.parameter_sensitivity()["a"]
    assert 1000.0 * slopes["reliability.alpha"] == pytest.approx(
        -30.0 * slopes["repairability.alpha"], rel=1e-6
    )
    life = 1000.0 * np.exp([-0.05, 0.05])
    down = [
        group(
            W([each, 2.5]), W([30.0, 1.5]), units=3, k=2
        ).mean_unavailability()
        for each in life
    ]
    apart = -rbd.mean_unavailability() * np.log(down[1] / down[0]) / 0.1
    assert 1000.0 * slopes["reliability.alpha"] == pytest.approx(
        apart, rel=2e-3
    )


def test_the_counts_go_on_from_one_stretch_of_time_to_the_next():
    # Each stretch is worked out by itself: a short window across where one
    # begins counts what comes in it, and not how far the two are apart.
    group_ = _standby_stages.Group(3, 2, 0.0, 1.0, 1, None, LIFE, MENDED)
    curve = _standby_stages.over_time(group_, 3000.0)
    begins = curve.spans[0].begins
    assert 0.0 < begins < 3000.0
    edges = begins + np.array([-0.01, 0.01])
    for kind, rate in (
        ("failures", curve.intensity(edges)),
        ("corrective", curve._at(edges)[4]),
    ):
        counts = curve.events(edges)[kind]
        assert np.diff(counts)[0] == pytest.approx(
            0.02 * rate.mean(), rel=5e-3
        )


def test_no_value_goes_by_what_was_asked_before():
    # A stretch of time far before the others is worked out as it is asked
    # for, and changes nothing that is asked for afterwards.
    rbd = group(
        W([1000.0, 2.5]),
        W([300.0, 1.5]),
        units=2,
        dormancy_factor=0.5,
        switching_probability=0.9,
    )
    _standby_stages._over_time.cache_clear()
    _standby_stages._AT_REST.clear()
    times = [5.0, 50.0]
    first = rbd.expected_failures(times)
    assert rbd.point_unavailability(1e-3) >= 0.0
    assert np.array_equal(rbd.expected_failures(times), first)


@pytest.mark.parametrize("case", ["two of three", "a warm pair"])
def test_what_simulates_by_default_still_does(case, monkeypatch):
    # Following a group in stages over time may take a minute: a run by
    # default never starts to, of the group alone or in a nested diagram.
    arrangement = dict(units=3, k=2)
    if case == "a warm pair":
        arrangement = dict(
            units=2, dormancy_factor=0.3, switching_probability=0.9
        )
    alone = group(LIFE, MENDED, **arrangement)
    valve = {"reliability": E([1e-3]), "repairability": E([0.1])}
    nested = RepairableRBD(
        [("s", "g"), ("g", "v"), ("v", "t")], {"g": alone, "v": valve}
    )

    def never(*_):
        raise AssertionError("followed in stages")

    monkeypatch.setattr(_standby_stages, "over_time", never)
    options = dict(mc_samples=50, seed=3)
    given = alone.availability(2000.0, **options)
    plain = alone.availability(2000.0, control_variate=False, **options)
    assert given.mean_availability == plain.mean_availability
    assert np.array_equal(given.availability, plain.availability)
    beside = nested.availability(2000.0, **options)
    assert beside.mean_availability_interval().method == "conditional"
    assert nested.compare(alone, 2000.0, **options).standard_error > 0.0
    assert alone.maintenance_effect(2000.0, **options).method == "simulated"
    for route in ("compare", "maintenance_effect", "availability"):
        assert alone.analysis_routes()[route].route == "simulated"
    with pytest.raises(AssertionError, match="followed in stages"):
        alone.maintenance_effect(2000.0, method="exact")


def test_a_curve_that_has_settled_is_its_group_s_for_ever():
    # To the last digit the one that is worked out for a later horizon.
    group_ = _standby_stages.Group(2, 1, 0.3, 0.9, 1, None, LIFE, MENDED)
    short = _standby_stages.over_time(group_, 30_000.0)
    assert short.settle < 30_000.0
    assert _standby_stages.over_time(group_, 1e6) is short
    long = _standby_stages.StagedCurve(group_, 1e6)
    x = np.array([5.0, 300.0, 5000.0, 1e5, 9e5])
    assert np.array_equal(long._at(x), short._at(x))


def test_a_range_over_time_is_refused_at_once(monkeypatch):
    # It would follow the group afresh for each of many draws; not where
    # another component's models are drawn, which leave its curve as it is.
    trio = {"reliability": LIFE, "repairability": MENDED}
    trio["standby"] = {"units": 2, "dormancy_factor": 0.3}
    trio["standby"]["switching_probability"] = 0.9
    valve = {"reliability": W([3000.0, 1.5]), "repairability": E([0.1])}
    rbd = RepairableRBD(
        [("s", "g"), ("g", "v"), ("v", "t")], {"g": trio, "v": valve}
    )

    def of(node):
        return {node: {"reliability": {"alpha": uniform(900.0, 200.0)}}}

    options = dict(n_draws=3, seed=1)
    found = rbd.point_availability_uncertainty(500.0, of("v"), **options)
    assert found.samples.shape == (3,)
    assert rbd.mean_availability_uncertainty(of("g"), **options).nominal > 0.9

    def never(*_):
        raise AssertionError("followed in stages")

    monkeypatch.setattr(_standby_stages, "over_time", never)
    for refused in (
        lambda: rbd.point_availability_uncertainty(500.0, of("g"), **options),
        lambda: rbd.mission_availability_uncertainty(
            500.0, of("g"), **options
        ),
        lambda: rbd.expected_npv_uncertainty(
            500.0, of("g"), discount_rate=0.01, **options
        ),
        lambda: rbd.uncertainty_importance(
            500.0,
            of("g"),
            of="point_availability",
            method="sobol",
            **options,
        ),
    ):
        with pytest.raises(NotImplementedError, match="afresh for each draw"):
            refused()


def test_a_guaranteed_life_over_time_is_followed_or_refused():
    # Just after none can have failed no level follows a stretch to its end
    # alone: whole lives are followed, with a warning; what no level takes at
    # all is a refusal, and not an error from within.
    rbd = group(
        W([700.0, 3.2], gamma=100.0),
        G([3.0, 0.1]),
        1,
        units=3,
        k=2,
        switching_probability=0.9,
    )
    times, count = np.array([80.0, 350.0, 900.0]), 40_000
    with pytest.warns(RuntimeWarning, match="two levels in a row"):
        failures = rbd.expected_failures(times)
    assert failures[0] == 0.0
    for end, given in zip(times[1:], failures[1:]):
        drawn = rbd.simulate_timelines(end, mc_samples=count, seed=8).system
        each = np.asarray(drawn.failures, dtype=float)
        error = each.std(ddof=1) / math.sqrt(count)
        assert abs(each.mean() - given) <= 5.0 * error


def test_what_no_level_follows_over_time_is_a_refusal(monkeypatch):
    rbd = group(W([900.0, 2.0]), MENDED, units=3, k=2)
    _standby_stages._over_time.cache_clear()
    _standby_stages._AT_REST.clear()

    def never(*_, **__):
        raise _standby_stages.Unaffordable("Too many states")

    monkeypatch.setattr(_standby_stages, "_Over", never)
    with pytest.raises(NotImplementedError, match="simulate it"):
        rbd.point_unavailability(500.0)
