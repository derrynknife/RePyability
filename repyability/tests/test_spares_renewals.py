"""The chances of so many replacements, from new and in a lead time in the long
run, against closed forms: a small one is as close as a large one."""

import warnings
from math import comb, inf

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd import _on_dates, _renewals, _spares

E = surv.Exponential.from_params
W = surv.Weibull.from_params
fixed = surv.ExactEventTime.from_params


def unit(reliability, repairability="instant", **preventive):
    spec = {"reliability": reliability, "repairability": repairability}
    if preventive:
        spec["preventive"] = preventive
    rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": spec})
    return _spares._replacements(rbd, "c", True)


def agree(ours, right):
    """Each of ``ours`` is within 0.1% of the ``right`` one, however small it
    is, but for the rounding of sums of chances of about 1."""
    right = np.array([float(x) for x in right])
    size = max(len(ours), len(right))
    ours, right = (np.pad(x, (0, size - len(x))) for x in (ours, right))
    off = np.abs(ours - right) - 1e-3 * right
    assert off.max() <= 2e-15, (off.argmax(), ours, right)


@pytest.mark.parametrize("lead", [90.0, 400.0, 1_300.0])
def test_lives_in_stages_are_counted_in_poisson_stages(lead):
    """A life of three stages, replaced in no time: what a replacement finds
    in the lead time before it is the stages in it, three by three; and a
    random time finds the unit in any of the three."""
    mp = pytest.importorskip("mpmath")
    model = unit(surv.Gamma.from_params([3.0, 0.03]))
    stage = [
        mp.exp(-0.03 * lead) * mp.mpf(0.03 * lead) ** j / mp.factorial(j)
        for j in range(300)
    ]
    used, found = _renewals.in_a_lead_time(model, lead)
    agree(found, [sum(stage[3 * s : 3 * s + 3]) for s in range(90)])
    stages = [mp.mpf(0)] * 3 + stage  # (so that before the first is none)
    agree(
        used,
        [
            sum(
                stages[3 + 3 * s - done + j]
                for done in range(3)
                for j in range(3)
            )
            / 3
            for s in range(90)
        ],
    )


@pytest.mark.parametrize(
    "age, repair, swap, time",
    [
        (inf, 17.0, 0.0, 104.0),
        (inf, 17.0, 0.0, 700.0),
        (inf, 17.0, 0.0, 2_000.0),
        (40.0, 0.0, 0.0, 40.0),
        (40.0, 0.0, 0.0, 30.0),
        (40.0, 0.0, 0.0, 263.0),
        (40.0, 17.0, 3.0, 201.7),
        (40.0, 55.0, 90.0, 48.0),  # still down at the end
        (40.0, 9.0, 60.0, 520.0),
    ],
)
def test_a_constant_rate_an_age_and_work_of_fixed_lengths(
    age, repair, swap, time
):
    """Failures at 1 in 100 hours, and a swap at an age, each down for a fixed
    time. The ``s``-th replacement comes after ``s`` lives, some of them of the
    age and the others under it, and the down times between them: the chance
    that ``k`` lives, all under the age, are over within a time is a sum of
    gamma ones, with those over the age taken off, one life at a time."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    rate = mp.mpf(1) / 100
    reaches = mp.exp(-rate * age) if age < inf else mp.mpf(0)
    model = (
        unit(E([0.01]), fixed(repair))
        if age == inf
        else unit(
            W([100.0, 1.0]),
            fixed(repair) if repair else "instant",
            interval=age,
            **({"duration": fixed(swap)} if swap else {}),
        )
    )

    def by(k, t):
        """The chance that ``k`` lives of any length are over before ``t``."""
        if t <= 0:
            return mp.mpf(0)
        return mp.gammainc(k, 0, rate * t, regularized=True) if k else 1

    def left(k, t):
        """How much of ``t`` is left after them, on average."""
        return t * by(k, t) - k / rate * by(k + 1, t)

    def under(each, k, t):
        """That of ``k`` lives which are all under the age."""
        return sum(
            (-1) ** i * comb(k, i) * reaches**i * each(k, t - (i and i * age))
            for i in range(k + 1 if age < inf else 1)
            if i == 0 or t > i * age
        )

    def after(each, s, t):
        """That of the ``s``-th replacement of a unit new at 0: ``j`` of the
        lives before the last reach the age, and the last does or not."""
        found = mp.mpf(0)
        for j in range(s if age < inf else 1):
            for last in range(2 if age < inf else 1):
                gone = (s - 1 - j) * repair
                if age < inf:
                    gone += j * (age + swap) + last * age
                found += (
                    comb(s - 1, j)
                    * reaches ** (j + last)
                    * under(each, s - j - last, t - gone)
                )
        return found

    def later(each, s, t):
        """That of the ``s``-th after a replacement, of either kind."""
        if s == 0:
            return each(0, t)
        return (1 - reaches) * after(each, s, t - repair) + reaches * after(
            each, s, t - swap
        )

    def followed(tail):
        """The chances of 0, 1, 2, ... from those of ``s`` or more."""
        tails = [mp.mpf(1)]
        while tails[-1] > 1e-20:
            tails.append(tail(len(tails)))
        return [a - b for a, b in zip(tails, [*tails[1:], 0])]

    time = mp.mpf(time)
    if repair:
        counted = _spares.count(model, float(time))
    else:  # (at a constant rate, work in no time is counted on its own)
        counted = _renewals.from_new(model, float(time))
    agree(counted, followed(lambda s: after(by, s, time)))
    used, found = _renewals.in_a_lead_time(model, float(time))
    agree(found, followed(lambda s: later(by, s, time)))
    cycle = (1 - reaches) * (1 / rate + repair) + reaches * swap
    agree(
        used,
        followed(
            lambda s: (later(left, s - 1, time) - later(left, s, time)) / cycle
        ),
    )


@pytest.mark.parametrize("time", [70.0, 200.0])
def test_the_error_falls_as_the_square_of_the_step(time):
    """Half the step takes three quarters of the error away."""
    model = unit(
        W([100.0, 2.5]),
        surv.LogNormal.from_params([1.0, 0.6]),
        interval=80.0,
        duration=E([0.5]),
    )
    longer = _renewals._longer(model, time) / model.mean_cycle
    for ask in ("from_new", "after_one", "from_any_time"):
        grids = []
        for steps in (64, 128, 256):
            grid = _renewals._Unit(model, time, steps)
            told = (longer,) if ask == "from_any_time" else ()
            grids.append(getattr(grid, ask)(*told)[:5])
        first, second = np.abs(np.diff(grids, axis=0)).sum(1)
        assert first / second == pytest.approx(4.0, rel=0.05), ask


def test_planned_work_that_takes_a_little_while_time_after_time():
    """A unit swapped every 7 hours, which never fails before, each swap of
    half an hour on average: the ``s``-th comes ``s`` times 7 hours and the
    swaps before it on."""
    mp = pytest.importorskip("mpmath")
    model = unit(fixed(1e4), E([1.0]), interval=7.0, duration=E([2.0]))
    end = 200.0
    mp.mp.dps = 40
    by = [
        mp.gammainc(s - 1, 0, 2 * max(end - 7.0 * s, 0.0), regularized=True)
        for s in range(2, 40)
    ]
    chances = [a - b for a, b in zip([1, 1, *by], [1, *by, 0])]
    agree(_spares.count(model, end), chances)


@pytest.mark.parametrize("end", [30.0, 100.0, 300.0, 1_000.5])
def test_block_replacement_that_takes_a_fixed_time_from_new(end):
    """Failures at a constant rate, repaired in no time, and a swap every 100
    hours that takes 4: one of each date before the end, and a Poisson count of
    failures in the time in service."""
    from scipy import stats

    model = unit(
        E([0.004]), policy="block", interval=100.0, duration=fixed(4.0)
    )
    dates = np.arange(100.0, end, 100.0)
    up = end - np.minimum(end - dates, 4.0).sum()
    failures = stats.poisson.pmf(np.arange(60), 0.004 * up)
    agree(_spares.count(model, end), np.append(0.0 * dates, failures))


def test_an_order_that_comes_at_once():
    """With no lead time there is never one on order."""
    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {"c": {"reliability": W([100.0, 2.0]), "repairability": E([0.1])}},
    )
    stock = rbd.spares_stock(0.0, fill_rate=0.9)["c"]
    assert (stock.stock, stock.fill_rate) == (1, 1.0)


@pytest.mark.parametrize("life", [1.0, 0.1, 1 / 3, 7.3, 24.0, 1e5 / 7])
def test_a_life_that_ends_just_as_the_time_does_is_outside_it(life):
    """A unit that always lasts as long: its seventh failure is no part of
    seven lives, in any unit of time, nor of those and the six repairs
    between; and from any other time, seven lives hold seven."""

    def surely(chances):
        found = int(np.argmax(chances))
        rest = np.delete(chances, found)
        assert chances[found] == pytest.approx(1.0, abs=1e-14)
        assert rest.max(initial=0.0) < 1e-14
        return found

    for repair, end in (("instant", 7.0), (fixed(life / 4), 8.5)):
        spec = {"reliability": fixed(life), "repairability": repair}
        rbd = RepairableRBD([("s", "c"), ("c", "t")], {"c": spec})
        assert surely(rbd.spares_demand(end * life)["c"].probabilities) == 6
        runs = rbd.spares_demand(
            end * life, method="simulate", mc_samples=2, seed=1
        )
        assert runs["c"].mean == 6.0
    used, found = _renewals.in_a_lead_time(unit(fixed(life)), 7 * life)
    assert (surely(used), surely(found)) == (7, 6)


@pytest.mark.parametrize(
    "policy, module", [("age", _renewals), ("block", _on_dates)]
)
def test_a_grid_that_runs_out_says_so(policy, module, monkeypatch):
    """Failures every two hours or so, repaired in minutes, on a grid that may
    not be made fine enough for them: it warns, naming the component."""
    spec = {
        "reliability": W([2.0, 2.0]),
        "repairability": E([10.0]),
        "preventive": {
            "policy": policy,
            "interval": 7.0,
            "duration": E([20.0]),
        },
    }
    rbd = RepairableRBD([("s", "pump"), ("pump", "t")], {"pump": spec})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        close = rbd.spares_demand(100.0)["pump"]
    for most in ("MOST_STEPS", "MOST_NEW"):
        if hasattr(module, most):
            monkeypatch.setattr(module, most, 1)
    with pytest.warns(UserWarning, match="The spares of 'pump' are counted"):
        rough = rbd.spares_demand(100.0)["pump"]
    assert rough.mean == pytest.approx(close.mean, rel=1e-2)
