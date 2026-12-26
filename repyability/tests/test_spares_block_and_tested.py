"""Spares of block-replaced and tested components (#147): a block-replaced
component's replacements counted block interval by block interval, and a
tested one's on the lattice of its tests (whatever its tests and repairs
take, and over the places in the full tests' period when its tests can miss
a failure, #159), a fleet's units all on the same dates; checked against
counts built from the plain renewal count, closed forms for a constant failure
rate, a Monte Carlo of the replacements, and the RBD's own simulation."""

import numpy as np
import pytest
import surpyval as surv
from scipy.stats import binom, nbinom, poisson

from repyability import RepairableRBD
from repyability.rbd import _durations, _on_dates, _spares
from repyability.rbd import routes as r

E, W = surv.Exponential.from_params, surv.Weibull.from_params


def single(spec, **options):
    return RepairableRBD([("s", "c"), ("c", "t")], {"c": spec}, **options)


def block(life, interval, repair="instant", **preventive):
    return {
        "reliability": life,
        "repairability": repair,
        "preventive": {"interval": interval, "policy": "block", **preventive},
    }


def inspected(life, interval, **inspection):
    return {
        "reliability": life,
        "repairability": "instant",
        "inspection": {"interval": interval, **inspection},
    }


def padded(*arrays):
    size = max(len(a) for a in arrays)
    return [np.pad(a, (0, size - len(a))) for a in arrays]


# -- block replacement --------------------------------------------------------


def test_block_intervals_with_instant_renewals_are_independent():
    # Each interval starts new, so the count is the plain renewal count of
    # each whole interval and of the part left, plus one per block time.
    life, interval, horizon = W([100.0, 2.0]), 60.0, 250.0
    demand = single(block(life, interval)).spares_demand(horizon)["c"]
    plain = single({"reliability": life, "repairability": "instant"})
    whole = plain.spares_demand(interval)["c"].probabilities
    rest = plain.spares_demand(horizon - 4 * interval)["c"].probabilities
    want = np.array([1.0])
    for _ in range(4):
        want = np.convolve(want, whole)
    want = np.concatenate([np.zeros(4), np.convolve(want, rest)])
    got, want = padded(demand.probabilities, want)
    np.testing.assert_allclose(got, want, atol=3e-6)


def test_a_block_interval_past_the_horizon_is_the_plain_count():
    life = W([100.0, 2.0])
    spec = block(life, 1000.0, repair=E([0.2]))
    plain = {"reliability": life, "repairability": E([0.2])}
    got, want = padded(
        single(spec).spares_demand(250.0)["c"].probabilities,
        single(plain).spares_demand(250.0)["c"].probabilities,
    )
    np.testing.assert_allclose(got, want, atol=3e-6)


def test_repairs_and_replacements_that_take_time_against_the_simulation():
    # A repair still going on at a block time skips that replacement, and
    # carries the next unit's start past it.
    rbd = single(
        block(W([100.0, 2.0]), 60.0, repair=W([15.0, 1.5]), duration=E([0.2]))
    )
    exact = rbd.spares_demand(250.0)["c"]
    simulated = rbd.spares_demand(
        250.0, method="simulate", mc_samples=40_000, seed=3
    )["c"]
    got, want = padded(exact.probabilities, simulated.probabilities)
    np.testing.assert_allclose(got, want, atol=0.01)
    assert exact.mean == pytest.approx(simulated.mean, rel=0.01)
    assert exact.probabilities.sum() == pytest.approx(1.0, abs=1e-9)


def test_a_horizon_on_a_block_time_counts_what_comes_before_it():
    # The new unit put in at the horizon fails in its first step with a
    # large chance for a falling hazard; none of that is before the horizon
    # (the count read there took in part of it before #160).
    life, interval = W([100.0, 0.5]), 30.0
    demand = single(block(life, interval)).spares_demand(3 * interval)["c"]
    plain = single({"reliability": life, "repairability": "instant"})
    whole = plain.spares_demand(interval)["c"].probabilities
    # Three whole intervals' failures, and the block replacements at T, 2T.
    want = np.concatenate(
        [np.zeros(2), np.convolve(np.convolve(whole, whole), whole)]
    )
    got, want = padded(demand.probabilities, want)
    np.testing.assert_allclose(got, want, atol=3e-6)


# -- block replacement: the stock (#160) --------------------------------------


def poisson_with_blocks(rate, interval, lead):
    """A constant failure rate under block replacement: its failures are
    Poisson whatever the block times, which a lead time takes in ``m`` or
    ``m + 1`` of (``lead = m T + rho``, one more with chance ``rho / T``)
    from a random time and from a failure; and ``m`` from a block
    replacement (``m - 1`` if the lead time ends on a block time)."""
    m, rho = divmod(lead, interval)
    m = int(m)
    failures = poisson.pmf(np.arange(80), rate * lead)
    blocks = np.zeros(m + 2)
    blocks[m] += 1.0 - rho / interval
    blocks[m + 1] += rho / interval
    random = np.convolve(failures, blocks)
    after_block = np.concatenate([np.zeros(m if rho else m - 1), failures])
    random, after_block = padded(random, after_block)
    # A replacement is a failure with its share of the rate, rate + 1 / T.
    share = rate * interval / (rate * interval + 1.0)
    return random, share * random + (1.0 - share) * after_block


@pytest.mark.parametrize("lead", [30.0, 100.0, 120.0])
def test_a_constant_rate_under_block_replacement_stocks_in_closed_form(lead):
    rate, interval = 0.02, 60.0
    stock = single(block(E([rate]), interval)).spares_stock(
        lead, fill_rate=0.95
    )["c"]
    random, arrival = poisson_with_blocks(rate, interval, lead)
    got, want = padded(stock.on_order, random)
    np.testing.assert_allclose(got, want, atol=2e-6)
    got, want = padded(stock.on_order_at_demand, arrival)
    np.testing.assert_allclose(got, want, atol=2e-6)


def block_history(life, interval, periods, rng, width=24):
    """The replacement times of a unit under block replacement, repaired
    and replaced in no time: in each interval, a new unit's failures, and
    the block replacement at its end."""
    ends = np.cumsum(life.qf(rng.uniform(size=(periods, width))), axis=1)
    assert (ends[:, -1] >= interval).all()
    starts = interval * np.arange(periods)[:, None]
    failures = (starts + ends)[ends < interval]
    blocks = interval * np.arange(1, periods + 1)
    return np.sort(np.concatenate([failures, blocks]))


@pytest.mark.parametrize(
    "life, lead",
    [(W([100.0, 2.0]), 45.0), (W([100.0, 0.7]), 150.0)],
    ids=["wearing, within an interval", "falling hazard, over intervals"],
)
def test_a_block_replaced_stock_against_a_long_history(life, lead):
    interval = 60.0
    stock = single(block(life, interval)).spares_stock(lead, fill_rate=0.9)[
        "c"
    ]
    rng = np.random.default_rng(6)
    times = block_history(life, interval, 400_000, rng)
    inner = times[
        (times > 10 * interval) & (times < times[-1] - lead - 10 * interval)
    ]
    # From a random time, the replacements in the lead time after it.
    starts = rng.uniform(inner[0], inner[-1], 400_000)
    on_order = np.searchsorted(times, starts + lead) - np.searchsorted(
        times, starts
    )
    got, want = padded(stock.on_order, np.bincount(on_order) / len(on_order))
    np.testing.assert_allclose(got, want, atol=0.005)
    # At a replacement, those in the lead time before it.
    before = np.searchsorted(times, inner) - np.searchsorted(
        times, inner - lead, side="right"
    )
    got, want = padded(
        stock.on_order_at_demand, np.bincount(before) / len(before)
    )
    np.testing.assert_allclose(got, want, atol=0.005)


@pytest.mark.parametrize("beta", [2.0, 0.5])
def test_the_mean_on_order_is_the_long_run_rate_times_the_lead_time(beta):
    # Each block interval has its block replacement and M(T) failures, M(T)
    # the mean count over one interval from new.
    rbd = single(block(W([100.0, beta]), 30.0))
    failures = rbd.spares_demand(30.0)["c"].mean
    stock = rbd.spares_stock(70.0, fill_rate=0.9)["c"]
    mean = np.arange(len(stock.on_order)) @ stock.on_order
    assert mean == pytest.approx((failures + 1.0) / 30.0 * 70.0, rel=3e-6)


def test_a_long_block_interval_stocks_as_a_renewal_process():
    # Many lives to an interval, and a lead time much shorter: mostly a
    # settled renewal process, which needs the same stock.
    life = W([10.0, 2.0])
    blocked = single(block(life, 400.0)).spares_stock(
        20.0, fill_rate=0.95, stockout_probability=0.01
    )["c"]
    plain = single({"reliability": life, "repairability": "instant"})
    renewal = plain.spares_stock(
        20.0, fill_rate=0.95, stockout_probability=0.01
    )["c"]
    assert blocked.stock == renewal.stock
    got, want = padded(blocked.on_order, renewal.on_order)
    np.testing.assert_allclose(got, want, atol=0.01)


def test_a_part_with_one_block_replaced_member():
    # Pooled with a pump replaced at a constant rate of 0.01: the shelf's
    # demands come from the block-replaced one with its share of the
    # long-run rates, 0.02 + 1 / 60 against 0.01.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": block(E([0.02]), 60.0),
            "b": {"reliability": E([0.01]), "repairability": "instant"},
        },
    )
    stock = rbd.spares_stock(30.0, fill_rate=0.9, parts={"p": ["a", "b"]})["p"]
    random, arrival = poisson_with_blocks(0.02, 60.0, 30.0)
    other = poisson.pmf(np.arange(40), 0.3)
    share = (0.02 + 1 / 60) / (0.02 + 1 / 60 + 0.01)
    got, want = padded(stock.on_order, np.convolve(random, other))
    np.testing.assert_allclose(got, want, atol=2e-6)
    at_a, at_b = padded(
        np.convolve(arrival, other), np.convolve(random, other)
    )
    got, want = padded(
        stock.on_order_at_demand, share * at_a + (1 - share) * at_b
    )
    np.testing.assert_allclose(got, want, atol=2e-6)
    # Two on block schedules keep step: their demands are not independent.
    both = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {"a": block(E([0.02]), 60.0), "b": block(E([0.01]), 90.0)},
    )
    with pytest.raises(NotImplementedError, match="keep step"):
        both.spares_stock(30.0, fill_rate=0.9, parts={"p": ["a", "b"]})


def block_history_with_work(life, repair, duration, interval, chains, rng):
    """The replacement times of units under block replacement whose repairs
    and block replacements take time, ``chains`` histories of 1500 each: a
    unit up at a block time is replaced there, one down is not."""
    start = np.zeros(chains)
    times = np.empty((chains, 1500))
    for k in range(1500):
        due = (np.floor(start / interval + 1e-12) + 1.0) * interval
        end = start + life.qf(rng.uniform(size=chains))
        fails = end < due
        times[:, k] = np.where(fails, end, due)
        start = times[:, k] + np.where(
            fails,
            repair.qf(rng.uniform(size=chains)),
            duration.qf(rng.uniform(size=chains)),
        )
    return times


@pytest.mark.parametrize(
    "life, repair, lead",
    [
        (W([100.0, 2.0]), W([8.0, 1.5]), 45.0),
        (W([100.0, 2.0]), W([40.0, 1.5]), 45.0),
        (W([100.0, 0.7]), W([8.0, 1.5]), 150.0),
        (W([100.0, 2.0], f0=0.1), W([8.0, 1.5]), 120.0),
    ],
    ids=[
        "within an interval",
        "repairs often over a block time",
        "over intervals",
        "dead on arrival",
    ],
)
def test_a_stock_whose_work_takes_time_against_long_histories(
    life, repair, lead
):
    # #160: a unit down at a block time is not replaced there, so an
    # interval need not start with a new one.
    interval, duration = 60.0, W([5.0, 2.0])
    stock = single(
        block(life, interval, repair=repair, duration=duration)
    ).spares_stock(lead, fill_rate=0.9)["c"]
    rng = np.random.default_rng(11)
    times = block_history_with_work(life, repair, duration, interval, 800, rng)
    random, arrival = [], []
    for row in times:
        lo, hi = 20 * interval, row[-1] - lead - 20 * interval
        starts = rng.uniform(lo, hi, 600)
        random.append(
            np.searchsorted(row, starts + lead) - np.searchsorted(row, starts)
        )
        inner = row[(row > lo + lead) & (row < hi)]
        arrival.append(
            np.searchsorted(row, inner)
            - np.searchsorted(row, inner - lead, side="right")
        )
    for got, sample in (
        (stock.on_order, np.concatenate(random)),
        (stock.on_order_at_demand, np.concatenate(arrival)),
    ):
        got, want = padded(got, np.bincount(sample) / len(sample))
        np.testing.assert_allclose(got, want, atol=0.006)


def test_a_grid_is_refined_to_a_step_of_none():
    # An error in proportion to the square of the step is gone from the
    # second grid on, and the third shows it.
    asked = []

    def on(steps):
        asked.append(steps)
        return np.array([0.7, 0.3 - 1e-9, 1e-9]) * (1.0 + 5.0 / steps**2)

    found = _durations.refined(on, 10, 1000)
    np.testing.assert_allclose(found, [0.7, 0.3 - 1e-9, 1e-9], rtol=1e-14)
    assert asked == [10, 20, 40]


@pytest.mark.parametrize("lead", [100.0, 120.0])
def test_the_grid_s_error_falls_as_the_square_of_its_step(lead):
    # At a lead time of whole intervals too, where what a demand finds jumps:
    # the swaps a lead time before have come in.
    model = _spares._replacements(
        single(
            block(
                W([100.0, 2.5]), 60.0, repair=W([4.0, 1.5]), duration=E([0.5])
            )
        ),
        "c",
        True,
    )
    grids = [
        _on_dates._added_up(_on_dates._block_windows([model], lead, m), 1)
        for m in (60, 120, 240)
    ]
    size = min(grid.shape[1] for grid in grids)
    coarse, fine, finer = (grid[:, :size] for grid in grids)
    first, second = np.abs(fine - coarse).max(), np.abs(finer - fine).max()
    assert first < 1e-3
    assert 3.6 < first / second < 4.4


def test_the_long_run_is_an_interval_settled_from_new():
    # Counted from new, interval after interval settles into the long run:
    # its replacements in an interval, the rate times the interval.
    rbd = single(
        block(W([100.0, 2.0]), 60.0, repair=W([40.0, 1.5]), duration=E([0.2]))
    )
    settled = (
        rbd.spares_demand(21 * 60.0)["c"].mean
        - rbd.spares_demand(20 * 60.0)["c"].mean
    )
    model = _spares._replacements(rbd, "c", True)
    assert _spares.rate(model) * 60.0 == pytest.approx(settled, rel=2e-6)
    # From a random time, the mean on order is the rate times the lead time.
    stock = rbd.spares_stock(45.0, fill_rate=0.9)["c"]
    mean = np.arange(len(stock.on_order)) @ stock.on_order
    assert mean == pytest.approx(_spares.rate(model) * 45.0, rel=3e-6)


@pytest.mark.parametrize("dead", [0.0, 0.2])
def test_work_in_no_time_followed_as_work_that_takes_some(dead):
    # Followed one after another through the dates, renewals in no time are
    # those of intervals that each start with a new unit.
    model = _spares._replacements(
        single(block(W([100.0, 1.5], f0=dead), 60.0)), "c", True
    )
    assert not _on_dates.takes_time(model)
    m, steps = 60, 80
    ways = [
        way(model, m, steps - 1, steps + 1)
        for way in (_on_dates._in_no_time, _on_dates._with_work)
    ]
    for alone, followed in zip(ways[0][:2], ways[1][:2]):
        np.testing.assert_allclose(*padded_rows(alone, followed), atol=1e-14)
    for start, length, after, dates in (
        (0, 80, True, 1),
        (30, 79, False, 1),
        (30, 81, True, 1),
        (45, 80, True, 2),
        (60, 80, False, 2),
        (40, 80, False, 1),
        (40, 80, True, 2),
    ):
        got, want = (
            windows(np.array([start]), length, after, dates)
            for _, _, windows in ways
        )
        np.testing.assert_allclose(*padded_rows(got, want), atol=1e-14)


def padded_rows(*arrays):
    """Arrays of rows (or one) as long as the longest, and as many."""
    arrays = [np.atleast_2d(a) for a in arrays]
    size = np.max([a.shape for a in arrays], axis=0)
    return [
        np.pad(a, [(0, n - k) for n, k in zip(size, a.shape)]) for a in arrays
    ]


def test_a_part_with_a_member_whose_work_takes_time():
    # Its demands come with its share of the long-run rates.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": block(E([0.02]), 60.0, repair=E([0.2]), duration=E([0.5])),
            "b": {"reliability": E([0.01]), "repairability": "instant"},
        },
    )
    stock = rbd.spares_stock(30.0, fill_rate=0.9, parts={"p": ["a", "b"]})["p"]
    alone = rbd.spares_stock(30.0, fill_rate=0.9)["a"]
    other = poisson.pmf(np.arange(40), 0.3)
    got, want = padded(stock.on_order, np.convolve(alone.on_order, other))
    np.testing.assert_allclose(got, want, atol=2e-6)
    rate = _spares.rate(_spares._replacements(rbd, "a", True))
    share = rate / (rate + 0.01)
    at_a, at_b = padded(
        np.convolve(alone.on_order_at_demand, other),
        np.convolve(alone.on_order, other),
    )
    got, want = padded(
        stock.on_order_at_demand, share * at_a + (1 - share) * at_b
    )
    np.testing.assert_allclose(got, want, atol=2e-6)


def test_dead_on_arrival_with_instant_renewals_compounds_the_replacements():
    # #322: an exponential life ending at 0 with probability q, repaired
    # and block replaced in no time. The lasting units' failures are
    # Poisson, so a lead time tau < T from a random time holds
    # Poisson(rate tau) of them and a block replacement with probability
    # tau / T; before a lasting unit's replacement (a failure, at a
    # uniform phase, as often as rate T to 1), the block replacement is in
    # the lead time with probability tau / T too. Each of those brings a
    # geometric number of units dead on arrival at its instant (a
    # negative binomial for b of them), and a replacement has a geometric
    # number of its instant's before it.
    rate, q, T, tau = 0.01, 0.15, 60.0, 45.0
    rbd = single(block(E([rate], f0=q), T))
    stock = rbd.spares_stock(tau, fill_rate=0.9)["c"]

    def compounded(lasting):
        out = np.zeros(60)
        for b, p in enumerate(lasting):
            if b == 0:
                out[0] += p
            else:
                out[b:] += p * nbinom.pmf(np.arange(60 - b), b, 1.0 - q)
        return out

    def lasting(p_block):
        failures = poisson.pmf(np.arange(30), rate * tau)
        return np.convolve(failures, [1.0 - p_block, p_block])

    random = compounded(lasting(tau / T))
    before = compounded(
        np.concatenate([[0.0], lasting(rate * tau / (rate * T + 1.0))])
    )[1:]
    for got, want in (
        (stock.on_order, random),
        (stock.on_order_at_demand, before),
    ):
        np.testing.assert_allclose(*padded(got, want), atol=1e-6)
    model = _spares._replacements(rbd, "c", True)
    assert _spares.rate(model) == pytest.approx(
        (rate * T + 1.0) / T / (1.0 - q), rel=1e-6
    )
    report = rbd.analysis_routes()
    assert report["spares_stock"].route == r.NUMERICAL
    assert "where the lead time falls" in report["spares_stock"].reason
    # A vanishing share dead on arrival gives the values without one.
    plain, tiny = (
        single(block(E([rate], f0=f0), T)).spares_stock(tau, fill_rate=0.9)[
            "c"
        ]
        for f0 in (0.0, 1e-9)
    )
    for name in ("on_order", "on_order_at_demand"):
        np.testing.assert_allclose(
            *padded(getattr(tiny, name), getattr(plain, name)), atol=1e-7
        )


@pytest.mark.parametrize(
    "repair, duration",
    [
        ("instant", None),
        (E([0.5]), None),
        ("instant", E([0.5])),
    ],
    ids=[
        "repairs and block replacements in no time",
        "block replacements in no time",
        "repairs in no time",
    ],
)
def test_a_unit_dead_on_arrival_against_long_histories(repair, duration):
    # #322: a unit dead on arrival fails as it is put in, and its
    # replacement, in no time, may be too: replacements come several at
    # one instant, each a demand. Before a replacement, those at its
    # instant before it are in its lead time.
    life, interval, lead = W([100.0, 2.0], f0=0.1), 60.0, 45.0
    spec = block(life, interval, repair=repair)
    if duration is not None:
        spec["preventive"]["duration"] = duration
    rbd = single(spec)
    stock = rbd.spares_stock(lead, fill_rate=0.9)["c"]
    assert rbd.analysis_routes()["spares_stock"].route == r.NUMERICAL
    instant = surv.ExactEventTime.from_params([0.0])
    rng = np.random.default_rng(5)
    times = block_history_with_work(
        life,
        instant if repair == "instant" else repair,
        instant if duration is None else duration,
        interval,
        400,
        rng,
    )
    random, arrival = [], []
    for row in times:
        lo, hi = 20 * interval, row[-1] - lead - 20 * interval
        starts = rng.uniform(lo, hi, 600)
        random.append(
            np.searchsorted(row, starts + lead) - np.searchsorted(row, starts)
        )
        inner = np.flatnonzero((row > lo + lead) & (row < hi))
        arrival.append(
            inner - np.searchsorted(row, row[inner] - lead, side="right")
        )
    for got, sample in (
        (stock.on_order, np.concatenate(random)),
        (stock.on_order_at_demand, np.concatenate(arrival)),
    ):
        got, want = padded(got, np.bincount(sample) / len(sample))
        np.testing.assert_allclose(got, want, atol=0.006)
    # From a random time, the lead time holds the long-run rate's worth;
    # the count from new runs at that rate once past its start as new
    # (and no block replacement at 0), and the simulation counts as it
    # does, within its standard error.
    rate = _spares.rate(_spares._replacements(rbd, "c", True))
    assert np.arange(len(stock.on_order)) @ stock.on_order == pytest.approx(
        rate * lead, rel=1e-5
    )
    first, second = (
        rbd.spares_demand(k * interval)["c"].mean for k in (5, 10)
    )
    assert second - first == pytest.approx(rate * 5 * interval, rel=1e-4)
    demand = rbd.spares_demand(
        10 * interval, method="simulate", mc_samples=2000, seed=7
    )["c"]
    assert demand.mean == pytest.approx(
        second, abs=4.0 * demand.std / np.sqrt(2000)
    )


def test_a_unit_dead_on_arrival_at_a_block_time_is_not_replaced_there_twice():
    # #322: the unit put in at a block time by its replacement in no time
    # may be dead on arrival, and the one put in at its failure, in no
    # time, is at the block time too, after its replacement: it is not
    # replaced there again. Rounded up, the count from new took it as put
    # in just before the block time and replaced there, 0.035 out over
    # two block times.
    rbd = single(block(W([100.0, 2.0], f0=0.1), 60.0))
    horizon, mc_samples = 130.0, 20_000
    demand = rbd.spares_demand(horizon)["c"]
    simulated = rbd.spares_demand(
        horizon, method="simulate", mc_samples=mc_samples, seed=3
    )["c"]
    got, want = padded(demand.probabilities, simulated.probabilities)
    assert got[:2] == pytest.approx(0.0, abs=1e-9)  # two block times
    np.testing.assert_allclose(
        got, want, atol=4.0 * np.sqrt(0.25 / mc_samples)
    )


# -- a fleet's units, on the same dates ---------------------------------------


def swapped_together(rates, interval, lead):
    """Units with constant failure ``rates``, one to each, swapped on the same
    dates in no time: the spares on order from a random time, and as a demand
    finds them. The failures in a lead time are Poisson, whatever the dates,
    of which it has ``m`` or one more, by how far into the interval it
    starts: so a random time finds it, and a failure too. Of a date's demands
    the first finds the swaps of the dates within the lead time before it (one
    just a lead time before has come in), and each next one more."""
    n, total = len(rates), sum(rates)
    m, rest = divmod(lead, interval)
    m = int(m)
    failures = poisson.pmf(np.arange(400), total * lead)

    def swaps(number):
        return np.concatenate([np.zeros(number), failures])[:400]

    share = rest / interval
    random = (1 - share) * swaps(n * m) + share * swaps(n * (m + 1))
    before = m if rest else m - 1
    dates = sum(swaps(n * before + served) for served in range(n))
    demands = total * interval + n
    return random, (total * interval * random + dates) / demands


@pytest.mark.parametrize("units", [2, 20])
@pytest.mark.parametrize("lead", [30.0, 47.3, 60.0, 60.001, 120.0])
def test_a_fleet_swapped_on_the_same_dates_in_closed_form(units, lead):
    rate, interval = 0.004, 60.0
    stock = single(block(E([rate]), interval)).spares_stock(
        lead, fill_rate=0.95, fleet=units
    )["c"]
    want = swapped_together([rate] * units, interval, lead)
    for got, right in zip((stock.on_order, stock.on_order_at_demand), want):
        got, right = padded(got, right)
        np.testing.assert_allclose(got, right, rtol=1e-4, atol=1e-13)
    # The demand is taken as going on while a repair waits.
    met = np.cumsum(want[1])
    assert stock.fill_rate_for(units) == pytest.approx(met[units - 1])
    assert stock.stock == np.argmax(met >= 0.95) + 1
    assert (stock.sources, stock.method) == (None, "approximate")
    assert "replaced on the same dates" in stock.reason


def test_two_units_swapped_on_the_same_dates_by_hand():
    # Two pumps that fail every 100 h on average, both swapped every 100 h, a
    # spare taking 30 h: 0.6 failures in it on average, P(0, 1, 2) = 0.548812,
    # 0.329287, 0.098786. A random time has the date in the 30 h before it
    # three times in ten, with two swaps on order. An interval has two
    # failures, which find what a random time does, and the two swaps, the
    # second of which finds the first on order: (2 x random + P(k) +
    # P(k - 1)) / 4.
    stock = single(block(E([0.01]), 100.0)).spares_stock(
        30.0, fill_rate=0.8, fleet=2
    )["c"]
    np.testing.assert_allclose(
        stock.on_order[:3],
        [0.7 * 0.548812, 0.7 * 0.329287, 0.7 * 0.098786 + 0.3 * 0.548812],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        stock.on_order_at_demand[:3], [0.329287, 0.334775, 0.223915], atol=1e-6
    )
    assert stock.stock == 3
    assert stock.fill_rate == pytest.approx(0.887977, abs=1e-6)


def on_order_together(rows, lead, lo, hi, rng):
    """What a random time finds on order, and a demand, from histories of
    units that share a shelf (each row's replacements, all of them, sorted):
    of those at one instant, one served after another."""
    random, arrival = [], []
    for row in rows:
        starts = rng.uniform(lo, hi, 600)
        random.append(
            np.searchsorted(row, starts + lead) - np.searchsorted(row, starts)
        )
        inner = np.flatnonzero((row > lo + lead) & (row < hi))
        arrival.append(
            inner - np.searchsorted(row, row[inner] - lead, side="right")
        )
    return [
        np.bincount(sample) / len(sample)
        for sample in map(np.concatenate, (random, arrival))
    ]


@pytest.mark.parametrize("lead", [45.0, 120.0])
def test_a_fleet_whose_work_takes_time_against_long_histories(lead):
    # Three units: one that is down on a date is not swapped with the others.
    life, repair, duration = W([100.0, 2.0]), W([20.0, 1.5]), W([5.0, 2.0])
    interval, chains = 60.0, 500
    stock = single(
        block(life, interval, repair=repair, duration=duration)
    ).spares_stock(lead, fill_rate=0.95, fleet=3)["c"]
    rng = np.random.default_rng(17)
    times = block_history_with_work(
        life, repair, duration, interval, 3 * chains, rng
    )
    end = times[:, -1].min()
    rows = np.sort(times.reshape(chains, -1), axis=1)
    # (Drawn times on a date are the date but for rounding.)
    dates = interval * np.round(rows / interval)
    rows = np.where(np.abs(rows - dates) < 1e-6, dates, rows)
    want = on_order_together(
        rows, lead, 20 * interval, end - lead - 20 * interval, rng
    )
    for got, sample in zip((stock.on_order, stock.on_order_at_demand), want):
        np.testing.assert_allclose(*padded(got, sample), atol=0.006)


def test_a_fleet_s_shelf_simulated():
    # Four pumps swapped together, a spare in less than two intervals: with
    # enough on the shelf that few wait, what it meets is what was counted.
    rbd = single(block(W([150.0, 2.0]), 100.0, repair=E([0.5])))
    stock = rbd.spares_stock(130.0, fill_rate=0.95, fleet=4)["c"]
    shelf = rbd.spares_stock(
        130.0,
        method="simulate",
        horizon=20_000.0,
        fill_rate=0.95,
        fleet=4,
        mc_samples=100,
        seed=4,
    )["c"]
    assert stock.stock == shelf.stock
    assert stock.fill_rate == pytest.approx(shelf.fill_rate, abs=0.005)
    assert stock.stockout_probability == pytest.approx(
        shelf.stockout_probability, abs=0.01
    )


def test_a_part_s_components_on_the_same_dates():
    # Two alike are a fleet of two; and two of their own failure rates are in
    # closed form as they are. (On other intervals they are refused.)
    lead, names = 45.0, ["a", "b"]

    def part(first, second, fleet=1):
        rbd = RepairableRBD(
            [("s", "a"), ("a", "b"), ("b", "t")], {"a": first, "b": second}
        )
        return rbd.spares_stock(
            lead, fill_rate=0.9, fleet=fleet, parts={"p": names}
        )["p"]

    pump = block(W([100.0, 2.0]), 60.0, repair=E([0.2]))
    alone = single(pump).spares_stock(lead, fill_rate=0.9, fleet=6)["c"]
    pooled = part(pump, pump, fleet=3)
    assert pooled.stock == alone.stock
    np.testing.assert_allclose(
        *padded(pooled.on_order_at_demand, alone.on_order_at_demand),
        atol=1e-9,
    )
    mixed = part(block(E([0.02]), 60.0), block(E([0.005]), 60.0))
    want = swapped_together([0.02, 0.005], 60.0, lead)
    for got, right in zip((mixed.on_order, mixed.on_order_at_demand), want):
        np.testing.assert_allclose(*padded(got, right), rtol=1e-4, atol=1e-13)


@pytest.mark.parametrize("lead", [15.0, 40.0, 45.0])
def test_a_fleet_tested_on_the_same_dates_in_closed_form(lead):
    # At a constant rate each test finds each valve failed with chance p. The
    # lead time has m tests or one more; a test's demands find those of the
    # tests within the lead time before it and their own test's served first.
    rate, interval, units = 0.01, 20.0, 5
    stock = single(inspected(E([rate]), interval)).spares_stock(
        lead, fill_rate=0.95, fleet=units
    )["c"]
    p = -np.expm1(-rate * interval)
    m, rest = divmod(lead, interval)
    m, share, k = int(m), rest / interval, np.arange(60)
    random = (1 - share) * binom.pmf(k, m * units, p)
    random += share * binom.pmf(k, (m + 1) * units, p)
    before = m if rest else m - 1
    # The demands that find up to k on order, of units * p expected.
    found = binom.sf(k, (before + 1) * units, p) - binom.sf(
        k, before * units, p
    )
    np.testing.assert_allclose(*padded(stock.on_order, random), atol=1e-14)
    np.testing.assert_allclose(
        *padded(stock.on_order_at_demand, found / (units * p)), atol=1e-14
    )
    assert stock.sources is None


@pytest.mark.parametrize("lead", [30.0, 40.0])
def test_a_fleet_tested_by_tests_that_miss_against_its_chain(lead):
    # At a constant rate a valve that is up fails before the next test with
    # one chance, whatever came before. Three failures in five are found by
    # the next test, and the others wait for every third, which finds all.
    rate, interval, coverage, units = 0.01, 20.0, 0.6, 3
    stock = single(
        inspected(E([rate]), interval, coverage=coverage, full_test=60.0)
    ).spares_stock(lead, fill_rate=0.95, fleet=units)["c"]
    fails = -np.expm1(-rate * interval)
    between = np.eye(3)
    between[0] = 1.0 - fails, fails * coverage, fails * (1.0 - coverage)

    def tested(finds):
        # A test leaves a unit as it is, or finds it failed and has it new.
        left, found = np.diag(1.0 - np.array(finds)), np.zeros((3, 3))
        found[:, 0] = finds
        return between @ left, between @ found

    tests = [tested((0, 1, 0)), tested((0, 1, 0)), tested((0, 1, 1))]
    turn = np.linalg.multi_dot([left + found for left, found in tests])
    begins = np.linalg.matrix_power(turn, 200)[0]

    def used(place, number):
        # By one valve at so many tests from one on; and by the fleet.
        now = np.zeros((number + 1, 3))
        now[0] = begins
        for i in range(place):
            now[0] = now[0] @ (tests[i][0] + tests[i][1])
        for i in range(place, place + number):
            left, found = tests[i % 3]
            now = now @ left + np.vstack([np.zeros(3), now[:-1] @ found])
        one = now.sum(axis=1)
        fleet = np.convolve(np.convolve(one, one), one)
        return np.pad(fleet, (0, 20 - len(fleet)))

    # The lead time has one test or two, or two but for the demand's own.
    fewer, share = 1, lead / interval - 1
    random, found = np.zeros(20), np.zeros(20)
    for place in range(3):
        few, more = used(place, fewer), used(place, fewer + 1)
        random += ((1 - share) * few + share * more) / 3
        found += np.cumsum(few) - np.cumsum(more)
    np.testing.assert_allclose(*padded(stock.on_order, random), atol=1e-14)
    np.testing.assert_allclose(
        *padded(stock.on_order_at_demand, found / found.sum()), atol=1e-14
    )


def test_a_fleet_tested_together_against_long_histories():
    # Three valves that wear out, tested by tests that miss failures but for
    # every third.
    life, interval, coverage, full = W([100.0, 2.0]), 20.0, 0.5, 3
    lead, chains, size = 45.0, 300, 800
    stock = single(
        inspected(life, interval, coverage=coverage, full_test=60.0)
    ).spares_stock(lead, fill_rate=0.95, fleet=3)["c"]
    rng = np.random.default_rng(23)
    rows = [
        [
            missing(life, interval, interval, full, coverage, size, rng, 1)
            for _ in range(3)
        ]
        for _ in range(chains)
    ]
    end = min(times[-1] for row in rows for times in row)
    want = on_order_together(
        [np.sort(np.concatenate(row)) for row in rows],
        lead,
        400.0,
        end - 100.0,
        rng,
    )
    for got, sample in zip((stock.on_order, stock.on_order_at_demand), want):
        np.testing.assert_allclose(*padded(got, sample), atol=0.006)


# -- hidden failures found by tests -------------------------------------------


@pytest.mark.parametrize("offset", [0.0, 7.0])
def test_a_constant_rate_finds_a_failure_at_each_test_alike(offset):
    # Memoryless: each test finds the unit failed with probability p, so
    # the count over the tests before the horizon is binomial.
    rate, interval, horizon = 0.02, 20.0, 250.0
    rbd = single(inspected(E([rate]), interval, offset=offset))
    p = -np.expm1(-rate * interval)
    tests = len(np.arange(offset or interval, horizon, interval))
    demand = rbd.spares_demand(horizon)["c"].probabilities
    # The first test, at the offset, finds a failure since 0.
    first = -np.expm1(-rate * (offset or interval))
    want = np.convolve(
        [1.0 - first, first], binom.pmf(np.arange(tests), tests - 1, p)
    )
    got, want = padded(demand, want)
    np.testing.assert_allclose(got, want, atol=1e-12)
    # In a lead time of 45 from a random time, 2 or 3 tests (3 with
    # probability 1/4); before a replacement, the 2 tests before it.
    stock = rbd.spares_stock(45.0, fill_rate=0.9)["c"]
    counts = np.arange(len(stock.on_order))
    random = 0.75 * binom.pmf(counts, 2, p) + 0.25 * binom.pmf(counts, 3, p)
    np.testing.assert_allclose(stock.on_order, random, atol=1e-12)
    counts = np.arange(len(stock.on_order_at_demand))
    np.testing.assert_allclose(
        stock.on_order_at_demand, binom.pmf(counts, 2, p), atol=1e-12
    )


def lattice(life, interval, first, size, rng):
    """Replacement times of a tested unit, by drawing its lives: each is
    replaced at the first test at or after it fails."""
    times, now, start = [], first, 0.0
    lives = life.qf(rng.uniform(size=size))
    k = 0
    while k < size:
        failure = start + lives[k]
        k += 1
        # The first test at or after the failure (``now`` is the next one).
        if failure > now:
            now += interval * np.ceil((failure - now) / interval)
        times.append(now)
        start, now = now, now + interval
    return np.array(times)


def test_a_wearing_life_against_a_monte_carlo_of_its_replacements():
    life, interval, first = W([100.0, 2.0]), 20.0, 7.0
    rbd = single(inspected(life, interval, offset=first))
    rng = np.random.default_rng(4)
    # From new over 250: 20,000 histories.
    counts = []
    for _ in range(20_000):
        times = lattice(life, interval, first, 12, rng)
        counts.append(int(np.sum(times < 250.0)))
    simulated = np.bincount(counts) / len(counts)
    got, want = padded(rbd.spares_demand(250.0)["c"].probabilities, simulated)
    np.testing.assert_allclose(got, want, atol=0.012)
    # In the long run: one long history.
    times = lattice(life, interval, first, 200_000, rng)
    starts = rng.uniform(times[100], times[-100], 200_000)
    on_order = np.searchsorted(times, starts + 45.0) - np.searchsorted(
        times, starts
    )
    stock = rbd.spares_stock(45.0, fill_rate=0.9)["c"]
    got, want = padded(stock.on_order, np.bincount(on_order) / len(on_order))
    np.testing.assert_allclose(got, want, atol=0.004)
    inner = times[100:-100]
    before = np.arange(100, len(times) - 100) - np.searchsorted(
        times, inner - 45.0, side="right"
    )
    got, want = padded(
        stock.on_order_at_demand, np.bincount(before) / len(before)
    )
    np.testing.assert_allclose(got, want, atol=0.004)


def test_frequent_tests_count_as_the_failures_do():
    life = W([100.0, 2.0])
    got, want = padded(
        single(inspected(life, 0.01)).spares_demand(250.0)["c"].probabilities,
        single({"reliability": life, "repairability": "instant"})
        .spares_demand(250.0)["c"]
        .probabilities,
    )
    np.testing.assert_allclose(got, want, atol=5e-4)


def test_the_simulation_agrees_for_a_tested_component():
    rbd = single(inspected(W([100.0, 2.0]), 20.0, offset=7.0))
    exact = rbd.spares_demand(250.0)["c"]
    simulated = rbd.spares_demand(
        250.0, method="simulate", mc_samples=40_000, seed=5
    )["c"]
    got, want = padded(exact.probabilities, simulated.probabilities)
    np.testing.assert_allclose(got, want, atol=0.01)
    assert exact.method == "exact"


def missing(life, interval, first, per, coverage, size, rng, place):
    """Replacement times of a unit tested in no time by tests that find a
    failure with probability ``coverage``, but every ``per``-th (at place
    0, the first test at ``place``), which finds every one: a failure the
    first test after it misses waits for the next full test."""
    times, start, k_next = [], 0.0, 0
    lives = life.qf(rng.uniform(size=size))
    for life_k, coin in zip(lives, rng.uniform(size=size)):
        failure = start + life_k
        k = max(k_next, int(np.ceil((failure - first) / interval - 1e-12)))
        at = (place + k) % per
        if at and coin >= coverage:
            k += -at % per
        start = first + k * interval
        times.append(start)
        k_next = k + 1
    return np.array(times)


@pytest.mark.parametrize(
    "life, offset, coverage, full",
    [
        (W([100.0, 2.0]), 0.0, 0.5, 100.0),
        (W([100.0, 2.0]), 7.0, 0.6, 60.0),
        (E([0.02]), 0.0, 0.3, 80.0),
        (W([60.0, 3.0]), 5.0, 0.0, 40.0),
    ],
)
def test_tests_that_miss_against_a_monte_carlo_of_the_replacements(
    life, offset, coverage, full
):
    # A cycle depends on where the test that starts it falls in the full
    # tests' period: the replacements are a Markov renewal process over the
    # places (#159).
    interval = 20.0
    per = int(round(full / interval))
    spec = inspected(life, interval, coverage=coverage, full_test=full)
    if offset:
        spec["inspection"]["offset"] = offset
    rbd = single(spec)
    first, place = (offset, 0) if offset else (interval, 1 % per)
    rng = np.random.default_rng(6)
    counts = [
        int(
            np.sum(
                missing(life, interval, first, per, coverage, 15, rng, place)
                < 250.0
            )
        )
        for _ in range(20_000)
    ]
    got, want = padded(
        rbd.spares_demand(250.0)["c"].probabilities,
        np.bincount(counts) / len(counts),
    )
    np.testing.assert_allclose(got, want, atol=0.012)
    # In the long run: one long history.
    times = missing(life, interval, first, per, coverage, 200_000, rng, place)
    starts = rng.uniform(times[100], times[-100], 200_000)
    on_order = np.searchsorted(times, starts + 45.0) - np.searchsorted(
        times, starts
    )
    stock = rbd.spares_stock(45.0, fill_rate=0.9)["c"]
    got, want = padded(stock.on_order, np.bincount(on_order) / len(on_order))
    np.testing.assert_allclose(got, want, atol=0.005)
    inner = times[100:-100]
    before = np.arange(100, len(times) - 100) - np.searchsorted(
        times, inner - 45.0, side="right"
    )
    got, want = padded(
        stock.on_order_at_demand, np.bincount(before) / len(before)
    )
    np.testing.assert_allclose(got, want, atol=0.005)
    rate = (len(inner) - 1) / (inner[-1] - inner[0])
    mean = np.arange(len(stock.on_order)) @ stock.on_order
    assert mean == pytest.approx(45.0 * rate, rel=0.01)


@pytest.mark.parametrize(
    "spec",
    [
        {
            "reliability": W([100.0, 2.0]),
            "repairability": surv.LogNormal.from_params([1.0, 0.5]),
            "inspection": {
                "interval": 20.0,
                "coverage": 0.5,
                "full_test": 60.0,
                "duration": surv.ExactEventTime.from_params([1.5]),
            },
        },
        {
            "reliability": E([0.02]),
            "repairability": E([0.2]),
            "inspection": {
                "interval": 20.0,
                "coverage": 0.4,
                "full_test": 80.0,
                "offset": 7.0,
                "duration": surv.LogNormal.from_params([0.0, 0.3]),
            },
        },
        {**inspected(W([100.0, 2.0]), 20.0), "repairability": E([1.0])},
    ],
)
def test_tests_and_repairs_that_take_time_against_the_simulation(spec):
    # The replacements still fall on the tests that find failures, whatever
    # the tests and repairs take (#159).
    rbd = single(spec)
    routes = rbd.analysis_routes()
    assert routes["spares_demand"].route == r.NUMERICAL
    assert routes["spares_stock"].route == r.NUMERICAL
    exact = rbd.spares_demand(300.0)["c"]
    simulated = rbd.spares_demand(
        300.0, method="simulate", mc_samples=40_000, seed=7
    )["c"]
    got, want = padded(exact.probabilities, simulated.probabilities)
    np.testing.assert_allclose(got, want, atol=0.01)
    assert exact.mean == pytest.approx(
        simulated.mean, abs=4 * exact.std / np.sqrt(40_000)
    )


def test_tests_that_can_last_as_long_as_their_interval_are_refused():
    rbd = single(inspected(W([100.0, 2.0]), 20.0, duration=E([0.05])))
    with pytest.raises(
        NotImplementedError, match="within its test interval"
    ) as error:
        rbd.spares_demand(100.0)
    assert "spares_demand(method='simulate')" in str(error.value)
    routes = rbd.analysis_routes()
    assert routes["spares_demand"].reason == str(error.value)
    assert routes["spares_stock"].route == r.REFUSED
    routes = single(inspected(W([100.0, 2.0]), 20.0)).analysis_routes()
    assert routes["spares_demand"].route == r.NUMERICAL
    assert routes["spares_stock"].route == r.NUMERICAL


def found_by(old, new, at, interval, tests):
    """The chances of 0, 1, 2, ... units found failed at so many ``tests``,
    each put right at once, the units put in from ``at`` on of the life
    ``new``: each of the units by when it is put in."""
    # Of each unit in service: how many have been found before it.
    since = {0: np.eye(1, tests + 1)[0]}
    for test in range(1, tests + 1):
        found = np.zeros(tests + 1)
        for start, chances in since.items():
            life = new if start * interval >= at else old
            ages = interval * (np.array([test - 1, test]) - start)
            still, lasts = life.sf(ages)
            # (Of those that work at the test before.)
            found[1:] += chances[:-1] * (1.0 - lasts / still)
            since[start] = chances * (lasts / still)
        since[test] = found
    return sum(since.values())


def test_a_tested_unit_that_is_upgraded_is_counted_by_simulation():
    # (Its replacements were once counted as if it never was.)
    old, new = W([500.0, 1.5]), W([900.0, 2.0])
    spec = inspected(old, 100.0)
    spec["upgrade"] = {
        "at": 250.0,
        "reliability": new,
        "replace_in_service": False,
    }
    rbd = single(spec)
    routes = rbd.analysis_routes()
    for name, ask in (
        ("spares_demand", lambda: rbd.spares_demand(450.0)),
        ("spares_stock", lambda: rbd.spares_stock(150.0, fill_rate=0.99)),
    ):
        with pytest.raises(NotImplementedError, match="is upgraded") as error:
            ask()
        assert f"{name}(method='simulate'" in str(error.value)
        assert (routes[name].route, routes[name].reason) == (
            r.REFUSED,
            str(error.value),
        )
    runs = 40_000
    got, want = padded(
        rbd.spares_demand(450.0, method="simulate", mc_samples=runs, seed=5)[
            "c"
        ].probabilities,
        found_by(old, new, 250.0, 100.0, tests=4),
    )
    # (Counted as if it never was upgraded, 0.0717 for the 0.0625 of two.)
    np.testing.assert_allclose(want[:3], [0.48893, 0.44661, 0.06253], 1e-4)
    allowed = 4.0 * np.sqrt(want * (1.0 - want) / runs) + 1e-9
    assert np.all(np.abs(got - want) <= allowed)
