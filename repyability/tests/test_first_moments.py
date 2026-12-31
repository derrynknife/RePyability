"""What units do in their first moments, and as a guaranteed time ends, where
many may fail at once, or be dead on arrival, and many repairs end almost as
soon as they start: against closed forms (gamma times of one rate, any number
of which in a row take a gamma time too)."""

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, NonRepairable, RepairableRBD
from repyability.rbd import _point_availability as grid
from repyability.rbd._first_cells import first_cells
from repyability.rbd._on_schedule import Late, Tables
from repyability.tests.accuracy.of_one_rate import OfOneRate, Values


def right_at(unit: OfOneRate, t: np.ndarray) -> Values:
    """What the ``unit`` does at each of the times ``t``."""
    return Values(*np.array([unit.values(float(x)) for x in t]).T)


def against_the_closed_form(unit: OfOneRate, t: np.ndarray, within: float):
    """What the package says of the ``unit`` at the times ``t`` is ``within``
    so much of what is right (how fast its availability changes, of all that
    fails and comes back, or for a change in proportion to the time of a
    hundredth of it)."""
    right, plant, state = right_at(unit, t), unit.diagram(), unit.state
    for given, known in (
        (plant.failure_frequency(t, state=state), right.failing),
        (plant.point_unavailability(t, state=state), right.down),
        (
            plant.expected_events(t, state=state).node_failures["a"],
            right.failures,
        ),
    ):
        np.testing.assert_allclose(given, known, within, 1e-300)
    off = plant.availability_rate(t, state=state).rate
    off = off - (right.mending - right.failing)
    size = right.mending + right.failing
    size = np.maximum(size, 0.01 * (1.0 - right.down) / t)
    assert np.max(np.abs(off) / size) < within


@pytest.mark.parametrize(
    "start, shape, mends, dead, age",
    [
        ("new", 2.3, 0.5, 0.26, None),
        ("new", 0.4, 0.28, 0.0, None),
        ("new", 1.8, 1.5, 0.09, None),
        ("new", 0.2, 0.15, 0.5, None),
        # The corners of the range: the first unit's failures are so soon, or
        # so late, that a time's chance rounds to nothing.
        ("new", 0.11, 0.112, 0.5, 80.0),
        ("new", 3.9, 0.112, 0.5, 80.0),
        ("failed", 0.44, 0.112, 0.0, None),
        ("failed", 1.0, 0.5, 0.1, 80.0),
        ("failed", 3.9, 0.112, 0.5, 80.0),
        # As few repairs over so soon as 1 in 1e14, beside which one less the
        # chance that one goes on is only rounding.
        ("failed", 2.6, 1.6, 0.3, None),
        ("failed", 2.6, 1.6, 0.3, 80.0),
        ("known", 1.0, 0.112, 0.1, None),
        ("known", 1.0, 0.2, 0.5, 80.0),
    ],
)
def test_a_unit_from_its_first_moments_on(start, shape, mends, dead, age):
    """From a billionth of its scale on: in every part of the cells of the
    finest grid, in which the rate of failures falls from no bound, or rises
    from 0, as repairs end. An age it does not come to changes nothing, though
    its units are then followed another way."""
    unit = OfOneRate(
        shape,
        mends,
        rate=0.007,
        dead=dead,
        start=start,
        age=None if age is None else age / 0.007,
    )
    t = np.geomspace(1e-9, 5.0, 120) / unit.rate
    against_the_closed_form(unit, t, 3e-4)


@pytest.mark.parametrize(
    "shape, spent, dead",
    [(0.2, 0.01, 0.0), (0.2, 0.7, 0.3), (0.6, 0.5, 0.0), (2.0, 1.4, 0.1)],
)
def test_a_used_unit_replaced_at_once_by_ones_that_soon_fail(
    shape, spent, dead
):
    """Its own life ends at a rate, all but the same in each moment, and those
    put in after it are likeliest to fail as they are: how many do within a
    step of any grid is no less of all that fail so soon. A time asked for
    later changes none of them."""
    unit = OfOneRate(shape, 0.0, 0.01, dead=dead, start="used", spent=spent)
    t = np.geomspace(1e-7, 1.0, 10) / unit.rate
    right = right_at(unit, t)
    part = NonRepairable(unit.life())
    for later in (2.0, 60.0):
        asked, age = np.append(t, later / unit.rate), spent / unit.rate
        found = part.failures(asked, age=age).expected_failures[:-1]
        np.testing.assert_allclose(found, right.failures, 3e-4)
    failing = unit.diagram().failure_frequency(t, state=unit.state)
    np.testing.assert_allclose(failing, right.failing, 3e-4)


@pytest.mark.parametrize("shape, dead", [(0.4, 0.2), (1.7, 0.0), (3.0, 0.2)])
@pytest.mark.parametrize("age", [0.0, 50.0])
def test_a_unit_repaired_at_once_is_never_down(shape, dead, age):
    """Not even by what rounding leaves: whoever works a value out to a share
    of itself would never be done with that."""
    life = surv.Weibull.from_params([100.0, shape], f0=dead)
    at_once = surv.InstantlyOccurs
    plant = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": life, "repairability": at_once}},
    )
    state = {"a": NodeState(age=age)} if age else None
    t = np.geomspace(1e-7, 2000.0, 60)
    assert np.all(plant.point_unavailability(t, state=state) == 0.0)
    for end in (1e-3, 1.0, 100.0):
        assert plant.mission_unavailability(end, state=state) == 0.0


@pytest.mark.parametrize(
    "shape, mends, sure, dead",
    [
        # The first two: failures so spread that the count of them hardly
        # rises where the rate is to be told.
        (0.17, 0.13, 3.2, 0.32),
        (0.27, 0.18, 4.2, 0.35),
        (0.33, 0.25, 4.6, 0.16),
        (0.2, 0.96, 3.4, 0.12),
        # As many fail in each moment, and many are back in it.
        (1.0, 0.2, 1.7, 0.5),
        (1.0, 1.0, 5.0, 0.1),
        (2.0, 0.5, 6.0, 0.0),
    ],
)
def test_before_and_after_each_guaranteed_time(shape, mends, sure, dead):
    """The units put in one after another, that no repair has made late, can
    first fail at each multiple of it: far more do then than just before."""
    unit = OfOneRate(shape, mends, rate=0.01, sure=100.0 * sure, dead=dead)
    after = np.geomspace(1e-9, 2.5, 30) / unit.rate
    since = np.concatenate([-after[after < unit.sure][::-1], after])
    for multiple in (1, 2):
        against_the_closed_form(unit, multiple * unit.sure + since, 5e-4)


@pytest.mark.parametrize("power", [0.12, 0.5, 1.0, 3.0])
def test_where_a_time_over_almost_at_once_falls_in_the_first_cell(power):
    """Over by each part ``u`` of the first cell with a chance as ``u **
    power``: on average ``power / (power + 1)`` of the way across it."""
    points = np.linspace(0.0, 1.0, 11)
    _, mass, position = grid._cells(lambda x: x**power, points, [])
    assert mass[0] == pytest.approx(0.1**power)
    assert position[0] == pytest.approx(power / (power + 1.0), rel=1e-7)


@pytest.mark.parametrize("step", [1e-7, 1e-5, 1e-4])
@pytest.mark.parametrize(
    "shape, mends, dead", [(0.5, 0.3, 0.3), (2.0, 1.5, 0.1), (0.9, 0.4, 0.0)]
)
def test_the_first_cells_of_any_fine_grid(shape, mends, dead, step):
    """What is known of the powers of the time that lives and repairs begin as
    puts right the first cells of any grid as fine as a curve's finest: how
    often a unit fails, how many times it has, its chance of being down and
    its time down."""
    unit = OfOneRate(shape, mends, rate=1.0, dead=dead)
    life = surv.Gamma.from_params([shape, 1.0], f0=dead)
    repair = surv.Gamma.from_params([mends, 1.0])
    models = life.ff, [], repair.sf, []
    curve = grid._grid_curve(*models, step, 512, counts=True, up_pdf=life.df)
    curve.put_right(first_cells(None, life.ff, repair.sf, step))
    x = step * np.array([0.01, 0.3, 1.0, 1.7, 2.5, 8.2, 20.0, 60.0, 63.9])
    right = right_at(unit, x)
    for given, known in (
        (curve.unit_events.rate(x), right.failing),
        (curve.unit_events.events(x)["failures"], right.failures),
        (curve.down_at(x), right.down),
    ):
        np.testing.assert_allclose(given, known, 2e-4)
    # (From the 20th step to the 60th, by Simpson's rule.)
    since = np.linspace(20.0, 60.0, 41) * step
    weights = np.tile([2.0, 4.0], 21)[:41]
    weights[[0, -1]] = 1.0
    known = float(weights @ right_at(unit, since).down) * step / 3.0
    down = curve.downtime(since[[0, -1]])
    assert down[1] - down[0] == pytest.approx(known, rel=2e-4)


def test_a_power_stands_in_for_a_life_only_as_long_as_it_goes_as_one():
    step, repair = 1e-3, surv.Weibull.from_params([5.0, 0.3])
    # A lognormal life's first failures rise faster than any power.
    life = surv.LogNormal.from_params([3.0, 0.5])
    assert first_cells(None, life.ff, repair.sf, step) is None

    def few_soon(x):
        # One in a thousand fails within some steps, and the rest far later.
        return -1e-3 * np.expm1(-np.asarray(x, dtype=float) / (4 * step))

    assert first_cells(None, few_soon, repair.sf, step).end == 8 * step
    wears = surv.Weibull.from_params([1000.0, 2.0])
    assert first_cells(None, wears.ff, repair.sf, step).end == 64 * step


def graded():
    """Gauss points on [0, 1], and their weights, on pieces that halve towards
    both ends."""
    x, weights = np.polynomial.legendre.leggauss(16)
    near = 0.5 ** np.arange(40, 0, -1.0)
    ends = np.concatenate([[0.0], near, 1.0 - near[-2:20:-1], [1.0]])
    half = 0.5 * np.diff(ends)
    points = ends[:-1] + half + np.multiply.outer(x, half)
    return points.ravel(), np.multiply.outer(weights, half).ravel()


@pytest.mark.parametrize("shape, dead", [(3.4, 0.0), (5.0, 0.0), (0.7, 0.3)])
@pytest.mark.parametrize("new", [True, False])
def test_as_the_guaranteed_life_of_units_put_in_late_ends(shape, dead, new):
    """A unit in a repair at 0, or dead on arrival then, is in service from
    some time on, and may fail its guaranteed life later. By ``s`` after the
    end of that of a unit at work from 0, so few have been back so soon that
    their failures are to be followed from the first of them on, however
    steep the life, and whatever other times are asked for."""
    sure, points, weights = 1163.0, *graded()
    life = surv.Weibull.from_params([1000.0, shape])
    # (The ones dead on arrival are repaired again, and again: exponential
    # repairs until a live one is in take an exponential time together.)
    back = surv.Exponential.from_params([(1.0 - dead) / 30.0])
    late = 1.0 if not new else dead

    def failed(v):
        """The chance that the first unit to work has failed by ``v`` after
        its guaranteed time."""
        early, rest = np.multiply.outer(v, points), v[..., None] * weights
        put_in = rest * back.df(early) * life.ff(v[..., None] - early)
        return late * put_in.sum(axis=-1) + (1.0 - late) * life.ff(v)

    def down(v):
        """That it is still down then (no other can have failed)."""
        early, rest = np.multiply.outer(v, points), v[..., None] * weights
        again = rest * back.df(early) * failed(v[..., None] - early)
        never = late * back.sf(sure + v)
        return failed(v) - again.sum(axis=-1) + never

    unit = {
        "reliability": surv.Weibull.from_params(
            [1000.0, shape], gamma=sure, f0=dead
        ),
        "repairability": surv.Exponential.from_params([1.0 / 30.0]),
    }
    plant = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    state = None if new else {"a": NodeState(alive=False)}
    since = np.array([0.5, 1.0, 2.0, 4.91, 5.0, 5.03, 20.0, 50.0])
    right = down(since)
    given = plant.point_unavailability(sure + since, state=state)
    np.testing.assert_allclose(given, right, 3e-4, 1e-15)
    for s, known in zip(since, right):
        alone = plant.point_unavailability(sure + s, state=state)
        np.testing.assert_allclose(alone, known, 3e-4, 1e-15)


def test_starts_that_are_as_one_and_come_to_none():
    """As many less likely as more, too close together to be told apart: they
    come to none, and what follows is as if they were not there."""
    table = Tables.of([(np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.4, 1.0]))])
    rest = (np.array([2e-9, 3.0]), np.array([1.0]), np.zeros(1))
    late = np.array([0.0, 1e-9, 2e-9, 3.0])
    law = (late, np.array([0.25, -0.25, 1.0]), np.zeros(3))
    which, times = np.zeros(4, dtype=int), np.array([0.1, 0.5, 1.5, 4.0])
    given = Late(table, [[law]]).read(which, times)[:2]
    alone = Late(table, [[rest]]).read(which, times)[:2]
    # (But for the 1e-9 between the ones and the others.)
    np.testing.assert_allclose(given, alone, rtol=1e-6)
