"""What moves an outcome's frequency: the importance measures and the
sensitivities against every state of the events enumerated in exact
arithmetic, and against closed forms for events with lives and repairs;
the levers listed, set, swung and compared."""

import math

import mpmath as mp
import numpy as np
import pytest
import surpyval as surv

from repyability import EventTree, FaultTree, ImportanceTable, Lever
from repyability.rbd import routes
from repyability.tests.catalogue import event_tree_kinds
from repyability.tests.test_event_tree import (
    _with_event,
    enumerated,
    heading,
    shared_tree,
)

E = surv.Exponential.from_params
W = surv.Weibull.from_params
X = np.array([10.0, 50.0])

#: The catalogue's trees of probabilities alone, which the states can be
#: counted for.
COUNTED = [
    "a heading with a NOT gate",
    "a shared support event",
    "independent headings",
    "protection layers (LOPA)",
]


def counted(tree, outcome):
    """The outcome's probability given the initiating event, or a path's,
    by summing over every state of the events."""
    return sum(
        value
        for path, value in enumerated(tree).items()
        if tree.sequences[path] == outcome or path == outcome
    )


def asked(tree):
    """The tree's outcomes, and its last path."""
    return list(dict.fromkeys(tree.sequences.values())) + [
        list(tree.sequences)[-1]
    ]


@pytest.mark.parametrize("name", COUNTED)
def test_the_importances_by_counting_every_state(name):
    tree = event_tree_kinds()[name]
    f = tree.frequency
    for outcome in asked(tree):
        table = tree.importances(outcome)
        assert isinstance(table, ImportanceTable) and not table.refused
        assert set(table.measures) == {
            "birnbaum_importance",
            "improvement_potential",
            "risk_achievement_worth",
            "risk_reduction_worth",
            "criticality_importance",
            "fussell_vesely",
        }
        as_it_is = float(counted(tree, outcome))
        for event in tree.events:
            occurred, not_occurred = (
                float(counted(_with_event(tree, event, q), outcome))
                for q in (1.0, 0.0)
            )
            share = 1.0 - not_occurred / as_it_is
            right = {
                "birnbaum_importance": f * (occurred - not_occurred),
                "improvement_potential": f * (as_it_is - not_occurred),
                "risk_achievement_worth": occurred / as_it_is,
                "risk_reduction_worth": (
                    as_it_is / not_occurred if not_occurred else math.inf
                ),
                "criticality_importance": share,
                "fussell_vesely": share,
            }
            for measure, value in right.items():
                assert table.measures[measure][event] == pytest.approx(
                    value, rel=1e-11, abs=1e-13
                ), (outcome, event, measure)
                assert table.measures[measure] == getattr(tree, measure)(
                    outcome
                )


def test_the_measures_where_an_outcome_cannot_come_about():
    # Nothing starts it: no event is worth anything, or everything.
    tree = EventTree(0.0, [("a", 0.1), ("b", 0.2)])
    both = ("failure", "failure")
    assert tree.improvement_potential(both) == {"a": 0.0, "b": 0.0}
    for measure in (
        "risk_achievement_worth",
        "risk_reduction_worth",
        "criticality_importance",
        "fussell_vesely",
    ):
        assert all(map(math.isnan, getattr(tree, measure)(both).values()))
    # The initiating event itself still counts.
    slopes = tree.parameter_sensitivity(both)
    assert slopes[None]["frequency"] == pytest.approx(0.02, rel=1e-14)
    assert slopes["a"] == {"p": 0.0}


def test_a_path_given_for_an_outcome_is_that_sequence_alone():
    tree = event_tree_kinds()["protection layers (LOPA)"]
    first, second = tree.outcome_frequencies().sequences["safe"]
    whole = tree.birnbaum_importance("safe")
    parts = [tree.birnbaum_importance(path) for path in (first, second)]
    for event, value in whole.items():
        assert value == pytest.approx(
            sum(part[event] for part in parts), rel=1e-13
        )
    # An outcome named as a path is the outcome.
    swapped = EventTree(
        1.0,
        [("a", 0.1)],
        {("success",): ("failure",), ("failure",): "lost"},
    )
    assert swapped.birnbaum_importance(("failure",))["a"] == -1.0
    assert swapped.birnbaum_importance(("success",))["a"] == -1.0
    assert swapped.compare(
        EventTree(2.0, [("a", 0.1)]), ("failure",)
    ).estimate == pytest.approx(1.0 * 0.9 - 2.0 * 0.1, rel=1e-14)
    # So is one named for a single one of its paths.
    both = ("failure", "failure")
    named = {
        path: "fine" if path == ("success", "success") else both
        for path in EventTree(1.0, [("a", 0.1), ("b", 0.2)]).sequences
    }
    either = EventTree(3.0, [("a", 0.1), ("b", 0.2)], named)
    assert either.tornado(both).base_value == pytest.approx(
        3.0 * (1.0 - 0.9 * 0.8), rel=1e-14
    )


# -- sensitivities ------------------------------------------------------------


@pytest.mark.parametrize("name", COUNTED)
def test_the_sensitivities_by_counting_every_state(name):
    # An outcome's frequency is a straight line in each probability, and
    # in the initiating event's frequency.
    tree = event_tree_kinds()[name]
    for outcome in asked(tree):
        slopes = tree.parameter_sensitivity(outcome)
        assert slopes.pop(None) == {
            "frequency": pytest.approx(
                float(counted(tree, outcome)), rel=1e-13
            )
        }
        assert list(slopes) == list(tree.events)
        for event, given in slopes.items():
            ends = [
                counted(_with_event(tree, event, q), outcome)
                for q in (1.0, 0.0)
            ]
            assert given == {
                "p": pytest.approx(
                    tree.frequency * float(ends[0] - ends[1]),
                    rel=1e-9,
                    abs=1e-13,
                )
            }


def test_the_sensitivities_to_lives_against_closed_forms():
    # A shared support, exponential, and a Weibull event of one heading:
    # P(both lost) = s + (1 - s) x y.
    rate, alpha, beta = 0.002, 400.0, 1.8
    tree = EventTree(
        0.5,
        [
            (
                "a",
                heading(
                    "A", ["x", "s"], {"x": W([alpha, beta]), "s": E([rate])}
                ),
            ),
            ("b", heading("B", ["y", "s"], {"y": 0.1, "s": E([rate])})),
        ],
    )
    slopes = tree.parameter_sensitivity(("failure", "failure"), X)
    z = (X / alpha) ** beta
    x, dx_dz = -np.expm1(-z), np.exp(-z)
    s, ds_drate = -np.expm1(-rate * X), X * np.exp(-rate * X)
    by_hand = {
        None: {"frequency": s + (1 - s) * x * 0.1},
        "x": {
            "alpha": 0.5 * (1 - s) * 0.1 * dx_dz * z * -beta / alpha,
            "beta": 0.5 * (1 - s) * 0.1 * dx_dz * z * np.log(X / alpha),
        },
        "s": {"failure_rate": 0.5 * (1 - x * 0.1) * ds_drate},
        "y": {"p": 0.5 * (1 - s) * x},
    }
    assert set(slopes) == set(by_hand)
    for key, values in by_hand.items():
        assert set(slopes[key]) == set(values)
        for parameter, value in values.items():
            np.testing.assert_allclose(
                slopes[key][parameter], value, rtol=1e-8
            )


@pytest.mark.parametrize("rate, t", [(1e-12, 1.0), (1e-9, 1.0), (1.0, 45.0)])
def test_a_rare_event_and_a_sure_one_keep_their_sensitivity(rate, t):
    # The event's probability, or that it has not occurred, is lost beside
    # 1 here; its rate of change, t exp(-rate t), is not.
    tree = EventTree(2.0, [("a", heading("A", ["x"], {"x": E([rate])}))])
    slopes = tree.parameter_sensitivity(("failure",), t)
    assert slopes["x"]["failure_rate"] == pytest.approx(
        2.0 * t * math.exp(-rate * t), rel=1e-6
    )


def test_the_sensitivities_of_a_repaired_event_against_its_closed_form():
    lam, mu = 0.02, 0.5
    tree = EventTree(
        3.0,
        [
            (
                "power",
                heading(
                    "no power",
                    ["diesel"],
                    {
                        "diesel": {
                            "reliability": E([lam]),
                            "repairability": E([mu]),
                        }
                    },
                ),
            ),
            ("alarm", 0.1),
        ],
    )
    slopes = tree.parameter_sensitivity(("failure", "failure"), X)["diesel"]

    def down(a, b, t):
        return a / (a + b) * (1 - mp.exp(-(a + b) * t))

    for i, t in enumerate(X):
        for name, at, value in (
            ("reliability.failure_rate", lambda v: down(v, mu, t), lam),
            ("repairability.failure_rate", lambda v: down(lam, v, t), mu),
        ):
            assert slopes[name][i] == pytest.approx(
                3.0 * 0.1 * float(mp.diff(at, value)), rel=1e-5
            )


def test_the_sensitivity_of_a_repaired_event_early_in_its_life():
    # A Weibull shape's: the probability of being down by t rises as
    # t ** beta, so its log moves by log(t / alpha) a unit of the shape,
    # which a large step does not follow. No second failure by t matters.
    alpha, beta, mu = 1000.0, 2.5, 0.1
    spec = {"reliability": W([alpha, beta]), "repairability": E([mu])}
    tree = EventTree(1.0, [("a", heading("A", ["x"], {"x": spec}))])

    def down(shape, t):
        def begun(s):
            z = (s / alpha) ** shape
            return shape / s * z * mp.exp(-z) * mp.exp(-mu * (t - s))

        return mp.quad(begun, [0, t / 10, t])

    for t in (1.0, 10.0):
        slope = tree.parameter_sensitivity(("failure",), t)["x"]
        right = mp.diff(lambda shape: down(shape, t), beta, h=1e-6)
        assert slope["reliability.beta"] == pytest.approx(
            float(right), rel=1e-3
        )


def alone(model):
    """A tree that fails as the event ``"x"`` occurs."""
    return EventTree(1.0, [("a", heading("A", ["x"], {"x": model}))])


@pytest.mark.parametrize("mu", [0.0, 1e-9, -1e-17])
def test_a_life_with_a_median_of_about_one_unit_of_time(mu):
    # A log-scale parameter near 0, of which a share is no step at all.
    life = surv.LogNormal.from_params([mu, 0.5])
    z = math.log(0.8) / 0.5
    slopes = alone(life).parameter_sensitivity(("failure",), 0.8)["x"]
    assert slopes["mu"] == pytest.approx(
        -math.exp(-(z**2) / 2) / math.sqrt(2 * math.pi) / 0.5, rel=1e-7
    )


def still_down(t, failing, lasting, ends):
    """The integral over the first failures before ``t``, ``failing(u)`` at
    ``u``, of ``lasting(s)`` at what has passed since."""
    return float(mp.quad(lambda s: failing(t - s) * lasting(s), [0, *ends, t]))


def test_a_slope_that_only_a_grid_gives_is_its_own_at_each_time():
    """A unit that wears out in thirty stages and is mended in minutes, down
    a while after its first failure. A rarer time asked with the others,
    whose slope the grid does not settle, leaves theirs alone."""
    stages, wear, mean = 30, 0.03, 0.15277508463367665
    unit = {
        "reliability": surv.Gamma.from_params([stages, wear]),
        "repairability": surv.Gamma.from_params([1.0, 1 / mean]),
    }
    t = [30.1, 199.2, 273.6, 557.8]
    slopes = alone(unit).parameter_sensitivity(("failure",), t)["x"]

    def failing(u):  # the density's slope in the rate of the stages
        density = wear**stages * u**29 * mp.exp(-wear * u) / mp.factorial(29)
        return density * (stages / wear - u)

    right = [
        still_down(
            x,
            failing,
            lambda s: mp.exp(-s / mean),
            [mean, 5 * mean, 40 * mean],
        )
        for x in t[1:]
    ]
    np.testing.assert_allclose(
        slopes["reliability.beta"][1:], right, rtol=1e-3
    )
    # That time's own, of a chance of 1e-35, is next to nothing or none.
    assert 0.0 <= slopes["reliability.beta"][0] < 1e-30


def test_a_slope_of_next_to_nothing_is_given_for_its_time_alone():
    """Two lognormals, a life and a repair, long before the life's median:
    beside chances of up to 5% at later times, a chance of 6e-14 of being
    down is moved by the grid as by the steps, and a slope no surer than
    1e-15 is not given, with a warning; asked for alone, it has a grid of its
    own, which gives it."""
    unit = {
        "reliability": surv.LogNormal.from_params([7.0, 0.2]),
        "repairability": surv.LogNormal.from_params([3.0, 1.0]),
    }
    t = [250.0, 300.0, 400.0, 1000.0]
    tree = alone(unit)
    with pytest.warns(UserWarning, match=r"t = \[250\.0\].*that time alone"):
        slopes = tree.parameter_sensitivity(("failure",), t)["x"]
    first = tree.parameter_sensitivity(("failure",), t[0])["x"]

    def failing(u):
        return mp.npdf((mp.log(u) - 7.0) / 0.2) / (0.2 * u) if u else mp.mpf(0)

    for lever, lasting in (
        ("mu", lambda z: mp.npdf(z)),
        ("sigma", lambda z: z * mp.npdf(z)),
    ):
        right = [
            still_down(
                x,
                failing,
                lambda s: lasting(mp.log(s) - 3.0) if s else mp.mpf(0),
                [1.0, 5.0, 20.0, 50.0, 150.0],
            )
            for x in t[:3]
        ]
        given = slopes[f"repairability.{lever}"]
        if lever == "mu":
            assert math.isnan(given[0])
        else:
            # To the standard's least allowance.
            np.testing.assert_allclose(given[0], right[0], rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            first[f"repairability.{lever}"], right[0], rtol=1e-4
        )
        np.testing.assert_allclose(given[1:3], right[1:], rtol=1e-4)


def test_units_dead_on_arrival_and_units_that_never_fail():
    # F = f0 (1 - F0) + p F0, of a Weibull's F0 here from 1e-12 to 1: most
    # of F is the units dead on arrival, which its slopes are not.
    alpha, beta, p, f0 = 1000.0, 3.0, 0.8, 0.3
    t = np.array([0.1, 50.0, 900.0, 3000.0])
    z = (t / alpha) ** beta
    by_hand = {
        "alpha": (p - f0) * np.exp(-z) * z * -beta / alpha,
        "beta": (p - f0) * np.exp(-z) * z * np.log(t / alpha),
        "lfp_p": -np.expm1(-z),
        "f0": np.exp(-z),
    }
    batch = W([alpha, beta], lfp_p=p, f0=f0)
    slopes = alone(batch).parameter_sensitivity(("failure",), t)["x"]
    assert list(slopes) == list(by_hand)
    for name, right in by_hand.items():
        np.testing.assert_allclose(slopes[name], right, rtol=1e-7)
    # A hazard ratio is on the whole of it: 1 - (1 - F) ** 2.
    works = p * np.exp(-z) + 1 - p - f0 * np.exp(-z)
    batch = W([alpha, beta], lfp_p=p, f0=f0, hr=2.0)
    slopes = alone(batch).parameter_sensitivity(("failure",), t[1:3])["x"]
    for name, right in by_hand.items():
        np.testing.assert_allclose(
            slopes[name], (2 * works * right)[1:3], rtol=1e-7
        )


def seen_by_tests(hour=1.0, rate=1e-3, **options):
    """A failure at a ``rate`` an hour, found by a test every 100 and
    repaired in next to no time, in the units an ``hour`` is so many of."""
    return {
        "reliability": E([rate / hour]),
        "repairability": E([1e6 / hour]),
        "inspection": {"interval": 100.0 * hour, **options},
    }


@pytest.mark.parametrize("rate", [1e-3, 1e-17])
@pytest.mark.parametrize("t", [150.0, 1050.0, 5003.0, 5050.0, 5097.0, 10003.0])
def test_the_slope_in_a_test_interval_many_tests_on(t, rate):
    # Down since the last test, the nth: 1 - exp(-rate (t - n interval)).
    # The later the test, the further a change of the interval moves it,
    # however rarely the unit fails.
    n = t // 100
    tree = alone(seen_by_tests(rate=rate))
    slopes = tree.parameter_sensitivity(("failure",), t)["x"]
    since = math.exp(-rate * (t - 100 * n))
    assert slopes["inspection.interval"] == pytest.approx(
        -n * rate * since, rel=1e-6, abs=0.0
    )
    assert slopes["reliability.failure_rate"] == pytest.approx(
        (t - 100 * n) * since, rel=1e-6
    )


@pytest.mark.parametrize("q", [0.0, 0.999, 1.0])
def test_the_slope_of_a_probability(q):
    slopes = alone(q).parameter_sensitivity(("failure",))["x"]
    assert slopes == {"p": pytest.approx(1.0, rel=1e-12)}


@pytest.mark.parametrize("hour", [1e-6, 1.0, 1e6])
def test_a_slope_at_the_end_of_a_range(hour):
    # An offset of 0 moves one way only: the last test was 50 hours ago.
    tree = alone(seen_by_tests(hour, offset=0.0))
    slopes = tree.parameter_sensitivity(("failure",), 850.0 * hour)["x"]
    assert slopes["inspection.offset"] * hour == pytest.approx(
        -1e-3 * math.exp(-0.05), rel=1e-6
    )


def test_a_slope_near_the_end_of_a_range():
    # The first step takes a coverage of 0.995 past 1, and the next do not.
    # Up after a test if up after the one before and then not failed, or
    # failed and seen: no full test yet, and the last test was 50 ago.
    c, fails = 0.995, -math.expm1(-0.1)
    tree = alone(seen_by_tests(coverage=c, full_test=1000.0))
    slopes = tree.parameter_sensitivity(("failure",), 850.0)["x"]
    assert slopes["inspection.coverage"] == pytest.approx(
        -8 * (1 - fails * (1 - c)) ** 7 * fails * math.exp(-0.05), rel=1e-6
    )


def test_there_is_no_slope_at_the_very_time_of_a_test():
    # The test falls before the time or after it as the interval moves.
    tree = alone(seen_by_tests())
    with pytest.warns(
        UserWarning,
        match=r"no slope in 'inspection\.interval' of 'x' at t = \[500\.0\], "
        r"given as nan: .* \(ask a little before or after it\)",
    ) as warned:
        slopes = tree.parameter_sensitivity(("failure",), [450.0, 500.0])
    assert len(warned) == 1 and warned[0].filename == __file__
    slopes = slopes["x"]
    assert np.isnan(slopes["inspection.interval"]).tolist() == [False, True]
    assert np.isfinite(slopes["reliability.failure_rate"]).all()
    # An outcome that the event does not move does not move with its tests.
    tree = EventTree(
        1.0,
        [("a", heading("A", ["x"], {"x": seen_by_tests()})), ("b", 0.1)],
        {
            (None, "success"): "good",
            (None, "failure"): "bad",
        },
    )
    slopes = tree.parameter_sensitivity("bad", 500.0)["x"]
    assert set(slopes.values()) == {0.0}


def test_the_first_step_can_be_given():
    # The 10,000th test a tenth of an hour ago: the default's smallest step
    # moves it past the time, and a smaller first step's do not.
    t = 1e6 + 0.1
    tree = alone(seen_by_tests())
    with pytest.warns(UserWarning, match="given as nan"):
        slopes = tree.parameter_sensitivity(("failure",), t)["x"]
    assert math.isnan(slopes["inspection.interval"])
    slopes = tree.parameter_sensitivity(("failure",), t, 1e-5)["x"]
    assert slopes["inspection.interval"] == pytest.approx(
        -10.0 * math.exp(-1e-4), rel=1e-6
    )
    for bad in (0.0, 0.5, -1e-5, "small", True):
        with pytest.raises(ValueError, match="rel_step must be"):
            tree.parameter_sensitivity(("failure",), 50.0, bad)


# -- levers -------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(event_tree_kinds()))
def test_the_levers_are_what_the_sensitivities_report(name):
    tree = event_tree_kinds()[name]
    levers = tree.levers()
    assert all(isinstance(lever, Lever) for lever in levers)
    outcome = next(iter(tree.sequences.values()))
    reported = tree.parameter_sensitivity(outcome, 50.0)
    assert [(lever.key, lever.name) for lever in levers] == [
        (key, parameter) for key, d in reported.items() for parameter in d
    ]
    own = not isinstance(tree.initiator, FaultTree)
    assert (levers[0].key is None) == own
    for lever in levers:
        low, high = lever.bounds
        assert low <= lever.value <= high
        assert not (lever.discrete or lever.calendar)
        for past in (low - 1.0, high + 1.0):
            if math.isfinite(past):
                with pytest.raises(ValueError, match="cannot be"):
                    tree.with_levers({lever: past})


@pytest.mark.parametrize("name", sorted(event_tree_kinds()))
def test_the_tree_with_a_lever_moved_moves_by_its_sensitivity(name):
    # The two ways agree: each lever's slope, and the tree rebuilt with
    # the lever either side.
    tree = event_tree_kinds()[name]
    outcomes = list(dict.fromkeys(tree.sequences.values()))
    slopes = {o: tree.parameter_sensitivity(o, 50.0) for o in outcomes}
    for lever in tree.levers():
        h = 1e-4 * lever.value
        up, down = (
            tree.with_levers({(lever.key, lever.name): lever.value + step})
            .outcome_frequencies(50.0)
            .frequencies
            for step in (h, -h)
        )
        for outcome in outcomes:
            assert (up[outcome] - down[outcome]) / (2 * h) == pytest.approx(
                slopes[outcome][lever.key][lever.name], rel=1e-4, abs=1e-11
            )


def test_a_lever_moves_a_shared_event_in_every_heading():
    tree = shared_tree()
    moved = tree.with_levers(
        {
            ("power", "p"): 0.05,
            ("detection", "p"): 0.02,
            (None, "frequency"): 1,
        }
    )
    assert moved.frequency == moved.initiator == 1.0
    assert moved.events["power"] == 0.05
    assert moved.headings["detection"] == 0.02
    for name in ("injection", "recirculation"):
        assert moved.headings[name].events["power"] == 0.05
    by_hand = enumerated(moved)
    for path, value in moved.sequence_probabilities().probabilities.items():
        assert value == pytest.approx(float(by_hand[path]), rel=1e-13)
    # The tree it came from is as it was, and a copy moves nothing.
    assert tree.events["power"] == 0.01 and tree.frequency == 0.1
    copy = tree.with_levers({})
    assert copy is not tree
    assert copy.sequence_frequencies() == tree.sequence_frequencies()


def test_the_levers_of_tested_events():
    def tested(interval):
        return {
            "reliability": E([1e-3]),
            "repairability": E([0.1]),
            "inspection": {"interval": interval},
        }

    tree = EventTree(
        1.0,
        [
            ("a", heading("A", ["x"], {"x": tested(100.0)})),
            ("b", heading("B", ["y"], {"y": tested(70.0)})),
        ],
    )
    intervals = {
        lever.key: lever
        for lever in tree.levers()
        if lever.name == "inspection.interval"
    }
    # Its values are at a time, so no lever moves a long run's calendar.
    assert {k: v.value for k, v in intervals.items()} == {"x": 100, "y": 70}
    assert not any(lever.calendar for lever in intervals.values())
    moved = tree.with_levers({intervals["x"]: 80.0})
    assert moved.headings["a"].events["x"]["inspection"]["interval"] == 80.0


def test_a_lever_the_tree_does_not_have():
    tree = shared_tree()
    with pytest.raises(
        ValueError,
        match="'powr' has no levers: it is no "
        "event with a model, or the initiating event .None."
        ".*Did you mean 'power'",
    ):
        tree.with_levers({("powr", "p"): 0.1})
    with pytest.raises(ValueError, match="None has no lever 'rate'"):
        tree.with_levers({(None, "rate"): 0.1})
    with pytest.raises(ValueError, match="'frequency' of None cannot be -1"):
        tree.with_levers({(None, "frequency"): -1.0})
    initiated = event_tree_kinds()["repaired events, an initiator tree"]
    with pytest.raises(ValueError, match="where its frequency is a number"):
        initiated.with_levers({(None, "frequency"): 0.1})


# -- tornado and compare ------------------------------------------------------


@pytest.mark.parametrize("name", COUNTED)
def test_a_tornado_s_ends_by_counting_every_state(name):
    tree = event_tree_kinds()[name]
    outcome = list(tree.sequences.values())[-1]
    result = tree.tornado(outcome, relative=0.5)
    f = tree.frequency
    base = float(counted(tree, outcome))
    assert result.quantity == "outcome_frequency"
    assert result.base_value == pytest.approx(f * base, rel=1e-13)
    assert {row.key for row in result.rows} == {None, *tree.events}
    for row in result.rows:
        for end, value in (
            (row.low, row.value_low),
            (row.high, row.value_high),
        ):
            right = (
                end * base
                if row.key is None
                else f
                * float(counted(_with_event(tree, row.key, end), outcome))
            )
            assert value == pytest.approx(right, rel=1e-12)
        assert row.low == pytest.approx(0.5 * row.base)
    swings = [row.swing for row in result.rows]
    assert swings == sorted(swings, reverse=True)


def test_a_tornado_s_ranges():
    tree = EventTree(0.5, [("a", 0.8), ("b", 0.0)])
    result = tree.tornado(
        ("failure", "failure"), ranges={("a", "p"): (0.7, 1.2)}
    )
    (row,) = [row for row in result.rows if row.key == "a"]
    assert (row.low, row.high, row.cut) == (0.7, 1.0, True)
    assert [skipped["key"] for skipped in result.skipped] == ["b"]
    with pytest.raises(ValueError, match="tornado takes one time t"):
        tree.tornado(("failure", "failure"), X)
    with pytest.raises(ValueError, match="is not an outcome of the event"):
        tree.tornado("lost")


def test_two_designs_compared():
    def design(relief):
        return EventTree(
            0.2,
            [("alarm", 0.1), ("relief", relief)],
            {
                ("success", None): "safe",
                ("failure", "success"): "safe",
                ("failure", "failure"): "release",
            },
        )

    # Two valves, one of which must open, for one.
    pair = heading(
        "shut",
        ["valve 1", "valve 2"],
        {"valve 1": 0.01, "valve 2": 0.02},
        "and",
    )
    gain = design(pair).compare(design(0.01), "release")
    assert gain.method == "exact" and gain.standard_error == 0.0
    right = 0.2 * 0.1 * (0.01 * 0.02 - 0.01)
    assert gain.estimate == pytest.approx(right, rel=1e-13)
    assert gain.lower == gain.upper == gain.estimate
    path = ("failure", "failure")
    assert design(pair).compare(design(0.01), path) == gain
    # At a time, for events with lives.
    lasting = event_tree_kinds()["lifetime models"]
    twice = EventTree(2.0 * lasting.frequency, lasting.headings)
    assert twice.compare(lasting, path, 50.0).estimate == pytest.approx(
        lasting.sequence_frequencies(50.0).frequencies[path], rel=1e-12
    )


def test_what_compare_refuses():
    tree = shared_tree()
    path = ("failure",) * 3
    with pytest.raises(TypeError, match="takes another EventTree"):
        tree.compare(tree.sequence_tree(path), path)
    named = event_tree_kinds()["protection layers (LOPA)"]
    with pytest.raises(
        ValueError, match="'release' is not an outcome of the " "event tree: "
    ):
        tree.compare(named, "release")
    with pytest.raises(ValueError, match="of the event tree compared with"):
        named.compare(tree, "release")
    with pytest.raises(ValueError, match="compare takes one time t"):
        tree.compare(tree, path, X)
    with pytest.raises(ValueError, match="confidence"):
        tree.compare(tree, path, confidence=95)


def test_the_routes_of_what_moves_the_answer():
    report = event_tree_kinds()["a shared support event"].analysis_routes()
    assert report["parameter_sensitivity"].route == routes.NUMERICAL
    for name in (
        "importances",
        "tornado",
        "compare",
        "risk_achievement_worth",
    ):
        assert report[name].route == routes.EXACT
