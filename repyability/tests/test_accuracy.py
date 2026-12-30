"""Every result against the accuracy standard (``docs/accuracy.md``): the
fixed problems, one seed of each drawn one, and that no result is left out
of the check without saying so. (A release is checked with twenty seeds of
each, which writes the page's table: see CONTRIBUTING.)"""

import warnings

import numpy as np
import pytest

from repyability.tests.accuracy import coverage, digits, load, standard
from repyability.tests.accuracy.__main__ import shown, table, unchecked
from repyability.tests.accuracy.chain import Chain, as_events
from repyability.tests.accuracy.repairable import SHAPES
from repyability.tests.accuracy.single_parts import Life, on_many_stops
from repyability.tests.accuracy.systems import Stages, System, Unit

# The whole check, or none of it, and said so.
pytest.importorskip("mpmath", reason=digits.NEEDED)

PROBLEMS = load()
SEEDS = 1


CASES = [
    pytest.param(name, seed, id=f"{name}-{seed}")
    for name, problem in sorted(PROBLEMS.items())
    for seed in (range(SEEDS) if problem.is_drawn else (0,))
]


@pytest.mark.parametrize("name, seed", CASES)
def test_a_problem_is_within_the_standard(name, seed):
    listed, _ = shown()
    answers = PROBLEMS[name].answers(seed)
    assert answers, f"{name} (seed {seed}) checks nothing."
    for answer in answers:
        check = answer.check()
        assert not check.missed, str(check)
        assert answer.method in listed, (
            f"{answer.method} is checked, and is not in the table of "
            "docs/accuracy.md: run python -m repyability.tests.accuracy "
            "--drawn 20 --write."
        )


def test_every_result_is_checked_or_said_not_to_be():
    listed, text = shown()
    every = coverage.results()
    checked = every & listed
    assert checked | coverage.NOT_YET == every, (
        "These results have no accuracy problem: "
        f"{sorted(every - checked - coverage.NOT_YET)}; these are no longer "
        f"results: {sorted(coverage.NOT_YET - every)}."
    )
    assert not checked & coverage.NOT_YET, (
        "Take these off NOT_YET, they are checked now: "
        f"{sorted(checked & coverage.NOT_YET)}."
    )
    assert unchecked() in text, "The page lists others: write it again."


@pytest.mark.parametrize(
    "name, seed",
    [
        # The cost dips many times along the tests' interval.
        ("money.when_to_replace_or_test_one", 310017),
        # A planned replacement that one run in a thousand misses.
        ("money.what_the_runs_say", 300014),
        # The best age is a hundredth of the time between failures.
        ("single_parts.mended_or_replaced", 310002),
        # A density with no bound, where no point of the grid is.
        ("single_parts.the_next_one", 310017),
        # What one part's chances are off by, twenty times over.
        ("spares.used_by_a_time", 330018),
        # A call-out crew's fee and rate.
        ("system_results.simulated", 330017),
        # None can fail before it is replaced: a count of 0, to rounding.
        ("by_age.put_in_late", 330013),
        # A time some last digits past one that a life starts at.
        ("fault_trees.causes_of_the_top_event", 330008),
    ],
)
def test_a_right_answer_that_was_wrong(name, seed):
    for answer in PROBLEMS[name].answers(seed):
        check = answer.check()
        assert not check.missed, str(check)


def test_a_miss_is_seen():
    # 0.2% off is a miss, and one that was warned of or refused is not.
    def warned():
        warnings.warn("Only about right.")
        return 1.002

    def refused():
        raise NotImplementedError("Not worked out.")

    checks = [
        standard.Answer("it", given, 1.0).check()
        for given in (1.0005, lambda: 1.002, float("nan"), warned, refused)
    ]
    assert [c.missed for c in checks] == [False, True, True, False, False]
    assert checks[3].warned == ["Only about right."]
    assert checks[4].refused == "Not worked out."
    # The page's worst error is of what was given with nothing said.
    said = [("", None, checks[k]) for k in (0, 3, 4)]
    assert table(said).endswith("| `it` | 3 | 1 | 1 | 0.05% |")


def test_a_warning_is_held_to_the_figure_it_names():
    def said(off, *texts, **how):
        def given():
            for text in texts:
                warnings.warn(text)
            return 1 + off

        return standard.Answer("it", given, 1.0, **how).check()

    # As the package's warnings say how far off a result may be.
    for text, share in (
        ("the last two solutions agree to 5.1e-05 (relative).", 5.1e-5),
        ("may be out by up to 2.0e-03 (relative) just after", 2e-3),
        ("it changed by 0.04 (relative) from the grid of half", 0.04),
        ("are 3.1e-04 of the value apart. Estimate it", 3.1e-4),
        ("The value for ever may be out by 0.004 of itself (npv", 0.004),
        ("may be off by about 2.5% (two standard errors: 1.2", 0.025),
        ("may be off by 0.3% of itself or more (3 of the times", 0.003),
        ("is sure to 0.1% of itself: one may be 3.5% off.", 0.035),
        ("a percentile may be up to 2.00% off (moved says", 0.02),
        ("The cost has not settled: it moved by 1.5% as its", 0.015),
    ):
        assert standard.named(text) == pytest.approx(share), text
    for text in (
        "did not reach its target accuracy (1e-08, relative) within 90",
        "about 3.5% off a rate-based split at Q = 0.1",
        "with the 5th and 95th percentiles; 7% a year; Q = 0.3.",
    ):
        assert standard.named(text) is None, text
    # Up to ten times the figure, and always up to the standard's 0.1%.
    named = "The last two solutions agree to 1e-03 (relative)."
    close = "The last two solutions agree to 1e-06 (relative)."
    assert not said(0.009, named).missed and said(0.011, named).missed
    assert not said(0.0009, close).missed and said(0.0011, close).missed
    assert not said(0.009, close, named).missed
    assert "warned The last two" in str(said(0.011, named))
    # One that names none says that it may be off by anything, and so does
    # any of a simulated result.
    assert not said(0.5, close, "Only about right.").missed
    assert not said(0.5, close, standard_error=0.01).missed


def test_what_a_result_is_measured_by():
    off = standard.Answer("it", [0.0, 2e-15], [0.0, 1e-15]).check().off
    assert off == pytest.approx(1e-3)  # a share of 1e-12, not of 1e-15
    net = standard.Answer("it", 1.5, 1.0, size=1000.0).check()
    assert net.off == pytest.approx(5e-4) and not net.missed
    guess = standard.Answer("it", 1.4, 1.0, standard_error=0.1).check()
    assert guess.off == pytest.approx(4.0) and not guess.missed


def test_a_chain_keeps_its_digits_over_a_hundred_million_steps():
    # A unit up or down at constant rates, followed in the smallest steps
    # any problem takes: in closed form, how likely it is to be down, and
    # how often it has failed.
    fails, mended, step = 3e-4, 0.05, 1e-4
    chain = Chain(
        {"up": 1.0},
        lambda state: (
            [(fails, "down", {"failures": 1.0})]
            if state == "up"
            else [(mended, "up", {})]
        ),
    )
    steps = np.array([12_345, 10_000_000, 123_456_789])
    at, both, t = chain.follow(steps, step), fails + mended, steps * step
    settled = -np.expm1(-both * t)
    down = fails / both * settled
    assert at.probability(lambda s: s == "down") == pytest.approx(
        down, rel=1e-12
    )
    up_for = t - fails / both * (t - settled / both)
    assert at.count("failures") == pytest.approx(fails * up_for, rel=1e-12)


def test_a_kink_has_no_slope():
    # Two units off line for their work on one day: less of the time
    # together if either's day moves, whichever way it does.
    off = Stages(((1.0, 1, 20.0),))
    units = {
        name: Unit(Stages(((1.0, 1, 1e-4),)), None, replaced=(10_000 * n, off))
        for name, n in (("a", 1), ("b", 2))
    }
    system = System(units, SHAPES["parallel"][1], step=1e-3)
    until = 25_000

    def down(system):
        at = system.chain(until=until).follow(
            [until], system.step, system.schedule(until)
        )
        return at.count("downtime")

    slopes = system.slopes(down)
    for name in units:
        assert np.isnan(slopes[name, "preventive.interval"])
        assert np.isfinite(slopes[name, "reliability.failure_rate"])
        assert slopes[name, "preventive.duration.failure_rate"] < 0


@pytest.mark.parametrize("mended", [1.0, 100.0])
def test_as_many_events_as_say_how_uncertain_a_total_is(mended):
    # Outages at random, each of an exponential length: the time down over
    # its variance is as of half as many all alike. (0.1 of them here.)
    pair = Chain(
        {"up": 1.0},
        lambda s: [(1e-4, "down", {})] if s == "up" else [(mended, "up", {})],
        lambda s: {"down time": 1.0} if s == "down" else {},
    )
    assert as_events(pair, "down time", 1000.0) == pytest.approx(
        0.05, rel=1e-3
    )


def test_no_part_is_lost_in_a_long_run_over_many_stops():
    # A part that fails is replaced, however often: what a rule costs a day
    # over 81 cycles of the stops is what it costs over one.
    life = Life(((0.4, "weibull", 75.0, 1.0), (0.6, "weibull", 570.0, 1.4)))
    stops = [(7, 209.999, 4.0), (11, 180.999, 0.8), (13, 160.999, 0.6)]
    one, many = (
        on_many_stops(life, stops, 57.0, 5000, 5000 + cycles * 1001)
        for cycles in (1, 81)
    )
    assert many == pytest.approx(one, rel=1e-9)


@pytest.mark.parametrize(
    "name, seed",
    [
        # A pair that starts down, for a millionth of the window it is asked
        # of: over all of it, that is much of the time it is down.
        ("system_results.importance_of_units", 350009),
        # Parts that no shock fails, far outlasting those that one does.
        ("diagrams.outside_shocks", 350017),
        # A load that jumps at a time that no even step ends at.
        ("paths_and_levers.under_changing_covariates", 350006),
        # A share dead on arrival moved past the share that ever fails.
        ("repairable_designs.one_against_another", 350007),
        # The cost of waiting leaps at an age, within a rounding of it.
        ("single_parts.replaced_next", 370017),
    ],
)
def test_the_right_answers_that_were_not(name, seed):
    for answer in PROBLEMS[name].answers(seed):
        check = answer.check()
        assert not check.missed, str(check)
