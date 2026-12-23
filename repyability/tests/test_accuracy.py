"""Every result against the accuracy standard (``docs/accuracy.md``): the
fixed problems, three seeds of each drawn one, and that no result is left
out of the check without saying so."""

import pytest

from repyability.tests.accuracy import coverage, load, standard
from repyability.tests.accuracy.__main__ import END, PAGE, START

PROBLEMS = load()
SEEDS = 3


CASES = [
    pytest.param(name, seed, id=f"{name}-{seed}")
    for name, problem in sorted(PROBLEMS.items())
    for seed in (range(SEEDS) if problem.is_drawn else (0,))
]


def _listed() -> str:
    """The table of the latest check, in the documentation."""
    return PAGE.read_text(encoding="utf-8").split(START)[1].split(END)[0]


@pytest.mark.parametrize("name, seed", CASES)
def test_a_problem_is_within_the_standard(name, seed):
    listed = _listed()
    answers = PROBLEMS[name].answers(seed)
    assert answers, f"{name} (seed {seed}) checks nothing."
    for answer in answers:
        check = answer.check()
        assert not check.missed, str(check)
        assert f"`{answer.method}`" in listed, (
            f"{answer.method} is checked, and is not in the table of "
            "docs/accuracy.md: run python -m repyability.tests.accuracy "
            "--drawn 20 --write."
        )


def test_every_result_is_checked_or_said_not_to_be():
    listed = _listed()
    every = coverage.results()
    checked = {name for name in every if f"`{name}`" in listed}
    assert checked | coverage.NOT_YET == every, (
        "These results have no accuracy problem: "
        f"{sorted(every - checked - coverage.NOT_YET)}; these are no longer "
        f"results: {sorted(coverage.NOT_YET - every)}."
    )
    assert not checked & coverage.NOT_YET, (
        "Take these off NOT_YET, they are checked now: "
        f"{sorted(checked & coverage.NOT_YET)}."
    )


def test_a_miss_is_seen():
    # 0.2% off is a miss, and one that was warned of or refused is not.
    def warned():
        import warnings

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


def test_what_a_result_is_measured_by():
    off = standard.Answer("it", [0.0, 2e-15], [0.0, 1e-15]).check().off
    assert off == pytest.approx(1e-3)  # a share of 1e-12, not of 1e-15
    net = standard.Answer("it", 1.5, 1.0, size=1000.0).check()
    assert net.off == pytest.approx(5e-4) and not net.missed
    guess = standard.Answer("it", 1.4, 1.0, standard_error=0.1).check()
    assert guess.off == pytest.approx(4.0) and not guess.missed
