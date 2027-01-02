"""The long run of a Markov chain by sweeps over its states
(``_sweeps.Sweeps``), against elimination without subtractions written out
here, which keeps every probability's digits whatever the rates, and against
closed forms of a queue of alike units."""

import math

import numpy as np
import pytest
from scipy import sparse

from repyability.rbd import _crew_chain, _sweeps


def eliminated(rates: np.ndarray) -> np.ndarray:
    """The long-run distribution of a chain of these rates by Grassmann,
    Taksar and Heyman's elimination: nothing is taken from anything."""
    q = np.array(rates, dtype=float)
    np.fill_diagonal(q, 0.0)
    for k in range(len(q) - 1, 0, -1):
        q[:k, k] /= q[k, :k].sum()
        q[:k, :k] += np.outer(q[:k, k], q[k, :k])
    p = np.ones(len(q))
    for k in range(1, len(q)):
        p[k] = p[:k] @ q[:k, k]
    return p / p.sum()


def chain_of(lives, repairs, crews, priorities=None, **more):
    """The crews' chain of units with these mean lives and repairs."""
    return _crew_chain.solve(
        range(len(lives)),
        [1.0 / life for life in lives],
        [1.0 / repair for repair in repairs],
        priorities or [0.0] * len(lives),
        crews,
        **more,
    )


CASES = {
    "quick repairs": ([500.0, 2e3, 1e4, 7e4], [5.0, 20.0, 1.0, 9.0], 1, {}),
    "two crews": ([50.0, 20.0, 10.0, 70.0], [5.0, 20.0, 1.0, 9.0], 2, {}),
    "six decades": ([1.0, 1e5, 1e6, 30.0], [1e-1, 40.0, 1e3, 1e-3], 1, {}),
    "a repair as long as a life": ([10.0] * 5, [10.0, 9, 8, 7, 6], 1, {}),
    "repairs 50 times a life": ([10.0, 20, 30, 40], [500.0] * 4, 1, {}),
    "priorities": (
        [50.0, 20.0, 10.0, 70.0],
        [5.0, 20.0, 1.0, 9.0],
        1,
        {"priorities": [0.0, 2.0, 1.0, 2.0]},
    ),
    "a call-out crew": (
        [50.0, 20.0, 10.0, 70.0],
        [5.0, 20.0, 1.0, 9.0],
        1,
        {"call_when": 2},
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_every_probability_keeps_its_own_digits(name):
    lives, repairs, crews, more = CASES[name]
    chain = chain_of(lives, repairs, crews, **more)
    right = eliminated(chain.generator.toarray())
    np.testing.assert_allclose(chain.probabilities, right, rtol=1e-11)


def test_a_unit_that_never_fails_is_never_down():
    with_it = chain_of([100.0, math.inf, 300.0], [10.0, 10.0, 20.0], 1)
    without = chain_of([100.0, 300.0], [10.0, 20.0], 1)
    down = ~with_it.up[:, 1]
    assert down.any() and (with_it.probabilities[down] == 0.0).all()
    for theirs, own in ((0, 0), (2, 1)):
        assert with_it.availability(theirs) == pytest.approx(
            without.availability(own), rel=1e-12
        )
    still = chain_of([math.inf] * 2, [10.0] * 2, 1)
    assert still.probabilities[0] == 1.0 and still.probabilities.sum() == 1.0


def queue_of(units: int, crews: int, failing: float, mending: float):
    """How many of alike units are down, in closed form: a birth and death
    chain, each probability the one before times a rate over a rate."""
    shares = [1.0]
    for k in range(units):
        shares.append(
            shares[-1] * (units - k) * failing / (min(k + 1, crews) * mending)
        )
    return np.array(shares) / math.fsum(shares)


@pytest.mark.parametrize("crews", [1, 2])
@pytest.mark.parametrize("load", [1e-3, 0.3, 3.0])
def test_the_slope_in_every_rate_at_once(crews, load):
    """Of the chance that three or more of five alike units are down: by
    the closed form, the slopes in all the failure rates add up to that in
    the one they have in common, and are alike."""
    units, mending = 5, 0.1
    failing = load * mending

    def chance(failing, mending):
        return queue_of(units, crews, failing, mending)[3:].sum()

    chain = chain_of([1 / failing] * units, [1 / mending] * units, crews)
    down = (~chain.up).sum(axis=1)
    assert chain.probabilities @ (down >= 3) == pytest.approx(
        chance(failing, mending), rel=1e-12
    )
    slopes = chain.slopes((down >= 3).astype(float))
    fails, mends = slopes[:units], slopes[units:]
    np.testing.assert_allclose(fails, fails[0], rtol=1e-10)
    np.testing.assert_allclose(mends, mends[0], rtol=1e-10)
    # The closed form's slope, its value being a ratio of polynomials: a
    # complex step takes nothing from anything.
    shares = [1.0]
    for k in range(units):
        rate = failing + 1e-30j
        shares.append(
            shares[-1] * (units - k) * rate / (min(k + 1, crews) * mending)
        )
    right = (sum(shares[3:]) / sum(shares)).imag / 1e-30
    assert fails.sum() == pytest.approx(right, rel=1e-10)
    # Only the ratio of the two rates counts.
    assert mends.sum() == pytest.approx(-right * load, rel=1e-10)


def test_sweeps_that_do_not_settle_say_what_to_do(monkeypatch):
    monkeypatch.setattr(_sweeps, "MAX_WORK", 1e6)
    chain_of([100.0, 200, 300, 400], [10.0] * 4, 1)  # (in a few sweeps)
    with pytest.raises(NotImplementedError, match="Simulate the system"):
        chain_of([1.0, 2.0, 3.0, 4.0], [1e4, 3e3, 5e3, 1e3], 1)


def test_the_states_of_a_chain_serve_every_rate():
    """Given the moves of a chain, one with other rates is not enumerated,
    and is the same as if it were."""
    first = chain_of([100.0, 200.0, 300.0], [10.0, 20.0, 5.0], 1)
    again = chain_of([10.0, 50.0, 70.0], [1.0, 2.0, 3.0], 1, moves=first.moves)
    fresh = chain_of([10.0, 50.0, 70.0], [1.0, 2.0, 3.0], 1)
    assert again.moves is first.moves
    assert (again.probabilities == fresh.probabilities).all()
    assert (again.generator != fresh.generator).nnz == 0


def test_a_chain_that_goes_round_settles():
    """One whose sweeps come to the last digits at once, which then move no
    more or less for going on."""
    rates = sparse.csr_matrix([[0.0, 0.3, 0.0], [0.2, 0.0, 0.7], [0.1, 0, 0]])
    generator = rates - sparse.diags(np.asarray(rates.sum(axis=1)).ravel())
    sweeps = _sweeps.Sweeps(generator, np.arange(3))
    np.testing.assert_allclose(
        sweeps.long_run(), eliminated(rates.toarray()), rtol=1e-15
    )
