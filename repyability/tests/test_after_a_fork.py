"""Exact values in a process that has forked, and in the one it made.

``n_jobs``' processes start by a fork on Linux (up to Python 3.13), as a
user's own ``multiprocessing`` does. A fork stops the threads of OpenBLAS, and
in the one that scipy 1.16.2 to 1.17.1 holds a factorisation that is the next
call to use them never comes back (scipy/scipy#23686):
``vectors.to_factorise`` has them started first. Each case is a program of its
own, with those threads whatever the test run is held to
(``OPENBLAS_NUM_THREADS``), and a clock that ends it: nothing else ends one
that is stuck.
"""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    not hasattr(os, "fork"), reason="no fork on this platform"
)

#: What each program needs, and a run whose two processes it forks.
START = """
import os, signal, sys
import numpy as np
import surpyval as surv
from scipy import linalg
from repyability import (
    NonRepairable, Opportunities, Opportunity, RepairableRBD
)
from repyability.rbd._exponentials import exponentials, time_of
from repyability.utils.vectors import to_factorise

signal.alarm(600)

def forked():
    unit = {
        "reliability": surv.Weibull.from_params([100.0, 2.0]),
        "repairability": surv.Exponential.from_params([0.5]),
    }
    RepairableRBD([("s", "a"), ("a", "t")], {"a": unit}).availability(
        1000.0, mc_samples=500, seed=1, n_jobs=2, engine="python"
    )
"""


def comes_back(program: str, *given) -> None:
    """``program``, given ``given``, ends by itself, and well."""
    threads = {k: v for k, v in os.environ.items() if "NUM_THREADS" not in k}
    done = subprocess.run(
        [sys.executable, "-c", START + program, *given],
        capture_output=True,
        text=True,
        env=threads,
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])


# (Which sizes get stuck goes by the kind of processor: 200 to 250 and 400 to
# 500 of these on the two that this was found on.)
@pytest.mark.parametrize("side", [200, 220, 300, 400, 450, 500])
def test_a_factorisation_in_both_processes(side):
    comes_back(
        """
side = int(sys.argv[1])
matrix = np.random.default_rng(side).random((side, side))
matrix += side * np.eye(side)
for solve in (
    lambda a, b: linalg.lu_solve(linalg.lu_factor(to_factorise(a)), b),
    lambda a, b: linalg.inv(to_factorise(a)) @ b,
):
    new = os.fork()
    signal.alarm(600)  # (Its own: a clock is not handed on.)
    found = solve(matrix, matrix @ np.arange(side))
    np.testing.assert_allclose(found, np.arange(side), atol=1e-9)
    if new == 0:
        os._exit(0)
    assert os.waitpid(new, 0)[1] == 0
""",
        str(side),
    )


def test_the_best_rule_after_a_run_in_processes():
    # Its equations, of some hundreds of ages, give what they did before.
    comes_back("""
prices = {"weekly": 3.0, "quarterly": 2.0, "annual": 1.0}
part = NonRepairable(
    surv.Weibull.from_params([1000.0, 2.5]),
    planned_cost=4.0,
    unplanned_cost=20.0,
    opportunity_costs=prices,
)
plant = Opportunities([
    Opportunity("weekly", period=7.0),
    Opportunity("quarterly", period=91.0),
    Opportunity("annual", period=364.0),
])
before = part.optimal_opportunity_policy(plant)
forked()
after = part.optimal_opportunity_policy(plant)
assert abs(after.cost_rate / before.cost_rate - 1.0) < 1e-12
""")


def test_a_life_s_terms_after_a_run_in_processes():
    # A life that ends in a narrow range of ages, followed on some two
    # hundred points of them: the terms are those of before, and their mean
    # is the life's.
    comes_back("""
model = surv.Weibull.from_params([1000.0, 30.0])

def terms():
    return exponentials(time_of(model), 1e-5, 1e-2, 8, 3)

before = terms()
forked()
after = terms()
np.testing.assert_allclose(after.rates, before.rates, rtol=1e-9)
mean = (after.shares / after.rates).sum().real
assert abs(mean / model.mean() - 1.0) < 1e-4
""")
