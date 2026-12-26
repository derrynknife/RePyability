"""Collection settings for the repository's tests."""

import importlib.util
import os

import pytest

# pytest-xdist's workers are as many as the cores: with a thread a core in
# each of them, OpenBLAS's would wait for each other (an eighth of the time
# of eight slow tests on four cores). It reads this as numpy loads, which is
# later. A test that needs the threads starts a program without it
# (``test_after_a_fork``).
if "PYTEST_XDIST_WORKER" in os.environ:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# The compiled simulation loop, decision diagram and random streams' Philox
# import numba, an optional dependency: without it the modules cannot be
# imported, so their docstrings are not collected.
collect_ignore = (
    []
    if importlib.util.find_spec("numba")
    else [
        "repyability/rbd/_kernel.py",
        "repyability/rbd/_bdd_kernel.py",
        "repyability/rbd/_philox_kernel.py",
    ]
)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """Share the tests out by ``--dist worksteal`` in place of
    pytest-xdist's ``load``: a worker that has run out of them takes some of
    another's. By ``load``, the last quarter of an hour of the release
    check's jobs was one worker going through its queue alone."""
    if config.getvalue("dist") == "load":
        from xdist.scheduler import WorkStealingScheduling

        return WorkStealingScheduling(config, log)
    return None
