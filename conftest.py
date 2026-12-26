"""Collection settings for the repository's tests."""

import importlib.util
import os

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
