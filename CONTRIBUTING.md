# Contributing to RePyability

Thanks for your interest in improving RePyability! This guide covers setting
up, the checks a change needs, and the rules the code keeps to: several
parts of the package must agree with each other, and the tests that hold
them together say which.

## Development setup

Use a virtual environment, then install the package with its dev tooling
(pinned in `pyproject.toml`) and, to run the compiled simulation engine, the
`fast` extra (numba):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .[dev]              # add ,fast for numba, ,docs for mkdocs
pre-commit install                 # run the formatters and linters on commit
```

RePyability needs Python 3.11 or later and surpyval 0.37 or later.

## Branches and the one automated test run

Work branches off **`dev`** and goes back into `dev` by pull request.
Releases go from `dev` into `main`.

There is **one automated test run**: the full suite on the pull request from
`dev` into `main` (`.github/workflows/actions.yml`). Nothing runs on pushes
or on pull requests into `dev`, so check your change locally before it goes
in:

```bash
scripts/check.sh                                    # black, isort, flake8, mypy, as CI runs them
scripts/check.sh repyability/tests/test_units.py    # the same, then those tests on every core
```

Run the tests of what you changed: the files that exercise the code you
touched, and new tests for it. The whole suite has over 6,000 tests and takes
a long time even on every core (`python -m pytest -n auto`); it runs on the
release pull request.

## Tests

- Every behavioural change comes with a test. Assert against a
  **closed-form or textbook reference value** where there is one, not only
  self-consistency.
- Monte-Carlo tests are deterministic: pass a `seed=`.
- Keep the library's coverage above the `fail_under` gate in
  `pyproject.toml`.
- A test that asks for the compiled engine (`engine="numba"`) skips without
  numba (`pytest.importorskip("numba")`). With numba installed, also check
  such tests with it hidden, as CI's plain jobs have none.
- A test that uses mpmath (in the `dev` extra) skips without it, as in CI's
  job on the oldest dependencies, by `pytest.importorskip("mpmath")` inside
  the test; the accuracy check needs it, and refuses to run without it
  (`repyability/tests/accuracy/digits.py`).
- The documentation's code is run too: every ```` ```python ```` block in
  `docs/` and the README runs in order, and a value quoted after `# ->` is
  checked against what the line returns (`test_docs_examples.py`).
- A new public class goes into `MODEL_ATLAS.md`'s "What exists", placed on
  its axes (`test_model_atlas.py`); refresh its counts with
  `python -m repyability.tests.atlas`.

## The accuracy standard

[docs/accuracy.md](docs/accuracy.md) says how close every result is, for
which problems, and how that is checked. It is the only measure of whether a
number is wrong. `repyability/tests/accuracy/` holds its numbers
(`standard.py`) and its problems. `python -m repyability.tests.accuracy` runs
them, for as many seeds as you ask for, and `test_accuracy.py` runs them with
one seed of each drawn one.

- **A new result comes with its problems**: one with fixed numbers, whose
  right answer is a closed form or a published example, and one drawn from
  the range, whose right answer is worked out another way. No right answer
  comes from RePyability's own code. `test_accuracy.py` names a public
  result that has none.
- **A result that misses the standard** is fixed, or it warns, or it
  refuses. Its problem is added first, and stays. Do not change the
  standard, a problem's range or its seeds to let a result pass.
- **A review looks for misses of the standard, and for nothing closer.** It
  runs the check over seeds of its own, and adds problems for what the check
  does not reach yet. A finding names the problem and the seed, or gives the
  numbers for a new problem. Anything else about accuracy (a closer
  tolerance, a wider range) is a proposal to change the standard: put it to
  the maintainer by itself, never among the faults.
- **The standard changes** only between releases, on the maintainer's
  decision, with a new version number and a line in the `CHANGELOG`.

## The proofs

[docs/proofs/lean](docs/proofs/lean/README.md) proves, in
[Lean](https://lean-lang.org), that the way a diagram's reliability is worked
out (the reduction, the decision diagrams and their replay: `modular.py`,
`bdd.py`, `shannon.py`, `min_path_sets.py`) gives what adding up every
combination of working and failed parts gives. So do the lists and counts of
path sets and cut sets, and common causes (`ccf.py`, `_ccf_modules.py`). A
proof covers the method and not the Python, so
`python scripts/check_against_lean.py` runs the Python beside a calculator
that is proven right, on 9,600 random diagrams.

- Run it after a change to one of those files, and before each release. It
  needs Lean, which the tests do not, and takes about ten minutes on four
  cores.
- A change of the method (a new rule, another way to make the steps) goes
  into the Lean first; the README's table says which definition stands for
  which function. A change of the order in which rules are used, vertices
  taken or elements pivoted on needs no new proof: the theorems hold for any.

## What must agree

Several computations exist twice, by design, and a test compares them. A
change to one goes into the other:

- **The two simulation engines**: the Python event loop
  (`RepairableRBD._replicate`) and the compiled one (`rbd/_kernel.py`) agree
  to the last bit (`test_simulation_engines.py`, run with numba).
- **The Markov chains that copy the simulation's rules**: repair crews
  (`_crew_chain.py`), standby groups (`_standby_chain.py`), common-cause
  groups (`_ccf_chain.py`) and tested units (`_hidden_tests.py`), each
  checked against the simulation by its own test.
- **`analysis_routes()`**, which says without running anything whether each
  public method is exact, numerical, simulated or refused, agrees with the
  methods on every diagram of `tests/catalogue.py`
  (`test_analysis_routes.py`). A new method, refusal, node class, spec key
  or option needs its route, and a catalogue diagram that uses it
  (`test_the_catalogue_has_every_kind` names what no diagram uses). The
  README's "When is a simulation needed?" table follows the routes too.
- **Seeded results** are defined by the random streams (`rbd/_streams.py`).
  Changing a stream's name or definition changes them: re-record
  `tests/seeded_event_loop.json`, update the docs' quoted numbers, and say
  so in the CHANGELOG.

The maintainer's notes in `CLAUDE.md` list these and the other conventions
(input checks, warnings, result objects, levers) in full.

## surpyval

RePyability consumes fitted surpyval models; fitting stays in surpyval. When
a surpyval model misbehaves, raise an issue in
[derrynknife/SurPyval](https://github.com/derrynknife/SurPyval), keep any
workaround here small, and list it with its issue in `CLAUDE.md`, so it can
go once the minimum surpyval version has the fix.

## Pull requests

1. Branch off `dev`.
2. Keep changes focused, and update `CHANGELOG.md` under `[Unreleased]`.
3. Run `scripts/check.sh` with the tests of what you changed.
4. Open a pull request into `dev` describing the change and its motivation,
   with a "Closes #N" line for each issue it finishes: they are closed when
   it merges (`.github/workflows/close-issues.yml`), with a comment naming
   the pull request.

## Deprecations

A deprecation warns (a `FutureWarning`, through
`repyability/utils/deprecation.py`) for one minor release, and the next
removes it. A test in `test_api_consistency.py`, of the kind
`test_what_0_14_deprecates_goes_in_0_15` (removed with the names it
watched in 0.15), fails once the version reaches the removal, as a
reminder; the removed names then stay gone through
`test_removed_in_X_Y.py`.

## Releases (maintainers)

Versions have two parts, major.minor (e.g. 0.11): from 1.0, a release
that breaks compatibility raises the major number, and any other
release, fixes included, the minor. A third part (0.19.1) marks a small
release between minors that only adds; it removes and deprecates
nothing. To release:

1. On a branch, bump `repyability/_version.py` and roll the `CHANGELOG.md`
   `[Unreleased]` section into a dated `## [X.Y] - YYYY-MM-DD` section. Its
   opening paragraphs become the summary at the top of the release notes.
   Update the version in `docs/guide/saving.md`. Check the accuracy standard
   and write its table with
   `python -m repyability.tests.accuracy --drawn 20 --jobs 4 --write`, which
   writes nothing if any result misses. Check diagrams against the proven
   calculator with `python scripts/check_against_lean.py`, with numba
   installed so that the compiled search is checked too. Merge to `dev`,
   then open the pull request from `dev` into `main`, which runs the full
   suite.
2. Once it has passed, merge it and run the `release` workflow on main
   with the version: Actions → release → Run workflow, or
   `gh workflow run release.yml --ref main -f version=X.Y`. Add
   `-f dry_run=true` to check and build without publishing. The workflow
   checks the version, the CHANGELOG section, that the tag is new, that CI
   passed and that PyPI does not have the version. Then it builds, publishes
   to PyPI via trusted publishing, and creates the tag `vX.Y` and a GitHub
   Release.
