"""Safety functions, against a chain of every state of their channels.

A function is drawn as its parts: a channel's undetected failures are one
part and its detected ones another. ``followed`` is the chain of them,
written from the guide's words, and each problem gives it the parts,
which of them the function needs, the causes they share, and what is done
to them at set times.
"""

import itertools
import math
from dataclasses import dataclass, replace
from typing import Dict, Optional

import numpy as np
import surpyval as surv
from scipy import stats

from repyability import (
    BetaFactor,
    CCFGroup,
    RepairableRBD,
    SafetyChannel,
    SafetyFunction,
    architectural_sil,
    sil_band,
)
from repyability.tests.accuracy import any_life
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.standard import Answer, drawn, problem, within
from repyability.tests.accuracy.unrepaired import a_life, area, pieces, when

MONTH = 730.0
YEAR = 12 * MONTH

#: The edges of the bands of SIL 4, 3, 2 and 1, by IEC 61508-1 Tables 2 and
#: 3: of the PFDavg, and of the PFH, each band with its lower edge.
BANDS = {
    "low_demand": (1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
    "high_demand": (1e-9, 1e-8, 1e-7, 1e-6, 1e-5),
}

# What a part is doing. One that is up is at a stage of its life (0, 1,
# ...), and one in repair has some stages of it left (-1, -2, ...).
WAITS = "failed, for a proof test to find"
MISSED = "failed, for a full test to find"
TESTED = "off line for its test, working"
FOUND = "off line for its test, failed"


@dataclass(frozen=True)
class Part:
    """A part of a channel, under the ``name`` of its kind: the ``rate``
    of its failures, the mean time of its ``repair`` (None for one that is
    over at a set time), whether they are ``hidden``, and the chance that
    a proof test ``finds`` one. Its life, and its repair, may be so many
    stages one after another."""

    name: str
    rate: float
    repair: Optional[float] = None
    hidden: bool = False
    finds: float = 1.0
    life_stages: int = 1
    repair_stages: int = 1


def shared_out(works, up) -> Dict[int, float]:
    """A moment down, shared among the parts that are down: how often each
    is the one that takes the function down, over every order in which
    they may have failed."""
    down = [i for i, stands in enumerate(up) if not stands]
    share = dict.fromkeys(down, 0.0)
    for order in itertools.permutations(down):
        now = [True] * len(up)
        for i in order:
            now[i] = False
            if not works(now):
                share[i] += 1.0 / math.factorial(len(down))
                break
    return share


def followed(
    parts, works, shared=(), tasks={}, alike=lambda state: state, split=False
) -> Chain:
    """The chain of a function's ``parts``, which acts where ``works(up)``
    says so. ``shared`` lists the causes that fail several parts at once,
    ``(parts, rate)``, beside each one's own, and ``tasks`` what is done
    at set times: ``{task: (parts, {doing: doing after})}``. ``alike``
    gives one name to the states that are alike but for which channel is
    which. ``split`` counts each kind of part's share of the time down."""

    def up(state):
        return tuple(not isinstance(one, str) and one >= 0 for one in state)

    def down(state):
        return not works(up(state))

    def changed(state, which, after):
        return alike(
            tuple(after if i in which else one for i, one in enumerate(state))
        )

    def moves(state):
        standing = up(state)
        own = [((i,), part.rate) for i, part in enumerate(parts)]
        for which, rate in [*own, *shared]:
            struck = [i for i in which if standing[i]]
            if not struck:
                continue
            part, stage = parts[struck[0]], state[struck[0]]
            if stage < part.life_stages - 1:
                yield rate, changed(state, struck, stage + 1), {}
                continue
            # One chance decides for every part that a cause fails whether
            # the proof tests find it.
            ways = [(1.0, -part.repair_stages)]
            if part.hidden:
                ways = [(part.finds, WAITS), (1.0 - part.finds, MISSED)]
            for share, doing in ways:
                after = changed(state, struck, doing)
                counts = {}
                if down(after) and not down(state):
                    counts = {"failures": 1.0, ("failed by", part.name): 1.0}
                yield rate * share, after, counts
        for i, part in enumerate(parts):
            if part.repair and not isinstance(state[i], str) and state[i] < 0:
                rate = part.repair_stages / part.repair
                yield rate, changed(state, (i,), state[i] + 1), {}

    def done(which, change):
        def task(state):
            after = tuple(
                change.get(one, one) if i in which else one
                for i, one in enumerate(state)
            )
            yield 1.0, alike(after), {}

        return task

    shares: Dict[tuple, Dict[int, float]] = {}

    def gains(state):
        if not down(state):
            return {}
        standing, counts = up(state), {"down": 1.0}
        if split:
            if standing not in shares:
                shares[standing] = shared_out(works, standing)
            for i, share in shares[standing].items():
                name = ("share", parts[i].name)
                counts[name] = counts.get(name, 0.0) + share
        return counts

    return Chain(
        {(0,) * len(parts): 1.0},
        moves,
        gains,
        {name: done(*task) for name, task in tasks.items()},
    )


def in_channels(size: int):
    """The states of channels of ``size`` parts each, whichever channel is
    which."""

    def alike(state):
        channels = [state[i : i + size] for i in range(0, len(state), size)]
        return tuple(itertools.chain(*sorted(channels, key=repr)))

    return alike


def proof_tested(which, repaired=-1, full=1) -> dict:
    """The ``tasks`` of proof tests of the parts ``which``, and their
    schedule in steps of an interval: every one finds the failures that
    wait for it, and starts their repair, and every ``full``-th finds them
    all. ``repaired`` is what a part found failed does next."""
    return {
        "tasks": {
            "proof": (which, {WAITS: repaired}),
            "full": (which, {WAITS: repaired, MISSED: repaired}),
        },
        "schedule": [(i, "proof") for i in range(1, full)] + [(full, "full")],
    }


def drawn_rates(rng, count, most=10.0) -> np.ndarray:
    """Failure rates per hour: up to ``most`` failures a year, the time
    between proof tests, and down to one in ten thousand years."""
    return np.exp(rng.uniform(np.log(1e-4), np.log(most), count)) / YEAR


def drawn_repairs(rng, count) -> np.ndarray:
    """Mean repair times: from an hour to half a year."""
    return np.exp(rng.uniform(0.0, np.log(6 * MONTH), count))


class Known:
    """A distribution of one value."""

    def __init__(self, value):
        self.value = value

    def ppf(self, share):
        return np.full(np.shape(share), self.value)


def level(value, mode) -> int:
    """The SIL that a PFDavg or a PFH reaches: 4 at best."""
    return sum(value < edge for edge in BANDS[mode][1:])


@problem(
    "published: IEC 61508-1, Tables 2 and 3 (as printed on the poster "
    '"Functional Safety" of Pepperl+Fuchs, part no. 228121, 08/18)'
)
def the_standard_s_bands():
    """The SIL at each band's lower edge, in it and just below its upper
    edge, per hour and per year, and none from SIL 1's upper edge on."""
    for mode, edges in BANDS.items():
        for sil, low, high in zip((4, 3, 2, 1), edges, edges[1:]):
            middle = math.sqrt(low * high)
            for value in (low, middle, math.nextafter(high, 0.0)):
                band = sil_band(value, mode)
                yield Answer("sil_band", band.sil, sil)
                yield Answer("sil_band", [band.lower, band.upper], [low, high])
        yield Answer("sil_band", sil_band(edges[-1], mode).sil, 0)
    yearly = sil_band(3e-8 * YEAR, "continuous", hours_per_unit=YEAR)
    yield Answer("sil_band", [yearly.sil, yearly.value], [3, 3e-8])
    reduced = sil_band(4e-3, "low_demand").risk_reduction_factor
    yield Answer("sil_band risk reduction", reduced, 250.0)


@problem("closed form: 1 - exp(-x) averaged over a test interval, to a power")
def tested_in_no_time():
    """One to three channels of undetected failures alone, tested together
    and repaired in no time, from one failure in 100 million tests to ten
    a test."""
    for x in np.logspace(-8, 1, 10):
        unit = SafetyChannel(x / YEAR, repair=0.0, proof_test_interval=YEAR)
        with mpmath.workdps(60):
            x = mpmath.mpf(x / YEAR) * mpmath.mpf(YEAR)
            failed = -mpmath.expm1(-x)
            # The mean over the interval of all n being down, by its powers
            # of exp(-x t).
            down = [
                mpmath.fsum(
                    (-1) ** j
                    * mpmath.binomial(n, j)
                    * (-mpmath.expm1(-j * x) / (j * x) if j else 1)
                    for j in range(n + 1)
                )
                for n in range(4)
            ]
            two = 3 * failed**2 - 2 * failed**3
            right = {
                (1, 1): (down[1], failed),
                (1, 2): (down[2], failed**2),
                (1, 3): (down[3], failed**3),
                (2, 3): (3 * down[2] - 2 * down[3], two),
            }
            right = {v: [float(r) for r in rs] for v, rs in right.items()}
        for (k, n), (pfd, failures) in right.items():
            function = SafetyFunction(dict.fromkeys(range(n), unit), k)
            yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, pfd)
            yield Answer("SafetyFunction.pfh", function.pfh, failures / YEAR)


@drawn("a chain of every state of the channels (chain.py)")
def votes(rng):
    """A vote of one to three channels alike, with undetected, detected
    and safe failures, causes the channels share, repairs that take time,
    and proof tests that may miss failures."""
    n = int(rng.integers(1, 4))
    k = int(rng.integers(1, n + 1))
    undetected, detected, safe = rates = drawn_rates(rng, 3)
    revealed, found = drawn_repairs(rng, 2)
    beta, beta_detected, beta_safe = betas = rng.uniform(0, 0.3, 3) * (
        rng.random(3) < 0.7
    )
    finds = float(rng.uniform(0.3, 1.0)) if rng.random() < 0.5 else 1.0
    full = int(rng.integers(2, 6)) if finds < 1.0 else 1
    trips = bool(rng.random() < 0.3)

    def vote(rates):
        unit = SafetyChannel(
            *rates,
            repair=revealed,
            undetected_repair=found,
            proof_test_interval=YEAR,
            proof_test_coverage=finds,
            full_test=full * YEAR if finds < 1.0 else None,
        )
        units = dict.fromkeys(range(n), unit)
        return SafetyFunction(units, k, *betas, detected_trips=trips)

    function = vote(rates)
    yield Answer(
        "SafetyFunction.safe_failure_fraction",
        lambda: list(function.safe_failure_fraction().values()),
        (safe + detected) / sum(rates),
    )
    if trips:
        safe, detected = safe + detected, 0.0
    if n == 1:
        beta = beta_detected = beta_safe = 0.0
    channel = [
        Part("DU", (1.0 - beta) * undetected, found, True, finds),
        Part("DD", (1.0 - beta_detected) * detected, revealed),
    ]
    pairs = [range(0, 2 * n, 2), range(1, 2 * n, 2)]
    tests = proof_tested(pairs[0], full=full)

    def works(up):
        return sum(up[2 * i] and up[2 * i + 1] for i in range(n)) >= k

    def worked_out(*causes, split=False):
        # With the causes both kinds share, or some of them.
        rates = (beta * undetected, beta_detected * detected)
        return followed(
            channel * n,
            works,
            [(pairs[i], rates[i]) for i in causes],
            tests["tasks"],
            in_channels(2),
            split,
        ).long_run(YEAR, full, tests["schedule"])

    whole = worked_out(0, 1)
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, whole["down"])
    yield Answer("SafetyFunction.pfh", function.pfh, whole["failures"])
    yield Answer(
        "SafetyFunction.pfh undetected_only",
        lambda: function.pfh(undetected_only=True),
        whole[("failed by", "DU")],
    )
    shares = function.pfd_breakdown()
    alone = worked_out(split=True)
    for kind in ("DU", "DD"):
        yield Answer(
            f"SafetyFunction.pfd_breakdown {kind}",
            sum(shares.components.get((i, kind), 0.0) for i in range(n)),
            alone.get(("share", kind), 0.0),
        )
    # What each shared cause adds, over both orders of adding them.
    one, other = worked_out(0)["down"], worked_out(1)["down"]
    for kind, first, second in (("DU", one, other), ("DD", other, one)):
        added = (first - alone["down"] + whole["down"] - second) / 2
        yield Answer(
            f"SafetyFunction.pfd_breakdown shared {kind}",
            shares.groups.get(tuple((i, kind) for i in range(n)), 0.0),
            added,
            size=whole["down"],
        )
    tripped = followed(
        [Part("S", (1.0 - beta_safe) * safe, revealed)] * n,
        lambda up: n - sum(up) < k,
        [(range(n), beta_safe * safe)],
        alike=in_channels(1),
    ).long_run()
    yield Answer(
        "SafetyFunction.spurious_trip_rate",
        function.spurious_trip_rate,
        tripped["failures"],
    )
    for mode, right in (("low_demand", "down"), ("high_demand", "failures")):
        yield Answer(
            f"SafetyFunction.sil {mode}",
            function.sil(mode).sil,
            level(whole[right], mode),
        )
    # The same vote with other rates, one of its results drawn at these.
    fields = ("dangerous_undetected", "dangerous_detected", "safe")
    known = {tuple(range(n)): dict(zip(fields, map(Known, rates)))}
    results = {
        "pfd_avg": whole["down"],
        "pfh": whole["failures"],
        "pfh_undetected": whole[("failed by", "DU")],
        "spurious_trip_rate": tripped["failures"],
    }
    measure = str(rng.choice(list(results)))
    drawn_at = vote(2.0 * rates).measure_uncertainty(
        measure, known, n_draws=2, seed=0
    )
    yield Answer(
        f"SafetyFunction.measure_uncertainty {measure}",
        drawn_at.samples,
        results[measure],
    )


@drawn("closed form: the average over a gamma distribution of the rate")
def rates_from_records(rng):
    """One to three channels alike, voted 1ooN, tested and repaired in no
    time, whose failures are known from a few over many hours: the PFDavg
    over the rates that such records leave likely, a gamma distribution."""
    n = int(rng.integers(1, 4))
    count = int(rng.integers(3, 21))
    hours = count / float(drawn_rates(rng, 1)[0])
    unit = SafetyChannel(count / hours, repair=0.0, proof_test_interval=YEAR)
    function = SafetyFunction(dict.fromkeys(range(n), unit), 1)
    likely = stats.gamma(count, scale=1.0 / hours)
    draws = 500
    found = function.measure_uncertainty(
        "pfd_avg",
        {tuple(range(n)): {"dangerous_undetected": likely}},
        n_draws=draws,
        seed=int(rng.integers(1 << 30)),
    )
    with mpmath.workdps(60):
        # Each power of exp(-rate t), over the rates and then the interval.
        mean = mpmath.fsum(
            (-1) ** j
            * mpmath.binomial(n, j)
            * (1 - (1 + j * YEAR / mpmath.mpf(hours)) ** (1 - count))
            * mpmath.mpf(hours)
            / (j * YEAR * (count - 1))
            for j in range(1, n + 1)
        )
        mean = float(1 + mean)
    yield Answer(
        "SafetyFunction.measure_uncertainty mean",
        found.mean,
        mean,
        standard_error=found.std / math.sqrt(draws),
    )
    # The share of the rates below the ends of the interval.
    points, weights = np.polynomial.legendre.leggauss(40)
    points = YEAR * (points + 1.0) / 2.0

    def pfd(rate):
        return weights @ (-np.expm1(-rate * points)) ** n / 2.0

    ends = [when(pfd, end, 1e-15, 1.0) for end in found.interval(0.9)]
    yield Answer(
        "SafetyFunction.measure_uncertainty interval",
        likely.cdf(ends),
        [0.05, 0.95],
        standard_error=math.sqrt(0.05 * 0.95 / draws),
    )


@drawn("a chain of every state of the channels (chain.py)")
def repairs_that_outlast_the_tests(rng):
    """A vote of one to three channels alike with causes they share, tested
    every month to every year and repaired in a week to a year, so that a
    repair may outlast several tests: in the long run, and from new over
    one to five years."""
    n = int(rng.integers(1, 4))
    k = int(rng.integers(1, n + 1))
    undetected, detected = drawn_rates(rng, 2, most=1.0)
    revealed, found = np.exp(rng.uniform(np.log(168.0), np.log(YEAR), 2))
    beta, beta_detected = rng.uniform(0, 0.3, 2)
    every = int(rng.choice([1, 3, 6, 12]))
    unit = SafetyChannel(
        undetected,
        detected,
        repair=revealed,
        undetected_repair=found,
        proof_test_interval=every * MONTH,
    )
    function = SafetyFunction(
        dict.fromkeys(range(n), unit),
        k,
        beta=beta,
        beta_detected=beta_detected,
    )
    if n == 1:
        beta = beta_detected = 0.0
    hidden, seen = range(0, 2 * n, 2), range(1, 2 * n, 2)
    tests = proof_tested(hidden)
    chain = followed(
        [
            Part("DU", (1.0 - beta) * undetected, found, True),
            Part("DD", (1.0 - beta_detected) * detected, revealed),
        ]
        * n,
        lambda up: sum(map(all, zip(up[::2], up[1::2]))) >= k,
        [(hidden, beta * undetected), (seen, beta_detected * detected)],
        tests["tasks"],
        in_channels(2),
    )
    right = chain.long_run(every * MONTH, 1, tests["schedule"])
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, right["down"])
    yield Answer("SafetyFunction.pfh", function.pfh, right["failures"])
    count = int(rng.integers(1, 6)) * 12 // every
    hours = count * every * MONTH
    right = chain.follow(
        [count], every * MONTH, [(i, "proof") for i in range(1, count)]
    )
    dangerous = function.dangerous
    yield Answer(
        "RepairableRBD.mission_unavailability",
        lambda: dangerous.mission_unavailability(hours),
        right.count("down")[0] / hours,
    )
    yield Answer(
        "RepairableRBD.expected_events system_failures",
        lambda: dangerous.expected_events(hours).system_failures,
        right.count("failures")[0],
    )


@drawn("a chain of every state of the channels (chain.py)")
def tested_apart(rng):
    """Two channels that differ, voted 1oo2 or 2oo2, each with its own
    rates and repairs, and tested at its own times."""
    k = int(rng.integers(1, 3))
    parts, channels, tasks, schedule = [], {}, {}, []
    months = 12
    for i in range(2):
        undetected, detected = drawn_rates(rng, 2)
        revealed, found = drawn_repairs(rng, 2)
        every = int(rng.choice([3, 4, 6, 12]))
        offset = int(rng.integers(0, every))
        channels[i] = SafetyChannel(
            undetected,
            detected,
            repair=revealed,
            undetected_repair=found,
            proof_test_interval=every * MONTH,
            proof_test_offset=offset * MONTH,
        )
        tasks[i] = ([2 * i], {WAITS: -1})
        schedule += [
            (t, i) for t in range(1, months + 1) if t % every == offset
        ]
        parts += [
            Part("DU", undetected, found, True),
            Part("DD", detected, revealed),
        ]
    function = SafetyFunction(channels, k)
    right = followed(
        parts, lambda up: all(up[:2]) + all(up[2:]) >= k, tasks=tasks
    ).long_run(MONTH, months, schedule)
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, right["down"])
    yield Answer("SafetyFunction.pfh", function.pfh, right["failures"])


@drawn("a chain of every state of the channels (chain.py)")
def votes_in_series(rng):
    """Three sensors voted 2oo3, a logic solver whose failures are all
    detected and two valves voted 1oo2, in series, the valves tested less
    often than the sensors."""
    sensor, logic, valve = drawn_rates(rng, 3, most=1.0)
    beta, beta_valve = rng.uniform(0, 0.3, 2)
    repairs = drawn_repairs(rng, 3)
    every = int(rng.integers(1, 4))
    function = SafetyFunction.series(
        SafetyFunction(
            dict.fromkeys(
                ["s1", "s2", "s3"],
                SafetyChannel(
                    sensor, repair=repairs[0], proof_test_interval=YEAR
                ),
            ),
            2,
            beta=beta,
        ),
        SafetyFunction(
            {
                "l": SafetyChannel(
                    0.0, logic, repair=repairs[1], proof_test_interval=YEAR
                )
            },
            1,
        ),
        SafetyFunction(
            dict.fromkeys(
                ["v1", "v2"],
                SafetyChannel(
                    valve, repair=repairs[2], proof_test_interval=every * YEAR
                ),
            ),
            1,
            beta=beta_valve,
        ),
    )
    sensors, valves = range(3), range(3, 5)
    right = followed(
        [Part("DU", (1.0 - beta) * sensor, repairs[0], True)] * 3
        + [Part("DU", (1.0 - beta_valve) * valve, repairs[2], True)] * 2
        + [Part("DD", logic, repairs[1])],
        lambda up: sum(up[:3]) >= 2 and any(up[3:5]) and up[5],
        [(sensors, beta * sensor), (valves, beta_valve * valve)],
        {
            "sensors": (sensors, {WAITS: -1}),
            "valves": (valves, {WAITS: -1}),
        },
        lambda state: (
            *sorted(state[:3], key=str),
            *sorted(state[3:5], key=str),
            state[5],
        ),
    ).long_run(
        YEAR,
        every,
        [(t, "sensors") for t in range(1, every + 1)] + [(every, "valves")],
    )
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, right["down"])
    yield Answer("SafetyFunction.pfh", function.pfh, right["failures"])


@drawn("a chain of every state of the channels (chain.py)")
def votes_of_votes(rng):
    """Two pairs of channels alike, a vote of each pair and a vote of the
    two, with a cause that all four share."""
    inner, outer = (int(k) for k in rng.integers(1, 3, 2))
    undetected, safe = drawn_rates(rng, 2)
    revealed, found = drawn_repairs(rng, 2)
    beta, beta_safe = rng.uniform(0, 0.3, 2)
    unit = SafetyChannel(
        undetected,
        safe=safe,
        repair=revealed,
        undetected_repair=found,
        proof_test_interval=YEAR,
    )
    function = SafetyFunction.vote(
        outer,
        SafetyFunction({"a1": unit, "a2": unit}, inner),
        SafetyFunction({"b1": unit, "b2": unit}, inner),
        beta=beta,
        beta_safe=beta_safe,
    )

    def alike(state):
        pairs = (sorted(state[:2], key=str), sorted(state[2:], key=str))
        return tuple(itertools.chain(*sorted(pairs, key=repr)))

    def votes_for(up):
        return (sum(up[:2]) >= inner) + (sum(up[2:]) >= inner) >= outer

    tests = proof_tested(range(4))
    right = followed(
        [Part("DU", (1.0 - beta) * undetected, found, True)] * 4,
        votes_for,
        [(range(4), beta * undetected)],
        tests["tasks"],
        alike,
    ).long_run(YEAR, 1, tests["schedule"])
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, right["down"])
    yield Answer("SafetyFunction.pfh", function.pfh, right["failures"])
    tripped = followed(
        [Part("S", (1.0 - beta_safe) * safe, revealed)] * 4,
        lambda up: not votes_for([not stands for stands in up]),
        [(range(4), beta_safe * safe)],
        alike=alike,
    ).long_run()
    yield Answer(
        "SafetyFunction.spurious_trip_rate",
        function.spurious_trip_rate,
        tripped["failures"],
    )


@drawn("a chain of every state of the channels (chain.py)")
def degrading_votes(rng):
    """A 1oo2D: undetected failures wait for the test, detected ones acted
    on take their channel out, and the few not acted on stop the vote."""
    undetected, detected, safe = drawn_rates(rng, 3, most=1.0)
    revealed, found = drawn_repairs(rng, 2)
    beta, beta_detected, beta_safe = rng.uniform(0, 0.3, 3)
    acted_on = 1.0 if rng.random() < 0.3 else float(rng.uniform(0.3, 1.0))
    seen = float(rng.random()) * safe
    unit = SafetyChannel(
        undetected,
        detected,
        safe,
        repair=revealed,
        undetected_repair=found,
        proof_test_interval=YEAR,
        safe_diagnostic_coverage=seen / safe,
    )
    function = SafetyFunction(
        {"a": unit, "b": unit},
        1,
        beta=beta,
        beta_detected=beta_detected,
        beta_safe=beta_safe,
        switching_efficiency=acted_on,
    )
    stuck = (1.0 - acted_on) * detected

    def acts(up):
        (du, dd, sd, held), (du2, dd2, sd2, held2) = up[:4], up[4:]
        out, out2 = not (dd and sd), not (dd2 and sd2)
        return (
            (held and held2)
            and (du or du2)
            and not (out and not du2)
            and not (out2 and not du)
        )

    # A detected failure that both channels share trips the vote, so it is
    # among the trips alone.
    tests = proof_tested((0, 4))
    right = followed(
        [
            Part("DU", (1.0 - beta) * undetected, found, True),
            Part("DD", (1.0 - beta_detected) * acted_on * detected, revealed),
            Part("SD", (1.0 - beta_safe) * seen, revealed),
            Part("not acted on", (1.0 - beta_detected) * stuck, revealed),
        ]
        * 2,
        acts,
        [((0, 4), beta * undetected), ((3, 7), beta_detected * stuck)],
        tests["tasks"],
        in_channels(4),
    ).long_run(YEAR, 1, tests["schedule"])
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, right["down"])
    yield Answer("SafetyFunction.pfh", function.pfh, right["failures"])
    yield Answer(
        "SafetyFunction.pfh undetected_only",
        lambda: function.pfh(undetected_only=True),
        right[("failed by", "DU")]
        + right.get(("failed by", "not acted on"), 0.0),
    )
    tripped = followed(
        [
            Part("SU", (1.0 - beta_safe) * (safe - seen), revealed),
            Part("DD", (1.0 - beta_detected) * acted_on * detected, revealed),
            Part("SD", (1.0 - beta_safe) * seen, revealed),
        ]
        * 2,
        lambda up: up[0] and up[3] and (all(up[1:3]) or all(up[4:6])),
        [
            ((0, 3), beta_safe * (safe - seen)),
            ((1, 4), beta_detected * acted_on * detected),
            ((2, 5), beta_safe * seen),
        ],
        alike=in_channels(3),
    ).long_run()
    yield Answer(
        "SafetyFunction.spurious_trip_rate",
        function.spurious_trip_rate,
        tripped["failures"],
    )


@drawn("a chain of every stage of the lives and repairs (chain.py)")
def lives_that_wear(rng):
    """One channel, or two voted 1oo2, whose undetected failures come at
    the last of several stages of wear, and whose repairs have stages too:
    a gamma life and a gamma repair."""
    n = int(rng.integers(1, 3))
    stages, repair_stages = (int(m) for m in rng.integers(2, 5, 2))
    mean = YEAR * float(np.exp(rng.uniform(np.log(0.3), np.log(100.0))))
    (repair,) = drawn_repairs(rng, 1)
    finds, full = float(rng.uniform(0.3, 1.0)), int(rng.integers(2, 6))
    unit = SafetyChannel(
        surv.Gamma.from_params([stages, stages / mean]),
        repair=1.0,
        undetected_repair=surv.Gamma.from_params(
            [repair_stages, repair_stages / repair]
        ),
        proof_test_interval=YEAR,
        proof_test_coverage=finds,
        full_test=full * YEAR,
    )
    function = SafetyFunction(dict.fromkeys(range(n), unit), 1)
    part = Part("DU", stages / mean, repair, True, finds, stages)
    tests = proof_tested(range(n), -repair_stages, full)
    right = followed(
        [replace(part, repair_stages=repair_stages)] * n,
        any,
        tasks=tests["tasks"],
        alike=in_channels(1),
    ).long_run(YEAR, full, tests["schedule"])
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, right["down"])
    yield Answer("SafetyFunction.pfh", function.pfh, right["failures"])


@drawn("a chain of every state of the valves (chain.py)")
def tests_that_take_time(rng):
    """Two valves in parallel, off line while they are tested and then
    repaired, both for a set time, with a cause they share, tested
    together or half a year apart."""
    (rate,) = drawn_rates(rng, 1)
    beta = float(rng.uniform(0, 0.3))
    test, repair = int(rng.integers(1, 49)), int(rng.integers(1, 1001))
    apart = int(rng.choice([0, 4380]))
    exact = surv.ExactEventTime.from_params

    def valve(offset):
        return {
            "reliability": surv.Exponential.from_params([rate]),
            "repairability": exact([float(repair)]),
            "inspection": {
                "interval": YEAR,
                "duration": exact([float(test)]),
                "offset": float(offset),
            },
        }

    rbd = RepairableRBD(
        [("s", "v1"), ("s", "v2"), ("v1", "t"), ("v2", "t")],
        {"v1": valve(0), "v2": valve(apart)},
        ccf_groups=[CCFGroup(["v1", "v2"], BetaFactor(beta, basis="rate"))],
    )
    tasks, schedule = {}, []
    for i, offset in enumerate((0, apart)):
        for name, after, change in (
            ("starts", 0, {0: TESTED, WAITS: FOUND}),
            ("is over", test, {TESTED: 0, FOUND: -1}),
            ("is repaired", test + repair, {-1: 0}),
        ):
            tasks[i, name] = ([i], change)
            at = (offset + after - 1) % int(YEAR) + 1
            schedule.append((at, (i, name)))
    right = followed(
        [Part("DU", (1.0 - beta) * rate, None, True)] * 2,
        any,
        [(range(2), beta * rate)],
        tasks,
    ).long_run(1.0, int(YEAR), schedule)
    yield Answer(
        "RepairableRBD.mean_unavailability",
        rbd.mean_unavailability,
        right["down"],
    )
    yield Answer(
        "RepairableRBD.system_failure_frequency",
        rbd.system_failure_frequency,
        right["failures"],
    )


#: The vote, the dangerous failures an hour, the diagnostic and the proof
#: test coverage, the shared fractions of the detected and the undetected
#: failures, the repairs an hour, the time between proof tests, and the
#: average printed for a multi-phase Markov model (None where it has none).
OVER_EIGHT_YEARS = [
    ((1, 1), 2.70e-6, 0.50, 0.90, 0.02, 0.05, 0.0417, 4383.0, 7.41e-3),
    ((1, 1), 1.35e-5, 0.25, 0.70, 0.05, 0.10, 0.0833, 8766.0, 1.24e-1),
    ((1, 2), 2.70e-6, 0.50, 0.90, 0.02, 0.05, 0.0417, 4383.0, 4.29e-4),
    ((1, 2), 1.35e-5, 0.25, 0.70, 0.05, 0.10, 0.0833, 8766.0, 2.83e-2),
    ((2, 3), 2.70e-6, 0.50, 0.90, 0.02, 0.05, 0.0417, 4383.0, None),
    ((2, 3), 1.35e-5, 0.25, 0.70, 0.05, 0.10, 0.0833, 8766.0, None),
]


@problem(
    'published: F. Brissaud and L. F. Oliveira, "Average probability of a '
    "dangerous failure on demand: different modelling methods, similar "
    'results", PSAM 11 and ESREL 2012, pp. 6073-6082, Tables 1 and 2; and a '
    "chain of every state of the channels (chain.py)"
)
def averaged_over_eight_years():
    """Votes of one, two and three channels from new, over the 70,128 hours
    to the full test, with proof tests that miss failures. The average
    printed for the third is 0.2% above the chain's, 4.283e-4, and is left
    out."""
    span = 70128.0
    for case in OVER_EIGHT_YEARS:
        (k, n), rate, seen, finds, detected, shared, back, every, said = case
        own = ((1.0 - seen) * rate, seen * rate)
        beta, beta_detected = (shared, detected) if n > 1 else (0.0, 0.0)
        function = SafetyFunction(
            dict.fromkeys(
                range(n),
                SafetyChannel(
                    *own,
                    repair=1.0 / back,
                    proof_test_interval=every,
                    proof_test_coverage=finds,
                    full_test=span,
                ),
            ),
            k,
            beta=beta,
            beta_detected=beta_detected,
        )
        given = function.dangerous.mission_unavailability(span)
        tests = round(span / every)
        waiting = range(0, 2 * n, 2)
        right = followed(
            [
                Part("DU", (1.0 - beta) * own[0], 1.0 / back, True, finds),
                Part("DD", (1.0 - beta_detected) * own[1], 1.0 / back),
            ]
            * n,
            lambda up: sum(map(all, zip(up[::2], up[1::2]))) >= k,
            [
                (waiting, beta * own[0]),
                (range(1, 2 * n, 2), beta_detected * own[1]),
            ],
            proof_tested(waiting)["tasks"],
            in_channels(2),
        ).follow([tests], every, [(i, "proof") for i in range(1, tests)])
        name = "RepairableRBD.mission_unavailability"
        yield Answer(name, given, right.count("down")[0] / span)
        if said not in (None, 4.29e-4):
            yield Answer(f"{name} printed", float(f"{given:.2e}"), said)


@problem(
    'published: H. Omeiri, F. Innal and Y. Liu, "Consistency checking of the '
    "IEC 61508 PFH formulas and new formulas proposal based on the Markovian "
    'approach", Journal Européen des Systèmes Automatisés 54(6), 2021, '
    "pp. 871-879, Tables 1 to 3"
)
def failures_an_hour():
    """The PFH of one channel and of two voted 2oo2 whose detected failures
    trip, and of two voted 1oo2 that shut down once both have a detected
    failure (a 1oo2D that acts on every one), by their multi-phase Markov
    models. The last is over the first test interval, from new. Its row
    for a diagnostic coverage of 60% does not follow from the model they
    describe (4.357e-8 printed, 4.351e-8 by its chain), and is left out."""
    printed = {
        0.6: (1.991e-6, 3.768e-6, None),
        0.9: (4.994e-7, 9.478e-7, 1.096e-8),
        0.99: (4.999e-8, 9.496e-8, 1.099e-9),
    }
    for seen, (one, two, degraded) in printed.items():
        unit = SafetyChannel(
            (1.0 - seen) * 5e-6,
            seen * 5e-6,
            repair=8.0,
            proof_test_interval=4380.0,
        )
        both = {"a": unit, "b": unit}
        for function, right in (
            (SafetyFunction({"a": unit}, 1, detected_trips=True), one),
            (SafetyFunction(both, 2, 0.1, 0.05, detected_trips=True), two),
        ):
            yield Answer("SafetyFunction.pfh", function.pfh, right)
        if degraded is not None:
            function = SafetyFunction(both, 1, switching_efficiency=1.0)
            events = function.dangerous.expected_events(4380.0)
            yield Answer(
                "RepairableRBD.expected_events system_failures",
                events.system_failures / 4380.0,
                degraded,
            )


#: By a channel's failures an hour (half of them dangerous), then by
#: diagnostic coverage: the PFDavg of 1oo1 and of 2oo2, and those of 1oo2
#: and of 2oo3 at a beta of 2%, 10% and 20%.
TABLE_B_3 = {
    1e-6: {
        0.0: (
            2.2e-3,
            4.4e-3,
            (5.0e-5, 2.2e-4, 4.4e-4),
            (6.2e-5, 2.4e-4, 4.5e-4),
        ),
        0.6: (
            8.8e-4,
            1.8e-3,
            (1.9e-5, 8.9e-5, 1.8e-4),
            (2.1e-5, 9.1e-5, 1.8e-4),
        ),
        0.9: (
            2.2e-4,
            4.5e-4,
            (4.5e-6, 2.2e-5, 4.4e-5),
            (4.6e-6, 2.2e-5, 4.4e-5),
        ),
        0.99: (
            2.6e-5,
            5.2e-5,
            (4.8e-7, 2.4e-6, 4.8e-6),
            (4.8e-7, 2.4e-6, 4.8e-6),
        ),
    },
    1e-5: {
        0.0: (
            2.2e-2,
            4.4e-2,
            (1.1e-3, 2.7e-3, 4.8e-3),
            (2.3e-3, 3.8e-3, 5.6e-3),
        ),
        0.6: (
            8.8e-3,
            1.8e-2,
            (2.8e-4, 9.7e-4, 1.8e-3),
            (4.8e-4, 1.1e-3, 2.0e-3),
        ),
        0.9: (
            2.2e-3,
            4.5e-3,
            (5.1e-5, 2.3e-4, 4.5e-4),
            (6.4e-5, 2.4e-4, 4.6e-4),
        ),
        0.99: (
            2.6e-4,
            5.2e-4,
            (4.9e-6, 2.4e-5, 4.8e-5),
            (5.1e-6, 2.4e-5, 4.8e-5),
        ),
    },
}


@problem(
    "published: IEC 61508-6:2000, Annex B, Table B.3 (as printed in "
    "IS/IEC 61508-6:2000, p. 23), to its two figures"
)
def the_annex_s_table():
    """The simplified formulas' PFDavg for a proof test a year and repairs
    of 8 hours, with a detected failure half as often shared as an
    undetected one."""
    for total, rows in TABLE_B_3.items():
        for seen, (one, both, *voted) in rows.items():
            unit = SafetyChannel.from_rate(
                total,
                dangerous_fraction=0.5,
                diagnostic_coverage=seen,
                repair=8.0,
                proof_test_interval=YEAR,
            )
            cases = [((1, 1), 0.0, one), ((2, 2), 0.0, both)]
            for vote, by_beta in zip([(1, 2), (2, 3)], voted):
                cases += [
                    (vote, beta, pfd)
                    for beta, pfd in zip((0.02, 0.1, 0.2), by_beta)
                ]
            for (k, n), beta, pfd in cases:
                function = SafetyFunction(
                    dict.fromkeys(range(n), unit),
                    k,
                    beta=beta,
                    beta_detected=beta / 2,
                )
                given = function.simplified_formulas().pfd_avg
                yield Answer(
                    "SafetyFunction.simplified_formulas pfd_avg",
                    float(f"{given:.1e}"),
                    pfd,
                )


@drawn("each formula of IEC 61508-6 Annex B (B.3.2.2, B.3.3.2) written out")
def the_annex_s_formulas(rng):
    """The simplified formulas of every vote the annex has them for, with
    proof tests that may miss failures."""
    undetected, detected, safe = drawn_rates(rng, 3)
    repair, after = drawn_repairs(rng, 2)
    beta, beta_detected, beta_safe = rng.uniform(0, 0.3, 3)
    finds, seen, acted_on = rng.uniform(0.3, 1.0, 3)
    unit = SafetyChannel(
        undetected,
        detected,
        safe,
        repair=repair,
        undetected_repair=after,
        proof_test_interval=YEAR,
        proof_test_coverage=finds,
        full_test=5 * YEAR,
        safe_diagnostic_coverage=seen,
    )
    every = finds * YEAR + (1 - finds) * 5 * YEAR
    dangerous = undetected + detected
    t_ce, t_ge, t_g2e = (
        (undetected * (every / part + after) + detected * repair) / dangerous
        for part in (2, 3, 4)
    )
    hidden = (1 - beta) * undetected
    alone = hidden + (1 - beta_detected) * detected
    waits = beta * undetected * (every / 2 + after)
    both = waits + beta_detected * detected * repair
    shared = beta * undetected
    right = {
        (1, 1): (dangerous * t_ce, undetected),
        (2, 2): (2 * dangerous * t_ce, 2 * undetected),
        (1, 2): (
            2 * alone**2 * t_ce * t_ge + both,
            2 * alone * hidden * t_ce + shared,
        ),
        (2, 3): (
            6 * alone**2 * t_ce * t_ge + both,
            6 * alone * hidden * t_ce + shared,
        ),
        (1, 3): (
            6 * alone**3 * t_ce * t_ge * t_g2e + both,
            6 * alone**2 * hidden * t_ce * t_ge + shared,
        ),
    }
    out = detected + seen * safe
    t_ce = undetected * (every / 2 + after) + out * repair
    t_ce /= undetected + out
    out = 2 * hidden * (alone + seen * safe) * t_ce
    stuck = 2 * (1 - acted_on) * detected
    right[1, 2, "D"] = (
        out * (every / 3 + after) + stuck * t_ce + waits,
        out + stuck + shared,
    )
    for (k, n, *degrades), (pfd, failures) in right.items():
        function = SafetyFunction(
            dict.fromkeys(range(n), unit),
            k,
            beta,
            beta_detected,
            beta_safe,
            switching_efficiency=acted_on if degrades else None,
        )
        given = function.simplified_formulas()
        name = "SafetyFunction.simplified_formulas"
        yield Answer(f"{name} pfd_avg", given.pfd_avg, pfd)
        yield Answer(f"{name} pfh", given.pfh, failures)


#: IEC 61508-2 Tables 2 and 3, by the first and the last whole percent of
#: each row: what a type A and a type B element may claim at a hardware
#: fault tolerance of 0, 1 and 2 (0: not allowed). As printed in the
#: first edition (IS/IEC 61508-2:2000, clause 7.4.3.1.4) and, for the
#: second, in Lundteigen's compendium for TTK4175 (NTNU, chapter 9, rev.
#: 2.1/2026, Tab. 6).
ROUTE_1H = {
    (0, 59): ((1, 2, 3), (0, 1, 2)),
    (60, 89): ((2, 3, 4), (1, 2, 3)),
    (90, 98): ((3, 4, 4), (2, 3, 4)),
    (99, 100): ((3, 4, 4), (3, 4, 4)),
}
#: The least hardware fault tolerance of each SIL and demand mode by
#: IEC 61511-1:2016 Table 6 (corrigendum 1), and by Route 2H (the same
#: compendium, Tab. 7).
LEAST_TOLERANCE = {
    "low_demand": {1: 0, 2: 0, 3: 1, 4: 2},
    "high_demand": {1: 0, 2: 1, 3: 1, 4: 2},
    "continuous": {1: 0, 2: 1, 3: 1, 4: 2},
}


@problem(
    "published: IS/IEC 61508-2:2000, clause 7.4.3.1.4, Tables 2 and 3; M. A. "
    "Lundteigen, compendium for TTK4175 (NTNU), chapter 9, rev. 2.1/2026, "
    "Tabs. 6 and 7; and IEC 61511-1:2016, Table 6 (corrigendum 1)"
)
def the_standards_tables():
    """The SIL that an architecture allows by every cell of the tables: at
    the least and the most safe failure fraction of each row."""
    for percents, row in ROUTE_1H.items():
        for element_type, allowed in zip("AB", row):
            for tolerance, sil in enumerate(allowed):
                for percent in percents:
                    given = architectural_sil(
                        tolerance,
                        "1H",
                        element_type=element_type,
                        safe_failure_fraction=percent / 100,
                    )
                    yield Answer("architectural_sil", given, sil)
    for route in ("2H", "61511"):
        for mode, least in LEAST_TOLERANCE.items():
            for tolerance in range(3):
                given = architectural_sil(tolerance, route, mode=mode)
                yield Answer(
                    "architectural_sil", given, best(least, tolerance)
                )


def best(least, tolerance) -> int:
    """The highest SIL whose ``least`` tolerance is met."""
    return max(sil for sil, needed in least.items() if needed <= tolerance)


def element(name, element_type: str, percent: int) -> SafetyFunction:
    """One element, with a safe failure fraction of ``percent``."""
    channel = SafetyChannel(
        (100 - percent) * 1e-9,
        safe=percent * 1e-9,
        repair=8.0,
        proof_test_interval=YEAR,
        element_type=element_type,
    )
    return SafetyFunction({name: channel}, 1)


@problem(
    "published: IS/IEC 61508-2:2000, clause 7.4.3.1.6 and Figure 6; and M. A. "
    "Lundteigen, compendium for TTK4175 (NTNU), chapter 9, rev. 2.1/2026, "
    "section 9.7.1.4 and Fig. 24"
)
def the_standard_s_architecture():
    """What votes of elements that differ may claim by Route 1H: the
    standard's own example, and a 1oo3 vote with and without each of its
    channels."""
    series, vote = SafetyFunction.series, SafetyFunction.vote
    pairs = [
        series(element(1, "B", 99), element(2, "B", 95)),
        series(element(4, "B", 95), element(5, "B", 80)),
    ]
    claim = series(vote(1, *pairs), element(3, "A", 80))
    claim = claim.architectural_constraints("1H", "low_demand")
    name = "SafetyFunction.architectural_constraints"
    yield Answer(f"{name} allowed", list(claim.sil_allowed.values()), [3, 2])
    yield Answer(f"{name} claimed", claim.sil_claimed, 2)
    channels = {
        1: series(element("1", "B", 75), element("4", "B", 95)),
        2: element("2", "B", 85),
        3: element("3", "B", 92),
    }
    for kept, sil in (((1, 2, 3), 4), ((2, 3), 3), ((1, 3), 3), ((1, 2), 2)):
        claim = vote(1, *(channels[i] for i in kept))
        claim = claim.architectural_constraints("1H", "high_demand")
        yield Answer(f"{name} allowed", list(claim.sil_allowed.values()), sil)


@drawn("every set of elements that takes the vote down, read from the tables")
def architectures(rng):
    """A vote of up to three channels, each one element or two in series
    or in parallel, no two alike: the least, over every set of elements that
    takes it down by failing together, of what its best element may claim
    at the set's tolerance."""
    kinds, groups, functions = {}, [], []
    for g in range(int(rng.integers(1, 4))):
        names = [f"{g}{i}" for i in range(int(rng.integers(1, 3)))]
        for name in names:
            kinds[name] = (str(rng.choice(["A", "B"])), int(rng.integers(101)))
        inside = [element(name, *kinds[name]) for name in names]
        parallel = bool(rng.random() < 0.5)
        groups.append((names, parallel))
        functions.append(
            SafetyFunction.vote(1, *inside)
            if parallel
            else SafetyFunction.series(*inside)
        )
    k = int(rng.integers(1, len(groups) + 1))
    function = SafetyFunction.vote(k, *functions)

    def acts(failed):
        up = [
            (any if parallel else all)(name not in failed for name in names)
            for names, parallel in groups
        ]
        return sum(up) >= k

    def alone(name, tolerance):
        element_type, percent = kinds[name]
        for (first, last), row in ROUTE_1H.items():
            if first <= percent <= last:
                return row["AB".index(element_type)][min(tolerance, 2)]

    cuts = [
        failed
        for size in range(1, len(kinds) + 1)
        for failed in itertools.combinations(kinds, size)
        if not acts(failed)
    ]
    tolerance = min(map(len, cuts)) - 1
    mode = str(rng.choice(list(LEAST_TOLERANCE)))
    name = "SafetyFunction.architectural_constraints"
    for route, allowed in (
        (
            "1H",
            min(max(alone(one, len(cut) - 1) for one in cut) for cut in cuts),
        ),
        ("61511", best(LEAST_TOLERANCE[mode], tolerance)),
    ):
        claim = function.architectural_constraints(route, mode)
        yield Answer(
            f"{name} tolerance",
            list(claim.hardware_fault_tolerance.values()),
            tolerance,
        )
        yield Answer(
            f"{name} allowed", list(claim.sil_allowed.values()), allowed
        )


@drawn("sums over the tests, one of which puts in each new channel")
def channels_of_any_lives(rng):
    """One channel or two of which either will do, tested together and
    renewed in no time, whose dangerous failures have any life in the range:
    some dead on arrival, some that never fail or none before an offset."""
    lives = [a_life(rng) for _ in range(int(rng.integers(1, 3)))]
    every = lives[0].mean * within(rng, "planned interval, in mean lives")
    # As a channel is tested it is as old as so many tests, or new: the more
    # that last so long, the likelier.
    olds = []
    for life in lives:
        end = pieces(life)[-1]
        while life.lasts(end / 2) - life.never < 1e-9:
            end /= 2
        olds.append(every * np.arange(1, 2 + int(end / every)))

    def down(since):
        """The chance that all are down so long after a test."""
        found = 1.0
        for life, old in zip(lives, olds):
            if life.never:  # in the end one of these is in for good
                return np.zeros(np.shape(since))
            since = np.asarray(since, float)
            lost = life.fails(since)
            for some in np.array_split(old, 1 + len(old) // 100):
                later = life.lasts(some + since[..., None])
                lost = lost + (life.lasts(some) - later).sum(-1)
            found = found * lost / (1 + life.lasts(old).sum())
        return found

    function = SafetyFunction(
        {
            f"c{i}": SafetyChannel(
                life.model(), repair="instant", proof_test_interval=every
            )
            for i, life in enumerate(lives)
        },
        1,
    )
    bends = [at % every for life in lives for at in life.bends]
    share = 0.0
    if not any(life.never for life in lives):
        share = float(area(down, sorted({0.0, *bends, every}))) / every
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, share)
    # Down until a test, and once more if the first renewed is dead on arrival,
    # as it fails before the second is renewed.
    twice = lives[0].at_once * (len(lives) > 1)
    yield Answer(
        "SafetyFunction.pfh",
        function.pfh,
        float(down(every)) * (1 + twice) / every,
    )


@drawn("closed form: a cycle ends at the first test after the failure")
def a_channel_repaired_after_its_test(rng):
    """One channel of any life, a part of which may come after an offset, be
    dead on arrival or never fail, whose failure a test finds and whose
    repair then takes a set time or one of any spread: of up to the whole
    mean life, and so of several tests, or a moment."""
    life = a_life(rng)
    every = life.mean * within(rng, "planned interval, in mean lives")
    # (A long tail against a short interval is refused, after a while.)
    if life.lasts(100 * every) - life.never > 0.05:
        every *= 10
    share = within(rng, "mean repair or task, as a share of the mean life")
    # (One that spreads over many tests takes minutes.)
    share = min(share, 3 * every / life.mean)
    if rng.random() < 0.3:
        takes, chance = np.array([life.mean * share]), np.ones(1)
        repair = surv.ExactEventTime.from_params(float(takes[0]))
    else:
        repair, shape = any_life.a_repair(rng, life.mean * share)
        takes, chance = np.zeros(1), np.ones(1)
        if shape:
            takes, chance = shape.points()
    function = SafetyFunction(
        {
            "c": SafetyChannel(
                life.model(),
                repair=0.0,
                undetected_repair=repair,
                proof_test_interval=every,
            )
        },
        1,
    )
    # Its repair starts at a test, and its next failure waits for one: as many
    # tests after as there are at which it is not back, or is and works.
    tests, first, count = 1.0, 1, 100
    while not life.never:
        since = every * np.arange(first, first + count)[:, None] - takes
        # (One back just as a test falls due comes after it, by the page.)
        away = since < 1e-9 * every
        fine = np.where(away, 1.0, life.lasts(np.maximum(since, 0.0)))
        each = fine @ chance
        tests, first = tests + each.sum(), first + count
        if first * each[-1] < 1e-9:
            break
    if life.never:  # in the end one of these is in for good
        yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, 0.0)
        yield Answer("SafetyFunction.pfh", function.pfh, 0.0)
        return
    cycle = float(tests) * every
    up = (1 - life.at_once) * life.mean
    yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, 1 - up / cycle)
    yield Answer("SafetyFunction.pfh", function.pfh, 1 / cycle)
