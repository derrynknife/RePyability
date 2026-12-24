"""Tasks on the calendar, and the tests of hidden failures: which tasks to do
together, what a test, an inspection or a service comes to for ever, what a
system's costs may come to in today's money, and tests that take time and
miss some failures.

The days are walked one at a time (``by_day``), and a tested device is
followed from state to state (``chain``).
"""

import functools
import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import surpyval as surv
from scipy import optimize, special

from repyability import (
    NonRepairable,
    RepairableRBD,
    failure_finding,
    failure_finding_window,
    optimal_failure_finding_interval,
)
from repyability.maintenance import (
    ImperfectRepair,
    Prices,
    Restoration,
    UnitPlan,
)
from repyability.schedule import (
    DutyPlan,
    Finds,
    Inspects,
    Package,
    PackageTask,
    Recurrence,
    Services,
    Shifts,
    Task,
    TaskChoice,
    Usage,
    UsageForecast,
    best_packages,
    events_by_period,
    task_value,
)
from repyability.tests.accuracy.by_day import (
    Job,
    Round,
    every_way,
    inspected,
    serviced,
    walked,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.lives import (
    Life,
)
from repyability.tests.accuracy.lives import a_life as any_life
from repyability.tests.accuracy.lives import halved, summed, unseen
from repyability.tests.accuracy.repairable import a_life, a_time
from repyability.tests.accuracy.standard import Answer, drawn, problem

START, YEAR = date(2027, 1, 1), 365.25
WALKED = "the days walked one at a time (by_day), by the guide's words"
FOLLOWED = "every state followed (chain.Chain), its rules from the guide"


# -- which tasks to do together -----------------------------------------------


def offered(rounds, jobs, may, lives={}):
    """The first two arguments of ``best_packages``: the ``jobs`` as tasks,
    each with the packages it ``may`` go in and what it does to a life, and
    the ``rounds`` as packages."""
    tasks = [
        TaskChoice(
            PackageTask(
                job.name,
                cost=job.cost,
                downtime=job.hours,
                every_nth=job.nth,
                first=job.first,
            ),
            may[job.name],
            **lives.get(job.name, {}),
        )
        for job in jobs
    ]
    packages = [
        Package(
            one.name,
            every=Recurrence.every(
                one.every, "days", START + timedelta(one.first)
            ),
            visit_cost=one.cost,
            downtime=one.hours,
            window=(one.early, one.late),
            joins=one.joins,
        )
        for one in rounds
    ]
    return tasks, packages


def in_place(life, price) -> UnitPlan:
    """A unit repaired where it stands, in no time, for a ``price``."""
    return UnitPlan(
        life,
        "instant",
        imperfect_repair=ImperfectRepair(q=1.0),
        prices=Prices(repair=price),
    )


def a_quick_life(rng, mean, shares=False) -> Life:
    """A life of any spread in the standard's range, some with a time in which
    none fails; but no gamma and no mixture (those made of stages are both),
    which take many times as long to work with."""
    while True:
        life = any_life(rng, mean, shares=shares)
        if len(life.modes) == 1 and life.modes[0][1] != "gamma":
            return life


def run_through(life, age) -> float:
    """The hazard a unit of such a ``life`` has run through by an age."""
    ((_, kind, a, b),), past = life.modes, max(age - life.offset, 0.0)
    if kind == "weibull" or not past:
        return (past / a) ** b if past else 0.0
    return -float(special.log_ndtr((a - math.log(past)) / b))


def a_service(life, price, hours):
    """A service that makes a unit new, its failures repaired in place: what a
    ``Job`` is given of it, and what a ``TaskChoice`` is."""
    fails = functools.partial(run_through, life)
    return {
        "loses": lambda days: price * fails(days),
        "fails": fails,
        "lost": hours,
    }, {
        "does": Services(in_place(life.model(), price), Restoration(0.0)),
        "unit": "days",
        "failure_downtime": hours,
    }


def a_test(rate, demands, price, hours):
    """A test of a device that fails unseen at ``rate``, until the test or a
    demand: the same two."""
    both = rate + demands

    def fails(days):
        """The demands that meet it failed."""
        settled = demands * rate / both
        return settled * (days + math.expm1(-both * days) / both)

    does = Finds(
        NonRepairable(surv.Exponential.from_params([rate])),
        demand_rate=demands,
        consequence_cost=price,
    )
    return {
        "loses": lambda days: price * fails(days),
        "fails": fails,
        "lost": hours,
    }, {"does": does, "unit": "days", "failure_downtime": hours}


def a_choice(rng, most=3):
    """Two to ``most`` packages, some of which join others, and as many
    tasks, two in three of them with a life: ``(rounds, jobs, may, lives)``
    for ``offered``."""
    rounds, jobs, may, lives = [], [], {}, {}
    for i in range(int(rng.integers(2, most + 1))):
        rounds.append(
            Round(
                f"P{i}",
                every=int(rng.integers(15, 160)),
                first=int(rng.integers(60)),
                cost=float(rng.integers(900)),
                hours=float(rng.integers(6)),
                early=int(rng.integers(15)),
                late=int(rng.integers(15)),
                joins=tuple(r.name for r in rounds if rng.random() < 0.5),
            )
        )
    for i in range(int(rng.integers(2, most + 1))):
        name, more, kind = f"T{i}", {}, rng.integers(3)
        if kind:
            price, hours = float(rng.integers(100, 9000)), rng.uniform(0, 20)
            scale, between = rng.uniform(50, 900, 2)
            more, lives[name] = (
                a_service(a_quick_life(rng, scale), price, hours)
                if kind == 1
                else a_test(1 / scale, 1 / between, price, hours)
            )
        jobs.append(
            Job(
                name,
                cost=float(rng.integers(500)),
                hours=float(rng.integers(9)),
                nth=int(rng.integers(1, 4)),
                first=int(rng.integers(1, 3)),
                **more,
            )
        )
        some = tuple(r.name for r in rounds if rng.random() < 0.7)
        may[name] = some or (rounds[0].name,)
    return rounds, jobs, may, lives


@drawn("every strategy there is, " + WALKED)
def packages_of_tasks(rng):
    """Two or three tasks, some of them for a unit that wears or a device
    that fails unseen, in two or three packages: what the strategy that costs
    the least, or takes the least time, comes to."""
    rounds, jobs, may, lives = a_choice(rng)
    days = int(rng.integers(200, 500))
    least = str(rng.choice(["cost", "downtime"]))
    how, together = [("longest", max), ("sum", sum)][rng.integers(2)]

    def by_day(places):
        cost, hours, *_ = walked(rounds, jobs, places, days, together)
        return {"cost": cost, "downtime": hours}

    best = functools.cache(
        lambda: best_packages(
            *offered(rounds, jobs, may, lives),
            START,
            START + timedelta(days - 1),
            least=least,
            downtime=how,
        )
    )
    yield Answer(
        f"best_packages {least}",
        lambda: getattr(best(), least),
        min(by_day(places)[least] for places in every_way(jobs, may)),
    )
    # What the one given comes to by the other, which it need not be best by.
    held = {
        job: name for name, them in best().packages.items() for job in them
    }
    (other,) = {"cost", "downtime"} - {least}
    yield Answer(
        f"best_packages {other}",
        lambda: getattr(best(), other),
        by_day(held)[other],
    )


@problem("worked by hand, each package's dates in the year listed")
def a_year_of_packages():
    """Greasing every 6 weeks, a belt checked every 6 weeks or 2 months, and
    an oil change of any of those or a quarter, at $400 a visit."""
    # From 4 January there are 9 visits 6 weeks apart, 6 of 2 months and 4 of
    # a quarter. The greasing and the belt go together (9 x 550), and the oil
    # is dearer done nine times (2,250) than four at three more visits.
    jobs = [Job("Grease", 60.0), Job("Belt", 90.0), Job("Oil", 250.0)]
    may = {
        "Grease": "6-weekly",
        "Belt": ("6-weekly", "2-monthly"),
        "Oil": None,
    }
    # And with two weeks to join the 6-weekly visits, no more visits at all:
    # 4 January, 29 March, 21 June, 13 September and 6 December.
    for window, right in (0, 7_150.0), (14, 6_200.0):
        tasks, _ = offered([], jobs, may)
        packages = [
            Package(
                name,
                every=Recurrence.every(n, unit, "2027-01-04"),
                visit_cost=400.0,
                window=(window, window),
                joins="6-weekly" if name == "Quarterly" else (),
            )
            for name, n, unit in (
                ("6-weekly", 6, "weeks"),
                ("2-monthly", 2, "months"),
                ("Quarterly", 3, "months"),
            )
        ]
        yield Answer(
            "best_packages cost",
            functools.partial(_least, tasks, packages, "2027-12-31"),
            right,
        )


def _least(tasks, packages, end) -> float:
    return best_packages(tasks, packages, START, end).cost


# -- tests of hidden failures ------------------------------------------------

#: Components inspected at intervals, each new after an inspection and
#: failed, unseen, from its failure until the next: what an inspection costs
#: and a unit of time failed, and the scale and shape of its Weibull life. A
#: visit costs 10 besides, however many are inspected.
COMPONENTS = [
    (247.0, 962.0, 1.0, 3.50),
    (472.0, 475.0, 9.0, 3.45),
    (344.0, 511.0, 20.0, 1.71),
    (459.0, 528.0, 14.0, 3.90),
    (225.0, 541.0, 17.0, 2.47),
]


@problem(
    "published: R. Dekker, R. van Egmond, J.B.G. Frenk and R.E. Wildeman, 'A "
    "General Approach for the Coordination of Maintenance Frequencies', "
    "Econometric Institute report EI 9539/A, Erasmus University Rotterdam, "
    "1995, Table V (page 21)"
)
def components_inspected_together():
    """Five components, each inspected at every so many visits: the best the
    report finds, a visit each 0.85 with one component at each and the others
    at every 7th, 8th, 10th and 8th, and a visit each 5.87 with all of them,
    which an earlier algorithm gives."""
    for between, times, right in (
        (0.85, (1, 7, 8, 10, 8), 706.29),
        (5.87, (1, 1, 1, 1, 1), 1173.77),
    ):
        yield Answer(
            "failure_finding cost_rate",
            functools.partial(_inspected, between, times),
            right,
        )


def _inspected(between, times) -> float:
    """What the visits and the ``COMPONENTS`` cost per unit of time."""
    return 10.0 / between + math.fsum(
        failure_finding(
            NonRepairable(surv.Weibull.from_params([scale, shape])),
            n * between,
            test_cost=test,
            demand_rate=1.0,
            consequence_cost=lost,
            renewed_at_test=True,
        ).cost_rate
        for n, (test, lost, scale, shape) in zip(times, COMPONENTS)
    )


#: Where a tested device has got to: up at a stage of its life, failed of a
#: kind a test sees or of one it does not, off line for a test, or (for what
#: is discounted) past the end of all that is counted.
SEEN, UNSEEN, OVER = ("seen", None), ("unseen", None), ("over", None)


def a_device(life, shows=0.0, coverage=1.0, age=0.0, rate=0.0) -> Chain:
    """A protective device whose failures are hidden, of a ``life`` made of
    stages, ``age`` old and working at 0. A test sees the share ``coverage``
    of its failures; demands show any, at the rate ``shows``; and a new
    device is put in then, or once the test is over. One dead on arrival lies
    failed until the next test or demand.

    It counts the ``tests``, the failures ``found`` by them and ``shown``,
    and the time ``failed`` and off line (``testing``). At ``rate`` all of it
    ends, so what is counted until then is each one's present value, in the
    money of time 0 at that rate."""
    failed = [(coverage, SEEN, {}), (1.0 - coverage, UNSEEN, {})]
    new = [((1 - life.at_once) * p, ("up", s), {}) for p, s in life.begins()]
    new += [(life.at_once * p, state, {}) for p, state, _ in failed]

    def moves(state):
        kind, stage = state
        if state == OVER:
            return []
        after, pace = [], 0.0
        if kind == "up":
            (route, left), pace = stage, life.rate(stage)
            after = [(1.0, ("up", (route, left - 1)), {})]
            if left == 1:
                after = failed
        elif state in (SEEN, UNSEEN):
            pace = shows
            after = [(p, put_in, {"shown": 1.0}) for p, put_in, _ in new]
        return [(rate, OVER, {})] + [
            (pace * p, put_in, counts) for p, put_in, counts in after
        ]

    def gains(state):
        kind = state[0]
        if state in (SEEN, UNSEEN):
            return {"failed": 1.0}
        return {"testing": 1.0} if kind == "test" else {}

    def start(state):
        if state == OVER or state[0] == "test":
            return [(1.0, state, {})]
        found = {"found": 1.0} if state == SEEN else {}
        return [(1.0, ("test", state), {"tests": 1.0, **found})]

    def back(state):
        if state[0] != "test":
            return [(1.0, state, {})]
        return new if state[1] == SEEN else [(1.0, state[1], {})]

    return Chain(
        {("up", stage): p for p, stage in life.begins(age)},
        moves,
        gains,
        {"start": start, "back": back},
        {name: 0.0 for name in COUNTS},
    )


COUNTS = "tests found shown failed testing".split()


def tests_on(days, lasting: int):
    """The ``schedule`` of a chain with tests on ``days`` that take so many
    steps."""
    return [
        event
        for day in days
        for event in ((day, "start"), (day + lasting, "back"))
    ]


def a_plan(rng, longest, one=False):
    """What a tested device's life, test and prices are, each time in mean
    lives, and what its demands are: ``(life, asked)``, ``asked`` the
    arguments of ``failure_finding`` and its kin. A test takes no time, or up
    to ``longest``; and the life may be asked to be of ``one``
    distribution."""
    demand, reveal = float(10 ** rng.uniform(-2, 1)), rng.random() < 0.6
    lasting = min(10 ** rng.uniform(-5, 0), longest)
    return a_life(rng, 1.0, one=one), {
        "test_cost": float(10 ** rng.uniform(-1, 1)),
        "repair_cost": float(10 ** rng.uniform(-1, 1)),
        "demand_rate": demand,
        "consequence_cost": float(10 ** rng.uniform(-1, 3)),
        "demands_reveal": bool(reveal),
        # (Else what no test sees stays for good.)
        "coverage": float(rng.uniform(0.3, 1)) if reveal else 1.0,
        "test_duration": float(rng.choice([0.0, lasting])),
    }


def costs(counts, asked):
    """What the ``counts`` of ``a_device`` cost."""
    return (
        asked["test_cost"] * counts["tests"]
        + asked["repair_cost"] * (counts["found"] + counts["shown"])
        + asked["consequence_cost"]
        * asked["demand_rate"]
        * (counts["failed"] + counts["testing"])
    )


def for_ever(life, every, asked):
    """Each count per unit of time in the long run, with a test each
    ``every``. Nothing happens to a device under test, so the chain is
    followed in the time between tests, and theirs put back."""
    shows = asked["demand_rate"] * asked["demands_reveal"]
    if every == math.inf and not shows:
        return dict.fromkeys(COUNTS, 0.0) | {"failed": 1.0}
    if every == math.inf:
        # A life, and then the wait for a demand.
        each = life.mean * (1 - life.at_once) + 1 / shows
        return dict.fromkeys(COUNTS, 0.0) | {
            "failed": 1 / shows / each,
            "shown": 1 / each,
        }
    between = every - asked["test_duration"]
    chain = a_device(life, shows, asked["coverage"])
    told = chain.long_run(between, 1, tests_on([1], 0))
    counts = {name: told[name] * between / every for name in COUNTS}
    return counts | {"testing": asked["test_duration"] / every}


@drawn(FOLLOWED)
def tested_for_ever(rng):
    """A protective device tested evenly, its tests taking time and seeing
    some of the failures, which a demand may show; and the interval that
    costs the least."""
    every = float(10 ** rng.uniform(-2, 1))
    life, asked = a_plan(rng, 0.9 * every)
    device = NonRepairable(life.model())
    found = functools.cache(lambda: failure_finding(device, every, **asked))
    right = for_ever(life, every, asked)
    for field, value in {
        "mean_unavailability": right["failed"] + right["testing"],
        "failures_found_rate": right["found"],
        "failures_shown_rate": right["shown"],
        "cost_rate": costs(right, asked),
    }.items():
        if field != "failures_shown_rate" or asked["demands_reveal"]:
            yield Answer(
                f"failure_finding {field}",
                functools.partial(_field, found, field),
                value,
            )

    def a_unit(every):
        return costs(for_ever(life, every, asked), asked)

    # The least of a fine grid (a test at least takes its time), and of the
    # stretch either side of it.
    grid = max(asked["test_duration"], 1e-4) * 10 ** np.linspace(1e-3, 8, 160)
    rates = [a_unit(x) for x in grid]
    i = int(np.argmin(rates))
    near = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    least = optimize.minimize_scalar(
        lambda x: a_unit(math.exp(x)), bounds=np.log(near), method="bounded"
    ).fun
    yield Answer(
        "optimal_failure_finding_interval cost_rate",
        lambda: a_unit(
            optimal_failure_finding_interval(device, **asked).interval
        ),
        min(least, rates[i], a_unit(math.inf)),
    )


def _field(found, field):
    return getattr(found(), field)


@drawn(FOLLOWED)
def tested_over_a_window(rng):
    """The same device from an age, tested at a few uneven times."""
    step = float(10 ** rng.uniform(-6, -3))
    life, asked = a_plan(rng, 4000 * step)
    # Whole steps: the time a test takes, and the times it is done at.
    lasting = round(asked["test_duration"] / step)
    asked["test_duration"] = lasting * step
    tests = np.cumsum(lasting + rng.integers(1, 9000, rng.integers(1, 6)))
    end = int(tests[-1] + rng.integers(1, 9000))
    age, rate = float(rng.uniform(0, 1.5)), float(10 ** rng.uniform(-2, 0.5))
    shows = asked["demand_rate"] * asked["demands_reveal"]
    at = np.setdiff1d(rng.integers(1, end, 6), tests)
    schedule = tests_on(tests, lasting)
    plain, worth = (
        a_device(life, shows, asked["coverage"], age, r).follow(
            [*at, end], step, schedule
        )
        for r in (0.0, rate)
    )
    counts, worths = (
        {name: told.count(name)[-1] for name in COUNTS}
        for told in (plain, worth)
    )
    found = functools.cache(
        lambda: failure_finding_window(
            NonRepairable(life.model()),
            tests * step,
            end * step,
            age=age,
            discount_rate=rate,
            times=at * step,
            **asked,
        )
    )
    down = counts["failed"] + counts["testing"]
    for field, value in {
        "failures_found": counts["found"],
        "mean_unavailability": down / (end * step),
        "demands_on_failed": asked["demand_rate"] * down,
        "cost": costs(counts, asked),
        "present_value": costs(worths, asked),
        "unavailability": plain.probability(lambda s: s[0] != "up")[:-1],
    }.items():
        yield Answer(
            f"failure_finding_window {field}",
            functools.partial(_field, found, field),
            value,
        )


def in_days(rng, one=False):
    """``a_plan`` of a life of some months or years, its times in days and a
    test's a whole number of them."""
    mean = float(10 ** rng.uniform(2.3, 3.3))
    life, asked = a_plan(rng, 0.5, one)
    life = replace(
        life, routes=tuple((p, k, r / mean) for p, k, r in life.routes)
    )
    return life, asked | {
        "demand_rate": asked["demand_rate"] / mean,
        "test_duration": float(rng.integers(0, 6)),
    }


def finds(life, asked) -> Finds:
    """What such a test does, for ``task_value``."""
    return Finds(
        NonRepairable(life.model()),
        duration=asked["test_duration"],
        **{
            k: asked[k]
            for k in asked
            if k not in ("test_cost", "test_duration")
        },
    )


def of_any_life(rng):
    """``in_days`` for a life of any kind and spread, some with a time in
    which none fails, whose tests take no time and see every failure."""
    _, asked = in_days(rng)
    mean = float(10 ** rng.uniform(2.3, 3.3))
    asked |= {"test_duration": 0.0, "coverage": 1.0}
    return a_quick_life(rng, mean, shares=True), asked


def summed_up(life, shows, age, tests, starts, rate) -> dict:
    """What ``a_device`` counts in each period between ``starts``, for a life
    of any kind (``lives.unseen``), in the money of time 0 at ``rate``."""
    marks, days = np.array(starts), starts[-1]
    tests = np.array(tests, int)

    def work(steps):
        n = days * steps
        before, after = unseen(life, tests, float(days), shows, age, n)
        worth = np.exp(-rate * np.linspace(0, days, n + 1))
        each = worth[:-1] * after[:-1] + worth[1:] * before[1:]
        failed = np.add.reduceat(each, marks[:-1] * steps) / (2 * steps)
        return np.r_[failed, before[tests * steps]]

    found = halved(work, 1, agree=1e-4, small=1e-7)
    failed, seen = np.split(found, [marks.size - 1])
    when = np.searchsorted(marks, tests, "right") - 1
    worth = np.exp(-rate * tests)
    return {
        "tests": np.bincount(when, worth, failed.size),
        "found": np.bincount(when, worth * seen, failed.size),
        "shown": shows * failed,
        "failed": failed,
        "testing": np.zeros(failed.size),
    }


@drawn(FOLLOWED + ", or for any life summed over when each unit was put in")
def tested_by_month(rng):
    """The same device tested on a few dates of a year or two: what it comes
    to month by month, in today's money and not."""
    any_kind = rng.random() < 0.5
    life, asked = of_any_life(rng) if any_kind else in_days(rng)
    lasting, days = int(asked["test_duration"]), int(rng.integers(200, 800))
    tests = np.cumsum(lasting + rng.integers(1, 300, rng.integers(1, 6)))
    tests = [int(day) for day in tests if day < days]
    age, discount = float(rng.uniform(0, 500)), float(rng.uniform(0.02, 0.3))
    found = functools.cache(
        lambda: task_value(
            Task(
                "test",
                every=Recurrence.on(
                    [START + timedelta(day) for day in tests or [days]]
                ),
                cost=asked["test_cost"],
            ),
            finds(life, asked),
            UsageForecast.calendar(START, START + timedelta(days)),
            unit="days",
            age=age,
            discount=discount,
        )
    )
    starts = {0, days} | {
        day for day in range(days) if (START + timedelta(day)).day == 1
    }
    shows = asked["demand_rate"] * asked["demands_reveal"]

    def monthly(rate, tests):
        if any_kind:
            return summed_up(life, shows, age, tests, sorted(starts), rate)
        chain = a_device(life, shows, asked["coverage"], age, rate)
        told = chain.follow(sorted(starts), 1.0, tests_on(tests, lasting))
        # (What is left of rounding, in a month with no test, is nothing.)
        return {name: np.diff(told.count(name)).round(13) for name in COUNTS}

    counts = monthly(0.0, tests)
    down = counts["failed"] + counts["testing"]
    never = monthly(0.0, [])["failed"]
    rate = math.log1p(discount) / YEAR
    for field, value in {
        "with_task": costs(monthly(rate, tests), asked),
        "without_task": costs(monthly(rate, []), asked),
        "cost_with": costs(counts, asked),
        # (The demands that come while a test has it off line too.)
        "failures_with": asked["demand_rate"] * down,
        "found": counts["found"],
        "unavailability_with": down / np.diff(sorted(starts)),
        "unavailability_without": never / np.diff(sorted(starts)),
    }.items():
        yield Answer(
            f"task_value {field}",
            functools.partial(_field, found, field),
            value,
        )


@problem("closed forms between the tests, in running hours")
def a_week_of_shifts():
    """A trip on weekday shifts, tested for two hours at the end of Friday's
    or on a day of the weekend: its chance of being failed or off line day by
    day, those the plant stands still too."""
    rate, week = 1e-3, range(16, 81, 16)

    def failed(a, b):
        """The time failed from ``a`` to ``b`` hours after it was new."""
        return (b - a) + (math.exp(-rate * b) - math.exp(-rate * a)) / rate

    on_shift = [failed(b - 16, b) / 16 for b in week]
    left = -math.expm1(-rate * 80)
    monday = (2 + failed(0, 14)) / 16
    for every, days in (
        # One hour of it on Friday, and one on Monday.
        (
            Usage(79.0, "hours"),
            [(1 + failed(64, 79)) / 16, 1, 1, (1 + failed(0, 15)) / 16],
        ),
        (
            Usage(78.0, "hours"),
            [(2 + failed(64, 78)) / 16, 0, 0, failed(0, 16) / 16],
        ),
        (Recurrence.on(["2027-01-09"]), [on_shift[4], 1, 1, monday]),
        (Recurrence.on(["2027-01-10"]), [on_shift[4], left, 1, monday]),
    ):
        since = {"last_done_reading": 0.0} if isinstance(every, Usage) else {}
        yield Answer(
            "task_value unavailability_with",
            functools.partial(
                _by_the_day, Task("test", every=every, cost=0.0, **since), rate
            ),
            on_shift[:4] + days,
        )


def _by_the_day(task, rate):
    return task_value(
        task,
        Finds(
            NonRepairable(surv.Exponential.from_params([rate])),
            demand_rate=rate / 10,
            consequence_cost=1.0,
            duration=2.0,
            demands_reveal=False,
        ),
        DutyPlan(background=Shifts("Mon-Fri", "06:00", "22:00")).forecast(
            "2027-01-04", "2027-01-12"
        ),
        unit="hours",
        period="day",
    ).unavailability_with


# -- what a task comes to, for ever ------------------------------------------


def a_rule(rng, even=False):
    """A task's dates: its ``Recurrence``, whether it is due on a day (its
    number, and the date), and after how many days they come round again; or
    ``even`` ones."""
    if even or rng.random() < 0.5:
        every, first = int(rng.integers(20, 400)), int(rng.integers(1, 200))
        return (
            Recurrence.every(every, "days", START + timedelta(first)),
            lambda day, on: day >= first and (day - first) % every == 0,
            every,
        )
    months = int(rng.choice([1, 2, 3, 6, 12]))
    return (
        Recurrence.monthly(weekday="Mon", nth=1, every=months, anchor=START),
        lambda day, on: on.weekday() == 0
        and on.day <= 7
        and (on.month - 1) % months == 0,
        round(28 * YEAR),
    )


def ever(rng, does, age, cost, spent, settled=None, even=False, far=25):
    """The answers for a task that ``does`` so, on its dates without end:
    what it comes to in today's money, the task done and never done; or, at
    times, what a year costs in the long run. ``spent(days, due, rate)`` is
    what it costs over so many days, done on those ``due`` of them, in the
    money of the first at ``rate`` a day; and ``settled(days, due)`` over so
    many that come round without end, where it does settle."""
    rule, is_on, again = a_rule(rng, even)
    discount, window = rng.uniform(0.05, 0.2), int(rng.integers(30, 800))
    if settled and rng.random() < 0.5:
        discount = None
    asked = functools.cache(
        lambda: task_value(
            Task("task", every=rule, cost=cost),
            does,
            UsageForecast.calendar(START, START + timedelta(window)),
            unit="days",
            age=age,
            discount=discount,
            for_ever=True,
        )
    )
    if discount is None:
        # The days that come round, from the sixth after one it is done on.
        start = 6 + next(
            day for day in range(1000) if is_on(day, START + timedelta(day))
        )
        due = [
            day
            for day in range(1, again + 1)
            if is_on(start + day, START + timedelta(start + day))
        ]
        yield Answer(
            "task_value eac_for_ever",
            lambda: asked().eac_for_ever["with_task"],
            settled(again, due) * YEAR / again,
        )
        return
    rate = math.log1p(discount) / YEAR
    days = int(far / rate)  # (and what is left is worth e^-far of itself)
    due = [d for d in range(days) if is_on(d, START + timedelta(d))]
    for name, done in ("with_task_for_ever", due), (
        "without_task_for_ever",
        [],
    ):
        yield Answer(
            f"task_value {name}",
            functools.partial(_total, asked, name),
            spent(days, done, rate),
        )


def _total(asked, name):
    return asked().total[name]


@problem("closed form: so many services and failures a year")
def first_mondays_for_ever():
    """A unit of a constant rate, made new on the first Monday of each
    quarter without end: four services a year, though four quarters most
    often take 52 weeks and not a year."""
    mondays = Recurrence.monthly(
        weekday="Monday", nth=1, every=3, anchor="2027-01-01"
    )
    does = Services(
        UnitPlan(
            surv.Exponential.from_params([1 / 300]),
            "instant",
            prices=Prices(replace=100.0),
        ),
        Restoration(0.0),
    )
    yield Answer(
        "task_value eac_for_ever",
        lambda: task_value(
            Task("service", every=mondays, cost=1000.0),
            does,
            UsageForecast.calendar("2027-01-01", "2028-08-15"),
            unit="days",
            for_ever=True,
        ).eac_for_ever["with_task"],
        4 * 1000 + 100 * 365.25 / 300,
    )


def shown_by_tests(life, asked, age):
    """What ``ever`` is given to ask of a device of any life, whose failures
    only its tests show: a sum over the tests each unit is put in at."""

    def spent(days, due, rate):
        lasts = float(life.lasts(age)) if age else 1.0
        marks = np.array([0, *(day for day in due if day > 0), days])
        worth = np.exp(-rate * np.arange(days + 1.0))

        def by_day(begun):
            """The chance of having failed by each day of a unit ``begun`` so
            old, and the time it has been failed by then, discounted."""
            ends = np.arange(days + 1.0)
            pieces = np.unique(np.r_[ends, max(life.offset - begun, 0.0)])
            pieces = pieces[pieces <= days]
            each = summed(
                lambda x: np.exp(-rate * x) * life.failed(begun + x), pieces
            )
            by = np.r_[0.0, np.cumsum(each)]
            return life.failed(begun + ends), by[np.isin(pieces, ends)]

        def between(unit, low, high, known):
            """What of a unit fails between two days, and its time failed
            then, where it was ``known`` to be working at the first."""
            failed, by = unit
            before = failed[low] * known
            time = by[high] - by[low]
            return (
                failed[high] - before,
                time - before * (worth[low] - worth[high]) / rate,
            )

        first, new = by_day(age), by_day(0.0)
        put_in, failed, seen = np.zeros(marks.size), 0.0, 0.0
        for j in range(1, marks.size):
            low, high = marks[j - 1], marks[j]
            # The first unit, and those put in since, the last of them not
            # looked at before.
            more, time = between(first, low, high, j > 1 or age > 0)
            began = marks[1:j]
            known = began < low
            mores, times = between(new, low - began, high - began, known)
            put_in[j] = more / lasts + put_in[1:j] @ mores
            failed += time / lasts
            failed += (put_in[1:j] * worth[began]) @ times
            if j < marks.size - 1:
                seen += put_in[j] * worth[high]
        counts = {"tests": worth[due].sum(), "found": seen, "failed": failed}
        return costs(dict.fromkeys(COUNTS, 0.0) | counts, asked)

    return spent


@drawn(FOLLOWED + ", or for any life summed over the tests it is put in at")
def tested_on_dates_for_ever(rng):
    """A protective device tested on its dates: what the tests, the repairs
    and the demands that meet it failed or off line come to."""
    if rng.random() < 0.5:
        # (By month they spread as far as the standard goes: for ever, those
        # that fail soonest at first take minutes.)
        life, asked = of_any_life(rng)
        while life.spread > 1:
            life, asked = of_any_life(rng)
        asked["demands_reveal"], age = False, float(rng.uniform(0, 500))
        age *= life.lasts(age) > 1e-6
        yield from ever(
            rng,
            finds(life, asked),
            age,
            asked["test_cost"],
            shown_by_tests(life, asked, age),
            even=True,  # (which it takes no minute to follow)
        )
        return
    life, asked = in_days(rng, one=True)
    lasting, age = int(asked["test_duration"]), float(rng.uniform(0, 500))
    shows = asked["demand_rate"] * asked["demands_reveal"]

    def spent(days, due, rate):
        chain = a_device(life, shows, asked["coverage"], age, rate)
        told = chain.follow([days], 1.0, tests_on(due, lasting))
        return costs({name: told.count(name)[0] for name in COUNTS}, asked)

    def settled(days, due):
        # (What a test cannot see may wait generations for a demand.)
        chain = a_device(life, shows, asked["coverage"])
        return days * costs(
            chain.long_run(1.0, days, tests_on(due, lasting)), asked
        )

    does, each = finds(life, asked), asked["test_cost"]
    yield from ever(rng, does, age, each, spent, settled)


@drawn(WALKED)
def inspected_for_ever(rng):
    """A part of exponential life that shows it will fail some days before,
    inspected on its dates: what the inspections, the failures and the parts
    replaced in time come to."""
    rate, warns = 10 ** -rng.uniform(2, 3.3), int(rng.integers(5, 150))
    sees = float(rng.choice([1.0, rng.uniform(0.3, 1)]))
    each, early = (float(x) for x in 10 ** rng.uniform(1, 3, 2))
    failure = early * float(10 ** rng.uniform(0.1, 2))

    def spent(days, due, discount):
        failures, found = inspected(rate, warns, sees, days, due)
        day = np.arange(days)
        worth = np.exp(-discount * day)
        half = math.exp(-0.5 * discount)
        return (
            failure * half * (worth @ failures)
            + early * (worth @ found)
            + each * worth[[d for d in due if d < days]].sum()
        )

    def settled(days, due):
        # (Long after its start, when it does not matter any more.)
        rounds = math.ceil(40 / rate / days)
        due = [i * days + day for i in range(rounds + 1) for day in due]
        return spent((rounds + 1) * days, due, 0.0) - spent(
            rounds * days, due, 0.0
        )

    does = Inspects(
        NonRepairable(
            surv.Exponential.from_params([rate]),
            planned_cost=early,
            unplanned_cost=failure,
        ),
        pf_interval=float(warns),
        detection_probability=sees,
    )
    yield from ever(rng, does, 0.0, each, spent, settled)


@drawn(WALKED)
def serviced_for_ever(rng):
    """A unit repaired where it stands, each service leaving it a share of its
    age: what the services and the failures come to."""
    life = a_quick_life(rng, 10 ** rng.uniform(2, 3.3))
    keeps, age = float(rng.uniform(0, 0.7)), float(rng.uniform(0, life.mean))
    each, failure = (float(x) for x in 10 ** rng.uniform(1, 4, 2))

    def spent(days, due, discount):
        failures = serviced(
            functools.partial(run_through, life), keeps, days, set(due), age
        )
        worth = np.exp(-discount * np.arange(days))
        half = math.exp(-0.5 * discount)
        done = worth[[d for d in due if d < days]].sum()
        return failure * half * (worth @ failures) + each * done

    does = Services(
        in_place(life.model(), failure),
        Restoration(keeps),
    )
    # (Never serviced, it fails more and more often, by a power of its age.)
    yield from ever(rng, does, age, each, spent, far=70)


@drawn(FOLLOWED)
def renewed_for_ever(rng):
    """A unit of a life made of stages, new at once when it fails and after
    each service: what the services and the failures come to."""
    life = a_time(rng, 10 ** rng.uniform(2, 3.3), one=True)
    age = float(rng.uniform(0, life.mean))
    each, failure = (float(x) for x in 10 ** rng.uniform(1, 4, 2))

    def a_unit(age=0.0, rate=0.0) -> Chain:
        """The unit, its ``failures`` in the money of time 0."""
        new = [(p, stage, {}) for p, stage in life.begins()]

        def moves(stage):
            if stage == OVER:
                return []
            (route, left), pace = stage, life.rate(stage)
            after = [(pace, (route, left - 1), {})]
            if left == 1:
                after = [(pace * p, s, {"failures": 1.0}) for p, s, _ in new]
            return [(rate, OVER, {}), *after]

        def service(stage):
            return [(1.0, OVER, {})] if stage == OVER else new

        return Chain(
            {stage: p for p, stage in life.begins(age)},
            moves,
            tasks={"service": service},
            begun={"failures": 0.0},
        )

    def spent(days, due, rate):
        told = a_unit(age, rate).follow(
            [days], 1.0, [(day, "service") for day in due]
        )
        worth = math.fsum(math.exp(-rate * day) for day in due if day < days)
        return failure * told.count("failures")[0] + each * worth

    def settled(days, due):
        told = a_unit().long_run(1.0, days, [(day, "service") for day in due])
        return failure * told["failures"] * days + each * len(due)

    does = Services(
        UnitPlan(life.model(), "instant", prices=Prices(replace=failure)),
        Restoration(0.0),
    )
    yield from ever(rng, does, age, each, spent, settled)


# -- how far a system's costs may go -----------------------------------------


def discounted_sum(units, years, rate, cells=2**17):
    """``(amounts, chance of at most each)`` of the discounted cost of
    ``units``, ``(failures a year, cost)`` each, over ``years``: a unit's
    failures come at random, so each falls evenly over the years and is
    worth ``cost * exp(-rate * t)``, and the transform of their sum is
    ``exp(n (transform of one - 1))``."""
    most = sum(
        cost * (n * years + 12 * math.sqrt(n * years) + 12)
        for n, cost in units
    )
    amounts = np.linspace(0.0, most, cells, endpoint=False)
    edges = amounts + 0.5 * amounts[1]
    log = np.zeros(cells // 2 + 1, complex)
    for n, cost in units:
        later = np.clip(np.log(cost / edges) / (rate * years), 0.0, 1.0)
        one = np.diff(1.0 - later, prepend=0.0)
        log += n * years * (np.fft.rfft(one) - 1.0)
    return amounts, np.cumsum(np.fft.irfft(np.exp(log), cells))


def in_line(units) -> RepairableRBD:
    """Units in series, ``{name: (failures a year, cost)}``, each put right
    at once."""
    names = list(units)
    return RepairableRBD(
        list(zip(["s", *names], [*names, "t"])),
        {
            name: {
                "reliability": surv.Exponential.from_params([rate]),
                "repairability": "instant",
                "replace_cost": cost,
            }
            for name, (rate, cost) in units.items()
        },
    )


@drawn("closed form: the transform of a discounted sum of random failures")
def ranges_of_a_line(rng):
    """Two or three units in series, put right at once: what their costs over
    a year or two come to in today's money, on average and at worst in one
    case in 20, and in 19 of 20."""
    units = {
        name: (float(10 ** rng.uniform(-0.5, 1.3)), float(cost))
        for name, cost in zip("abc", 10 ** rng.uniform(2, 4, 3))
    }
    if rng.random() < 0.5:
        del units["c"]
    discount, end = float(rng.uniform(0.03, 0.3)), 2028 + rng.integers(2)
    years = (date(end, 1, 1) - START).days / YEAR
    rate = math.log1p(discount)
    found = functools.cache(
        lambda: events_by_period(
            in_line(units),
            UsageForecast.calendar(START, date(end, 1, 1)),
            "year",
            unit="years",
            cost=True,
            discount=discount,
            mc_samples=3000,  # (150 of them the worst in 20)
            seed=int(rng.integers(1000)),
        )
    )
    yield Answer(
        "events_by_period npv",
        lambda: found().npv,
        math.fsum(n * cost for n, cost in units.values())
        * -math.expm1(-rate * years)
        / rate,
    )
    amounts, chance = discounted_sum(units.values(), years, rate)
    for q in 5, 95:
        yield Answer(
            f"events_by_period present, percentile {q}",
            functools.partial(_percentile, found, q),
            np.interp(q / 100, chance, amounts),
            standard_error=functools.partial(_percentile_error, found, q),
        )


def _percentile(found, q):
    return found().present.total_percentile(q)


def _percentile_error(found, q, given):
    return found().present.total_percentile_error(q)
