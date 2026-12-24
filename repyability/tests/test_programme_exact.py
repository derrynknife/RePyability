"""The parts a mission programme uses when every mission is flown
(``MissionProgramme.spares_demand``, UC-152 of the maintenance README):
against closed forms, every outcome of small programmes enumerated, and the
programme played out.
"""

import itertools
import math

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    BlockSetting,
    MissionPhase,
    MissionProgramme,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    ProgrammeTask,
)
from repyability.rbd import _programme_play as play

E = surv.Exponential.from_params
W = surv.Weibull.from_params

#: A phase's own model of a block, and a block with a chance of failing.
WORSE = BlockSetting(model=E([0.1], f0=0.5))
CHANCE = surv.FixedEventProbability.from_params(0.1)


def in_series(lives):
    """A diagram that needs every one of the components ``lives``."""
    chain = ["s", *lives, "t"]
    return NonRepairableRBD(list(zip(chain, chain[1:])), lives)


def a_flight(length, **lives):
    return PhasedMission([("flight", length, in_series(lives))])


def binomial(n, p, most=None):
    """The chance of each number of ``n`` that go, up to ``most``."""
    most = n if most is None else most
    return [
        math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(most + 1)
    ]


def close(found, expected, rtol=1e-11):
    """The chances ``found`` of each count are those ``expected``, one that
    is left out being next to nothing."""
    found = np.asarray(found)
    expected = np.asarray(expected, dtype=float)
    size = max(len(found), len(expected))
    np.testing.assert_allclose(
        np.pad(found, (0, size - len(found))),
        np.pad(expected, (0, size - len(expected))),
        rtol=rtol,
        atol=1e-25,
    )


# -- closed forms ------------------------------------------------------------


def test_an_exponential_part_is_used_as_often_as_a_coin_falls():
    # Each sortie uses one with the same chance, whatever its age, so the
    # number used is binomial: 40 sorties of 1.5 h a day for 30 days.
    programme = MissionProgramme(
        a_flight(1.5, generator=E([1 / 900])), fleet=12, demand=40, per=24.0
    )
    q = -math.expm1(-1.5 / 900)
    found = programme.spares_demand(720.0)
    assert found.used["generator"] == pytest.approx(1200 * q, rel=1e-12)
    assert found.failures["generator"] == found.used["generator"]
    assert found.planned["generator"] == 0.0
    chances = found.demand["generator"].probabilities
    close(chances[:20], binomial(1200, q, 19), 1e-9)
    assert found.percentiles["generator"].tolist() == [0.0, 5.0]
    assert found.method == "exact" and found.total is None
    # The rate times the hours flown, but for the unit that a failure
    # leaves unused to the end of its sortie.
    assert found.used["generator"] == pytest.approx(1800 / 900, rel=1e-3)


def test_by_period_and_in_all():
    # 3 sorties a day for 4 days: 3 in the first day, 9 in the others.
    q = -math.expm1(-0.2)
    programme = MissionProgramme(
        a_flight(2.0, pump=E([0.1])), fleet=2, demand=3, per=24.0
    )
    found = programme.spares_demand([24.0, 96.0])
    np.testing.assert_allclose(found.used["pump"], [3 * q, 9 * q], rtol=1e-12)
    close(found.demand["pump"][0].probabilities, binomial(3, q))
    close(found.demand["pump"][1].probabilities, binomial(9, q))
    close(found.total.demand["pump"].probabilities, binomial(12, q))
    assert found.total.used["pump"] == pytest.approx(12 * q, rel=1e-12)
    np.testing.assert_array_equal(found.starts, [0.0, 24.0])
    np.testing.assert_array_equal(found.ends, [24.0, 96.0])


def test_a_probability_of_failing_is_each_mission_s():
    # A starter that fails 1 start in 50, on both of two engines.
    starter = surv.FixedEventProbability.from_params(0.02)
    programme = MissionProgramme(
        a_flight(1.0, s1=starter, s2=starter),
        fleet=3,
        demand=4,
        per=24.0,
        parts={"s1": "starter", "s2": "starter"},
    )
    found = programme.spares_demand(240.0)
    close(found.demand["starter"].probabilities, binomial(80, 0.02)[:40], 1e-9)
    assert found.demand["starter"].members == ("s1", "s2")


def test_a_life_that_changes_by_phase():
    # Three times as hard on it climbing as cruising: exp(-(3 * 0.5 + 2)/50)
    # to a sortie, whatever its age.
    harder = BlockSetting(model=E([3 / 50]))
    mission = PhasedMission.from_diagram(
        in_series({"pump": E([1 / 50])}),
        [
            MissionPhase("climb", 0.5, blocks={"pump": harder}),
            MissionPhase("cruise", 2.0),
        ],
    )
    programme = MissionProgramme(mission, fleet=1, demand=2, per=24.0)
    q = -math.expm1(-3.5 / 50)
    found = programme.spares_demand(240.0)
    close(found.demand["pump"].probabilities, binomial(20, q))


def test_a_weibull_life_through_phases_is_its_life_through_the_flight():
    # The phases' ends cut its age, which nothing resets: the same as one
    # phase of the whole length.
    life = in_series({"pump": W([30.0, 2.5])})
    parts = PhasedMission([("out", 1.0, life), ("back", 1.5, life)])
    whole = PhasedMission([("flight", 2.5, life)])
    found = [
        MissionProgramme(m, 2, 3, per=24.0).spares_demand(240.0)
        for m in (parts, whole)
    ]
    close(*(f.demand["pump"].probabilities for f in found))


def test_a_block_used_by_its_demands_and_guaranteed_in_a_phase():
    # The gear is worked twice a flight, its life counted in workings; the
    # radio cannot fail in the cruise, which it lives free.
    gear, radio = W([400.0, 3.0]), E([0.01])
    mission = PhasedMission.from_diagram(
        in_series({"gear": gear, "radio": radio}),
        [
            MissionPhase("out", 1.0, demands={"gear": 1}),
            MissionPhase(
                "cruise",
                5.0,
                blocks={"radio": "guaranteed"},
                demands={"gear": 0},
            ),
            MissionPhase("in", 1.0, demands={"gear": 1}),
        ],
    )
    programme = MissionProgramme(mission, fleet=1, demand=2, per=24.0)
    found = programme.spares_demand(24.0)
    # Neither of two flights fails a new gear with the chance R(4), and
    # both do, each a new one, with F(2) ** 2.
    ff = np.ravel(gear.ff([2.0, 4.0]))
    both = ff[0] ** 2
    expected = [float(gear.sf(4.0)), ff[1] - both, both]
    close(found.demand["gear"].probabilities, expected)
    close(found.demand["radio"].probabilities, binomial(2, -math.expm1(-0.02)))


@pytest.mark.parametrize(
    "life, settings, dead, risk",
    [
        (E([0.05], f0=0.2), (None, None), 0.2, 0.1),
        (E([0.05], f0=0.2), ("guaranteed", None), 0.0, 0.05),
        (E([0.05], f0=0.2), (None, "guaranteed"), 0.2, 0.05),
        (E([0.05], f0=0.2), (None, WORSE), 0.2, 0.15),
        (E([0.05], f0=0.2), ("guaranteed", WORSE), 0.0, 0.1),
        (CHANCE, (None, "guaranteed"), 0.1, 0.0),
        (CHANCE, ("guaranteed", None), 0.0, 0.0),
    ],
)
def test_a_new_unit_is_dead_on_arrival_as_a_phase_first_runs_it(
    life, settings, dead, risk
):
    # Flights of two phases of an hour, one a day for four days. A unit that
    # has flown fails in one with the chance 1 - exp(-risk), and a new one
    # may be dead as well, where the first phase that runs it does not
    # guarantee it (a chance of failing is that alone, in every flight).
    phases = [
        MissionPhase(name, 1.0, blocks={} if how is None else {"a": how})
        for name, how in zip(("out", "back"), settings)
    ]
    mission = PhasedMission.from_diagram(in_series({"a": life}), phases)
    flown = -math.expm1(-risk) if life is not CHANCE else dead
    new = 1.0 - (1.0 - dead) * math.exp(-risk)
    assert float(mission.unreliability()) == pytest.approx(new, rel=1e-12)
    first, used = 1.0, 0.0
    for _ in range(4):
        fails = first * new + (1.0 - first) * flown
        first, used = fails, used + fails
    programme = MissionProgramme(mission, fleet=1, demand=1, per=24.0)
    found = programme.spares_demand(96.0)
    assert found.used["a"] == pytest.approx(used, rel=1e-12, abs=1e-300)
    chances = found.demand["a"].probabilities
    count = np.arange(len(chances))
    spread = math.sqrt(chances @ count**2 - (chances @ count) ** 2)
    played = programme.simulate(96.0, mc_samples=40_000, seed=11)
    off = abs(played.spares.used["a"] - used)
    assert off <= 4.0 * spread / math.sqrt(40_000)


def test_a_unit_is_new_until_a_phase_calls_on_it():
    # The way out does not call on the gear. The way back does, three times,
    # and is hard on it: three in ten new ones are dead on arrival there.
    hard = BlockSetting(model=E([0.05], f0=0.3))
    phases = [
        MissionPhase("out", 1.0, demands={"gear": 0}),
        MissionPhase("back", 1.0, demands={"gear": 3}, blocks={"gear": hard}),
    ]
    mission = PhasedMission.from_diagram(in_series({"gear": E([0.5])}), phases)
    flown = -math.expm1(-0.15)
    new = 0.3 + 0.7 * flown
    first, used = 1.0, 0.0
    for _ in range(4):
        first = first * new + (1.0 - first) * flown
        used += first
    programme = MissionProgramme(mission, fleet=1, demand=1, per=24.0)
    exact = programme.spares_demand(96.0)
    assert exact.used["gear"] == pytest.approx(used, rel=1e-12)
    played = programme.simulate(96.0, mc_samples=10_000, seed=2).spares
    error = played.standard_errors["used"]["gear"]
    assert abs(played.used["gear"] - used) <= 4.0 * error


def test_each_phase_s_own_life_whichever_calls_on_a_unit_first():
    # The way out does not call on the gear. The way there does twice, on a
    # life by which none is dead on arrival, and the way back three times, on
    # one by which three in ten new ones would be: by then it has run.
    hard = BlockSetting(model=E([0.05], f0=0.3))
    phases = [
        MissionPhase("out", 1.0, demands={"gear": 0}),
        MissionPhase("there", 1.0, demands={"gear": 2}),
        MissionPhase("back", 1.0, demands={"gear": 3}, blocks={"gear": hard}),
    ]
    mission = PhasedMission.from_diagram(in_series({"gear": E([0.1])}), phases)
    programme = MissionProgramme(mission, fleet=1, demand=1, per=24.0)
    used = -4.0 * math.expm1(-(2 * 0.1 + 3 * 0.05))
    exact = programme.spares_demand(96.0)
    assert exact.used["gear"] == pytest.approx(used, rel=1e-12)
    played = programme.simulate(96.0, mc_samples=10_000, seed=2).spares
    error = played.standard_errors["used"]["gear"]
    assert abs(played.used["gear"] - used) <= 4.0 * error


def test_small_chances_keep_their_digits():
    # One failure in 10**12 flights, and the flights a hundred.
    programme = MissionProgramme(
        a_flight(1.0, valve=E([1e-12])), fleet=4, demand=10, per=24.0
    )
    found = programme.spares_demand(240.0)
    assert found.used["valve"] == pytest.approx(100e-12, rel=1e-9, abs=0.0)
    two = found.demand["valve"].probabilities[2]
    assert two == pytest.approx(math.comb(100, 2) * 1e-24, rel=1e-6, abs=0.0)


@pytest.mark.parametrize("held", [1.2, 1.8, 2.2])
def test_a_block_guaranteed_until_it_is_old_fails_by_its_hazard(held):
    # Used for a moment once it is ``held`` lives old, a phase having
    # guaranteed it until then. One new unit in e**1157 gets to 1.8 on its
    # own, which no float holds, but its hazard is what it is.
    mission = PhasedMission.from_diagram(
        in_series({"pump": W([1.0, 12.0])}),
        [
            MissionPhase("out", held, blocks={"pump": "guaranteed"}),
            MissionPhase("back", 1e-4),
        ],
    )
    programme = MissionProgramme(mission, fleet=1, demand=1, per=24.0)
    spent = held**12 * math.expm1(12 * math.log1p(1e-4 / held))
    found = programme.spares_demand(24.0)
    assert found.used["pump"] == pytest.approx(-math.expm1(-spent), rel=1e-9)


@pytest.mark.parametrize("age", [0.5, 740.0, 1e4])
def test_an_exponential_part_may_be_of_any_age(age):
    # However many of its mean lives that is.
    programme = MissionProgramme(
        a_flight(0.1, pump=E([1.0])), {"m": {"pump": age}}, 1, per=24.0
    )
    q = -math.expm1(-0.1)
    found = programme.spares_demand(240.0)
    close(found.demand["pump"].probabilities, binomial(10, q), 1e-9)
    played = programme.simulate(240.0, mc_samples=4000, seed=21).spares
    error = played.standard_errors["used"]["pump"]
    assert abs(played.used["pump"] - 10 * q) <= 4.0 * error


def test_a_service_life_is_kept_to_whole_missions():
    # An igniter that never fails, replaced every 10 hours flown: 2.5-hour
    # flights take it to 10 exactly, so every fourth landing, and with 9
    # hours every third.
    rbd = NonRepairableRBD(
        [("s", "igniter"), ("igniter", "t")], {"igniter": W([1e9, 50.0])}
    )
    mission = PhasedMission([("flight", 2.5, rbd)])
    for hours, every in ((10.0, 4), (9.0, 3), (2.5, 1)):
        task = ProgrammeTask(
            "igniter", hours, "operating", replaces=["igniter"]
        )
        programme = MissionProgramme(mission, 1, 1, per=24.0, tasks=[task])
        found = programme.spares_demand(24.0 * 40)
        assert found.planned["igniter"] == pytest.approx(40 // every)
        assert found.failures["igniter"] == pytest.approx(0.0, abs=1e-12)


def test_age_replacement_settles_at_its_renewal_rate():
    # Replaced on failure or after 4 flights: in the long run one unit to
    # each mean cycle, sum of R(0), R(L), R(2 L), R(3 L).
    life = W([20.0, 3.0])
    task = ProgrammeTask("pump", 4, "missions", replaces=["pump"])
    programme = MissionProgramme(
        a_flight(5.0, pump=life), fleet=1, demand=1, per=24.0, tasks=[task]
    )
    found = programme.spares_demand([24.0 * 900, 24.0 * 1000])
    sf = np.ravel(life.sf([5.0, 10.0, 15.0, 20.0]))
    cycle = 1.0 + sf[:3].sum()
    assert found.used["pump"][1] == pytest.approx(100 / cycle, rel=1e-9)
    planned = found.planned["pump"][1]
    assert planned == pytest.approx(100 * sf[3] / cycle, rel=1e-9)


# -- every outcome of small programmes ---------------------------------------


def a_life(rng):
    """A life of about ten flights, dead on arrival, never failing or safe
    at first now and then."""
    mean = 10.0 * 4.0 ** rng.uniform(-1.0, 1.0)
    extra = {}
    if rng.random() < 0.3:
        extra["f0"] = float(rng.choice([0.05, 0.4]))
    if rng.random() < 0.3:
        extra["lfp_p"] = float(rng.choice([0.5, 0.9]))
    if rng.random() < 0.3:
        extra["gamma"] = mean / 3.0
    return W([mean, rng.uniform(0.6, 5.0)], **extra)


def a_programme(rng, lives, ages):
    """A random programme of the components ``lives``, whose missions its
    members can all fly, and how its missions and calendar tasks fall."""
    length = float(rng.choice([1.0, 2.0, 5.0]))
    nodes = list(lives)
    members = int(rng.integers(1, 4))
    fleet = {}
    for m in range(members):
        fleet[m] = {}
        for node in nodes:
            if rng.random() < 0.3:
                age = length * float(rng.integers(0, 4))
                alive = bool(rng.random() < 0.7)
                if ages(lives[node], age):
                    fleet[m][node] = NodeState(age=age, alive=alive)
    tasks = []
    for j in range(int(rng.integers(0, 3))):
        basis = str(rng.choice(["operating", "missions", "calendar"]))
        interval = {
            "operating": length * float(rng.integers(2, 9)) / 2.0,
            "missions": int(rng.integers(1, 5)),
            "calendar": float(rng.integers(5, 40)),
        }[basis]
        given = {}
        if basis == "calendar":
            given["since"] = {
                m: float(rng.integers(0, interval + 2)) for m in range(members)
            }
        replaces = [n for n in nodes if rng.random() < 0.7]
        tasks.append(
            ProgrammeTask(
                f"task {j}", interval, basis, replaces=replaces, **given
            )
        )
    # Each member at most six missions, the spacing no less than it needs.
    count = members * int(rng.integers(2, 7))
    gaps = rng.integers(0, 12, size=count) + math.ceil(length / members)
    due = np.cumsum(gaps).astype(float) - float(gaps[0])
    parts = {n: "shared" for n in nodes if rng.random() < 0.5}
    return MissionProgramme(
        a_flight(length, **lives), fleet, due, tasks=tasks, parts=parts
    )


def enumerated(programme, ends):
    """Each part's chance of each number used in each period, from every
    outcome of every place's missions written out: whether its unit fails
    in each."""
    length = programme.mission.duration
    members = list(programme.fleet)
    out = {}

    def period(t):
        return sum(end <= t for end in ends)

    for node, model in programme.components.items():
        part = programme.parts[node]

        def sf(x):
            return float(np.ravel(model.sf(x))[0]) if x > 0.0 else 1.0

        def ff(x):
            return float(np.ravel(model.ff(x))[0]) if x > 0.0 else 0.0

        for number, member in enumerate(members):
            swaps = set()  # Two tasks at one time are one new unit.
            for task in programme.tasks:
                if task.basis == "calendar" and node in task.replaces:
                    t = max(task.interval - task.since_of(member), 0.0)
                    while t < ends[-1]:
                        swaps.add((t, 0, "swap"))
                        t += task.interval
            events = sorted(swaps) + [
                (t, 1, "fly")
                for t in programme.demand[number :: len(members)]
                if t < ends[-1]
            ]
            events.sort()
            flights = [t for t, _, what in events if what == "fly"]
            state = programme.fleet[member][node]
            counts = {}
            for fates in itertools.product([0, 1], repeat=len(flights)):
                fate = iter(fates)
                chance, used = 1.0, [0] * len(ends)
                age, flown = state.age, state.age / length

                def worn(flown):
                    return any(
                        node in task.replaces
                        and task.basis != "calendar"
                        and (flown + 1.0)
                        * (1.0 if task.basis == "missions" else length)
                        > task.interval * (1.0 + 1e-9)
                        for task in programme.tasks
                    )

                # What is done before the first mission is one unit used.
                first = [t for t, _, what in events if what == "swap"][:1]
                if not state.alive or worn(flown) or first == [0.0]:
                    used[0], age, flown = 1, 0.0, 0.0
                left = [e for e in events if e[2] == "fly" or e[0] > 0.0]
                while left:
                    t, _, what = left.pop(0)
                    if what == "swap":
                        used[period(t)] += 1
                        age = flown = 0.0
                        continue
                    fails = next(fate)
                    lasts = sf(age + length)
                    # From whichever side keeps the difference's digits.
                    goes = (
                        ff(age + length) - ff(age)
                        if ff(age) < 0.5
                        else sf(age) - lasts
                    )
                    chance *= (goes if fails else lasts) / sf(age)
                    age, flown = age + length, flown + 1.0
                    due = False
                    while (
                        left
                        and left[0][2] == "swap"
                        and (left[0][0] <= t + length)
                    ):
                        due, _ = True, left.pop(0)
                    if fails or due or worn(flown):
                        used[period(t)] += 1
                        age = flown = 0.0
                    if chance == 0.0:
                        break
                key = tuple(used)
                counts[key] = counts.get(key, 0.0) + chance
            before = out.get(part, {(0,) * len(ends): 1.0})
            both = {}
            for (a, p), (b, q) in itertools.product(
                before.items(), counts.items()
            ):
                key = tuple(x + y for x, y in zip(a, b))
                both[key] = both.get(key, 0.0) + p * q
            out[part] = both
    return out


def marginal(joint, count_of):
    most = max(count_of(key) for key in joint)
    out = np.zeros(most + 1)
    for key, chance in joint.items():
        out[count_of(key)] += chance
    return out


@pytest.mark.parametrize("case", range(40))
def test_every_outcome_enumerated(case):
    rng = np.random.default_rng([1520, case])
    lives = {n: a_life(rng) for n in "ab"[: int(rng.integers(1, 3))]}

    def ages(life, age):
        return float(np.ravel(life.sf(age))[0]) > 1e-9

    programme = a_programme(rng, lives, ages)
    last = programme.demand[-1] + 1.0
    ends = [0.4 * last, last]
    found = programme.spares_demand(ends)
    for part, joint in enumerated(programme, ends).items():
        for j in range(2):
            close(
                found.demand[part][j].probabilities,
                marginal(joint, lambda key: key[j]),
                1e-9,
            )
        close(
            found.total.demand[part].probabilities, marginal(joint, sum), 1e-9
        )
        mean = sum(sum(key) * p for key, p in joint.items())
        assert found.total.used[part] == pytest.approx(mean, rel=1e-9)
        both = found.failures[part] + found.planned[part]
        np.testing.assert_allclose(found.used[part], both, rtol=1e-12)


@pytest.mark.parametrize("case", range(40))
def test_lives_known_to_the_hour_play_out_to_the_count(case):
    # With nothing left to chance the programme played out and the count
    # worked out are one number, each rule and each tie of times included.
    rng = np.random.default_rng([1521, case])
    lives = {}
    for n in "abc"[: int(rng.integers(1, 4))]:
        at = float(rng.integers(0, 30)) + 0.5
        lives[n] = surv.Uniform.from_params([at, at + 1e-6])

    def ages(life, age):
        return float(np.ravel(life.sf(age))[0]) == 1.0

    programme = a_programme(rng, lives, ages)
    last = programme.demand[-1] + 1.0
    ends = np.array([0.3 * last, 0.6 * last, last])
    exact = programme.spares_demand(ends)
    tally = play.simulate(programme, programme._plan(ends), {}, 2, 1)
    assert tally["flown"].sum() == 2 * len(programme.demand)
    for part in exact.used:
        for name in ("failures", "planned"):
            for run in tally[name, part]:
                np.testing.assert_allclose(
                    getattr(exact, name)[part], run, atol=1e-12
                )


# -- against the programme played out ----------------------------------------


def test_the_programme_played_with_time_and_spares_enough():
    mission = PhasedMission.from_diagram(
        in_series(
            {
                "engine": W([60.0, 2.0]),
                "pump": W([40.0, 1.5], f0=0.05),
                "radio": E([0.02], lfp_p=0.7),
            }
        ),
        [
            MissionPhase("out", 1.0),
            MissionPhase(
                "back", 2.0, blocks={"pump": BlockSetting(model=E([0.1]))}
            ),
        ],
    )
    programme = MissionProgramme(
        mission,
        fleet={"a": {"engine": 30.0}, "b": {}, "c": {"pump": 12.0}},
        demand=2,
        per=24.0,
        tasks=[
            ProgrammeTask("engine", 45.0, "operating", replaces=["engine"]),
            ProgrammeTask("radio", 200.0, "calendar", replaces=["radio"]),
        ],
    )
    exact = programme.spares_demand([240.0, 720.0])
    played = programme.simulate([240.0, 720.0], mc_samples=4000, seed=152)
    assert (played.flown == played.demanded).all()
    for part in exact.used:
        for name in ("used", "failures", "planned"):
            error = played.spares.standard_errors[name][part]
            off = getattr(played.spares, name)[part]
            off = off - getattr(exact, name)[part]
            assert (np.abs(off) <= 4.0 * error + 1e-12).all(), (part, name)


# -- refusals ----------------------------------------------------------------


def test_what_is_refused_says_why():
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        {"a": E([0.01]), "b": E([0.01]), "v": PerfectReliability},
    )
    phase = MissionPhase("flight", 2.0, blocks={"b": "standby"})
    mission = PhasedMission.from_diagram(pair, [phase])
    programme = MissionProgramme(mission, 2, 3, per=24.0)
    with pytest.raises(NotImplementedError, match="on standby .'b'.*simulate"):
        programme.spares_demand(240.0)
    flight = PhasedMission([("flight", 2.0, pair)])
    hidden = MissionProgramme(flight, 2, 3, per=24.0, hidden=["b"])
    with pytest.raises(NotImplementedError, match="'b' may stay failed"):
        hidden.spares_demand(240.0)
    # Checked after every mission, each failure is found as it is made.
    check = ProgrammeTask("check", 1, "missions", checks=["b"])
    checked = MissionProgramme(
        flight, 2, 3, per=24.0, hidden=["b"], tasks=[check]
    )
    plain = MissionProgramme(flight, 2, 3, per=24.0)
    assert checked.spares_demand(240.0).used == plain.spares_demand(240.0).used


@pytest.mark.parametrize(
    "dead, early, fleet, refused",
    [
        (0.4, ("calendar", 0.0), 2, True),
        (0.0, ("calendar", 0.0), 2, False),
        # Due as the programme starts, on a unit that is new.
        (0.4, ("missions", 1.0), 2, True),
        (0.4, ("missions", 0.0), 2, False),
        (0.4, ("missions", 1.0), {"m": {"a": 9.0}}, False),
        (0.4, ("missions", {"m": 1.0}), {"m": {"a": 9.0}, "n": {}}, False),
    ],
)
def test_a_check_that_may_find_a_new_unit_dead_on_arrival(
    dead, early, fleet, refused
):
    basis, since = early
    tasks = [
        ProgrammeTask("after each", 1, "missions", checks=["a"]),
        ProgrammeTask("early", 1, basis, checks=["a"], since=since),
    ]
    programme = MissionProgramme(
        a_flight(2.0, a=E([0.01], f0=dead)),
        fleet,
        1,
        per=24.0,
        hidden=["a"],
        tasks=tasks,
    )
    if not refused:
        assert programme.spares_demand(96.0).used["a"] > 0.0
        return
    with pytest.raises(NotImplementedError, match="'a' dead on arrival .*sim"):
        programme.spares_demand(96.0)
    assert programme.analysis_routes()["spares_demand"].route == "refused"


def test_a_fleet_too_small_to_fly_every_mission():
    programme = MissionProgramme(
        a_flight(2.0, a=E([0.01])), fleet=2, demand=[0.0, 1.0, 1.5]
    )
    with pytest.raises(ValueError, match="member 1 is due to fly at 0 and"):
        programme.spares_demand(24.0)
    turned = MissionProgramme(
        a_flight(2.0, a=E([0.01])), 1, [0.0, 3.0], turnaround=1.0
    )
    assert turned.spares_demand(24.0).used["a"] > 0.0
    late = MissionProgramme(
        a_flight(2.0, a=E([0.01])), 1, [0.0, 3.0], turnaround=1.5
    )
    with pytest.raises(ValueError, match="is ready for it only at 3.5"):
        late.spares_demand(24.0)
